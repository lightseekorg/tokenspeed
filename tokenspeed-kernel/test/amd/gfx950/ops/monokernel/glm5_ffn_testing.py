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

"""Shared pieces of the GLM-5.3 FFN launch tests: random layers, the regular
kernels of the launch's scope, and its math in FP64."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist
from monokernel_testing import mxfp4
from tokenspeed_kernel.ops.communication.iris import (
    create_iris_state,
    prepare_iris_lamport_residual_rmsnorm,
)
from tokenspeed_kernel_amd.ops.gfx950.gemm.mxfp4.mm import preshuffle_mxfp4_weight
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.mxfp4_gemm import (
    launch_gluon_mxfp4_a4w4_moe_apply_gfx950,
    prepare_gluon_mxfp4_a4w4_moe_routing_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.mxfp4.n16_weights import (
    preprocess_n16_mxfp4_weights,
    shuffle_shared_expert_scales,
)
from tokenspeed_kernel_amd.ops.gfx950.moe.router_sigmoid_topk import (
    gluon_router_sigmoid_bias_topk_num_counters_gfx950,
    launch_gluon_router_sigmoid_bias_topk_gfx950,
)
from tokenspeed_kernel_amd.ops.gfx950.monokernel.glm5 import dims
from tokenspeed_kernel_amd.ops.gfx950.monokernel.weights import dequantize_mxfp4

H, EXPERTS = dims.GLM53_TP8.hidden, dims.EXPERTS

Mxfp4 = tuple[torch.Tensor, torch.Tensor]  # codes, UE8M0 scales


def rmsnorm(a: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    a = a.float()
    scale = torch.rsqrt((a * a).mean(-1, keepdim=True) + dims.RMS_EPS)
    return (a * scale * weight.float()).bfloat16()


@dataclass
class Layer:
    """One rank's weights of an FFN: as the kernels take them, and the routed
    and shared experts' W13 and W2 in the checkpoint's order."""

    norm: torch.Tensor
    gate: torch.Tensor
    bias: torch.Tensor
    kernel_experts: tuple[torch.Tensor, ...]  # routed, then shared
    routed: tuple[Mxfp4, Mxfp4]
    shared: tuple[Mxfp4, Mxfp4]


class _Bank(torch.nn.Module):
    def __init__(self, w13: Mxfp4, w2: Mxfp4):
        super().__init__()
        for name, value in zip(
            ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"),
            (*w13, *w2),
            strict=True,
        ):
            # The preprocessing works in place.
            parameter = torch.nn.Parameter(value.clone(), requires_grad=False)
            self.register_parameter(name, parameter)


def random_layer(
    rank: int, seed: int, pool: int, device: torch.device, d: dims.Dims
) -> Layer:
    """A layer whose picks fall on ``pool`` experts. The ranks share the
    router and the norm, and each has experts of its own, with exponents that
    make the MoE part as large as the residual."""
    own = torch.Generator(device).manual_seed(1000 * seed + rank)
    every = torch.Generator(device).manual_seed(1000 * seed + 500)

    def weight(shape: tuple[int, ...], low: int) -> Mxfp4:
        *lead, n, k = shape
        options = {"dtype": torch.uint8, "generator": own, "device": device}
        return (
            torch.randint(0, 256, (*lead, n, k // 2), **options),
            torch.randint(low, low + 16, (*lead, n, k // 32), **options),
        )

    routed = (
        weight((EXPERTS, 2 * d.inter, H), 108),
        weight((EXPERTS, H, d.inter), 112),
    )
    shared = weight((2 * d.inter, H), 108), weight((H, d.inter), 112)
    bank = _Bank(*routed)
    preprocess_n16_mxfp4_weights(bank)
    up_scales, down_scales = shuffle_shared_expert_scales(shared[0][1], shared[1][1])
    gate = torch.randn(EXPERTS, H, generator=every, device=device) / 64
    bias = torch.full((EXPERTS,), -2.0, device=device)
    bias[torch.randperm(EXPERTS, generator=every, device=device)[:pool]] = 0.0
    return Layer(
        norm=(1 + torch.randn(H, generator=every, device=device) / 8).bfloat16(),
        gate=gate.bfloat16(),
        bias=bias,
        kernel_experts=(
            bank.w13_weight.data,
            bank.w13_weight_scale.data,
            bank.w2_weight.data,
            bank.w2_weight_scale.data,
            preshuffle_mxfp4_weight(shared[0][0]),
            up_scales,
            preshuffle_mxfp4_weight(shared[1][0]),
            down_scales,
        ),
        routed=routed,
        shared=shared,
    )


class RegularFfn:
    """The regular kernels of the FFN launch's scope on this rank."""

    def __init__(self, rank: int, device: torch.device, d: dims.Dims):
        size = dims.MAX_ROWS * H
        state = create_iris_state(
            dist.group.WORLD, rank, size, size, torch.bfloat16, None, device
        )
        self.reduce = prepare_iris_lamport_residual_rmsnorm(state, dims.MAX_ROWS, H)
        self.device, self.inter = device, d.inter

    def run(self, layer: Layer, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(next layer's input, picks [R, 8])`` for the un-normed rows."""
        rows = a.shape[0]
        counters = torch.zeros(
            gluon_router_sigmoid_bias_topk_num_counters_gfx950(rows),
            dtype=torch.int32,
            device=self.device,
        )
        prepared = prepare_gluon_mxfp4_a4w4_moe_routing_gfx950(
            rows, H, self.inter, dims.TOP_K, EXPERTS, self.device
        )
        x = rmsnorm(a, layer.norm)
        weights, picks = launch_gluon_router_sigmoid_bias_topk_gfx950(
            x, layer.gate, layer.bias, dims.TOP_K,
            routed_scaling_factor=dims.ROUTED_SCALE, normalize_topk_weights=True,
            counters=counters, prepared=prepared,
        )  # fmt: skip
        parts, part_weights, _ = launch_gluon_mxfp4_a4w4_moe_apply_gfx950(
            x, *layer.kernel_experts[:4], weights, picks, False,
            swiglu_limit=0.0, shared=layer.kernel_experts[4:], prepared=prepared,
        )  # fmt: skip
        n = rows * dims.TOP_K
        _, out = self.reduce.run_moe_combine(
            parts[:n], part_weights, parts[n:], a.clone(), layer.norm, dims.RMS_EPS
        )
        torch.cuda.synchronize()
        return out.view(rows, H).clone(), picks.view(rows, dims.TOP_K).clone()


def exact_keys(layer: Layer, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """FP64 router scores and selection keys ``[R, 256]``."""
    x = a.double()
    x = x * torch.rsqrt((x * x).mean(1, keepdim=True) + dims.RMS_EPS)
    score = torch.sigmoid((x * layer.norm.double()) @ layer.gate.double().T)
    return score, score + layer.bias.double()


def _expert(x: torch.Tensor, w13: Mxfp4, w2: Mxfp4) -> torch.Tensor:
    gate, up = (x @ dequantize_mxfp4(*w13).double().T).chunk(2, 1)
    inner = (torch.sigmoid(gate) * gate * up).bfloat16()
    return dequantize_mxfp4(*mxfp4(inner)).double() @ dequantize_mxfp4(*w2).double().T


def exact_moe(layer: Layer, a: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(MoE part [R, H] summed over the ranks, picks [R, 8])`` in FP64 from
    the regular path's MXFP4 rows, with the roundings that the model defines:
    BF16 and MXFP4 intermediates."""
    score, key = exact_keys(layer, a)
    picks = key.topk(dims.TOP_K, dim=1).indices
    weights = score.gather(1, picks)
    weights = dims.ROUTED_SCALE * weights / weights.sum(1, keepdim=True)
    x = dequantize_mxfp4(*mxfp4(rmsnorm(a, layer.norm))).double()
    moe = _expert(x, *layer.shared)
    w13, w2 = layer.routed
    for expert in picks.unique().tolist():
        row, slot = (picks == expert).nonzero(as_tuple=True)
        part = _expert(x[row], (w13[0][expert], w13[1][expert]), (w2[0][expert], w2[1][expert]))  # fmt: skip
        moe.index_add_(0, row, weights[row, slot, None] * part)
    total = moe.cpu()
    dist.all_reduce(total)
    return total.to(a.device), picks
