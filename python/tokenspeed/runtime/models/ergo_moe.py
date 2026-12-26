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

"""Load sharded Ergo weights and combine normalized squared-ReLU outputs."""

from __future__ import annotations

from functools import partial

import torch
from tokenspeed_kernel.ops.gemm import mm
from tokenspeed_kernel.ops.moe import expert_norm_combine, relu2_moe_routes
from torch import nn

from tokenspeed.runtime.configs.ergo_config import ErgoConfig
from tokenspeed.runtime.distributed.comm_ops import all_reduce
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.model_loader.weight_utils import default_weight_loader
from tokenspeed.runtime.utils import set_weight_attrs


def _load_gate(param: nn.Parameter, loaded: torch.Tensor) -> None:
    default_weight_loader(param, loaded.T)


class ErgoExpertNorm(nn.Module):
    """Hold the per-expert channel gains for RMS-normalizing down projections.

    Attributes:
        scale: FP32 ``[expert, hidden]`` gains for the expert rows normalized
            on this rank.
    """

    def __init__(self, num_experts: int, hidden_size: int):
        super().__init__()
        self.scale = nn.Parameter(
            torch.empty((num_experts, hidden_size), dtype=torch.float32),
            requires_grad=False,
        )


class ErgoRoutedExperts(nn.Module):
    """Route tokens through sharded squared-ReLU experts and sum their outputs.

    Attributes:
        mapping: MoE parallel layout. EP partitions experts, TP shards their
            intermediate channels, and the TP/EP group reduces their outputs.
        eps: Epsilon for RMS-normalizing each expert's down-projected token row.
        top_k: Number of routed experts selected per token.
        routed_scaling_factor: Multiplier applied to the selected routing
            weights after their normalization to unit sum.
        num_experts: Total number of routed experts across EP ranks.
        intermediate_size: Intermediate channel count per expert before TP sharding.
        gate_kernel: BF16 weights that project token hidden states to FP32
            router logits for all experts.
        router_bias: FP32 bias added to the sigmoid scores for expert selection.
            Routing weights come from the uncorrected scores.
        local_experts: Number of consecutive experts assigned to this EP rank.
        expert_start: Global expert ID of the first expert in the local
            projection weights. Loading and routing use the range
            ``[expert_start, expert_start + local_experts)``.
        up_proj, down_proj: Local expert projections in checkpoint layout.
        up_proj_scale, down_proj_scale: One E8M0 scale byte per 32 input channels
            of each MXFP4 projection row, or None for BF16.
        expert_output_norm: Channel gains applied after the complete down
            projection and before the weighted sum.
        norm_expert_start: Global expert ID of row zero in the normalization
            gains. With TP size one, this equals ``expert_start`` and the loader
            takes the local EP slice. With TP size greater than one, the offset
            is zero because each rank loads all gains to normalize the
            completed routes after the TP/EP reduction.
    """

    def __init__(self, config: ErgoConfig, mapping: Mapping, *, mxfp4: bool):
        super().__init__()
        self.mapping = mapping.moe
        self.eps = config.rms_norm_eps
        self.top_k = config.num_experts_per_tok
        self.routed_scaling_factor = config.moe_routed_scaling_factor
        self.num_experts = config.num_experts
        self.intermediate_size = config.moe_intermediate_size
        hidden = config.hidden_size
        if (
            self.num_experts % self.mapping.ep_size
            or self.intermediate_size % self.mapping.tp_size
        ):
            raise ValueError(
                "Ergo expert count must divide across EP and intermediate size across TP"
            )
        self.local_experts = self.num_experts // self.mapping.ep_size
        self.expert_start = self.local_experts * self.mapping.ep_rank
        intermediate = self.intermediate_size // self.mapping.tp_size
        if mxfp4 and (intermediate % 32 or hidden % 32):
            raise ValueError(
                "MXFP4 requires whole blocks of 32 in each hidden and intermediate shard"
            )

        self.gate_kernel = nn.Parameter(
            torch.empty((self.num_experts, hidden), dtype=torch.bfloat16),
            requires_grad=False,
        )
        set_weight_attrs(self.gate_kernel, {"weight_loader": _load_gate})
        self.router_bias = nn.Parameter(
            torch.empty(self.num_experts, dtype=torch.float32), requires_grad=False
        )
        # With TP, every rank receives the completed routes from the TP/EP
        # all-reduce and therefore normalizes every selected expert.
        self.norm_expert_start = 0 if self.mapping.has_tp else self.expert_start
        norm_experts = self.num_experts if self.mapping.has_tp else self.local_experts
        self.expert_output_norm = ErgoExpertNorm(norm_experts, hidden)
        set_weight_attrs(
            self.expert_output_norm.scale, {"weight_loader": self._load_norm}
        )

        # Preserve checkpoint storage on the host and GPU. A single-threaded
        # host transpose of a BF16 layer would copy tens of GB before upload.
        if mxfp4:
            self.up_proj = self._projection(
                intermediate, hidden // 2, torch.uint8, shard_dim=1
            )
            self.down_proj = self._projection(
                hidden, intermediate // 2, torch.uint8, shard_dim=2
            )
        else:
            self.up_proj = self._projection(
                hidden, intermediate, torch.bfloat16, shard_dim=2
            )
            self.down_proj = self._projection(
                intermediate, hidden, torch.bfloat16, shard_dim=1
            )
        self.up_proj_scale: nn.Parameter | None = None
        self.down_proj_scale: nn.Parameter | None = None
        if mxfp4:
            self.up_proj_scale = self._projection(
                intermediate, hidden // 32, torch.uint8, shard_dim=1
            )
            self.down_proj_scale = self._projection(
                hidden, intermediate // 32, torch.uint8, shard_dim=2
            )

    def _projection(
        self,
        rows: int,
        columns: int,
        dtype: torch.dtype,
        *,
        shard_dim: int,
    ) -> nn.Parameter:
        param = nn.Parameter(
            torch.empty((self.local_experts, rows, columns), dtype=dtype),
            requires_grad=False,
        )
        set_weight_attrs(
            param,
            {"weight_loader": partial(self._load_projection, shard_dim=shard_dim)},
        )
        return param

    def _expert_slice(self, loaded: torch.Tensor) -> torch.Tensor:
        if loaded.size(0) != self.num_experts:
            raise ValueError(
                f"Expected {self.num_experts} checkpoint experts, got {loaded.size(0)}"
            )
        return loaded.narrow(0, self.expert_start, self.local_experts)

    def _load_norm(self, param, loaded):
        default_weight_loader(
            param, loaded if self.mapping.has_tp else self._expert_slice(loaded)
        )

    def _load_projection(self, param, loaded, *, shard_dim: int):
        if loaded.ndim != 3 or loaded.dtype != param.dtype:
            raise ValueError(
                f"Expected rank-three {param.dtype} expert weights, got {loaded.shape} {loaded.dtype}"
            )
        loaded = self._expert_slice(loaded)
        width = param.size(shard_dim)
        if loaded.size(shard_dim) != width * self.mapping.tp_size:
            raise ValueError(
                "Checkpoint intermediate width does not match the tensor-parallel shards"
            )
        shard = loaded.narrow(shard_dim, width * self.mapping.tp_rank, width)
        default_weight_loader(param, shard)

    def forward(self, x: torch.Tensor, reduce: bool = True) -> torch.Tensor:
        """Return the routed output in ``x.dtype``.

        With ``reduce`` false under pure EP, return this rank's BF16 partial
        for the caller to reduce together with other partials.
        """
        logits = mm(x, self.gate_kernel, out_dtype=torch.float32)
        scores = logits.sigmoid()
        ids = (scores + self.router_bias).topk(self.top_k, sorted=False).indices
        weights = scores.gather(1, ids)
        weights = (
            weights
            / (weights.sum(1, keepdim=True) + 1e-20)
            * self.routed_scaling_factor
        ).to(x.dtype)
        routes = relu2_moe_routes(
            x,
            ids,
            self.expert_start,
            self.up_proj,
            self.down_proj,
            self.up_proj_scale,
            self.down_proj_scale,
            output_dtype=torch.float32 if self.mapping.has_tp else x.dtype,
        )
        # The TP/EP group sums each selected expert's TP slices and the
        # other EP ranks' zeros. Pure EP can sum the smaller final outputs.
        if self.mapping.has_tp:
            routes = all_reduce(routes, self.mapping.tp_ep_group)
        output = expert_norm_combine(
            routes,
            ids,
            weights,
            self.expert_output_norm.scale,
            self.norm_expert_start,
            self.eps,
        )
        if self.mapping.has_ep and not self.mapping.has_tp:
            # Like an expert-parallel fused MoE, reduce the rounded partials:
            # half the bytes of the FP32 sum.
            output = output.to(x.dtype)
            if reduce:
                output = all_reduce(output, self.mapping.tp_ep_group)
        return output.to(x.dtype)
