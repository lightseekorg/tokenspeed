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

"""The latent MoE an EAGLE-4 draft layer may carry: Nemotron-H's latent
squared-ReLU block (``moe_architecture`` ``nemotron_latent_relu2``).

``llama_eagle4`` imports this module only for a draft config with
``enable_moe``, so a dense draft does not import the Nemotron-H model."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import torch

from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.models.nemotron_h import (
    NemotronHMoE,
    expert_checkpoint_loader,
    load_weight,
)

if TYPE_CHECKING:
    from tokenspeed.runtime.configs.protocols import ConfigLike as LlamaConfig


__all__ = [
    "LatentMoEConfig",
    "LatentMoEMLP",
    "expert_checkpoint_loader",
    "load_weight",
]


@dataclasses.dataclass(frozen=True)
class LatentMoEConfig:
    """The fields ``NemotronHMoE`` reads, from a latent-MoE draft config."""

    hidden_size: int
    mlp_hidden_act: str
    mlp_bias: bool
    moe_latent_size: int
    n_routed_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    moe_shared_expert_intermediate_size: int
    n_group: int
    topk_group: int
    routed_scaling_factor: float
    norm_topk_prob: bool

    @classmethod
    def from_draft_config(cls, config: LlamaConfig) -> LatentMoEConfig:
        """Read a config ``validate_draft_config`` accepted (one shared expert)."""
        return cls(
            hidden_size=config.hidden_size,
            mlp_hidden_act=config.hidden_act,
            mlp_bias=False,
            moe_latent_size=config.moe_latent_size,
            n_routed_experts=config.n_routed_experts,
            num_experts_per_tok=config.num_experts_per_tok,
            moe_intermediate_size=config.moe_intermediate_size,
            moe_shared_expert_intermediate_size=(
                config.moe_shared_expert_intermediate_size
            ),
            n_group=config.n_group,
            topk_group=config.topk_group,
            routed_scaling_factor=float(config.routed_scaling_factor),
            norm_topk_prob=config.norm_topk_prob,
        )


class LatentMoEMLP(NemotronHMoE):
    """The latent MoE of an EAGLE-4 draft layer: the Nemotron-H block in BF16.

    Every rank holds every expert and splits their intermediate size over the
    dense TP group, so the routed and shared halves are partial sums over the
    group a dense MLP's down projection reduces over, and the draft layer
    reduces their sum the same way.
    """

    def __init__(
        self, config: LlamaConfig, mapping: Mapping, layer_index: int, prefix: str
    ) -> None:
        if (
            mapping.moe.ep_size != 1
            or mapping.moe.tp_size != mapping.dense.tp_size
            or mapping.moe.tp_group != mapping.dense.tp_group
        ):
            raise NotImplementedError(
                "a latent MoE draft splits its experts over the dense TP group "
                f"without expert parallelism; got moe tp={mapping.moe.tp_size} "
                f"ep={mapping.moe.ep_size}, dense tp={mapping.dense.tp_size}"
            )
        super().__init__(
            LatentMoEConfig.from_draft_config(config),
            mapping,
            layer_index,
            None,
            prefix,
            torch.cuda.Stream(),
        )
        # The draft layer's post-attention norm quantizes nothing for it.
        self.gateup_unquanted = True

    def forward(
        self,
        hidden_states: torch.Tensor,
        block_scale: torch.Tensor | None,
        ctx: ForwardContext,
    ) -> torch.Tensor:
        """This rank's partial output, routed plus shared; ``block_scale`` is
        None since the layer quantizes nothing ahead of an unquantized MLP."""
        first, second = super().forward(hidden_states, None, ctx)
        return first if second is None else first + second
