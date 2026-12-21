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

"""Shortcut latent MoE with non-gated clamped squared-ReLU experts.

Designed for NemoChonk Flash / Nano.
The routed path and shared expert have separate entry points so the model shell
can feed the pre-mixer wide-residual read into :meth:`forward_routed` and the
post-mixer wide-residual read into :meth:`forward_shared`, then sum their
outputs.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import torch
import torch.nn.functional as F
from tokenspeed_kernel.ops.moe._triton.minimax_topk import RouterBiasSpace
from torch import nn

from tokenspeed.runtime.distributed.comm_ops import all_reduce
from tokenspeed.runtime.distributed.mapping import Group
from tokenspeed.runtime.layers.layernorm import RMSNorm
from tokenspeed.runtime.layers.linear import ReplicatedLinear
from tokenspeed.runtime.layers.mlp import ClampedRelu2MLP
from tokenspeed.runtime.layers.moe.expert import MoELayer
from tokenspeed.runtime.layers.moe.schema import ExpertCheckpointSchema
from tokenspeed.runtime.layers.moe.topk import StandardTopKOutput, TopK
from tokenspeed.runtime.layers.moe.utils import RoutingMethodType
from tokenspeed.runtime.layers.quantization.base_config import QuantizationConfig
from tokenspeed.runtime.utils import add_prefix

TensorReducer = Callable[[torch.Tensor], torch.Tensor]


def _route_live_rows(
    topk: TopK,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    num_token_non_padded: torch.Tensor | None,
):
    """Route every row, then give padded rows id -1 and weight 0.

    Any sigmoid top-k serves this (none needs the padding feature, which not
    every platform's route declares), and live rows route exactly as an
    unpadded batch does. Bypassed outputs route inside the expert kernel, so
    they keep the count.
    """
    output = topk(hidden_states, router_logits)
    if num_token_non_padded is None:
        return output
    if not isinstance(output, StandardTopKOutput):
        return topk(
            hidden_states, router_logits, num_token_non_padded=num_token_non_padded
        )
    rows = torch.arange(output.topk_ids.shape[0], device=output.topk_ids.device)
    padded = (rows >= num_token_non_padded).unsqueeze(1)
    return output._replace(
        topk_ids=output.topk_ids.masked_fill(padded, -1),
        topk_weights=output.topk_weights.masked_fill(padded, 0),
    )


class ShortcutLatentMoE(nn.Module):
    """Latent MoE with separate routed and shared-expert entry points.

    Routed path (:meth:`forward_routed`):
      1. FP32 router logits ``F.linear(x.float(), gate.weight.float())``.
      2. Biased sigmoid top-k selection in ``router_bias_space``
         (``"logit"``: ``logits + router_biases`` for Flash; ``"score"``:
         ``sigmoid(logits) + router_biases`` for Nano). Weights are unbiased
         ``sigmoid(logits)`` at selected ids, normalized, times
         ``routed_scaling_factor`` (``3.16``).
      3. Latent projection ``routed_expert_down_proj(x)`` (``dim -> latent``).
      4. Non-gated clamped-ReLU^2 experts (:class:`MoELayer`) at ``latent``
         width, with EP/MoE-TP partial reduction at ``latent`` width.
      5. Latent RMSNorm ``routed_expert_norm`` followed by
         ``routed_expert_up_proj`` (``latent -> dim``).

    Shared path (:meth:`forward_shared`):
      Non-gated clamped-ReLU^2 :class:`ClampedRelu2MLP` at full ``hidden_size``.

    Checkpoint tensor mapping (under mixer sublayer ``layers.<N>.*``):
      - ``layers.<N>.gate.weight`` -> ``gate.weight`` (BF16 ``[num_experts, hidden_size]``)
      - ``layers.<N>.router_biases`` -> ``router_biases`` (FP32 ``[num_experts]``)
      - ``layers.<N>.routed_expert_down_proj.weight`` -> ``routed_expert_down_proj.weight``
        (BF16 ``[latent_size, hidden_size]``)
      - ``layers.<N>.routed_expert_norm.weight`` -> ``routed_expert_norm.weight``
        (BF16 ``[latent_size]``)
      - ``layers.<N>.routed_expert_up_proj.weight`` -> ``routed_expert_up_proj.weight``
        (BF16 ``[hidden_size, latent_size]``)
      - ``layers.<N>.experts.<e>.w1.weight`` -> ``experts.w13_weight``
        (packed MXFP4 ``uint8 [E_local, I_tp, latent_size // 2]``; loaded with
        :meth:`expert_checkpoint_schema`, ``shard_id="w13"``)
      - ``layers.<N>.experts.<e>.w1.weight_scale`` -> ``experts.w13_weight_scale``
        (E8M0 ``uint8 [E_local, I_tp, latent_size // 32]``)
      - ``layers.<N>.experts.<e>.w2.weight`` -> ``experts.w2_weight``
        (packed MXFP4 ``uint8 [E_local, latent_size, I_tp // 2]``)
      - ``layers.<N>.experts.<e>.w2.weight_scale`` -> ``experts.w2_weight_scale``
        (E8M0 ``uint8 [E_local, latent_size, I_tp // 32]``)
      - ``layers.<N>.shared_experts.w1.weight`` (+ ``.qscale_weight`` ->
        ``shared_experts.w1.weight_scale_inv`` on Nano MXFP8) ->
        ``shared_experts.w1.weight``
      - ``layers.<N>.shared_experts.w2.weight`` (+ ``.qscale_weight`` ->
        ``shared_experts.w2.weight_scale_inv`` on Nano MXFP8) ->
        ``shared_experts.w2.weight``

    Args:
        hidden_size: Model hidden dimension (5632 Flash, 3072 Nano).
        latent_size: Expert latent width (1536 Flash, 768 Nano).
        moe_intermediate_size: Full per-expert intermediate width (7168 Flash,
            4096 Nano).
        shared_intermediate_size: Shared-expert intermediate width (``0`` to
            omit the shared expert).
        num_experts: Total global routed expert count (512).
        top_k: Experts selected per token (10).
        routed_scaling_factor: Multiplier applied to normalized sigmoid weights
            (3.16).
        router_bias_space: Explicit bias space (no default): ``"logit"`` for
            Flash, ``"score"`` for Nano.
        use_load_balancing_bias: The checkpoint's flag for ``router_biases``;
            must be True (both NemoChonk checkpoints set it), see ``__init__``.
        clamp_scale: Positive tanh soft-clamp scale for clamped-ReLU^2 (16.0).
        rms_norm_eps: Epsilon for ``routed_expert_norm`` (1e-5).
        layer_index: Decoder layer index for MoE layer bookkeeping.
        moe_tp_rank: MoE tensor-parallel rank.
        moe_tp_size: MoE tensor-parallel size.
        moe_ep_rank: Expert-parallel rank.
        moe_ep_size: Expert-parallel size.
        moe_tp_ep_group: Process group reducing routed expert partials at
            ``latent_size`` (``None`` when ``moe_tp_size * moe_ep_size == 1``).
        shared_tp_rank: Shared-expert tensor-parallel rank.
        shared_tp_size: Shared-expert tensor-parallel size.
        shared_tp_group: Process group for shared-expert TP reduction.
        reduce_routed_results: Whether :meth:`forward_routed` all-reduces the
            routed latent partial across ``moe_tp_ep_group`` before
            ``routed_expert_norm``. Sharded experts need it or
            ``latent_reduce``.
        reduce_shared_results: Whether ``shared_experts.w2`` all-reduces its
            TP partial output.
        quant_config: Quantization config (e.g. :class:`Mxfp8Mxfp4Config` or
            ``None``).
        prefix: Module prefix used for quantization exclusion and logging.
        params_dtype: Optional activation/parameter dtype (defaults to
            ``torch.get_default_dtype()``).
        latent_reduce: Optional explicit reducer callback for routed latents,
            overriding ``all_reduce(..., group=moe_tp_ep_group)``.
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        latent_size: int,
        moe_intermediate_size: int,
        shared_intermediate_size: int,
        num_experts: int,
        top_k: int,
        routed_scaling_factor: float,
        router_bias_space: RouterBiasSpace,
        use_load_balancing_bias: bool,
        clamp_scale: float,
        rms_norm_eps: float,
        layer_index: int,
        moe_tp_rank: int,
        moe_tp_size: int,
        moe_ep_rank: int,
        moe_ep_size: int,
        moe_tp_ep_group: Group | None,
        shared_tp_rank: int,
        shared_tp_size: int,
        shared_tp_group: Group | None,
        reduce_routed_results: bool,
        reduce_shared_results: bool,
        quant_config: QuantizationConfig | None,
        prefix: str,
        params_dtype: torch.dtype | None = None,
        latent_reduce: TensorReducer | None = None,
    ) -> None:
        super().__init__()
        if router_bias_space not in ("logit", "score"):
            raise ValueError(
                "router_bias_space must be 'logit' or 'score', got "
                f"{router_bias_space!r}"
            )
        if not use_load_balancing_bias:
            # Without a correction bias, select_experts leaves the sigmoid
            # top-k path and weights routes with renormalized softmax.
            raise NotImplementedError(
                "ShortcutLatentMoE requires router_biases "
                "(use_load_balancing_bias=True): the sigmoid top-k route needs "
                "a correction bias"
            )
        if shared_intermediate_size < 0:
            raise ValueError(
                f"shared_intermediate_size must be >= 0, got {shared_intermediate_size}"
            )
        if (
            moe_tp_size * moe_ep_size > 1
            and not reduce_routed_results
            and latent_reduce is None
        ):
            # routed_expert_norm needs the summed latent; RMSNorm of each
            # rank's partial cannot be recovered by summing outputs later.
            raise ValueError(
                "sharded routed experts (moe_tp_size * moe_ep_size > 1) need "
                "reduce_routed_results or latent_reduce before routed_expert_norm"
            )
        if (
            reduce_routed_results
            and moe_tp_size * moe_ep_size > 1
            and latent_reduce is None
            and moe_tp_ep_group is None
        ):
            raise ValueError(
                "reduce_routed_results with moe_tp_size * moe_ep_size > 1 "
                "requires moe_tp_ep_group or latent_reduce"
            )

        self.hidden_size = hidden_size
        self.latent_size = latent_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.router_bias_space: RouterBiasSpace = router_bias_space
        self.clamp_scale = float(clamp_scale)
        self.reduce_routed_results = reduce_routed_results

        # Router always runs in FP32 and stays unquantized.
        self.gate = ReplicatedLinear(
            hidden_size,
            num_experts,
            bias=False,
            params_dtype=params_dtype,
            quant_config=None,
            prefix=add_prefix("gate", prefix),
        )
        self.router_biases = nn.Parameter(
            torch.zeros(num_experts, dtype=torch.float32),
            requires_grad=False,
        )

        self.routed_expert_down_proj = ReplicatedLinear(
            hidden_size,
            latent_size,
            bias=False,
            params_dtype=params_dtype,
            quant_config=quant_config,
            prefix=add_prefix("routed_expert_down_proj", prefix),
        )
        self.routed_expert_norm = RMSNorm(latent_size, eps=rms_norm_eps)
        if params_dtype is not None:
            self.routed_expert_norm.weight = nn.Parameter(
                torch.ones(latent_size, dtype=params_dtype)
            )
        self.routed_expert_up_proj = ReplicatedLinear(
            latent_size,
            hidden_size,
            bias=False,
            params_dtype=params_dtype,
            quant_config=quant_config,
            prefix=add_prefix("routed_expert_up_proj", prefix),
        )

        self.experts = MoELayer(
            top_k=top_k,
            num_experts=num_experts,
            hidden_size=latent_size,
            intermediate_size=moe_intermediate_size,
            quant_config=quant_config,
            layer_index=layer_index,
            prefix=prefix,
            tp_rank=moe_tp_rank,
            tp_size=moe_tp_size,
            ep_rank=moe_ep_rank,
            ep_size=moe_ep_size,
            activation="clamped_relu2",
            activation_clamped_relu2_limit=clamp_scale,
            routing_config={
                "n_group": 1,
                "topk_group": 1,
                "routed_scaling_factor": self.routed_scaling_factor,
                "normalize_topk_weights": True,
                "correction_bias": self.router_biases,
                "routing_method_type": RoutingMethodType.DeepSeekV3,
            },
            routing_mode="precomputed_topk",
            input_dtype=params_dtype,
            a2a_backend="none",
        )

        self.topk = TopK(
            top_k=top_k,
            layer_id=layer_index,
            use_grouped_topk=True,
            num_expert_group=1,
            topk_group=1,
            renormalize=True,
            num_fused_shared_experts=0,
            correction_bias=self.router_biases,
            routed_scaling_factor=self.routed_scaling_factor,
            output_format=self.experts.topk_output_format,
            topk_weights_dtype=self.experts.topk_weights_dtype,
            router_bias_space=router_bias_space,
        )

        if latent_reduce is not None:
            self.latent_reduce: TensorReducer | None = latent_reduce
        elif reduce_routed_results and moe_tp_size * moe_ep_size > 1:
            assert moe_tp_ep_group is not None
            self.latent_reduce = partial(all_reduce, group=moe_tp_ep_group)
        else:
            self.latent_reduce = None

        self.shared_experts: ClampedRelu2MLP | None
        if shared_intermediate_size > 0:
            self.shared_experts = ClampedRelu2MLP(
                hidden_size=hidden_size,
                intermediate_size=shared_intermediate_size,
                clamp_scale=clamp_scale,
                tp_rank=shared_tp_rank,
                tp_size=shared_tp_size,
                tp_group=shared_tp_group,
                reduce_results=reduce_shared_results,
                quant_config=quant_config,
                prefix=add_prefix("shared_experts", prefix),
                params_dtype=params_dtype,
            )
        else:
            self.shared_experts = None

    @staticmethod
    def expert_checkpoint_schema() -> ExpertCheckpointSchema:
        """Checkpoint layout of non-gated NemoChonk routed experts (``w1``, ``w2``)."""
        return ExpertCheckpointSchema(
            gate_proj_name=None,
            up_proj_name="w1",
            down_proj_name="w2",
        )

    def _compute_router_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Cast activations and the gate weight to FP32 so the router GEMM runs in FP32."""
        return F.linear(hidden_states.float(), self.gate.weight.float())

    def forward_routed(
        self,
        hidden_states: torch.Tensor,
        *,
        num_global_tokens: int | None = None,
        max_num_tokens_per_gpu: int | None = None,
        num_token_non_padded: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the routed latent-MoE path on the normed pre-mixer read.

        Args:
            hidden_states: Normed pre-mixer activations ``[tokens, hidden_size]``.
            num_global_tokens: Total tokens across attention DP ranks (defaults
                to ``hidden_states.shape[0]``).
            max_num_tokens_per_gpu: Per-GPU token capacity hint (defaults to
                ``hidden_states.shape[0]``).
            num_token_non_padded: Optional ``[1]`` INT32 device count of live
                leading rows in a padded CUDA graph.

        Returns:
            Routed expert output shaped ``[tokens, hidden_size]``.
        """
        if hidden_states.ndim != 2 or hidden_states.shape[1] != self.hidden_size:
            raise ValueError(
                f"forward_routed expects [tokens, {self.hidden_size}], "
                f"got {tuple(hidden_states.shape)}"
            )
        num_tokens = hidden_states.shape[0]
        if num_tokens == 0:
            return hidden_states.new_empty((0, self.hidden_size))

        num_global = num_tokens if num_global_tokens is None else num_global_tokens
        max_tokens = (
            num_tokens if max_num_tokens_per_gpu is None else max_num_tokens_per_gpu
        )
        router_logits = self._compute_router_logits(hidden_states)
        topk_output = _route_live_rows(
            self.topk, hidden_states, router_logits, num_token_non_padded
        )
        routed_input, _ = self.routed_expert_down_proj(hidden_states)
        routed_latent = self.experts(
            hidden_states=routed_input,
            topk_output=topk_output,
            num_global_tokens=num_global,
            max_num_tokens_per_gpu=max_tokens,
            routing_staged=False,
        )
        if self.latent_reduce is not None:
            routed_latent = self.latent_reduce(routed_latent)
        routed_latent = self.routed_expert_norm(routed_latent)
        routed_output, _ = self.routed_expert_up_proj(routed_latent)
        return routed_output

    def forward_shared(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Run the shared expert on the normed post-mixer read.

        Args:
            hidden_states: Normed post-mixer activations ``[tokens, hidden_size]``.

        Returns:
            Shared expert output shaped ``[tokens, hidden_size]``.
        """
        if self.shared_experts is None:
            raise RuntimeError(
                "forward_shared called on ShortcutLatentMoE without shared_experts"
            )
        if hidden_states.ndim != 2 or hidden_states.shape[1] != self.hidden_size:
            raise ValueError(
                f"forward_shared expects [tokens, {self.hidden_size}], "
                f"got {tuple(hidden_states.shape)}"
            )
        return self.shared_experts(hidden_states)

    def forward(
        self,
        routed_hidden_states: torch.Tensor,
        shared_hidden_states: torch.Tensor,
        *,
        num_global_tokens: int | None = None,
        max_num_tokens_per_gpu: int | None = None,
        num_token_non_padded: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run both branches and return ``(routed_output, shared_output)``."""
        routed_output = self.forward_routed(
            routed_hidden_states,
            num_global_tokens=num_global_tokens,
            max_num_tokens_per_gpu=max_num_tokens_per_gpu,
            num_token_non_padded=num_token_non_padded,
        )
        shared_output = self.forward_shared(shared_hidden_states)
        return routed_output, shared_output


__all__ = ["ShortcutLatentMoE"]
