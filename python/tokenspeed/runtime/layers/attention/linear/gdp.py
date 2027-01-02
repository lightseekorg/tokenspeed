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

"""Mistral Gated DeltaProduct (GDP) linear-attention mixer module.

Implements the linear-attention mixer used by NemoChonk Flash and Nano.
Each real token applies one log-decay (optionally clamped at
``decay_lower_bound``), ``num_householder`` rank-1 delta-rule updates with
L2-normalized keys and FP32-sigmoid betas, one L2-normalized query readout,
post-gate grouped RMSNorm (``norm_before_gate=False``), and output projection
``wo``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn

from tokenspeed.runtime.layers.attention.linear.layernorm_gated import (
    RMSNorm as RMSNormGated,
)
from tokenspeed.runtime.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from tokenspeed.runtime.layers.quantization.base_config import QuantizationConfig
from tokenspeed.runtime.model_loader.weight_utils import sharded_weight_loader
from tokenspeed.runtime.utils.common import add_prefix, set_weight_attrs

if TYPE_CHECKING:
    from tokenspeed.runtime.execution.context import ForwardContext


class MistralGDPAttention(nn.Module):
    """Mistral Gated DeltaProduct (GDP) linear-attention mixer.

    Takes normed hidden states ``[T, hidden_size]`` and returns
    ``[T, hidden_size]`` after ``wo``. Convolution and recurrent state live in
    the linear-attention cache fields of ``ctx.token_to_kv_pool``.

    Checkpoint tensor to module parameter mapping (per layer ``layers.<N>``):

    * ``layers.<N>.attention.wq.*`` -> ``wqkv_gate.*`` (shard ``0``)
    * ``layers.<N>.attention.wk.*`` -> ``wqkv_gate.*`` (shard ``1``, head-major ``[H, n, Dk]``)
    * ``layers.<N>.attention.wv.*`` -> ``wqkv_gate.*`` (shard ``2``, head-major ``[HV, n, Dv]``)
    * ``layers.<N>.attention.wo_gate.*`` -> ``wqkv_gate.*`` (shard ``3``)
    * ``layers.<N>.attention.w_decay.weight`` -> ``w_decay_beta.weight`` (shard ``0``, BF16 unquantized)
    * ``layers.<N>.attention.w_beta.weight`` -> ``w_decay_beta.weight`` (shard ``1``, BF16 unquantized, head-major ``[HV, n]``)
    * ``layers.<N>.attention.q_conv1d.weight`` -> ``conv1d.weight`` (shard ``0``)
    * ``layers.<N>.attention.k_conv1d.weight`` -> ``conv1d.weight`` (shard ``1``)
    * ``layers.<N>.attention.v_conv1d.weight`` -> ``conv1d.weight`` (shard ``2``)
    * ``layers.<N>.attention.decay.A_log`` -> ``A_log`` (sharded on dim 0, FP32)
    * ``layers.<N>.attention.decay.dt_bias`` -> ``dt_bias`` (sharded on dim 0, FP32)
    * ``layers.<N>.attention.o_norm.weight`` -> ``o_norm.weight`` (sharded on dim 0, per-channel ``[HV * Dv]``)
    * ``layers.<N>.attention.wo.*`` -> ``wo.*``

    Args:
        hidden_size: Model hidden dimension.
        num_k_heads: Total query/key head count across TP ranks.
        num_v_heads: Total value head count across TP ranks.
        head_k_dim: Key/query head dimension (128 on NemoChonk).
        head_v_dim: Value head dimension and output norm group size (64 on NemoChonk).
        conv_kernel_size: Causal 1D depthwise convolution kernel width (4 on NemoChonk).
        num_householder: Number of Householder delta updates per real token (3 on NemoChonk).
        decay_lower_bound: Minimum log-decay clamp (-20.0 on Flash, None on Nano).
        rms_norm_eps: Epsilon for the gated output RMSNorm.
        layer_id: 0-based global layer index for cache pool lookup.
        tp_rank: Linear-attention tensor-parallel rank.
        tp_size: Linear-attention tensor-parallel world size.
        tp_group: Linear-attention tensor-parallel rank group, or None for TP=1.
        reduce_results: Whether ``wo`` all-reduces its output across ``tp_group``.
        quant_config: Quantization config for ``wqkv_gate`` and ``wo`` (``w_decay_beta``
            and ``conv1d`` remain unquantized).
        params_dtype: Parameter dtype for projections, conv1d, and ``o_norm``.
            ``w_decay_beta`` stays BF16; ``A_log`` and ``dt_bias`` stay FP32.
        prefix: Layer name prefix for quantization and weight loading.
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        num_k_heads: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        conv_kernel_size: int,
        num_householder: int,
        decay_lower_bound: float | None,
        rms_norm_eps: float,
        layer_id: int,
        tp_rank: int,
        tp_size: int,
        tp_group: tuple[int, ...] | None,
        reduce_results: bool,
        quant_config: QuantizationConfig | None = None,
        params_dtype: torch.dtype | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if num_householder <= 0:
            raise ValueError(f"num_householder must be positive, got {num_householder}")
        if tp_size <= 0:
            raise ValueError(f"tp_size must be positive, got {tp_size}")
        if num_k_heads % tp_size or num_v_heads % tp_size:
            raise ValueError(
                f"GDP heads (k={num_k_heads}, v={num_v_heads}) must be "
                f"divisible by tp_size={tp_size}"
            )
        if num_v_heads % num_k_heads:
            raise ValueError(
                f"num_v_heads={num_v_heads} must be a multiple of "
                f"num_k_heads={num_k_heads}"
            )

        self.hidden_size = hidden_size
        self.num_k_heads = num_k_heads
        self.num_v_heads = num_v_heads
        self.head_k_dim = head_k_dim
        self.head_v_dim = head_v_dim
        self.conv_kernel_size = conv_kernel_size
        self.num_householder = num_householder
        self.decay_lower_bound = decay_lower_bound
        self.rms_norm_eps = rms_norm_eps
        self.layer_id = layer_id
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        self.tp_group = tp_group
        self.prefix = prefix

        self.local_k_heads = num_k_heads // tp_size
        self.local_v_heads = num_v_heads // tp_size

        self.q_dim = num_k_heads * head_k_dim
        self.k_dim = num_k_heads * num_householder * head_k_dim
        self.v_dim = num_v_heads * num_householder * head_v_dim
        self.output_dim = num_v_heads * head_v_dim
        self.conv_dim = self.q_dim + self.k_dim + self.v_dim

        self.local_q_dim = self.q_dim // tp_size
        self.local_k_dim = self.k_dim // tp_size
        self.local_v_dim = self.v_dim // tp_size
        self.local_output_dim = self.output_dim // tp_size
        self.local_conv_dim = self.conv_dim // tp_size

        # Packed q, k, v, and output-gate projection: one GEMM reads the normed input once.
        self.wqkv_gate = MergedColumnParallelLinear(
            input_size=hidden_size,
            output_sizes=[self.q_dim, self.k_dim, self.v_dim, self.output_dim],
            bias=False,
            params_dtype=params_dtype,
            quant_config=quant_config,
            tp_rank=tp_rank,
            tp_size=tp_size,
            tp_group=tp_group,
            prefix=add_prefix("wqkv_gate", prefix),
        )

        # Decay and beta projections stay unquantized BF16 (small per-head output width).
        self.w_decay_beta = MergedColumnParallelLinear(
            input_size=hidden_size,
            output_sizes=[num_v_heads, num_v_heads * num_householder],
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=None,
            tp_rank=tp_rank,
            tp_size=tp_size,
            tp_group=tp_group,
            prefix=add_prefix("w_decay_beta", prefix),
        )

        # Stacked q_conv1d | k_conv1d | v_conv1d weights: [local_conv_dim, kernel].
        self.conv1d = MergedColumnParallelLinear(
            input_size=conv_kernel_size,
            output_sizes=[self.q_dim, self.k_dim, self.v_dim],
            bias=False,
            params_dtype=params_dtype,
            quant_config=None,
            tp_rank=tp_rank,
            tp_size=tp_size,
            tp_group=tp_group,
            prefix=add_prefix("conv1d", prefix),
        )

        self.A_log = nn.Parameter(torch.empty(self.local_v_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(
            torch.empty(self.local_v_heads, dtype=torch.float32)
        )
        set_weight_attrs(
            self.A_log,
            {"weight_loader": sharded_weight_loader(0, tp_rank)},
        )
        set_weight_attrs(
            self.dt_bias,
            {"weight_loader": sharded_weight_loader(0, tp_rank)},
        )

        # Post-gate grouped RMSNorm: norm(x * silu(gate)) with group_size=head_v_dim
        # and per-channel weight [local_v_heads * head_v_dim].
        self.o_norm = RMSNormGated(
            self.local_output_dim,
            eps=rms_norm_eps,
            group_size=head_v_dim,
            norm_before_gate=False,
            sigmoid_gate=False,
            dtype=params_dtype,
        )
        set_weight_attrs(
            self.o_norm.weight,
            {"weight_loader": sharded_weight_loader(0, tp_rank)},
        )

        self.wo = RowParallelLinear(
            input_size=self.output_dim,
            output_size=hidden_size,
            bias=False,
            input_is_parallel=True,
            reduce_results=reduce_results,
            params_dtype=params_dtype,
            quant_config=quant_config,
            tp_rank=tp_rank,
            tp_size=tp_size,
            tp_group=tp_group,
            prefix=add_prefix("wo", prefix),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        ctx: ForwardContext,
    ) -> torch.Tensor:
        """Run GDP projections, causal conv1d, recurrent scan, gated norm, and ``wo``.

        Args:
            hidden_states: Normed input activations shaped ``[T, hidden_size]``.
            ctx: Forward execution context carrying ``attn_backend``,
                ``token_to_kv_pool``, ``forward_mode``, and ``bs``.

        Returns:
            Output tensor shaped ``[T, hidden_size]``.
        """
        seq_len = hidden_states.shape[0]
        qkv_gate, _ = self.wqkv_gate(hidden_states)
        mixed_qkv, gate = qkv_gate.split(
            [self.local_conv_dim, self.local_output_dim], dim=-1
        )
        decay_beta_in = (
            hidden_states
            if hidden_states.dtype == self.w_decay_beta.weight.dtype
            else hidden_states.to(self.w_decay_beta.weight.dtype)
        )
        decay_beta, _ = self.w_decay_beta(decay_beta_in)
        if decay_beta.dtype != mixed_qkv.dtype:
            # The gates share the q/k/v dtype: the ReplaySSM payload (written by
            # the conv update) holds both, and verify and commit read the same rows.
            decay_beta = decay_beta.to(mixed_qkv.dtype)
        a, b = decay_beta.split(
            [self.local_v_heads, self.local_v_heads * self.num_householder], dim=-1
        )

        core_attn_out = ctx.attn_backend.forward(
            q=None,
            k=None,
            v=None,
            layer=None,
            token_to_kv_pool=ctx.token_to_kv_pool,
            forward_mode=ctx.forward_mode,
            bs=ctx.bs,
            mixed_qkv=mixed_qkv,
            conv_weights=self.conv1d.weight,
            bias=None,
            activation="silu",
            key_dim=self.q_dim,
            value_dim=self.output_dim,
            attention_tp_size=self.tp_size,
            head_k_dim=self.head_k_dim,
            head_v_dim=self.head_v_dim,
            num_householder=self.num_householder,
            lower_bound=self.decay_lower_bound,
            a=a,
            b=b,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            layer_id=self.layer_id,
            seq_len=seq_len,
            z=gate,
            output_norm=None,
        )

        normed = self.o_norm(
            core_attn_out.reshape(seq_len, self.local_output_dim), gate
        )
        output, _ = self.wo(normed)
        return output
