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

"""Inference-only GLM-5.3-Flash modeling.

The checkpoint alternates Kimi Delta Attention (KDA) and sparse MLA layers,
uses multi-stream hyper-connections (mHC) around attention and FFN, and scores
the sparse MLA history through a compressed kpool index. This file owns the
vision tower and text parameter hierarchy. The DSA backend owns KPool planning,
cache updates, and sparse-history selection; modeling supplies the learned
indexer projections and consumes the resulting generic DSA metadata.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from typing import Protocol

import torch
import torch.nn.functional as F
from tokenspeed_kernel.ops.activation.triton import rmsnorm_gated_sigmoid
from tokenspeed_kernel.ops.attention.prologue import KVCacheFormat, LatentKVCache
from tokenspeed_kernel.ops.gemm import mm as kernel_mm
from tokenspeed_kernel.ops.gemm import (
    mv_gate_rmsnorm_gated_sigmoid,
    mv_gate_rmsnorm_gated_sigmoid_supported,
)
from tokenspeed_kernel.ops.model.glm53_flash.monokernel import (
    Glm53FlashDsaCaches,
    Glm53FlashDsaFront,
)
from tokenspeed_kernel.ops.residual import (
    mhc_post,
    mhc_pre,
    try_mhc_pre_quantize_fp8,
)
from tokenspeed_kernel.ops.transform import hadamard_transform
from tokenspeed_kernel.platform import pdl_enabled
from torch import nn

from tokenspeed.runtime.configs.glm53_flash_config import (
    Glm53FlashConfig,
    Glm53FlashTextConfig,
    Glm53FlashVisionConfig,
)
from tokenspeed.runtime.distributed.comm_manager import CommManager
from tokenspeed.runtime.distributed.comm_ops import (
    acquire_all_reduce_outputs,
    all_reduce,
    all_reduce_mhc_post,
    can_acquire_all_reduce_outputs,
)
from tokenspeed.runtime.distributed.mapping import Group, Mapping
from tokenspeed.runtime.execution.breakable_cuda_graph import (
    break_point,
    current_valid_rows,
)
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.layers.attention.backends.hybrid.linear import (
    HybridLinearAttnBackend,
)
from tokenspeed.runtime.layers.attention.dcp.placement import CachePlacement
from tokenspeed.runtime.layers.attention.dsa.utils import DsaPrefillTopK
from tokenspeed.runtime.layers.attention.kernel_page_sizes import DSA_SPARSE_PAGE_SIZE
from tokenspeed.runtime.layers.attention.kv_cache.hybrid_glm53_flash import (
    HybridGlm53FlashTokenToKVPool,
)
from tokenspeed.runtime.layers.attention.mm_encoder_attention import VisionAttention
from tokenspeed.runtime.layers.conv import Conv2dLayer, Conv3dLayer
from tokenspeed.runtime.layers.dense.fp8 import (
    GroupFp8Rows,
    apply_on_rows,
    takes_group_fp8_rows,
)
from tokenspeed.runtime.layers.dense.unquant import UnquantizedLinearMethod
from tokenspeed.runtime.layers.layernorm import FusedRMSNorm, LayerNorm, RMSNorm
from tokenspeed.runtime.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from tokenspeed.runtime.layers.mlp import GatedMLP, gated_activation
from tokenspeed.runtime.layers.moe import (
    ExpertCheckpointSchema,
    MoELayer,
    build_moe_checkpoint_loader,
)
from tokenspeed.runtime.layers.moe.block import MoEBlock, MoEBlockFusion
from tokenspeed.runtime.layers.moe.topk import TopK
from tokenspeed.runtime.layers.moe.utils import RoutingMethodType
from tokenspeed.runtime.layers.quantization.base_config import QuantizationConfig
from tokenspeed.runtime.layers.quantization.mxfp4 import (
    preprocess_mxfp4_checkpoint_weights,
)
from tokenspeed.runtime.layers.rotary_embedding import get_rope
from tokenspeed.runtime.layers.vocab_parallel_embedding import VocabParallelEmbedding
from tokenspeed.runtime.model_loader.weight_utils import (
    bind_or_copy,
    default_weight_loader,
    sharded_weight_loader,
)
from tokenspeed.runtime.models.base import BaseCausalLM
from tokenspeed.runtime.models.deepseek_v3 import (
    DeepseekV3AttentionMLA,
    MoEGate,
    absorb_mla_kv_b_proj,
)
from tokenspeed.runtime.models.glm5 import (
    GlmDsaDecodeTopK,
    GlmDsaIndexer,
    GlmMoeDsaAttention,
    load_fused_indexer_projection,
)
from tokenspeed.runtime.models.glm53_flash_monokernel import (
    Glm53FlashFfnMonokernelLayer,
    Glm53FlashMonokernel,
    monokernel_layer_ids,
)
from tokenspeed.runtime.multimodal.embedder import (
    EncoderSpec,
    VisionEmbedder,
)
from tokenspeed.runtime.multimodal.inputs import (
    Modality,
    MultimodalDataItem,
)
from tokenspeed.runtime.utils import add_prefix
from tokenspeed.runtime.utils.cuda_stream import StreamFork

# ===----------------------------------------------------------------------=== #
# Multimodal vision path
# ===----------------------------------------------------------------------=== #


class Glm53FlashVisionPatchEmbed(nn.Module):
    def __init__(self, config: Glm53FlashVisionConfig) -> None:
        super().__init__()
        self.in_channels = config.in_channels
        self.temporal_patch_size = config.temporal_patch_size
        self.patch_size = config.patch_size
        kernel_size = (
            self.temporal_patch_size,
            self.patch_size,
            self.patch_size,
        )
        self.proj = Conv3dLayer(
            config.in_channels,
            config.hidden_size,
            kernel_size=kernel_size,
            stride=kernel_size,
        )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        pixel_values = pixel_values.reshape(
            -1,
            self.in_channels,
            self.temporal_patch_size,
            self.patch_size,
            self.patch_size,
        )
        return self.proj(pixel_values.to(self.proj.weight.dtype)).flatten(1)


class Glm53FlashVisionRotaryEmbedding(nn.Module):
    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, position_ids: torch.Tensor) -> torch.Tensor:
        return (position_ids.unsqueeze(-1) * self.inv_freq).flatten(1)


class Glm53FlashVisionMLP(nn.Module):
    def __init__(self, config: Glm53FlashVisionConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(
            config.hidden_size,
            config.intermediate_size,
            bias=config.attention_bias,
        )
        self.up_proj = nn.Linear(
            config.hidden_size,
            config.intermediate_size,
            bias=config.attention_bias,
        )
        self.down_proj = nn.Linear(
            config.intermediate_size,
            config.hidden_size,
            bias=config.attention_bias,
        )
        self.swiglu_limit = config.swiglu_limit

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(hidden_states)
        up = self.up_proj(hidden_states)
        if self.swiglu_limit is not None:
            gate = gate.clamp(max=self.swiglu_limit)
            up = up.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
        return self.down_proj(F.silu(gate) * up)


class Glm53FlashVisionBlock(nn.Module):
    def __init__(
        self,
        config: Glm53FlashVisionConfig,
        mapping: Mapping,
        prefix: str,
        mm_attention_backend: str | None,
    ) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.norm2 = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        head_dim = config.hidden_size // config.num_heads
        self.attn = VisionAttention(
            embed_dim=config.hidden_size,
            num_heads=config.num_heads,
            head_size=head_dim,
            mapping=mapping,
            quant_config=None,
            prefix=add_prefix("attn", prefix),
            qkv_bias=config.attention_bias,
            proj_bias=config.attention_bias,
            mm_attention_backend=mm_attention_backend,
        )
        self.attn.q_norm = nn.RMSNorm(head_dim, eps=config.rms_norm_eps)
        self.attn.k_norm = nn.RMSNorm(head_dim, eps=config.rms_norm_eps)
        self.mlp = Glm53FlashVisionMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        max_seqlen: int,
    ) -> torch.Tensor:
        attention_output = self.attn(
            self.norm1(hidden_states),
            cu_seqlens=cu_seqlens,
            position_embeddings=(cos, sin),
            max_seqlen=max_seqlen,
        )
        if attention_output.dim() == 3:
            attention_output = attention_output.squeeze(0)
        hidden_states = hidden_states + attention_output
        return hidden_states + self.mlp(self.norm2(hidden_states))


class Glm53FlashVisionPatchMerger(nn.Module):
    def __init__(self, config: Glm53FlashVisionConfig) -> None:
        super().__init__()
        dim = config.out_hidden_size
        context_dim = config.projection_intermediate_size
        self.proj = nn.Linear(dim, dim, bias=False)
        self.post_projection_norm = nn.LayerNorm(dim)
        self.gate_proj = nn.Linear(dim, context_dim, bias=False)
        self.up_proj = nn.Linear(dim, context_dim, bias=False)
        self.down_proj = nn.Linear(context_dim, dim, bias=False)
        self.swiglu_limit = config.swiglu_limit

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = F.gelu(self.post_projection_norm(self.proj(hidden_states)))
        gate = self.gate_proj(hidden_states)
        up = self.up_proj(hidden_states)
        if self.swiglu_limit is not None:
            gate = gate.clamp(max=self.swiglu_limit)
            up = up.clamp(min=-self.swiglu_limit, max=self.swiglu_limit)
        return self.down_proj(F.silu(gate) * up)


class Glm53FlashVision(nn.Module):
    """GLM-OCR-style vision tower with the GLM-5.3-Flash merger width."""

    def __init__(
        self,
        config: Glm53FlashVisionConfig,
        mapping: Mapping,
        prefix: str = "",
        mm_attention_backend: str | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.spatial_merge_size = config.spatial_merge_size
        self.patch_embed = Glm53FlashVisionPatchEmbed(config)
        head_dim = config.hidden_size // config.num_heads
        self.rotary_pos_emb = Glm53FlashVisionRotaryEmbedding(head_dim // 2)
        self.blocks = nn.ModuleList(
            [
                Glm53FlashVisionBlock(
                    config,
                    mapping,
                    prefix=add_prefix(f"blocks.{layer_id}", prefix),
                    mm_attention_backend=mm_attention_backend,
                )
                for layer_id in range(config.depth)
            ]
        )
        self.post_layernorm = nn.RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.downsample = Conv2dLayer(
            config.hidden_size,
            config.out_hidden_size,
            kernel_size=config.spatial_merge_size,
            stride=config.spatial_merge_size,
            disable_linear=False,
        )
        self.merger = Glm53FlashVisionPatchMerger(config)

    @property
    def dtype(self) -> torch.dtype:
        return self.patch_embed.proj.weight.dtype

    @property
    def device(self) -> torch.device:
        return self.patch_embed.proj.weight.device

    def _position_ids(self, grid_thw: torch.Tensor) -> torch.Tensor:
        position_ids = []
        merge = self.spatial_merge_size
        for temporal, height, width in grid_thw.tolist():
            if height % merge or width % merge:
                raise ValueError(
                    "GLM-5.3-Flash vision grid height and width must be divisible "
                    f"by spatial_merge_size={merge}"
                )
            h_ids, w_ids = torch.meshgrid(
                torch.arange(height, device=self.device),
                torch.arange(width, device=self.device),
                indexing="ij",
            )
            block_shape = (height // merge, merge, width // merge, merge)
            h_ids = h_ids.reshape(block_shape).transpose(1, 2).flatten()
            w_ids = w_ids.reshape(block_shape).transpose(1, 2).flatten()
            position_ids.append(torch.stack((h_ids, w_ids), dim=-1).repeat(temporal, 1))
        return torch.cat(position_ids, dim=0)

    def forward(
        self,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor,
    ) -> torch.Tensor:
        grid_thw = grid_thw.to(device=self.device)
        hidden_states = self.patch_embed(
            pixel_values.to(device=self.device, dtype=self.dtype)
        )
        expected_tokens = int(torch.prod(grid_thw, dim=1).sum().item())
        if hidden_states.shape[0] != expected_tokens:
            raise ValueError(
                "GLM-5.3-Flash vision grid describes "
                f"{expected_tokens} patches, got {hidden_states.shape[0]}"
            )
        frame_lengths = torch.repeat_interleave(
            grid_thw[:, 1] * grid_thw[:, 2],
            grid_thw[:, 0],
        )
        cu_seqlens = F.pad(
            frame_lengths.cumsum(dim=0, dtype=torch.int32),
            (1, 0),
            value=0,
        )
        max_seqlen = int(frame_lengths.max().item())
        rotary = self.rotary_pos_emb(self._position_ids(grid_thw))
        rotary = torch.cat((rotary, rotary), dim=-1)
        cos = rotary.cos()
        sin = rotary.sin()
        for block in self.blocks:
            hidden_states = block(
                hidden_states,
                cu_seqlens,
                cos,
                sin,
                max_seqlen,
            )
        hidden_states = self.post_layernorm(hidden_states)
        merge = self.spatial_merge_size
        hidden_states = hidden_states.reshape(-1, merge, merge, hidden_states.shape[-1])
        hidden_states = hidden_states.permute(0, 3, 1, 2)
        hidden_states = self.downsample(hidden_states).flatten(1)
        return self.merger(hidden_states)

    def make_warmup_items(self) -> list[MultimodalDataItem]:
        """Build one image on the tower's native grid."""
        side = self.config.image_size // self.config.patch_size
        return [
            MultimodalDataItem(
                modality=Modality.IMAGE,
                feature=torch.zeros(
                    side * side,
                    self.patch_embed.proj.weight[0].numel(),
                    dtype=self.dtype,
                ),
                model_specific_data={"image_grid_thw": torch.tensor([[1, side, side]])},
            )
        ]

    def embed_media(self, items: list[MultimodalDataItem]) -> torch.Tensor:
        if not items:
            return torch.empty(
                (0, self.config.out_hidden_size),
                dtype=self.dtype,
                device=self.device,
            )
        pixel_values = torch.cat(
            [item.feature.to(self.device, non_blocking=True) for item in items],
            dim=0,
        )
        grids = []
        for item in items:
            if item.modality == Modality.VIDEO:
                grids.append(item.video_grid_thw)
            else:
                grids.append(item.image_grid_thw)
        return self(pixel_values, torch.cat(grids, dim=0))


# ===----------------------------------------------------------------------=== #
# Text model
# ===----------------------------------------------------------------------=== #


@dataclass(frozen=True)
class Glm53FlashIndexerOutput:
    query: torch.Tensor
    key: torch.Tensor
    weights: torch.Tensor
    gate: torch.Tensor


class Glm53FlashMoE(MoEBlock):
    """DeepSeek routing with GLM-5.3-Flash's clamped SwiGLU experts.

    An MXFP4 checkpoint's shared expert runs inside the routed experts'
    launch where the selected kernel takes it (the gfx950 A4W4 MoE); other
    checkpoints and kernels keep the separate shared expert.
    """

    def __init__(
        self,
        config: Glm53FlashTextConfig,
        mapping: Mapping,
        quant_config: QuantizationConfig | None = None,
        layer_index: int = -1,
        prefix: str = "",
        alt_stream: torch.cuda.Stream | None = None,
    ) -> None:
        if mapping.moe.ep_size > config.n_routed_experts:
            raise ValueError(
                f"EP size {mapping.moe.ep_size} is greater than the number of "
                f"experts {config.n_routed_experts}."
            )
        # BF16 logits, as in the fused router and the decode monokernel.
        gate = MoEGate(
            config=config, prefix=add_prefix("gate", prefix), float32_logits=False
        )
        experts = MoELayer(
            top_k=config.num_experts_per_tok,
            num_experts=config.n_routed_experts,
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            quant_config=quant_config,
            layer_index=layer_index,
            prefix=prefix,
            tp_rank=mapping.moe.tp_rank,
            tp_size=mapping.moe.tp_size,
            ep_rank=mapping.moe.ep_rank,
            ep_size=mapping.moe.ep_size,
            activation="swiglu",
            activation_alpha=1.0,
            swiglu_limit=config.swiglu_limit,
            routing_config={
                "n_group": config.n_group,
                "topk_group": config.topk_group,
                "routed_scaling_factor": config.routed_scaling_factor,
                "normalize_topk_weights": config.norm_topk_prob,
                "correction_bias": gate.e_score_correction_bias,
                "routing_method_type": RoutingMethodType.DeepSeekV3,
            },
        )
        topk = TopK(
            top_k=config.num_experts_per_tok,
            renormalize=config.norm_topk_prob,
            use_grouped_topk=True,
            num_expert_group=config.n_group,
            num_fused_shared_experts=0,
            topk_group=config.topk_group,
            correction_bias=gate.e_score_correction_bias,
            routed_scaling_factor=config.routed_scaling_factor,
            output_format=experts.topk_output_format,
            router_bias_space="score",
        )
        shared_experts = GatedMLP.tensor_parallel(
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size * config.n_shared_experts,
            activation=gated_activation(config.hidden_act, config.swiglu_limit),
            tp_rank=mapping.moe.tp_ep_rank,
            tp_size=mapping.moe.tp_ep_size,
            tp_group=mapping.moe.tp_ep_group,
            reduce_results=False,
            fusions=(),
            quant_config=quant_config,
            prefix=add_prefix("shared_experts", prefix),
        )
        super().__init__(
            gate,
            topk,
            experts,
            shared_experts,
            alt_stream,
            fusions=(
                MoEBlockFusion.FINALIZE_ADD_SHARED,
                MoEBlockFusion.ROUTER_TOPK,
                MoEBlockFusion.SHARED_EXPERT_IN_ROUTED,
                MoEBlockFusion.SHARED_ADD_IN_ALLREDUCE,
            ),
        )


class _Glm53FlashMergedColumnParallelLinear(MergedColumnParallelLinear):
    """Merged TP projection with selected output shards replicated."""

    def __init__(
        self,
        input_size: int,
        output_sizes: list[int],
        replicated_shard_ids: tuple[int, ...],
        tp_size: int,
        **kwargs,
    ) -> None:
        self.replicated_shard_ids = set(replicated_shard_ids)
        merged_output_sizes = output_sizes.copy()
        for shard_id in self.replicated_shard_ids:
            merged_output_sizes[shard_id] *= tp_size
        super().__init__(input_size, merged_output_sizes, tp_size=tp_size, **kwargs)

    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: int | None = None,
    ) -> None:
        tp_rank = self.tp_rank
        if loaded_shard_id in self.replicated_shard_ids:
            self.tp_rank = 0
        try:
            super().weight_loader(param, loaded_weight, loaded_shard_id)
        finally:
            self.tp_rank = tp_rank

    def weight_loader_v2(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: int | None = None,
    ) -> None:
        tp_rank = self.tp_rank
        if loaded_shard_id in self.replicated_shard_ids:
            self.tp_rank = 0
        try:
            super().weight_loader_v2(param, loaded_weight, loaded_shard_id)
        finally:
            self.tp_rank = tp_rank


class Glm53FlashKDA(nn.Module):
    """Kimi Delta Attention with the GLM-5.3-Flash checkpoint parameter names."""

    def __init__(
        self,
        config: Glm53FlashTextConfig,
        mapping: Mapping,
        layer_id: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.mapping = mapping
        self.layer_id = layer_id
        linear = config.linear_attn_config
        self.num_heads = linear["num_heads"]
        self.head_dim = linear["head_dim"]
        self.conv_size = linear["short_conv_kernel_size"]
        self.lower_bound = linear["gate_lower_bound"]

        tp_rank = mapping.linear_attn.tp_rank
        tp_size = mapping.linear_attn.tp_size
        tp_group = mapping.linear_attn.tp_group
        self.local_num_heads = self.num_heads // tp_size
        projection_size = self.num_heads * self.head_dim
        local_projection_size = self.local_num_heads * self.head_dim

        self.fused_qkvbfg_a_proj = _Glm53FlashMergedColumnParallelLinear(
            config.hidden_size,
            [
                projection_size,
                projection_size,
                projection_size,
                self.num_heads,
                self.head_dim,
                self.head_dim,
            ],
            replicated_shard_ids=(4, 5),
            bias=False,
            quant_config=quant_config,
            tp_rank=tp_rank,
            tp_size=tp_size,
            tp_group=tp_group,
            prefix=add_prefix("fused_qkvbfg_a_proj", prefix),
        )
        self.fused_qkvbfg_a_split_sizes = (
            3 * local_projection_size,
            self.local_num_heads,
            self.head_dim,
            self.head_dim,
        )
        self.f_b_proj = ColumnParallelLinear(
            self.head_dim,
            projection_size,
            bias=False,
            quant_config=quant_config,
            tp_rank=tp_rank,
            tp_size=tp_size,
            tp_group=tp_group,
            prefix=add_prefix("f_b_proj", prefix),
        )
        self.g_b_proj = ColumnParallelLinear(
            self.head_dim,
            projection_size,
            bias=False,
            quant_config=quant_config,
            tp_rank=tp_rank,
            tp_size=tp_size,
            tp_group=tp_group,
            prefix=add_prefix("g_b_proj", prefix),
        )

        self.q_conv1d_weight = nn.Parameter(
            torch.zeros(local_projection_size, 1, self.conv_size)
        )
        self.k_conv1d_weight = nn.Parameter(
            torch.zeros(local_projection_size, 1, self.conv_size)
        )
        self.v_conv1d_weight = nn.Parameter(
            torch.zeros(local_projection_size, 1, self.conv_size)
        )
        for weight in (
            self.q_conv1d_weight,
            self.k_conv1d_weight,
            self.v_conv1d_weight,
        ):
            weight.weight_loader = sharded_weight_loader(0, tp_rank)

        self.A_log = nn.Parameter(
            torch.zeros(self.local_num_heads, dtype=torch.float32)
        )
        head_start = tp_rank * self.local_num_heads

        def load_a_log(param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
            flat = loaded_weight.reshape(-1)
            param.data.copy_(flat[head_start : head_start + self.local_num_heads])

        self.A_log.weight_loader = load_a_log
        self.dt_bias = nn.Parameter(
            torch.zeros(local_projection_size, dtype=torch.float32)
        )
        self.dt_bias.weight_loader = sharded_weight_loader(0, tp_rank)
        self.conv_weights: torch.Tensor | None = None
        self._conv_weight_versions = (-1, -1, -1)

        self.o_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.o_proj = RowParallelLinear(
            projection_size,
            config.hidden_size,
            bias=False,
            reduce_results=False,
            quant_config=quant_config,
            tp_rank=tp_rank,
            tp_size=tp_size,
            tp_group=tp_group,
            prefix=add_prefix("o_proj", prefix),
        )

    def fuse_conv_weights(self) -> None:
        # Written in place on a re-run (live weight update): captured CUDA
        # graphs hold the bank's address.
        self.conv_weights = bind_or_copy(
            self.conv_weights,
            torch.cat(
                (
                    self.q_conv1d_weight,
                    self.k_conv1d_weight,
                    self.v_conv1d_weight,
                ),
                dim=0,
            ).squeeze(1),
        )
        self._conv_weight_versions = (
            self.q_conv1d_weight._version,
            self.k_conv1d_weight._version,
            self.v_conv1d_weight._version,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        ctx: ForwardContext,
        comm_manager: CommManager,
        out: torch.Tensor | None,
    ) -> torch.Tensor:
        """``out``: optional ``[tokens, hidden]`` destination of the output
        projection, such as producer-direct all-reduce memory."""
        if hidden_states.shape[0] == 0:
            return hidden_states

        projected = self.fused_qkvbfg_a_proj(hidden_states)[0]
        mixed_qkv, beta, f_a, g_a = projected.split(
            self.fused_qkvbfg_a_split_sizes,
            dim=-1,
        )
        # Decode rows project the output gate inside the gated norm's launch.
        gate_in_norm = self._output_norm_projects_gate(g_a)
        output_gate = None if gate_in_norm else self.g_b_proj(g_a)[0]
        # The KDA backend reads q, k and v as strided views of the projection
        # rows in every mode, so no packed copy is made.
        conv_versions = (
            self.q_conv1d_weight._version,
            self.k_conv1d_weight._version,
            self.v_conv1d_weight._version,
        )
        if self.conv_weights is None or conv_versions != self._conv_weight_versions:
            self.fuse_conv_weights()
        conv_weights = self.conv_weights

        num_tokens = hidden_states.shape[0]
        projection_size = self.num_heads * self.head_dim
        core_output = ctx.attn_backend.forward(
            q=None,
            k=None,
            v=None,
            layer=None,
            token_to_kv_pool=ctx.token_to_kv_pool,
            forward_mode=ctx.forward_mode,
            bs=ctx.bs,
            mixed_qkv=mixed_qkv,
            conv_weights=conv_weights,
            bias=None,
            activation="silu",
            key_dim=projection_size,
            value_dim=projection_size,
            attention_tp_size=self.mapping.linear_attn.tp_size,
            head_k_dim=self.head_dim,
            head_v_dim=self.head_dim,
            f_a_out=f_a,
            f_b_weight=self.f_b_proj.weight,
            beta_raw=beta,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            lower_bound=self.lower_bound,
            layer_id=self.layer_id,
            seq_len=num_tokens,
        )
        core_output = core_output.reshape(
            num_tokens, self.local_num_heads * self.head_dim
        )
        if gate_in_norm:
            # Bit for bit the g_b_proj GEMV and the gated norm below.
            core_output = mv_gate_rmsnorm_gated_sigmoid(
                core_output.contiguous(),
                g_a,
                self.g_b_proj.weight,
                self.o_norm.weight,
                self.o_norm.variance_epsilon,
            )
        else:
            core_output = rmsnorm_gated_sigmoid(
                core_output.contiguous(),
                output_gate.contiguous(),
                self.o_norm.weight,
                self.o_norm.variance_epsilon,
                self.local_num_heads,
                self.head_dim,
                enable_pdl=pdl_enabled(),
            )
        return self.o_proj(core_output, out=out)[0]

    def _output_norm_projects_gate(self, g_a: torch.Tensor) -> bool:
        """Whether one launch can run ``g_b_proj`` on ``g_a`` and the gated
        output norm: ``g_b_proj``'s own matmul must be the GEMV that launch
        reproduces."""
        method = self.g_b_proj.quant_method
        return (
            type(method) is UnquantizedLinearMethod
            and not method.batch_invariant
            and self.g_b_proj.bias is None
            and mv_gate_rmsnorm_gated_sigmoid_supported(
                g_a, self.g_b_proj.weight, self.o_norm.weight
            )
        )


class Glm53FlashIndexer(GlmDsaIndexer):
    """DSA indexer that emits raw KPool compression inputs."""

    def __init__(
        self,
        config: Glm53FlashTextConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        nn.Module.__init__(self)
        self.index_topk = config.index_topk
        self.index_n_heads = config.index_n_heads
        self.index_head_dim = config.index_head_dim
        self.index_kpool = config.index_kpool
        self.rope_dim = config.qk_rope_head_dim
        self.softmax_scale = self.index_head_dim**-0.5
        self.weights_softmax_scale = self.softmax_scale * self.index_n_heads**-0.5

        self.wq_b = ReplicatedLinear(
            config.q_lora_rank,
            self.index_n_heads * self.index_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("wq_b", prefix),
        )
        self.wk = ReplicatedLinear(
            config.hidden_size,
            self.index_head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("wk", prefix),
        )
        self.weights_proj = ReplicatedLinear(
            config.hidden_size,
            self.index_n_heads,
            bias=False,
            quant_config=None,
            prefix=add_prefix("weights_proj", prefix),
        )
        self.wk_weights_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [self.index_head_dim, self.index_n_heads],
            bias=False,
            quant_config=None,
            prefix=add_prefix("wk_weights_proj", prefix),
        )
        self._wk_weights_proj_loaded = False
        self.k_norm = LayerNorm(self.index_head_dim, eps=1e-6)
        self.index_kpool_compress_ape = nn.Parameter(
            torch.zeros(
                self.index_kpool,
                self.index_head_dim,
                dtype=torch.float32,
            )
        )
        self.index_kpool_compress_gate = nn.Parameter(
            torch.empty(
                self.index_head_dim,
                config.hidden_size,
                dtype=torch.bfloat16,
            )
        )
        self.rotary_emb = (
            get_rope(
                self.rope_dim,
                rotary_dim=self.rope_dim,
                max_position=config.max_position_embeddings,
                base=10000.0,
                rope_scaling=None,
                is_neox_style=not config.indexer_rope_interleave,
            )
            if self.rope_dim > 0
            else None
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
    ) -> Glm53FlashIndexerOutput:
        query = self.wq_b(q_lora)[0].view(-1, self.index_n_heads, self.index_head_dim)
        if self._wk_weights_proj_loaded:
            key_weights = self.wk_weights_proj(hidden_states)[0]
            key, weights = key_weights.split(
                [self.index_head_dim, self.index_n_heads], dim=-1
            )
        else:
            key = self.wk(hidden_states)[0]
            weights = self.weights_proj(hidden_states)[0]
        key = self.k_norm(key)
        if self.rotary_emb is not None:
            query_pe, query_nope = query.split(
                [self.rope_dim, self.index_head_dim - self.rope_dim],
                dim=-1,
            )
            key_pe, key_nope = key.split(
                [self.rope_dim, self.index_head_dim - self.rope_dim],
                dim=-1,
            )
            query_pe, key_pe = self.rotary_emb(
                positions,
                query_pe,
                key_pe[:, None, :],
            )
            query = torch.cat((query_pe, query_nope), dim=-1)
            key = torch.cat((key_pe.squeeze(1), key_nope), dim=-1)
        query = hadamard_transform(
            query.contiguous(),
            scale=self.index_head_dim**-0.5,
        )
        # Through the gemm registry: the decode GEMV at decode rows.
        gate = kernel_mm(hidden_states, self.index_kpool_compress_gate)
        return Glm53FlashIndexerOutput(
            query=query,
            key=key,
            weights=weights,
            gate=gate,
        )


class Glm53FlashAttention(GlmMoeDsaAttention):
    """Sparse MLA attention with pooled index cache and FlatKV selections."""

    def __init__(
        self,
        config: Glm53FlashTextConfig,
        mapping: Mapping,
        layer_id: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        alt_stream: torch.cuda.Stream | None = None,
    ) -> None:
        DeepseekV3AttentionMLA.__init__(
            self,
            config=config,
            mapping=mapping,
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            qk_nope_head_dim=config.qk_nope_head_dim,
            qk_rope_head_dim=config.qk_rope_head_dim,
            v_head_dim=config.v_head_dim,
            q_lora_rank=config.q_lora_rank,
            kv_lora_rank=config.kv_lora_rank,
            rope_theta=10000.0,
            rope_scaling=None,
            max_position_embeddings=config.max_position_embeddings,
            quant_config=quant_config,
            layer_id=layer_id,
            prefix=prefix,
            reduce_attn_results=False,
            alt_stream=alt_stream,
            skip_rope=True,
        )
        self.q_a_layernorm = RMSNorm(config.q_lora_rank, eps=1e-6)
        self.kv_a_layernorm = RMSNorm(config.kv_lora_rank, eps=1e-6)
        self.fused_qk_layernorm = FusedRMSNorm(
            self.q_a_layernorm,
            self.kv_a_layernorm,
        )
        self.index_topk = config.index_topk
        self.index_kpool = config.index_kpool
        self.is_nextn = False
        # Every rank selects every prefill row (validated configuration).
        self.prefill_topk_tp_split = False
        self.skip_indexer_topk = config.indexer_types[layer_id] == "shared"
        # The mixin's host contract; GLM-5.3-Flash selects on the main stream.
        self.decode_topk_fork = StreamFork(None)
        self.indexer = (
            None
            if self.skip_indexer_topk
            else Glm53FlashIndexer(
                config=config,
                quant_config=quant_config,
                prefix=add_prefix("indexer", prefix),
            )
        )
        self._decode_topk_indices_buffer: torch.Tensor | None = None
        self._decode_topk_lens_buffer: torch.Tensor | None = None
        self._retired_decode_workspaces: list[torch.Tensor] = []
        self._absorbed_kv_b_version = -1

    def warmup_prefill_index_topk(
        self,
        pool: HybridGlm53FlashTokenToKVPool,
        *,
        activation_dtype: torch.dtype,
        placement: CachePlacement | None,
    ) -> None:
        """Nothing to warm: prefill rows select through the index KPool, not the
        DSA index-K scorers the mixin's warmup compiles."""

    def _prepare_absorbed_mla_weights(self) -> None:
        absorb_mla_kv_b_proj(self)
        self._absorbed_kv_b_version = self.kv_b_proj.weight._version

    def ensure_absorbed_mla_weights(self) -> None:
        """Absorb ``kv_b_proj`` into ``w_kc`` / ``w_vc`` when it has not
        been, or changed since (a re-absorption copies into the same
        tensors, so their addresses stay)."""
        if (
            self.w_kc is None
            or self._absorbed_kv_b_version != self.kv_b_proj.weight._version
        ):
            self._prepare_absorbed_mla_weights()

    @staticmethod
    def _dsa_backend(ctx: ForwardContext):
        """The DSA leaf of ``ctx``'s backend: the hybrid target wraps it
        behind its KDA sibling, the MTP draft hands it over bare."""
        if isinstance(ctx.attn_backend, HybridLinearAttnBackend):
            return ctx.attn_backend.full_attn_backend
        return ctx.attn_backend

    def monokernel_front_tensors(self, tokens: int) -> dict:
        """This layer's attention front as the previous layer's FFN launch
        runs it in its tail (``prepare_glm53_flash_ffn``'s ``dsa``), for
        decode steps of ``tokens`` tokens a request.

        Raises:
            ValueError: The layer shares another layer's selection (it has
                no indexer) or holds its indexer key and weights apart.
        """
        indexer = self.indexer
        if indexer is None or not indexer._wk_weights_proj_loaded:
            raise ValueError(
                "the DSA front runs a layer's own indexer with wk and "
                "weights_proj fused"
            )
        if self.q_a_layernorm.variance_epsilon != self.kv_a_layernorm.variance_epsilon:
            raise ValueError("the DSA front's latent norms share one epsilon")
        self.ensure_absorbed_mla_weights()
        return {
            "w_qkv": self.fused_qkv_a_proj_with_mqa.weight,
            "s_qkv": self.fused_qkv_a_proj_with_mqa.weight_scale_inv,
            "w_qn": self.q_a_layernorm.weight,
            "w_kvn": self.kv_a_layernorm.weight,
            "w_qb": self.q_b_proj.weight,
            "s_qb": self.q_b_proj.weight_scale_inv,
            "w_ik": indexer.wk_weights_proj.weight,
            "w_ig": indexer.index_kpool_compress_gate,
            "w_iq": indexer.wq_b.weight,
            "ln_w": indexer.k_norm.weight,
            "ln_b": indexer.k_norm.bias,
            "ape": indexer.index_kpool_compress_ape,
            # The absorbed key projection as [heads, kv_lora, nope] rows.
            "w_kc": self.w_kc.transpose(1, 2),
            "constants": {
                "tokens": tokens,
                "page": DSA_SPARSE_PAGE_SIZE,
                "index_rows": DSA_SPARSE_PAGE_SIZE // self.index_kpool,
                "norm_eps": self.q_a_layernorm.variance_epsilon,
                "index_eps": indexer.k_norm.variance_epsilon,
            },
        }

    def decode_front_caches(
        self, ctx: ForwardContext, rows: int
    ) -> Glm53FlashDsaCaches:
        """The caches this layer's decode step writes, as the previous
        layer's FFN launch writes them in its tail (the regular MLA
        prologue's latent rows and ``KPoolRuntime.write_decode``'s
        operands) for a decode step of ``rows`` rows."""
        backend = self._dsa_backend(ctx)
        kpool_runtime = backend.require_kpool_runtime()
        metadata = backend.forward_decode_metadata
        window = self._resolve_decode_window(ctx, metadata, total_tokens=rows)
        if window.start != 0 or window.num_tokens != rows:
            raise RuntimeError("the DSA front serves decode steps of whole rows")
        locs = backend.write_locations(self.attn_mqa, ForwardMode.DECODE)[:rows]
        target = ctx.token_to_kv_pool.kv_write_target(
            self.attn_mqa.layer_id, locs, None
        )
        if (
            not isinstance(target, LatentKVCache)
            or target.format is not KVCacheFormat.FP8
            or target.sanitize
            or target.write_mask is not None
        ):
            raise RuntimeError("the DSA front writes an unmasked FP8 latent cache")
        append = kpool_runtime.decode_append_operands(
            ctx=ctx,
            backend=backend,
            layer_id=self.attn_mqa.layer_id,
            num_reqs=window.num_reqs,
        )
        return Glm53FlashDsaCaches(
            kv_cache=target.kv_cache,
            locs=locs,
            tail_k=append.tail_k,
            tail_g=append.tail_gate,
            seq_lens=append.seq_lens,
            slots=append.request_slots,
            table=append.index_table,
            index_k=append.index_values,
            index_s=append.index_scales,
        )

    def forward_decode_from_front(
        self,
        front: Glm53FlashDsaFront,
        ctx: ForwardContext,
        out: torch.Tensor | None,
    ) -> torch.Tensor:
        """The decode step's attention from the front that the previous
        layer's FFN launch ran (the query, the indexer's query and weights;
        the latent rows and KPool already written): the regular top-k
        selection, sparse core and ``o_proj``. ``out``: optional ``[rows,
        hidden]`` destination of ``o_proj``."""
        # The front read the packed w_kc: a re-absorption copies into it.
        self.ensure_absorbed_mla_weights()
        backend = self._dsa_backend(ctx)
        ctx = replace(ctx, attn_backend=backend)
        rows = front.query.shape[0]
        window = self._resolve_decode_window(
            ctx, backend.forward_decode_metadata, total_tokens=rows
        )
        d, heads = self.indexer.index_head_dim, self.indexer.index_n_heads
        kwg = front.index_kwg
        indexer_output = Glm53FlashIndexerOutput(
            query=front.index_query,
            key=kwg[:, :d],
            weights=kwg[:, d : d + heads],
            gate=kwg[:, d + heads :],
        )
        # The layer publishes its selection as the regular decode does.
        shared_topk = backend.sparse_topk
        shared_topk.decode = self._compute_decode_topk_indices(
            indexer_output, ctx, logical_num_tokens=rows
        )
        if shared_topk.decode is None:
            raise RuntimeError("GLM-5.3-Flash sparse decode requires top-k indices.")
        topk_indices, topk_lens = self._slice_decode_topk(
            shared_topk.decode, window.start, window.end
        )
        attn_output = torch.empty(
            rows,
            self.num_local_heads * self.v_head_dim,
            dtype=torch.bfloat16,
            device=front.query.device,
        )
        decode_ctx = replace(
            ctx,
            bs=window.num_reqs,
            num_extends=0,
            input_num_tokens=rows,
            forward_mode=ForwardMode.DECODE,
        )
        self.forward_absorb_attn_v_proj(
            front.query,
            decode_ctx,
            attn_output,
            topk_indices=topk_indices,
            topk_lens=topk_lens,
        )
        output, _ = self.o_proj(attn_output, out=out)
        return output

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        ctx: ForwardContext,
        comm_manager: CommManager,
        hidden_fp8: GroupFp8Rows | None,
        out: torch.Tensor | None,
    ) -> torch.Tensor:
        """Sparse MLA attention with a narrow prefill-graph break.

        The token-shaped projections stay in the captured prefill graph: the
        fused q_a/kv_a projection and its pre-attention communication, the
        q/kv norms, an indexer layer's query, key, weight and gate
        projections, ``q_b_proj`` and ``o_proj``. Everything that reads the
        live batch -- the KPool plan and writes, the data-dependent top-k and
        the sparse cores -- runs in the eager break
        :meth:`_sparse_attention`; outside a capture it is a direct call.

        ``hidden_fp8``: ``hidden_states`` as the mHC pre-mapping quantized
        them for ``fused_qkv_a_proj_with_mqa`` (``takes_group_fp8_rows``), or
        None; the indexer reads the BF16 rows. ``out``: optional ``[tokens,
        hidden]`` destination of the output projection, such as
        producer-direct all-reduce memory.
        """
        if hidden_states.shape[0] == 0:
            return hidden_states
        # This projection returns its output tensor, not an (output, bias) pair.
        if hidden_fp8 is not None:
            qkv = self.fused_qkv_a_proj_with_mqa(
                hidden_fp8.codes, hidden_fp8.scales, torch.bfloat16
            )
        else:
            qkv = self.fused_qkv_a_proj_with_mqa(hidden_states, None, torch.bfloat16)
        qkv_width = self.q_lora_rank + self.kv_lora_rank + self.qk_rope_head_dim
        if qkv.shape[-1] != qkv_width:
            qkv = qkv[..., :qkv_width]
        qkv = comm_manager.pre_attn_comm(qkv, ctx)
        q_a, latent_cache = qkv.split(
            [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
            dim=-1,
        )
        kv_a = latent_cache[..., : self.kv_lora_rank]
        q_norm = torch.empty_like(q_a)
        # The q latent's norm also quantizes it for q_b_proj; the indexer
        # reads the BF16 rows.
        q_norm_fp8 = (
            GroupFp8Rows.empty(q_a.shape[0], self.q_lora_rank, q_a.device)
            if takes_group_fp8_rows(self.q_b_proj, q_a.shape[0])
            else None
        )
        if q_a.size(0) > 0:
            self.fused_qk_layernorm(
                input_q_a=q_a,
                input_kv_a=kv_a,
                output_q_a=q_norm,
                group_fp8_out_q_a=(
                    None
                    if q_norm_fp8 is None
                    else (q_norm_fp8.codes, q_norm_fp8.scales)
                ),
            )
        # An indexer layer projects every forward. A layer sharing another's
        # selection (an MTP head) projects in the break, only when that
        # selection is missing.
        indexer_output = (
            None
            if self.skip_indexer_topk
            else self.indexer(
                comm_manager.pre_attn_comm(hidden_states, ctx), q_norm, positions
            )
        )
        q = apply_on_rows(self.q_b_proj, q_norm, q_norm_fp8)
        attn_output = self._sparse_attention(
            positions,
            hidden_states,
            q_norm,
            q,
            latent_cache,
            indexer_output,
            ctx,
            comm_manager,
        )
        if ctx.draft_narrowing is not None:
            attn_output = attn_output.index_select(0, ctx.gather_ids)
        output, _ = self.o_proj(attn_output, out=out)
        return output

    @break_point
    def _sparse_attention(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        q_norm: torch.Tensor,
        q: torch.Tensor,
        latent_cache: torch.Tensor,
        indexer_output: Glm53FlashIndexerOutput | None,
        ctx: ForwardContext,
        comm_manager: CommManager,
    ) -> torch.Tensor:
        """The eager break: KPool planning and writes, top-k and sparse cores.

        These read the live ``ctx``, so they stay here; anything moved out of
        the break must be token-shaped and read no backend metadata.
        ``indexer_output`` is None for a layer sharing another's selection.
        """
        # The paged side is a CacheGroupRouter whose sole leaf is the DSA
        # backend; the router forwards the single-group DSA surface (KPool
        # runtime, page tables, metadata).
        dsa_backend = self._dsa_backend(ctx)
        # Fails fast on a non-DSA leaf (no KPool runtime to require).
        kpool_runtime = dsa_backend.require_kpool_runtime()
        # The forward's shared top-k: an indexer layer publishes, "shared"
        # layers (and the MTP head reusing the target's) consume.
        shared_topk = dsa_backend.sparse_topk
        kpool_runtime.ensure_prefill_plan(
            ctx,
            dsa_backend,
            self.attn_mqa.layer_id,
            token_capacity=hidden_states.shape[0],
        )
        ctx = replace(ctx, attn_backend=dsa_backend)

        logical_num_tokens = q_norm.shape[0]
        if ctx.num_extends > 0:
            prefill_plan = kpool_runtime.prefill_plan
            if prefill_plan is None:
                raise RuntimeError("GLM-5.3-Flash prefill requires a KPool plan")
            num_decode_reqs = self._resolve_decode_req_count(
                ctx,
                dsa_backend.forward_decode_metadata,
            )
            spec_width = int(getattr(dsa_backend, "spec_num_tokens", 1) or 1)
            logical_num_tokens = (
                prefill_plan.num_prefill_tokens + num_decode_reqs * spec_width
            )
            valid_rows = current_valid_rows()
            if valid_rows is not None and logical_num_tokens != valid_rows:
                raise RuntimeError(
                    "GLM-5.3-Flash live row metadata disagrees with the scheduler: "
                    f"metadata={logical_num_tokens}, scheduler={valid_rows}"
                )
            if logical_num_tokens > q_norm.shape[0]:
                raise RuntimeError(
                    "GLM-5.3-Flash live rows exceed the padded input capacity: "
                    f"live={logical_num_tokens}, capacity={q_norm.shape[0]}"
                )

        decode_window = self._resolve_decode_window(
            ctx,
            dsa_backend.forward_decode_metadata,
            total_tokens=logical_num_tokens,
        )
        num_prefill_tokens = decode_window.start
        num_decode_tokens = decode_window.num_tokens
        decode_start = decode_window.start
        decode_end = decode_window.end
        if ctx.num_extends > 0:
            prefill_plan = kpool_runtime.prefill_plan
            if num_prefill_tokens != prefill_plan.num_prefill_tokens:
                raise RuntimeError(
                    "GLM-5.3-Flash live row split disagrees with KPool metadata: "
                    f"split={num_prefill_tokens}, "
                    f"prefill={prefill_plan.num_prefill_tokens}"
                )

        should_compute_indexer = not self.skip_indexer_topk or (
            self.is_nextn
            and (
                (num_prefill_tokens > 0 and shared_topk.prefill is None)
                or (num_decode_tokens > 0 and shared_topk.decode is None)
            )
        )
        if should_compute_indexer:
            if indexer_output is None:
                indexer_output = self.indexer(
                    comm_manager.pre_attn_comm(hidden_states, ctx), q_norm, positions
                )
            if num_prefill_tokens > 0:
                kpool_runtime.write_prefill(
                    key=indexer_output.key,
                    gate=indexer_output.gate,
                    compress_ape=self.indexer.index_kpool_compress_ape,
                    ctx=ctx,
                    backend=dsa_backend,
                    layer_id=self.attn_mqa.layer_id,
                )
            if num_decode_tokens > 0:
                kpool_runtime.write_decode(
                    key=indexer_output.key[decode_start:decode_end],
                    gate=indexer_output.gate[decode_start:decode_end],
                    compress_ape=self.indexer.index_kpool_compress_ape,
                    ctx=ctx,
                    backend=dsa_backend,
                    layer_id=self.attn_mqa.layer_id,
                    num_reqs=decode_window.num_reqs,
                    q_len_per_req=decode_window.q_len_per_req,
                )
            if ctx.num_extends > 0:
                shared_topk.prefill = self._compute_prefill_topk_indices(
                    indexer_output,
                    ctx,
                    num_prefill_tokens,
                )
            if ctx.num_extends < ctx.bs:
                shared_topk.decode = self._compute_decode_topk_indices(
                    indexer_output,
                    ctx,
                    logical_num_tokens=logical_num_tokens,
                )

        attn_output = torch.empty(
            q.size(0),
            self.num_local_heads * self.v_head_dim,
            dtype=q.dtype,
            device=q.device,
        )

        if ctx.num_extends > 0:
            prefill_ctx = replace(
                ctx,
                bs=ctx.num_extends,
                input_num_tokens=q.shape[0],
                forward_mode=ForwardMode.EXTEND,
            )
            if shared_topk.prefill is None:
                raise RuntimeError(
                    "GLM-5.3-Flash sparse prefill requires computed top-k indices."
                )
            self.forward_dsa_sparse_prefill(
                positions,
                q,
                latent_cache,
                prefill_ctx,
                # The backend's extend span covers exactly the prefill rows;
                # cache_num_tokens narrows the qkv-proj KV write to them
                # while the sparse dispatch runs the full padded q.
                dsa_backend.write_locations(self.attn_mqa, ForwardMode.EXTEND),
                attn_output,
                prefill_topk=shared_topk.prefill,
                cache_num_tokens=num_prefill_tokens,
            )

        if num_decode_tokens > 0:
            decode_ctx = replace(
                ctx,
                bs=decode_window.num_reqs,
                num_extends=0,
                input_num_tokens=num_decode_tokens,
                forward_mode=ForwardMode.DECODE,
            )
            if shared_topk.decode is None:
                raise RuntimeError(
                    "GLM-5.3-Flash sparse decode requires computed top-k indices."
                )
            topk_indices, topk_lens = self._slice_decode_topk(
                shared_topk.decode,
                decode_start,
                decode_end,
            )
            self.forward_absorb(
                positions[decode_start:decode_end],
                q[decode_start:decode_end],
                latent_cache[decode_start:decode_end],
                decode_ctx,
                # The decode rows' verify window, exactly num_decode_tokens.
                dsa_backend.write_locations(self.attn_mqa, ForwardMode.DECODE),
                attn_output[decode_start:decode_end],
                topk_indices=topk_indices,
                topk_lens=topk_lens,
            )
        return attn_output

    def _compute_decode_topk_indices_portable(
        self,
        *,
        indexer_output: Glm53FlashIndexerOutput,
        ctx: ForwardContext,
        seq_lens: torch.Tensor,
        page_table: torch.Tensor,
        q_len_per_req: int,
        decode_start: int,
        num_tokens: int,
        num_decode_tokens: int,
        topk: int,
        query_rider: torch.Tensor | None = None,
        rider_ready: Callable[[], None] | None = None,
    ) -> GlmDsaDecodeTopK:
        del topk
        if query_rider is not None or rider_ready is not None:
            raise ValueError("GLM-5.3-Flash selects no owned decode top-k")
        writes_full_workspace = decode_start == 0 and num_decode_tokens == num_tokens
        topk_indices = self._get_decode_topk_workspace(
            num_tokens,
            self.index_topk + self.index_kpool - 1,
            indexer_output.query.device,
            fill_value=None if writes_full_workspace else -1,
        )
        topk_lens = self._get_decode_topk_lens_workspace(
            num_tokens,
            indexer_output.query.device,
            fill=not writes_full_workspace,
        )
        ctx.attn_backend.require_kpool_runtime().select_decode(
            query=indexer_output.query,
            weights=indexer_output.weights,
            softmax_scale=self.indexer.weights_softmax_scale,
            ctx=ctx,
            layer_id=self.attn_mqa.layer_id,
            seq_lens=seq_lens,
            page_table=page_table,
            q_len_per_req=q_len_per_req,
            decode_start=decode_start,
            num_decode_tokens=num_decode_tokens,
            out=topk_indices,
            lens_out=topk_lens,
        )
        return GlmDsaDecodeTopK(
            topk_indices=topk_indices,
            topk_lens=topk_lens,
        )

    def _compute_prefill_topk_indices(
        self,
        indexer_output: Glm53FlashIndexerOutput,
        ctx: ForwardContext,
        num_prefill_tokens: int,
    ) -> DsaPrefillTopK | None:
        return ctx.attn_backend.require_kpool_runtime().select_prefill(
            query=indexer_output.query,
            weights=indexer_output.weights,
            softmax_scale=self.indexer.weights_softmax_scale,
            ctx=ctx,
            backend=ctx.attn_backend,
            layer_id=self.attn_mqa.layer_id,
            num_prefill_tokens=num_prefill_tokens,
        )


def _reduce_mhc_post(
    hidden_states: torch.Tensor,
    residual_streams: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    group: Group,
) -> torch.Tensor:
    """The new residual streams: the mHC post-mapping of the sublayer output
    all-reduced over ``group``.

    A sublayer output in producer-direct memory (``_all_reduce_output``)
    reduces and post-maps in one kernel where the backend has it, and so
    does one in ordinary memory (the dense MLPs') within the group's Lamport
    two-shot (``glm53_flash_lamport_two_shot_capacities``); any other output
    takes the all-reduce, then the post-mapping.
    """
    fused = all_reduce_mhc_post(
        hidden_states,
        residual_streams,
        post.view(post.shape[0], post.shape[1]),
        comb,
        group,
    )
    if fused is not None:
        return fused
    return mhc_post(all_reduce(hidden_states, group), residual_streams, post, comb)


def glm53_flash_lamport_two_shot_capacities(
    mapping: Mapping, hidden_size: int, max_decode_tokens: int
) -> dict[Group, int]:
    """The groups whose decode all-reduces take the Lamport two-shot, with
    the most elements one carries: every rank of a decode or verify forward,
    ``max_decode_tokens`` rows of ``hidden_size``.

    Every attention and MLP output reduces with the mHC post
    (``_reduce_mhc_post``), on the attention TP, dense TP and MoE TP-EP
    groups. Where the backend prepares the two-shot (gfx950 TP4), those
    reduce and post-map in one launch whether the output is producer-direct
    (attention, MoE) or ordinary (the dense MLPs, which then skip the staging
    copy). At decode sizes it beats both the fused pull and the staged
    reduce followed by a separate post; larger payloads (prefill chunks)
    keep the pull.

    Args:
        mapping: The model's parallel mapping.
        hidden_size: Width of the reduced rows.
        max_decode_tokens: Most token rows of a decode or verify forward.

    Returns:
        Each group of more than one rank, in the mapping's role order, with
        its capacity in elements.
    """
    groups = (mapping.attn.tp_group, mapping.dense.tp_group, mapping.moe.tp_ep_group)
    return {
        group: max_decode_tokens * hidden_size
        for group in dict.fromkeys(groups)
        if len(group) > 1
    }


class Glm53FlashDecoderLayer(nn.Module):
    """One mixed KDA/DSA decoder layer with native GLM-5.3-Flash mHC."""

    def __init__(
        self,
        config: Glm53FlashTextConfig,
        layer_id: int,
        mapping: Mapping,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        alt_stream: torch.cuda.Stream | None = None,
        is_nextn: bool = False,
    ) -> None:
        super().__init__()
        self.config = config
        self.mapping = mapping
        self.layer_id = layer_id
        self.mhc = config.mhc and not is_nextn
        self.is_kda_layer = False if is_nextn else config.is_kda_layer(layer_id)
        self.is_moe_layer = (
            True if is_nextn else config.mlp_layer_types[layer_id] == "sparse"
        )

        if self.is_kda_layer:
            self.self_attn = Glm53FlashKDA(
                config=config,
                mapping=mapping,
                layer_id=layer_id,
                quant_config=quant_config,
                prefix=add_prefix("self_attn", prefix),
            )
        else:
            self.self_attn = Glm53FlashAttention(
                config=config,
                mapping=mapping,
                layer_id=layer_id,
                quant_config=quant_config,
                prefix=add_prefix("self_attn", prefix),
                alt_stream=alt_stream,
            )
            self.self_attn.is_nextn = is_nextn
            if is_nextn and config.index_share_for_mtp_iteration:
                # Later draft steps reuse the first step's sparse selection.
                self.self_attn.skip_indexer_topk = True

        if self.is_moe_layer:
            self.mlp = Glm53FlashMoE(
                config=config,
                mapping=mapping,
                quant_config=quant_config,
                layer_index=layer_id,
                prefix=add_prefix("mlp", prefix),
                alt_stream=alt_stream,
            )
        else:
            self.mlp = GatedMLP.tensor_parallel(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                activation=gated_activation(config.hidden_act, config.swiglu_limit),
                tp_rank=mapping.dense.tp_rank,
                tp_size=mapping.dense.tp_size,
                tp_group=mapping.dense.tp_group,
                reduce_results=False,
                fusions=(),
                quant_config=quant_config,
                prefix=add_prefix("mlp", prefix),
            )

        self.input_layernorm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
        )
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size,
            eps=config.rms_norm_eps,
        )
        prev_is_moe = (
            True
            if is_nextn
            else (
                config.mlp_layer_types[layer_id - 1] == "sparse" if layer_id else False
            )
        )
        self.comm_manager = CommManager(
            mapping=mapping,
            layer_id=layer_id,
            is_moe=self.is_moe_layer,
            prev_is_moe=prev_is_moe,
            dense_batch_invariant=False,
            input_layernorm=self.input_layernorm,
            post_attn_layernorm=self.post_attention_layernorm,
            query_sharded=False,
        )

        if self.mhc:
            hc_dim = config.hc_mult * config.hidden_size
            mix_hc = (2 + config.hc_mult) * config.hc_mult
            self.hc_attn_fn = nn.Parameter(
                torch.empty(mix_hc, hc_dim, dtype=torch.float32),
                requires_grad=False,
            )
            self.hc_attn_base = nn.Parameter(
                torch.empty(mix_hc, dtype=torch.float32),
                requires_grad=False,
            )
            self.hc_attn_scale = nn.Parameter(
                torch.empty(3, dtype=torch.float32),
                requires_grad=False,
            )
            self.hc_ffn_fn = nn.Parameter(
                torch.empty(mix_hc, hc_dim, dtype=torch.float32),
                requires_grad=False,
            )
            self.hc_ffn_base = nn.Parameter(
                torch.empty(mix_hc, dtype=torch.float32),
                requires_grad=False,
            )
            self.hc_ffn_scale = nn.Parameter(
                torch.empty(3, dtype=torch.float32),
                requires_grad=False,
            )

    def _attn_fp8_consumer(self) -> nn.Module | None:
        """The block-FP8 projection the attention input feeds first, which the
        mHC pre-mapping may quantize for (``_mhc_input``); KDA projects in
        BF16."""
        if self.is_kda_layer:
            return None
        return self.self_attn.fused_qkv_a_proj_with_mqa

    def _ffn_fp8_consumer(self) -> nn.Module | None:
        """The block-FP8 projection the MLP input feeds besides the router:
        the shared expert's or the dense MLP's gate/up projection. None when
        the routed launch runs the shared expert, which then reads only the
        BF16 rows."""
        if self.is_moe_layer:
            if self.mlp.shared_expert_fused:
                return None
            return self.mlp.shared_experts.gate_up_proj
        return self.mlp.gate_up_proj

    def _mhc_input(
        self,
        residual_streams: torch.Tensor,
        fn: torch.Tensor,
        scale: torch.Tensor,
        base: torch.Tensor,
        norm: RMSNorm,
        fp8_consumer: nn.Module | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, GroupFp8Rows | None]:
        """A sublayer's normalized input from the residual streams (mHC
        pre-mapping and RMSNorm), with its post and combination mixes.

        Also returns the input quantized for ``fp8_consumer`` when that block-
        FP8 projection takes producer rows (``takes_group_fp8_rows``) and the
        pre-mapping kernel writes them; otherwise None, and the projection
        quantizes the BF16 rows itself.
        """
        mhc_args = (
            residual_streams,
            fn,
            scale,
            base,
            self.config.rms_norm_eps,
            self.config.hc_eps,
            self.config.hc_sinkhorn_iters,
        )
        if fp8_consumer is not None and takes_group_fp8_rows(
            fp8_consumer, residual_streams.shape[0]
        ):
            quantized = try_mhc_pre_quantize_fp8(
                *mhc_args, norm.weight, norm.variance_epsilon
            )
            if quantized is not None:
                hidden_states, post, comb, codes, scales = quantized
                return hidden_states, post, comb, GroupFp8Rows(codes, scales)
        hidden_states, post, comb = mhc_pre(
            *mhc_args, norm_weight=norm.weight, norm_eps=norm.variance_epsilon
        )
        return hidden_states, post, comb, None

    def _all_reduce_output(
        self, hidden_states: torch.Tensor, group: Group | None, ctx: ForwardContext
    ) -> torch.Tensor | None:
        """Producer-direct memory for the sublayer output that the all-reduce
        over ``group`` then reads in place (``_reduce_mhc_post``), or None.

        The output keeps the input's rows: draft narrowing, which selects
        output rows, keeps an ordinary output.
        """
        if group is None or ctx.draft_narrowing is not None:
            return None
        shapes = ((hidden_states.shape[0], self.config.hidden_size),)
        if not can_acquire_all_reduce_outputs(shapes, hidden_states, group):
            return None
        return acquire_all_reduce_outputs(shapes, hidden_states, group)[0]

    def _attention(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        hidden_fp8: GroupFp8Rows | None,
        ctx: ForwardContext,
        out: torch.Tensor | None,
    ) -> torch.Tensor:
        """The attention sublayer's output from its normalized input (this
        rank's partial when the caller reduces it). ``hidden_fp8``: the
        input's block-FP8 rows for a DSA layer's projection, or None."""
        if self.is_kda_layer:
            hidden_states = self.comm_manager.pre_attn_comm(hidden_states, ctx)
            return self.self_attn(
                positions=positions,
                hidden_states=hidden_states,
                ctx=ctx,
                comm_manager=self.comm_manager,
                out=out,
            )
        self.self_attn.ensure_absorbed_mla_weights()
        return self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
            ctx=ctx,
            comm_manager=self.comm_manager,
            hidden_fp8=hidden_fp8,
            out=out,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        ctx: ForwardContext,
        residual: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        num_global_tokens, max_num_tokens_per_gpu = self.comm_manager.get_num_tokens(
            ctx
        )

        if self.mhc:
            residual_streams = hidden_states
            hidden_states, post, comb, hidden_fp8 = self._mhc_input(
                residual_streams,
                self.hc_attn_fn,
                self.hc_attn_scale,
                self.hc_attn_base,
                self.input_layernorm,
                self._attn_fp8_consumer(),
            )
            attn_group = self.comm_manager.post_attn_all_reduce_group(ctx)
            attn_out = self._all_reduce_output(hidden_states, attn_group, ctx)
            hidden_states = self._attention(
                positions, hidden_states, hidden_fp8, ctx, attn_out
            )
            if ctx.draft_narrowing is not None:
                residual_streams = residual_streams.index_select(0, ctx.gather_ids)
            if attn_group is not None:
                residual_streams = _reduce_mhc_post(
                    hidden_states, residual_streams, post, comb, attn_group
                )
            else:
                hidden_states, residual_streams = self.comm_manager.post_attn_comm(
                    hidden_states,
                    residual_streams,
                    ctx,
                )
                residual_streams = mhc_post(hidden_states, residual_streams, post, comb)
            # FP8 rows only serve an MLP input that stays this rank's rows.
            hidden_states, post, comb, hidden_fp8 = self._mhc_input(
                residual_streams,
                self.hc_ffn_fn,
                self.hc_ffn_scale,
                self.hc_ffn_base,
                self.post_attention_layernorm,
                (
                    self._ffn_fp8_consumer()
                    if self.comm_manager.pre_mlp_comm_keeps_rows(ctx)
                    else None
                ),
            )
            hidden_states = self.comm_manager.pre_mlp_comm(hidden_states, ctx)
            mlp_group = self.comm_manager.post_mlp_all_reduce_group(ctx)
            if self.is_moe_layer:
                hidden_states = self.mlp(
                    hidden_states,
                    num_global_tokens,
                    max_num_tokens_per_gpu,
                    shared_input_fp8=hidden_fp8,
                    out=self._all_reduce_output(hidden_states, mlp_group, ctx),
                )
            else:
                hidden_states = self.mlp(hidden_states, x_fp8=hidden_fp8)
            if mlp_group is not None:
                return (
                    _reduce_mhc_post(
                        hidden_states, residual_streams, post, comb, mlp_group
                    ),
                    None,
                )
            hidden_states, _ = self.comm_manager.post_mlp_comm(
                hidden_states,
                residual_streams,
                ctx,
            )
            hidden_states = mhc_post(hidden_states, residual_streams, post, comb)
            return hidden_states, None

        hidden_states, residual = self.comm_manager.input_reduce_norm(
            hidden_states,
            residual,
            ctx=None,
        )
        hidden_states = self._attention(positions, hidden_states, None, ctx, None)
        if ctx.draft_narrowing is not None:
            residual = residual.index_select(0, ctx.gather_ids)
        hidden_states, residual = self.comm_manager.post_attn_reduce_norm(
            hidden_states,
            residual,
            ctx,
        )
        hidden_states = self.comm_manager.pre_mlp_comm(hidden_states, ctx)
        if self.defers_moe_combine(hidden_states.shape[0], ctx):
            # The fused all-reduce + norm that consumes the layer's output
            # (the next input norm or the final norm) combines it.
            return (
                self.mlp.forward_deferred_combine(
                    hidden_states, num_global_tokens, max_num_tokens_per_gpu
                ),
                residual,
            )
        if self.is_moe_layer:
            hidden_states = self.mlp(
                hidden_states,
                num_global_tokens,
                max_num_tokens_per_gpu,
            )
        else:
            hidden_states = self.mlp(hidden_states)
        hidden_states, residual = self.comm_manager.post_mlp_fused(
            hidden_states,
            residual,
            ctx,
        )
        return hidden_states, residual

    def defers_moe_combine(self, num_tokens: int, ctx: ForwardContext) -> bool:
        """Whether this layer returns its MoE output uncombined, for the
        fused all-reduce after it to combine (``MoEBlock.defers_combine``)."""
        return (
            self.is_moe_layer
            and self.mlp.defers_combine(num_tokens)
            and self.comm_manager.should_fuse(num_tokens, ctx=ctx)
        )


class Glm53FlashMonokernelDecoderLayer(
    Glm53FlashFfnMonokernelLayer, Glm53FlashDecoderLayer
):
    """A layer whose served decode steps run the FFN half as one monokernel
    launch (``--decode-monokernel``)."""


class Glm53FlashModel(nn.Module):
    """GLM-5.3-Flash text backbone with alternating KDA and sparse MLA layers."""

    def __init__(
        self,
        config: Glm53FlashTextConfig,
        mapping: Mapping,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.mapping = mapping
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            tp_rank=mapping.attn.tp_rank,
            tp_size=mapping.attn.tp_size,
            tp_group=mapping.attn.tp_group,
            prefix=add_prefix("embed_tokens", prefix),
        )
        self.alt_stream = torch.cuda.Stream() if torch.cuda.is_available() else None
        # With --decode-monokernel the layers take the monokernel class.
        launched = (
            set(monokernel_layer_ids(config)) if config.decode_monokernel else set()
        )
        self.layers = nn.ModuleList(
            [
                (
                    Glm53FlashMonokernelDecoderLayer
                    if layer_id in launched
                    else Glm53FlashDecoderLayer
                )(
                    config=config,
                    layer_id=layer_id,
                    mapping=mapping,
                    quant_config=quant_config,
                    prefix=add_prefix(f"layers.{layer_id}", prefix),
                    alt_stream=self.alt_stream,
                )
                for layer_id in range(config.num_hidden_layers)
            ]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # The packed launches, set when the seam prepared them
        # (Glm53FlashMonokernel.prepare_launches). None with the regular layers.
        self.monokernel: Glm53FlashMonokernel | None = None

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        ctx: ForwardContext,
        input_embeds: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor] | None]:
        hidden_states = (
            self.embed_tokens(input_ids) if input_embeds is None else input_embeds
        )
        residual = None
        if self.config.mhc:
            hidden_states = hidden_states.unsqueeze(1).repeat(
                1,
                self.config.hc_mult,
                1,
            )

        if self.monokernel is not None:
            self.monokernel.start_step()
        for layer in self.layers:
            hidden_states, residual = layer(
                positions=positions,
                hidden_states=hidden_states,
                ctx=ctx,
                residual=residual,
            )
        if self.monokernel is not None:
            self.monokernel.finish_step()
        if self.config.mhc:
            hidden_states, _ = self.layers[-1].comm_manager.post_final_norm_comm(
                hidden_states,
                hidden_states,
                ctx,
            )
            hidden_states = hidden_states.mean(dim=1)
            hidden_states = self.norm(hidden_states)
        else:
            hidden_states, _ = self.layers[-1].comm_manager.final_norm(
                hidden_states,
                residual,
                ctx,
                self.norm,
            )
        aux_hidden_states = None
        if (
            ctx.capture_hidden_mode is not None
            and ctx.capture_hidden_mode.need_capture()
        ):
            aux_hidden_states = [hidden_states]
        return hidden_states, aux_hidden_states


class _Glm53FlashWeightOwner(Protocol):
    config: object
    mapping: object
    quant_config: object | None

    def named_modules(self, *args, **kwargs) -> Iterable[tuple[str, nn.Module]]: ...

    def named_parameters(
        self, *args, **kwargs
    ) -> Iterable[tuple[str, nn.Parameter]]: ...


def load_glm53_flash_text_weights(
    owner: _Glm53FlashWeightOwner,
    weights: Iterable[tuple[str, torch.Tensor]],
) -> None:
    """Route normalized GLM-5.3-Flash text weights into target or NextN modules."""
    params_dict = dict(owner.named_parameters())
    modules_dict = dict(owner.named_modules())
    loaded_indexer_shards: dict[str, set[int]] = {}
    pending_fp8_wk: dict[str, dict[str, torch.Tensor]] = {}
    moe_loader = build_moe_checkpoint_loader(
        params_dict=params_dict,
        expert_schema=ExpertCheckpointSchema(),
        num_experts=owner.config.n_routed_experts,
        ep_rank=owner.mapping.moe.ep_rank,
        ep_size=owner.mapping.moe.ep_size,
    )

    for name, loaded_weight in weights:
        if "rotary_emb.inv_freq" in name or "hc_head" in name:
            continue
        if "_conv1d.weight" in name:
            name = name.replace("_conv1d.weight", "_conv1d_weight")

        kda_input_shard = None
        for weight_name, shard_id in (
            (".self_attn.q_proj.", 0),
            (".self_attn.k_proj.", 1),
            (".self_attn.v_proj.", 2),
            (".self_attn.b_proj.", 3),
            (".self_attn.f_a_proj.", 4),
            (".self_attn.g_a_proj.", 5),
        ):
            if weight_name in name:
                kda_input_shard = (weight_name, shard_id)
                break
        if kda_input_shard is not None:
            weight_name, shard_id = kda_input_shard
            mapped = name.replace(
                weight_name,
                ".self_attn.fused_qkvbfg_a_proj.",
            )
            param = params_dict.get(mapped)
            if param is not None:
                param.weight_loader(param, loaded_weight, shard_id)
            continue

        if ".indexer.wk." in name or ".indexer.weights_proj." in name:
            direct_param = params_dict.get(name)
            if direct_param is not None:
                if hasattr(direct_param, "weight_loader"):
                    direct_param.weight_loader(direct_param, loaded_weight)
                else:
                    default_weight_loader(direct_param, loaded_weight)
            load_fused_indexer_projection(
                name,
                loaded_weight,
                params_dict=params_dict,
                modules_dict=modules_dict,
                pending_fp8_wk=pending_fp8_wk,
                loaded_shards=loaded_indexer_shards,
                weight_block_size=getattr(
                    owner.quant_config, "weight_block_size", None
                ),
            )
            continue

        if moe_loader.matches(name):
            moe_loader.load(name, loaded_weight)
            continue

        if ".q_a_proj." in name or ".kv_a_proj_with_mqa." in name:
            if ".q_a_proj." in name:
                mapped = name.replace(
                    ".q_a_proj.",
                    ".fused_qkv_a_proj_with_mqa.",
                )
                begin_size = 0
            else:
                mapped = name.replace(
                    ".kv_a_proj_with_mqa.",
                    ".fused_qkv_a_proj_with_mqa.",
                )
                begin_size = owner.config.q_lora_rank
            if "scale_inv" in name:
                weight_block_size = getattr(
                    owner.quant_config, "weight_block_size", None
                )
                if weight_block_size is None:
                    raise RuntimeError(
                        "FP8 scale checkpoint requires weight_block_size"
                    )
                begin_size //= weight_block_size[0]
            param = params_dict.get(mapped)
            if param is not None:
                param.weight_loader(
                    param,
                    loaded_weight,
                    begin_size=begin_size,
                )
            continue

        stacked = False
        for param_name, weight_name, shard_id in (
            (".gate_up_proj.", ".gate_proj.", 0),
            (".gate_up_proj.", ".up_proj.", 1),
        ):
            if weight_name not in name or ".experts." in name:
                continue
            mapped = name.replace(weight_name, param_name)
            param = params_dict.get(mapped)
            if param is not None:
                param.weight_loader(param, loaded_weight, shard_id)
            stacked = True
            break
        if stacked:
            continue

        param = params_dict.get(name)
        if param is None:
            continue
        if hasattr(param, "weight_loader"):
            param.weight_loader(param, loaded_weight)
        else:
            default_weight_loader(param, loaded_weight)

    if pending_fp8_wk:
        raise RuntimeError(
            "FP8 indexer wk weight or weight_scale_inv is missing its partner "
            f"for {sorted(pending_fp8_wk)}"
        )


class Glm53FlashForCausalLM(BaseCausalLM):
    """GLM-5.3-Flash text model, LM head, and streaming checkpoint loader."""

    model_cls = Glm53FlashModel

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        def text_weights() -> Iterable[tuple[str, torch.Tensor]]:
            for name, loaded_weight in weights:
                if name.startswith("model.layers."):
                    layer_name = name.split(".", 3)[2]
                    if (
                        layer_name.isdigit()
                        and int(layer_name) >= self.config.num_hidden_layers
                    ):
                        continue
                yield name, loaded_weight

        load_glm53_flash_text_weights(self, text_weights())
        self.post_load_weights()

    def post_load_weights(self) -> None:
        for layer in self.model.layers:
            if isinstance(layer.self_attn, Glm53FlashAttention):
                layer.self_attn._prepare_absorbed_mla_weights()
            else:
                layer.self_attn.fuse_conv_weights()
            if isinstance(layer.mlp, Glm53FlashMoE):
                layer.mlp.experts.process_weights_after_loading(layer.mlp.experts)


# ===----------------------------------------------------------------------=== #
# Registered multimodal wrapper
# ===----------------------------------------------------------------------=== #


class Glm53FlashForConditionalGeneration(nn.Module):
    """Top-level checkpoint hierarchy for the GLM-5.3-Flash multimodal model."""

    def __init__(
        self,
        config: Glm53FlashConfig,
        mapping: Mapping,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        is_multimodal_active: bool = True,
        mm_attention_backend: str | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.mapping = mapping
        self.quant_config = quant_config
        self.is_multimodal_active = is_multimodal_active
        encoder_only = hasattr(config, "encoder_only") and config.encoder_only
        self.language_model = (
            None
            if encoder_only
            else Glm53FlashForCausalLM(
                config.text_config,
                mapping=mapping,
                quant_config=quant_config,
            )
        )
        if is_multimodal_active:
            self.vision = Glm53FlashVision(
                config.vision_config,
                mapping,
                prefix=add_prefix("visual", prefix),
                mm_attention_backend=mm_attention_backend,
            )
            if self.language_model is not None:
                target_dtype = self.get_input_embeddings().weight.dtype
                self.vision = self.vision.to(dtype=target_dtype)
            self.vision_embedder = VisionEmbedder(encoder_mapping=mapping.vision)
            self.image_encoder = self.vision.embed_media
            self.video_encoder = self.vision.embed_media
        else:
            self.vision = None
            self.vision_embedder = None
            self.image_encoder = None
            self.video_encoder = None
        # The MoE layers' packed FFN launches (--decode-monokernel), set
        # after loading (post_quant_warmup).
        self.monokernel: Glm53FlashMonokernel | None = None

    def get_input_embeddings(self) -> nn.Module:
        if self.language_model is None:
            raise AttributeError(
                "GLM-5.3-Flash encoder-only mode does not expose text embeddings"
            )
        return self.language_model.model.get_input_embeddings()

    def get_embed_and_head(self):
        if self.language_model is None:
            raise AttributeError(
                "GLM-5.3-Flash encoder-only mode does not expose an LM head"
            )
        return self.language_model.get_embed_and_head()

    @property
    def logits_processor(self):
        if self.language_model is None:
            raise AttributeError(
                "GLM-5.3-Flash encoder-only mode does not expose a logits processor"
            )
        return self.language_model.logits_processor

    @property
    def lm_head(self):
        if self.language_model is None:
            raise AttributeError(
                "GLM-5.3-Flash encoder-only mode does not expose an LM head"
            )
        return self.language_model.lm_head

    @torch.no_grad()
    def multimodal_input_embeds(
        self,
        input_ids: torch.Tensor,
        ctx: ForwardContext,
        multimodal_context,
    ) -> torch.Tensor | None:
        if (
            multimodal_context is None
            or self.vision_embedder is None
            or not multimodal_context.has_extend_inputs()
            or ctx.forward_mode.is_decode_or_idle()
        ):
            return None
        input_embeds, model_kwargs = self.vision_embedder.apply(
            input_ids=input_ids,
            text_embedding=self.get_input_embeddings(),
            ctx=multimodal_context,
            encoders={
                Modality.IMAGE: EncoderSpec(self.image_encoder),
                Modality.VIDEO: EncoderSpec(self.video_encoder),
            },
            multimodal_model=self,
        )
        if model_kwargs:
            raise RuntimeError(
                "GLM-5.3-Flash multimodal path must remain embedding-only"
            )
        return input_embeds

    @torch.no_grad()
    def forward(
        self,
        ctx: ForwardContext,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        if self.language_model is None:
            raise RuntimeError(
                "GLM-5.3-Flash encoder-only mode cannot run language forward"
            )
        multimodal_context = kwargs.pop("multimodal_context", None)
        input_embeds = self.multimodal_input_embeds(
            input_ids,
            ctx,
            multimodal_context,
        )
        if input_embeds is not None:
            kwargs["input_embeds"] = input_embeds
        return self.language_model.forward(
            ctx,
            input_ids,
            positions,
            **kwargs,
        )

    def post_load_weights(self) -> None:
        if self.language_model is not None:
            self.language_model.post_load_weights()

    def post_quant_warmup(self) -> None:
        """Pack the layers' FFN launches (``--decode-monokernel``) once
        the loaded state is final: the routed launch then holds the shared
        expert it runs."""
        model = None if self.language_model is None else self.language_model.model
        if model is None or not model.config.decode_monokernel:
            return
        if self.monokernel is None:
            self.monokernel = Glm53FlashMonokernel(
                model, self.mapping, model.config.decode_tokens_per_request
            )
        self.monokernel.pack()

    def lamport_two_shot_capacities(self, max_decode_tokens: int) -> dict[Group, int]:
        """The groups whose decode all-reduces take the Lamport two-shot
        (``glm53_flash_lamport_two_shot_capacities``); startup reserves and
        prepares them. None in encoder-only mode."""
        if self.language_model is None:
            return {}
        return glm53_flash_lamport_two_shot_capacities(
            self.mapping, self.language_model.config.hidden_size, max_decode_tokens
        )

    def prepare_communication_runtime(self, max_num_tokens: int) -> bool:
        """Allocate the launches' mailbox on the Iris heap (which must happen
        before the heap exists) and their outputs, and compile them."""
        del max_num_tokens
        if self.monokernel is None:
            return False
        device = torch.device("cuda", torch.cuda.current_device())
        self.monokernel.prepare_communication(device)
        self.monokernel.prepare_launches(device)
        return True

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        """Route vision weights and stream the normalized text weights."""
        # Quark MXFP4 checkpoints name block-FP8 weight scales
        # ``weight_scale``; the loaders below read ``weight_scale_inv``.
        weights = preprocess_mxfp4_checkpoint_weights(
            weights, self.quant_config, dequantize_mxfp4_module=lambda module: False
        )
        vision_params = (
            dict(self.vision.named_parameters(remove_duplicate=False))
            if self.vision is not None
            else None
        )

        def language_weights():
            for name, weight in weights:
                if name.startswith("model.visual."):
                    vision_name = name[len("model.visual.") :]
                elif name.startswith("visual."):
                    vision_name = name[len("visual.") :]
                else:
                    if name.startswith("model.language_model."):
                        name = name[len("model.language_model.") :]
                        if not name.startswith("model.") and not name.startswith(
                            "lm_head."
                        ):
                            name = "model." + name
                    elif name.startswith("language_model."):
                        name = name[len("language_model.") :]
                    yield name, weight
                    continue
                vision_name = vision_name.replace(".attn.qkv.", ".attn.qkv_proj.")
                if vision_params is None:
                    continue
                param = vision_params.get(vision_name)
                if param is None:
                    continue
                if hasattr(param, "weight_loader"):
                    param.weight_loader(param, weight)
                else:
                    default_weight_loader(param, weight)

        if self.language_model is not None:
            self.language_model.load_weights(language_weights())
        else:
            for _ in language_weights():
                pass


EntryClass = [Glm53FlashForConditionalGeneration]
