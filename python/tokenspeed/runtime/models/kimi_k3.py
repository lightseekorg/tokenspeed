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

"""Kimi-K3 model.

Kimi-K3 = MoonViT3d vision tower (reused from Kimi-K2.5) + ``KimiLinear`` text
backbone (hybrid KDA linear-attention / NoPE-MLA full-attention decoder with a
DeepSeek-V3 style latent MoE and block-level attention residuals).

Implemented (full text path):

* ``KimiLinearMLAAttention`` — NoPE MLA + sigmoid output gate.
* ``KimiLinearKDA`` — per-head gated delta-rule linear attention; routes the
  conv + gated-delta scan + conv/recurrent state cache through the hybrid
  ``KdaAttnBackend``.
* ``KimiLinearMLP`` — dense / shared-expert MLP with the SiTU activation.
* ``KimiLinearMoE`` — sigmoid/noaux_tc router + Latent MoE + flashinfer's
  TRT-LLM fused SiTU + shared experts.
* ``KimiLinearDecoderLayer`` + ``KimiLinearModel`` — the AttnRes block-residual data
  flow.
* ``KimiLinearForCausalLM.load_weights`` — stacked / fused-qkv-a / expert
  mappings; post-load absorbed MLA ``w_kc``/``w_vc`` prep.
* ``KimiK3ForConditionalGeneration`` registration.

The multimodal path uses the shared MoonViT3d implementation with K3's
wide-QKV/RMSNorm configuration. At TP8 it runs as item-DP8 (vision TP1) via
``--mm-encoder-tp-mode data`` and gathers exact-size encoder outputs before
splicing them into the text embeddings.

Module hierarchy matches the checkpoint::

    KimiK3ForConditionalGeneration
      language_model (KimiLinearForCausalLM)
        model (KimiLinearModel): embed_tokens, layers[.self_attn/.mlp/...], norm
        lm_head
      vision (KimiK3Vision): vision_tower.*, mm_projector.*
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import torch
import torch.nn.functional as F
from tokenspeed_kernel.ops.activation.triton import (
    add3,
    attnres_column_partials_available,
    attnres_combine,
    attnres_combine_partial_dual,
    attnres_partial,
    attnres_partial_dual,
    sigmoid_mul,
)
from tokenspeed_kernel.ops.attention.kda import KdaOutputNorm
from tokenspeed_kernel.ops.attention.mla import (
    mla_normalize_project_query,
    validate_mla_query_projection,
)
from tokenspeed_kernel.ops.communication import allreduce_fusion_lane
from tokenspeed_kernel.ops.communication.flashinfer import get_flashinfer_moe_alltoall
from tokenspeed_kernel.ops.communication.peer_weights import (
    ExpertPartition,
    create_peer_weight_store,
)
from tokenspeed_kernel.ops.gemm import (
    kimi3_mla_qkv_gate_projection,
    kimi3_qkvfab_projection,
    kimi3_qkvfab_projection_gates_sigmoid,
    kimi3_router_projection,
    kimi3_shared_down_projection,
    kimi3_shared_situ_projection,
    linear_attnres_partials,
    linear_attnres_partials_available,
    mv_rmsnorm_gated,
    mv_rmsnorm_gated_sigmoid,
    mv_rmsnorm_gated_sigmoid_supported,
    mv_rmsnorm_gated_supported,
)
from tokenspeed_kernel.ops.model.kimi_k3 import (
    KimiK3MoeTailLayer,
    KimiK3MoeTailShape,
    KimiK3NextMix,
    kimi_k3_moe_tail,
    kimi_k3_moe_tail_applies_attn_norm,
    kimi_k3_moe_tail_expert_layout,
    pack_kimi_k3_moe_tail_layer,
    prepare_kimi_k3_moe_tail,
)
from tokenspeed_kernel.ops.moe import (
    kimi3_sigmoid_bias_topk_shared_down,
    kimi3_sigmoid_bias_topk_sorted,
    kimi3_sorted_routing_accepts,
    kimi3_sorted_routing_fuses_shared_down,
    kimi3_sorted_routing_scratch,
    kimi3_sorted_routing_supported,
    kimi3_topk_carries_shared_down,
    latent_moe_decode_pipeline_available,
    latent_moe_input_projections,
    try_latent_moe_input_projections,
)
from tokenspeed_kernel.ops.moe._cute_dsl.latent_down import KimiK3LatentDownOp
from tokenspeed_kernel.ops.moe._cute_dsl.latent_tail import multicast_backend_available
from tokenspeed_kernel.ops.quantization import quantize_fp8_with_gate
from tokenspeed_kernel.ops.quantization.flashinfer import fp4_quantize
from tokenspeed_kernel.ops.residual import attn_res_fwd, attn_res_fwd_available
from tokenspeed_kernel.ops.tuning import is_warming_up
from tokenspeed_kernel.platform import current_platform, pdl_enabled
from torch import nn

from tokenspeed.runtime.configs.kimi_k3_config import KimiK3Config, KimiLinearConfig
from tokenspeed.runtime.distributed.comm_manager import CommManager
from tokenspeed.runtime.distributed.comm_ops import (
    COMM_ONESHOT_MAX_BYTES,
    acquire_all_reduce_outputs,
    all_gather,
    all_reduce,
    can_acquire_all_reduce_outputs,
    reduce_scatter,
    token_all_gather,
    token_reduce_scatter,
)
from tokenspeed.runtime.distributed.mapping import DenseLayerMapping, Mapping
from tokenspeed.runtime.distributed.pp_stage import PPStageState, pp_layer_window
from tokenspeed.runtime.execution.breakable_cuda_graph import capture_live_rows
from tokenspeed.runtime.execution.forward_step import (
    DecodeLadderArgs,
    get_batch_sizes_to_capture,
    get_is_capture_mode,
    get_is_cuda_graph_phase,
)
from tokenspeed.runtime.execution.query_shard import scatter_count
from tokenspeed.runtime.layers.activation import SituAndMul
from tokenspeed.runtime.layers.dense.fp8 import Fp8LinearMethod
from tokenspeed.runtime.layers.dense.peer_weights import DensePeerWeights
from tokenspeed.runtime.layers.dense.unquant import UnquantizedLinearMethod
from tokenspeed.runtime.layers.dense.w8a8_fp8 import w8a8_fp8_per_channel_mm
from tokenspeed.runtime.layers.layernorm import (
    RMSNorm,
    _get_process_group,
)
from tokenspeed.runtime.layers.linear import (
    ColumnParallelLinear,
    DPRowParallelLinear,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from tokenspeed.runtime.layers.moe.expert import MoELayer, moe_expert_weight_dtype
from tokenspeed.runtime.layers.moe.latent import (
    DOWN_MAILBOX_MAX_TOKENS,
    Kimi3LatentProjection,
    Kimi3MoEExecutionPlan,
    LatentMoELayer,
    latent_moe_expert_shared_all_reduce,
)
from tokenspeed.runtime.layers.moe.loader import build_moe_checkpoint_loader
from tokenspeed.runtime.layers.moe.peer_weights import MoEPeerWeights
from tokenspeed.runtime.layers.moe.schema import ExpertCheckpointSchema
from tokenspeed.runtime.layers.moe.topk import (
    ExpertLocationDispatchInfo,
    StandardTopKOutput,
    TopK,
    TopKOutput,
    TopKOutputFormat,
)
from tokenspeed.runtime.layers.moe.utils import (
    All2AllBackend,
    RoutingMethodType,
    get_all2all_backend,
    get_moe_backend,
)
from tokenspeed.runtime.layers.quantization.base_config import QuantizationConfig
from tokenspeed.runtime.layers.quantization.fp8 import Fp8Config
from tokenspeed.runtime.layers.quantization.modelopt_mixed import (
    preprocess_fp8_pb_wo_weights,
)
from tokenspeed.runtime.layers.quantization.mxfp4 import (
    Mxfp4Config,
    preprocess_mxfp4_checkpoint_weights,
)
from tokenspeed.runtime.layers.shared_expert_tp import (
    SharedExpertCommunication,
    initialize_shared_expert_group,
    shared_expert_mapping,
    validate_shared_expert_settings,
)
from tokenspeed.runtime.layers.vocab_parallel_embedding import VocabParallelEmbedding
from tokenspeed.runtime.model_loader.weight_utils import (
    bind_or_copy,
    default_weight_loader,
    sharded_weight_loader,
)
from tokenspeed.runtime.models.base.causal_lm import BaseCausalLM, RoutedExpertShape
from tokenspeed.runtime.models.deepseek_v3 import (
    DeepseekV3AttentionMLA,
    absorb_mla_kv_b_proj,
)
from tokenspeed.runtime.models.kimi_k3_comm import (
    K3_SHARED_RS_MAX_TOKENS,
    K3AttnComm,
    K3MoeTailComm,
    ProjectedWindows,
    RowWindows,
    moe_takes_owned_rows,
    project_attention_partial,
)
from tokenspeed.runtime.models.kimi_k3_projection import (
    KimiKDAColumnProj,
    KimiMLAColumnProj,
    KimiMLAReplicatedProj,
    validate_projection_quantization,
    validate_projection_settings,
)
from tokenspeed.runtime.models.moonvit import MoonViTVisionPath
from tokenspeed.runtime.moe.expert_location import (
    ExpertLocationMetadata,
    ModelConfigForExpertLocation,
    get_global_expert_location_metadata,
)
from tokenspeed.runtime.multimodal.embedder import (
    EncoderSpec,
    VisionEmbedder,
)
from tokenspeed.runtime.multimodal.inputs import (
    Modality,
)
from tokenspeed.runtime.utils import add_prefix, ceil_div, make_layers
from tokenspeed.runtime.utils.cuda_stream import StreamFork, graph_branches_overlap
from tokenspeed.runtime.utils.env import envs, global_server_args_dict

if TYPE_CHECKING:
    from tokenspeed_kernel.ops.communication._iris.kimi_k3 import K3IrisState
    from tokenspeed_kernel.ops.moe._cute_dsl.k3_decode import (
        KimiK3DecodeAttentionLayer,
        KimiK3DecodeMoE,
        KimiK3DecodeMoELayer,
    )
    from tokenspeed_kernel.thirdparty.cute_dsl.k3_decode.attn_res.prepared import (
        PreparedAttnRes,
    )

    from tokenspeed.runtime.execution.context import ForwardContext
    from tokenspeed.runtime.multimodal.encoder_cudagraph import (
        EncoderForwardStepRunner,
    )

logger = logging.getLogger(__name__)


# ===----------------------------------------------------------------------=== #
# Multimodal vision path
# ===----------------------------------------------------------------------=== #


class KimiK3Vision(MoonViTVisionPath):
    """K3 MoonViT3d tower and patchmergerv2 projector.

    The encoder decomposition intentionally matches Kimi-K2.5: patch embedding
    and patch merging stay eager while only the shape-stable transformer block
    loop is captured. Keeping this object separate from the text wrapper also
    lets the top-level ``image_encoder`` callable be replaced by ModelExecutor's
    CUDA-graph wrapper without changing checkpoint parameter names.
    """

    def load_weight(
        self,
        name: str,
        loaded_weight: torch.Tensor,
        params_dict: dict[str, nn.Parameter],
    ) -> None:
        name = name.replace("wqkv.", "attn.qkv_proj.")
        name = name.replace("wo.", "attn.proj.")
        name = name.replace("mm_projector.proj.0", "mm_projector.linear_1")
        name = name.replace("mm_projector.proj.2", "mm_projector.linear_2")
        if name not in params_dict:
            raise ValueError(f"Weight {name} not found in Kimi-K3 vision model")
        param = params_dict[name]
        weight_loader = getattr(param, "weight_loader", default_weight_loader)
        weight_loader(param, loaded_weight)


# ===----------------------------------------------------------------------=== #
# Text sublayers: dense MLP (SiTU), NoPE-MLA attention, AttnRes helper
# ===----------------------------------------------------------------------=== #


class KimiLinearMLP(nn.Module):
    """Dense / shared-expert MLP with the SiTU (SituGLU) activation.

    Mirrors ``DeepseekV3MLP`` (gate_up_proj + down_proj) but swaps SiLU for the
    Kimi SiTU activation. ``down_proj`` normally reduces its partial sum in
    place because Kimi-K3 runs the AttnRes residual path outside
    ``CommManager`` (see decision D4). EP Kimi can defer the shared-expert
    reduction so one Iris launch reduces it together with the routed latent.
    Unsharded callers use tp_size=1.
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        tp_rank: int,
        tp_size: int,
        tp_group: tuple[int, ...] | None,
        shared_parallel: DenseLayerMapping | None,
        quant_config: QuantizationConfig | None,
        prefix: str,
        reduce_results: bool,
        is_shared_expert: bool,
        activation_situ_beta: float,
        activation_situ_linear_beta: float | None,
    ) -> None:
        super().__init__()
        self.shared_parallel = shared_parallel
        self.shared_communication = None
        if self.shared_parallel is not None:
            if intermediate_size % self.shared_parallel.tp_size:
                raise ValueError(
                    "Shared-expert intermediate channels must be divisible by TP size"
                )
            if (
                not is_shared_expert
                or reduce_results
                or (tp_rank, tp_size, tp_group)
                != (
                    shared_parallel.tp_rank,
                    shared_parallel.tp_size,
                    shared_parallel.tp_group,
                )
            ):
                raise ValueError(
                    "Shared-expert TP requires matching explicit TP geometry and deferred reduction"
                )
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            tp_size=tp_size,
            tp_rank=tp_rank,
            tp_group=tp_group,
            quant_config=quant_config,
            prefix=add_prefix("gate_up_proj", prefix),
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            reduce_results=reduce_results,
            tp_size=tp_size,
            tp_rank=tp_rank,
            tp_group=tp_group,
            quant_config=quant_config,
            prefix=add_prefix("down_proj", prefix),
        )
        self.act_fn = SituAndMul(
            beta=activation_situ_beta, linear_beta=activation_situ_linear_beta
        )
        self.is_shared_expert = is_shared_expert

    def forward(
        self, x: torch.Tensor, down_out: torch.Tensor | None = None
    ) -> torch.Tensor:
        if x.size(0) == 0:
            return x
        if self.is_shared_expert:
            x = kimi3_shared_situ_projection(
                x,
                self.gate_up_proj.weight,
                beta=self.act_fn.beta,
                linear_beta=self.act_fn.linear_beta,
            )
            x = kimi3_shared_down_projection(
                x,
                self.down_proj.weight,
                out=down_out,
            )
            if self.down_proj.reduce_results and self.down_proj.tp_size > 1:
                x = all_reduce(x, self.down_proj.tp_group)
            return x
        gate_up, _ = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        if down_out is not None:
            # Direct-write partial (unquantized bf16 shared experts only):
            # lands the TP partial straight into the fused-AR lane slice.
            torch.mm(x, self.down_proj.weight.t(), out=down_out)
            return down_out
        x, _ = self.down_proj(x)
        return x


class KimiLinearMLAAttention(DeepseekV3AttentionMLA):
    """Kimi-K3 full-attention layer: NoPE MLA + optional sigmoid output gate.

    Reuses ``DeepseekV3AttentionMLA`` wholesale (absorbed decode, chunked
    prefill, MLA kernels, latent KV pool) with two K3 deltas:

    * **NoPE** via the parent's ``skip_rope=True`` — no rotary embedding is
      built and every rope application in the parent is already guarded by
      ``self.rotary_emb is not None``.
    * **Output gate** (``mla_use_output_gate``): ``attn_out *= sigmoid(g_proj(x))``
      injected before the single ``o_proj`` call.

    ``reduce_attn_results=True`` (unlike DeepSeek's deferred RSAG reduce) so
    ``o_proj`` all-reduces here — the AttnRes path does not use
    ``CommManager`` to fold the attention comm into the residual.
    """

    def __init__(
        self,
        config: KimiLinearConfig,
        mapping: Mapping,
        hidden_size: int,
        num_heads: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        q_lora_rank: int | None,
        kv_lora_rank: int,
        rope_theta: float = 10000,
        rope_scaling: dict | None = None,
        max_position_embeddings: int = 8192,
        quant_config: QuantizationConfig | None = None,
        layer_id=None,
        prefix: str = "",
        reduce_attn_results: bool = True,
        alt_stream: torch.cuda.Stream | None = None,
        *,
        qkv_parallel: DenseLayerMapping | None,
        output_parallel: DenseLayerMapping | None,
        indexer_output_size: int = 0,
        **kwargs,
    ) -> None:
        # The parent factories construct the final modules once, without a
        # transient replicated weight allocation for every sharded layer.
        self.qkv_parallel = qkv_parallel
        self.output_parallel = output_parallel
        self._indexer_output_size = indexer_output_size
        self.use_output_gate = config.mla_use_output_gate
        # Fused gated-layout row widths; _make_qkv_a_projection (invoked from
        # super().__init__) fills them only for the gated layout.
        self._qkv_a_width: int | None = None
        self._gate_width: int | None = None
        # Without Q-LoRA the parent skips the factory that builds the gate.
        if self.use_output_gate and q_lora_rank is None:
            raise ValueError("Gated MLA requires Q-LoRA (q_lora_rank must not be None)")
        if qkv_parallel is not None and not self.use_output_gate:
            raise ValueError("MLA QKV TP requires the gated q-lora projection")
        super().__init__(
            config=config,
            mapping=mapping,
            hidden_size=hidden_size,
            num_heads=num_heads,
            qk_nope_head_dim=qk_nope_head_dim,
            qk_rope_head_dim=qk_rope_head_dim,
            v_head_dim=v_head_dim,
            q_lora_rank=q_lora_rank,
            kv_lora_rank=kv_lora_rank,
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            max_position_embeddings=max_position_embeddings,
            quant_config=quant_config,
            layer_id=layer_id,
            prefix=prefix,
            reduce_attn_results=reduce_attn_results,
            alt_stream=alt_stream,
            skip_rope=True,  # K3 MLA is NoPE (mla_use_nope=True)
        )

    def _make_qkv_a_projection(
        self, *, quant_config: QuantizationConfig | None, prefix: str
    ) -> nn.Module:
        """Build the gated QKV-A layout directly, replicated or column-sharded."""
        if self.use_output_gate:
            # The gate projection shares its input with the a-projections, so
            # its per-rank shard rides the same GEMV: one weight laid out as
            # [q_a | kv_a+rope | g_shard] x hidden. (The dsv3 min-latency
            # kernel is shape-locked to 2112 rows and measures below nvjet's
            # effective bandwidth here anyway.)
            self._qkv_a_width = (
                self.q_lora_rank + self.kv_lora_rank + self.qk_rope_head_dim
            )
            self._gate_width = (
                self.num_heads * self.v_head_dim // self.mapping.attn.tp_size
            )
            fused_prefix = add_prefix("fused_qkv_a_proj_with_mqa", prefix)
            fused_out = self._qkv_a_width + self._gate_width
            # FP8_PB_WO (w8a8) fused projection: pad the output rows to the
            # 128-block grid so Fp8LinearMethod keeps the flashinfer
            # blockscale GEMM (which requires N % 128 == 0) instead of the
            # Triton fallback. Rows use the PRIVATE [gate | q_a | kv_a | pad]
            # order (_FP8_FUSED_QKV_A_ORDER): all boundaries 128-aligned, so
            # checkpoint codes and scales load verbatim (zero
            # requantization); the zero pad rows complete kv_a's ragged
            # trailing block and are sliced off right after the GEMM.
            # bf16/mxfp4 checkpoints take pad 0, keep the canonical
            # [q_a | kv_a | gate] order, and construct exactly as before.
            self._fused_qkv_a_pad_rows = 0
            self._fused_qkv_a_fp8_layout = False
            if _fused_qkv_a_uses_fp8(quant_config, prefix):
                padded_out = ceil_div(fused_out, 128) * 128
                self._fused_qkv_a_pad_rows = padded_out - fused_out
                self._fused_qkv_a_fp8_layout = True
                fused_out = padded_out
            if self.qkv_parallel is not None:
                projection = KimiMLAColumnProj(
                    hidden=self.hidden_size,
                    rows=self._qkv_a_width + self._gate_width,
                    indexer_output_size=(
                        0 if self._fused_qkv_a_fp8_layout else self._indexer_output_size
                    ),
                    parallel=self.qkv_parallel,
                    block_fp8=self._fused_qkv_a_fp8_layout,
                    prefix=fused_prefix,
                )
                method = (
                    quant_config.get_quant_method(projection, fused_prefix)
                    if quant_config is not None
                    else None
                )
                validate_projection_quantization(projection, method, fused_prefix)
                return projection
            return KimiMLAReplicatedProj(
                self.hidden_size,
                fused_out,
                bias=False,
                quant_config=quant_config,
                prefix=fused_prefix,
            )
        return super()._make_qkv_a_projection(quant_config=quant_config, prefix=prefix)

    def _make_output_projection(
        self,
        *,
        quant_config: QuantizationConfig | None,
        prefix: str,
        reduce_attn_results: bool,
    ) -> nn.Module:
        """Shard only the projection; attention heads and caches retain their mapping."""
        if self.output_parallel is not None:
            projection = DPRowParallelLinear(
                self.num_heads * self.v_head_dim,
                self.hidden_size,
                parallel=self.output_parallel,
                params_dtype=torch.get_default_dtype(),
                quant_config=quant_config,
                prefix=add_prefix("o_proj", prefix),
            )
            validate_projection_quantization(
                projection, projection.quant_method, add_prefix("o_proj", prefix)
            )
            return projection
        return super()._make_output_projection(
            quant_config=quant_config,
            prefix=prefix,
            reduce_attn_results=reduce_attn_results,
        )

        if (
            self.use_output_gate
            and self.q_b_proj.weight.dtype not in _FP8_WEIGHT_DTYPES
        ):
            validate_mla_query_projection(
                self.fused_qk_layernorm.weight_q_a,
                self.fused_qk_layernorm.weight_kv_a,
                self.q_b_proj.weight,
                eps=self.q_a_layernorm.variance_epsilon,
                qk_nope_head_dim=self.qk_nope_head_dim,
                qk_rope_head_dim=self.qk_rope_head_dim,
            )

    def _split_fused_qkv_a(
        self, qkv_gate: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Split the fused a-projection output by the active row layout.

        FP8 checkpoints load the PRIVATE [gate | q_a | kv_a] order
        (_FP8_FUSED_QKV_A_ORDER, 128-aligned boundaries, verbatim scales);
        bf16/mxfp4 keep the canonical [q_a | kv_a | gate].
        """
        if self._fused_qkv_a_fp8_layout:
            # Locked to the assembly order: a layout change edits the
            # constant, and this assertion turns any drift into a loud
            # failure instead of silently mis-splitting the projections.
            assert _FP8_FUSED_QKV_A_ORDER == (
                "g_proj",
                "q_a_proj",
                "kv_a_proj_with_mqa",
            )
            gate, q_a, latent_cache = qkv_gate.split(
                [
                    self._gate_width,
                    self.q_lora_rank,
                    self.kv_lora_rank + self.qk_rope_head_dim,
                ],
                dim=-1,
            )
        else:
            q_a, latent_cache, gate = qkv_gate.split(
                [
                    self.q_lora_rank,
                    self.kv_lora_rank + self.qk_rope_head_dim,
                    self._gate_width,
                ],
                dim=-1,
            )
        return q_a, latent_cache, gate

    def _project_qkv_gate_a(
        self,
        hidden_states: torch.Tensor,
        ctx: "ForwardContext",
        comm_manager: CommManager,
        block_scale: torch.Tensor | None,
        attnres_partial_args: tuple | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The fused a-projection GEMM of the gated layout, before any norm.

        Returns:
            q_a: Raw q latent ``[T, q_lora_rank]``.
            latent_cache: Raw latent KV and RoPE cache row.
            gate: Local output-gate shard.
        """
        dp_or_empty = self.qkv_parallel is not None or hidden_states.shape[0] == 0
        if (
            dp_or_empty
            or block_scale is not None
            or self.fused_qkv_a_proj_with_mqa.weight.dtype in _FP8_WEIGHT_DTYPES
        ):
            # Sharded and quantized weights must go through the Linear module,
            # not the raw-BF16 producer fusions below. Keep standalone partials
            # after the prequantized GEMM, and before it on the other paths.
            prequantized = block_scale is not None and not dp_or_empty
            if attnres_partial_args is not None and not prequantized:
                attnres_partial_dual(*attnres_partial_args)
            if self.qkv_parallel is not None and block_scale is None:
                # Q, KV, and gate are consumed within this attention layer.
                qkv_gate = self.fused_qkv_a_proj_with_mqa.forward_intermediate(
                    hidden_states, ctx=ctx
                )
            else:
                qkv_gate, _ = self.fused_qkv_a_proj_with_mqa(
                    hidden_states,
                    block_scale,
                    torch.bfloat16 if prequantized else None,
                    ctx=ctx,
                )
            if attnres_partial_args is not None and prequantized:
                attnres_partial_dual(*attnres_partial_args)
            if dp_or_empty or self._fused_qkv_a_pad_rows:
                qkv_gate = qkv_gate[..., : self._qkv_a_width + self._gate_width]
            # DP Linear already restores complete local rows. Empty owners
            # likewise skip the ordinary attention communication.
            if not dp_or_empty:
                qkv_gate = comm_manager.pre_attn_comm(qkv_gate, ctx)
            q_a, latent_cache, gate = self._split_fused_qkv_a(qkv_gate)
        elif attnres_partial_args is not None:
            blocks, weight_a, weight_b, eps, scratch_a, scratch_b = attnres_partial_args
            qkv_gate = linear_attnres_partials(
                hidden_states,
                self.fused_qkv_a_proj_with_mqa.weight,
                blocks,
                weight_a,
                weight_b,
                scratch_a,
                scratch_b,
                eps=eps,
            )
            qkv_gate = comm_manager.pre_attn_comm(qkv_gate, ctx)
            q_a, latent_cache, gate = qkv_gate.split(
                [
                    self.q_lora_rank,
                    self.kv_lora_rank + self.qk_rope_head_dim,
                    self._gate_width,
                ],
                dim=-1,
            )
        else:
            projection = kimi3_mla_qkv_gate_projection(
                hidden_states,
                self.fused_qkv_a_proj_with_mqa.weight,
                self._qkv_a_width,
            )
            if projection.packed is not None:
                qkv_gate = comm_manager.pre_attn_comm(projection.packed, ctx)
                q_a, latent_cache, gate = qkv_gate.split(
                    [
                        self.q_lora_rank,
                        self.kv_lora_rank + self.qk_rope_head_dim,
                        self._gate_width,
                    ],
                    dim=-1,
                )
            else:
                qkv = comm_manager.pre_attn_comm(projection.qkv, ctx)
                q_a, latent_cache = qkv.split(
                    [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
                    dim=-1,
                )
                gate = projection.gate
        return q_a, latent_cache, gate

    def _project_q_latent_gated(
        self,
        hidden_states: torch.Tensor,
        ctx: "ForwardContext",
        comm_manager: CommManager,
        block_scale: torch.Tensor | None,
        attnres_partial_args: tuple | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Project MLA Q, latent KV, and the local output gate in one GEMM.

        Returns:
            query: Normalized and projected MLA query.
            latent_cache: Compressed latent KV and RoPE cache row.
            gate: Local output-gate shard.
            absorbed_query: Optional decode query projected into latent key space.
        """
        q_a, latent_cache, gate = self._project_qkv_gate_a(
            hidden_states, ctx, comm_manager, block_scale, attnres_partial_args
        )
        return self._project_query(hidden_states, q_a, latent_cache, gate, ctx)

    def _project_query(
        self,
        hidden_states: torch.Tensor,
        q_a: torch.Tensor,
        latent_cache: torch.Tensor,
        gate: torch.Tensor | None,
        ctx: ForwardContext | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Normalize q_a and kv_a, then project the query (and absorbed query)."""
        kv_a = latent_cache[..., : self.kv_lora_rank]
        if q_a.shape[0] == 0:
            # Empty owners joined QKV but have no local norm or attention work.
            return (
                hidden_states.new_empty((0, self.q_b_proj.output_size_per_partition)),
                latent_cache,
                gate,
                None,
            )
        if self.q_b_proj.weight.dtype in _FP8_WEIGHT_DTYPES:
            # FP8-resident q_b (FP8_PB_WO w8a8): mla_normalize_project_query
            # consumes a raw bf16 weight, so fall back to the unfused parent
            # recipe — fused q_a/kv_a norms, then the quantized q_b GEMM.
            # No absorbed-query preparation on this path; forward_absorb
            # projects the query itself when absorbed_query is None.
            q_norm = torch.empty_like(q_a)
            if q_a.size(0) > 0:
                self.fused_qk_layernorm(
                    input_q_a=q_a, input_kv_a=kv_a, output_q_a=q_norm
                )
            q = self.q_b_proj(q_norm)[0]
            return q, latent_cache, gate, None
        q, absorbed_query = mla_normalize_project_query(
            q_a,
            kv_a,
            self.fused_qk_layernorm.weight_q_a,
            self.fused_qk_layernorm.weight_kv_a,
            self.q_b_proj.weight,
            eps=self.q_a_layernorm.variance_epsilon,
            prepare_absorbed_query=ctx is not None and ctx.num_extends == 0,
            qk_nope_head_dim=self.qk_nope_head_dim,
            qk_rope_head_dim=self.qk_rope_head_dim,
        )
        return q, latent_cache, gate, absorbed_query

    def can_fuse_attnres_partials(
        self,
        hidden_states: torch.Tensor,
        args: tuple,
    ) -> bool:
        if self.qkv_parallel is not None:
            return False
        projection = self.fused_qkv_a_proj_with_mqa
        if projection is None:
            return False
        blocks, weight_a, weight_b, eps, scratch_a, scratch_b = args
        return linear_attnres_partials_available(
            hidden_states,
            projection.weight,
            blocks,
            weight_a,
            weight_b,
            scratch_a,
            scratch_b,
            eps=eps,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        ctx: "ForwardContext",
        comm_manager,
        block_scale: torch.Tensor | None = None,
        attnres_partial_args: tuple | None = None,
        *,
        projection_out: torch.Tensor | RowWindows | None,
    ) -> torch.Tensor | ProjectedWindows:
        has_tokens = hidden_states.shape[0] > 0
        # Empty owners need QKV only when peers share its projection weights.
        if has_tokens or self.qkv_parallel is not None:
            if self.use_output_gate:
                q, latent_cache, gate, absorbed_query = self._project_q_latent_gated(
                    hidden_states,
                    ctx,
                    comm_manager,
                    block_scale,
                    attnres_partial_args,
                )
            else:
                if attnres_partial_args is not None:
                    attnres_partial_dual(*attnres_partial_args)
                q, latent_cache = self._project_q_latent(
                    hidden_states, ctx, comm_manager, block_scale
                )
                gate = None
                absorbed_query = None
        if not has_tokens:
            # Finish any O collective after QKV, without local attention work.
            if self.output_parallel is None:
                return hidden_states
            width = self.num_local_heads * self.v_head_dim
            # Ordinary collectives require empty owners to match peers' format.
            if self.use_output_gate and self.o_proj.supports_fp8_group128_input:
                empty = hidden_states.new_empty((0, width), dtype=torch.float8_e4m3fn)
                scales = hidden_states.new_empty((0, width // 128), dtype=torch.float32)
            else:
                empty = hidden_states.new_empty((0, width))
                scales = None
            return self.o_proj(empty, scale=scales, ctx=ctx, out=projection_out)[0]
        fuse_value_gate = (
            gate is not None
            and ctx.num_extends == 0
            and ctx.attn_backend.supports_mla_projected_value_decode
            and not self.o_proj.supports_fp8_group128_input
        )
        expanded = self._prefill_prologue_before_break(positions, q, latent_cache, ctx)
        attn_output = self._attn(
            positions,
            q,
            latent_cache,
            ctx,
            expanded=expanded,
            output_gate=gate if fuse_value_gate else None,
            absorbed_query=absorbed_query,
        )
        return self._gate_project_output(
            attn_output,
            None if fuse_value_gate else gate,
            ctx,
            projection_out=projection_out,
        )

    def _gate_project_output(
        self,
        attn_output: torch.Tensor,
        gate: torch.Tensor | None,
        ctx: "ForwardContext",
        *,
        projection_out: torch.Tensor | RowWindows | None,
    ) -> torch.Tensor | ProjectedWindows:
        """``o_proj(attn_output * sigmoid(gate))``, the gate skipped when None
        (absent, or already applied by the value projection).

        Returns:
            The ``o_proj`` partial (written into ``projection_out`` when given),
            with its round when ``projection_out`` is ``RowWindows``.
        """
        if gate is not None:
            if self.o_proj.supports_fp8_group128_input:
                values, scales = quantize_fp8_with_gate(
                    attn_output,
                    gate,
                    norm_weight=None,
                    eps=0.0,
                    enable_pdl=pdl_enabled(),
                )
                return self.o_proj(values, scale=scales, ctx=ctx, out=projection_out)[0]
            attn_output = sigmoid_mul(attn_output, gate)
        if projection_out is not None:
            # K3AttnComm supplies this only for the unbiased BF16 TP shard.
            return project_attention_partial(
                attn_output, self.o_proj.weight, projection_out
            )
        output, _ = self.o_proj(attn_output, ctx=ctx)
        return output

    def o_proj_input(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        ctx: "ForwardContext",
        comm_manager,
        *,
        projection,
    ) -> torch.Tensor:
        """This rank's gated BF16 o-projection input [T, heads * 128] for T > 0.

        Args:
            positions: The token positions, passed to the attention core.
            hidden_states: The attention input [T, hidden].
            ctx: The forward context.
            comm_manager: The layer's communication manager.
            projection: Computes the packed [q_a | kv_a | gate] projection.
        """
        packed = comm_manager.pre_attn_comm(projection(hidden_states), ctx)
        q_a, latent_cache, gate = packed.split(
            [
                self.q_lora_rank,
                self.kv_lora_rank + self.qk_rope_head_dim,
                self._gate_width,
            ],
            dim=-1,
        )
        q, latent_cache, gate, absorbed_query = self._project_query(
            hidden_states, q_a, latent_cache, gate, ctx
        )
        fused = (
            ctx.num_extends == 0
            and ctx.attn_backend.supports_mla_projected_value_decode
            and not self.o_proj.supports_fp8_group128_input
        )
        attn_output = self._attn(
            positions,
            q,
            latent_cache,
            ctx,
            expanded=None,
            output_gate=gate if fused else None,
            absorbed_query=absorbed_query,
        )
        return attn_output if fused else sigmoid_mul(attn_output, gate)

    def decode_weights(self) -> tuple[torch.Tensor, ...]:
        """The weights one decode step reads, in reading order.

        The packed [q_a | kv_a | gate] projection, q_b, the absorbed key and
        value projections (once derived) and the o-projection.
        """
        absorbed = tuple(w for w in (self.w_kc, self.w_vc) if w is not None)
        projection = self.fused_qkv_a_proj_with_mqa.weight
        return (projection, self.q_b_proj.weight, *absorbed, self.o_proj.weight)

    def input_projection_parts(self) -> tuple[torch.Tensor, ...]:
        """MLA loads [q_a | kv_a | gate] as a single weight."""
        return (self.fused_qkv_a_proj_with_mqa.weight,)

    def pack_input_projection(self) -> torch.Tensor:
        """Return the already packed MLA input projection."""
        return self.fused_qkv_a_proj_with_mqa.weight


def _sliced_scratch(like: torch.Tensor, slot: int, n_tokens: int):
    """The (m, s, acc) scratch views for the first ``n_tokens`` rows."""
    m, s_, acc = _attnres_scratch(like, slot=slot)
    return m[:n_tokens], s_[:n_tokens], acc[:n_tokens]


def _apply_attn_res(
    prefix_sum: torch.Tensor,
    block_residual: torch.Tensor,
    proj: nn.Module,
    norm: RMSNorm,
    num_valid_blocks: int,
    out_norm: RMSNorm | None = None,
    *,
    delta: torch.Tensor | None = None,
    block_write_idx: int = -1,
) -> torch.Tensor:
    """AttnRes mixing: a learned softmax attention over block-residual snapshots.

    Candidates are the ``num_valid_blocks`` historical snapshots
    ``block_residual[:num_valid_blocks]`` plus the current ``prefix_sum``, mixed
    by a learned per-block weight ``softmax(RMSNorm(v) @ (norm.weight *
    proj.weight))`` (mirrors the checkpoint's ``modeling_kimi.py``), replacing
    the plain residual add on the Kimi-K3 AttnRes path. The fused ``attn_res``
    kernel does the whole mix in fp32 (it sits on the global residual backbone,
    where bf16 rounding would drift the stream), with a torch fallback for
    unsupported shapes. Both paths are CUDA-graph capture-compatible.

    ``block_residual`` is block-major ``[num_blocks, T, hidden]``. When
    ``out_norm`` is given, the following RMSNorm is fused into the kernel
    epilogue and the normed mix is returned.

    In a prefill-graph capture the kernel also takes the replay's live row
    count: padded rows enter as zero embeddings and every layer keeps them
    zero, so their results are stored without reading their candidates.
    """
    if num_valid_blocks <= 0 and delta is None and block_write_idx < 0:
        return prefix_sum if out_norm is None else out_norm(prefix_sum)

    # Calls that do not append a snapshot only need the valid rows. Preserve the
    # tightly sliced contract used by backends without in-kernel snapshot writes.
    kernel_blocks = (
        block_residual if block_write_idx >= 0 else block_residual[:num_valid_blocks]
    )
    return attn_res_fwd(
        prefix_sum,
        kernel_blocks,
        proj.weight.reshape(-1),
        norm.weight,
        norm.variance_epsilon,
        out_norm_weight=None if out_norm is None else out_norm.weight,
        out_norm_eps=None if out_norm is None else out_norm.variance_epsilon,
        delta=delta,
        num_valid_blocks=num_valid_blocks,
        block_write_idx=block_write_idx,
        live_rows=capture_live_rows(),
    )


@dataclass(frozen=True)
class _AttnResMixSpec:
    """One AttnRes mix with its following RMSNorm, as ``_apply_attn_res`` takes it."""

    block_residual: torch.Tensor
    res_weight: torch.Tensor
    rms_weight: torch.Tensor
    eps: float
    out_norm_weight: torch.Tensor
    out_norm_eps: float
    num_valid_blocks: int
    block_write_idx: int
    # Next layer's projection applied while gathering, or None if it projects its own.
    next_weight: torch.Tensor | None
    gather_next_projection: bool


@dataclass
class _AttentionPremix:
    """A layer's fast-path AttnRes attention-input mix, ``attnres_combine``'s
    operands, for the previous layer's MoE tail to apply as it gathers the
    residual. ``out`` receives the mixed input if the tail did."""

    weight: torch.Tensor
    norm_weight: torch.Tensor
    eps: float
    scratch: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    out: torch.Tensor | None = None


@dataclass
class _AttentionBankPremix:
    """A layer's AttnRes attention-input mix over its block snapshots, for the
    previous layer's gathered MoE tail to apply. ``out`` receives the mixed
    input if the tail did; the tail then also stored the snapshot it owes."""

    mix: _AttnResMixSpec
    out: torch.Tensor | None = None


@dataclass
class _GatedProjectionReduce:
    """A layer's attention reduce, ``K3AttnComm.attn_reduce``'s operands, for
    its KDA attention to run with the gated o-projection in one launch.
    ``result`` receives ``(prefix_sum, hidden)`` if the attention did."""

    comm: K3AttnComm
    prefix_sum: torch.Tensor
    combine: tuple
    mlp_wp: torch.Tensor
    result: tuple[torch.Tensor, torch.Tensor] | None = None

    def __call__(
        self,
        x: torch.Tensor,
        gate: torch.Tensor,
        norm_weight: torch.Tensor,
        weight: torch.Tensor,
        norm_eps: float,
    ) -> torch.Tensor | None:
        """The reduced hidden rows, or None where the fused launch does not
        serve these rows and the attention projects them itself."""
        if not self.comm.gated_projection_reduce_available(
            x, gate, norm_weight, weight, self.prefix_sum, self.combine, self.mlp_wp
        ):
            return None
        self.result = self.comm.gated_projection_reduce(
            x,
            gate,
            norm_weight,
            weight,
            norm_eps,
            self.prefix_sum,
            self.combine,
            self.mlp_wp,
        )
        return self.result[1]


# Below this, the replicated AttnRes mix costs too little to shard by rows.
_K3_SHARDED_RESIDUAL_MIN_TOKENS = 1024


class _ShardedResidualStream:
    """Per-forward state of a TP8 residual stream kept row-sharded across layers.

    Rank ``r`` keeps rows ``[r * local_rows, ...)``, ``local_rows = ceil(rows /
    8)``, ``owned_rows`` of them (fewer on the last ranks of an uneven split).
    A MoE tail that finishes its rank's consecutive residual rows can push the
    next layer's mixed, normalized input instead of the residual (``activation``),
    leaving ``prefix_sum`` with this rank's rows only (``sharded``), plus the
    next layer's input projection when ``next_mix`` asked for it
    (``projection``). Snapshot slots it fills hold only those rows
    (``sharded_blocks``) until ``unshard`` gathers them for a consumer that
    reads every row.
    """

    def __init__(self, group, rank: int, world_size: int, rows: int) -> None:
        self.group = group
        self.rows = rows
        self.local_rows = ceil_div(rows, world_size)
        self.first_row, self.owned_rows = self.owned_span(rows, rank, world_size)
        self.next_mix: _AttnResMixSpec | None = None
        self.activation: torch.Tensor | None = None
        self.projection: torch.Tensor | None = None
        self.sharded = False
        self.sharded_blocks: list[int] = []

    @staticmethod
    def owned_span(rows: int, rank: int, world_size: int) -> tuple[int, int]:
        """The first row and the count of the rows ``rank`` keeps of ``rows``."""
        local_rows = ceil_div(rows, world_size)
        first_row = min(rank * local_rows, rows)
        return first_row, min(local_rows, rows - first_row)

    def gather(self, prefix: torch.Tensor) -> torch.Tensor:
        """Return every row of a residual that holds this rank's rows."""
        return K3AttnComm.gather_rows(prefix, self.rows, self.group)

    def finish(
        self,
        result: torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor | None],
        block_residual: torch.Tensor,
    ) -> torch.Tensor:
        """Record a layer output: the full residual, or (owned rows, next input,
        next input projection or None)."""
        if isinstance(result, tuple):
            prefix, self.activation, self.projection = result
            self.sharded = True
            if self.next_mix.block_write_idx >= 0:
                self.sharded_blocks.append(self.next_mix.block_write_idx)
            return prefix
        self.unshard(None, block_residual)
        return result

    def unshard(
        self, prefix: torch.Tensor | None, block_residual: torch.Tensor
    ) -> torch.Tensor | None:
        """Gather the residual and the owned snapshot rows; drop the next input."""
        if self.sharded and prefix is not None:
            prefix = self.gather(prefix)
        for slot in self.sharded_blocks:
            rows = block_residual[
                slot, self.first_row : self.first_row + self.owned_rows
            ]
            block_residual[slot].copy_(self.gather(rows))
        self.sharded_blocks.clear()
        self.sharded = False
        self.activation = None
        self.projection = None
        return prefix


def _decode_verify_width() -> int:
    """Token rows per request of every decode forward: the verify width under
    speculative decoding, else 1."""
    args = global_server_args_dict
    if args["speculative_algorithm"]:
        return int(args["speculative_num_draft_tokens"])
    return 1


def _decode_graph_rows() -> set[int]:
    """Token rows of each decode graph the executor captures (its resolved batch
    ladder); speculative verify runs the verify width per request."""
    args = global_server_args_dict
    per_request = _decode_verify_width()
    ladder = get_batch_sizes_to_capture(
        DecodeLadderArgs(
            cudagraph_capture_sizes=args["cudagraph_capture_sizes"],
            max_num_seqs=args["max_num_seqs"],
            data_parallel_size=args["mapping"].attn.dp_size,
            disable_cuda_graph_padding=args["disable_cuda_graph_padding"],
            max_cudagraph_capture_size=args["max_cudagraph_capture_size"],
        )
    )
    return {batch * per_request for batch in ladder}


def _decode_live_rows(ctx: ForwardContext) -> torch.Tensor | None:
    """A decode forward's live token rows as a [1] INT32 device count, else None.

    It is the KDA layers' last query offset, which every decode metadata refresh
    rewrites in place (a padded graph replay counts only its live requests), so a
    captured graph reads each replay's count.
    """
    if not ctx.forward_mode.is_decode():
        return None
    return ctx.attn_backend.linear_attn_backend.forward_metadata.query_start_loc[-1:]


def _moe_tail_shape(
    config: KimiLinearConfig, mapping: Mapping, weight_dtype: str
) -> KimiK3MoeTailShape | None:
    """The sizes a fused MoE layer tail would serve here, or None where the
    deployment rules one out.

    The tail runs a whole layer after attention as one launch per rank of a
    tensor-parallel group, so attention and the experts must share that group
    with no attention data, expert or pipeline parallelism. Its rows are one
    request's decode step (``_decode_verify_width``); a prefill-only role
    never decodes. The tail reduces across the ranks in its own order and
    fuses the residual add and the norms, so the deterministic-collective and
    unfused-norm modes keep the regular path. ``weight_dtype`` is the routed
    experts' stored format.
    """
    args = global_server_args_dict
    if (
        config.num_experts is None
        or config.routed_expert_hidden_size is None
        or mapping.pp_size != 1
        or mapping.attn.dp_size != 1
        or mapping.moe.ep_size != 1
        or mapping.attn.tp_group != mapping.moe.tp_ep_group
        or args["disaggregation_mode"] == "prefill"
        or args["force_deterministic_rsag"]
        or args["batch_invariant_collectives"]
        or args["layer_boundary_norm"] == "unfused"
    ):
        return None
    return KimiK3MoeTailShape(
        rows=_decode_verify_width(),
        hidden_size=config.hidden_size,
        tp_size=mapping.attn.tp_size,
        num_heads=config.num_attention_heads,
        head_dim=config.v_head_dim,
        num_experts=config.num_experts,
        top_k=config.num_experts_per_token,
        latent_size=config.routed_expert_hidden_size,
        intermediate_size=config.moe_intermediate_size,
        shared_intermediate_size=config.moe_intermediate_size
        * config.num_shared_experts,
        weight_dtype=weight_dtype,
        num_expert_groups=config.num_expert_group,
        topk_groups=config.topk_group,
        scoring_func=config.moe_router_activation_func,
        routed_scaling_factor=config.routed_scaling_factor,
        renormalize=config.moe_renormalize,
        situ_beta=config.activation_situ_beta,
        situ_linear_beta=config.activation_situ_linear_beta,
    )


def _moe_tail_expert_layout(
    config: KimiLinearConfig, mapping: Mapping, weight_dtype: str
) -> str | None:
    """The routed-expert bank layout the MoE tail reads, when a tail serves
    this deployment; the MoE layers store their banks in it."""
    shape = _moe_tail_shape(config, mapping, weight_dtype)
    return None if shape is None else kimi_k3_moe_tail_expert_layout(shape)


def _moe_tail_reads_layer(layer: "KimiLinearDecoderLayer") -> bool:
    """Whether the MoE tail reads ``layer``'s weights as the layer stores
    them: unquantized, unsplit attention projections whose o-projection
    input is gated (the tail takes it in BF16), BF16 router, latent and
    shared-expert weights, and a whole latent down projection with its norm.
    Otherwise the model keeps the regular path, whose kernels read the tail's
    expert bank layout too."""
    attn, moe = layer.self_attn, layer.block_sparse_moe
    kda = isinstance(attn, KimiLinearKDA)
    # An ungated MLA layer may have no fused projection to read.
    projection = (
        () if kda or not attn.use_output_gate else attn.input_projection_parts()
    )
    dense = (
        attn.o_proj.weight,
        *projection,
        moe.gate.weight,
        moe.routed_expert_down_proj.weight,
        moe.routed_expert_up_proj.weight,
        moe.shared_experts.gate_up_proj.weight,
        moe.shared_experts.down_proj.weight,
    )
    return (
        attn.qkv_parallel is None
        and attn.output_parallel is None
        and (kda or attn.use_output_gate)
        and all(weight.dtype == torch.bfloat16 for weight in dense)
        and moe.routed_expert_norm is not None
        and not moe.routed_expert_down_proj.narrowed
    )


def _situ_betas(config: KimiLinearConfig) -> tuple[float, float | None]:
    """(situ_beta, situ_linear_beta); every K3 MLP runs SiTU, so fail loud
    on any other ``hidden_act`` instead of silently running SiTU anyway."""
    if config.hidden_act != "situ":
        raise ValueError(
            f"KimiLinear MLPs only implement the 'situ' activation, got "
            f"{config.hidden_act!r}"
        )
    return (config.activation_situ_beta, config.activation_situ_linear_beta)


# FP8 storage dtypes accepted by the FP8-resident paths (matches the
# quantization layers' width: e4m3fn on NVIDIA, e4m3fnuz on older ROCm).
_FP8_WEIGHT_DTYPES = (torch.float8_e4m3fn, torch.float8_e4m3fnuz)

# Shared-expert and dense MLP modules in checkpoint naming.
_K3_DENSE_MLP_MODULE = re.compile(r"(\.shared_experts\.|\.mlp\.)(gate|up|down)_proj$")


def _dense_mlp_quant_config(
    quant_config: QuantizationConfig | None,
) -> QuantizationConfig | None:
    """Quantization config for K3's shared-expert and dense MLPs.

    Their fused SiTU/down kernels consume BF16 weights. Under an MXFP4 config
    these MLPs are built unquantized: MXFP4-serialized MLP weights are
    dequantized at load (``preprocess_mxfp4_checkpoint_weights``) and BF16
    ones load as-is. Other configs, such as the compressed-tensors config of
    ``moonshotai/Kimi-K3``, are passed through unchanged.
    """
    return None if isinstance(quant_config, Mxfp4Config) else quant_config


# FP8_PB_WO fused_qkv_a PRIVATE row layout (FP8 mode only). Segments are
# REORDERED to [gate | q_a | kv_a | zero tail pad] so that every segment
# boundary lands on the 128-row scale-block grid: the gate shard
# (num_heads*v_head_dim/attn_tp) and q_a (q_lora_rank) are 128-multiples,
# and kv_a (kv_lora_rank + rope = 576) sits last so its ragged half block is
# completed by the zero pad rows (which dequantize to exact zeros under any
# scale). Codes and scale rows are copied VERBATIM from the checkpoint — no
# requantization anywhere. bf16/mxfp4 checkpoints keep the canonical
# [q_a | kv_a | gate] order; consumers must split through
# ``KimiLinearMLAAttention._split_fused_qkv_a``, never with checkpoint
# offsets.
_FP8_FUSED_QKV_A_ORDER = ("g_proj", "q_a_proj", "kv_a_proj_with_mqa")


def _fused_qkv_a_uses_fp8(quant_config, layer_prefix: str) -> bool:
    """Whether the fused a-projection must be built FP8-resident.

    Real ModelOpt exports carry both the fused aliases and the per-segment
    entries, but either alone must suffice: the alias
    (``fused_qkv_a_proj_with_mqa``) or any source segment (q_a / kv_a / MLA
    g) resolving to FP8_PB_WO selects the FP8 layout. Segments that disagree
    (some FP8_PB_WO, some unquantized) cannot be fused verbatim — fail with
    the actual routes instead of a misleading 128-alignment error later.
    """
    fp8_pb_wo_route = getattr(quant_config, "fp8_pb_wo_route", None)
    if fp8_pb_wo_route is None:
        return False
    segment_routes = {
        leaf: fp8_pb_wo_route(add_prefix(leaf, layer_prefix))
        for leaf in ("q_a_proj", "kv_a_proj_with_mqa", "g_proj")
    }
    segment_values = set(segment_routes.values())
    if "w8a8" in segment_values and None in segment_values:
        raise ValueError(
            "fused_qkv_a segments are partially FP8_PB_WO-quantized; all of "
            f"q_a/kv_a/g must agree to fuse verbatim: {segment_routes}"
        )
    alias_route = fp8_pb_wo_route(add_prefix("fused_qkv_a_proj_with_mqa", layer_prefix))
    return alias_route == "w8a8" or "w8a8" in segment_values


def _assemble_fp8_fused_qkv_a(
    segments: list[tuple[torch.Tensor, torch.Tensor]],
    total_rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stack FP8 segments and their scale grids verbatim, zero tail pad.

    Args:
        segments: ``(codes_fp8 [n_i, K], scale_f32 [ceil(n_i/128), K/128])``
            in the fused row order; every segment except the last must be a
            128-row multiple so the scale grids concatenate 1:1.
        total_rows: Fused row count (the constructor's 128-padded output).

    Returns:
        ``(codes_fp8 [total_rows, K], scale_f32 [total_rows/128, K/128])``
        with bit-identical segment codes/scales and exact-zero pad rows.
    """
    k = segments[0][0].shape[1]
    n_real = sum(weight.shape[0] for weight, _ in segments)
    if total_rows % 128 or total_rows < n_real:
        raise ValueError(
            f"fused rows {total_rows} must be a 128-multiple covering "
            f"{n_real} segment rows"
        )
    device = segments[0][0].device
    fused_w = torch.zeros(total_rows, k, dtype=torch.float8_e4m3fn, device=device)
    fused_s = torch.ones(
        total_rows // 128, (k + 127) // 128, dtype=torch.float32, device=device
    )
    row = 0
    block = 0
    for index, (weight, scale) in enumerate(segments):
        if weight.dtype not in _FP8_WEIGHT_DTYPES:
            raise TypeError(f"fused segment {index} must be FP8, got {weight.dtype}")
        rows = weight.shape[0]
        if index < len(segments) - 1 and rows % 128:
            raise ValueError(
                f"interior fused segment {index} has {rows} rows; only the "
                "last segment may be ragged on the 128 grid"
            )
        nblocks = (rows + 127) // 128
        if scale.shape != (nblocks, fused_s.shape[1]):
            raise ValueError(
                f"segment {index} scale shape {tuple(scale.shape)} does not "
                f"match its {rows}x{k} codes"
            )
        fused_w[row : row + rows] = weight.to(device)
        fused_s[block : block + nblocks] = scale.to(device)
        row += rows
        block += nblocks
    # Any remaining scale rows (fully-pad blocks) keep the 1.0 guard: their
    # zero codes dequantize to exact zeros under any scale.
    return fused_w, fused_s


def _k3_local_moe_blocks(config, mapping: Mapping) -> int:
    """MoE blocks this pipeline stage runs, which is what the rotation sees.

    Only the base model's blocks rotate. The draft builds one block and runs it
    every step, so it states its own count rather than deriving one from the
    target checkpoint's layers.
    """
    if mapping.pp_size > 1:
        start, end = pp_layer_window(config.num_hidden_layers, mapping)
    else:
        start, end = 0, config.num_hidden_layers
    freq = config.moe_layer_freq
    return sum(
        1
        for layer in range(start, end)
        if layer >= config.first_k_dense_replace and layer % freq == 0
    )


def _shard_k3_latent_projection(mapping: Mapping, hidden_size: int) -> bool:
    """Whether to shard K3's routed latent projections without attention DP.

    The platform test is what keeps a shard away from the packed input
    projection: that path exists only under ``execution_plan.use_native``,
    which follows ``native_latent_moe_available()`` and so is AMD-only. The two
    are mutually exclusive by platform, not by any condition visible at the
    call site. It asks the platform rather than ``torch.version.hip``, which
    answers only about AMD and so admits NPU, where the multicast op's device
    is not addressable at all.

    True on an NVIDIA generation without the fabric: the multicast op declines
    at construction and the projection stays replicated, so the width decision
    is made downstream rather than here.
    """
    return (
        mapping.attn.dp_size == 1
        and current_platform().is_nvidia
        and mapping.moe.tp_ep_size > 1
        and hidden_size % mapping.moe.tp_ep_size == 0
    )


def _k3_trtllm_situ_internal_activation_dtype(
    quant_config: QuantizationConfig | None, prefix: str
) -> str:
    """Activation trait for FlashInfer TRT-LLM SiTU MoE by expert weight dtype.

    MXFP4 SiTU cubins are w4a8 (activations quantized to MXFP8 -> ``"fp8"``);
    NVFP4 SiTU runs w4a4 with the kernel wrapper quantizing the bf16 input to
    NVFP4 itself, which the kernel registry models as ``"input"``.
    """
    if quant_config is not None and quant_config.moe_weight_dtype(prefix) == "nvfp4":
        return "input"
    return "fp8"


# ===----------------------------------------------------------------------=== #
# Text decoder layers
# ===----------------------------------------------------------------------=== #


class KimiKDAMergedProj(nn.Module):
    """Merged KDA input projections: ``[q | k | v | g | f_a | b]``, one GEMM.

    All six consume the post-norm hidden states. q/k/v/g/b shard per-head
    over the attention TP group; ``f_a`` (low-rank decay-gate down
    projection) is replicated, so each rank carries a full copy. The ``q|k|v``
    slice reproduces the layout the hybrid backend's conv expects; ``g``,
    ``f_a`` and ``b`` (beta logits) ride along as strided slices, replacing two
    extra latency-bound GEMVs per layer. Loader ``shard_id`` in
    {"q","k","v","g","f_a","b"}.

    bf16 checkpoints (mxfp4 recipe): rows pad to a multiple of 16
    (off-multiple row counts fall off cublasLt's fast M=1 tactic, 30us vs
    13us at 6284 vs 6288 x 7168) and the GEMM is plain bf16 — unchanged.

    FP8_PB_WO checkpoints (``fp8_block_quant=True``): the buffer stays
    FP8-resident with a per-[128, 128]-block f32 dequant scale grid, and the
    used rows pad straight to the 128 grid (3206 -> 3328 @tp16,
    6284 -> 6400 @tp8; the bf16 16-row alignment does not apply here) so the
    w8a8 blockscale GEMM keeps the flashinfer kernel (N % 128 == 0). Every
    segment offset (0/p/2p/3p/4p/4p+head_dim) is 128-aligned, so the
    checkpoint's per-segment scale grids concatenate directly with no
    requantization; the zero pad rows share ``b``'s trailing block scale and
    dequantize to exact zeros (pad lemma).

    Per-channel FP8 checkpoints (``fp8_channel_quant=True``, e.g. a per-layer
    ``*self_attn*`` FP8 override): the buffer stays FP8-resident with one f32
    dequant scale per output row, so each segment's scales load row-for-row
    at the same offsets as its codes; rows keep the bf16 16-row alignment
    and the zero pad rows carry scale 1.
    """

    _ROW_ALIGN = 16

    def __init__(
        self,
        hidden_size: int,
        proj: int,
        num_heads: int,
        head_dim: int,
        tp_rank: int,
        tp_size: int,
        fp8_block_quant: bool = False,
        *,
        fp8_channel_quant: bool,
    ) -> None:
        super().__init__()
        if fp8_block_quant and fp8_channel_quant:
            raise ValueError("FP8 block and per-channel quantization are exclusive")
        self.proj_local = proj // tp_size
        self.local_num_heads = num_heads // tp_size
        self.head_dim = head_dim
        self.tp_rank = tp_rank
        self.fp8_block_quant = fp8_block_quant
        self.fp8_channel_quant = fp8_channel_quant
        self.quant_method: Fp8LinearMethod | None = None
        p = self.proj_local
        self._offsets = {
            "q": 0,
            "k": p,
            "v": 2 * p,
            "g": 3 * p,
            "f_a": 4 * p,
            "b": 4 * p + head_dim,
        }
        self._rows = {
            "q": p,
            "k": p,
            "v": p,
            "g": p,
            "f_a": head_dim,
            "b": self.local_num_heads,
        }
        used = 4 * p + head_dim + self.local_num_heads
        self.used_rows = used
        if fp8_block_quant:
            if p % 128 or head_dim % 128 or hidden_size % 128:
                raise ValueError(
                    "FP8 merged KDA projection requires 128-aligned segment "
                    f"offsets, got proj_local={p} head_dim={head_dim} "
                    f"hidden_size={hidden_size}"
                )
            total = ceil_div(used, 128) * 128
            # Zero codes: the pad rows (and any unwritten row) dequantize to
            # exact zeros under any scale.
            self.weight = nn.Parameter(
                torch.zeros(total, hidden_size, dtype=torch.float8_e4m3fn),
                requires_grad=False,
            )
            self.weight_scale_inv = nn.Parameter(
                torch.ones(total // 128, hidden_size // 128, dtype=torch.float32),
                requires_grad=False,
            )
            self.weight_scale_inv.weight_loader = self._load_scale
            # Zero-initialized buffers make a missing shard silently read as
            # zeros; track loads explicitly and verify at post_load_weights.
            self._loaded_weight_shards: set[str] = set()
            self._loaded_scale_shards: set[str] = set()
        elif fp8_channel_quant:
            total = ceil_div(used, self._ROW_ALIGN) * self._ROW_ALIGN
            self.weight = nn.Parameter(
                torch.zeros(total, hidden_size, dtype=torch.float8_e4m3fn),
                requires_grad=False,
            )
            self.weight_scale = nn.Parameter(
                torch.ones(total, 1, dtype=torch.float32), requires_grad=False
            )
            self.weight_scale.weight_loader = self._load_channel_scale
            self._loaded_weight_shards = set()
            self._loaded_scale_shards = set()
        else:
            total = ceil_div(used, self._ROW_ALIGN) * self._ROW_ALIGN
            # Explicit bf16: default-dtype fp32 would cost +6 GiB/rank and starve the KV budget.
            self.weight = nn.Parameter(
                torch.empty(total, hidden_size, dtype=torch.bfloat16)
            )
            # Padding rows are never read back, but keep them finite.
            self.weight.data[used:].zero_()
        self.weight.weight_loader = self._load_weight

    def _shard_rows(self, loaded: torch.Tensor, shard_id: str) -> torch.Tensor:
        """This rank's rows of a checkpoint segment (``f_a`` is replicated)."""
        rows = self._rows[shard_id]
        if shard_id == "f_a":
            return loaded
        return loaded.narrow(0, self.tp_rank * rows, rows)

    def _load_channel_scale(
        self, param: nn.Parameter, loaded_scale: torch.Tensor, shard_id: str
    ) -> None:
        """Place a segment's per-output-channel scales at its row offset."""
        src = self._shard_rows(loaded_scale.reshape(-1, 1), shard_id)
        start = self._offsets[shard_id]
        param.data[start : start + self._rows[shard_id]].copy_(src)
        self._loaded_scale_shards.add(shard_id)

    def _load_weight(
        self, param: nn.Parameter, loaded_weight: torch.Tensor, shard_id: str
    ) -> None:
        fp8_resident = self.fp8_block_quant or self.fp8_channel_quant
        if fp8_resident and loaded_weight.dtype not in _FP8_WEIGHT_DTYPES:
            raise TypeError(
                "FP8-resident merged KDA projection cannot load a "
                f"{loaded_weight.dtype} shard (bf16 refit of FP8 KDA weights "
                "is unsupported)."
            )
        rows = self._rows[shard_id]
        src = self._shard_rows(loaded_weight, shard_id)
        start = self._offsets[shard_id]
        param.data[start : start + rows].copy_(src)
        if fp8_resident:
            self._loaded_weight_shards.add(shard_id)

    def _load_scale(
        self, param: nn.Parameter, loaded_scale: torch.Tensor, shard_id: str
    ) -> None:
        """Concatenate the checkpoint's per-segment scale grids in place.

        Segment offsets are all 128-aligned, so each shard's scale rows map
        1:1 onto the merged grid. ``f_a`` is replicated; ``b``'s <=96-row
        shard lives inside the checkpoint's single scale block regardless of
        rank, and the zero pad rows in the trailing block dequantize to
        exact zeros under it.
        """
        block_start = self._offsets[shard_id] // 128
        if shard_id in ("f_a", "b"):
            src = loaded_scale[:1]
            nblocks = 1
        else:
            nblocks = self._rows[shard_id] // 128
            src = loaded_scale.narrow(0, self.tp_rank * nblocks, nblocks)
        param.data[block_start : block_start + nblocks].copy_(src)
        self._loaded_scale_shards.add(shard_id)

    def verify_fp8_load_complete(self) -> None:
        """Raise if any FP8 segment or scale shard never loaded.

        The FP8 buffers are zero-initialized, so a dropped shard would
        otherwise silently project to zeros.
        """
        if not (self.fp8_block_quant or self.fp8_channel_quant):
            return
        expected = set(self._rows)
        missing_weights = expected - self._loaded_weight_shards
        missing_scales = expected - self._loaded_scale_shards
        if missing_weights or missing_scales:
            raise RuntimeError(
                "FP8 merged KDA projection incompletely loaded: missing "
                f"weight shards {sorted(missing_weights)}, scale shards "
                f"{sorted(missing_scales)}."
            )

    def forward(
        self,
        x: torch.Tensor,
        *,
        ctx: ForwardContext | None,
        gate_sigmoid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, None]:
        """Return the fused local projection, matching the DP Linear interface.

        ``gate_sigmoid`` (BF16 weights, where
        ``kimi3_qkvfab_projection_gates_sigmoid`` holds) also receives the
        FP32 sigmoid of the output gate ``g``.
        """
        if x.shape[0] == 0:
            return x.new_empty((0, self.used_rows)), None
        if self.fp8_channel_quant:
            output = w8a8_fp8_per_channel_mm(
                x, self.weight.t(), self.weight_scale, x.dtype
            )
        elif self.quant_method is not None:
            output = self.quant_method.apply(
                self,
                x,
                bias=None,
                block_scale=None,
                output_dtype=x.dtype,
            )
        else:
            output = kimi3_qkvfab_projection(
                x,
                self.weight,
                weight_scale=self.weight_scale_inv if self.fp8_block_quant else None,
                gate_sigmoid=(
                    None if gate_sigmoid is None else (gate_sigmoid, self._offsets["g"])
                ),
            )
        return output, None


class KimiLinearKDA(nn.Module):
    """KDA (Kimi Delta Attention) linear-attention sublayer.

    Gated delta-rule: ``q/k/v_proj`` + short causal conv (SiLU), a decay gate
    ``f_b(f_a(x))`` combined with a **per-head** ``A_log[num_heads]`` (stored in
    the checkpoint as a zero-padded ``[head_dim]`` buffer) / per-(head,
    channel) ``dt_bias``, a per-head ``beta``, then the gated-delta scan (``fla``
    ``chunk_kda`` for prefill), a gated RMSNorm with the ``g_proj`` sigmoid output
    gate, and ``o_proj``.

    The layer owns the projections + gates + output norm and routes the conv +
    gated-delta scan + conv/recurrent state cache through the hybrid attention
    backend (``ctx.attn_backend`` -> ``KdaAttnBackend``), mirroring
    ``Qwen3_5GatedDeltaNet``. The ``q/k/v_conv1d_weight`` parameters only hold the
    conv kernels; the convolution itself runs in the backend.
    """

    def __init__(
        self,
        config: KimiLinearConfig,
        mapping: Mapping,
        layer_id: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        *,
        qkv_parallel: DenseLayerMapping | None,
        output_parallel: DenseLayerMapping | None,
    ) -> None:
        super().__init__()
        self.config = config
        self.mapping = mapping
        self.layer_id = layer_id
        self.qkv_parallel = qkv_parallel
        self.output_parallel = output_parallel

        la = config.linear_attn_config
        if not la.get("use_full_rank_gate", False):
            # The reference has a low-rank g_a_proj/g_b_proj output-gate variant;
            # only the full-rank g_proj (what the K3 checkpoint uses) is wired
            # here. Fail loudly instead of surfacing missing-weight errors.
            raise NotImplementedError(
                "KimiLinearKDA only implements the full-rank output gate "
                "(linear_attn_config.use_full_rank_gate=True)."
            )
        self.num_heads = la["num_heads"]
        self.head_dim = la["head_dim"]
        self.conv_size = la["short_conv_kernel_size"]
        self.gate_lower_bound = la.get("gate_lower_bound")
        proj = self.num_heads * self.head_dim
        hidden = config.hidden_size

        # KDA parallelism reads the linear-attention mapping: it defaults to
        # the attention TP width and diverges only under the
        # MLA-DP + linear-attn-TP hybrid.
        tp_rank = mapping.linear_attn.tp_rank
        tp_size = mapping.linear_attn.tp_size
        tp_group = mapping.linear_attn.tp_group
        self.local_num_heads = self.num_heads // tp_size
        proj_local = proj // tp_size

        def _col(in_f, out_f, name):
            return ColumnParallelLinear(
                in_f,
                out_f,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix(name, prefix),
                tp_rank=tp_rank,
                tp_size=tp_size,
                tp_group=tp_group,
            )

        # One merged GEMM replaces four per-head-sharded projections + the qkv concat.
        # FP8_PB_WO checkpoints keep the merged buffer FP8-resident (w8a8
        # blockscale GEMM); everything else stays bf16 exactly as before.
        fp8_pb_wo_route = getattr(quant_config, "fp8_pb_wo_route", None)
        merged_fp8 = (
            fp8_pb_wo_route is not None
            and fp8_pb_wo_route(add_prefix("q_proj", prefix)) == "w8a8"
        )
        # A per-layer FP8 attention override keeps the merged buffer FP8 with
        # per-channel scales (w8a8 per-token x per-channel GEMM).
        merged_fp8_channel = (
            isinstance(quant_config, Mxfp4Config)
            and quant_config.fp8_override_route(add_prefix("q_proj", prefix)) == "w8a8"
        )
        if qkv_parallel is None:
            self.qkvgb_proj = KimiKDAMergedProj(
                hidden_size=hidden,
                proj=proj,
                num_heads=self.num_heads,
                head_dim=self.head_dim,
                tp_rank=tp_rank,
                tp_size=tp_size,
                fp8_block_quant=merged_fp8,
                fp8_channel_quant=merged_fp8_channel,
            )
        else:
            if merged_fp8_channel:
                raise ValueError("KDA QKV TP supports BF16 or 128x128 block FP8")
            self.qkvgb_proj = KimiKDAColumnProj(
                hidden=hidden,
                proj=proj,
                heads=self.num_heads,
                head_dim=self.head_dim,
                parallel=qkv_parallel,
                block_fp8=merged_fp8,
                prefix=add_prefix("qkvgb_proj", prefix),
            )
            for name in ("q_proj", "k_proj", "v_proj", "g_proj", "f_a_proj", "b_proj"):
                source_prefix = add_prefix(name, prefix)
                method = (
                    quant_config.get_quant_method(self.qkvgb_proj, source_prefix)
                    if quant_config is not None
                    else None
                )
                validate_projection_quantization(self.qkvgb_proj, method, source_prefix)
        # Decay-gate up projection (f_a and beta ride in the merged GEMM).
        self.f_b_proj = _col(self.head_dim, proj, "f_b_proj")

        # q/k/v short-conv kernels [proj_local, 1, W]. The conv itself runs in the
        # backend; these params only hold the weights. Named ``*_conv1d_weight``
        # (plain parameters, no wrapper module) -- the checkpoint's
        # ``<name>_conv1d.weight`` key is remapped in load_weights.
        self.q_conv1d_weight = nn.Parameter(torch.zeros(proj_local, 1, self.conv_size))
        self.k_conv1d_weight = nn.Parameter(torch.zeros(proj_local, 1, self.conv_size))
        self.v_conv1d_weight = nn.Parameter(torch.zeros(proj_local, 1, self.conv_size))

        # A_log is per-head [num_heads] (one log-decay per head). The
        # checkpoint stores it in a [head_dim]-sized buffer with only the first
        # num_heads entries populated (the rest zero-padded), so load this rank's
        # heads [local*rank : local*(rank+1)] and drop the padded tail. dt_bias
        # and the q/k/v conv weights are per-(head, channel), so they shard along
        # dim 0 by the attention TP rank.
        self.A_log = nn.Parameter(
            torch.zeros(self.local_num_heads, dtype=torch.float32)
        )
        _alog_start = self.local_num_heads * tp_rank
        _alog_n = self.local_num_heads

        def _a_log_head_loader(param, loaded_weight):
            param.data.copy_(loaded_weight.narrow(0, _alog_start, _alog_n))

        self.A_log.weight_loader = _a_log_head_loader
        self.dt_bias = nn.Parameter(torch.zeros(proj_local, dtype=torch.float32))
        self.dt_bias.weight_loader = sharded_weight_loader(0, tp_rank)
        for w in (self.q_conv1d_weight, self.k_conv1d_weight, self.v_conv1d_weight):
            w.weight_loader = sharded_weight_loader(0, tp_rank)
        # Fused (q, k, v) conv kernel bank; built once in post_load_weights.
        self.conv_weights: torch.Tensor | None = None

        self.o_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        if output_parallel is None:
            self.o_proj = RowParallelLinear(
                proj,
                hidden,
                bias=False,
                reduce_results=False,  # layer-level fused AR+residual owns the reduce
                tp_rank=tp_rank,
                tp_size=tp_size,
                tp_group=tp_group,
                quant_config=quant_config,
                prefix=add_prefix("o_proj", prefix),
            )
        else:
            self.o_proj = DPRowParallelLinear(
                proj,
                hidden,
                parallel=output_parallel,
                params_dtype=torch.get_default_dtype(),
                quant_config=quant_config,
                prefix=add_prefix("o_proj", prefix),
            )
            validate_projection_quantization(
                self.o_proj, self.o_proj.quant_method, add_prefix("o_proj", prefix)
            )

        if (
            merged_fp8
            and qkv_parallel is None
            and global_server_args_dict["dense_gemm_backend"] == "trtllm_cutedsl"
        ):
            # The merged buffer is not a LinearBase. Register the ordinary
            # FP8 method so loading and warmup discover it like other linears.
            self.qkvgb_proj.quant_method = Fp8LinearMethod(
                Fp8Config(
                    is_checkpoint_fp8_serialized=True,
                    activation_scheme="dynamic",
                    ignored_layers=None,
                    weight_block_size=[128, 128],
                    scale_fmt=None,
                )
            )

    def fuse_conv_weights(self) -> None:
        """Concatenate the loaded q/k/v conv kernels into ``self.conv_weights``.

        A live weight update re-runs this; the bank is written in place so
        captured CUDA graphs keep its address.
        """
        self.conv_weights = bind_or_copy(
            self.conv_weights,
            torch.cat(
                (self.q_conv1d_weight, self.k_conv1d_weight, self.v_conv1d_weight),
                dim=0,
            ).squeeze(1),
        )

    def precomputable_projection_weight(self) -> torch.Tensor | None:
        """The BF16 merged projection weight a caller may apply ahead of
        ``forward``, or None where the projection is quantized or sharded."""
        merged = self.qkvgb_proj
        if (
            self.qkv_parallel is not None
            or not isinstance(merged, KimiKDAMergedProj)
            or merged.fp8_block_quant
            or merged.fp8_channel_quant
            or merged.quant_method is not None
            or merged.weight.dtype != torch.bfloat16
        ):
            return None
        return merged.weight

    def _project_qkvfab(
        self,
        hidden_states: torch.Tensor,
        ctx: ForwardContext | None,
        attnres_partial_args: tuple | None = None,
        precomputed_projection: torch.Tensor | None = None,
        *,
        gate_sigmoid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project every KDA hidden-state consumer.

        ``precomputed_projection`` holds ``hidden_states`` projected by
        ``precomputable_projection_weight()``. ``gate_sigmoid``, from
        ``_o_proj_gate_sigmoid``, receives the output gate's FP32 sigmoid.
        """
        if precomputed_projection is not None and attnres_partial_args is not None:
            raise ValueError("a precomputed projection carries no AttnRes partials")
        if attnres_partial_args is not None and (
            self.qkvgb_proj.fp8_channel_quant
            or self.qkvgb_proj.fp8_block_quant
            or self.qkv_parallel is not None
        ):
            attnres_partial_dual(*attnres_partial_args)
            attnres_partial_args = None
        if precomputed_projection is not None:
            output = precomputed_projection
        elif self.qkv_parallel is not None:
            output = self.qkvgb_proj.forward_intermediate(hidden_states, ctx=ctx)
        elif gate_sigmoid is not None:
            output, _ = self.qkvgb_proj(
                hidden_states, ctx=ctx, gate_sigmoid=gate_sigmoid
            )
        elif attnres_partial_args is None:
            output, _ = self.qkvgb_proj(hidden_states, ctx=ctx)
        else:
            blocks, weight_a, weight_b, eps, scratch_a, scratch_b = attnres_partial_args
            output = linear_attnres_partials(
                hidden_states,
                self.qkvgb_proj.weight,
                blocks,
                weight_a,
                weight_b,
                scratch_a,
                scratch_b,
                eps=eps,
            )
        return self._split_qkvfab(output)

    def _split_qkvfab(
        self, output: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """(q|k|v, g, f_a, beta) views of the merged projection output."""
        proj_local = self.local_num_heads * self.head_dim
        f_a_end = 4 * proj_local + self.head_dim
        return (
            output[:, : 3 * proj_local],
            output[:, 3 * proj_local : 4 * proj_local],
            output[:, 4 * proj_local : f_a_end],
            output[:, f_a_end : self.qkvgb_proj.used_rows],
        )

    def can_fuse_attnres_partials(
        self,
        hidden_states: torch.Tensor,
        args: tuple,
    ) -> bool:
        if self.qkv_parallel is not None:
            return False
        blocks, weight_a, weight_b, eps, scratch_a, scratch_b = args
        return linear_attnres_partials_available(
            hidden_states,
            self.qkvgb_proj.weight,
            blocks,
            weight_a,
            weight_b,
            scratch_a,
            scratch_b,
            eps=eps,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        ctx: "ForwardContext",
        comm_manager,
        block_scale: torch.Tensor | None = None,
        attnres_partial_args: tuple | None = None,
        *,
        projection_out: torch.Tensor | RowWindows | None,
        precomputed_projection: torch.Tensor | None = None,
        output_reduce: _GatedProjectionReduce | None = None,
    ) -> torch.Tensor | ProjectedWindows:
        """This rank's o-projection partial [T, hidden], with its round when
        ``projection_out`` is ``RowWindows``, or with ``output_reduce`` taking
        it, the reduced hidden rows."""
        if (
            hidden_states.shape[0] == 0
            and self.qkv_parallel is None
            and self.output_parallel is None
        ):
            return hidden_states

        h = hidden_states
        num_tokens = h.shape[0]
        hn, hd = self.local_num_heads, self.head_dim

        # Raw (pre-conv) q/k/v projections concatenated; the hybrid backend runs
        # the short causal conv (+ SiLU) and manages the conv / recurrent state
        # cache (``KdaAttnBackend``). g_raw is the raw decay-gate
        # input, beta the per-head logits (sigmoid applied in-kernel).
        gate_sigmoid = self._o_proj_gate_sigmoid(
            h, attnres_partial_args, precomputed_projection, projection_out
        )
        mixed_qkv, out_gate, f_a_out, beta = self._project_qkvfab(
            h,
            ctx,
            attnres_partial_args,
            precomputed_projection,
            gate_sigmoid=gate_sigmoid,
        )
        if num_tokens == 0:
            # Empty owners participate in QKV above and O below, but own no
            # convolution, recurrent-state update, gate or norm work.
            if self.output_parallel is not None:
                # Match the prequantized format used by token-bearing owners.
                if self.o_proj.supports_fp8_group128_input:
                    empty = h.new_empty((0, hn * hd), dtype=torch.float8_e4m3fn)
                    scales = h.new_empty((0, hn * hd // 128), dtype=torch.float32)
                else:
                    empty = h.new_empty((0, hn * hd))
                    scales = None
                return self.o_proj(empty, scale=scales, ctx=ctx, out=projection_out)[0]
            return h
        if gate_sigmoid is not None:
            # Decode rows: the o-projection GEMV applies the gated norm from
            # the input projection's gate sigmoids, bit for bit with the
            # separate norm and mm.
            core_out = self._recurrent_core(mixed_qkv, f_a_out, beta, ctx, None)
            if projection_out is None:
                projection_out = core_out.new_empty(
                    (num_tokens, self.o_proj.weight.shape[0])
                )
            return mv_rmsnorm_gated(
                core_out.contiguous(),
                gate_sigmoid,
                self.o_norm.weight,
                self.o_proj.weight,
                self.o_norm.variance_epsilon,
                projection_out,
            )
        if self.o_proj.supports_fp8_group128_input:
            core_out = self._recurrent_core(mixed_qkv, f_a_out, beta, ctx, None)
            values, scales = quantize_fp8_with_gate(
                core_out,
                out_gate,
                norm_weight=self.o_norm.weight,
                eps=self.o_norm.variance_epsilon,
                enable_pdl=pdl_enabled(),
            )
            return self.o_proj(values, scale=scales, ctx=ctx, out=projection_out)[0]
        if self._o_proj_applies_output_norm(out_gate, projection_out):
            # Decode rows: the o-projection GEMV applies the gated norm itself,
            # bit for bit with the separate norm and mm.
            core_out = self._recurrent_core(mixed_qkv, f_a_out, beta, ctx, None)
            if output_reduce is not None:
                reduced = output_reduce(
                    core_out.contiguous(),
                    out_gate,
                    self.o_norm.weight,
                    self.o_proj.weight,
                    self.o_norm.variance_epsilon,
                )
                if reduced is not None:
                    return reduced
            if projection_out is None:
                projection_out = core_out.new_empty(
                    (num_tokens, self.o_proj.weight.shape[0])
                )
            return mv_rmsnorm_gated_sigmoid(
                core_out.contiguous(),
                out_gate,
                self.o_norm.weight,
                self.o_proj.weight,
                self.o_norm.variance_epsilon,
                projection_out,
            )
        core_out = self._recurrent_core(
            mixed_qkv, f_a_out, beta, ctx, self._output_norm(out_gate)
        )
        if projection_out is not None:
            return project_attention_partial(
                core_out, self.o_proj.weight, projection_out
            )
        output, _ = self.o_proj(core_out, ctx=ctx)
        return output

    def o_proj_input(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        ctx: "ForwardContext",
        comm_manager,
        *,
        projection,
    ) -> torch.Tensor:
        """This rank's BF16 o-projection input [T, heads * head_dim] for T > 0.

        Args:
            positions: Unused; KDA has no positional encoding.
            hidden_states: The attention input [T, hidden].
            ctx: The forward context.
            comm_manager: Unused; KDA needs no attention-side communication here.
            projection: Computes the merged input projection [T, rows].
        """
        del positions, comm_manager
        mixed_qkv, out_gate, f_a_out, beta = self._split_qkvfab(
            projection(hidden_states)
        )
        return self._recurrent_core(
            mixed_qkv, f_a_out, beta, ctx, self._output_norm(out_gate)
        )

    def o_proj_input_and_norm(
        self,
        hidden_states: torch.Tensor,
        ctx: "ForwardContext",
        *,
        projection,
    ) -> tuple[torch.Tensor, KdaOutputNorm]:
        """``o_proj_input``'s rows before the gated output norm, and that
        norm, for a consumer that applies it."""
        mixed_qkv, out_gate, f_a_out, beta = self._split_qkvfab(
            projection(hidden_states)
        )
        core = self._recurrent_core(mixed_qkv, f_a_out, beta, ctx, None)
        return core.contiguous(), self._output_norm(out_gate)

    def decode_weights(self) -> tuple[torch.Tensor, ...]:
        """The weights one decode step reads, in reading order.

        The merged input projection, the decay gate's up projection and the
        o-projection.
        """
        return (self.qkvgb_proj.weight, self.f_b_proj.weight, self.o_proj.weight)

    def input_projection_parts(self) -> tuple[torch.Tensor, ...]:
        """KDA loads its input projection as a single weight."""
        return (self.qkvgb_proj.weight,)

    def pack_input_projection(self) -> torch.Tensor:
        """Return the already packed KDA input projection."""
        return self.qkvgb_proj.weight

    def _recurrent_core(
        self,
        mixed_qkv: torch.Tensor,
        f_a_out: torch.Tensor,
        beta: torch.Tensor,
        ctx: "ForwardContext",
        output_norm: KdaOutputNorm | None,
    ) -> torch.Tensor:
        """Short conv, gates and the delta-rule recurrence: [T, heads * head_dim].

        With ``output_norm`` the result is the gated-RMSNormed o-projection
        input, which the backend's kernels apply where they can.
        """
        num_tokens = mixed_qkv.shape[0]
        hn, hd = self.local_num_heads, self.head_dim
        # The hybrid backend re-splits key_dim/value_dim by attn_tp_size to
        # recover the per-rank head count, so pass the FULL (pre-TP) projection
        # width. The projected tensors (mixed_qkv, g_raw, beta) and the returned
        # core_out are already per-rank from their column-parallel layers, so the
        # output reshape below uses the per-rank head count ``hn``.
        proj = self.num_heads * hd
        # Pass the projection's q|k|v view directly; the backend handles its
        # layout.
        # f_b runs inside the backend: fused into the decode scan kernel, a
        # plain GEMV on the prefill path.
        # Fused [3*proj, k] conv kernel bank, built once in post_load_weights.
        conv_weights = self.conv_weights

        core_out = ctx.attn_backend.forward(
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
            key_dim=proj,
            value_dim=proj,
            attention_tp_size=self.mapping.linear_attn.tp_size,
            head_k_dim=hd,
            head_v_dim=hd,
            f_a_out=f_a_out,
            f_b_weight=self.f_b_proj.weight,
            beta_raw=beta,
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            lower_bound=self.gate_lower_bound,
            layer_id=self.layer_id,
            seq_len=num_tokens,
            output_norm=output_norm,
        )

        return core_out.reshape(num_tokens, hn * hd)

    def _output_norm(self, out_gate: torch.Tensor) -> KdaOutputNorm:
        """The gated RMSNorm that makes the core output the BF16 o-projection input."""
        return KdaOutputNorm(out_gate, self.o_norm.weight, self.o_norm.variance_epsilon)

    def _o_proj_gate_sigmoid(
        self,
        hidden_states: torch.Tensor,
        attnres_partial_args: tuple | None,
        precomputed_projection: torch.Tensor | None,
        projection_out: torch.Tensor | RowWindows | None,
    ) -> torch.Tensor | None:
        """FP32 storage for the output gate's sigmoid, which the input
        projection fills and an o-projection GEMV applying the gated norm
        reads, or None where no such pair serves these rows."""
        proj = self.qkvgb_proj
        if (
            attnres_partial_args is not None
            or precomputed_projection is not None
            or not isinstance(proj, KimiKDAMergedProj)
            or proj.fp8_block_quant
            or proj.fp8_channel_quant
            or proj.quant_method is not None
            or self.o_proj.supports_fp8_group128_input
            or not self._o_proj_is_plain_gemv(projection_out)
            or not kimi3_qkvfab_projection_gates_sigmoid(hidden_states, proj.weight)
        ):
            return None
        gate_sigmoid = hidden_states.new_empty(
            (hidden_states.shape[0], self.local_num_heads * self.head_dim),
            dtype=torch.float32,
        )
        if not mv_rmsnorm_gated_supported(
            gate_sigmoid, self.o_norm.weight, self.o_proj.weight
        ):
            return None
        return gate_sigmoid

    def _o_proj_is_plain_gemv(
        self, projection_out: torch.Tensor | RowWindows | None
    ) -> bool:
        """Whether the o-projection is the GEMV a fused norm reproduces: the
        producer-direct buffer, or a plain unquantized matmul."""
        return projection_out is not None or not (
            self.output_parallel is not None
            or type(self.o_proj.quant_method) is not UnquantizedLinearMethod
            or self.o_proj.quant_method.batch_invariant
            or self.o_proj.reduce_results
        )

    def _o_proj_applies_output_norm(
        self, out_gate: torch.Tensor, projection_out: torch.Tensor | RowWindows | None
    ) -> bool:
        """Whether one o-projection GEMV launch can apply the gated norm too."""
        if not self._o_proj_is_plain_gemv(projection_out):
            # Without the producer-direct buffer, the o-projection's own matmul
            # must be the GEMV that the fused kernel reproduces.
            return False
        return mv_rmsnorm_gated_sigmoid_supported(
            out_gate, self.o_norm.weight, self.o_proj.weight
        )


class KimiLinearMoEGate(nn.Module):
    """Router for Kimi-K3 MoE: linear scorer + noaux_tc correction bias.

    Matches the checkpoint's ``block_sparse_moe.gate.{weight,e_score_correction_bias}``.
    Built inline (rather than reusing ``DeepseekV3.MoEGate``) because Kimi-K3's
    config uses ``num_experts`` where DeepSeek expects ``n_routed_experts``.
    """

    def __init__(self, hidden_size: int, num_experts: int) -> None:
        super().__init__()
        # Keep the checkpoint's BF16 weights at rest. Both the specialized AMD
        # decode GEMV and the portable fallback accumulate router logits in
        # FP32 before exact top-k selection.
        self.weight = nn.Parameter(torch.empty(num_experts, hidden_size))
        self.e_score_correction_bias = nn.Parameter(
            torch.empty(num_experts, dtype=torch.float32)
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return kimi3_router_projection(
            hidden_states,
            self.weight,
        )

    def project_columns(
        self, hidden_states: torch.Tensor, rank: int, ranks: int
    ) -> torch.Tensor:
        """This rank's block of the logits, one of ``ranks`` equal expert blocks."""
        width = self.weight.shape[0] // ranks
        return kimi3_router_projection(
            hidden_states, self.weight.narrow(0, rank * width, width)
        )

    @staticmethod
    def gather_columns(block: torch.Tensor, group: tuple[int, ...]) -> torch.Tensor:
        """All-gather the ranks' expert blocks into the full logits.

        The result may alias the gather backend's workspace for this (group,
        width), which the next gather of the same width reuses, so consume it on
        the issuing stream before that gather. Its width differs from the
        latent's, so the two gathers in flight use separate workspaces.
        """
        # FP32 logits travel as BF16 pairs, so the gather moves their bits unchanged.
        return all_gather(block.view(torch.bfloat16), group, dim=-1).view(torch.float32)


# Largest decode batch routed through split AttnRes. On AMD, larger batches
# would need a separate partials launch, so they use the fused or ordinary
# path instead. NVIDIA's split path remains beneficial through 32 rows.
ATTNRES_SPLIT_MAX_TOKENS = 16 if current_platform().is_amd else 32


# On AMD, the cross-stream waits cost more than the attention/AttnRes overlap
# they buy at every decode size, so AMD never forks. Preserve NVIDIA's policy.
ATTNRES_STREAM_FORK_THRESHOLD = float("inf") if current_platform().is_amd else 0
# On AMD the MoE routing branch also costs more in cross-stream waits than it
# hides, so it stays on the main stream. Preserve NVIDIA's policy.
MOE_ROUTING_STREAM_FORK = not current_platform().is_amd
# Fewest rows whose router splits by expert: TP8 break-even lies at 2000 to 4000 rows by GPU.
_COLUMN_ROUTER_MIN_TOKENS = 4096


def _attnres_mlp_slot(layer_id: int) -> int:
    """Slot (0 or 2) for this layer's mlp-side partial; alternates so a layer
    never reads the buffer its own aux branch is writing for the next one."""
    return 2 * (layer_id % 2)


def _attnres_attn_slot(layer_id: int) -> int:
    """Slot (1 or 3) for this layer's attn-side partial, which the previous
    layer writes; alternates so the combine that reads it never shares a
    buffer with the partial written beside it for the next layer."""
    return 1 + 2 * (layer_id % 2)


_ATTNRES_SCRATCH: list | None = None


def _attnres_scratch(
    like: torch.Tensor, slot: int = 0, cap: int = ATTNRES_SPLIT_MAX_TOKENS
):
    """Shared (m, s, acc) scratch for the split attn_res mixing (bs <= cap).

    slots 1/3 = the attn-side mix, slots 0/2 = the mlp-side mix, each pair
    ping-ponged on layer parity so the hoist needs no ordering edge.
    """
    global _ATTNRES_SCRATCH
    sc = _ATTNRES_SCRATCH
    if (
        sc is None
        or sc[0][2].shape[1] != like.shape[-1]
        or sc[0][2].device != like.device
    ):
        sc = [
            (
                torch.empty(cap, dtype=torch.float32, device=like.device),
                torch.empty(cap, dtype=torch.float32, device=like.device),
                torch.empty(
                    cap, like.shape[-1], dtype=torch.float32, device=like.device
                ),
            )
            for _ in range(4)
        ]
        _ATTNRES_SCRATCH = sc
    return sc[slot]


_ATTNRES_SCORES: torch.Tensor | None = None
# The most snapshots attnres_column_partials_available takes.
_ATTNRES_SCORE_BLOCKS = 11


def _attnres_scores(like: torch.Tensor, slot: int) -> torch.Tensor:
    """Shared FP32 ``[3, blocks, tokens]`` snapshot scores (two dots and the
    inverse RMS) that a fast-path combined launch stores for the next one.

    Slots 0/1 follow the parity of the layer whose partials they score: a
    launch reads one slot while it fills the other for the launch after it.
    """
    global _ATTNRES_SCORES
    scores = _ATTNRES_SCORES
    if scores is None or scores.device != like.device:
        scores = torch.empty(
            2,
            3,
            _ATTNRES_SCORE_BLOCKS,
            ATTNRES_SPLIT_MAX_TOKENS,
            dtype=torch.float32,
            device=like.device,
        )
        _ATTNRES_SCORES = scores
    return scores[slot]


def _pair_attnres_scores(layers, start: int, end: int) -> None:
    """Let each fast-path combined launch also score the snapshots for the
    next one where that launch hoists the following layer's partials over
    the same blocks; a block-write layer mixes its input on another path."""
    for i in range(start, end - 2):
        cur, nxt = layers[i], layers[i + 1]
        if not cur.is_block_write_layer and cur._hoist_next_mlp and nxt._hoist_next_mlp:
            # A plain attribute, not a registered submodule: a registered
            # reference would rename every later layer's parameters
            # (``layers.1._attnres_score_next...``) and the checkpoint
            # loader would not find them.
            object.__setattr__(cur, "_attnres_score_next", layers[i + 2])


_IRIS_MAX_TOKENS = 16384


def _k3_row_shard_min_tokens() -> int:
    """Rows from which the TP8 MoE tail reduce-scatters its rows: the
    variable when set, else 129 on gfx1250 (past the rows the Lamport window
    all-reduces) and 40 elsewhere."""
    import os

    if os.environ.get("TOKENSPEED_KIMI_K3_MOE_ROW_SHARD_MIN_TOKENS"):
        return envs.TOKENSPEED_KIMI_K3_MOE_ROW_SHARD_MIN_TOKENS.get()
    return 129 if getattr(current_platform(), "is_cdna5", False) else 40


_IRIS_BASELINE_PRODUCER_DIRECT_MAX_TOKENS = 48
# Most rows the LM head group's greedy argmax and DSpark walk reduce through
# its word MAX; more (a prefill's rows) keep the all-reduce.
_IRIS_WORD_MAX_ROWS = 1024
# Through this many rows a replicated residual takes the Lamport reduce and gather
# tail; the Iris K3 fused decode row limit.
_IRIS_MOE_GATHER_TAIL_MAX_TOKENS = 192
# Below this, row-sharded router/latent projection idles CUs and loses (8x MI350X).
_IRIS_MOE_ROW_INPUT_MIN_TOKENS = 4096


def prepare_k3_all_reduce_buffers(
    *,
    mapping,
    hidden_size: int,
    routed_hidden_size: int,
    max_num_tokens: int,
    states: dict[tuple[int, ...], "K3IrisState"],
    pull_exchange_max_bytes: int = 0,
    word_max_rows: int = 0,
    topk_merge_max_rows: int = 0,
    topk_merge_rider_bytes: int = 0,
) -> bool:
    """Prepare and retain each Iris-reachable group's buffers before capture.

    A group is reachable when it is node-local, or when it spans gfx1250 nodes
    whose Iris heap maps each other in one fabric domain.
    ``pull_exchange_max_bytes`` sizes the attention group's pull exchange for
    the KVP decode's gathers and records exchange, ``word_max_rows`` its
    word MAX for the greedy argmax and DSpark walk, and
    ``topk_merge_max_rows`` its gather-merge of the KVP decode's owned top-k,
    with ``topk_merge_rider_bytes`` of query riding each row (zero omits
    any)."""
    platform = current_platform()
    if not (platform.is_cdna4 or platform.is_cdna5):
        return False

    max_num_tokens = min(max_num_tokens, _IRIS_MAX_TOKENS)
    if max_num_tokens <= 0:
        return False

    from tokenspeed_kernel.ops.communication._iris.kimi_k3 import (
        allreduce_residual_attnres_max_tokens,
        prepare_k3_communication,
    )
    from tokenspeed_kernel.ops.communication.iris import (
        IRIS_ALL_REDUCE_MAX_BYTES,
        iris_lamport_word_max_supported,
    )

    from tokenspeed.runtime.distributed.comm_backend import get_global_backend
    from tokenspeed.runtime.distributed.comm_backend.auto import AutoBackend

    backend = get_global_backend()
    if not isinstance(backend, AutoBackend):
        return False

    def prepare_group(
        group,
        *,
        staged_max_numel,
        producer_direct_max_numel,
        attnres_max_numel,
        attnres_max_rows,
        enable_lamport,
        moe_tail_max_rows,
        pull_exchange_max_bytes=0,
        word_max_rows=0,
        topk_merge_max_rows=0,
        topk_merge_rider_bytes=0,
    ):
        if not backend.can_prepare_all_reduce_buffers(group, torch.bfloat16):
            return False
        staged_max_numel = min(
            staged_max_numel, IRIS_ALL_REDUCE_MAX_BYTES // torch.bfloat16.itemsize
        )
        state = states.get(group)
        if state is not None:
            all_reduce_too_small = (
                state.all_reduce.staged_max_numel < staged_max_numel
                or state.all_reduce.producer_direct_max_numel
                < producer_direct_max_numel
            )
            pull_exchange_too_small = pull_exchange_max_bytes > 0 and (
                state.pull_exchange is None
                or state.pull_exchange.max_bytes < pull_exchange_max_bytes
            )
            attnres_too_small = attnres_max_rows > 0 and (
                state.attnres is None
                or state.attnres.max_rows < attnres_max_rows
                or state.attnres.max_numel < attnres_max_numel
            )
            moe_tail_too_small = moe_tail_max_rows > 0 and (
                state.sharded is None
                or state.sharded.output.shape[0] < moe_tail_max_rows
            )
            word_max_too_small = word_max_rows > 0 and (
                state.word_max is None or state.word_max.max_rows < word_max_rows
            )
            topk_merge_too_small = topk_merge_max_rows > 0 and (
                state.topk_merge is None
                or state.topk_merge.max_rows < topk_merge_max_rows
                or state.topk_merge.rider_bytes < topk_merge_rider_bytes
            )
            if any(
                (
                    all_reduce_too_small,
                    state.enable_lamport != enable_lamport,
                    pull_exchange_too_small,
                    attnres_too_small,
                    moe_tail_too_small,
                    word_max_too_small,
                    topk_merge_too_small,
                )
            ):
                raise RuntimeError("Cannot grow a prepared K3 Iris state")
            return True
        state = prepare_k3_communication(
            group=_get_process_group(group),
            rank_in_group=group.index(torch.distributed.get_rank()),
            staged_max_numel=staged_max_numel,
            producer_direct_max_numel=producer_direct_max_numel,
            attnres_max_numel=attnres_max_numel,
            attnres_max_rows=attnres_max_rows,
            enable_lamport=enable_lamport,
            sharded_max_rows=moe_tail_max_rows,
            dtype=torch.bfloat16,
            device=torch.device(f"cuda:{torch.cuda.current_device()}"),
            all_reduce=backend.iris.state(group, torch.bfloat16),
            pull_exchange_max_bytes=pull_exchange_max_bytes,
            word_max_rows=word_max_rows,
            topk_merge_max_rows=topk_merge_max_rows,
            topk_merge_rider_bytes=topk_merge_rider_bytes,
        )
        backend.iris.install(group, state.all_reduce)
        if state.pull_exchange is not None:
            backend.iris.install_pull_exchange(group, state.pull_exchange)
        if state.word_max is not None:
            backend.iris.install_word_max(group, state.word_max)
        if state.topk_merge is not None:
            backend.iris.install_topk_merge(group, state.topk_merge)
        states[group] = state
        return True

    attnres_max_rows = min(
        max_num_tokens,
        allreduce_residual_attnres_max_tokens(mapping.attn.tp_size),
    )
    groups_are_equal = mapping.attn.tp_group == mapping.moe.tp_ep_group
    # The Lamport crossover was measured with attention TP8 and MoE TP8.
    tp8_moe = (
        groups_are_equal
        and mapping.attn.tp_size == 8
        and mapping.moe.tp_size == 8
        and mapping.moe.ep_size == 1
    )
    enable_lamport = tp8_moe
    # Keep the full producer-direct window for equal TP8 groups. Its 50K/500
    # C16 gain survives content-sensitive EAGLE3 trajectories; retain 48 tokens
    # for other mappings.
    expand_moe_window = (
        groups_are_equal and mapping.attn.tp_size == 8 and mapping.moe.tp_ep_size == 8
    )
    producer_direct_max_tokens = (
        max_num_tokens
        if expand_moe_window
        else min(max_num_tokens, _IRIS_BASELINE_PRODUCER_DIRECT_MAX_TOKENS)
    )
    # The tail currently implements the measured TP8 Kimi-K3 dimensions.
    # Other widths retain the ordinary reduction and projection contract.
    moe_tail_max_rows = (
        max_num_tokens // 8 * 8
        if tp8_moe
        and mapping.pp_size == 1
        and (hidden_size, routed_hidden_size) == (7168, 3584)
        and max_num_tokens >= _k3_row_shard_min_tokens()
        else 0
    )
    prepared = False
    if mapping.attn.tp_size > 1:
        prepared = prepare_group(
            mapping.attn.tp_group,
            staged_max_numel=max_num_tokens * hidden_size,
            producer_direct_max_numel=(
                producer_direct_max_tokens * (hidden_size + routed_hidden_size)
                if groups_are_equal and mapping.moe.tp_ep_size > 1
                else 0
            ),
            attnres_max_numel=attnres_max_rows * hidden_size,
            attnres_max_rows=attnres_max_rows,
            enable_lamport=enable_lamport,
            moe_tail_max_rows=moe_tail_max_rows,
            pull_exchange_max_bytes=pull_exchange_max_bytes,
            word_max_rows=(
                word_max_rows
                if iris_lamport_word_max_supported(mapping.attn.tp_size)
                else 0
            ),
            topk_merge_max_rows=topk_merge_max_rows,
            topk_merge_rider_bytes=topk_merge_rider_bytes,
        )
    if mapping.moe.tp_ep_size > 1 and not groups_are_equal:
        prepared = (
            prepare_group(
                mapping.moe.tp_ep_group,
                staged_max_numel=max_num_tokens * hidden_size,
                producer_direct_max_numel=producer_direct_max_tokens
                * (hidden_size + routed_hidden_size),
                attnres_max_numel=0,
                attnres_max_rows=0,
                enable_lamport=False,
                moe_tail_max_rows=0,
            )
            or prepared
        )
    return prepared


# Captured graphs retain each shape's address across later batches and layers.
_AMD_MOE_JOIN_LANES: dict[tuple, torch.Tensor] = {}
# Through 64 rows any call keeps its lane; past that, through K3.1's widest
# decode step (48 requests of 6 rows), only the sizes CUDA graphs capture do,
# so eager prefill chunks do not each pin one.
_AMD_MOE_JOIN_LANE_EAGER_MAX_ROWS = 64
_AMD_MOE_JOIN_LANE_MAX_ROWS = 288


def _packed_moe_views(
    buffer: torch.Tensor, rows: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split at a row boundary so both producers have contiguous destinations."""
    return buffer[:rows], buffer[rows:].view(rows, -1)


def _pack_moe_prefill(moe: KimiLinearMoE, like: torch.Tensor) -> bool:
    """Combine the two BF16 sums within one page of an 8K prefill chunk."""
    if (
        len(like.shape) != 2
        or like.shape[1] != 7168
        or not 8064 <= like.shape[0] <= 8192
        or like.dtype != torch.bfloat16
    ):
        return False
    mapping = moe.mapping
    return (
        current_platform().is_cdna5
        and moe.routed_hidden == 3584
        and moe.execution_plan.use_native
        and moe.experts.supports_out
        and mapping.world_size == 8
        and mapping.nnodes == 2
        and mapping.moe.tp_size == 8
        and mapping.moe.ep_size == 1
        and not global_server_args_dict["force_deterministic_rsag"]
        and not global_server_args_dict["batch_invariant_collectives"]
    )


def _amd_moe_join_lane(like: torch.Tensor, width: int) -> torch.Tensor | None:
    """Reuse a single-row lane or a CDNA5 strided-output buffer through M288."""
    lane = allreduce_fusion_lane(like, width, enabled=True)
    if lane is not None:
        return lane
    rows = like.shape[0]
    if not current_platform().is_cdna5 or not 1 < rows <= _AMD_MOE_JOIN_LANE_MAX_ROWS:
        return None
    key = (rows, width, like.dtype, like.device)
    lane = _AMD_MOE_JOIN_LANES.get(key)
    if (
        lane is None
        and not torch.cuda.is_current_stream_capturing()
        and (rows <= _AMD_MOE_JOIN_LANE_EAGER_MAX_ROWS or get_is_cuda_graph_phase())
    ):
        lane = like.new_zeros((rows, width))
        _AMD_MOE_JOIN_LANES[key] = lane
    return lane


def _check_k3_expert_placement(
    placement: ExpertLocationMetadata,
    config: KimiLinearConfig,
    mapping: Mapping,
    layer_index: int,
    peer_weights: MoEPeerWeights | None,
) -> None:
    """Refuse a placement this K3 MoE layer cannot route through.

    Attention TP ranks route disjoint slices of each DP replica's rows.
    Each rank maps its own routes to physical slots before EP dispatch.
    """
    if placement.num_logical_experts != config.num_experts:
        raise ValueError(
            f"expert placement has {placement.num_logical_experts} logical experts, "
            f"Kimi-K3 routes {config.num_experts}"
        )
    if not 0 <= layer_index < placement.num_layers:
        raise ValueError(
            f"Kimi-K3 MoE layer {layer_index} is outside the placement's "
            f"{placement.num_layers} layers"
        )
    if placement.ep_size != mapping.moe.ep_size:
        raise ValueError(
            f"expert placement spans ep_size={placement.ep_size}, the MoE mapping "
            f"has ep_size={mapping.moe.ep_size}"
        )
    if not (
        mapping.attn.dp_size > 1
        and mapping.moe.tp_size == 1
        and mapping.moe.ep_size > 1
    ):
        raise ValueError(
            "Kimi-K3 expert placement requires attention DP and MoE EP only "
            "(moe tp_size 1)"
        )
    if peer_weights is not None:
        raise ValueError(
            "Kimi-K3 expert placement does not support --moe-weight-sharing-size"
        )
    if placement.physical_load is not None:
        raise ValueError(
            "Kimi-K3 expert placement does not support "
            "--expert-distribution-recorder-mode or --enable-eplb: the "
            "attention-DP MoE routes local rows only, which the load row mask "
            "does not lay out, and online rebalancing needs "
            "routed_experts_weights_of_layer"
        )
    algorithm = global_server_args_dict["ep_dispatch_algorithm"]
    if algorithm != "static":
        raise ValueError(
            "Kimi-K3 expert placement needs --ep-dispatch-algorithm static: the "
            "router maps ids through this rank's static replica map, not "
            f"{algorithm}"
        )


def attn_tp_route_slices(
    counts: Sequence[int], attn_tp_size: int, attn_dp_size: int
) -> list[int]:
    """Rows each expert-parallel rank routes under attention DP.

    ``counts`` is per rank, DP-major and TP-minor, so a replica's ranks share
    its count; each replica splits into ``attn_tp_size`` consecutive slices.
    """
    return [
        count
        for dp_rank in range(attn_dp_size)
        for count in scatter_count(counts[dp_rank * attn_tp_size], attn_tp_size)
    ]


class KimiLinearMoE(nn.Module):
    """Kimi-K3 MoE block: sigmoid / noaux_tc router + Latent MoE + shared experts.

    Structure:

    * **Router** ``KimiLinearMoEGate`` + ``TopK`` (grouped, ``n_group=topk_group=1``,
      sigmoid scoring with ``e_score_correction_bias`` — DeepSeek-V3 noaux_tc).
    * **Latent MoE**: routed experts run at ``routed_expert_hidden_size`` (3584),
      so ``routed_expert_down_proj`` (7168->3584) feeds the experts and
      ``routed_expert_up_proj``/``routed_expert_norm`` project back (7168).
    * **Routed experts** (MXFP4): AMD uses the native ``MoELayer`` plan wrapped
      by ``LatentMoELayer`` so Triton/Gluon owns EP8 dispatch and SiTU. Non-AMD
      platforms use flashinfer's TRTLLM-Gen SiTU MoE. The selected MoE kernel
      advertises whether it consumes precomputed TopK or routes from logits.
    * **Shared experts**: a plain ``KimiLinearMLP`` (SiTU).
    """

    def __init__(
        self,
        config: KimiLinearConfig,
        mapping: Mapping,
        layer_index: int,
        model_scope: str,
        moe_block_count: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        alt_stream: torch.cuda.Stream | None = None,
        peer_weights: MoEPeerWeights | None = None,
        expert_layout: str | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.mapping = mapping
        self.comm: K3MoeTailComm | None = None
        self.iris_state: K3IrisState | None = None
        self.row_shard_min_tokens = _k3_row_shard_min_tokens()
        # Decoder layers inspect this even when attention DP skips native setup.
        self.native_latent_moe: LatentMoELayer | None = None
        if mapping.attn.dp_size > 1 and mapping.moe.tp_ep_size > 1:
            # Each attention-TP rank dispatches a disjoint slice of its replica's
            # rows, so the expert group spans every attention rank exactly once.
            if not (
                mapping.moe.tp_size == 1 and mapping.moe.ep_size == mapping.world_size
            ):
                raise ValueError(
                    "Kimi-K3 attention DP requires MoE TP 1 and "
                    "MoE EP == world size."
                )
            if mapping.attn.tp_size * mapping.attn.dp_size != mapping.world_size:
                raise ValueError(
                    "Kimi-K3 attention DP requires attention TP x DP == world size."
                )
        elif mapping.attn.tp_size != mapping.moe.tp_ep_size:
            raise ValueError("Kimi-K3 attention TP must match the MoE TP x EP group.")
        moe_backend = get_moe_backend()
        all2all_backend = get_all2all_backend()
        if mapping.attn.dp_size == 1 and all2all_backend in (
            All2AllBackend.AGRS,
            All2AllBackend.FLASHINFER,
        ):
            raise ValueError(
                "Kimi-K3 agrs/flashinfer transport requires attention DP > 1."
            )
        self.execution_plan = Kimi3MoEExecutionPlan.build(
            mapping,
            moe_backend,
            alt_stream,
        )
        fused_all2all_backend = (
            All2AllBackend.GLUON_PETIT
            if moe_backend.is_gluon_petit()
            else All2AllBackend.NONE
        )
        if self.execution_plan.owns_ep_communication and (
            mapping.attn.dp_size <= 1 or all2all_backend is not fused_all2all_backend
        ):
            raise ValueError(
                "K3 MegaMoE requires attention DP > 1 and "
                f"--all2all-backend {fused_all2all_backend.value}; "
                "the fused kernel owns dispatch/combine."
            )
        # The target's expert placement (None for drafts and plain serving):
        # the routed experts hold P = E + R slots and the router emits slot ids.
        self.expert_placement: ExpertLocationMetadata | None = (
            get_global_expert_location_metadata()
        )
        if self.expert_placement is not None:
            _check_k3_expert_placement(
                self.expert_placement,
                config,
                mapping,
                layer_index,
                peer_weights,
            )
        # MegaMoE polls its peers and needs the full GPU. Shared-expert work
        # can overlap the local projections on either side of it.
        self.stream_fork = StreamFork(alt_stream)
        self.num_experts = config.num_experts
        # Routed-expert slots: the router emits slot ids when a placement is set.
        self.num_physical_experts = (
            self.num_experts
            if self.expert_placement is None
            else self.expert_placement.num_physical_experts
        )
        self.top_k = config.num_experts_per_token
        self.routed_scaling_factor = config.routed_scaling_factor
        # Latent MoE: routed experts run at routed_expert_hidden_size.
        self.routed_hidden = (
            config.routed_expert_hidden_size
            if config.routed_expert_hidden_size is not None
            else config.hidden_size
        )
        situ_beta, situ_linear_beta = _situ_betas(config)

        # AUTO intentionally requests the flashinfer-backed SiTU plan when it was
        # registered at import time; AUTO cannot override MoELayer per model.
        plan = self.execution_plan
        if (
            not plan.owns_ep_communication
            and not plan.use_native
            and not plan.use_marlin
        ):
            if not (plan.use_trtllm or plan.use_cutedsl or plan.use_cake):
                raise RuntimeError(
                    "Kimi-K3 SiTU MoE requires the native, FlashInfer TRT-LLM, "
                    "CuTe DSL (NVFP4/MXFP4), FlashInfer Cake (MXFP4), or "
                    "Marlin (Hopper W4A16) backend; no portable SiTU Triton fallback "
                    f"exists (selected MoE backend: {moe_backend.value!r})."
                )
        self.gate = KimiLinearMoEGate(config.hidden_size, config.num_experts)

        # Leave routing unconstrained: the registry prefers a kernel-routing
        # implementation when one exists and otherwise selects a precomputed-
        # TopK fallback (for example NVFP4, AMD-native, or Marlin SiTU).
        self.experts = MoELayer(
            top_k=self.top_k,
            num_experts=self.num_physical_experts,
            hidden_size=self.routed_hidden,
            intermediate_size=config.moe_intermediate_size,
            quant_config=quant_config,
            layer_index=layer_index,
            prefix=prefix,
            tp_rank=mapping.moe.tp_rank,
            tp_size=mapping.moe.tp_size,
            ep_rank=mapping.moe.ep_rank,
            ep_size=mapping.moe.ep_size,
            peer_weights=peer_weights,
            activation="situ",
            activation_situ_beta=situ_beta,
            activation_situ_linear_beta=situ_linear_beta,
            routing_config={
                "n_group": config.num_expert_group,
                "topk_group": config.topk_group,
                "routed_scaling_factor": self.routed_scaling_factor,
                "normalize_topk_weights": config.moe_renormalize,
                "correction_bias": self.gate.e_score_correction_bias,
                "routing_method_type": RoutingMethodType.DeepSeekV3,
                "activation_situ_beta": situ_beta,
                "activation_situ_linear_beta": situ_linear_beta,
            },
            routing_mode=("precomputed_topk" if mapping.attn.dp_size > 1 else None),
            # Native gfx950 accepts bf16 model activations; the selected kernel
            # may quantize them internally. Hopper Marlin runs A16W4.
            # FlashInfer TRT-LLM SiTU depends on the expert weight dtype:
            # MXFP4 cubins are w4a8 (MXFP8 activations -> "fp8"), NVFP4 SiTU
            # runs w4a4 with the kernel wrapper quantizing the bf16 input
            # itself, which the registry models as "input". CuTe DSL SiTU
            # uses the same activation trait for each weight dtype, as does
            # MegaMoE.
            internal_activation_dtype_override=(
                "input"
                if self.execution_plan.use_native or self.execution_plan.use_marlin
                else (
                    _k3_trtllm_situ_internal_activation_dtype(quant_config, prefix)
                    if self.execution_plan.use_trtllm
                    or self.execution_plan.use_mega_moe
                    or self.execution_plan.use_cutedsl
                    or self.execution_plan.use_cake
                    else None
                )
            ),
            expert_layout=expert_layout,
        )

        if mapping.attn.dp_size > 1:
            if not self.experts.supports_precomputed_topk:
                raise ValueError(
                    "Kimi-K3 attention DP requires precomputed TopK support."
                )
            expected_a2a = (
                fused_all2all_backend.value
                if self.execution_plan.owns_ep_communication
                else "none"
            )
            if self.experts.plan.get("a2a_backend") not in (None, expected_a2a):
                raise ValueError(
                    "Kimi-K3 attention DP requires expert all-to-all backend "
                    f"{expected_a2a!r}."
                )

        # Derive the producer contract from the concrete registry selection;
        # backend family alone is too coarse (TRT-LLM has both kernel-routing
        # MXFP4 SiTU and precomputed-TopK NVFP4 SiTU implementations).
        self.topk = TopK(
            top_k=self.top_k,
            layer_id=layer_index,
            renormalize=config.moe_renormalize,
            use_grouped_topk=config.use_grouped_topk,
            num_expert_group=config.num_expert_group,
            num_fused_shared_experts=0,
            topk_group=config.topk_group,
            correction_bias=self.gate.e_score_correction_bias,
            routed_scaling_factor=self.routed_scaling_factor,
            output_format=(
                TopKOutputFormat.STANDARD
                if self.experts.supports_precomputed_topk
                else self.experts.topk_output_format
            ),
            topk_weights_dtype=self.experts.topk_weights_dtype,
        )
        self.expert_dispatch_info: ExpertLocationDispatchInfo | None = None
        if self.expert_placement is not None:
            self.expert_dispatch_info = ExpertLocationDispatchInfo.init_new(
                layer_id=layer_index,
                ep_dispatch_algorithm=global_server_args_dict["ep_dispatch_algorithm"],
                expert_location_metadata=self.expert_placement,
                # Attention DP: each rank routes only its own tokens.
                all_to_all_ep=True,
            )

        # AMD replicates both: no folded AR→GEMM→AR, and its native tail packs the weight.
        self._shard_latent_projections = _shard_k3_latent_projection(
            mapping, config.hidden_size
        )
        # Every captured decode width takes the column shard when the fabric has one.
        from tokenspeed.runtime.distributed.process_group_manager import (
            process_group_manager as pg_manager,
        )

        multicast_down = (
            KimiK3LatentDownOp.initialize(
                group=pg_manager.get_device_process_group(mapping.moe.tp_ep_group),
                hidden_size=config.hidden_size,
                latent_size=self.routed_hidden,
                device=torch.device("cuda", torch.cuda.current_device()),
                block_index=layer_index // config.moe_layer_freq,
                layer_count=moe_block_count,
                model_scope=model_scope,
                # The gate itself, so mailbox and gather meet by construction.
                max_m=DOWN_MAILBOX_MAX_TOKENS,
                publish_gemm=None,
                rank_major=False,
            )
            # The mailbox and both producers are bf16; another activation dtype
            # keeps the replica rather than failing at the first forward.
            if self._shard_latent_projections
            and torch.get_default_dtype() is torch.bfloat16
            else None
        )
        # Past the mailbox's ceiling the same columns split over the group again.
        column_down = (
            self._shard_latent_projections
            and self.routed_hidden % mapping.moe.tp_ep_size == 0
        )
        self.routed_expert_down_proj = Kimi3LatentProjection(
            config.hidden_size,
            self.routed_hidden,
            prefix=add_prefix("routed_expert_down_proj", prefix),
            multicast_down=multicast_down,
            column_group=(mapping.moe.tp_ep_group if column_down else None),
            shard_rank=mapping.moe.tp_ep_rank,
            shard_size=mapping.moe.tp_ep_size,
        )
        self.routed_expert_up_proj = Kimi3LatentProjection(
            self.routed_hidden,
            config.hidden_size,
            prefix=add_prefix("routed_expert_up_proj", prefix),
            shard_group=(
                mapping.moe.tp_ep_group if self._shard_latent_projections else None
            ),
            shard_rank=mapping.moe.tp_ep_rank,
            shard_size=mapping.moe.tp_ep_size,
        )
        self.routed_expert_norm = (
            RMSNorm(self.routed_hidden, eps=config.rms_norm_eps)
            if config.latent_moe_use_norm
            else None
        )
        self._topk_ready = (
            torch.cuda.Event()
            if (mapping.attn.dp_size == 1 or mapping.moe.tp_ep_size == 1)
            and alt_stream is not None
            and self.experts.supports_precomputed_topk
            else None
        )
        # Route and expert-sort decode rows in one launch where the MoE takes
        # an upstream sort, which then skips its own.
        self._fused_routing_scratch: torch.Tensor | None = (
            kimi3_sorted_routing_scratch(
                torch.device("cuda", torch.cuda.current_device())
            )
            if self.experts.sorted_route_rows
            and self.topk.topk_config.uses_sigmoid_bias_topk
            and kimi3_sorted_routing_supported(self.num_experts, self.top_k)
            else None
        )

        # Shared experts (SiTU dense MLP over the full hidden size).
        shared_parallel = shared_expert_mapping(
            mapping, envs.TOKENSPEED_KIMI_K3_SHARED_EXPERT_TP_SIZE.get()
        )
        if shared_parallel is not None:
            shared_tp_rank, shared_tp_size, shared_tp_group = (
                shared_parallel.tp_rank,
                shared_parallel.tp_size,
                shared_parallel.tp_group,
            )
        elif mapping.attn.dp_size > 1:
            # Under attention DP the shared experts shard over their replica's
            # attention-TP group (TP1 keeps them whole).
            shared_tp_rank, shared_tp_size, shared_tp_group = (
                mapping.attn.tp_rank,
                mapping.attn.tp_size,
                mapping.attn.tp_group,
            )
        else:
            shared_tp_rank, shared_tp_size, shared_tp_group = (
                mapping.moe.tp_ep_rank,
                mapping.moe.tp_ep_size,
                mapping.moe.tp_ep_group,
            )
        self.shared_experts = KimiLinearMLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size * config.num_shared_experts,
            tp_rank=shared_tp_rank,
            tp_size=shared_tp_size,
            tp_group=shared_tp_group,
            shared_parallel=shared_parallel,
            quant_config=_dense_mlp_quant_config(quant_config),
            prefix=add_prefix("shared_experts", prefix),
            # The tail combines shared partials: TP in its reduction, attention
            # DP in a reduce-scatter over the replica's attention-TP group.
            reduce_results=False,
            is_shared_expert=True,
            activation_situ_beta=situ_beta,
            activation_situ_linear_beta=situ_linear_beta,
        )
        self.packed_input_projection_weight: torch.Tensor | None = None
        # TP8 decode chain over Lamport mailboxes; bound by prepare_communication_runtime.
        self.decode_moe: KimiK3DecodeMoELayer | None = None

        if mapping.attn.dp_size > 1 and mapping.moe.tp_ep_size > 1:
            self.moe_alltoall = None
            if self.execution_plan.owns_ep_communication:
                if layer_index == config.first_k_dense_replace:
                    logger.info(
                        f"K3 routed MoE: {moe_backend.value} SiTU MegaMoE (EP={mapping.moe.ep_size})",
                    )
                return
            if all2all_backend is not All2AllBackend.AGRS:
                self.moe_alltoall = get_flashinfer_moe_alltoall(
                    group=pg_manager.get_device_process_group(mapping.moe.ep_group),
                    model_scope=model_scope,
                    max_tokens=max(
                        int(global_server_args_dict["max_prefill_tokens"]),
                        int(global_server_args_dict["max_num_seqs"])
                        * int(
                            global_server_args_dict.get("speculative_num_draft_tokens")
                            or 1
                        ),
                    ),
                    hidden_size=self.routed_hidden,
                    top_k=self.top_k,
                    num_experts=self.num_physical_experts,
                    dtype=self.gate.weight.dtype,
                )
                if (
                    self.moe_alltoall is None
                    and all2all_backend is All2AllBackend.FLASHINFER
                ):
                    raise ValueError(
                        "Kimi-K3 --all2all-backend flashinfer requires NVIDIA ranks "
                        "sharing a CUDA fabric; use --all2all-backend agrs."
                    )
            if self.moe_alltoall is None and layer_index == 0:
                logger.info("K3 MoE communication: all-gather/reduce-scatter")
            return

        # Native EP owns its collectives; native TP reduces before replicated up-projection.
        self.native_latent_moe = (
            LatentMoELayer(
                router=self.gate,
                topk=self.topk,
                routed_down_proj=self.routed_expert_down_proj,
                experts=self.experts,
                routed_norm=self.routed_expert_norm,
                routed_up_proj=self.routed_expert_up_proj,
                shared_experts=self.shared_experts,
                shared_reduce=None,
                joint_reduce=self.execution_plan.joint_moe_reduce,
                shared_expert_stream=(
                    alt_stream if self.execution_plan.overlap_shared_experts else None
                ),
                expert_parallel_group=mapping.moe.ep_group,
                input_projections=self._latent_input_projections,
            )
            if self.execution_plan.use_native and mapping.moe.tp_size == 1
            else None
        )
        # Dry-run exact registry selection for the fused decode pipeline.
        self._use_fused_decode_pipeline = (
            self.execution_plan.joint_moe_reduce
            and latent_moe_decode_pipeline_available(
                self.gate.weight,
                self.routed_expert_down_proj.weight,
                self.shared_experts.gate_up_proj.weight,
                self.shared_experts.down_proj.weight,
                self.experts.w13_weight,
                self.experts.w13_weight_scale,
                self.experts.w2_weight,
                self.experts.w2_weight_scale,
                self.experts.plan,
                topk=self.top_k,
                linear_clamp=self.experts.activation_situ_linear_beta,
            )
        )

        if self.execution_plan.use_native:
            return

        self.comm = K3MoeTailComm(
            mapping=mapping,
            hidden_size=config.hidden_size,
            routed_hidden=self.routed_hidden,
            top_k=self.top_k,
            routed_norm=self.routed_expert_norm,
            up_proj=self.routed_expert_up_proj,
            experts_supports_deferred_finalize=self.experts.supports_deferred_finalize,
        )

    def pack_input_projection_weights(self) -> None:
        """Back the router, routed-down, and shared gate/up weights with one tensor.

        The three projections consume the same activation and reduce over the
        same width, so one ``[experts + latent + 2 * shared, hidden]`` weight
        lets a single GEMM replace three. Each module keeps a contiguous row
        view of that tensor, so the rebinding adds no steady-state memory and
        leaves the separate composition working unchanged. A live weight
        update re-runs this; the packed tensor is written in place so captured
        CUDA graphs keep its address.
        """
        if self.mapping.attn.dp_size > 1 and self.mapping.attn.tp_size > 1:
            return
        modules = (
            self.gate,
            self.routed_expert_down_proj,
            self.shared_experts.gate_up_proj,
        )
        # Held so the row views stay alive; deliberately not a registered
        # buffer, which would duplicate every projection in the state dict.
        # Any layout a packed GEMM cannot read is caught downstream by
        # ``packed_projection_weight_view``, leaving the composition in place.
        self.packed_input_projection_weight = bind_or_copy(
            self.packed_input_projection_weight,
            torch.cat([module.weight for module in modules], dim=0),
        )
        offset = 0
        for module in modules:
            rows = module.weight.shape[0]
            module.weight.data = self.packed_input_projection_weight.narrow(
                0, offset, rows
            )
            offset += rows

    def _apply_reads_gathered_fp8(self) -> bool:
        """Whether the apply takes the FP8 latent the gather quantizes instead
        of quantizing the BF16 latent itself."""
        return self.experts.plan.get("supports_fp8_per_tensor_input", False)

    def _latent_input_projections(
        self,
        hidden_states: torch.Tensor,
        shared_out: torch.Tensor | None = None,
        *,
        rows_replicated: bool = False,
        defer_shared_down: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Project the router, routed latent, and shared partial in one pass.

        Returns ``None`` before the projection weights are concatenated, and
        whenever the routed projection narrowed its storage: this path reads that
        weight directly, so it would hand the experts one rank's columns instead
        of the gathered latent. The caller then takes the projection's own
        forward, which gathers.

        ``rows_replicated`` states that every rank of the MoE group holds these
        same rows, so the Iris state may project each rank's share of the
        replicated router and routed columns and gather them.
        With ``defer_shared_down``, the third output is the shared experts'
        activated input instead of its down projection, which the caller owns.
        """
        self.experts._situ_input_fp8 = None
        if (
            self.packed_input_projection_weight is None
            or self.routed_expert_down_proj.narrowed
        ):
            return None
        if (
            rows_replicated
            and self.iris_state is not None
            and self.iris_state.can_latent_input_gather(
                hidden_states, self.packed_input_projection_weight
            )
        ):
            # Project own columns and gather.
            quantize = self._apply_reads_gathered_fp8()
            router_logits, routed_input, shared_input, *routed_fp8 = (
                self.iris_state.latent_input_gather(
                    hidden_states,
                    self.packed_input_projection_weight,
                    beta=self.shared_experts.act_fn.beta,
                    linear_beta=self.shared_experts.act_fn.linear_beta,
                    quantize=quantize,
                )
            )
            if routed_fp8:
                self.experts._situ_input_fp8 = routed_fp8[0]
        else:
            router_logits, routed_input, shared_input = latent_moe_input_projections(
                hidden_states,
                self.gate.weight,
                self.routed_expert_down_proj.weight,
                self.shared_experts.gate_up_proj.weight,
                gate_clamp=self.shared_experts.act_fn.beta,
                up_clamp=self.shared_experts.act_fn.linear_beta,
            )
        if defer_shared_down:
            return router_logits, routed_input, shared_input
        # The shared experts hold reduce_results=False, so this partial is
        # reduced by the layer's shared or joint reducer, not here.
        shared_output = kimi3_shared_down_projection(
            shared_input,
            self.shared_experts.down_proj.weight,
            out=shared_out,
        )
        return router_logits, routed_input, shared_output

    def _routed_latent_inputs(
        self,
        hidden_states: torch.Tensor,
        shared_out: torch.Tensor | None,
        precompute_topk: bool,
    ) -> tuple[torch.Tensor, StandardTopKOutput, torch.Tensor] | None:
        """Project, gather and route replicated rows and run the shared down
        projection in the gather's launch.

        The route ids and their expert sort match the separate sorted routing
        launch bit for bit; the FP32 weights agree up to rounding. Returns
        ``(routed_input, topk_output, shared_partial)``, or ``None`` before
        launching anything when the Iris state's routed gather does not serve
        these rows.
        """
        if (
            self._fused_routing_scratch is None
            or not precompute_topk
            or self.topk.simulate_routing
            or hidden_states.shape[0] not in self.experts.sorted_route_rows
            or self.packed_input_projection_weight is None
            or self.routed_expert_down_proj.narrowed
        ):
            return None
        from tokenspeed_kernel.ops.communication._iris.kimi_k3 import K3MoeRouting

        topk_config = self.topk.topk_config
        routing = K3MoeRouting(
            topk_config.correction_bias.float(),
            float(topk_config.routed_scaling_factor),
            topk_config.renormalize,
            self.experts.sorted_route_block_size,
            self._fused_routing_scratch,
        )
        down_weight = self.shared_experts.down_proj.weight
        if not self.iris_state.can_latent_input_gather_routed(
            hidden_states,
            self.packed_input_projection_weight,
            routing,
            down_weight,
            shared_out,
        ):
            return None
        quantize = self._apply_reads_gathered_fp8()
        router_logits, routed_input, routes, shared_partial, routed_fp8 = (
            self.iris_state.latent_input_gather_routed(
                hidden_states,
                self.packed_input_projection_weight,
                beta=self.shared_experts.act_fn.beta,
                linear_beta=self.shared_experts.act_fn.linear_beta,
                routing=routing,
                down_weight=down_weight,
                down_out=shared_out,
                quantize=quantize,
            )
        )
        topk_weights, topk_ids, *sorted_routes = routes
        self.experts._situ_input_fp8 = routed_fp8
        self.experts._situ_sorted_routes = tuple(sorted_routes)
        return (
            routed_input,
            StandardTopKOutput(topk_weights, topk_ids, router_logits),
            shared_partial,
        )

    def process_weights_after_loading(self, module) -> None:
        """Configure the latent projection from the processed expert input scale."""
        if self.experts.plan["weight_dtype"] == "nvfp4" and self.experts.plan[
            "solution"
        ] in ("flashinfer_trtllm", "flashinfer_cutedsl"):
            # The loader visits this parent before its expert child.
            self.experts.process_weights_after_loading(self.experts)
            self.routed_expert_down_proj.prepare_nvfp4_output(
                self.experts.w13_input_scale_quant
            )

    def _routed_experts(
        self,
        routed_in: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        topk_output: TopKOutput,
        num_global_tokens: int,
        max_num_tokens_per_gpu: int,
        do_finalize: bool = True,
        out: torch.Tensor | None = None,
        *,
        defer_topk_reduce: bool,
        live_rows: torch.Tensor | None = None,
        allow_weighted_slots: bool = False,
        x_quantized: tuple[torch.Tensor, ...] | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Run the selected SiTU MoE (kernel-routing or precomputed-TopK)."""
        plan = self.execution_plan
        if not (
            plan.owns_ep_communication
            or plan.use_native
            or plan.use_trtllm
            or plan.use_cutedsl
            or plan.use_cake
            or plan.use_marlin
        ):
            raise RuntimeError(
                "Kimi-K3 has no portable SiTU Triton fallback; use the native, "
                "FlashInfer TRT-LLM, FlashInfer CuTe DSL, FlashInfer Cake, or "
                "Marlin SiTU MoE path."
            )
        routed = self.experts(
            hidden_states=routed_in,
            topk_output=topk_output,
            num_global_tokens=num_global_tokens,
            max_num_tokens_per_gpu=max_num_tokens_per_gpu,
            do_finalize=do_finalize,
            out=out,
            defer_topk_reduce=defer_topk_reduce,
            routing_staged=False,
            **({"allow_weighted_slots": True} if allow_weighted_slots else {}),
            **({"x_quantized": x_quantized} if x_quantized is not None else {}),
            **({"live_rows": live_rows} if live_rows is not None else {}),
        )
        # The kernel returns this rank's partial; the caller owns its reduction.
        return routed

    def _routing_output_format(self, ctx: ForwardContext | None) -> TopKOutputFormat:
        """Choose between the selected kernel's two routing entry points."""
        if not (
            self.execution_plan.use_trtllm
            and self.experts.support_routing
            and self.experts.supports_precomputed_topk
        ):
            return self.experts.topk_output_format
        # Keep the decode-optimized precomputed path. Extend/mixed forwards use
        # FlashInfer's public routing API, which wins for prefill-sized batches.
        if ctx is None:
            return TopKOutputFormat.STANDARD
        if ctx.forward_mode.is_decode():
            return TopKOutputFormat.STANDARD
        return TopKOutputFormat.BYPASSED

    def _forward_fused_decode_pipeline(
        self,
        hidden_states: torch.Tensor,
        prefix_sum: torch.Tensor,
    ) -> torch.Tensor:
        """Run the fused multi-launch K3 decode pipeline.

        The input-projection operation produces router logits, the routed
        latent, and the activated shared input from one packed weight. Routed
        W13 and SiTU run separately; the next launch computes routed W2 beside
        the shared down projection. One collective reduces both partials. The
        final routed up projection adds ``prefix_sum`` and the shared output in
        its epilogue when a specialized implementation is available. The
        optional routed norm folds into that final projection; top-k remains
        a separate launch.
        """

        router_logits, routed_input, shared_input = latent_moe_input_projections(
            hidden_states,
            self.gate.weight,
            self.routed_expert_down_proj.weight,
            self.shared_experts.gate_up_proj.weight,
            gate_clamp=self.shared_experts.act_fn.beta,
            up_clamp=self.shared_experts.act_fn.linear_beta,
        )
        topk_output = self.topk(hidden_states, router_logits)
        routed_latent, shared_output = latent_moe_expert_shared_all_reduce(
            routed_input,
            self.experts.w13_weight,
            self.experts.w13_weight_scale,
            self.experts.w2_weight,
            self.experts.w2_weight_scale,
            topk_output.topk_weights,
            topk_output.topk_ids,
            shared_input,
            self.shared_experts.down_proj.weight,
            activation_clamp=float(self.experts.activation_situ_beta),
            linear_clamp=self.experts.activation_situ_linear_beta,
            expert_start=self.experts.ep_rank * self.experts.num_local_experts,
            w13_interleaved=self.experts.w13_input_layout == "interleaved",
            group=self.mapping.moe.ep_group,
        )
        return self.native_latent_moe.finalize_output(
            routed_latent,
            prefix_sum,
            shared_output,
        )

    def _forward_amd(
        self,
        hidden_states: torch.Tensor,
        prefix_sum: torch.Tensor,
        num_global_tokens: int,
        max_num_tokens_per_gpu: int,
        ctx: ForwardContext | None,
        *,
        prefix_is_sharded: bool,
        next_mix: _AttnResMixSpec | None,
        attention_gather,
        attention_mix: _AttentionPremix | _AttentionBankPremix | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Run native EP, or join TP partials before norm and replicated up-projection.

        TP producers use symmetric outputs or a packed lane when available.
        After joining streams, the TP8 Iris tail normalizes and projects local
        rows, then gathers the combined output. Other shapes reduce both partials
        before forward_add3 combines the projection, shared output and residual.
        With ``next_mix``, the tail can instead return this rank's residual rows,
        the gathered ``next_mix`` activation and, with its ``next_weight``, the
        activation's projection by it (else None). Only the row-sharded input
        projection reads ``hidden_states`` before ``attention_gather`` joins;
        where the shared expert waits until the routed experts' stages split,
        it alone joins that gather, between their gate/up and down GEMMs.
        """
        if attention_gather is not None and self.native_latent_moe is not None:
            self.iris_state.join_gather(attention_gather)
        if self.native_latent_moe is not None:
            if self._use_fused_decode_pipeline and 0 < hidden_states.shape[0] <= 4:
                return self._forward_fused_decode_pipeline(hidden_states, prefix_sum)
            return self.native_latent_moe(
                hidden_states,
                num_global_tokens=num_global_tokens,
                max_num_tokens_per_gpu=max_num_tokens_per_gpu,
                prefix_sum=prefix_sum,
            )

        num_tokens, hidden_size = hidden_states.shape
        if num_tokens == 0:
            return prefix_sum

        routing_output_format = self._routing_output_format(ctx)
        precompute_topk = routing_output_format.is_standard()
        group = self.mapping.moe.tp_ep_group
        shapes = ((num_tokens, self.routed_hidden), (num_tokens, hidden_size))
        outputs = None
        lane = None
        if can_acquire_all_reduce_outputs(shapes, hidden_states, group):
            outputs = acquire_all_reduce_outputs(shapes, hidden_states, group)
        else:
            lane = _amd_moe_join_lane(hidden_states, self.routed_hidden + hidden_size)
            if lane is not None:
                outputs = (lane[:, : self.routed_hidden], lane[:, self.routed_hidden :])
        routed_out, shared_out = outputs if outputs is not None else (None, None)
        packed = None
        if outputs is None and _pack_moe_prefill(self, hidden_states):
            # Keep the Iris, row-sharded and decode output contracts separate.
            packed = hidden_states.new_empty((3 * num_tokens, self.routed_hidden))
            routed_out, shared_out = _packed_moe_views(packed, num_tokens)
        experts_out = routed_out if self.experts.supports_out else None
        # The Lamport reduction sums the decode MoE's top-k slot rows itself.
        defer_topk_reduce = (
            self.experts.supports_defer_topk_reduce
            and lane is None
            and outputs is not None
            and not prefix_is_sharded
            and self.iris_state is not None
            and self.iris_state.can_reduce_moe_topk_partials(shapes)
        )
        row_inputs = None
        shared_reduced = None
        routed_stages = nullcontext()
        if (
            prefix_is_sharded
            and num_tokens >= _IRIS_MOE_ROW_INPUT_MIN_TOKENS
            and outputs is not None
            and lane is None
            and precompute_topk
            and self.iris_state is not None
            and self.packed_input_projection_weight is not None
            and not self.routed_expert_down_proj.narrowed
        ):

            def route(rows, logits):
                return self.topk(rows, logits, output_format=routing_output_format)[:2]

            if attention_gather is not None:
                # The shared expert waits for the gather until the routed experts' stages split.
                deferred = self.iris_state.moe_row_sharded_inputs_and_shared(
                    hidden_states,
                    self.packed_input_projection_weight,
                    self.shared_experts.down_proj.weight,
                    outputs,
                    beta=self.shared_experts.act_fn.beta,
                    linear_beta=self.shared_experts.act_fn.linear_beta,
                    route=route,
                    attention_gather=attention_gather,
                )
                if deferred is not None:
                    routed_in, topk_weights, topk_ids, shared_reduced, routed_stages = (
                        deferred
                    )
                    row_inputs = (routed_in, topk_weights, topk_ids, None)
            if row_inputs is None:
                # Project each row once on its owner; gather the routes and E2M1 latent.
                row_inputs = self.iris_state.moe_row_sharded_inputs(
                    hidden_states,
                    self.packed_input_projection_weight,
                    beta=self.shared_experts.act_fn.beta,
                    linear_beta=self.shared_experts.act_fn.linear_beta,
                    route=route,
                    attention_gather=attention_gather,
                )
        elif attention_gather is not None:
            self.iris_state.join_gather(attention_gather)
        if row_inputs is not None:
            routed_in, topk_weights, topk_ids, shared_input = row_inputs
            if shared_reduced is not None:
                shared_partial = shared_out
            else:
                # The shared rows reduce on a side stream while the experts run.
                shared_reduced = self.iris_state.project_moe_shared(
                    shared_input, self.shared_experts.down_proj.weight, outputs
                )
                shared_partial = (
                    shared_out
                    if shared_reduced is not None
                    else kimi3_shared_down_projection(
                        shared_input,
                        self.shared_experts.down_proj.weight,
                        out=shared_out,
                    )
                )
            with routed_stages:
                routed = self._routed_experts(
                    routed_in,
                    StandardTopKOutput(topk_weights, topk_ids, None),
                    num_global_tokens,
                    max_num_tokens_per_gpu,
                    do_finalize=True,
                    out=experts_out,
                    defer_topk_reduce=defer_topk_reduce,
                )
        else:
            up_proj = self.routed_expert_up_proj
            norm = self.routed_expert_norm
            # Both decode tails consume the same unreduced expert slots.
            # Larger batches use a two-shot exchange before the output projection.
            small_tail = num_tokens <= 8
            weighted_exchange = (
                30 <= num_tokens <= 126
                and num_tokens % 6 == 0
                and ctx is not None
                and ctx.forward_mode.is_decode()
            )
            allow_weighted_slots = (
                (small_tail or weighted_exchange)
                and outputs is not None
                and lane is None
                and experts_out is not None
                and not prefix_is_sharded
                and precompute_topk
                and not defer_topk_reduce
                and self.iris_state is not None
                and num_tokens < self.row_shard_min_tokens
                and not up_proj.narrowed
                and up_proj.solution == "auto"
                and norm is not None
                and getattr(self.experts, "plan", {}).get(
                    "weighted_decode_slots", False
                )
                and (
                    self.iris_state.can_moe_fused_tail(
                        outputs, prefix_sum, up_proj.weight, norm.weight
                    )
                    if small_tail
                    else self.iris_state.can_weighted_two_shot(outputs)
                )
                and not self.iris_state.can_moe_gather_tail(
                    *outputs, prefix_sum, up_proj.weight, norm.weight
                )
            )
            routed, shared_partial = self._replicated_moe_experts(
                hidden_states,
                shared_out,
                routing_output_format,
                num_global_tokens,
                max_num_tokens_per_gpu,
                experts_out,
                defer_topk_reduce,
                allow_weighted_slots=allow_weighted_slots,
            )
            if allow_weighted_slots and isinstance(routed, tuple):
                if weighted_exchange:
                    routed, shared = self.iris_state.weighted_two_shot(outputs, *routed)
                    routed = norm(routed)
                    return up_proj.forward_add3(routed, prefix_sum, shared).view(
                        num_tokens, hidden_size
                    )
                return self.iris_state.moe_fused_tail(
                    outputs,
                    prefix_sum,
                    up_proj.weight,
                    norm_weight=norm.weight,
                    eps=norm.variance_epsilon,
                    weighted_slots=routed,
                )
        # Both producers have joined before the tail reads their symmetric outputs.
        # Its final gather completes before the next producer can reuse the input.
        up_proj = self.routed_expert_up_proj
        norm = self.routed_expert_norm
        # Top-k slot rows reduce into the routed output the tail decision reads.
        slot_rows = routed.shape[0] != num_tokens
        gather_tail = (
            not prefix_is_sharded
            and num_tokens <= _IRIS_MOE_GATHER_TAIL_MAX_TOKENS
            and self.iris_state is not None
            and not up_proj.narrowed
            and up_proj.solution == "auto"
            and self.iris_state.can_moe_gather_tail(
                outputs[0] if slot_rows else routed,
                shared_partial,
                prefix_sum,
                up_proj.weight,
                norm.weight if norm is not None else None,
            )
        )
        if (
            outputs is not None
            and lane is None
            and not gather_tail
            and not slot_rows
            and (current_platform().is_cdna4 or current_platform().is_cdna5)
            and self.mapping.pp_size == 1
            and self.row_shard_min_tokens <= num_tokens <= _IRIS_MAX_TOKENS
            and self.mapping.attn.tp_size == 8
            and self.mapping.moe.tp_size == 8
            and self.mapping.moe.ep_size == 1
            and self.mapping.attn.tp_group == self.mapping.moe.tp_ep_group
            and self.iris_state is not None
            and not up_proj.narrowed
            and up_proj.solution == "auto"
        ):
            tail_args = (routed, shared_partial, prefix_sum, up_proj.weight)
            tail_kwargs = dict(
                prefix_is_sharded=prefix_is_sharded,
                norm_weight=norm.weight if norm is not None else None,
                eps=norm.variance_epsilon if norm is not None else None,
                shared_reduced=shared_reduced,
            )
            if next_mix is not None:
                mixed = self.iris_state.moe_tail_mix(
                    *tail_args,
                    **tail_kwargs,
                    block_residual=next_mix.block_residual,
                    res_weight=next_mix.res_weight,
                    rms_weight=next_mix.rms_weight,
                    mix_eps=next_mix.eps,
                    out_norm_weight=next_mix.out_norm_weight,
                    out_norm_eps=next_mix.out_norm_eps,
                    num_valid_blocks=next_mix.num_valid_blocks,
                    block_write_idx=next_mix.block_write_idx,
                    next_weight=next_mix.next_weight,
                    gather_next_projection=next_mix.gather_next_projection,
                )
                if mixed is not None:
                    return mixed
            output = self.iris_state.moe_tail(*tail_args, **tail_kwargs)
            if output is not None:
                return output
        if (
            outputs is not None
            and lane is None
            and not gather_tail
            and not slot_rows
            and not prefix_is_sharded
            and shared_reduced is None
            and self.iris_state is not None
            and not up_proj.narrowed
            and up_proj.solution == "auto"
            and norm is not None
            and all(
                partial.shape == output.shape
                and partial.data_ptr() == output.data_ptr()
                for partial, output in zip(
                    (routed, shared_partial), outputs, strict=True
                )
            )
            and self.iris_state.can_moe_fused_tail(
                outputs, prefix_sum, up_proj.weight, norm.weight
            )
        ):
            # CDNA5 decode: reduce, normalize and project in one launch.
            return self.iris_state.moe_fused_tail(
                outputs,
                prefix_sum,
                up_proj.weight,
                norm_weight=norm.weight,
                eps=norm.variance_epsilon,
            )
        if shared_reduced is not None:
            # The ordinary reduction reuses the scratch the side stream fills.
            self.iris_state.join_moe_shared(shared_reduced, shared_partial)
        if prefix_is_sharded:
            # The optimized tail declined before consuming the producers.
            # Every ordinary projection epilogue requires a replicated prefix.
            prefix_sum = all_gather(prefix_sum, group, dim=0, backend=None)
        # The gathered tail reads only this rank's column block of the shared rows.
        shared_owned_columns = gather_tail
        reduced = None
        if slot_rows:
            # The MoE left its top-k slot rows (defer_topk_reduce).
            if shared_partial.data_ptr() != shared_out.data_ptr():
                shared_out.copy_(shared_partial)
            reduced = self.iris_state.reduce_moe(
                outputs,
                routed_partials=routed,
                shared_owned_columns=shared_owned_columns,
            )
        elif packed is not None:
            # A producer can decline its destination. Every rank still reduces
            # the same flat layout after the two producer streams have joined.
            if routed.data_ptr() != routed_out.data_ptr():
                routed_out.copy_(routed)
            if shared_partial.data_ptr() != shared_out.data_ptr():
                shared_out.copy_(shared_partial)
            joined = packed
        # A producer may return its own tensor instead of filling its destination.
        elif outputs is not None and all(
            partial.shape == output.shape and partial.data_ptr() == output.data_ptr()
            for partial, output in zip((routed, shared_partial), outputs, strict=True)
        ):
            joined = outputs if lane is None else lane
        elif routed.numel() * routed.element_size() > COMM_ONESHOT_MAX_BYTES:
            joined = (routed, shared_partial)
        else:
            joined = torch.cat((routed, shared_partial), dim=-1)
        if reduced is None:
            reduced = (
                self.iris_state.reduce_moe(
                    joined, shared_owned_columns=shared_owned_columns
                )
                if isinstance(joined, tuple)
                and self.iris_state is not None
                and self.iris_state.all_reduce.owns_outputs(joined)
                else all_reduce(joined, group)
            )
        if packed is not None:
            routed, shared = _packed_moe_views(reduced, num_tokens)
        elif isinstance(reduced, torch.Tensor):
            routed, shared = reduced.split((self.routed_hidden, hidden_size), dim=-1)
        else:
            routed, shared = reduced
        norm = self.routed_expert_norm
        if (
            self.iris_state is not None
            and not up_proj.narrowed
            and up_proj.solution == "auto"
            and (
                # Other shared columns may be undefined; the tail asserts support.
                shared_owned_columns
                or self.iris_state.can_moe_gather_tail(
                    routed,
                    shared,
                    prefix_sum,
                    up_proj.weight,
                    norm.weight if norm is not None else None,
                )
            )
        ):
            # Decode: each rank projects its weight column block, then gathers.
            tail_args = (routed, shared, prefix_sum, up_proj.weight)
            norm_weight = norm.weight if norm is not None else None
            eps = norm.variance_epsilon if norm is not None else None
            mix = None
            if isinstance(attention_mix, _AttentionBankPremix):
                from tokenspeed_kernel.ops.communication._iris.kimi_k3 import (
                    K3AttentionBank,
                )

                spec = attention_mix.mix
                mix = {
                    "attention_bank": K3AttentionBank(
                        spec.block_residual,
                        spec.res_weight,
                        spec.rms_weight,
                        spec.out_norm_weight,
                        spec.eps,
                        spec.out_norm_eps,
                        spec.num_valid_blocks,
                        spec.block_write_idx,
                    )
                }
            elif attention_mix is not None:
                from tokenspeed_kernel.ops.communication._iris.kimi_k3 import (
                    K3AttentionMix,
                )

                mix = {
                    "attention_mix": K3AttentionMix(
                        attention_mix.weight,
                        attention_mix.norm_weight,
                        attention_mix.eps,
                        *attention_mix.scratch,
                    )
                }
            if mix is not None and not self.iris_state.can_moe_gather_tail(
                *tail_args, norm_weight, **mix
            ):
                mix = None
            if mix is None:
                return self.iris_state.moe_gather_tail(
                    *tail_args, norm_weight=norm_weight, eps=eps
                )
            output, attention_mix.out = self.iris_state.moe_gather_tail(
                *tail_args, norm_weight=norm_weight, eps=eps, **mix
            )
            return output
        if self.routed_expert_norm is not None:
            routed = self.routed_expert_norm(routed)
        return self.routed_expert_up_proj.forward_add3(routed, prefix_sum, shared).view(
            num_tokens, hidden_size
        )

    def _replicated_moe_experts(
        self,
        hidden_states: torch.Tensor,
        shared_out: torch.Tensor | None,
        routing_output_format: TopKOutputFormat,
        num_global_tokens: int,
        max_num_tokens_per_gpu: int,
        experts_out: torch.Tensor | None,
        defer_topk_reduce: bool,
        allow_weighted_slots: bool = False,
    ) -> tuple[torch.Tensor | tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
        """Project, route and run the experts on rows every rank holds whole."""
        precompute_topk = routing_output_format.is_standard()
        rows_replicated = (
            self.iris_state is not None
            and self.mapping.pp_size == 1
            and self.mapping.attn.tp_size == 8
            and self.mapping.moe.tp_size == 8
            and self.mapping.moe.ep_size == 1
            and self.mapping.attn.tp_group == self.mapping.moe.tp_ep_group
        )
        # Only the replicated TP path keeps the graph's original live prefix.
        live_rows = None
        if (
            rows_replicated
            and precompute_topk
            and not defer_topk_reduce
            and self.mapping.world_size == 8
            and self.mapping.attn.dp_size == 1
            and self.num_physical_experts == self.num_experts == 896
            and self.top_k == 16
            and self.routed_hidden == 3584
            and hidden_states.shape[0] in (1536, 2048, 3072)
            and self.experts.plan.get("supports_live_prefix", False)
        ):
            live_rows = capture_live_rows()
        routed_inputs = (
            self._routed_latent_inputs(hidden_states, shared_out, precompute_topk)
            if rows_replicated
            else None
        )
        if routed_inputs is not None:
            routed_in, topk_output, shared_partial = routed_inputs
            routed = self._routed_experts(
                routed_in,
                topk_output,
                num_global_tokens,
                max_num_tokens_per_gpu,
                do_finalize=True,
                out=experts_out,
                defer_topk_reduce=defer_topk_reduce,
                live_rows=live_rows,
            )
            return routed, shared_partial
        # Keep the BF16 latent and pass its E4M3 copy only to this invocation.
        fused_inputs = x_quantized = None
        if (
            hidden_states.shape[0] == 8
            and precompute_topk
            and self.experts.plan.get("latent_fp8_eight_rows", False)
            and getattr(self.experts.w13_weight_triton_tensor, "act_scale", None)
            is None
            and self.packed_input_projection_weight is not None
            and not self.routed_expert_down_proj.narrowed
        ):
            fp8 = torch.empty(
                (8, self.routed_hidden),
                dtype=torch.float8_e4m3fn,
                device=hidden_states.device,
            )
            fused_inputs = try_latent_moe_input_projections(
                hidden_states,
                self.gate.weight,
                self.routed_expert_down_proj.weight,
                self.shared_experts.gate_up_proj.weight,
                gate_clamp=self.shared_experts.act_fn.beta,
                up_clamp=self.shared_experts.act_fn.linear_beta,
                routed_fp8=fp8,
            )
            if fused_inputs is not None:
                x_quantized = (fp8,)
        if fused_inputs is None:
            fused_inputs = self._latent_input_projections(
                hidden_states,
                shared_out=shared_out,
                rows_replicated=rows_replicated,
                defer_shared_down=True,
            )
        shared_input = shared_partial = None
        if fused_inputs is not None:
            router_logits, routed_in, shared_input = fused_inputs
        else:
            router_logits = self.gate(hidden_states)
            routed_in = None

        self.experts._situ_sorted_routes = None
        rows = router_logits.shape[0]
        fused_routing = (
            self._fused_routing_scratch is not None
            and precompute_topk
            and not self.topk.simulate_routing
            and rows in self.experts.sorted_route_rows
            and kimi3_sorted_routing_accepts(router_logits)
        )
        shared_down = None
        # The decode router's launch on CDNA5 can carry the shared down too.
        routed_shared_down = None
        if shared_input is not None:
            down_weight = self.shared_experts.down_proj.weight
            if fused_routing and kimi3_sorted_routing_fuses_shared_down(
                shared_input, down_weight, shared_out
            ):
                # The routing launch carries the shared down projection, which
                # reads neither the logits nor the routes.
                shared_down = (shared_input, down_weight, shared_out)
            elif (
                not fused_routing
                and precompute_topk
                and not self.topk.simulate_routing
                and self.topk.topk_config.uses_sigmoid_bias_topk
                and self.top_k == 16
                and kimi3_topk_carries_shared_down(
                    router_logits, shared_input, down_weight, shared_out
                )
            ):
                routed_shared_down = (shared_input, down_weight, shared_out)
            else:
                # The shared experts hold reduce_results=False, so this partial
                # is reduced by the layer's shared or joint reducer, not here.
                shared_partial = kimi3_shared_down_projection(
                    shared_input, down_weight, out=shared_out
                )
        # Warm the auxiliary stream serially before capture enables overlap.
        with self.stream_fork.scope(
            enable=get_is_cuda_graph_phase() and MOE_ROUTING_STREAM_FORK,
            overlap=get_is_capture_mode(),
        ) as fork:
            with fork.branch():
                if fused_routing:
                    # The same routes as self.topk's packed gfx950 kernel, bit
                    # for bit, plus the A8W4 MoE's expert sort of them. Called
                    # directly, not through the registry: the sort is that
                    # MoE's own format, so no other solution can stand in.
                    topk_config = self.topk.topk_config
                    topk_weights, topk_ids, *sorted_routes = (
                        kimi3_sigmoid_bias_topk_sorted(
                            router_logits,
                            topk_config.correction_bias.float(),
                            routed_scaling_factor=float(
                                topk_config.routed_scaling_factor
                            ),
                            normalize_topk_weights=topk_config.renormalize,
                            block_size=self.experts.sorted_route_block_size,
                            scratch=self._fused_routing_scratch,
                            shared_down=shared_down,
                        )
                    )
                    if shared_down is not None:
                        *sorted_routes, shared_partial = sorted_routes
                    topk_output = StandardTopKOutput(
                        topk_weights, topk_ids, router_logits
                    )
                    self.experts._situ_sorted_routes = tuple(sorted_routes)
                elif routed_shared_down is not None:
                    # The routes self.topk's CDNA5 kernel gives, bit for bit,
                    # and the projection kimi3_shared_down_projection makes.
                    topk_config = self.topk.topk_config
                    topk_weights, topk_ids, shared_partial = (
                        kimi3_sigmoid_bias_topk_shared_down(
                            router_logits,
                            topk_config.correction_bias,
                            routed_scaling_factor=float(
                                topk_config.routed_scaling_factor
                            ),
                            normalize_topk_weights=topk_config.renormalize,
                            shared_down=routed_shared_down,
                            weights_dtype=topk_config.topk_weights_dtype,
                        )
                    )
                    topk_output = StandardTopKOutput(
                        topk_weights, topk_ids, router_logits
                    )
                else:
                    topk_output = self.topk(
                        hidden_states,
                        router_logits,
                        output_format=routing_output_format,
                    )
                if self._topk_ready is not None and precompute_topk and fork._active:
                    self._topk_ready.record(torch.cuda.current_stream())
                if shared_partial is None:
                    shared_partial = self.shared_experts(
                        hidden_states, down_out=shared_out
                    )
            if routed_in is None:
                routed_in, _ = self.routed_expert_down_proj(hidden_states)
            if self._topk_ready is not None and precompute_topk and fork._active:
                self._topk_ready.wait(torch.cuda.current_stream())
            routed = self._routed_experts(
                routed_in,
                topk_output,
                num_global_tokens,
                max_num_tokens_per_gpu,
                do_finalize=True,
                out=experts_out,
                defer_topk_reduce=defer_topk_reduce,
                live_rows=live_rows,
                allow_weighted_slots=(
                    allow_weighted_slots
                    and rows_replicated
                    and shared_partial.shape == shared_out.shape
                    and shared_partial.data_ptr() == shared_out.data_ptr()
                ),
                **({"x_quantized": x_quantized} if x_quantized is not None else {}),
            )
        return routed, shared_partial

    def _forward_attn_dp(
        self,
        hidden_states: torch.Tensor,
        prefix_sum: torch.Tensor,
        ctx: ForwardContext,
    ) -> torch.Tensor:
        """Keep dense work local and dispatch/combine only routed expert activations.

        Each attention-TP rank routes a disjoint slice of its replica's rows
        (the whole replica at attention TP 1). The shared experts shard over the
        attention-TP group and read all of the replica's rows; their partial
        sums reduce-scatter onto the slices, and the outputs gather back.
        In decode graphs, the shared reduction overlaps routed normalization
        and up projection after EP combine.
        """
        counts = (
            ctx.collective_global_num_tokens
            if ctx.collective_global_num_tokens is not None
            else ctx.global_num_tokens
        )
        replica_tokens = hidden_states.shape[0]
        replica_rank_start = self.mapping.attn.dp_rank * self.mapping.attn.tp_size
        if (
            counts is None
            or len(counts) != self.mapping.world_size
            or replica_tokens != counts[replica_rank_start]
            or prefix_sum.shape != hidden_states.shape
        ):
            raise ValueError(
                "Kimi-K3 attention DP requires matching collective token counts."
            )
        slice_counts = attn_tp_route_slices(
            counts, self.mapping.attn.tp_size, self.mapping.attn.dp_size
        )
        max_tokens = max(slice_counts)
        if max_tokens == 0:
            return prefix_sum
        replica_slices = slice_counts[
            replica_rank_start : replica_rank_start + self.mapping.attn.tp_size
        ]
        num_tokens = replica_slices[self.mapping.attn.tp_rank]
        start = sum(replica_slices[: self.mapping.attn.tp_rank])
        local_hidden = hidden_states.narrow(0, start, num_tokens)
        local_prefix = prefix_sum.narrow(0, start, num_tokens)

        quant_out = None
        routing_out = None
        if self.execution_plan.use_mega_moe:
            activation, scales, ids, weights = self.experts.input_buffers(
                num_tokens, max_tokens
            )
            quant_out = (activation, scales)
            routing_out = (weights, ids)

        shared_communication = None
        if self.shared_experts.shared_parallel is not None:
            shared_communication = self.shared_experts.shared_communication
            if shared_communication is None:
                raise RuntimeError(
                    "Shared-expert communication must be prepared before forward"
                )

        # The fused front runs before the fork scope: the scope's fork event is
        # recorded at entry, so an auxiliary branch is only ordered after work
        # enqueued on main before this point, and the shared down projection on
        # the branch below reads the front's shared_activated. It projects one
        # row set for both.
        fused_inputs = None
        if (
            num_tokens > 0
            and self.mapping.attn.tp_size == 1
            and shared_communication is None
            and hidden_states.is_cuda
            and self.shared_experts.gate_up_proj.weight.dtype == hidden_states.dtype
        ):
            fused_inputs = try_latent_moe_input_projections(
                hidden_states,
                self.gate.weight,
                self.routed_expert_down_proj.weight,
                self.shared_experts.gate_up_proj.weight,
                gate_clamp=self.shared_experts.act_fn.beta,
                up_clamp=self.shared_experts.act_fn.linear_beta,
            )

        graph_phase = get_is_cuda_graph_phase()
        # Decode graphs split the routed up projection from add3 only where it
        # can overlap the shared reduce-scatter. Serial captures keep the
        # fused projection, which saves the add3 launch.
        splits_up_proj_in_graphs = (
            self.mapping.attn.tp_size > 1
            and self.stream_fork.aux_stream is not None
            and graph_branches_overlap()
        )
        with self.stream_fork.scope(
            enable=graph_phase,
            overlap=get_is_capture_mode(),
        ) as fork:
            shared_output = None
            if shared_communication is not None:
                with fork.branch():
                    # Hide gathering under local routing, but let dispatch
                    # wait for AG alone while shared GEMMs keep running.
                    shared_input = shared_communication.gather_inputs(
                        hidden_states, counts
                    )
                    fork.record_checkpoint()
                    shared_output = self.shared_experts(shared_input, down_out=None)

            shared_activated = None
            if num_tokens > 0:
                if fused_inputs is None:
                    router_logits = self.gate(local_hidden)
                else:
                    router_logits, routed_input, shared_activated = fused_inputs
                topk = self.topk(
                    local_hidden,
                    router_logits,
                    output_format=TopKOutputFormat.STANDARD,
                    num_token_non_padded=None,
                    expert_location_dispatch_info=self.expert_dispatch_info,
                    out=routing_out,
                )
                if fused_inputs is None:
                    routed_input, _ = self.routed_expert_down_proj(local_hidden)
                topk_ids = topk.topk_ids
                topk_weights = topk.topk_weights
            else:
                routed_input = hidden_states.new_empty((0, self.routed_hidden))
                if routing_out is not None:
                    topk_weights, topk_ids = routing_out
                else:
                    topk_ids = torch.empty(
                        (0, self.top_k),
                        dtype=self.topk.topk_config.topk_indices_dtype,
                        device=hidden_states.device,
                    )
                    topk_weights = torch.empty(
                        (0, self.top_k),
                        dtype=self.topk.topk_config.topk_weights_dtype,
                        device=hidden_states.device,
                    )

            if self.experts.plan["weight_dtype"] == "nvfp4":
                if num_tokens > 0:
                    routed_input = fp4_quantize(
                        routed_input,
                        self.experts.w13_input_scale_quant,
                        is_sf_swizzled_layout=False,
                        enable_pdl=pdl_enabled(),
                        out=quant_out,
                    )
                else:
                    routed_input = (
                        quant_out
                        if quant_out is not None
                        else (
                            hidden_states.new_empty(
                                (0, self.routed_hidden // 2), dtype=torch.uint8
                            ),
                            hidden_states.new_empty(
                                (0, self.routed_hidden // 16), dtype=torch.uint8
                            ),
                        )
                    )

            if shared_communication is not None:
                # Never overlap shared AG with routed communication, including
                # the all-gather fallback and ranks with no local tokens.
                fork.join_checkpoint()

            if self.execution_plan.owns_ep_communication:
                pass
            elif self.moe_alltoall is not None:
                routed_input, topk_ids, topk_weights = self.moe_alltoall.dispatch(
                    routed_input, topk_ids, topk_weights, max_tokens
                )
            else:
                prequantized = isinstance(routed_input, tuple)
                payloads = (
                    [*routed_input, topk_ids, topk_weights]
                    if prequantized
                    else [routed_input, topk_ids, topk_weights]
                )
                if num_tokens < max_tokens:
                    padding = (0, 0, 0, max_tokens - num_tokens)
                    payloads = [
                        F.pad(tensor, padding, mode="constant", value=0)
                        for tensor in payloads
                    ]
                payloads = [
                    all_gather(tensor.contiguous(), self.mapping.moe.ep_group, dim=0)
                    for tensor in payloads
                ]
                routed_input = (
                    (payloads[0], payloads[1]) if prequantized else payloads[0]
                )
                topk_ids, topk_weights = payloads[-2:]

            if shared_communication is not None:
                # Main has dispatched. Finish shared GEMMs before routed BMM,
                # then let only shared reduction overlap the finite routed
                # work. Empty owners obey the same event/collective ordering.
                fork.join()
                if not self.execution_plan.owns_ep_communication:
                    with fork.branch_after_main():
                        shared_output = shared_communication.reduce_outputs(
                            shared_output, num_tokens
                        )

            if shared_communication is None and replica_tokens > 0:
                with fork.branch():
                    if shared_activated is None:
                        shared_output = self.shared_experts(
                            hidden_states, down_out=None
                        )
                    else:
                        shared_output = kimi3_shared_down_projection(
                            shared_activated, self.shared_experts.down_proj.weight
                        )

            routing = StandardTopKOutput(
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                router_logits=None,
            )
            total_tokens = self.mapping.world_size * max_tokens
            if self.execution_plan.use_mega_moe:
                fork.join()
            routed_output = self._routed_experts(
                routed_input,
                routing,
                num_global_tokens=total_tokens,
                max_num_tokens_per_gpu=max_tokens,
                do_finalize=True,
                defer_topk_reduce=False,
            )

            if shared_communication is not None:
                if self.execution_plan.owns_ep_communication:
                    # Shared RS follows the peer-polling MoE kernel and
                    # overlaps the routed norm and local up-projection.
                    with fork.branch_after_main():
                        shared_output = shared_communication.reduce_outputs(
                            shared_output, num_tokens
                        )
                else:
                    # Combine must not overlap the shared collective.
                    fork.join()

            if self.execution_plan.owns_ep_communication:
                pass
            elif self.moe_alltoall is not None:
                routed_output = self.moe_alltoall.combine(routed_output)
            else:
                routed_output = reduce_scatter(
                    routed_output.contiguous(), group=self.mapping.moe.ep_group
                )[:num_tokens]

            # Idle replicas still join EP combine. A rank with no local rows
            # in a busy replica must also join both TP collectives.
            if replica_tokens == 0:
                return prefix_sum
            if self.mapping.attn.tp_size > 1:
                with fork.branch_after_main():
                    shared_output = token_reduce_scatter(
                        shared_output, self.mapping.attn.tp_group, replica_slices
                    )

            if num_tokens > 0 and self.routed_expert_norm is not None:
                routed_output = self.routed_expert_norm(routed_output)

            projected = None
            if num_tokens > 0 and (
                (splits_up_proj_in_graphs and graph_phase)
                or (
                    shared_communication is not None
                    and self.execution_plan.owns_ep_communication
                    and not self.routed_expert_up_proj.narrowed
                )
            ):
                projected, _ = self.routed_expert_up_proj(routed_output)

        if num_tokens == 0:
            output = local_prefix
        elif projected is not None:
            output = add3(local_prefix, projected, shared_output)
        else:
            # Autotuning runs outside graph capture. Tune the graph's plain
            # projection while still warming the fused eager path below. An
            # extend is the only startup warmup of a colocated server without
            # a drafter; tuning sizes its own rows, so one row suffices there.
            if splits_up_proj_in_graphs and is_warming_up():
                self.routed_expert_up_proj(
                    routed_output if ctx.forward_mode.is_decode() else routed_output[:1]
                )
            output = self.routed_expert_up_proj.forward_add3(
                routed_output,
                local_prefix,
                shared_output,
                norm_weight=None,
                eps=None,
            )
        if self.mapping.attn.tp_size > 1:
            # The next layer can retain this residual through in-place AttnRes;
            # its shared-expert reduce-scatter overwrites the same comm buffer.
            output = token_all_gather(
                output, self.mapping.attn.tp_group, replica_slices, safe=True
            )
        return output

    def forward(
        self,
        hidden_states: torch.Tensor,
        prefix_sum: torch.Tensor,
        num_global_tokens: int,
        max_num_tokens_per_gpu: int,
        ctx: ForwardContext | None = None,
        *,
        prefix_is_sharded: bool,
        next_mix: _AttnResMixSpec | None = None,
        attention_gather=None,
        attention_mix: _AttentionPremix | _AttentionBankPremix | None = None,
        live_rows: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Routed + shared experts, accumulated onto ``prefix_sum``.

        Reduce routed output and, for small batches, the shared shard inside
        the stream fork. Join before projecting and assembling the output.
        When ``prefix_is_sharded`` is true, ``prefix_sum`` contains this rank's
        consecutive rows (``_ShardedResidualStream.owned_span``). The AMD tail
        consumes them directly or gathers the residual before a path that
        expects every row; the shared branch injects the column block the
        attention's row junction stored where it did. Given ``next_mix``, a
        row-sharded tail may return ``(residual, activation, projection)``
        instead: this rank's rows of the updated residual, the replicated
        ``next_mix`` output and its projection by ``next_mix.next_weight``
        (None without one, and off gfx950). ``attention_gather`` is
        the attention mix's pending gather of ``hidden_states`` (this rank's
        rows are final), joined before any other rows are read. The AMD
        gathered tail may also apply ``attention_mix`` to the returned
        residual, setting its ``out``. ``live_rows`` (``_decode_live_rows``)
        bounds the leading rows that take experts; the rest, a padded graph's
        filler, route to none. None routes every row.
        """
        if prefix_is_sharded and (
            not moe_takes_owned_rows(self.mapping)
            or self.native_latent_moe is not None
            or prefix_sum.shape[1] != hidden_states.shape[1]
            or prefix_sum.shape[0] > ceil_div(hidden_states.shape[0], 8)
        ):
            raise ValueError(
                "A residual with only this rank's rows requires matching TP8 groups and at most an eighth of the token rows, rounded up"
            )
        if self.mapping.attn.dp_size > 1 and self.mapping.moe.tp_ep_size > 1:
            if ctx is None:
                raise ValueError("Kimi-K3 attention DP requires a ForwardContext.")
            # These two paths route every row; live_rows bounds only the paths below.
            return self._forward_attn_dp(hidden_states, prefix_sum, ctx)

        if self.execution_plan.use_native:
            return self._forward_amd(
                hidden_states,
                prefix_sum,
                num_global_tokens,
                max_num_tokens_per_gpu,
                ctx,
                prefix_is_sharded=prefix_is_sharded,
                next_mix=next_mix,
                attention_gather=attention_gather,
                attention_mix=attention_mix,
            )
        if attention_gather is not None:
            self.iris_state.join_gather(attention_gather)

        num_tokens = hidden_states.shape[0]
        if num_tokens == 0:
            return prefix_sum
        if (
            self.decode_moe is not None
            and ctx is not None
            and ctx.forward_mode.is_decode()
            and not prefix_is_sharded
            and num_tokens in self.decode_moe.owner.batches
        ):
            return self.decode_moe.run(hidden_states, prefix_sum, live_rows)

        routing_output_format = self._routing_output_format(ctx)
        if self.comm is None:
            raise RuntimeError("K3 MoE communication is not initialized")
        # Wide shared partials land in the Multimem buffer the tail reduces in place.
        shared_out = self.comm.acquire_shared_output(num_tokens)

        # The router, routed latent and shared gate/up read the same activation
        # and reduce over the same width, so one GEMM replaces three. Returns
        # None when the packed weight is unavailable or the shapes are outside
        # the fused kernel, which leaves the separate projections below.
        fused_inputs = self._latent_input_projections(
            hidden_states, shared_out=shared_out
        )
        down_proj = self.routed_expert_down_proj
        # Where the latent gathers its column shards, the logits split by expert the same way.
        column_router = (
            num_tokens >= _COLUMN_ROUTER_MIN_TOKENS
            and down_proj.gathers_columns(num_tokens)
        )
        if fused_inputs is not None:
            router_logits, routed_in, shared_partial = fused_inputs
        elif column_router:
            router_logits = self.gate.project_columns(
                hidden_states, down_proj.shard_rank, down_proj.shard_size
            )
            routed_in = shared_partial = None
        else:
            # Router runs uncontended on main (3us; on aux it starves to 14us
            # under concurrent GEMMs). When the selected experts need
            # precomputed TopK runs on the fork branch beside down_proj;
            # routing bypasses it.
            router_logits = self.gate(hidden_states)
            routed_in = shared_partial = None

        # Eager, prefill-graph and decode-graph forwards overlap the shared branch alike.
        with self.stream_fork.scope(enable=True) as fork:
            # Queued ahead of the branch, so the branch cannot delay the latent gather.
            if routed_in is None:
                routed_in, _ = self.routed_expert_down_proj(hidden_states)
            with fork.branch():
                if column_router:
                    # On the branch the gather overlaps the latent GEMM instead of preceding it.
                    router_logits = self.gate.gather_columns(
                        router_logits, down_proj.column_group
                    )
                topk_output = self.topk(
                    hidden_states,
                    router_logits,
                    output_format=routing_output_format,
                    num_token_non_padded=live_rows,
                )
                fork.record_checkpoint()
                if shared_partial is None:
                    shared_partial = self.shared_experts(
                        hidden_states,
                        down_out=shared_out,
                    )
                if num_tokens <= K3_SHARED_RS_MAX_TOKENS:
                    shared_shard = self.comm.shared_rs(shared_partial)
                elif prefix_is_sharded and self.comm.row_columns_ready:
                    self.comm.inject_row_residual(shared_partial)
                    prefix_sum = None
                elif not prefix_is_sharded and self.mapping.moe.tp_ep_size > 1:
                    # Beside the routed experts instead of after the join.
                    self.comm.inject_residual(shared_partial, prefix_sum)
                    prefix_sum = None

            fork.join_checkpoint()
            routed_partial = self._routed_experts(
                routed_in,
                topk_output,
                num_global_tokens,
                max_num_tokens_per_gpu,
                do_finalize=not self.comm.defer_finalize,
                defer_topk_reduce=False,
            )
            routed_latent = self.comm.routed_ar_fusion(routed_partial, num_tokens)

        if prefix_is_sharded and prefix_sum is not None:
            prefix_sum = all_gather(
                prefix_sum, self.mapping.moe.tp_ep_group, dim=0, backend=None
            )
        if num_tokens <= K3_SHARED_RS_MAX_TOKENS:
            return self.comm.up_proj_ag(routed_latent, shared_shard, prefix_sum)
        else:
            bank = (
                attention_mix
                if isinstance(attention_mix, _AttentionBankPremix)
                else None
            )
            return self.comm.up_proj_inject_ar(
                routed_latent,
                shared_partial,
                prefix_sum,
                attention_mix=bank,
                next_mix=next_mix,
            )


def create_kimi_linear_moe(
    config: KimiLinearConfig,
    mapping: Mapping,
    layer_index: int,
    model_scope: str,
    moe_block_count: int,
    quant_config: QuantizationConfig | None,
    prefix: str,
    alt_stream: torch.cuda.Stream | None,
    peer_weights: MoEPeerWeights | None = None,
    *,
    expert_layout: str | None,
) -> nn.Module:
    """Construct K3 MoE with the token ownership required by its transport.

    Arguments match the K3 MoE constructor; the returned module preserves the
    checkpoint parameter names and the common model-forward interface.
    ``expert_layout`` is the routed-expert bank layout to store (None leaves
    it to kernel selection).
    """
    implementation = KimiLinearMoE
    if get_all2all_backend().is_deepep():
        from tokenspeed.runtime.models.kimi_k3_deepep import KimiLinearMoEDeepEP

        implementation = KimiLinearMoEDeepEP
    if peer_weights is not None and implementation is not KimiLinearMoE:
        raise ValueError("Peer expert weights require the local MoE implementation")
    if expert_layout is not None and implementation is not KimiLinearMoE:
        raise ValueError("An expert bank layout requires the local MoE implementation")
    if (
        get_global_expert_location_metadata() is not None
        and implementation is not KimiLinearMoE
    ):
        raise ValueError(
            "Kimi-K3 expert placement requires the attention-DP MoE path, "
            "not --all2all-backend deepep"
        )
    peer_kwargs = {"peer_weights": peer_weights} if peer_weights is not None else {}
    layout_kwargs = (
        {"expert_layout": expert_layout} if expert_layout is not None else {}
    )
    return implementation(
        **peer_kwargs,
        **layout_kwargs,
        config=config,
        mapping=mapping,
        layer_index=layer_index,
        model_scope=model_scope,
        moe_block_count=moe_block_count,
        quant_config=quant_config,
        prefix=prefix,
        alt_stream=alt_stream,
    )


@dataclass(frozen=True)
class _MoeTailBinding:
    """A MoE layer bound to the fused MoE layer tail (``kimi_k3_moe_tail``).

    Attributes:
        layer: The packed layer.
        projection_weight: The weight returned by ``pack_input_projection``
            for MLA. KDA uses its own merged projection and stores None here.
        next_layer: The next layer when the tail also writes its attention
            input, which it then reads instead of mixing; else None.
    """

    layer: KimiK3MoeTailLayer
    projection_weight: torch.Tensor | None
    next_layer: "KimiLinearDecoderLayer | None"

    def serves(self, rows: int, ctx: "ForwardContext") -> bool:
        """Whether this forward runs the tail: a decode step of the tail's
        rows. Every rank of the group decides alike, so every rank launches
        the same layers' tails."""
        return ctx.forward_mode.is_decode() and rows == self.layer.tail.shape.rows


class KimiLinearDecoderLayer(nn.Module):
    """Kimi-K3 decoder layer: KDA/MLA dispatch + dense/MoE FFN + AttnRes.

    One class for both layer types — the AttnRes data flow is identical, only
    ``self_attn`` differs (dispatched by ``config.is_kda_layer(layer_id)``). The
    AttnRes path replaces the plain pre-norm residual with a
    learned block-residual mixing (``_apply_attn_res``) and runs *outside*
    ``CommManager`` fusion: attention/FFN output projections all-reduce in place
    (``reduce_results=True``) and the residual is threaded explicitly as the
    per-token ``block_residual`` buffer.
    """

    def __init__(
        self,
        config: KimiLinearConfig,
        mapping: Mapping,
        layer_id: int,
        model_scope: str,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        alt_stream: torch.cuda.Stream | None = None,
        *,
        qkv_parallel: DenseLayerMapping | None,
        output_parallel: DenseLayerMapping | None,
        peer_weights: MoEPeerWeights | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.mapping = mapping
        self.layer_id = layer_id

        # --- attention: KDA (linear) or NoPE-MLA (full); both under "self_attn" ---
        attn_prefix = add_prefix("self_attn", prefix)
        if config.is_kda_layer(layer_id):
            self.self_attn = KimiLinearKDA(
                config,
                mapping,
                layer_id,
                quant_config,
                attn_prefix,
                qkv_parallel=qkv_parallel,
                output_parallel=output_parallel,
            )
        else:
            mla_cls = KimiLinearMLAAttention
            if config.is_dsa_layer(layer_id):
                # K3.1 sparse MLA; imported here because kimi_k31 imports this module.
                from tokenspeed.runtime.models.kimi_k31 import KimiK31SparseMLAAttention

                mla_cls = KimiK31SparseMLAAttention
            self.self_attn = mla_cls(
                config=config,
                mapping=mapping,
                hidden_size=config.hidden_size,
                num_heads=config.num_attention_heads,
                qk_nope_head_dim=config.qk_nope_head_dim,
                qk_rope_head_dim=config.qk_rope_head_dim,
                v_head_dim=config.v_head_dim,
                q_lora_rank=config.q_lora_rank,
                kv_lora_rank=config.kv_lora_rank,
                max_position_embeddings=config.max_position_embeddings,
                quant_config=quant_config,
                layer_id=layer_id,
                prefix=attn_prefix,
                reduce_attn_results=False,  # layer fused AR+residual reduces
                alt_stream=alt_stream,
                qkv_parallel=qkv_parallel,
                output_parallel=output_parallel,
            )

        # --- FFN: dense MLP (first_k_dense_replace) or MoE block ---
        self.is_moe_layer = (
            config.num_experts is not None
            and layer_id >= config.first_k_dense_replace
            and layer_id % config.moe_layer_freq == 0
        )
        situ_beta, situ_linear_beta = _situ_betas(config)
        # A dense MLP on the attention group reduces through the attention reducer.
        self._dense_reduce_on_attn = (
            not self.is_moe_layer
            and mapping.dense.tp_size > 1
            and mapping.dense.tp_group == mapping.attn.tp_group
        )
        if self.is_moe_layer:
            # Named for the checkpoint index; not aliased as self.mlp (double
            # registration would duplicate every MoE param in state_dict).
            moe_prefix = add_prefix("block_sparse_moe", prefix)
            self.block_sparse_moe = create_kimi_linear_moe(
                moe_block_count=_k3_local_moe_blocks(config, mapping),
                config=config,
                mapping=mapping,
                layer_index=layer_id,
                model_scope=model_scope,
                quant_config=quant_config,
                prefix=moe_prefix,
                alt_stream=alt_stream,
                peer_weights=peer_weights,
                # The fused MoE tail reads the banks in place, so every
                # forward's experts read its layout where a tail serves.
                expert_layout=_moe_tail_expert_layout(
                    config, mapping, moe_expert_weight_dtype(quant_config, moe_prefix)
                ),
            )
        else:
            self.mlp = KimiLinearMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                tp_rank=mapping.dense.tp_rank,
                tp_size=mapping.dense.tp_size,
                tp_group=mapping.dense.tp_group,
                shared_parallel=None,
                quant_config=_dense_mlp_quant_config(quant_config),
                prefix=add_prefix("mlp", prefix),
                is_shared_expert=False,
                reduce_results=not self._dense_reduce_on_attn,
                activation_situ_beta=situ_beta,
                activation_situ_linear_beta=situ_linear_beta,
            )

        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

        # --- AttnRes modules ---
        block = config.attn_res_block_size
        self.is_block_write_layer = layer_id % block == 0
        self.block_write_idx = layer_id // block
        self.prev_valid_blocks = ceil_div(layer_id, block)
        self.self_attention_res_norm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.mlp_res_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attention_res_proj = ReplicatedLinear(
            config.hidden_size,
            1,
            bias=False,
            prefix=add_prefix("self_attention_res_proj", prefix),
        )
        self.mlp_res_proj = ReplicatedLinear(
            config.hidden_size, 1, bias=False, prefix=add_prefix("mlp_res_proj", prefix)
        )

        # K3 AttnRes bypasses CommManager's fused residual, but the MLA attention
        # still uses it for the (no-op in AllReduce mode) pre_attn_comm.
        self.k3_comm = K3AttnComm(mapping=mapping, hidden_size=config.hidden_size)

        self.attn_fork = StreamFork(alt_stream)
        # AttnRes entry and o-projection exit of the decode chain; bound by
        # prepare_communication_runtime.
        self.decode_attention: KimiK3DecodeAttentionLayer | None = None
        # (proj_w_getter, norm, valid_blocks) for the NEXT layer's attn-side
        # mix; set by the backbone after all layers exist. The partial launches
        # from this (MoE) layer's aux branch, hidden under the routed experts.
        self._next_attn_mix = None
        # Our attention input, mixed by the previous layer's MoE tail; the
        # next forward consumes it.
        self._premixed_input = None
        # The attention input our previous layer's MoE tail mixed over the
        # whole block history (``_AttentionBankPremix``), or None.
        self._banked_input = None
        # The snapshot scores the previous layer's combined launch stored for
        # ours (``_attnres_score_args``); the next forward consumes them.
        self._attnres_scores = None
        # The layer after next, whose snapshot scores our combined launch
        # stores for the next layer's; set by the backbone.
        self._attnres_score_next = None
        # The fused MoE layer tail that runs this layer's decode steps after
        # attention; bound by prepare_communication_runtime.
        self.moe_tail: _MoeTailBinding | None = None
        # Whether the next layer's mlp-side partial rides our sweep too.
        self._hoist_next_mlp = False
        self._mlp_slot = _attnres_mlp_slot(layer_id)
        self._attn_slot = _attnres_attn_slot(layer_id)
        # Precomputed rms_w * res_w products (fold_attn_res_weights).
        self._attn_wp: torch.Tensor | None = None
        self._mlp_wp: torch.Tensor | None = None
        # True when the PREVIOUS layer precomputes our attn-side block partial.
        self._attn_split = False
        # True when the PREVIOUS layer precomputes our mlp-side block partial.
        self._mlp_split = False
        self._dflash_attnres_capture_fallback = False
        # True when the NEXT layer folds our routed+shared residual accumulate
        # into its attn-side combine (we return the parts unsummed).
        self.comm_manager = CommManager(
            mapping=mapping,
            layer_id=layer_id,
            is_moe=self.is_moe_layer,
            prev_is_moe=False,
            dense_batch_invariant=False,
            input_layernorm=self.input_layernorm,
            post_attn_layernorm=self.post_attention_layernorm,
            query_sharded=False,
        )

    def fold_attn_res_weights(self) -> None:
        """Fold the AttnRes ``rms_w * res_w`` products the split kernels take.

        A live weight update re-runs this; the products are written in place
        so captured CUDA graphs keep their addresses.
        """
        self._attn_wp = bind_or_copy(
            self._attn_wp,
            (
                self.self_attention_res_norm.weight.float()
                * self.self_attention_res_proj.weight.reshape(-1).float()
            ).to(torch.bfloat16),
        )
        self._mlp_wp = bind_or_copy(
            self._mlp_wp,
            (
                self.mlp_res_norm.weight.float()
                * self.mlp_res_proj.weight.reshape(-1).float()
            ).to(torch.bfloat16),
        )

    def dense_mlp(self, h: torch.Tensor) -> torch.Tensor:
        """The dense MLP's output, reduced over its group."""
        out = self.mlp(h)
        if self._dense_reduce_on_attn and out.shape[0]:
            out, _ = self.k3_comm.reduce_for_attnres(out, None, producer_direct=False)
        return out

    def _reduce_attn_accumulate(
        self,
        attn_partial: torch.Tensor,
        prefix_sum: torch.Tensor | None,
        combine: tuple | None = None,
        *,
        producer_direct: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """All-reduce the attention partial and accumulate the residual.

        Delegates to :meth:`K3AttnComm.attn_reduce`; see kimi_k3_comm.py for
        the branch semantics (AttnRes-combine epilogue / fused AR+residual /
        B1 combine / plain reduce).
        """
        return self.k3_comm.attn_reduce(
            attn_partial,
            prefix_sum,
            combine,
            producer_direct=producer_direct,
            mlp_wp=self._mlp_wp,
        )

    def capture_attnres(
        self, prefix_sum: torch.Tensor, block_residual: torch.Tensor
    ) -> torch.Tensor:
        """Produce the preceding checkpoint tap before input norm and state writes."""
        mixed = _apply_attn_res(
            prefix_sum,
            block_residual,
            self.self_attention_res_proj,
            self.self_attention_res_norm,
            self.prev_valid_blocks,
        )
        return prefix_sum.clone() if mixed is prefix_sum else mixed

    def _fast_attention_mix(self, hidden_states: torch.Tensor) -> bool:
        n_tok = hidden_states.shape[0]
        return (
            self._attn_split
            and 0 < n_tok <= ATTNRES_SPLIT_MAX_TOKENS
            and hidden_states.is_cuda
            and self.prev_valid_blocks > 0
        )

    def _attention_premix(
        self, hidden_states: torch.Tensor, block_residual: torch.Tensor
    ) -> _AttentionPremix | None:
        """The fast-path mix of our input ``hidden_states`` for the previous
        layer's MoE tail to apply, or None if we would not take that path."""
        if not self._fast_attention_mix(
            hidden_states
        ) or self._fused_attnres_graph_available(hidden_states, block_residual):
            return None
        return _AttentionPremix(
            self._attn_wp,
            self.input_layernorm.weight,
            self.self_attention_res_norm.variance_epsilon,
            _sliced_scratch(hidden_states, self._attn_slot, hidden_states.shape[0]),
        )

    def _mix_into_attention(
        self,
        hidden_states: torch.Tensor,
        block_residual: torch.Tensor,
        premixed: torch.Tensor | None = None,
        partial_args: tuple | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """AttnRes entry: mix the residual candidates into the attention input.

        Returns ``(h, prefix_sum)`` -- with ``prefix_sum`` None at block-write
        layers (the snapshot consumed it). ``premixed`` is the fast-path mix
        the previous layer's MoE tail already applied. ``partial_args`` (from
        :meth:`_mix_partial_args`) are ``attnres_partial_dual`` arguments the
        fast-path combine launches with.
        """
        prefix_sum = hidden_states
        n_tok = prefix_sum.shape[0]
        fast_mix = self._fast_attention_mix(prefix_sum)
        if fast_mix and premixed is not None:
            h = premixed
        elif fast_mix:
            # The block partial was precomputed on the previous layer's aux
            # stream; only the prefix candidate is folded here.
            combine_args = (
                prefix_sum,
                self._attn_wp,
                self.input_layernorm.weight,
                self.self_attention_res_norm.variance_epsilon,
                _sliced_scratch(prefix_sum, self._attn_slot, n_tok),
                torch.empty_like(prefix_sum),
            )
            if partial_args is None:
                h = attnres_combine(*combine_args)
            else:
                h = attnres_combine_partial_dual(*combine_args, *partial_args)
        else:
            h = _apply_attn_res(
                prefix_sum,
                block_residual,
                self.self_attention_res_proj,
                self.self_attention_res_norm,
                self.prev_valid_blocks,
                out_norm=self.input_layernorm,
            )
        if self.is_block_write_layer:
            block_residual[self.block_write_idx] = prefix_sum  # snapshot
            prefix_sum = None
        return h, prefix_sum

    def _fused_attnres_graph_available(
        self, hidden_states: torch.Tensor, block_residual: torch.Tensor
    ) -> bool:
        # Split beats fused at decode: 47 us/step faster at bs = 8 (aux-stream partial).
        if self._dflash_attnres_capture_fallback:
            return False

        # B1 already fuses the post-attention mix into the all-reduce.
        if hidden_states.shape[0] == 1:
            return False

        num_tokens = hidden_states.shape[0]
        if (
            not self.is_block_write_layer
            and hidden_states.is_cuda
            and self.prev_valid_blocks > 0
            and self._mlp_wp is not None
            and 0 < num_tokens <= ATTNRES_SPLIT_MAX_TOKENS
        ):
            combine = (
                _sliced_scratch(hidden_states, self._mlp_slot, num_tokens),
                self.mlp_res_proj.weight.reshape(-1),
                self.mlp_res_norm.weight,
                self.post_attention_layernorm.weight,
                self.mlp_res_norm.variance_epsilon,
            )
            if self.k3_comm.fused_attnres_reduce_available(
                hidden_states,
                hidden_states,
                combine,
                self._mlp_wp,
            ):
                return False

        block_write_idx = self.block_write_idx if self.is_block_write_layer else -1
        pre_attn = attn_res_fwd_available(
            hidden_states,
            block_residual,
            self.self_attention_res_proj.weight.reshape(-1),
            self.self_attention_res_norm.weight,
            self.self_attention_res_norm.variance_epsilon,
            out_norm_weight=self.input_layernorm.weight,
            out_norm_eps=self.input_layernorm.variance_epsilon,
            num_valid_blocks=self.prev_valid_blocks,
            block_write_idx=block_write_idx,
        )
        if not pre_attn:
            return False

        mlp_valid_blocks = self.prev_valid_blocks + int(self.is_block_write_layer)
        return attn_res_fwd_available(
            hidden_states,
            block_residual,
            self.mlp_res_proj.weight.reshape(-1),
            self.mlp_res_norm.weight,
            self.mlp_res_norm.variance_epsilon,
            out_norm_weight=self.post_attention_layernorm.weight,
            out_norm_eps=self.post_attention_layernorm.variance_epsilon,
            delta=None if self.is_block_write_layer else hidden_states,
            num_valid_blocks=mlp_valid_blocks,
        )

    def pre_attention_mix(
        self, block_residual: torch.Tensor, rows: int
    ) -> _AttnResMixSpec:
        """This layer's input AttnRes mix, for the previous MoE tail to apply,
        with the attention's first projection where it can run there too."""
        from tokenspeed.runtime.models.kimi_k31 import KimiK31SparseMLAAttention

        next_weight = None
        gather = False
        if isinstance(self.self_attn, KimiK31SparseMLAAttention):
            next_weight = self.self_attn.precomputable_qkv_a_weight()
            gather = True
        elif isinstance(self.self_attn, KimiLinearKDA):
            # Only the Iris row-sharded MoE tail takes it, in whole row tiles.
            state = self.k3_comm.iris_state
            if (
                state is not None
                and state.sharded is not None
                and rows % state.sharded.NEXT_PROJECTION_ROW_TILE == 0
            ):
                next_weight = self.self_attn.precomputable_projection_weight()
        return _AttnResMixSpec(
            block_residual=block_residual,
            res_weight=self.self_attention_res_proj.weight.reshape(-1),
            rms_weight=self.self_attention_res_norm.weight,
            eps=self.self_attention_res_norm.variance_epsilon,
            out_norm_weight=self.input_layernorm.weight,
            out_norm_eps=self.input_layernorm.variance_epsilon,
            num_valid_blocks=self.prev_valid_blocks,
            block_write_idx=self.block_write_idx if self.is_block_write_layer else -1,
            next_weight=next_weight,
            gather_next_projection=gather,
        )

    def _forward_fused_attnres_graph(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        ctx: "ForwardContext",
        block_residual: torch.Tensor,
        stream: _ShardedResidualStream | None,
        banked: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one AttnRes launch on each side of the attention collective.

        With a sharded ``stream``, the previous MoE tail already mixed this
        layer's input and ``hidden_states`` holds this rank's residual rows.
        ``banked`` is this layer's input as the previous MoE tail mixed it,
        snapshot included.
        """
        prefix_sum = hidden_states
        residual_is_sharded = stream is not None and stream.sharded
        attn_kwargs = {}
        if residual_is_sharded:
            h = stream.activation
            if stream.projection is not None:
                attn_kwargs[
                    (
                        "precomputed_projection"
                        if isinstance(self.self_attn, KimiLinearKDA)
                        else "precomputed_qkv_a"
                    )
                ] = stream.projection
            stream.activation = None
            stream.projection = None
        elif banked is not None:
            h = banked
        else:
            h = _apply_attn_res(
                prefix_sum,
                block_residual,
                self.self_attention_res_proj,
                self.self_attention_res_norm,
                self.prev_valid_blocks,
                out_norm=self.input_layernorm,
                block_write_idx=(
                    self.block_write_idx if self.is_block_write_layer else -1
                ),
            )

        # The next layer's split-path partials ride our projection when it
        # carries both; the blocks they sweep are final once the mix above ran.
        next_partial_args = None
        if not residual_is_sharded:
            args = self._next_fallback_attnres_partial_args(prefix_sum, block_residual)
            if (
                args is not None
                and len(args) == 6
                and self.self_attn.can_fuse_attnres_partials(h, args)
            ):
                next_partial_args = args

        # The collective depends on row count and topology in every forward mode.
        projection_out = self.k3_comm.acquire_projection_output(
            h,
            self.self_attn.o_proj,
        )
        mixes_for_moe = (
            projection_out is not None
            and self.is_moe_layer
            and isinstance(self.block_sparse_moe, KimiLinearMoE)
            and self.block_sparse_moe.native_latent_moe is None
            and moe_takes_owned_rows(self.mapping)
        )
        # The MoE's input mix takes the projection's row windows as they land.
        if mixes_for_moe:
            windows = self.k3_comm.row_windows(
                projection_out,
                self.prev_valid_blocks + int(self.is_block_write_layer) + 1,
                eps=self.mlp_res_norm.variance_epsilon,
                out_norm_eps=self.post_attention_layernorm.variance_epsilon,
            )
        else:
            windows = None
        attn_partial = self.self_attn(
            positions=positions,
            hidden_states=h,
            ctx=ctx,
            comm_manager=self.comm_manager,
            attnres_partial_args=next_partial_args,
            projection_out=projection_out if windows is None else windows,
            **attn_kwargs,
        )
        window_round = None
        if windows is not None:
            attn_partial, window_round = attn_partial.partial, attn_partial.window_round
        published = (
            None
            if projection_out is None
            else self.k3_comm.take_published(attn_partial)
        )
        mixed = None
        # The MoE projects its own rows' inputs while the other rows gather.
        defer_gather = attn_partial.shape[0] >= _IRIS_MOE_ROW_INPUT_MIN_TOKENS
        if mixes_for_moe:
            mixed = self.k3_comm.mix_for_moe(
                attn_partial,
                None if self.is_block_write_layer else prefix_sum,
                block_residual,
                self.mlp_res_proj.weight.reshape(-1),
                self.mlp_res_norm.weight,
                eps=self.mlp_res_norm.variance_epsilon,
                out_norm_weight=self.post_attention_layernorm.weight,
                out_norm_eps=self.post_attention_layernorm.variance_epsilon,
                num_valid_blocks=self.prev_valid_blocks
                + int(self.is_block_write_layer),
                residual_is_sharded=residual_is_sharded,
                published=published,
                window_round=window_round,
                defer_gather=defer_gather,
            )
        prefix_is_sharded = mixed is not None
        attention_gather = None
        if mixed is not None:
            prefix_sum, h, *pending = mixed
            attention_gather = pending[0] if pending else None
        else:
            if residual_is_sharded:
                prefix_sum = stream.unshard(prefix_sum, block_residual)
            valid_blocks = self.prev_valid_blocks + int(self.is_block_write_layer)
            reduced = self.k3_comm.reduce_and_mix(
                attn_partial,
                None if self.is_block_write_layer else prefix_sum,
                block_residual,
                valid_blocks,
                (
                    self.mlp_res_proj.weight.reshape(-1),
                    self.mlp_res_norm.weight,
                    self.post_attention_layernorm.weight,
                ),
                eps=self.mlp_res_norm.variance_epsilon,
                out_norm_eps=self.post_attention_layernorm.variance_epsilon,
            )
            if reduced is not None:
                prefix_sum, h = reduced
            else:
                prefix_sum, delta = self.k3_comm.reduce_for_attnres(
                    attn_partial,
                    None if self.is_block_write_layer else prefix_sum,
                    producer_direct=projection_out is not None,
                )
                h = _apply_attn_res(
                    prefix_sum,
                    block_residual,
                    self.mlp_res_proj,
                    self.mlp_res_norm,
                    valid_blocks,
                    out_norm=self.post_attention_layernorm,
                    delta=delta,
                )

        # Before the MoE: the next layer's PDL combine prefetches this scratch early.
        if not prefix_is_sharded and next_partial_args is None:
            self._prepare_next_fallback_attnres_partial(prefix_sum, block_residual)
        if self.is_moe_layer:
            num_global_tokens, max_num_tokens_per_gpu = (
                self.comm_manager.get_num_tokens(ctx)
            )
            bank = (
                self._next_attention_bank(prefix_sum, block_residual, ctx)
                if stream is None and not prefix_is_sharded
                else None
            )
            result = self.block_sparse_moe(
                h,
                prefix_sum,
                num_global_tokens=num_global_tokens,
                max_num_tokens_per_gpu=max_num_tokens_per_gpu,
                # ctx is required by the cross-DP-EP token gather (was missing).
                ctx=ctx,
                prefix_is_sharded=prefix_is_sharded,
                next_mix=stream.next_mix if stream is not None else None,
                attention_gather=attention_gather,
                live_rows=_decode_live_rows(ctx),
                **({} if bank is None else {"attention_mix": bank}),
            )
            if bank is not None:
                self._next_attn_mix[0]._banked_input = bank.out
            prefix_sum = (
                result if stream is None else stream.finish(result, block_residual)
            )
        else:
            prefix_sum = prefix_sum + self.dense_mlp(h)
            if stream is not None:
                stream.finish(prefix_sum, block_residual)
        return prefix_sum, block_residual

    def _next_attention_bank(
        self,
        hidden_states: torch.Tensor,
        block_residual: torch.Tensor,
        ctx: "ForwardContext",
    ) -> _AttentionBankPremix | None:
        """The next layer's attention-input mix for our gathered MoE tail to
        apply, or None where the next layer would not run
        ``_forward_fused_attnres_graph`` on it."""
        if self._next_attn_mix is None:
            return None
        nxt = self._next_attn_mix[0]
        rows = hidden_states.shape[0]
        if (
            rows <= ATTNRES_SPLIT_MAX_TOKENS
            or (nxt.moe_tail is not None and nxt.moe_tail.serves(rows, ctx))
            or not nxt._fused_attnres_graph_available(hidden_states, block_residual)
        ):
            return None
        return _AttentionBankPremix(nxt.pre_attention_mix(block_residual, rows))

    def _next_fallback_attnres_partial_args(
        self,
        hidden_states: torch.Tensor,
        block_residual: torch.Tensor,
    ) -> tuple | None:
        """The split-path block partials a fused layer owes the next layer:
        ``attnres_partial_dual`` arguments when the next layer's mlp-side
        partial is hoisted here, else ``attnres_partial`` arguments, or None
        when the next layer mixes on its own."""
        num_tokens = hidden_states.shape[0]
        if (
            self._next_attn_mix is None
            or not hidden_states.is_cuda
            or not 0 < num_tokens <= ATTNRES_SPLIT_MAX_TOKENS
        ):
            return None

        next_layer, valid_blocks = self._next_attn_mix
        if next_layer._fused_attnres_graph_available(hidden_states, block_residual):
            return None
        attn_scratch = _sliced_scratch(hidden_states, next_layer._attn_slot, num_tokens)
        if self._hoist_next_mlp:
            return (
                block_residual[:valid_blocks],
                next_layer._mlp_wp,
                next_layer._attn_wp,
                next_layer.mlp_res_norm.variance_epsilon,
                _sliced_scratch(hidden_states, next_layer._mlp_slot, num_tokens),
                attn_scratch,
            )
        return (
            block_residual[:valid_blocks],
            next_layer._attn_wp,
            next_layer.self_attention_res_norm.variance_epsilon,
            attn_scratch,
        )

    def _prepare_next_fallback_attnres_partial(
        self,
        hidden_states: torch.Tensor,
        block_residual: torch.Tensor,
    ) -> None:
        """Bridge a fused layer to the existing split AttnRes fallback."""
        args = self._next_fallback_attnres_partial_args(hidden_states, block_residual)
        if args is None:
            return
        if len(args) == 6:
            attnres_partial_dual(*args)
        else:
            attnres_partial(*args)

    def _mix_partial_args(
        self,
        hidden_states: torch.Tensor,
        block_residual: torch.Tensor,
        premixed: torch.Tensor | None,
    ) -> tuple | None:
        """The hoisted ``attnres_partial_dual`` arguments ``forward`` would
        launch on the main stream right after the fast-path attention combine,
        for that combine to launch with, or None. Nothing between the two
        touches their operands: no snapshot is stored, no fork moves the
        partials to the aux stream and no projection produces them."""
        if (
            premixed is not None
            or self.is_block_write_layer
            or not self._hoist_next_mlp
            or not self._fast_attention_mix(hidden_states)
            or (
                get_is_capture_mode()
                and hidden_states.shape[0] > ATTNRES_STREAM_FORK_THRESHOLD
            )
        ):
            return None
        args = self._next_fallback_attnres_partial_args(hidden_states, block_residual)
        if args is None or self.self_attn.can_fuse_attnres_partials(
            hidden_states, args
        ):
            return None
        return args

    def _attnres_score_args(
        self, hidden_states: torch.Tensor, scores: torch.Tensor | None
    ) -> tuple:
        """The snapshot-score operands our combined launch adds to the
        hoisted partials: ``scores`` that the previous launch stored for
        them, and the layer after next's scores to store for the next
        launch, where it hoists that layer's partials over the same blocks.
        Empty where the launch at this size takes no scores."""
        next_layer, valid_blocks = self._next_attn_mix
        num_tokens = hidden_states.shape[0]
        if not attnres_column_partials_available(num_tokens, valid_blocks):
            return ()
        following = self._attnres_score_next
        next_scores = None
        if following is not None:
            out = _attnres_scores(hidden_states, following.layer_id % 2)[
                :, :valid_blocks, :num_tokens
            ]
            next_scores = (following._mlp_wp, following._attn_wp, out)
            next_layer._attnres_scores = out
        return scores, next_scores

    def _forward_moe_tail(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        ctx: "ForwardContext",
        block_residual: torch.Tensor,
        premixed: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """A decode step through the fused MoE layer tail: the AttnRes entry
        and attention up to the o-projection input as ``forward`` runs them,
        then one launch for the rest of the layer (``kimi_k3_moe_tail``)."""
        tail = self.moe_tail
        if self._fused_attnres_graph_available(hidden_states, block_residual):
            # The previous layer left no split partial for this entry: mix from
            # the whole blocks, as the fused forward does.
            h = _apply_attn_res(
                hidden_states,
                block_residual,
                self.self_attention_res_proj,
                self.self_attention_res_norm,
                self.prev_valid_blocks,
                out_norm=self.input_layernorm,
                block_write_idx=(
                    self.block_write_idx if self.is_block_write_layer else -1
                ),
            )
            stream = None if self.is_block_write_layer else hidden_states
        else:
            h, stream = self._mix_into_attention(
                hidden_states, block_residual, premixed
            )
        projection = self._moe_tail_projection(hidden_states, block_residual, h, ctx)
        attn_norm = None
        if isinstance(
            self.self_attn, KimiLinearKDA
        ) and kimi_k3_moe_tail_applies_attn_norm(tail.layer):
            attn_output, attn_norm = self.self_attn.o_proj_input_and_norm(
                h, ctx, projection=projection
            )
        else:
            attn_output = self.self_attn.o_proj_input(
                positions,
                h,
                ctx,
                self.comm_manager,
                projection=projection,
            )
        next_layer = tail.next_layer
        next_mix = None
        if next_layer is not None:
            next_mix = KimiK3NextMix(
                score_weight=next_layer._attn_wp,
                input_norm=next_layer.input_layernorm.weight,
                # The next layer's attention-side block partial, which this
                # layer's input projection produced above.
                partial=_sliced_scratch(
                    hidden_states, next_layer._attn_slot, hidden_states.shape[0]
                ),
                out=torch.empty_like(hidden_states),
            )
            next_layer._premixed_input = next_mix.out
        out = kimi_k3_moe_tail(
            tail.layer,
            attn_output,
            stream,
            block_residual,
            torch.empty_like(hidden_states),
            next_mix=next_mix,
            attn_norm=attn_norm,
        )
        return out, block_residual

    def _moe_tail_projection(
        self,
        hidden_states: torch.Tensor,
        block_residual: torch.Tensor,
        h: torch.Tensor,
        ctx: "ForwardContext",
    ):
        """The attention input projection for ``o_proj_input`` on the tail
        path. It also produces the next layer's AttnRes block partials where
        one launch can (``linear_attnres_partials``), as ``forward``'s
        projection does; otherwise they get their own launch first. The tail
        stores no snapshot, so the blocks they read are final here."""
        attn = self.self_attn
        packed = self.moe_tail.projection_weight
        partials = self._next_fallback_attnres_partial_args(
            hidden_states, block_residual
        )
        weight = None
        if partials is not None and len(partials) == 6:
            blocks, weight_a, weight_b, eps, scratch_a, scratch_b = partials
            weight = (
                attn.precomputable_projection_weight() if packed is None else packed
            )
            if weight is not None and not linear_attnres_partials_available(
                h, weight, blocks, weight_a, weight_b, scratch_a, scratch_b, eps=eps
            ):
                weight = None
        if weight is not None:

            def projection(x: torch.Tensor) -> torch.Tensor:
                return linear_attnres_partials(
                    x,
                    weight,
                    blocks,
                    weight_a,
                    weight_b,
                    scratch_a,
                    scratch_b,
                    eps=eps,
                )

            return projection
        self._prepare_next_fallback_attnres_partial(hidden_states, block_residual)
        if packed is None:
            return lambda x: attn.qkvgb_proj(x, ctx=ctx)[0]
        return lambda x: F.linear(x, packed)

    @torch.no_grad()
    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        ctx: "ForwardContext",
        block_residual: torch.Tensor,
        residual_stream: _ShardedResidualStream | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        premixed, self._premixed_input = self._premixed_input, None
        banked, self._banked_input = self._banked_input, None
        scores, self._attnres_scores = self._attnres_scores, None
        if self.moe_tail is not None and self.moe_tail.serves(
            hidden_states.shape[0], ctx
        ):
            return self._forward_moe_tail(
                positions, hidden_states, ctx, block_residual, premixed
            )
        stream = residual_stream
        rows = stream.activation if stream is not None and stream.sharded else None
        if self._fused_attnres_graph_available(
            hidden_states if rows is None else rows, block_residual
        ):
            return self._forward_fused_attnres_graph(
                positions,
                hidden_states,
                ctx,
                block_residual,
                stream,
                banked,
            )
        if stream is not None:
            # This path mixes and returns every row.
            hidden_states = stream.unshard(hidden_states, block_residual)

        mix_partials = self._mix_partial_args(hidden_states, block_residual, premixed)
        if mix_partials is not None:
            mix_partials += self._attnres_score_args(hidden_states, scores)
        h, prefix_sum = self._mix_into_attention(
            hidden_states, block_residual, premixed, mix_partials
        )
        # The mlp-side mixing's block partial hides under attention on the aux
        # stream (blocks are final for this layer once the snapshot above ran);
        # the combine after the attention AR only touches the prefix candidate.
        mlp_valid_blocks = self.prev_valid_blocks + (
            1 if self.is_block_write_layer else 0
        )
        num_tokens = h.shape[0]
        split_mix = (
            0 < num_tokens <= ATTNRES_SPLIT_MAX_TOKENS
            and h.is_cuda
            and mlp_valid_blocks > 0
        )
        scratch = _sliced_scratch(h, self._mlp_slot, num_tokens) if split_mix else None
        # Block-write layers only: theirs cannot ride the previous sweep.
        own_mlp = split_mix and not self._mlp_split
        next_mix = self._next_attn_mix if split_mix else None
        if next_mix is not None and next_mix[0]._fused_attnres_graph_available(
            hidden_states, block_residual
        ):
            # The next layer mixes its input from the blocks and never reads
            # a partial precomputed here.
            next_mix = None
        sc1 = (
            _sliced_scratch(h, next_mix[0]._attn_slot, num_tokens)
            if next_mix is not None
            else None
        )
        # The mlp-side combine (blocks partial + post-AR prefix) rides the
        # attention AR epilogue on the fused path.
        ar_combine = (
            (
                scratch,
                self.mlp_res_proj.weight.reshape(-1),
                self.mlp_res_norm.weight,
                self.post_attention_layernorm.weight,
                self.mlp_res_norm.variance_epsilon,
            )
            if split_mix
            else None
        )
        attnres_partial_args = None
        if next_mix is not None and self._hoist_next_mlp and mix_partials is None:
            next_layer, _ = next_mix
            # This layer's attention projection writes both block partials
            # hoisted for the next layer, which consumes their scratch slots.
            # Kernel availability below is the token-count capability gate.
            candidate_args = (
                block_residual[:mlp_valid_blocks],
                next_layer._mlp_wp,
                next_layer._attn_wp,
                self.mlp_res_norm.variance_epsilon,
                _sliced_scratch(h, next_layer._mlp_slot, num_tokens),
                sc1,
            )
            if self.self_attn.can_fuse_attnres_partials(h, candidate_args):
                attnres_partial_args = candidate_args
        reduce_consumes_scratch = (
            own_mlp
            and ar_combine is not None
            and prefix_sum is not None
            and (
                num_tokens == 1
                or (
                    self.k3_comm.attn_ar_fusion_ok
                    and num_tokens
                    <= global_server_args_dict["comm_fusion_max_num_tokens"]
                )
                or self.k3_comm.fused_attnres_reduce_available(
                    h,
                    prefix_sum,
                    ar_combine,
                    self._mlp_wp,
                )
            )
        )
        projection_out = self.k3_comm.acquire_projection_output(
            h, self.self_attn.o_proj
        )
        fork_enabled = (
            get_is_capture_mode()
            and num_tokens > ATTNRES_STREAM_FORK_THRESHOLD
            and (attnres_partial_args is None or own_mlp)
        )
        # The mlp-side partial runs ahead on this stream, so a KDA attention
        # can reduce in its o-projection's launch.
        output_reduce = (
            _GatedProjectionReduce(self.k3_comm, prefix_sum, ar_combine, self._mlp_wp)
            if isinstance(self.self_attn, KimiLinearKDA)
            and not fork_enabled
            and projection_out is None
            and ar_combine is not None
            and prefix_sum is not None
            else None
        )
        attn_kwargs = {} if output_reduce is None else {"output_reduce": output_reduce}
        with self.attn_fork.scope(enable=fork_enabled) as fork:
            with fork.branch():
                if next_mix is not None:
                    next_layer, _ = next_mix
                    if self._hoist_next_mlp:
                        if attnres_partial_args is None and mix_partials is None:
                            attnres_partial_dual(
                                block_residual[:mlp_valid_blocks],
                                next_layer._mlp_wp,
                                next_layer._attn_wp,
                                self.mlp_res_norm.variance_epsilon,
                                _sliced_scratch(h, next_layer._mlp_slot, num_tokens),
                                sc1,
                            )
                    else:
                        attnres_partial(
                            block_residual[:mlp_valid_blocks],
                            next_layer._attn_wp,
                            self.mlp_res_norm.variance_epsilon,
                            sc1,
                        )
                if own_mlp:
                    attnres_partial(
                        block_residual[:mlp_valid_blocks],
                        self._mlp_wp,
                        self.mlp_res_norm.variance_epsilon,
                        scratch,
                    )
            attn_out = self.self_attn(
                positions=positions,
                hidden_states=h,
                ctx=ctx,
                comm_manager=self.comm_manager,
                attnres_partial_args=attnres_partial_args,
                projection_out=projection_out,
                **attn_kwargs,
            )
            reduced = output_reduce is not None and output_reduce.result is not None
            if reduced:
                prefix_sum, h_fused = output_reduce.result
            elif not reduce_consumes_scratch:
                prefix_sum, h_fused = self._reduce_attn_accumulate(
                    attn_out,
                    prefix_sum,
                    combine=ar_combine,
                    producer_direct=projection_out is not None,
                )
        if reduce_consumes_scratch and not reduced:
            prefix_sum, h_fused = self._reduce_attn_accumulate(
                attn_out,
                prefix_sum,
                combine=ar_combine,
                producer_direct=projection_out is not None,
            )
        # --- mlp: AttnRes mixing -> norm -> FFN -> accumulate ---
        if h_fused is not None:
            h = h_fused
        elif split_mix:
            h = attnres_combine(
                prefix_sum,
                self._mlp_wp,
                self.post_attention_layernorm.weight,
                self.mlp_res_norm.variance_epsilon,
                scratch,
                torch.empty_like(prefix_sum),
            )
        else:
            h = _apply_attn_res(
                prefix_sum,
                block_residual,
                self.mlp_res_proj,
                self.mlp_res_norm,
                mlp_valid_blocks,
                out_norm=self.post_attention_layernorm,
            )
        if self.is_moe_layer:
            num_global_tokens, max_num_tokens_per_gpu = (
                self.comm_manager.get_num_tokens(ctx)
            )
            premix = (
                next_mix[0]._attention_premix(prefix_sum, block_residual)
                if next_mix is not None and stream is None
                else None
            )
            prefix_sum = self.block_sparse_moe(
                h,
                prefix_sum,
                num_global_tokens=num_global_tokens,
                max_num_tokens_per_gpu=max_num_tokens_per_gpu,
                ctx=ctx,
                prefix_is_sharded=False,
                live_rows=_decode_live_rows(ctx),
                **({} if premix is None else {"attention_mix": premix}),
            )
            if next_mix is not None:
                next_mix[0]._premixed_input = None if premix is None else premix.out
        else:
            prefix_sum = prefix_sum + self.dense_mlp(h)
        return prefix_sum, block_residual


# ===----------------------------------------------------------------------=== #
# Text backbone (KimiLinear)
# ===----------------------------------------------------------------------=== #


class KimiLinearModel(nn.Module):
    """Kimi-K3 text transformer: embedding + hybrid decoder layers + AttnRes.

    Runs the block-level attention-residual (AttnRes) data flow:
    a per-token ``block_residual`` buffer is threaded through the layers, and a
    final ``_apply_attn_res`` mixes the accumulated stream against the block
    snapshots before the output norm. The per-layer ``self_attn`` dispatch is
    ``KimiLinearDecoderLayer``'s job.
    """

    def __init__(
        self,
        config: KimiLinearConfig,
        mapping: Mapping,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.mapping = mapping
        self.quant_config = quant_config
        self.iris_states = K3AttnComm.iris_states
        self.peer_weights: MoEPeerWeights | None = None
        if mapping.moe_weight_sharing_size is not None:
            from tokenspeed.runtime.distributed.process_group_manager import (
                process_group_manager,
            )

            if get_all2all_backend() is not All2AllBackend.NONE:
                raise ValueError("Peer expert weights require --all2all-backend none")
            group_ranks = mapping.moe_weight_group
            process_group_manager.init_process_group(
                group_ranks, backend="gloo", name="moe_weights"
            )
            group = process_group_manager.get_process_group(
                "gloo", group_ranks, name="moe_weights"
            )
            # Equal physical shards keep peer descriptors identical on all ranks.
            slots = ceil_div(config.num_experts, group.size()) * group.size()
            partition = ExpertPartition(slots, group.rank(), group.size())
            store = create_peer_weight_store(
                partition=partition,
                group=group,
                device=torch.device("cuda", torch.cuda.current_device()),
                model_identity=f"{global_server_args_dict['model']}@{global_server_args_dict['revision']}",
                pool_page_bytes=16 * 1024**2,
                copy_implementation="simple",
                # K3 NVFP4 uses fabric storage; POSIX is a storage API option.
                handle_type="fabric",
                solution="cuda",
            )
            self.peer_weights = MoEPeerWeights(
                partition=partition, store=store, num_logical_experts=config.num_experts
            )

        # Agree on parsed sizes before any shared-expert subgroup is created.
        shared_size = envs.TOKENSPEED_KIMI_K3_SHARED_EXPERT_TP_SIZE.get()
        shared_parallel = validate_shared_expert_settings(mapping, shared_size)
        if shared_parallel is not None:
            initialize_shared_expert_group(shared_parallel)
            logger.info(
                f"K3 shared-expert TP enabled: tp_size={shared_parallel.tp_size}, num_groups={shared_parallel.dp_size}"
            )

        qkv_parallel, output_parallel = validate_projection_settings(
            mapping,
            envs.TOKENSPEED_KIMI_K3_QKV_PROJ_TP_SIZE.get(),
            envs.TOKENSPEED_KIMI_K3_O_PROJ_TP_SIZE.get(),
        )

        if self.peer_weights is not None and any(
            layout is not None and layout.tp_size > 1
            for layout in (shared_parallel, qkv_parallel, output_parallel)
        ):
            raise ValueError(
                "Peer expert weights require local shared-expert and attention projections"
            )

        alt_stream = (
            torch.cuda.Stream(priority=-1) if torch.cuda.is_available() else None
        )

        # Pipeline stage layer window: [pp_start_layer, pp_end_layer). Global
        # layer numbering everywhere; other stages' slots hold PPMissingLayer.
        self.pp_start_layer, self.pp_end_layer = pp_layer_window(
            config.num_hidden_layers, mapping
        )
        if mapping.is_first_pp_rank:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                org_num_embeddings=config.vocab_size,
                tp_rank=mapping.attn.tp_rank,
                tp_size=mapping.attn.tp_size,
                tp_group=mapping.attn.tp_group,
            )
        else:
            self.embed_tokens = None

        layers_scope = add_prefix("layers", prefix)

        def get_layer(idx: int, prefix: str):
            return KimiLinearDecoderLayer(
                config=config,
                mapping=mapping,
                layer_id=idx,
                model_scope=layers_scope,
                quant_config=quant_config,
                prefix=prefix,
                alt_stream=alt_stream,
                qkv_parallel=qkv_parallel,
                output_parallel=output_parallel,
                peer_weights=self.peer_weights,
            )

        self.layers = make_layers(
            config.num_hidden_layers,
            get_layer,
            prefix=layers_scope,
            pp_start_layer=self.pp_start_layer,
            pp_end_layer=self.pp_end_layer,
        )
        # Cross-layer attn-side mix precompute: a layer's aux stream computes
        # the NEXT layer's block partial alongside its own mlp-side partial
        # (one dual sweep under attention; blocks are final by then). Under PP
        # the pair must live on the same stage — the stage boundary severs the
        # dual sweep there, and the downstream stage's first layer falls back
        # to its own (non-split) AttnRes mixing.
        for i in range(self.pp_start_layer, self.pp_end_layer - 1):
            cur, nxt = self.layers[i], self.layers[i + 1]
            if nxt.prev_valid_blocks > 0:
                assert (
                    cur.mlp_res_norm.variance_epsilon
                    == nxt.self_attention_res_norm.variance_epsilon
                    == nxt.mlp_res_norm.variance_epsilon
                ), "dual partial assumes one shared RMS epsilon"
                cur._next_attn_mix = (nxt, nxt.prev_valid_blocks)
                nxt._attn_split = True
                # A block-write layer's own block does not exist a layer earlier.
                cur._hoist_next_mlp = not nxt.is_block_write_layer
                nxt._mlp_split = cur._hoist_next_mlp
        _pair_attnres_scores(self.layers, self.pp_start_layer, self.pp_end_layer)

        if mapping.is_last_pp_rank:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            # Model-level AttnRes output mixing.
            self.output_attn_res_norm = RMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )
            self.output_attn_res_proj = ReplicatedLinear(
                config.hidden_size,
                1,
                bias=False,
                prefix=add_prefix("output_attn_res_proj", prefix),
            )
        else:
            self.norm = None
            self.output_attn_res_norm = None
            self.output_attn_res_proj = None
        # One-based completed-layer ids; see set_eagle3_layers_to_capture.
        self.eagle3_layers_to_capture: tuple[int, ...] = ()
        # Closing AttnRes of the decode chain and the row counts it serves; bound
        # by prepare_communication_runtime.
        self.decode_final: PreparedAttnRes | None = None
        self.decode_batches: tuple[int, ...] = ()
        # The decode MoE chain's owner, whose side streams rejoin at the end of
        # every forward; bound by prepare_communication_runtime.
        self.decode_chain: KimiK3DecodeMoE | None = None

        # DFLASH/DSpark speculative decoding: layer indices whose *output*
        # stream is captured for the draft. Populated by
        # ``set_dflash_layers_to_capture``; empty means no capture.
        self.layers_to_capture: list[int] = []
        self.dflash_aux_stream: str = "prefix"
        # Each capture layer's positional tap index (the draft concatenates
        # taps in this order).
        self._dflash_capture_idx_map: dict[int, int] = {}
        self.pp_context_hidden_size: int | None = None

    def _refresh_dflash_capture_fallback(self) -> None:
        """Mark AttnRes consumers that need split execution."""
        captured = set(self.layers_to_capture)
        use_fallback = self.dflash_aux_stream == "attn_res"
        for layer_idx, layer in enumerate(self.layers):
            layer._dflash_attnres_capture_fallback = use_fallback and (
                layer_idx - 1 in captured
            )

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def pp_stage_state_spec(
        self, num_tokens: int, device: torch.device
    ) -> list[tuple[str, tuple[int, ...], torch.dtype]]:
        """Wire spec (name, shape, dtype) of the inter-stage boundary bundle.

        K3's boundary state is the accumulated ``prefix_sum`` stream plus the
        valid prefix of the AttnRes ``block_residual`` snapshot buffer. The
        upstream stage ships ``ceil_div(its pp_end_layer, block)`` snapshot
        rows and this stage expects ``ceil_div(pp_start_layer, block)`` — the
        two are the same number because the windows abut, so no shape
        metadata crosses the wire.
        """
        del device
        hidden = self.config.hidden_size
        valid_blocks = ceil_div(self.pp_start_layer, self.config.attn_res_block_size)
        # The activation dtype. get_default_dtype() would be wrong here (the
        # model-dtype context only wraps weight loading); take it from any
        # floating live parameter — mid-stage ranks have no embed/norm.
        dtype = None
        for param in self.parameters():
            if param.is_floating_point() and param.dtype in (
                torch.bfloat16,
                torch.float16,
            ):
                dtype = param.dtype
                break
        if dtype is None:
            dtype = torch.bfloat16
        spec = [
            ("hidden_states", (num_tokens, hidden), dtype),
            ("block_residual", (valid_blocks, num_tokens, hidden), dtype),
        ]
        if self.pp_context_hidden_size is not None:
            spec.append(
                (
                    "projected_context",
                    (num_tokens, self.pp_context_hidden_size),
                    torch.float32,
                )
            )
        return spec

    def _dspark_capture_stream(
        self,
        layer_idx: int,
        prefix_sum: torch.Tensor,
        block_residual: torch.Tensor,
    ) -> torch.Tensor:
        """Capture the configured target stream after layer_idx."""
        if self.dflash_aux_stream != "attn_res":
            return prefix_sum.clone()

        if layer_idx + 1 < len(self.layers):
            return self.layers[layer_idx + 1].capture_attnres(
                prefix_sum, block_residual
            )
        proj = self.output_attn_res_proj
        norm = self.output_attn_res_norm
        num_blocks = ceil_div(
            self.config.num_hidden_layers, self.config.attn_res_block_size
        )

        mixed = _apply_attn_res(prefix_sum, block_residual, proj, norm, num_blocks)
        return prefix_sum.clone() if mixed is prefix_sum else mixed

    def _sharded_residual_stream(
        self, hidden_states: torch.Tensor
    ) -> _ShardedResidualStream | None:
        """Let prefill MoE tails keep the residual row-sharded between layers."""
        rows = hidden_states.shape[0]
        # The tails mix the next layer's input with gfx950's AttnRes row mix
        # (``k3_row_mix_supported``), so the stream stays on CDNA4.
        if (
            rows < _K3_SHARDED_RESIDUAL_MIN_TOKENS
            or get_is_capture_mode()
            or not K3AttnComm.keeps_rows_sharded(rows)
        ):
            return None
        mapping = self.mapping
        if (
            mapping.pp_size != 1
            or not moe_takes_owned_rows(mapping)
            or self.norm is None
        ):
            return None
        return _ShardedResidualStream(
            mapping.attn.tp_group, mapping.attn.tp_rank, mapping.attn.tp_size, rows
        )

    def prefill_row_tile(self) -> tuple[int, int] | None:
        """Whole KDA projection tiles, up to the rows the Iris MoE tail holds.

        Only the TP8 Iris row-sharded MoE tail (gfx950) fuses the next KDA
        projection, so elsewhere a prefill takes any row count.
        """
        state = self.iris_states.get(self.mapping.attn.tp_group)
        if (
            state is None
            or state.sharded is None
            or not moe_takes_owned_rows(self.mapping)
        ):
            return None
        return state.sharded.NEXT_PROJECTION_ROW_TILE, state.sharded.output.shape[0]

    def _output_attn_res_mix(self, block_residual: torch.Tensor) -> _AttnResMixSpec:
        """The model-level output AttnRes mix and final norm."""
        return _AttnResMixSpec(
            block_residual=block_residual,
            res_weight=self.output_attn_res_proj.weight.reshape(-1),
            rms_weight=self.output_attn_res_norm.weight,
            eps=self.output_attn_res_norm.variance_epsilon,
            out_norm_weight=self.norm.weight,
            out_norm_eps=self.norm.variance_epsilon,
            num_valid_blocks=ceil_div(
                self.config.num_hidden_layers, self.config.attn_res_block_size
            ),
            block_write_idx=-1,
            next_weight=None,
            gather_next_projection=False,
        )

    def _embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Embed the ids, reducing the vocab shards' rows through the
        attention reducer, which shares the embedding's group."""
        if self.embed_tokens.tp_size == 1 or not input_ids.shape[0]:
            return self.embed_tokens(input_ids)
        partial = self.embed_tokens(input_ids, reduce_results=False)
        first = self.layers[self.pp_start_layer]
        reduced, _ = first.k3_comm.reduce_for_attnres(
            partial, None, producer_direct=False
        )
        return reduced

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        ctx: "ForwardContext",
        input_embeds: torch.Tensor | None = None,
        pp_inbound: PPStageState | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor | PPStageState, list | None]:
        if pp_inbound is not None:
            # Mid-pipeline stage: resume the AttnRes stream received from the
            # upstream stage instead of embedding.
            hidden_states = pp_inbound.hidden_states
        elif input_embeds is not None:
            hidden_states = input_embeds
        else:
            hidden_states = self._embed(input_ids)

        if (
            self.decode_final is not None
            and pp_inbound is None
            and ctx.forward_mode.is_decode()
            and hidden_states.shape[0] in self.decode_batches
        ):
            return self._forward_decode_chain(positions, hidden_states, ctx)

        # Per-forward AttnRes scratch, block-major so block_residual[:m] is a
        # contiguous kernel slice (fresh alloc = CUDA-graph safe); new_empty is
        # safe: slot j is written at layer j*block_size before any read.
        num_blocks = ceil_div(
            self.config.num_hidden_layers, self.config.attn_res_block_size
        )
        block_residual = hidden_states.new_empty(
            num_blocks, hidden_states.size(0), hidden_states.size(1)
        )
        if pp_inbound is not None:
            # Seed the upstream stage's snapshot rows; this stage's own
            # block-write layers fill the rest.
            inbound_blocks = pp_inbound.block_residual
            block_residual[: inbound_blocks.size(0)].copy_(inbound_blocks)

        capture_layers = self.layers_to_capture
        capture_dflash = bool(capture_layers)
        capture_eagle3 = bool(self.eagle3_layers_to_capture)
        dspark_context = ctx.dspark_context_producer
        aux_hidden_states: list[torch.Tensor] | None = (
            []
            if (capture_dflash and dspark_context is None) or capture_eagle3
            else None
        )
        projected_context = None
        if dspark_context is not None:
            projected_context = dspark_context.begin_stage(
                hidden_states,
                pp_inbound.projected_context if pp_inbound is not None else None,
            )

        prefix_sum = hidden_states
        if self.peer_weights is not None and hidden_states.shape[0] > 0:
            self.peer_weights.prefetch_first()

        def capture_tap(layer_idx: int) -> None:
            self._capture_tap(
                ctx,
                layer_idx,
                (
                    stream.gather(prefix_sum)
                    if stream is not None and stream.sharded
                    else prefix_sum
                ),
                block_residual,
                projected_context,
                aux_hidden_states,
            )

        # AttnRes taps mix every row of the snapshots, so the row-sharded stream ends with the first.
        stream_end = (
            min(capture_layers)
            if capture_dflash and self.dflash_aux_stream == "attn_res"
            else None
        )
        stream = KimiLinearModel._sharded_residual_stream(self, prefix_sum)
        for layer_idx in range(self.pp_start_layer, self.pp_end_layer):
            layer = self.layers[layer_idx]
            # Tap labels stay checkpoint indices. AttnRes L is produced at
            # L+1's entry on every topology, before that layer mutates snapshots.
            if self.dflash_aux_stream == "attn_res" and layer_idx - 1 in capture_layers:
                capture_tap(layer_idx - 1)
            weights = (
                nullcontext()
                if self.peer_weights is None
                else self.peer_weights.read_dense(
                    layer_idx, num_tokens=prefix_sum.shape[0]
                )
            )
            with weights:
                if stream is None:
                    prefix_sum, block_residual = layer(
                        positions, prefix_sum, ctx, block_residual
                    )
                elif layer_idx != stream_end:
                    stream.next_mix = (
                        self.layers[layer_idx + 1].pre_attention_mix(
                            block_residual, stream.rows
                        )
                        if layer_idx + 1 < self.pp_end_layer
                        else self._output_attn_res_mix(block_residual)
                    )
                    prefix_sum, block_residual = layer(
                        positions,
                        prefix_sum,
                        ctx,
                        block_residual,
                        residual_stream=stream,
                    )
                else:
                    stream.next_mix = None
                    prefix_sum, block_residual = layer(
                        positions,
                        prefix_sum,
                        ctx,
                        block_residual,
                        residual_stream=stream,
                    )
                    prefix_sum = stream.unshard(prefix_sum, block_residual)
                    stream = None
            if self.dflash_aux_stream == "prefix" and layer_idx in capture_layers:
                capture_tap(layer_idx)
            # Clone: the copy must survive the next layer's in-place residual writes.
            if capture_eagle3 and layer_idx + 1 in self.eagle3_layers_to_capture:
                assert aux_hidden_states is not None
                aux_hidden_states.append(
                    stream.gather(prefix_sum)
                    if stream is not None and stream.sharded
                    else prefix_sum.clone()
                )
        if self.decode_chain is not None:
            self.decode_chain.join()
        if stream is not None and stream.activation is None:
            prefix_sum = stream.unshard(prefix_sum, block_residual)
            stream = None

        if not self.mapping.is_last_pp_rank:
            # Hand the AttnRes thread state to the next stage: the prefix sum
            # plus the snapshot rows written so far. The wire count matches
            # the downstream spec because the windows abut on the same block
            # arithmetic (ceil_div of the shared boundary layer id).
            valid_blocks = ceil_div(self.pp_end_layer, self.config.attn_res_block_size)
            return (
                PPStageState(
                    # Detach from reusable collective comm_buff before PP send.
                    hidden_states=prefix_sum.clone(),
                    block_residual=block_residual[:valid_blocks],
                    projected_context=projected_context,
                ),
                None,
            )

        if (
            self.dflash_aux_stream == "attn_res"
            and self.config.num_hidden_layers - 1 in capture_layers
        ):
            capture_tap(self.config.num_hidden_layers - 1)

        if dspark_context is not None:
            self._write_dspark_context(ctx, positions, projected_context)

        if stream is not None:
            # Mix and norm already applied; the activation borrows collective storage.
            return stream.activation.clone(), aux_hidden_states
        hidden_states = _apply_attn_res(
            prefix_sum,
            block_residual,
            self.output_attn_res_proj,
            self.output_attn_res_norm,
            num_blocks,
            out_norm=self.norm,
        )
        # A sink that took every tap leaves no capture to store.
        return hidden_states, aux_hidden_states or None

    def _capture_tap(
        self,
        ctx: "ForwardContext",
        layer_idx: int,
        prefix_sum: torch.Tensor,
        block_residual: torch.Tensor,
        projected_context,
        aux_hidden_states: list | None,
    ) -> None:
        """Hand the drafter's capture of ``layer_idx``'s output to its consumer.

        ``block_residual`` is block-major.
        """
        capture_idx = self._dflash_capture_idx_map[layer_idx]
        dspark_context = ctx.dspark_context_producer
        sink = ctx.target_capture_sink if dspark_context is None else None
        if self.dflash_aux_stream != "attn_res" and (
            dspark_context is not None or sink is not None
        ):
            # Both read the prefix stream in stream order and keep no
            # reference to it, and a sink's forward stores no hidden
            # capture, so the stream needs no copy before the next layer.
            if dspark_context is not None:
                dspark_context.add_capture(projected_context, capture_idx, prefix_sum)
            else:
                sink.on_target_capture(capture_idx, prefix_sum)
            return
        captured = self._dspark_capture_stream(layer_idx, prefix_sum, block_residual)
        if dspark_context is not None:
            dspark_context.add_capture(projected_context, capture_idx, captured)
        else:
            if ctx.target_capture_sink is not None:
                ctx.target_capture_sink.on_target_capture(capture_idx, captured)
            assert aux_hidden_states is not None
            aux_hidden_states.append(captured)

    def _write_dspark_context(
        self, ctx: "ForwardContext", positions: torch.Tensor, projected_context
    ) -> None:
        """Write the DSpark context of this forward's rows into the draft cache."""
        # Target and draft views share the full-history group's page-id
        # space; keep the target's packed order: extend rows, then verify
        # rows. A pure prefill round (every request extending -- a PD
        # prefill engine never publishes a decode window) reads the
        # extend span only.
        if ctx.num_extends == ctx.bs:
            cache_locs = ctx.attn_backend.extend_span_locations()
        elif ctx.num_extends == 0:
            cache_locs = ctx.attn_backend.decode_window_locations()
        else:
            cache_locs = torch.cat(
                (
                    ctx.attn_backend.extend_span_locations(),
                    ctx.attn_backend.decode_window_locations(),
                )
            )
        cache_locs = cache_locs[: ctx.input_num_tokens]
        rows = cache_locs.shape[0]
        if rows < ctx.input_num_tokens:
            # A padded forward's filler rows past the write span have no slot.
            projected_context, positions = projected_context[:rows], positions[:rows]
        ctx.dspark_context_producer.write_context(
            projected_context, positions, cache_locs
        )

    def _forward_decode_chain(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        ctx: "ForwardContext",
    ) -> tuple[torch.Tensor, list | None]:
        """Decode through the TP8 mailbox chain; returns the normalized output and
        the captured hidden states, as the ordinary forward does.

        Each layer's AttnRes entry adds the previous feed-forward output (the
        MoE tail's ring row, or the dense MLP output) to ``prefix`` in place, so
        a layer's output is captured right after the next entry (the last one
        after the closing AttnRes). ``blocks`` is token-major here.
        """
        num_blocks = ceil_div(
            self.config.num_hidden_layers, self.config.attn_res_block_size
        )
        tokens, hidden = hidden_states.shape
        prefix = torch.empty_like(hidden_states)
        blocks = hidden_states.new_empty(tokens, num_blocks, hidden)
        entry_out = torch.empty_like(hidden_states)
        feed_in = torch.empty_like(hidden_states)
        dspark_context = ctx.dspark_context_producer
        projected_context = (
            None
            if dspark_context is None
            else dspark_context.begin_stage(hidden_states, None)
        )
        aux_hidden_states: list | None = (
            []
            if (self.layers_to_capture and dspark_context is None)
            or self.eagle3_layers_to_capture
            else None
        )

        def capture(layer_idx: int) -> None:
            if layer_idx in self.layers_to_capture:
                # Only the AttnRes stream reads the snapshots, block-major.
                block_residual = blocks.transpose(0, 1)
                if self.dflash_aux_stream == "attn_res":
                    block_residual = block_residual.contiguous()
                self._capture_tap(
                    ctx,
                    layer_idx,
                    prefix,
                    block_residual,
                    projected_context,
                    aux_hidden_states,
                )
            if layer_idx + 1 in self.eagle3_layers_to_capture:
                aux_hidden_states.append(prefix.clone())

        live_rows = _decode_live_rows(ctx)
        delta, ring = hidden_states, False
        for layer_idx in range(self.pp_start_layer, self.pp_end_layer):
            layer = self.layers[layer_idx]
            chain = layer.decode_attention
            h = chain.enter(delta, prefix, blocks, entry_out, ring=ring)
            if layer_idx > self.pp_start_layer:
                capture(layer_idx - 1)
            local = layer.self_attn.o_proj_input(
                positions, h, ctx, layer.comm_manager, projection=chain.project
            )
            x = chain.leave(local, prefix, blocks, feed_in)
            if layer.is_moe_layer:
                layer.block_sparse_moe.decode_moe.publish(x, live_rows)
                ring = True
            else:
                delta, ring = layer.dense_mlp(x), False
        out = torch.empty_like(hidden_states)
        if ring:
            self.decode_final.run_ring(prefix, blocks, out)
        else:
            self.decode_final.run(delta, prefix, blocks, out)
        self.decode_chain.join()
        capture(self.pp_end_layer - 1)
        if dspark_context is not None:
            self._write_dspark_context(ctx, positions, projected_context)
        return out, aux_hidden_states or None


def _check_indexer_load(
    *, unconsumed: list[str], loaded: set[str], expected: set[str]
) -> None:
    """Fail a K3.1 load whose DSA indexer tensors and parameters disagree.

    Args:
        unconsumed: Checkpoint ``indexer`` tensors with no model parameter.
        loaded: Indexer parameter names the checkpoint filled.
        expected: Every indexer parameter of this pipeline stage.
    """
    missing = sorted(expected - loaded)
    if unconsumed or missing:
        raise RuntimeError(
            "Kimi-K3.1 DSA indexer weights do not match the model: "
            f"unconsumed checkpoint tensors {sorted(unconsumed)[:8]} "
            f"({len(unconsumed)} total), parameters never loaded {missing[:8]} "
            f"({len(missing)} total)"
        )


class KimiLinearForCausalLM(BaseCausalLM):
    """Kimi-K3 text backbone: ``KimiLinearModel`` + lm head + logits processor.

    Inherits ``BaseCausalLM`` so the ``model.*`` / ``lm_head.*`` weight hierarchy
    matches the checkpoint (``language_model.model.*`` / ``language_model.lm_head.*``
    after the wrapper strips the ``language_model.`` prefix).
    """

    model_cls = KimiLinearModel
    supports_aux_capture = True

    @property
    def expert_placement(self) -> ExpertLocationMetadata | None:
        """The placement the MoE layers were built with; None routes trivially."""
        for layer in self.model.layers:
            if (
                isinstance(layer, KimiLinearDecoderLayer)
                and layer.is_moe_layer
                and isinstance(layer.block_sparse_moe, KimiLinearMoE)
            ):
                return layer.block_sparse_moe.expert_placement
        return None

    def dense_weight_layers(
        self,
    ) -> list[tuple[int, nn.Module, tuple[torch.Tensor, ...]]]:
        layers = []
        for index in range(max(1, self.model.pp_start_layer), self.model.pp_end_layer):
            layer = self.model.layers[index]
            attn = layer.self_attn
            absorbed = (
                tuple(value for value in (attn.w_kc, attn.w_vc) if value is not None)
                if isinstance(attn, KimiLinearMLAAttention)
                else ()
            )
            layers.append((index, layer, absorbed))
        return layers

    def post_quant_warmup(self) -> None:
        controller = self.model.peer_weights
        if controller is not None:
            controller.finalize()
            if self.mapping.dense_weight_sharing_size is not None:
                dense = DensePeerWeights.from_layers(
                    self.dense_weight_layers(),
                    expert_store=controller.store,
                    partition=controller.partition,
                    minimum_bytes=1 << 20,
                    model_identity=f"{global_server_args_dict['model']}@{global_server_args_dict['revision']}:dense",
                )
                controller.attach_dense_weights(dense)

    def close_peer_weights(self) -> None:
        if self.model.peer_weights is not None:
            self.model.peer_weights.close()

    def peer_weights_controller(self) -> MoEPeerWeights | None:
        return self.model.peer_weights

    def prepare_communication_runtime(self, max_num_tokens: int) -> bool:
        shared_mlps = [
            layer.block_sparse_moe.shared_experts
            for layer in self.model.layers
            if hasattr(layer, "block_sparse_moe")
            and layer.block_sparse_moe.shared_experts.shared_parallel is not None
        ]
        if shared_mlps:
            communication = shared_mlps[0].shared_communication
            weight = shared_mlps[0].gate_up_proj.weight
            if weight.dtype != torch.bfloat16:
                raise ValueError("Shared-expert TP currently requires BF16 weights")
            if communication is None:
                decode_rows = (
                    global_server_args_dict["max_num_seqs"]
                    // self.mapping.attn.dp_size
                    * _decode_verify_width()
                )
                communication = SharedExpertCommunication(
                    shared_mlps[0].shared_parallel,
                    max_num_tokens,
                    self.config.hidden_size,
                    weight.device,
                    min(max_num_tokens, decode_rows),
                )
            elif max_num_tokens > communication.capacity:
                raise RuntimeError("Cannot grow a prepared shared-expert workspace")
            for mlp in shared_mlps:
                mlp.shared_communication = communication
        routed_hidden_size = (
            self.config.routed_expert_hidden_size
            if self.config.routed_expert_hidden_size is not None
            else self.config.hidden_size
        )
        topk_merge_rows, topk_merge_rider_bytes = self._kvp_decode_topk_merge()
        prepared = prepare_k3_all_reduce_buffers(
            mapping=self.mapping,
            hidden_size=self.config.hidden_size,
            routed_hidden_size=routed_hidden_size,
            max_num_tokens=max_num_tokens,
            states=self.model.iris_states,
            pull_exchange_max_bytes=self._kvp_decode_exchange_bytes(),
            word_max_rows=(
                _IRIS_WORD_MAX_ROWS
                if self.mapping.lm_head.tp_group == self.mapping.attn.tp_group
                else 0
            ),
            topk_merge_max_rows=topk_merge_rows,
            topk_merge_rider_bytes=topk_merge_rider_bytes,
        )
        attn_state = self.model.iris_states.get(self.mapping.attn.tp_group)
        moe_state = self.model.iris_states.get(self.mapping.moe.tp_ep_group)
        moe_comm: K3MoeTailComm | None = None
        attn_comm: K3AttnComm | None = None
        for layer in self.model.layers:
            if not isinstance(layer, KimiLinearDecoderLayer):
                continue
            layer.k3_comm.iris_state = attn_state
            if attn_comm is None:
                attn_comm = layer.k3_comm
            if not layer.is_moe_layer:
                continue
            moe = layer.block_sparse_moe
            if isinstance(moe, KimiLinearMoE):
                moe.iris_state = moe_state
                if moe_comm is None:
                    moe_comm = moe.comm
        if moe_comm is not None:
            prepared = moe_comm.prepare(max_num_tokens) or prepared
        if attn_comm is not None:
            prepared = attn_comm.prepare_staged_projection(max_num_tokens) or prepared
            prepared = attn_comm.prepare_row_junction() or prepared
            decode_rows = (
                global_server_args_dict["max_num_seqs"]
                // self.mapping.attn.dp_size
                * _decode_verify_width()
            )
            prepared = (
                attn_comm.prepare_attnres_junction(min(max_num_tokens, decode_rows))
                or prepared
            )
        prepared = self._prepare_decode_chain() or prepared
        prepared = self._prepare_moe_tail() or prepared
        return bool(shared_mlps) or prepared

    def _prepare_moe_tail(self) -> bool:
        """Bind every MoE layer to the fused MoE layer tail where one serves;
        the MoE layers then already store their expert banks in its layout
        (``_moe_tail_expert_layout``). Collective over the attention
        tensor-parallel group, before graph capture."""
        model, mapping = self.model, self.mapping
        moe_layers = [
            (index, layer)
            for index, layer in enumerate(model.layers)
            if isinstance(layer, KimiLinearDecoderLayer) and layer.is_moe_layer
        ]
        if not moe_layers:
            return False
        shape = _moe_tail_shape(
            self.config,
            mapping,
            moe_layers[0][1].block_sparse_moe.experts.plan["weight_dtype"],
        )
        if (
            shape is None
            or kimi_k3_moe_tail_expert_layout(shape) is None
            or not all(_moe_tail_reads_layer(layer) for _, layer in moe_layers)
        ):
            return False
        from tokenspeed.runtime.distributed.process_group_manager import (
            process_group_manager,
        )

        tail = prepare_kimi_k3_moe_tail(
            shape,
            rank=mapping.attn.tp_rank,
            # The ranks exchange their buffer addresses over it.
            cpu_group=process_group_manager.get_process_group(
                "gloo", mapping.attn.tp_group
            ),
            device=torch.device("cuda", torch.cuda.current_device()),
        )
        starts_step = True
        for index, layer in moe_layers:
            moe = layer.block_sparse_moe
            next_layer = self._moe_tail_next_layer(layer, shape.rows)
            experts = moe.experts
            eps = {
                "mlp_res": layer.mlp_res_norm.variance_epsilon,
                "post_attention": layer.post_attention_layernorm.variance_epsilon,
                "latent": moe.routed_expert_norm.variance_epsilon,
            }
            if next_layer is not None:
                eps["next_mix"] = next_layer.self_attention_res_norm.variance_epsilon
            packed = pack_kimi_k3_moe_tail_layer(
                tail,
                layer_index=index,
                starts_step=starts_step,
                num_blocks=layer.prev_valid_blocks + int(layer.is_block_write_layer),
                restarts_prefix=layer.is_block_write_layer,
                eps=eps,
                tensors={
                    "o_proj": layer.self_attn.o_proj.weight,
                    "mlp_res_norm": layer.mlp_res_norm.weight,
                    "mlp_res_proj": layer.mlp_res_proj.weight.view(-1),
                    "post_attention_norm": layer.post_attention_layernorm.weight,
                    "router": moe.gate.weight,
                    "router_bias": moe.gate.e_score_correction_bias,
                    "latent_down": moe.routed_expert_down_proj.weight,
                    "latent_norm": moe.routed_expert_norm.weight,
                    "latent_up": moe.routed_expert_up_proj.weight,
                    "shared_gate_up": moe.shared_experts.gate_up_proj.weight,
                    "shared_down": moe.shared_experts.down_proj.weight,
                    "w13": experts.w13_weight,
                    "w13_scale": experts.w13_weight_scale,
                    "w2": experts.w2_weight,
                    "w2_scale": experts.w2_weight_scale,
                },
                writes_next_mix=next_layer is not None,
            )
            layer.moe_tail = _MoeTailBinding(
                layer=packed,
                projection_weight=(
                    None
                    if isinstance(layer.self_attn, KimiLinearKDA)
                    else layer.self_attn.pack_input_projection()
                ),
                next_layer=next_layer,
            )
            starts_step = False
        return True

    def _moe_tail_next_layer(
        self, layer: KimiLinearDecoderLayer, rows: int
    ) -> KimiLinearDecoderLayer | None:
        """The next layer, when ``layer``'s tail writes its attention input:
        where that layer would mix its input on the fast path from a block
        partial that ``layer`` prepares, which the tail then combines with its
        output instead of the next layer doing it."""
        if layer._next_attn_mix is None:
            return None
        candidate = layer._next_attn_mix[0]
        if candidate.is_block_write_layer:
            return None
        hidden = self.config.hidden_size
        # Path selection depends on shapes, strides and the device, never on
        # values; these tensors are made before graph capture.
        probe = candidate.input_layernorm.weight.new_empty((rows, hidden))
        bank = probe.new_empty((candidate.prev_valid_blocks, rows, hidden))
        if candidate._fast_attention_mix(
            probe
        ) and not candidate._fused_attnres_graph_available(probe, bank):
            return candidate
        return None

    def _kvp_decode_exchange_bytes(self) -> int:
        """The most bytes a rank sends in one KVP decode exchange of any
        attention layer, where the KVP group is the attention TP group whose
        K3 state holds the exchange."""
        attn = self.mapping.attn
        if attn.kvp_size == 1 or attn.kvp_group != attn.tp_group:
            return 0
        max_rows = max(_decode_graph_rows(), default=0)
        return max(
            (
                layer.self_attn.kvp_decode_exchange_bytes(max_rows)
                for layer in self.model.layers
                if hasattr(
                    getattr(layer, "self_attn", None), "kvp_decode_exchange_bytes"
                )
            ),
            default=0,
        )

    def _kvp_decode_topk_merge(self) -> tuple[int, int]:
        """Decode rows, and query bytes riding each, that the gather-merge of
        any attention layer's owned top-k holds, where the KVP group is the
        attention TP group whose K3 state holds it; zeros where no layer
        takes it."""
        from tokenspeed.runtime.models.kimi_k31 import KimiK31SparseMLAAttention

        attn = self.mapping.attn
        if attn.kvp_size == 1 or attn.kvp_group != attn.tp_group:
            return 0, 0
        max_rows = max(_decode_graph_rows(), default=0)
        capacities = [
            layer.self_attn.kvp_decode_topk_merge_capacity(max_rows)
            for layer in self.model.layers
            # PPMissingLayer slots, owned by another pipeline stage, have none.
            if isinstance(getattr(layer, "self_attn", None), KimiK31SparseMLAAttention)
        ]
        return (
            max((rows for rows, _ in capacities), default=0),
            max((rider for _, rider in capacities), default=0),
        )

    def _prepare_decode_chain(self) -> bool:
        """Bind the decode MoE chain where every MoE layer's execution plan allows it
        and its kernels serve the layer, then every layer's AttnRes entry and
        o-projection exit when all attention modules allow it."""
        config, args = self.config, global_server_args_dict
        layers = [
            layer
            for layer in self.model.layers
            if isinstance(layer, KimiLinearDecoderLayer) and layer.is_moe_layer
        ]
        moes = [layer.block_sparse_moe for layer in layers]
        # A prefill-only role never decodes. The tail rotates three mailbox
        # parities, which 3k + 1 MoE layers collide on.
        if (
            args["disaggregation_mode"] == "prefill"
            or not moes
            or len(moes) % 3 == 1
            or not all(
                isinstance(moe, KimiLinearMoE) and moe.execution_plan.decode_chain
                for moe in moes
            )
        ):
            return False
        from tokenspeed_kernel.ops.moe._cute_dsl.k3_decode_support import (
            MAX_ROWS,
            attention_supports,
            supports,
        )

        if not all(
            # The chain reads narrowed latent shards, a routed norm and a local
            # shared expert.
            moe.routed_expert_down_proj.narrowed
            and moe.routed_expert_up_proj.narrowed
            and moe.routed_expert_norm is not None
            and moe.shared_experts.shared_parallel is None
            and supports(
                tp_size=moe.mapping.moe.tp_size,
                hidden_size=config.hidden_size,
                latent_size=moe.routed_hidden,
                num_experts=config.num_experts,
                top_k=config.num_experts_per_token,
                num_groups=config.num_expert_group,
                topk_groups=config.topk_group,
                scoring_func=config.moe_router_activation_func,
                linear_beta=config.activation_situ_linear_beta,
                router_dtype=moe.gate.weight.dtype,
                expert_dtype=moe.experts.plan["weight_dtype"],
                pdl=pdl_enabled(),
                batch_invariant=args["force_deterministic_rsag"]
                or args["batch_invariant_collectives"],
            )
            for moe in moes
        ):
            return False
        batches = tuple(sorted(r for r in _decode_graph_rows() if r <= MAX_ROWS))
        if not batches:
            return False
        from tokenspeed.runtime.distributed.process_group_manager import (
            process_group_manager as pg_manager,
        )

        group = pg_manager.get_device_process_group(self.mapping.moe.tp_ep_group)
        if not multicast_backend_available(group):
            return False
        from tokenspeed_kernel.ops.moe._cute_dsl.k3_decode import KimiK3DecodeMoE

        decoders = [
            layer
            for layer in self.model.layers
            if isinstance(layer, KimiLinearDecoderLayer)
        ]

        def attention_served(layer) -> bool:
            # The chain owns the o-projection's reduction and gates MLA outputs.
            attn = layer.self_attn
            kda = isinstance(attn, KimiLinearKDA)
            parts = attn.input_projection_parts()
            return (
                attn.qkv_parallel is None
                and attn.output_parallel is None
                and not attn.o_proj.supports_fp8_group128_input
                and (kda or attn.use_output_gate)
                and len({part.dtype for part in parts}) == 1
                and attention_supports(
                    projection_rows=sum(part.shape[0] for part in parts),
                    o_proj_width=attn.o_proj.weight.shape[1],
                    projection_dtype=parts[0].dtype,
                    o_proj_dtype=attn.o_proj.weight.dtype,
                )
            )

        serve_attention = len(decoders) == self.config.num_hidden_layers and all(
            attention_served(layer) for layer in decoders
        )
        # Packed before the MoE layers record the next attention's weights.
        projections = (
            [layer.self_attn.pack_input_projection() for layer in decoders]
            if serve_attention
            else []
        )
        beta, linear_beta = _situ_betas(self.config)
        owner = KimiK3DecodeMoE(
            group=group,
            batches=batches,
            verify_width=_decode_verify_width(),
            moe_layers=len(layers),
            beta=beta,
            linear_beta=linear_beta,
        )
        for ordinal, layer in enumerate(layers):
            moe = layer.block_sparse_moe
            norm = moe.routed_expert_norm
            # The chain prefetches the next attention's weights while the experts run.
            following = decoders[decoders.index(layer) + 1 :]
            moe.decode_moe = owner.layer(
                ordinal=ordinal,
                layer_idx=layer.layer_id,
                router=moe.gate.weight,
                correction_bias=moe.gate.e_score_correction_bias,
                routed_scaling_factor=moe.routed_scaling_factor,
                renormalize=self.config.moe_renormalize,
                down_shard=moe.routed_expert_down_proj.weight,
                shared_gate_up=moe.shared_experts.gate_up_proj.weight,
                shared_down=moe.shared_experts.down_proj.weight,
                w13=moe.experts.w13_weight,
                w13_scale=moe.experts.w13_weight_scale,
                w2=moe.experts.w2_weight,
                w2_scale=moe.experts.w2_weight_scale,
                norm_weight=norm.weight,
                norm_eps=norm.variance_epsilon,
                up_shard=moe.routed_expert_up_proj.weight,
                next_attention=(
                    following[0].self_attn.decode_weights() if following else ()
                ),
            )
        self.model.decode_chain = owner
        logger.info(
            f"K3 decode MoE chain bound to {len(layers)} layers for batches {batches}"
        )
        if not serve_attention:
            return True
        from tokenspeed_kernel.ops.moe._cute_dsl.k3_decode import (
            KimiK3DecodeAttention,
        )

        attention = KimiK3DecodeAttention(
            group=pg_manager.get_device_process_group(self.mapping.attn.tp_group),
            batches=batches,
            moe=owner,
        )
        for layer, projection in zip(decoders, projections, strict=True):
            layer.decode_attention = attention.layer(
                layer,
                layer_idx=layer.layer_id,
                mla=isinstance(layer.self_attn, KimiLinearMLAAttention),
                first=layer is decoders[0],
                projection_weight=projection,
                moe=layer.block_sparse_moe.decode_moe if layer.is_moe_layer else None,
            )
        self.model.decode_final = attention.final(
            res_norm=self.model.output_attn_res_norm,
            res_proj=self.model.output_attn_res_proj,
            out_norm=self.model.norm,
            num_blocks=ceil_div(
                self.config.num_hidden_layers, self.config.attn_res_block_size
            ),
        )
        self.model.decode_batches = batches
        logger.info(f"K3 decode attention chain bound to {len(decoders)} layers")
        return True

    def set_eagle3_layers_to_capture(self, layer_ids: list[int] | None = None) -> None:
        """Take the draft config's one-based completed-layer ids unchanged."""
        self.require_aux_capture()
        num_layers = len(self.model.layers)
        selected = (
            [2, num_layers // 2, num_layers - 3]
            if layer_ids is None
            else list(layer_ids)
        )
        if selected != sorted(selected) or len(set(selected)) != len(selected):
            raise ValueError(
                "K3 EAGLE3 layer ids must be unique and sorted ascending, "
                f"got {selected}."
            )
        invalid = [layer_id for layer_id in selected if not 1 <= layer_id <= num_layers]
        if invalid:
            raise ValueError(
                "K3 EAGLE3 layer ids must identify a completed K3 layer; "
                f"got invalid ids {invalid} for {num_layers} layers."
            )
        self.model.eagle3_layers_to_capture = tuple(selected)

    def set_dflash_layers_to_capture(self, layer_ids: list[int]) -> None:
        """Capture the K3 residual stream after each named target layer.

        DFLASH/DSpark checkpoints name 0-indexed completed-layer outputs. The
        per-layer return has already accumulated the layer output into K3's
        prefix stream, matching vLLM's target-side capture contract.
        """
        self.require_aux_capture()
        num_layers = len(self.model.layers)
        if len(set(layer_ids)) != len(layer_ids):
            raise ValueError("DFLASH target_layer_ids must be unique.")
        invalid = [val for val in layer_ids if val < 0 or val >= num_layers]
        if invalid:
            raise ValueError(
                "DFLASH target_layer_ids must map to capturable target layer "
                f"outputs. Got invalid ids {invalid}; valid range is "
                f"[0, {num_layers - 1}] for {num_layers} target layers."
            )
        self.capture_aux_hidden_states = True
        # Ascending: the draft concatenates the taps positionally, so the
        # capture order is part of the weight contract.
        self.model.layers_to_capture = sorted(layer_ids)
        self.model._dflash_capture_idx_map = {
            layer_idx: i for i, layer_idx in enumerate(self.model.layers_to_capture)
        }
        self.model._refresh_dflash_capture_fallback()

    def set_target_context_capture(
        self, layer_ids: list[int], stream: str, hidden_size: int
    ) -> None:
        """Configure per-tap projection without retaining concatenated hidden rows."""
        self.set_dflash_layers_to_capture(layer_ids)
        self.set_dflash_aux_hidden_stream(stream)
        self.capture_aux_hidden_states = False
        self.model.pp_context_hidden_size = hidden_size

    def set_dflash_aux_hidden_stream(self, stream: str) -> None:
        """Select which K3 residual stream the DFLASH/DSpark taps read."""
        if stream not in ("prefix", "attn_res"):
            raise ValueError(
                f"Unknown DFLASH aux hidden stream {stream!r}; "
                "expected 'prefix' or 'attn_res'."
            )
        if stream == "attn_res" and not getattr(
            self.config, "attn_res_block_size", None
        ):
            raise ValueError(
                "The 'attn_res' aux hidden stream needs a target with AttnRes "
                "enabled (config.attn_res_block_size); this target has none."
            )
        self.model.dflash_aux_stream = stream
        self.model._refresh_dflash_capture_fallback()
        logger.info(
            "DFLASH/DSpark target capture: layers="
            f"{tuple(self.model.layers_to_capture)!s} stream={stream!s}",
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        """Load the ``model.*`` / ``lm_head.*`` text weights.

        Reuses the DeepSeek machinery: ``gate_proj``/``up_proj`` stack into
        ``gate_up_proj``; ``q_a_proj``/``kv_a_proj_with_mqa`` fuse into
        ``fused_qkv_a_proj_with_mqa``; routed experts go through the MoE
        checkpoint loader (``w1``/``w3``/``w2`` -> ``w13``/``w2``, MXFP4).

        KDA layers' remaining ``self_attn.*`` weights (conv + A_log / dt_bias /
        f_b / o_norm / o_proj) load directly through the default path — their
        names match ``KimiLinearKDA``'s modules 1:1 (no fusion).

        ModelOpt FP8_PB_WO checkpoints (nvidia/Kimi-K3-NVFP4) are adapted by
        ``preprocess_fp8_pb_wo_weights`` before any of the above: only f_b
        (raw GEMV inside the KDA attention backend) arrives block-dequantized
        to bf16; every other attention projection stays FP8-resident with its
        scale renamed to ``weight_scale_inv`` — o_proj / kv_b / q_b flow to
        their w8a8 LinearBase params, the KDA merged q/k/v/g/f_a/b shards
        stack into the FP8 qkvgb buffer (segment-concatenated scale grid),
        and the MLA q_a/kv_a/g segments are reassembled verbatim into the
        fused_qkv_a private layout below.
        """
        weights = preprocess_fp8_pb_wo_weights(weights, self.quant_config)
        weights = preprocess_mxfp4_checkpoint_weights(
            weights,
            self.quant_config,
            dequantize_mxfp4_module=lambda module: bool(
                _K3_DENSE_MLP_MODULE.search(module)
            ),
        )
        config = self.config
        stacked_params_mapping = [
            # KDA q/k/v/g/f_a/b stack into qkvgb_proj; MLA's g_proj falls
            # through (no such param on MLA layers).
            ("self_attn.qkvgb_proj", "self_attn.q_proj", "q"),
            ("self_attn.qkvgb_proj", "self_attn.k_proj", "k"),
            ("self_attn.qkvgb_proj", "self_attn.v_proj", "v"),
            ("self_attn.qkvgb_proj", "self_attn.g_proj", "g"),
            ("self_attn.qkvgb_proj", "self_attn.f_a_proj", "f_a"),
            ("self_attn.qkvgb_proj", "self_attn.b_proj", "b"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]
        fuse_qkv_a_proj = config.q_lora_rank is not None

        params_dict = dict(self.named_parameters())

        # ModelOpt FP8_PB_WO fused_qkv_a assembly: MLA q_a / kv_a / g_proj
        # arrive FP8-resident with per-segment block scales. The canonical
        # [q_a | kv_a | gate] order is not 128-block aligned (the gate would
        # start at row q_lora+kv_lora+rope = 2112), so collect the six
        # tensors per MLA layer and stack them VERBATIM in the private
        # [gate | q_a | kv_a | pad] order (_FP8_FUSED_QKV_A_ORDER) — zero
        # requantization. KDA g_proj (FP8 too, but stacked into the merged
        # qkvgb buffer) and bf16 checkpoints skip this path entirely.
        fp8_fused_pending: dict[str, dict[str, torch.Tensor]] = {}
        fp8_fused_segments = frozenset(_FP8_FUSED_QKV_A_ORDER)

        def _try_fp8_fused_assembly(name: str, loaded_weight: torch.Tensor) -> bool:
            is_scale = name.endswith(".weight_scale_inv")
            if not (is_scale or name.endswith(".weight")):
                return False
            module_name = name.rsplit(".", 1)[0]
            leaf = module_name.rsplit(".", 1)[-1]
            if leaf not in fp8_fused_segments:
                return False
            base = module_name.rsplit(".", 1)[0]
            fused_weight_name = f"{base}.fused_qkv_a_proj_with_mqa.weight"
            if fused_weight_name not in params_dict:
                return False  # KDA layers (g_proj) or unfused configs
            if f"{base}.fused_qkv_a_proj_with_mqa.weight_scale_inv" not in params_dict:
                return False  # bf16 or per-channel FP8: canonical fused path
            if not is_scale and loaded_weight.dtype not in _FP8_WEIGHT_DTYPES:
                return False  # bf16 checkpoints keep the existing fused path
            entry = fp8_fused_pending.setdefault(base, {})
            entry[f"{leaf}.{'scale' if is_scale else 'weight'}"] = loaded_weight
            if len(entry) < 2 * len(fp8_fused_segments):
                return True
            pieces = fp8_fused_pending.pop(base)
            # The checkpoint gate is globally head-sharded; take this
            # attention rank's rows (its scale grid slices with it as long
            # as the shard is block-aligned).
            gate_w = pieces["g_proj.weight"]
            gate_s = pieces["g_proj.scale"]
            gate_rows = gate_w.shape[0] // self.mapping.attn.tp_size
            if gate_rows % 128 != 0:
                raise ValueError(
                    f"FP8 fused_qkv_a gate shard ({gate_rows} rows) must "
                    "align to the 128-row scale-block grid; adjust the "
                    "attention TP size."
                )
            gate_start = self.mapping.attn.tp_rank * gate_rows
            blocks_per_shard = gate_rows // 128
            block_start = self.mapping.attn.tp_rank * blocks_per_shard
            weight_param = params_dict[fused_weight_name]
            # Verbatim stack in the private [gate | q_a | kv_a | pad] order:
            # every boundary is 128-aligned, so codes and scale rows copy
            # bit-identically — zero requantization; consumers split via
            # _split_fused_qkv_a. The segment order is derived from
            # _FP8_FUSED_QKV_A_ORDER so loader and consumers cannot drift.
            ordered = {
                "g_proj": (
                    gate_w[gate_start : gate_start + gate_rows],
                    gate_s[block_start : block_start + blocks_per_shard],
                ),
                "q_a_proj": (pieces["q_a_proj.weight"], pieces["q_a_proj.scale"]),
                "kv_a_proj_with_mqa": (
                    pieces["kv_a_proj_with_mqa.weight"],
                    pieces["kv_a_proj_with_mqa.scale"],
                ),
            }
            fused_w, fused_s = _assemble_fp8_fused_qkv_a(
                [ordered[leaf] for leaf in _FP8_FUSED_QKV_A_ORDER],
                # Assemble the full padded layout before the ordinary column
                # loader intersects it with this projection rank's row shard.
                total_rows=self.get_submodule(
                    f"{base}.fused_qkv_a_proj_with_mqa"
                ).output_size,
            )
            weight_param.weight_loader(weight_param, fused_w)
            scale_param = params_dict[
                f"{base}.fused_qkv_a_proj_with_mqa.weight_scale_inv"
            ]
            scale_param.weight_loader(scale_param, fused_s)
            return True

        # Every placed slot is filled from the logical expert it holds,
        # replicas included.
        expert_placement = self.expert_placement
        peers = self.model.peer_weights
        moe_loader = build_moe_checkpoint_loader(
            params_dict=params_dict,
            expert_schema=ExpertCheckpointSchema(
                gate_proj_name="w1", up_proj_name="w3", down_proj_name="w2"
            ),
            num_experts=(
                config.num_experts
                if expert_placement is None
                else expert_placement.num_physical_experts
            ),
            ep_rank=peers.partition.rank if peers else self.mapping.moe.ep_rank,
            ep_size=peers.partition.size if peers else self.mapping.moe.ep_size,
            num_storage_slots=peers.partition.num_experts if peers else None,
            expert_placement=expert_placement,
        )

        pp_start = self.model.pp_start_layer
        pp_end = self.model.pp_end_layer
        pp_windowed = not (pp_start == 0 and pp_end == config.num_hidden_layers)
        # Indexer tensors load 1:1; a missing or extra one fails the load.
        strict_indexer = bool(config.dsa_layer_ids)
        unconsumed_indexer: list[str] = []
        loaded_indexer: set[str] = set()

        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue
            # MTP checkpoints append NextN draft layer(s) past num_hidden_layers;
            # the draft worker loads those.
            if name.startswith("model.layers."):
                layer_str = name.split(".")[2]
                if layer_str.isdigit() and int(layer_str) >= config.num_hidden_layers:
                    continue
                # Skip layers another pipeline stage owns: the MoE loader
                # raises on a matched-but-unloadable expert weight, so
                # out-of-window layers must be dropped before it sees them.
                if (
                    pp_windowed
                    and layer_str.isdigit()
                    and not pp_start <= int(layer_str) < pp_end
                ):
                    continue
            # Compressed-tensors MXFP4 routed experts ship the packed weight as
            # ``...w{1,2,3}.weight_packed``; the mxfp4 MoE param is
            # ``w13_weight`` / ``w2_weight`` (packed uint8), so drop the
            # ``_packed`` suffix for the expert loader (scale keeps ``weight_scale``).
            if "experts." in name and name.endswith(".weight_packed"):
                name = name[: -len(".weight_packed")] + ".weight"
            # KDA conv weights are plain params named ``<qkv>_conv1d_weight``.
            if "_conv1d.weight" in name:
                name = name.replace("_conv1d.weight", "_conv1d_weight")

            # FP8-resident fused_qkv_a segments (verbatim reorder), see above.
            if _try_fp8_fused_assembly(name, loaded_weight):
                continue

            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                if ".experts." in name and name not in params_dict:
                    continue  # routed-expert weights handled by moe_loader below
                    # NB: ``.experts.`` (leading dot) so ``shared_experts`` is
                    # NOT matched -- its gate_proj/up_proj must stack here.
                mapped = name.replace(weight_name, param_name)
                if mapped not in params_dict:
                    continue
                param = params_dict[mapped]
                param.weight_loader(param, loaded_weight, shard_id)
                break
            else:
                if moe_loader.matches(name):
                    moe_loader.load(name, loaded_weight)
                    continue

                if fuse_qkv_a_proj and ".g_proj" in name:
                    # MLA output gate (KDA g_proj stacked into qkvgb above):
                    # the per-rank shard sits after [q_a | kv_a+rope] in the
                    # widened fused a-projection.
                    mapped = name.replace("g_proj", "fused_qkv_a_proj_with_mqa")
                    param = params_dict.get(mapped)
                    if param is not None:
                        gate_offset = (
                            config.q_lora_rank
                            + config.kv_lora_rank
                            + config.qk_rope_head_dim
                        )
                        # The checkpoint gate is globally head-sharded; load
                        # this attention rank's rows into the fused tail.
                        gate_rows = loaded_weight.shape[0] // self.mapping.attn.tp_size
                        gate_start = self.mapping.attn.tp_rank * gate_rows
                        gate_shard = loaded_weight[gate_start : gate_start + gate_rows]
                        param.weight_loader(param, gate_shard, begin_size=gate_offset)
                        continue

                if fuse_qkv_a_proj and (
                    "q_a_proj" in name or "kv_a_proj_with_mqa" in name
                ):
                    # Single targeted replace: chaining ``.replace`` corrupts the
                    # q_a case because ``fused_qkv_a_proj_with_mqa`` (the q_a
                    # result) itself contains ``kv_a_proj_with_mqa`` as a
                    # substring, so a second replace would mangle it.
                    if "q_a_proj" in name:
                        begin_size = 0
                        mapped = name.replace("q_a_proj", "fused_qkv_a_proj_with_mqa")
                    else:
                        begin_size = config.q_lora_rank
                        mapped = name.replace(
                            "kv_a_proj_with_mqa", "fused_qkv_a_proj_with_mqa"
                        )
                    param = params_dict.get(mapped)
                    if param is None:
                        continue
                    param.weight_loader(param, loaded_weight, begin_size=begin_size)
                    continue

                param = params_dict.get(name)
                if param is None:
                    if strict_indexer and ".indexer." in name:
                        unconsumed_indexer.append(name)
                    continue
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
                if strict_indexer and ".indexer." in name:
                    loaded_indexer.add(name)

        if strict_indexer:
            _check_indexer_load(
                unconsumed=unconsumed_indexer,
                loaded=loaded_indexer,
                expected={
                    param_name
                    for param_name in params_dict
                    if ".self_attn.indexer." in param_name
                },
            )
        if fp8_fused_pending:
            raise RuntimeError(
                "FP8 fused_qkv_a layers missing segments at end of checkpoint "
                f"stream: { {k: sorted(v) for k, v in fp8_fused_pending.items()} }"
            )
        self.post_load_weights()
        # Return the loader's transient allocator blocks (block-dequant
        # intermediates for the dequant-routed weights, fused-assembly
        # segment buffers) to the device before the KV pool sizes itself
        # from free memory; otherwise the reserved-but-free slack shrinks
        # the pool by up to ~1 GiB per rank.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def post_load_weights(self) -> None:
        """Prepare the absorbed MLA weights (``w_kc``/``w_vc``) per MLA layer.

        With FP8_PB_WO checkpoints ``kv_b_proj.weight`` stays FP8 for the
        w8a8 prefill GEMM; the absorbed ``w_kc``/``w_vc`` copies follow the
        DeepSeek R1 precedent and block-dequantize to the activation dtype
        (``absorb_mla_kv_b_proj``). bf16 checkpoints (e.g.
        moonshotai/Kimi-K3, whose MXFP4 config ignores ``self_attn.*``) skip
        the dequant. KDA layers have no ``kv_b_proj`` (not
        ``KimiLinearMLAAttention``) and are skipped.
        """
        for layer in self.model.layers:
            self_attn = getattr(layer, "self_attn", None)
            if self_attn is None:
                continue  # PPMissingLayer: another pipeline stage owns it
            if isinstance(self_attn, KimiLinearMLAAttention):
                absorb_mla_kv_b_proj(self_attn)
            elif isinstance(self_attn, KimiLinearKDA):
                self_attn.fuse_conv_weights()
                merged = self_attn.qkvgb_proj
                if self_attn.qkv_parallel is not None:
                    merged.verify_load_complete()
                    # The ordinary DP Linear quant method owns GEMM preparation.
                    continue
                if merged.fp8_channel_quant:
                    merged.verify_fp8_load_complete()
                elif getattr(merged, "fp8_block_quant", False):
                    merged.verify_fp8_load_complete()

        for layer in self.model.layers:
            if not hasattr(layer, "self_attention_res_norm"):
                continue  # PPMissingLayer
            layer.fold_attn_res_weights()

        for layer in self.model.layers:
            if getattr(layer, "is_moe_layer", False):
                layer.block_sparse_moe.pack_input_projection_weights()


# ===----------------------------------------------------------------------=== #
# Registered multimodal wrapper
# ===----------------------------------------------------------------------=== #


class KimiK3ForConditionalGeneration(nn.Module):
    """Kimi-K3 top-level model (registered architecture).

    Construction mirrors ``KimiK25ForConditionalGeneration``: a vision path plus
    a text ``language_model``. The text path is ``KimiLinearForCausalLM``.
    """

    # The attention-DP MoE layers size their slots from the expert placement
    # and route through it; ``_check_k3_expert_placement`` refuses it elsewhere.
    supports_expert_placement: ClassVar[bool] = True

    def __init__(
        self,
        config: KimiK3Config,
        mapping: Mapping,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        is_multimodal_active: bool = True,
        mm_attention_backend: str | None = None,
        **kwargs,
    ) -> None:
        super().__init__()
        self.config = config
        self.mapping = mapping
        self.quant_config = quant_config
        self.is_multimodal_active = is_multimodal_active

        # EPD encode workers own only the vision tower.
        self.language_model = None
        if not getattr(config, "encoder_only", False):
            self.language_model = KimiLinearForCausalLM(
                config.text_config,
                mapping=mapping,
                quant_config=quant_config,
            )

        # Multimodal path. ``image_encoder`` may later be replaced by
        # ModelExecutor with the encoder CUDA-graph wrapper.
        if is_multimodal_active:
            self.vision = KimiK3Vision(
                config.vision_config,
                mapping=mapping,
                quant_config=quant_config,
                mm_attention_backend=mm_attention_backend,
            )
            # Normal serving follows the text embedding dtype. Encoder-only
            # construction uses ModelLoader's configured default dtype.
            # Non-first pipeline stages own no embedding (and never run the
            # vision encoder on live inputs); keep the loader dtype there.
            if (
                self.language_model is not None
                and self.language_model.model.embed_tokens is not None
            ):
                target_dtype = self.get_input_embeddings().weight.dtype
                self.vision = self.vision.to(dtype=target_dtype)
            self.vision_embedder = VisionEmbedder(encoder_mapping=mapping.vision)
            self.image_encoder = self.vision.embed_media
        else:
            self.vision = None
            self.vision_embedder = None
            self.image_encoder = None

    def get_input_embeddings(self) -> nn.Module:
        if self.language_model is None:
            raise AttributeError(
                "Kimi-K3 encoder-only mode does not expose text embeddings."
            )
        return self.language_model.model.get_input_embeddings()

    def post_quant_warmup(self) -> None:
        if self.language_model is not None:
            self.language_model.post_quant_warmup()

    def close_peer_weights(self) -> None:
        if self.language_model is not None:
            self.language_model.close_peer_weights()

    def peer_weights_controller(self) -> MoEPeerWeights | None:
        if self.language_model is None:
            return None
        return self.language_model.peer_weights_controller()

    def dense_weight_layers(
        self,
    ) -> list[tuple[int, nn.Module, tuple[torch.Tensor, ...]]]:
        if self.language_model is None:
            raise ValueError("Dense peer weights require a language model")
        return self.language_model.dense_weight_layers()

    def prepare_communication_runtime(self, max_num_tokens: int) -> bool:
        if self.language_model is None:
            return False
        return self.language_model.prepare_communication_runtime(max_num_tokens)

    def get_embed_and_head(self):
        return self.language_model.get_embed_and_head()

    def set_dflash_layers_to_capture(self, layer_ids: list[int]) -> None:
        if self.language_model is None:
            raise AttributeError(
                "Kimi-K3 encoder-only mode cannot capture target hidden states."
            )
        self.language_model.set_dflash_layers_to_capture(layer_ids)

    def stores_capture_taps(self, ctx: ForwardContext) -> bool:
        """Whether the language model's forward stores the draft's taps itself."""
        if self.language_model is None:
            raise AttributeError(
                "Kimi-K3 encoder-only mode cannot capture target hidden states."
            )
        return self.language_model.stores_capture_taps(ctx)

    def set_target_context_capture(
        self, layer_ids: list[int], stream: str, hidden_size: int
    ) -> None:
        """Forward the pipeline context capture contract to the language model."""
        if self.language_model is None:
            raise AttributeError("Encoder-only Kimi-K3 cannot produce draft context")
        self.language_model.set_target_context_capture(layer_ids, stream, hidden_size)

    def set_dflash_aux_hidden_stream(self, stream: str) -> None:
        if self.language_model is None:
            raise AttributeError(
                "Kimi-K3 encoder-only mode cannot capture target hidden states."
            )
        self.language_model.set_dflash_aux_hidden_stream(stream)

    def set_eagle3_layers_to_capture(self, layer_ids: list[int] | None = None) -> None:
        if self.language_model is None:
            raise AttributeError(
                "Kimi-K3 encoder-only mode does not support EAGLE3 speculative decoding."
            )
        self.language_model.set_eagle3_layers_to_capture(layer_ids)

    @property
    def logits_processor(self):
        # The runtime reads ``model.logits_processor`` on the top-level model
        # (model_executor.py) to build its sampling topology; delegate to the
        # text backbone, which owns it (BaseCausalLM).
        if self.language_model is None:
            raise AttributeError(
                "Kimi-K3 encoder-only mode does not expose a logits processor."
            )
        return self.language_model.logits_processor

    @property
    def lm_head(self):
        if self.language_model is None:
            raise AttributeError(
                "Kimi-K3 encoder-only mode does not expose an LM head."
            )
        return self.language_model.lm_head

    @property
    def model(self):
        """Expose the text backbone under the ``model`` attribute other
        registered architectures use (the PP executor resolves the stage wire
        spec via ``model.pp_stage_state_spec``)."""
        if self.language_model is None:
            raise AttributeError(
                "Kimi-K3 encoder-only mode does not expose a text backbone."
            )
        return self.language_model.model

    @property
    def vision_tower(self):
        """Expose the shared MoonViT attribute expected by EPD prefill."""
        return self.vision.vision_tower if self.vision is not None else None

    def get_multimodal_encoder_specs(self) -> dict[Modality, EncoderSpec]:
        if self.vision is None or self.image_encoder is None:
            return {}
        return {
            Modality.IMAGE: EncoderSpec(
                self.image_encoder,
                make_warmup_items=self.vision.make_image_warmup_items,
            )
        }

    def make_encoder_cudagraph_wrapper(
        self, mapping: Mapping
    ) -> EncoderForwardStepRunner:
        return self.vision.make_encoder_cudagraph_wrapper(mapping)

    def make_encoder_cudagraph_wrappers(self, mapping: Mapping) -> dict:
        if self.vision is None:
            return {}
        return {"image_encoder": self.make_encoder_cudagraph_wrapper(mapping)}

    @torch.no_grad()
    def multimodal_input_embeds(
        self,
        input_ids: torch.Tensor,
        ctx: "ForwardContext",
        multimodal_context,
    ) -> torch.Tensor | None:
        if (
            multimodal_context is None
            or self.vision_embedder is None
            or not multimodal_context.has_extend_inputs()
            or ctx.forward_mode.is_decode_or_idle()
            # Non-first pipeline stages receive the residual stream from
            # upstream; they own no embedding to splice vision embeds into.
            or not self.mapping.is_first_pp_rank
        ):
            return None
        input_embeds, model_kwargs = self.vision_embedder.apply(
            input_ids=input_ids,
            text_embedding=self.get_input_embeddings(),
            ctx=multimodal_context,
            encoders=self.get_multimodal_encoder_specs(),
            multimodal_model=self,
        )
        assert not model_kwargs, "Kimi-K3 multimodal path must stay embeds-only"
        return input_embeds

    @torch.no_grad()
    def forward(
        self,
        ctx: "ForwardContext",
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        if self.language_model is None:
            raise RuntimeError(
                "Kimi-K3 encoder-only mode cannot execute language-model forward."
            )
        multimodal_context = kwargs.pop("multimodal_context", None)
        input_embeds = self.multimodal_input_embeds(input_ids, ctx, multimodal_context)
        if input_embeds is not None:
            kwargs["input_embeds"] = input_embeds
        return self.language_model.forward(
            ctx,
            input_ids,
            positions,
            **kwargs,
        )

    def post_load_weights(self) -> None:
        """Prepare text-model derived weights for loaders that skip checkpoints."""
        if self.language_model is not None:
            self.language_model.post_load_weights()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        """Route checkpoint weights by top-level prefix.

        The checkpoint stores ``language_model.*`` for the text model (whose
        params are named ``model.*`` / ``lm_head.*``) and
        ``vision_tower.*`` / ``mm_projector.*`` for the multimodal path.

        Routing stays streaming: K3's text checkpoint is too large to retain
        every yielded tensor in a temporary list. Vision tensors are loaded as
        the language loader advances the source iterator.
        """
        loaded_vision_weights = 0
        dropped_vision_weights = 0
        vision_params = (
            dict(self.vision.named_parameters(remove_duplicate=False))
            if self.vision is not None
            else None
        )

        def language_weights():
            nonlocal loaded_vision_weights, dropped_vision_weights
            for name, weight in weights:
                if name.startswith("vision_tower.") or name.startswith("mm_projector."):
                    if self.vision is None:
                        dropped_vision_weights += 1
                    else:
                        assert vision_params is not None
                        self.vision.load_weight(name, weight, vision_params)
                        loaded_vision_weights += 1
                    continue
                if name.startswith("language_model."):
                    name = name[len("language_model.") :]
                yield name, weight

        if self.language_model is not None:
            self.language_model.load_weights(language_weights())
        else:
            # Exhaust the stream so interleaved vision weights are still routed.
            for _ in language_weights():
                pass
        if dropped_vision_weights:
            logger.warning(
                f"Dropping {dropped_vision_weights:d} vision weights: multimodal path "
                "is inactive.",
            )
        logger.debug(f"Loaded {loaded_vision_weights:d} Kimi-K3 vision tensors.")

    @classmethod
    def get_model_config_for_expert_location(
        cls, config: KimiK3Config
    ) -> ModelConfigForExpertLocation:
        # One placement row per decoder layer: the layer id indexes it.
        text_config = config.text_config
        return ModelConfigForExpertLocation(
            num_layers=text_config.num_hidden_layers,
            num_logical_experts=text_config.num_experts,
            num_groups=None,
        )

    @classmethod
    def get_routed_expert_shape(cls, config: KimiK3Config) -> RoutedExpertShape:
        """Kimi K3's routed-expert shape. Its latent MoE runs the routed experts
        at ``routed_expert_hidden_size`` when set, else at ``hidden_size``."""
        text_config = config.text_config
        return RoutedExpertShape(
            num_experts=text_config.num_experts,
            top_k=text_config.num_experts_per_token,
            hidden_size=(
                text_config.routed_expert_hidden_size
                if text_config.routed_expert_hidden_size is not None
                else text_config.hidden_size
            ),
            intermediate_size=text_config.moe_intermediate_size,
        )


EntryClass = [KimiK3ForConditionalGeneration]
