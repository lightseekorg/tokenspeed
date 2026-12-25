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

"""Inference for the Muse Glimmer language model and its image and video encoder.

A dense decoder that mixes sliding-window layers with rotary embeddings and
full-attention layers without position embeddings. Attention outputs pass a
sigmoid gate, and every sublayer is normalized both before and after it runs.
The vision tower and its adapter have Muse Spark's architecture.
"""

from __future__ import annotations

from collections.abc import Iterable
from functools import partial

import torch

# Imported directly: the in-place gate has one portable Triton implementation
# and no registry entry to select.
from tokenspeed_kernel.ops.activation.triton import sigmoid_mul
from tokenspeed_kernel.ops.attention.prologue import HeadNorm
from tokenspeed_kernel.ops.gemm import mm
from tokenspeed_kernel.ops.layernorm import weightless_rmsnorm
from torch import nn

from tokenspeed.runtime.configs.muse_glimmer_config import MuseGlimmerConfig
from tokenspeed.runtime.distributed.comm_manager import CommManager
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.layers.layernorm import GemmaRMSNorm
from tokenspeed.runtime.layers.linear import (
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from tokenspeed.runtime.layers.logits_processor import LogitsProcessor
from tokenspeed.runtime.layers.mlp import GatedMLP, gated_activation
from tokenspeed.runtime.layers.paged_attention import (
    PagedAttention,
    hf_sliding_window_to_window_left,
)
from tokenspeed.runtime.layers.quantization.base_config import QuantizationConfig
from tokenspeed.runtime.layers.rotary_embedding import get_rope
from tokenspeed.runtime.layers.vocab_parallel_embedding import VocabParallelEmbedding
from tokenspeed.runtime.model_loader.weight_utils import default_weight_loader
from tokenspeed.runtime.models.base import (
    BaseCausalLM,
    BaseDecoderLayer,
    BaseTransformerModel,
)
from tokenspeed.runtime.models.base.decoder_layer import capture_layer_input
from tokenspeed.runtime.models.muse_spark_vision import MuseSparkVisionTower
from tokenspeed.runtime.models.utils import validate_attention_partition
from tokenspeed.runtime.multimodal.embedder import EncoderSpec, MultimodalEmbedder
from tokenspeed.runtime.multimodal.inputs import (
    Modality,
    MultimodalDataItem,
    MultimodalForwardContext,
)
from tokenspeed.runtime.utils import add_prefix


class MuseGlimmerAttention(nn.Module):
    """Grouped-query attention with weightless QK norm and a sigmoid output gate.

    Attributes:
        qkv_proj: Fused query, key, value and output-gate projection. With more
            tensor-parallel ranks than KV heads, several ranks hold the same head.
        attn: Paged attention. Sliding layers rotate queries and keys; full
            layers carry no position embedding.
        o_proj: Output projection, reduced by the layer's communication manager.
    """

    def __init__(
        self,
        config: MuseGlimmerConfig,
        mapping: Mapping,
        layer_id: int,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        super().__init__()
        tp = mapping.attn
        heads, kv_heads = config.num_attention_heads, config.num_key_value_heads
        head_dim = config.head_dim
        validate_attention_partition(heads, kv_heads, tp.tp_size)
        parallel = dict(
            bias=False,
            quant_config=quant_config,
            tp_rank=tp.tp_rank,
            tp_size=tp.tp_size,
            tp_group=tp.tp_group,
        )
        q_width, kv_width = heads * head_dim, max(kv_heads, tp.tp_size) * head_dim
        self.q_size = q_width // tp.tp_size
        self.kv_size = kv_width // tp.tp_size
        # The gate reads the same rows as Q, K and V, so one GEMM projects all four.
        self.qkv_proj = MergedColumnParallelLinear(
            config.hidden_size,
            [q_width, kv_width, kv_width, q_width],
            prefix=add_prefix("qkv_proj", prefix),
            **parallel,
        )
        self.o_proj = RowParallelLinear(
            q_width,
            config.hidden_size,
            reduce_results=False,
            prefix=add_prefix("o_proj", prefix),
            **parallel,
        )
        # The QK norm has no learned weight; its query multiplier is a constant.
        q_scale = torch.full((head_dim,), config.qk_scale_factor, dtype=torch.float32)
        self.register_buffer("q_norm_weight", q_scale, persistent=False)
        self.register_buffer(
            "k_norm_weight", torch.ones_like(q_scale), persistent=False
        )
        is_sliding = config.is_sliding(layer_id)
        self.attn = PagedAttention(
            heads // tp.tp_size,
            head_dim,
            head_dim**-0.5,
            num_kv_heads=self.kv_size // head_dim,
            layer_id=layer_id,
            sliding_window_size=(
                hf_sliding_window_to_window_left(config.sliding_window)
                if is_sliding
                else -1
            ),
            rotary_emb=(
                get_rope(
                    head_dim,
                    rotary_dim=head_dim,
                    max_position=config.max_position_embeddings,
                    base=config.rope_theta,
                    is_neox_style=True,
                    dtype=torch.float32,
                )
                if is_sliding
                else None
            ),
            qk_norm=HeadNorm(
                self.q_norm_weight,
                self.k_norm_weight,
                0.0,
                config.rms_norm_eps,
                round_before_rope=True,
                batch_invariant=False,
            ),
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        ctx: ForwardContext,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v, gate = qkv.split(
            (self.q_size, self.kv_size, self.kv_size, self.q_size), dim=-1
        )
        attended = self.attn(q, k, v, positions, ctx).reshape(-1, self.q_size)
        output, _ = self.o_proj(sigmoid_mul(attended, gate))
        return output


class MuseGlimmerCommManager(CommManager):
    """Sums a sublayer's output over the ranks before its output norm reads it."""

    def use_all_reduce_norm_fusion(self, is_moe: bool) -> bool:
        # The fused kernels sum inside the next sublayer's opening norm. The
        # output norm runs earlier and needs the complete sum.
        return False


class MuseGlimmerDecoderLayer(BaseDecoderLayer[MuseGlimmerConfig]):
    """Attention and a gated MLP, each normalized before and after it runs.

    The base class names its norms by position, the checkpoint by sublayer:

    ==============================  ==============================
    Module                          Checkpoint
    ==============================  ==============================
    ``input_layernorm``             ``input_layernorm``
    ``attn_output_layernorm``       ``post_attention_layernorm``
    ``post_attention_layernorm``    ``pre_feedforward_layernorm``
    ``mlp_output_layernorm``        ``post_feedforward_layernorm``
    ==============================  ==============================
    """

    def __init__(
        self,
        config: MuseGlimmerConfig,
        layer_id: int,
        mapping: Mapping,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__(config, layer_id, mapping, quant_config, prefix)
        self.comm_manager = MuseGlimmerCommManager(
            mapping=mapping,
            layer_id=layer_id,
            is_moe=False,
            prev_is_moe=False,
            dense_batch_invariant=self.dense_batch_invariant,
            input_layernorm=self.input_layernorm,
            post_attn_layernorm=self.post_attention_layernorm,
            query_sharded=False,
        )
        self.attn_output_layernorm = GemmaRMSNorm(
            config.hidden_size, eps=config.post_norm_eps
        )
        self.mlp_output_layernorm = GemmaRMSNorm(
            config.hidden_size, eps=config.post_norm_eps
        )

    def resolve_norm(self) -> nn.Module:
        # Checkpoint norm weights are centered on zero and scale by 1 + weight.
        return GemmaRMSNorm(self.config.hidden_size, eps=self.config.rms_norm_eps)

    def resolve_attn(self, prefix: str) -> nn.Module:
        return MuseGlimmerAttention(
            self.config,
            self.mapping,
            self.layer_id,
            self.quant_config,
            add_prefix("self_attn", prefix),
        )

    def resolve_mlp(self, prefix: str) -> nn.Module:
        return GatedMLP.tensor_parallel(
            hidden_size=self.config.hidden_size,
            intermediate_size=self.config.intermediate_size,
            activation=gated_activation(self.config.hidden_act, swiglu_limit=None),
            tp_rank=self.mapping.dense.tp_rank,
            tp_size=self.mapping.dense.tp_size,
            tp_group=self.mapping.dense.tp_group,
            reduce_results=False,
            fusions=(),
            quant_config=self.quant_config,
            prefix=add_prefix("mlp", prefix),
        )

    def forward_attn(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        ctx: ForwardContext,
        residual: torch.Tensor | None,
        aux_hidden_states: list | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        comm = self.comm_manager
        hidden_states, residual = comm.input_reduce_norm(
            hidden_states, residual, ctx=None
        )
        capture_layer_input(comm, residual, ctx, aux_hidden_states)
        hidden_states = comm.pre_attn_comm(hidden_states, ctx)
        hidden_states = self.self_attn(positions, hidden_states, ctx)
        # The output norm reads the reduced sum, so it runs after the communication.
        hidden_states, residual = comm.post_attn_comm(hidden_states, residual, ctx)
        return self.post_attention_layernorm(
            self.attn_output_layernorm(hidden_states), residual
        )

    def forward_mlp(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor,
        ctx: ForwardContext,
        num_global_tokens: int,
        max_num_tokens_per_gpu: int,
    ) -> torch.Tensor:
        comm = self.comm_manager
        hidden_states = self.mlp(comm.pre_mlp_comm(hidden_states, ctx))
        hidden_states, _ = comm.post_mlp_comm(hidden_states, residual, ctx)
        # The next layer's opening norm, or the final norm, adds the residual.
        return self.mlp_output_layernorm(hidden_states)


class MuseGlimmerModel(BaseTransformerModel):
    """Muse Glimmer decoder over normalized token embeddings."""

    layer_cls = MuseGlimmerDecoderLayer

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        ctx: ForwardContext,
        input_embeds: torch.Tensor | None = None,
        input_deepstack_embeds: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor] | None]:
        # The prefill graph looks embeddings up outside the model and passes them
        # in, and encoder outputs arrive that way too. One norm serves tokens,
        # images and videos, so it applies to every source here.
        if input_embeds is None:
            input_embeds = self.embed_tokens(input_ids)
        return super().forward(
            input_ids,
            positions,
            ctx,
            input_embeds=weightless_rmsnorm(
                input_embeds, self.config.rms_norm_eps, input_embeds.dtype
            ),
            input_deepstack_embeds=input_deepstack_embeds,
        )


# Decoder-layer parameters whose checkpoint tensors have other names. Several
# tensors fill one fused parameter in the order listed.
_LAYER_CHECKPOINT_TENSORS = {
    "self_attn.qkv_proj.weight": (
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.gate_proj.weight",
    ),
    "mlp.gate_up_proj.weight": ("mlp.gate_proj.weight", "mlp.up_proj.weight"),
    "attn_output_layernorm.weight": ("post_attention_layernorm.weight",),
    "post_attention_layernorm.weight": ("pre_feedforward_layernorm.weight",),
    "mlp_output_layernorm.weight": ("post_feedforward_layernorm.weight",),
}
_VISION_PREFIX = "model.vision_"


def checkpoint_tensors(parameter: str) -> tuple[str, ...]:
    """The checkpoint tensors that fill ``parameter``, in fused order.

    Args:
        parameter: A parameter name of ``MuseGlimmerForConditionalGeneration``.
    """
    if parameter.startswith("vision_"):
        name = parameter.replace("vision_tower.adapter.", "vision_adapter.")
        if ".qkv_proj." not in name:
            return (f"model.{name}",)
        return tuple(
            f"model.{name.replace('.qkv_proj.', f'.{part}_proj.')}" for part in "qkv"
        )
    if not parameter.startswith("model."):
        return (parameter,)
    name = parameter.removeprefix("model.")
    if not name.startswith("layers."):
        return (f"model.language_model.{name}",)
    _, layer_id, leaf = name.split(".", 2)
    return tuple(
        f"model.language_model.layers.{layer_id}.{tensor}"
        for tensor in _LAYER_CHECKPOINT_TENSORS.get(leaf, (leaf,))
    )


class MuseGlimmerLogitsProcessor(LogitsProcessor):
    """Project hidden states with the BF16 vocabulary head into FP32 logits.

    The soft cap squeezes the leading logits into 16 to 20, where BF16 values
    are 0.125 apart: rounding there often ties the best two tokens.
    """

    def _project_logits(
        self,
        hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        embedding_bias: torch.Tensor | None,
    ) -> torch.Tensor:
        return mm(
            hidden_states, lm_head.weight, bias=embedding_bias, out_dtype=torch.float32
        )

    def sampled_shard_dtype(self, lm_head: VocabParallelEmbedding) -> torch.dtype:
        return torch.float32


class MuseGlimmerForConditionalGeneration(BaseCausalLM):
    """Serve a Muse Glimmer checkpoint under tensor and data parallelism.

    Attributes:
        vision_tower: Image and video encoder with its adapter, or None with
            ``--language-model-only``.
        vision_projection: Maps the adapter's rows to the decoder's width.
        multimodal_embedder: Places encoder rows at their prompt placeholders.
    """

    model_cls = MuseGlimmerModel
    logits_processor_cls = MuseGlimmerLogitsProcessor

    def __init__(
        self,
        config: MuseGlimmerConfig,
        mapping: Mapping,
        quant_config: QuantizationConfig | None,
        is_multimodal_active: bool,
        mm_attention_backend: str | None,
    ) -> None:
        if mapping.pp_size != 1 or mapping.attn.has_kvp or mapping.attn.has_head_tp:
            raise ValueError(
                "Muse Glimmer supports tensor and data parallelism, not pipeline "
                "or context parallelism"
            )
        if quant_config is not None:
            raise ValueError(
                "Muse Glimmer serves unquantized checkpoints, got quantization "
                f"{quant_config.get_name()!r}"
            )
        if torch.get_default_dtype() != torch.bfloat16:
            raise ValueError("Muse Glimmer requires --dtype bfloat16")
        if getattr(config, "encoder_only", False):
            raise ValueError("Muse Glimmer has no encoder-only role")
        super().__init__(config=config, mapping=mapping, quant_config=quant_config)
        self.is_multimodal_active = is_multimodal_active
        self.vision_tower: MuseSparkVisionTower | None = None
        self.vision_projection: RowParallelLinear | None = None
        self.multimodal_embedder: MultimodalEmbedder | None = None
        if not is_multimodal_active:
            return
        vision = mapping.vision
        self.vision_tower = MuseSparkVisionTower(
            raw_config=config.vision_config,
            out_hidden_size=config.out_hidden_size,
            projector_hidden_size=config.projector_hidden_size,
            mapping=mapping,
            prefix="vision_tower",
            mm_attention_backend=mm_attention_backend,
        )
        self.vision_projection = RowParallelLinear(
            config.projector_hidden_size,
            config.hidden_size,
            bias=False,
            input_is_parallel=False,
            prefix="vision_projection",
            tp_rank=vision.tp_rank,
            tp_size=vision.tp_size,
            tp_group=vision.tp_group,
        )
        self.multimodal_embedder = MultimodalEmbedder(encoder_mapping=vision)

    def encode_vision(self, items: list[MultimodalDataItem]) -> torch.Tensor:
        """Encode images or videos into rows for the decoder's embedding norm."""
        rows, _ = self.vision_projection(self.vision_tower(items))
        return rows

    def get_multimodal_encoder_specs(self) -> dict[Modality, EncoderSpec]:
        if self.vision_tower is None:
            return {}
        return {
            modality: EncoderSpec(
                fn=self.encode_vision,
                make_warmup_items=partial(
                    self.vision_tower.make_warmup_items, modality
                ),
            )
            for modality in (Modality.IMAGE, Modality.VIDEO)
        }

    @torch.no_grad()
    def multimodal_input_embeds(
        self,
        input_ids: torch.Tensor,
        ctx: ForwardContext,
        multimodal_context: MultimodalForwardContext | None,
    ) -> torch.Tensor | None:
        """Token embeddings with encoder rows at their placeholders.

        Returns:
            The rows before the embedding norm, or None for a forward without
            images or videos.
        """
        if (
            multimodal_context is None
            or not multimodal_context.has_extend_inputs()
            or ctx.forward_mode.is_decode_or_idle()
        ):
            return None
        if self.multimodal_embedder is None:
            raise RuntimeError(
                "Muse Glimmer received an image or video while its encoder is disabled"
            )
        # No encoder returns deepstack features, so there are no model kwargs.
        input_embeds, _ = self.multimodal_embedder.apply(
            input_ids=input_ids,
            text_embedding=self.model.embed_tokens,
            ctx=multimodal_context,
            encoders=self.get_multimodal_encoder_specs(),
            multimodal_model=self,
        )
        return input_embeds

    def forward(
        self,
        ctx: ForwardContext,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        input_embeds = self.multimodal_input_embeds(
            input_ids, ctx, kwargs.pop("multimodal_context", None)
        )
        if input_embeds is not None:
            kwargs["input_embeds"] = input_embeds
        return super().forward(ctx, input_ids, positions, **kwargs)

    def resolve_logits_processor(self, config: MuseGlimmerConfig) -> LogitsProcessor:
        attn, lm_head = self.mapping.attn, self.mapping.lm_head
        # The processor reads the soft cap from config.final_logit_softcapping.
        return self.logits_processor_cls(
            config,
            skip_all_gather=attn.has_dp,
            logit_scale=config.output_multiplier,
            tp_rank=lm_head.tp_rank,
            tp_size=lm_head.tp_size,
            tp_group=lm_head.tp_group,
            dp_lm_head_tp=attn.has_dp and lm_head.has_tp,
            attn_tp_size=attn.tp_size,
        )

    def get_input_embeddings(self) -> nn.Module:
        """The token embedding before the model's embedding norm."""
        return self.model.embed_tokens

    def _share_kv_heads(self, tensor: torch.Tensor) -> torch.Tensor:
        """Repeat each KV head for the tensor-parallel ranks that share it."""
        heads, ranks = self.config.num_key_value_heads, self.mapping.attn.tp_size
        if ranks <= heads:
            return tensor
        return (
            tensor.unflatten(0, (heads, -1))
            .repeat_interleave(ranks // heads, dim=0)
            .flatten(0, 1)
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load checkpoint tensors, skipping the encoder's when it is disabled.

        Args:
            weights: Tensors by checkpoint name. Outside a weight-update
                session they must fill every parameter completely.

        Returns:
            The names of the parameters that received data.
        """
        parameters = dict(self.named_parameters())
        # Checkpoint tensor -> parameter and shard of a fused parameter. The
        # encoder's QKV projection names its shards, the decoder's numbers them.
        targets: dict[str, tuple[str, int | str | None]] = {}
        for parameter in parameters:
            tensors = checkpoint_tensors(parameter)
            shards = "qkv" if parameter.startswith("vision_") else range(len(tensors))
            for tensor, shard in zip(tensors, shards):
                targets[tensor] = (parameter, shard if len(tensors) > 1 else None)
        loaded: set[str] = set()
        missing = set(targets)
        for name, tensor in weights:
            if self.vision_tower is None and name.startswith(_VISION_PREFIX):
                continue
            if name not in targets:
                raise ValueError(f"Unexpected Muse Glimmer checkpoint tensor {name!r}")
            parameter, shard = targets[name]
            if parameter.startswith("model.") and name.endswith(
                (".k_proj.weight", ".v_proj.weight")
            ):
                tensor = self._share_kv_heads(tensor)
            param = parameters[parameter]
            loader = getattr(param, "weight_loader", default_weight_loader)
            if shard is None:
                loader(param, tensor)
            else:
                loader(param, tensor, shard)
            loaded.add(parameter)
            missing.discard(name)
        # A live update may send its tensors over several calls.
        if missing and not self._weight_update_active:
            raise ValueError(
                f"Missing Muse Glimmer checkpoint tensors: {sorted(missing)}"
            )
        self.post_load_weights()
        return loaded


EntryClass = MuseGlimmerForConditionalGeneration
