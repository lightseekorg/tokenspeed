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

"""Inference for Amazon Ergo BF16 and MXFP4 checkpoints."""

from collections.abc import Iterable

import torch
import torch.nn.functional as F
from tokenspeed_kernel.ops.attention.prologue import HeadNorm
from tokenspeed_kernel.ops.gemm import mm
from torch import nn

from tokenspeed.runtime.configs.ergo_config import ErgoConfig
from tokenspeed.runtime.distributed.comm_ops import (
    acquire_all_reduce_outputs,
    all_reduce,
    can_acquire_all_reduce_outputs,
)
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from tokenspeed.runtime.layers.logits_processor import LogitsProcessor
from tokenspeed.runtime.layers.paged_attention import (
    PagedAttention,
    hf_sliding_window_to_window_left,
)
from tokenspeed.runtime.layers.quantization.mxfp4 import Mxfp4Config
from tokenspeed.runtime.layers.rotary_embedding import RotaryEmbedding
from tokenspeed.runtime.layers.vocab_parallel_embedding import VocabParallelEmbedding
from tokenspeed.runtime.model_loader.weight_utils import default_weight_loader
from tokenspeed.runtime.models.base import BaseCausalLM
from tokenspeed.runtime.models.base.transformer_model import notify_target_capture
from tokenspeed.runtime.models.ergo_moe import ErgoRoutedExperts
from tokenspeed.runtime.models.utils import validate_attention_partition
from tokenspeed.runtime.utils import add_prefix
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.server_args import spec_rope_positions


class ErgoRMSNorm(nn.Module):
    """Normalize the final dimension and apply its learned gain in FP32.

    Attributes:
        weight: FP32 gain per channel.
        eps: Term added to the mean square before taking its reciprocal root.
    """

    def __init__(self, size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size, dtype=torch.float32))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x.float(), self.weight.shape, self.weight, self.eps)


class ErgoResidualGate(nn.Module):
    """Mix a normalized branch and FP32 residual with a gate per channel.

    Attributes:
        scale: Learned logits. Their sigmoid weights the branch, and the
            complementary coefficient ``sqrt(1 - sigmoid(scale)**2)`` weights
            the incoming residual.
    """

    def __init__(self, hidden_size: int):
        super().__init__()
        self.scale = nn.Parameter(torch.empty(hidden_size, dtype=torch.float32))

    def forward(self, branch: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        gate = self.scale.sigmoid()
        # Stable sqrt(1 - gate**2) when sigmoid rounds to one.
        carry = (1 + gate).sqrt() * (-0.5 * F.softplus(self.scale)).exp()
        return gate * branch + carry * residual


class ErgoRotaryEmbedding(RotaryEmbedding):
    """Build interleaved RoPE from FP32 frequencies using FP64 position angles.

    Attributes:
        cos_sin_cache: FP32 cosine and sine table shared by the sliding layers.
    """

    def _compute_cos_sin_cache(self) -> torch.Tensor:
        # At one million positions the FP32 angle loses phase. The checkpoint
        # defines its frequencies in FP32, then forms angles and trig in FP64.
        inv_freq = self._compute_inv_freq(self.base).double()
        positions = torch.arange(
            self.max_position_embeddings, dtype=torch.float64, device=inv_freq.device
        )
        angles = torch.outer(positions, inv_freq)
        return torch.cat((angles.cos().float(), angles.sin().float()), dim=-1)


class ErgoAttention(nn.Module):
    """Apply grouped-query attention with head-wise Q/K normalization.

    Normalized heads round to BF16 before rotation. This fixes the reduction
    order for each head even when the prologue changes its tile size.

    Attributes:
        wqkv: Tensor-parallel fused query, key and value projection.
        q_size, kv_size: Widths of the local query and each local KV projection.
        q_norm, k_norm: Per-head gains applied before any rotary embedding.
        attn: Paged attention with interleaved RoPE for sliding layers or
            full-history attention without position embeddings for global layers.
        wo: Output projection reduced across the attention TP group.
    """

    def __init__(
        self,
        config: ErgoConfig,
        mapping: Mapping,
        layer_id: int,
        prefix: str,
        rotary: RotaryEmbedding | None,
    ):
        super().__init__()
        tp = mapping.attn
        heads, kv_heads, dim = (
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
        )
        validate_attention_partition(heads, kv_heads, tp.tp_size)
        parallel = dict(
            tp_rank=tp.tp_rank, tp_size=tp.tp_size, tp_group=tp.tp_group, bias=False
        )
        self.wqkv = QKVParallelLinear(
            config.hidden_size,
            dim,
            heads,
            kv_heads,
            prefix=add_prefix("wqkv", prefix),
            **parallel,
        )
        self.wo = RowParallelLinear(
            heads * dim,
            config.hidden_size,
            reduce_results=True,
            prefix=add_prefix("wo", prefix),
            **parallel,
        )
        self.q_size = self.wqkv.num_heads * dim
        self.kv_size = self.wqkv.num_kv_heads * dim
        self.q_norm = ErgoRMSNorm(dim, config.rms_norm_eps)
        self.k_norm = ErgoRMSNorm(dim, config.rms_norm_eps)
        local = rotary is not None
        scale = (
            1.0
            if local or config.global_attention_scale is None
            else config.global_attention_scale
        )
        self.attn = PagedAttention(
            self.wqkv.num_heads,
            dim,
            dim**-0.5 * scale,
            num_kv_heads=self.wqkv.num_kv_heads,
            layer_id=layer_id,
            sliding_window_size=(
                hf_sliding_window_to_window_left(config.sliding_window) if local else -1
            ),
            rotary_emb=rotary,
            qk_norm=HeadNorm(
                self.q_norm.weight,
                self.k_norm.weight,
                0.0,
                config.rms_norm_eps,
                round_before_rope=True,
                batch_invariant=False,
            ),
        )

    def forward(
        self, x: torch.Tensor, positions: torch.Tensor, ctx: ForwardContext
    ) -> torch.Tensor:
        if not x.shape[0]:
            return x
        qkv, _ = self.wqkv(x)
        q, k, v = qkv.split((self.q_size, self.kv_size, self.kv_size), dim=-1)
        attended = self.attn(q, k, v, positions, ctx).reshape(x.shape[0], self.q_size)
        return self.wo(attended)[0]


class ErgoMLP(nn.Module):
    """Squared-ReLU feed-forward network for dense blocks and shared experts.

    Attributes:
        up: Projects into this rank's intermediate channels.
        down: Projects the squared activations back to the hidden width and,
            with ``reduce_results``, reduces the TP partials.
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        mapping: Mapping,
        prefix: str,
        reduce_results: bool = True,
    ):
        super().__init__()
        tp = mapping.dense
        parallel = dict(
            tp_rank=tp.tp_rank, tp_size=tp.tp_size, tp_group=tp.tp_group, bias=False
        )
        self.up = ColumnParallelLinear(
            hidden_size, intermediate_size, prefix=add_prefix("up", prefix), **parallel
        )
        self.down = RowParallelLinear(
            intermediate_size,
            hidden_size,
            reduce_results=reduce_results,
            prefix=add_prefix("down", prefix),
            **parallel,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        projected, _ = self.up(x)
        return self.down(projected.relu().square())[0]


class ErgoMoE(nn.Module):
    """Combine a shared expert with the normalized, weighted routed experts.

    Attributes:
        shared: Squared-ReLU expert applied to every token.
        shared_norm: RMSNorm applied to the complete shared-expert output.
        routed: Sigmoid top-k router and routed experts with per-expert output gains.
    """

    def __init__(
        self, config: ErgoConfig, mapping: Mapping, prefix: str, *, mxfp4: bool
    ):
        super().__init__()
        moe = mapping.moe
        self.reduce_group = moe.tp_ep_group
        # Under pure EP over the dense TP group, both outputs reduce over the
        # same ranks, so one collective can carry the two partials.
        self.merge_reduce = (
            moe.has_ep
            and not moe.has_tp
            and tuple(mapping.dense.tp_group) == tuple(moe.tp_ep_group)
        )
        self.shared = ErgoMLP(
            config.hidden_size,
            config.shared_intermediate_size,
            mapping,
            add_prefix("shared", prefix),
            reduce_results=not self.merge_reduce,
        )
        self.shared_norm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.routed = ErgoRoutedExperts(config, mapping, mxfp4=mxfp4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shared = self.shared(x)
        if not self.merge_reduce:
            routed = self.routed(x)
        else:
            routed = self.routed(x, reduce=False)
            group, shapes = self.reduce_group, (tuple(shared.shape),) * 2
            if can_acquire_all_reduce_outputs(shapes, shared, group):
                outputs = acquire_all_reduce_outputs(shapes, shared, group)
                outputs[0].copy_(shared)
                outputs[1].copy_(routed)
                shared, routed = all_reduce(outputs, group)
            else:
                shared, routed = all_reduce(shared, group), all_reduce(routed, group)
        return routed + self.shared_norm(shared).to(x.dtype)


class ErgoDecoderLayer(nn.Module):
    """Run BF16 attention and feed-forward branches against an FP32 residual.

    Attributes:
        attention, feed_forward: GQA followed by a dense MLP or an expert block.
        attention_norm, ffn_norm: FP32 input norms for the two branches.
        post_attention_norm, post_ffn_norm: Branch output norms before gating.
        post_attention_residual, post_ffn_residual: Gates that update the
            residual after each branch.
    """

    def __init__(
        self,
        config: ErgoConfig,
        mapping: Mapping,
        layer_id: int,
        prefix: str,
        rotary: RotaryEmbedding | None,
        *,
        mxfp4: bool,
    ):
        super().__init__()
        hidden, eps = config.hidden_size, config.rms_norm_eps
        self.attention_norm = ErgoRMSNorm(hidden, eps)
        self.attention = ErgoAttention(
            config, mapping, layer_id, add_prefix("attention", prefix), rotary
        )
        self.post_attention_norm = ErgoRMSNorm(hidden, eps)
        self.post_attention_residual = ErgoResidualGate(hidden)
        self.ffn_norm = ErgoRMSNorm(hidden, eps)
        ffn_prefix = add_prefix("feed_forward", prefix)
        self.feed_forward = (
            ErgoMLP(hidden, config.first_dense_intermediate_size, mapping, ffn_prefix)
            if layer_id < config.num_dense_blocks
            else ErgoMoE(config, mapping, ffn_prefix, mxfp4=mxfp4)
        )
        self.post_ffn_norm = ErgoRMSNorm(hidden, eps)
        self.post_ffn_residual = ErgoResidualGate(hidden)

    def forward(
        self, residual: torch.Tensor, positions: torch.Tensor, ctx: ForwardContext
    ) -> torch.Tensor:
        hidden = self.attention_norm(residual).to(torch.bfloat16)
        attended = self.attention(hidden, positions, ctx)
        residual = self.post_attention_residual(
            self.post_attention_norm(attended), residual
        )
        projected = self.feed_forward(self.ffn_norm(residual).to(torch.bfloat16))
        return self.post_ffn_residual(self.post_ffn_norm(projected), residual)


class ErgoModel(nn.Module):
    """Ergo decoder with full-width, output-normalized sigmoid top-k experts.

    A single pipeline stage holds complete token rows and each local head's
    retained KV history. Dense TP and joint MoE TP/EP widths must divide the
    attention TP width so their reductions operate on the same token rows.
    The projections use BF16. The routed expert weights can also be loaded
    from the checkpoint's packed MXFP4 representation.

    Attributes:
        embed_tokens: Vocabulary-sharded FP32 embedding that starts the residual.
        layers: Dense and MoE decoder layers in checkpoint order.
        norm: Final FP32 normalization before casting to the vocabulary head dtype.
        rope_positions: Capacity of the table allocated once for the sliding
            layers, including speculative lookahead, or None for an all-global stack.
        layers_to_capture: Residual capture positions configured by the draft model.
    """

    def __init__(self, config: ErgoConfig, mapping: Mapping, quant_config, prefix: str):
        super().__init__()
        if mapping.pp_size != 1 or mapping.attn.has_kvp or mapping.attn.has_head_tp:
            raise ValueError("Ergo requires complete token rows on one pipeline stage")
        if (
            mapping.attn.tp_size % mapping.dense.tp_size
            or mapping.attn.tp_size % mapping.moe.tp_ep_size
        ):
            raise ValueError(
                "Ergo dense and MoE groups must operate on replicated attention rows"
            )
        if (
            config.moe_latent_size
            or not config.moe_expert_output_rms_norm
            or config.moe_routing_method != "sigmoid_topk"
        ):
            raise ValueError(
                "Ergo requires full-width experts with output RMSNorm and sigmoid_topk routing"
            )
        if quant_config is not None and not (
            isinstance(quant_config, Mxfp4Config)
            and quant_config.is_checkpoint_mxfp4_serialized
        ):
            raise ValueError(
                "Ergo supports BF16 and checkpoint-quantized MXFP4 routed experts"
            )
        if torch.get_default_dtype() != torch.bfloat16:
            raise ValueError(
                "Ergo requires --dtype bfloat16 for its branch projections"
            )
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            params_dtype=torch.float32,
            prefix=add_prefix("embed_tokens", prefix),
            tp_rank=mapping.attn.tp_rank,
            tp_size=mapping.attn.tp_size,
            tp_group=mapping.attn.tp_group,
        )
        layer_types = config.layer_types
        rotary = None
        if "sliding_attention" in layer_types:
            context = (
                global_server_args_dict["max_model_len"]
                or config.max_position_embeddings
            )
            verify_width = (
                global_server_args_dict.get("speculative_num_draft_tokens") or 0
            )
            rotary = ErgoRotaryEmbedding(
                head_size=config.head_dim,
                rotary_dim=config.head_dim,
                max_position_embeddings=spec_rope_positions(context, verify_width),
                base=config.rope_theta,
                is_neox_style=False,
                dtype=torch.float32,
            )
        self.rope_positions: int | None = (
            rotary.position_capacity if rotary is not None else None
        )
        self.layers = nn.ModuleList(
            ErgoDecoderLayer(
                config,
                mapping,
                i,
                add_prefix(f"layers.{i}", prefix),
                rotary if kind == "sliding_attention" else None,
                mxfp4=quant_config is not None,
            )
            for i, kind in enumerate(layer_types)
        )
        self.norm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.layers_to_capture: list[int] = []
        self._dflash_capture_idx_map: dict[int, int] = {}

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        ctx: ForwardContext,
        input_embeds: torch.Tensor | None = None,
    ):
        residual = (
            self.embed_tokens(input_ids)
            if input_embeds is None
            else input_embeds.float()
        )
        taps = []
        for i, layer in enumerate(self.layers):
            residual = layer(residual, positions, ctx)
            # The base capture API numbers the residual entering the next layer.
            capture_id = i + 1 if i + 1 < len(self.layers) else len(self.layers) + 1
            if capture_id in self.layers_to_capture:
                taps.append(residual.to(torch.bfloat16))
                if ctx.target_capture_sink is not None:
                    notify_target_capture(
                        ctx.target_capture_sink,
                        self._dflash_capture_idx_map,
                        capture_id,
                        taps,
                    )
        return self.norm(residual).to(torch.bfloat16), taps or None


class ErgoLogitsProcessor(LogitsProcessor):
    """Project hidden states with the BF16 vocabulary head into FP32 logits."""

    def _project_logits(self, hidden_states, lm_head, embedding_bias):
        return mm(
            hidden_states.to(lm_head.weight.dtype),
            lm_head.weight,
            bias=embedding_bias,
            out_dtype=torch.float32,
        )

    def sampled_shard_dtype(self, lm_head):
        return torch.float32


class ErgoForCausalLM(BaseCausalLM):
    """Serve Amazon Ergo checkpoints and expose residual taps to the drafter.

    Attributes:
        model_cls: Selects ErgoModel as the decoder backbone.
        logits_processor_cls: Selects ErgoLogitsProcessor for vocabulary scoring.
        supports_aux_capture: True when the decoder can return post-layer
            residuals requested by a drafter.
        model: Decoder backbone whose FP32 embedding and BF16 residual taps
            are available to the drafter.
        lm_head: Vocabulary projection shared with the drafter.
        logits_processor: Selects scoring rows and returns FP32 logits.
        rope_positions: Addressable rotary positions for startup validation.
    """

    model_cls = ErgoModel
    logits_processor_cls = ErgoLogitsProcessor
    supports_aux_capture = True

    @property
    def rope_positions(self) -> int | None:
        return self.model.rope_positions

    def resolve_lm_head(self, config, quant_config, prefix):
        # Both published precisions store an ordinary BF16 output matrix.
        return super().resolve_lm_head(config, None, prefix)

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        parameters = dict(self.named_parameters())
        loaded = set()
        for name, tensor in weights:
            if name == "output.weight":
                dest = "lm_head.weight"
            elif name == "tok_embeddings.weight":
                dest = "model.embed_tokens.weight"
            elif ".feed_forward." in name:
                block, leaf = name.split(".feed_forward.")
                base = f"model.{block}.feed_forward"
                if leaf in ("shared_up_proj", "shared_down_proj"):
                    projection = "up" if leaf == "shared_up_proj" else "down"
                    dest = f"{base}.shared.{projection}.weight"
                    tensor = tensor.T
                elif leaf == "shared_expert_output_norm.scale":
                    dest = f"{base}.shared_norm.weight"
                elif leaf in ("up.weight", "down.weight"):
                    dest = f"{base}.{leaf}"
                else:
                    dest = f"{base}.routed.{leaf}"
            else:
                dest = f"model.{name}"
            if dest not in parameters:
                raise ValueError(f"Unexpected Ergo checkpoint tensor {name!r}")
            param = parameters[dest]
            loader = getattr(param, "weight_loader", default_weight_loader)
            loader(param, tensor)
            loaded.add(dest)
        # Startup reads the whole checkpoint. Live weight updates can supply
        # a subset of parameters in each call within their update session.
        if not self._weight_update_active:
            missing = parameters.keys() - loaded
            if missing:
                raise ValueError(f"Missing Ergo checkpoint tensors: {sorted(missing)}")
        return loaded


EntryClass = ErgoForCausalLM
