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

"""DFlash2 draft model using the official grouped-conv and selector nodes."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from tokenspeed_kernel.ops.conv import dflash2_grouped_conv
from tokenspeed_kernel.ops.gemm import mm as kernel_mm
from tokenspeed_kernel.ops.kvcache.triton import (
    LatentPlanes,
    check_mla_latent_geometry,
    mla_latent_norm_rope_scatter,
)
from torch import nn

from tokenspeed.runtime.distributed.comm_manager import CommManager
from tokenspeed.runtime.distributed.comm_ops import all_reduce
from tokenspeed.runtime.distributed.mapping import Mapping, MappingBase
from tokenspeed.runtime.distributed.process_group_manager import process_group_manager
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.layers.attention.dcp.placement import resolve_cache_slots
from tokenspeed.runtime.layers.dense.fp8_weight_only import quantize_fp8_weight_rows
from tokenspeed.runtime.layers.dense.unquant import UnquantizedLinearMethod
from tokenspeed.runtime.layers.linear import ReplicatedLinear
from tokenspeed.runtime.layers.logits_processor import (
    should_apply_lm_head_quant_method,
)
from tokenspeed.runtime.layers.quantization.base_config import QuantizationConfig
from tokenspeed.runtime.layers.quantization.fp8_weight_only import (
    Fp8WeightOnlyConfig,
)
from tokenspeed.runtime.model_loader.weight_utils import (
    bind_or_copy,
    default_weight_loader,
)
from tokenspeed.runtime.models.deepseek_v3 import absorb_mla_kv_b_proj
from tokenspeed.runtime.models.dflash import (
    DFlashDecoderLayer,
    DFlashDraftModel,
    _get_dflash_layer_sliding_window,
)
from tokenspeed.runtime.models.kimi_k3_dspark import K3DSparkAttention
from tokenspeed.runtime.models.muse_spark_dflash2_monokernel import (
    DFlash2MonokernelLayer,
    DFlash2MonokernelState,
    enable_draft_monokernels,
)
from tokenspeed.runtime.utils import add_prefix
from tokenspeed.runtime.utils.env import global_server_args_dict
from tokenspeed.runtime.utils.torch_memory_saver_adapter import (
    TorchMemorySaverAdapter,
)

if TYPE_CHECKING:
    from tokenspeed_kernel.ops.communication._iris.residual_rmsnorm import (
        LamportResidualRMSNorm,
    )


def _dflash2_config_value(config: Any, key: str, default: Any = None) -> Any:
    nested = getattr(config, "dflash_config", {}) or {}
    return nested.get(key, getattr(config, key, default))


def _dflash2_uses_mla(config: Any) -> bool:
    return str(_dflash2_config_value(config, "attention_mode", "gqa")).lower() == "mla"


def _dflash2_mla_rope(config: Any) -> tuple[float, dict[str, Any] | None]:
    parameters = dict(getattr(config, "rope_parameters", None) or {})
    rope_theta = float(parameters.get("rope_theta", getattr(config, "rope_theta", 1e6)))
    if str(parameters.get("rope_type", "default")).lower() not in (
        "yarn",
        "deepseek_yarn",
    ):
        return rope_theta, None
    scaling = {
        key: parameters[key]
        for key in (
            "factor",
            "original_max_position_embeddings",
            "beta_fast",
            "beta_slow",
            "mscale",
            "mscale_all_dim",
        )
        if key in parameters
    }
    scaling["rope_type"] = "deepseek_yarn"
    return rope_theta, scaling


def _grouped_conv_torch(
    hidden_states: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    num_groups: int,
    group_size: int,
    taps: int,
) -> torch.Tensor:
    """Torch reference for the grouped conv; CUDA rows take the Triton kernel."""
    blocks = hidden_states.unflatten(-1, (num_groups, group_size))
    coefficients = base.view(1, taps, num_groups, group_size) + delta.unsqueeze(-1)
    output = coefficients[:, 0] * blocks
    position = torch.arange(hidden_states.shape[0], device=hidden_states.device)
    if block_size & (block_size - 1) == 0:
        position = position & (block_size - 1)
    else:
        position = position % block_size
    for tap in range(1, taps):
        shifted = F.pad(blocks[:-tap], (0, 0, 0, 0, tap, 0))
        output = output + coefficients[:, tap] * shifted * (position >= tap).view(
            -1, 1, 1
        )
    return output.flatten(-2)


def _grouped_conv(
    hidden_states: torch.Tensor,
    delta: torch.Tensor,
    base: torch.Tensor,
    block_size: int,
    num_groups: int,
    group_size: int,
    taps: int,
) -> torch.Tensor:
    """Apply DFlash2's grouped dynamic depthwise convolution to flat blocks."""
    if hidden_states.is_cuda:
        return dflash2_grouped_conv(hidden_states, delta, base, block_size, group_size)
    return _grouped_conv_torch(
        hidden_states, delta, base, block_size, num_groups, group_size, taps
    )


class DFlashGroupedConv(nn.Module):
    """Official DFlash2 grouped convolution, kept as ordinary PyTorch nodes."""

    def __init__(
        self,
        hidden_size: int,
        taps: int,
        group_size: int,
        block_size: int,
        params_dtype: torch.dtype | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if hidden_size % group_size:
            raise ValueError(
                f"conv_group_size={group_size} must divide hidden_size={hidden_size}."
            )
        if taps < 1 or taps > block_size:
            raise ValueError(
                f"conv_kernel_size={taps} must be in [1, block_size={block_size}]."
            )
        self.block_size = int(block_size)
        self.taps = int(taps)
        self.group_size = int(group_size)
        self.num_groups = int(hidden_size) // self.group_size
        self.base_kernel = nn.Parameter(
            torch.empty(2, self.taps, hidden_size, dtype=params_dtype)
        )
        # The repo's linear layer, not nn.Linear: this projection is the
        # drafter's most frequent GEMM and only this path consults the
        # measured decode-GEMV route.
        self.kernel_projection = ReplicatedLinear(
            hidden_size,
            2 * self.taps * self.num_groups,
            bias=False,
            params_dtype=params_dtype,
            prefix=add_prefix("kernel_projection", prefix),
        )

    def _convolve(
        self, hidden_states: torch.Tensor, delta: torch.Tensor, side: int
    ) -> torch.Tensor:
        return _grouped_conv(
            hidden_states,
            delta,
            self.base_kernel[side],
            self.block_size,
            self.num_groups,
            self.group_size,
            self.taps,
        )

    def prepare(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        coefficients = self.kernel_projection(hidden_states)[0].reshape(
            hidden_states.shape[0], 2, self.taps, self.num_groups
        )
        return self._convolve(hidden_states, coefficients[:, 0], 0), coefficients[:, 1]

    def finish(
        self, hidden_states: torch.Tensor, coefficients: torch.Tensor
    ) -> torch.Tensor:
        return self._convolve(hidden_states, coefficients, 1)


def _score_edges(
    predecessor_table: torch.Tensor,
    successor_table: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    hidden: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    successors = successor_table[candidate_ids]
    predecessor_ids = torch.cat(
        (
            anchor_token_ids[:, None, None].expand(-1, 1, top_k),
            candidate_ids[:, :-1],
        ),
        dim=1,
    )
    predecessors = predecessor_table[predecessor_ids]
    return unary_logits[:, :, None] + torch.einsum(
        "blpr,blcr->blpc", predecessors * hidden[:, :, None], successors
    )


class CandidateSelector(nn.Module):
    """Score top-k token lattices with DFlash2's low-rank transition model."""

    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        rank: int,
        top_k: int,
        params_dtype: torch.dtype | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError(f"selector_rank must be positive, got {rank}.")
        if not 2 <= top_k <= vocab_size:
            raise ValueError(
                f"selector_top_k must be in [2, {vocab_size}], got {top_k}."
            )
        self.top_k = int(top_k)
        self.predecessor_codebook = nn.Parameter(
            torch.empty(vocab_size, rank, dtype=params_dtype)
        )
        self.successor_codebook = nn.Parameter(
            torch.empty(vocab_size, rank, dtype=params_dtype)
        )
        self.hidden_projection = ReplicatedLinear(
            hidden_size,
            rank,
            bias=False,
            params_dtype=params_dtype,
            prefix=add_prefix("hidden_projection", prefix),
        )

    def forward(
        self,
        candidate_ids: torch.Tensor,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        anchor_token_ids: torch.Tensor,
    ) -> torch.Tensor:
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        hidden = self.hidden_projection(flat)[0].view(*hidden_states.shape[:-1], -1)
        return _score_edges(
            self.predecessor_codebook,
            self.successor_codebook,
            candidate_ids,
            unary_logits,
            hidden,
            anchor_token_ids,
            self.top_k,
        )


def _reduce_norm(
    norm: torch.nn.Module,
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    tp: MappingBase,
    fused: LamportResidualRMSNorm | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reduce a shard-local partial, then add the residual and norm.

    ``fused`` is the draft's prepared reduce + norm over ``tp``'s group, or
    None; rows past its capacity take the reduction and the norm as two
    launches. Each sums in FP32 rank order and rounds once to BF16, as the
    group's Iris all-reduces do.
    """
    if tp.tp_size <= 1:
        return norm(hidden_states, residual)
    rows = hidden_states.shape[0]
    if fused is not None and 0 < rows <= fused.max_rows and norm.weight_offset == 0:
        from tokenspeed_kernel.ops.communication.iris import (
            iris_lamport_residual_rmsnorm,
        )

        return iris_lamport_residual_rmsnorm(
            fused, hidden_states, residual, norm.weight, norm.variance_epsilon
        )
    return norm(all_reduce(hidden_states, tp.tp_group), residual)


class _DFlash2CommManager(CommManager):
    """DFlash2 layers reduce over ``attn`` and never reduce-scatter between layers.

    With ``attn.dp_size > 1``, the draft maps dense weights with
    ``mapping.replicated_for_draft()`` (``dense.tp_size == 1`` while
    ``attn.tp_size`` can exceed 1). Unlike an RSAG layer, ``DFlash2DecoderLayer``
    reduces attention via ``_reduce_norm(..., self.mapping.attn, ...)`` and runs
    its MLP replicated, leaving full rows on every rank at each layer boundary.
    """

    def use_all_reduce(self, is_moe: bool) -> bool:
        del is_moe
        return True


class DFlash2DecoderLayer(DFlashDecoderLayer):
    """DFlash layer with dynamic convolutions around attention and the MLP."""

    def __init__(
        self,
        config,
        mapping: Mapping,
        layer_id: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        # Set before the base constructor, whose resolve_attn() reads it.
        self._uses_mla = _dflash2_uses_mla(config)
        super().__init__(
            config=config,
            mapping=mapping,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=prefix,
        )
        self.comm_manager = None
        if self._uses_mla:
            self.comm_manager = _DFlash2CommManager(
                mapping=mapping,
                layer_id=layer_id,
                is_moe=False,
                prev_is_moe=False,
                dense_batch_invariant=False,
                input_layernorm=self.input_layernorm,
                post_attn_layernorm=self.post_attention_layernorm,
                query_sharded=False,
            )
        conv_args = dict(
            hidden_size=int(config.hidden_size),
            taps=int(_dflash2_config_value(config, "conv_kernel_size")),
            group_size=int(_dflash2_config_value(config, "conv_group_size")),
            block_size=int(_dflash2_config_value(config, "block_size")),
        )
        self.attention_conv = DFlashGroupedConv(
            **conv_args, prefix=add_prefix("attention_conv", prefix)
        )
        self.mlp_conv = DFlashGroupedConv(
            **conv_args, prefix=add_prefix("mlp_conv", prefix)
        )

    def resolve_attn(self, prefix: str) -> nn.Module:
        if not self._uses_mla:
            return super().resolve_attn(prefix)
        config = self.config
        rope_theta, rope_scaling = _dflash2_mla_rope(config)
        attention = K3DSparkAttention(
            config=config,
            mapping=self.mapping,
            hidden_size=int(config.hidden_size),
            num_heads=int(config.num_attention_heads),
            qk_nope_head_dim=int(config.qk_nope_head_dim),
            qk_rope_head_dim=int(config.qk_rope_head_dim),
            v_head_dim=int(config.v_head_dim),
            q_lora_rank=int(config.q_lora_rank),
            kv_lora_rank=int(config.kv_lora_rank),
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            # Match training: grow the YaRN cache on demand instead of
            # materializing K3's one-million-token limit in every layer.
            max_position_embeddings=min(
                int(getattr(config, "max_position_embeddings", 32768)), 32768
            ),
            quant_config=self.quant_config,
            layer_id=self.layer_id,
            prefix=prefix,
            reduce_attn_results=False,
        )
        # The draft's window is its compute visibility; storage is the
        # cache plan's (bound at startup: the target's full-history group, or
        # a window group of the draft's own when every layer slides).
        sliding_window = _get_dflash_layer_sliding_window(config, self.layer_id)
        for paged in (attention.attn_mqa, attention.attn_mha):
            paged.sliding_window_size = sliding_window
        return attention

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        ctx: ForwardContext,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if ctx.forward_mode.is_idle():
            return super().forward(positions, hidden_states, ctx, residual)

        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            # Every layer is handed a shard-local partial: borrowed
            # vocab-parallel embeddings at layer 0, the preceding MLP conv
            # afterwards. The conv is linear in its input and its coefficients
            # come from an already-reduced hidden, so the reduction commutes
            # with it and lands here, where the norm can absorb it.
            hidden_states, residual = _reduce_norm(
                self.input_layernorm,
                hidden_states,
                residual,
                self.mapping.dense,
                self.fused_reduce_norm,
            )

        hidden_states, coefficients = self.attention_conv.prepare(hidden_states)
        attention_kwargs = dict(
            positions=positions,
            hidden_states=hidden_states,
            ctx=ctx,
        )
        if self.comm_manager is not None:
            attention_kwargs["comm_manager"] = self.comm_manager
        hidden_states = self.self_attn(**attention_kwargs)
        hidden_states = self.attention_conv.finish(hidden_states, coefficients)
        hidden_states, residual = _reduce_norm(
            self.post_attention_layernorm,
            hidden_states,
            residual,
            self.mapping.attn,
            self.fused_reduce_norm,
        )

        hidden_states, coefficients = self.mlp_conv.prepare(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.mlp_conv.finish(hidden_states, coefficients)
        return hidden_states, residual


class DFlash2MonokernelDecoderLayer(DFlash2MonokernelLayer, DFlash2DecoderLayer):
    """DFlash2 draft layer whose block forwards run as one monokernel launch."""


class DFlash2DraftModel(DFlashDraftModel):
    """DFlash2 checkpoint entry class."""

    @property
    def decoder_layer_cls(self) -> type:
        """The layer class: the monokernel class when the draft's config has
        ``decode_monokernel``, which load_model_config declares on every
        draft's config: True under --decode-monokernel for the draft of a
        target with draft monokernels (Muse Spark). Such a draft packs every
        piece after loading or startup fails and names why
        (:func:`enable_draft_monokernels`); other drafts keep the regular
        class."""
        # No default: load_model_config declares the field on every draft's
        # config, so a config that lacks it was not built for serving.
        if self.config.decode_monokernel:
            return DFlash2MonokernelDecoderLayer
        return DFlash2DecoderLayer

    def __init__(
        self,
        config,
        mapping: Mapping,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__(
            config=config,
            mapping=mapping,
            quant_config=quant_config,
            prefix=prefix,
        )
        dtype = self.fc.weight.dtype
        self.quant_config = quant_config
        # The target head shard's weight-only FP8 copy (weight, scale) for the
        # candidate GEMM, made in configure_target under fp8_weight_only.
        self.fp8_head: tuple[torch.Tensor, torch.Tensor] | None = None
        self.input_embedding_scale = float(
            _dflash2_config_value(config, "input_embedding_scale", 1.0)
        )
        self.block_size = int(_dflash2_config_value(config, "block_size"))
        nested = getattr(config, "dflash_config", {}) or {}
        # The candidate logits' scale and softcap (0: none): the drafter
        # applies them, and the head monokernel bakes them in.
        self.output_multiplier = float(nested.get("output_multiplier", 1.0))
        self.final_logit_softcapping = float(
            nested.get("final_logit_softcapping") or 0.0
        )
        self.candidate_selector = self._build_candidate_selector(dtype, prefix)
        # The state that the monokernel layers share (--decode-monokernel),
        # set when enable_draft_monokernels packs them after loading. None
        # runs every forward on the regular code.
        self.monokernel_state: DFlash2MonokernelState | None = None
        # Stacked MLA context-injection weights (built in post_load_weights)
        # and cached latent-plane pointers for one-launch context writes.
        self._kv_a_weight: torch.Tensor | None = None
        self._kv_norm_weight: torch.Tensor | None = None
        self._kv_norm_eps: torch.Tensor | None = None
        self._latent_planes: LatentPlanes | None = None
        self._latent_planes_key: tuple | None = None

    def _build_candidate_selector(
        self, dtype: torch.dtype, prefix: str
    ) -> CandidateSelector | None:
        """The head that scores each step's candidates; None for a draft
        whose drafter proposes its block another way."""
        config = self.config
        return CandidateSelector(
            hidden_size=int(config.hidden_size),
            vocab_size=int(config.vocab_size),
            rank=int(_dflash2_config_value(config, "selector_rank")),
            top_k=int(_dflash2_config_value(config, "selector_top_k")),
            params_dtype=dtype,
            prefix=add_prefix("candidate_selector", prefix),
        )

    def set_block_size(self, block_size: int) -> None:
        """Lay the convolutions out for the launch's verify width.

        They are built at the checkpoint's block_size, but each one mixes the
        rows of one request's block, and a launch may draft a shorter or a
        wider block than the checkpoint's (``validate_block_widths``).
        """
        block_size = int(block_size)
        convs = [
            conv
            for layer in self.layers
            for conv in (layer.attention_conv, layer.mlp_conv)
        ]
        taps = max(conv.taps for conv in convs)
        if taps > block_size:
            raise ValueError(
                f"conv_kernel_size={taps} must be in [1, block_size={block_size}]."
            )
        for conv in convs:
            conv.block_size = block_size
        self.block_size = block_size

    def run_decoder(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        ctx: ForwardContext,
    ) -> torch.Tensor:
        """The layers and the final norm. A block forward of one request that
        the monokernels serve launches every layer, and the last launch runs
        the final norm (``finish_step`` returns its output)."""
        state = self.monokernel_state
        if state is None:
            return super().run_decoder(positions, hidden_states, residual, ctx)
        state.start_step()
        for layer in self.layers:
            hidden_states, residual = layer(
                positions=positions,
                hidden_states=hidden_states,
                ctx=ctx,
                residual=residual,
            )
        lm_head_input = state.finish_step()
        if lm_head_input is not None:
            return lm_head_input
        return self.final_norm(hidden_states, residual, ctx)

    def configure_target(self, target_model, target_config) -> None:
        """Install the capture inputs, the packed head monokernel under
        --decode-monokernel, and the FP8 head copy if quantized.

        Both head copies are made here, before the KV-cache budget is
        profiled, so the copy's memory is counted. Under
        --decode-monokernel the head monokernel packs a tiled copy of the
        target's head shard (``DFlash2MonokernelState.pack_head``; the
        drafter enables its launch when wired). Under ``fp8_weight_only``
        the draft's candidate GEMM reads an FP8 copy of the target's
        (16-bit) head shard: the head is the largest weight a draft step
        streams.
        """
        super().configure_target(target_model, target_config)
        if self.monokernel_state is not None:
            self.monokernel_state.pack_head(
                target_model.lm_head,
                self.candidate_selector,
                scale=self.output_multiplier,
                softcap=self.final_logit_softcapping,
            )
        self.copy_target_head_fp8(target_model)

    def copy_target_head_fp8(self, target_model: nn.Module) -> None:
        """Copy the target's 16-bit head shard to FP8 under ``fp8_weight_only``.

        A live target weight update re-runs this; the copy is written in
        place, so captured CUDA graphs and the candidate top-k keep their
        addresses.
        """
        if not isinstance(self.quant_config, Fp8WeightOnlyConfig):
            return
        head = target_model.lm_head
        shard = head.shard_indices
        if head.weight.dtype not in (torch.bfloat16, torch.float16) or (
            should_apply_lm_head_quant_method(head, head.quant_method)
        ):
            raise ValueError(
                "fp8_weight_only drafting needs the target's 16-bit LM head, "
                f"got {head.weight.dtype} with {type(head.quant_method).__name__}"
            )
        q, scale = quantize_fp8_weight_rows(head.weight[: int(shard.num_org_elements)])
        existing = self.fp8_head if self.fp8_head is not None else (None, None)
        self.fp8_head = (bind_or_copy(existing[0], q), bind_or_copy(existing[1], scale))

    def final_norm(
        self,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        ctx: ForwardContext,
    ) -> torch.Tensor:
        """The last layer hands back its MLP conv's partial; reduce it here."""
        if residual is None:
            return self.norm(hidden_states)
        hidden_states, _ = _reduce_norm(
            self.norm,
            hidden_states,
            residual,
            self.mapping.dense,
            self.fused_reduce_norm,
        )
        return hidden_states

    def prepare_communication_runtime(self, max_num_tokens: int) -> bool:
        """Prepare the draft's collectives, before cache sizing and graph
        capture: the fused reduce + norm of the regular layers' boundaries,
        then the draft monokernels' mailbox scratch on the Iris heap
        (--decode-monokernel). The fused reduce + norm goes first: its
        mailboxes are sized against the heap's headroom.

        Args:
            max_num_tokens: Most rows a forward carries.

        Returns:
            Whether the draft prepared anything.
        """
        prepared = self._prepare_fused_reduce_norm(max_num_tokens)
        if self.monokernel_state is None:
            return prepared
        group = self.mapping.attn.tp_group
        self.monokernel_state.prepare(
            process_group_manager.get_device_process_group(group),
            process_group_manager.get_process_group("gloo", group),
            group.index(dist.get_rank()),
        )
        return True

    @property
    def _uses_mla(self) -> bool:
        return _dflash2_uses_mla(self.config)

    def clear_latent_planes(self) -> None:
        """Drop cached cache-plane pointers when the draft cache pool changes."""
        self._latent_planes = None
        self._latent_planes_key = None

    def post_load_weights(self) -> None:
        """Precompute absorbed MLA factors and stacked context-write buffers."""
        if not self._uses_mla:
            return
        for layer in self.layers:
            absorb_mla_kv_b_proj(layer.self_attn)
        if self.layers:
            self._stack_latent_norms()
            self._stack_latent_kv_rows()

    def _stack_latent_norms(self) -> None:
        """Stack every MLA layer's ``kv_a_layernorm`` for fused context writes.

        A weight reload copies into the existing buffers so captured graphs
        keep valid addresses. Unsupported geometries leave ``_kv_norm_weight``
        as ``None`` so ``write_context_kv`` keeps the per-layer path.
        """
        attns = [layer.self_attn for layer in self.layers]
        first = attns[0]
        rotary = first.rotary_emb
        if (
            rotary is None
            or int(rotary.cos_sin_cache.shape[-1]) != int(first.qk_rope_head_dim)
            or any(
                attn.rotary_emb is None
                or attn.rotary_emb.cos_sin_cache.data_ptr()
                != rotary.cos_sin_cache.data_ptr()
                or attn.kv_lora_scale is not None
                or int(attn.kv_lora_rank) != int(first.kv_lora_rank)
                or int(attn.qk_rope_head_dim) != int(first.qk_rope_head_dim)
                for attn in attns
            )
        ):
            self._kv_norm_weight = None
            self._kv_norm_eps = None
            return
        try:
            check_mla_latent_geometry(
                int(first.kv_lora_rank), int(first.qk_rope_head_dim)
            )
        except ValueError:
            self._kv_norm_weight = None
            self._kv_norm_eps = None
            return
        weight = torch.stack([attn.kv_a_layernorm.weight.detach() for attn in attns])
        eps = torch.tensor(
            [float(attn.kv_a_layernorm.variance_epsilon) for attn in attns],
            dtype=torch.float32,
            device=weight.device,
        )
        if (
            self._kv_norm_weight is None
            or self._kv_norm_weight.shape != weight.shape
            or self._kv_norm_weight.dtype != weight.dtype
            or self._kv_norm_weight.device != weight.device
        ):
            self._kv_norm_weight = weight
            self._kv_norm_eps = eps
            return
        self._kv_norm_weight.copy_(weight)
        self._kv_norm_eps.copy_(eps)

    def _stack_latent_kv_rows(self) -> None:
        """Stack every MLA layer's KV rows of ``fused_qkv_a_proj_with_mqa``.

        Only unquantized BF16/FP16 fused weights stack; quantized layers keep
        aligned per-layer projections into the fused norm+RoPE+scatter launch.
        """
        attns = [layer.self_attn for layer in self.layers]
        weights = []
        for attn in attns:
            fused = attn.fused_qkv_a_proj_with_mqa
            if (
                fused is None
                or not isinstance(fused.quant_method, UnquantizedLinearMethod)
                or fused.weight.dtype not in (torch.bfloat16, torch.float16)
            ):
                self._kv_a_weight = None
                return
            weights.append(fused.weight)
        width = int(attns[0].kv_lora_rank) + int(attns[0].qk_rope_head_dim)
        stacked = torch.cat(
            [
                weight.detach()[attn.q_lora_rank : attn.q_lora_rank + width]
                for attn, weight in zip(attns, weights, strict=True)
            ]
        )
        if (
            self._kv_a_weight is None
            or self._kv_a_weight.shape != stacked.shape
            or self._kv_a_weight.dtype != stacked.dtype
            or self._kv_a_weight.device != stacked.device
        ):
            self._kv_a_weight = stacked
            return
        self._kv_a_weight.copy_(stacked)

    def _latent_planes_for(self, buffers: list[torch.Tensor]) -> LatentPlanes:
        """The pointer table of the bound cache's draft planes, built once per pool.

        Allocates in the memory saver's CPU-backed ``cache_layout`` region so
        the pointer table survives ``weights`` pause/resume without pinning an
        ordinary Torch CUDA allocator segment.
        """
        if not all(isinstance(buffer, torch.Tensor) for buffer in buffers):
            raise ValueError("DFlash2 MLA context writes need dense latent planes")
        key = tuple(
            (buffer.data_ptr(), buffer.dtype, tuple(buffer.shape), buffer.stride())
            for buffer in buffers
        )
        if key != self._latent_planes_key:
            device_type = buffers[0].device.type
            if device_type == "cuda" and torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "The DFlash2 MLA draft cache changed during graph capture; "
                    "the eager warmup must write context into the bound pool first."
                )
            saver = TorchMemorySaverAdapter.create(
                enable=device_type != "cpu"
                and global_server_args_dict["enable_memory_saver"],
                device=device_type,
            )
            with saver.named_region("cache_layout"):
                self._latent_planes = LatentPlanes.from_buffers(buffers)
            self._latent_planes_key = key
        return self._latent_planes

    def _can_fuse_mla_context_write(
        self,
        ctx_hidden: torch.Tensor,
        token_to_kv_pool,
        attns: list,
        attn_backend,
    ) -> bool:
        """Whether all MLA draft layers can write context in one fused launch."""
        if (
            not ctx_hidden.is_cuda
            or ctx_hidden.dtype != torch.bfloat16
            or self._kv_norm_weight is None
            or self._kv_norm_eps is None
            or self._kv_norm_weight.device != ctx_hidden.device
            or attns[0].rotary_emb.cos_sin_cache.device != ctx_hidden.device
            or token_to_kv_pool.quant_method == "per_token_head"
        ):
            return False
        placement = attn_backend.cache_placement(attns[0].attn_mqa)
        return all(
            attn_backend.cache_placement(attn.attn_mqa) == placement
            for attn in attns[1:]
        )

    def _project_mla_context_latent(
        self, ctx_hidden: torch.Tensor, attns: list
    ) -> torch.Tensor:
        """Project every MLA layer's pre-norm, pre-RoPE latent ``[rows, L, W]``."""
        rows = ctx_hidden.shape[0]
        width = int(attns[0].kv_lora_rank) + int(attns[0].qk_rope_head_dim)
        stacked = self._kv_a_weight
        if (
            stacked is not None
            and stacked.dtype == ctx_hidden.dtype
            and stacked.device == ctx_hidden.device
        ):
            return kernel_mm(ctx_hidden.contiguous(), stacked).view(
                rows, len(attns), width
            )
        # Each layer's rows start 512-byte aligned like a fresh allocation,
        # so cuBLAS gets the problem the per-layer F.linear gave it.
        layer_stride = -(-rows * width // 256) * 256
        latent = ctx_hidden.new_empty((len(attns), layer_stride))
        latent = latent[:, : rows * width]
        for index, attn in enumerate(attns):
            attn.project_latent_rows(ctx_hidden, latent[index].view(rows, width))
        return latent.view(len(attns), rows, width).transpose(0, 1)

    @torch.no_grad()
    def write_context_kv(
        self,
        ctx_hidden: torch.Tensor,
        positions: torch.Tensor,
        cache_locs: torch.Tensor,
        token_to_kv_pool,
        *,
        attn_backend,
    ) -> None:
        if not self._uses_mla:
            return super().write_context_kv(
                ctx_hidden,
                positions,
                cache_locs,
                token_to_kv_pool,
                attn_backend=attn_backend,
            )
        if ctx_hidden.shape[0] == 0 or not self.layers:
            return
        attns = [layer.self_attn for layer in self.layers]
        if self._can_fuse_mla_context_write(
            ctx_hidden, token_to_kv_pool, attns, attn_backend
        ):
            first = attns[0]
            latent = self._project_mla_context_latent(ctx_hidden, attns)
            placement = attn_backend.cache_placement(first.attn_mqa)
            local_locs, write_mask = resolve_cache_slots(cache_locs, placement)
            targets = [
                token_to_kv_pool.kv_write_target(
                    attn.attn_mqa.layer_id, local_locs, write_mask
                )
                for attn in attns
            ]
            rotary = first.rotary_emb
            # Called directly: the kvcache family's one portable Triton solution
            # has no registry entry.
            mla_latent_norm_rope_scatter(
                latent,
                self._kv_norm_weight,
                self._kv_norm_eps,
                rotary.cos_sin_cache,
                positions,
                local_locs,
                self._latent_planes_for([target.kv_cache for target in targets]),
                write_mask=write_mask,
                is_neox=rotary.is_neox_style,
                sanitize=targets[0].sanitize,
            )
            return
        for attn in attns:
            latent = attn.project_latent_kv(ctx_hidden)
            latent = attn.apply_latent_rope(positions, latent)
            # Context injection writes the same sharded cache as attention:
            # the backend's placement (None for a replicated group) decides
            # which rows this rank stores and where.
            local_locs, write_mask = resolve_cache_slots(
                cache_locs, attn_backend.cache_placement(attn.attn_mqa)
            )
            token_to_kv_pool.set_mla_kv_buffer(
                attn.attn_mqa,
                local_locs,
                latent[..., : attn.kv_lora_rank].contiguous(),
                latent[..., attn.kv_lora_rank :].contiguous(),
                write_mask=write_mask,
            )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        if self._uses_mla:
            loaded = self._load_mla_weights(weights)
        else:
            loaded = super().load_weights(weights)
        # Packs every piece or fails startup naming why, an MLA draft too.
        if self.config.decode_monokernel:
            enable_draft_monokernels(self)
        return loaded

    def _load_mla_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> set[str]:
        params = dict(self.named_parameters())
        loaded: set[str] = set()
        unexpected: list[str] = []
        stacked = (
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        )
        fused_qkv_a_offsets = {
            "q_a_proj": 0,
            "kv_a_proj_with_mqa": int(self.config.q_lora_rank),
        }

        for name, loaded_weight in weights:
            name = name.removeprefix("model.")
            if name == "embed_tokens.weight" or "rotary_emb.inv_freq" in name:
                continue

            for param_name, weight_name, shard_id in stacked:
                if f".{weight_name}." not in name:
                    continue
                target = name.replace(weight_name, param_name)
                param = params.get(target)
                if param is None:
                    unexpected.append(name)
                    break
                param.weight_loader(param, loaded_weight, shard_id)
                loaded.add(target)
                break
            else:
                fused_key = next(
                    (key for key in fused_qkv_a_offsets if f".{key}." in name),
                    None,
                )
                if fused_key is not None:
                    target = name.replace(fused_key, "fused_qkv_a_proj_with_mqa")
                    param = params.get(target)
                    if param is None:
                        unexpected.append(name)
                        continue
                    param.weight_loader(
                        param,
                        loaded_weight,
                        begin_size=fused_qkv_a_offsets[fused_key],
                    )
                    loaded.add(target)
                    continue

                param = params.get(name)
                if param is None:
                    unexpected.append(name)
                    continue
                loader = getattr(param, "weight_loader", default_weight_loader)
                loader(param, loaded_weight)
                loaded.add(name)

        if unexpected:
            raise ValueError(
                f"DFlash2 MLA checkpoint has {len(unexpected)} unexpected weights: "
                f"{sorted(unexpected)[:8]}"
            )
        missing = sorted(set(params) - loaded)
        if missing:
            raise ValueError(
                f"DFlash2 MLA checkpoint is missing {len(missing)} weights: {missing[:8]}"
            )
        self.post_load_weights()
        return loaded

    @torch.no_grad()
    def forward(self, *args, input_embeds: torch.Tensor | None = None, **kwargs):
        if input_embeds is not None and self.input_embedding_scale != 1.0:
            input_embeds = input_embeds * self.input_embedding_scale
        return super().forward(*args, input_embeds=input_embeds, **kwargs)


EntryClass = [DFlash2DraftModel]
