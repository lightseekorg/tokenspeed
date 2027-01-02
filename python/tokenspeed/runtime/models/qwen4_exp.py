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

"""Inference-only Qwen4-Exp text and multimodal models."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from tokenspeed_kernel.ops.tuning import is_warming_up
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import dense_format_signature
from torch import nn

from tokenspeed.runtime.configs.qwen4_exp_config import (
    Qwen4ExpConfig,
    Qwen4ExpTextConfig,
)
from tokenspeed.runtime.distributed.comm_manager import CommManager
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.execution.breakable_cuda_graph import (
    BreakableCapture,
    current_forward_ctx,
    current_valid_rows,
)
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.execution.forward_batch_info import ForwardMode
from tokenspeed.runtime.layers.attention.linear.layernorm_gated import rmsnorm_fn
from tokenspeed.runtime.layers.dense.unquant import UnquantizedLinearMethod
from tokenspeed.runtime.layers.hyperconnection import (
    GatedResidualSimple,
    HyperConnectionConfig,
    prepare_gated_residual_prefill_weights,
)
from tokenspeed.runtime.layers.moe import (
    ExpertCheckpointSchema,
    build_moe_checkpoint_loader,
)
from tokenspeed.runtime.layers.ple_lookup import PLELookup
from tokenspeed.runtime.layers.quantization.base_config import QuantizationConfig
from tokenspeed.runtime.layers.quantization.mxfp4 import (
    preprocess_mxfp4_checkpoint_weights,
)
from tokenspeed.runtime.layers.qwen4_exp_ple import (
    Qwen4ExpNGramEmbedding,
    Qwen4ExpPLELayer,
)
from tokenspeed.runtime.model_loader.weight_utils import (
    bind_checkpoint_dir,
    default_weight_loader,
)
from tokenspeed.runtime.models.base import BaseCausalLM
from tokenspeed.runtime.models.base.transformer_model import notify_target_capture
from tokenspeed.runtime.models.monokernel import MonokernelState
from tokenspeed.runtime.models.qwen3_5 import (
    Qwen3_5AttentionDecoderLayer,
    Qwen3_5ForCausalLM,
    Qwen3_5ForConditionalGeneration,
    Qwen3_5GatedDeltaNet,
    Qwen3_5LinearDecoderLayer,
    _gdn_in_proj_stacked_mapping,
    build_qwen3_5_mlp,
)
from tokenspeed.runtime.models.qwen3_5_moe import Qwen3_5MoeSparseMoeBlock
from tokenspeed.runtime.models.qwen4_exp_monokernel import (
    DeltaMonokernelLayer,
    QSAMonokernelLayer,
    enable_decode_monokernels,
)
from tokenspeed.runtime.moe.expert_location import ModelConfigForExpertLocation
from tokenspeed.runtime.utils import add_prefix
from tokenspeed.runtime.utils.cuda_stream import StreamFork
from tokenspeed.runtime.utils.device_stream import is_current_stream_capturing
from tokenspeed.runtime.utils.env import global_server_args_dict

logger = logging.getLogger(__name__)


def _qwen4_exp_uses_sigmoid_output_gate(config: Qwen4ExpTextConfig) -> bool:
    """Return whether the checkpoint expects a sigmoid-only GDN output gate."""

    return getattr(config, "output_gate_type", None) == "sigmoid"


def _warmup_qwen4_kernels(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, Qwen3_5MoeSparseMoeBlock):
            module.warmup()
        elif isinstance(module, PLELookup):
            module.warmup_host_cache()


def _qwen4_exp_uses_sparse_moe(config: Qwen4ExpTextConfig) -> bool:
    """Return whether the Qwen4-Exp checkpoint has sparse experts."""

    return getattr(config, "num_experts", None) is not None


class _Qwen4ExpRMSNormGated(nn.Module):
    """Qwen4-Exp per-head RMS normalization with a sigmoid output gate.

    CUDA runs the fused one-pass gated layer-norm kernel (single launch for
    norm + sigmoid gate + weight); the eager fallback below is the reference
    implementation kept for CPU tensors.
    """

    def __init__(self, hidden_size: int, eps: float) -> None:
        super().__init__()
        self.eps = float(eps)
        self.sigmoid_gate = True
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        """Normalize each head (``weight``'s width) of ``x``'s rows on its own."""
        head_dim = self.weight.shape[0]
        if x.is_cuda:
            return rmsnorm_fn(
                x,
                self.weight,
                z=z,
                eps=self.eps,
                group_size=head_dim,
                norm_before_gate=True,
                sigmoid_gate=True,
                weights_independent=True,
            )
        input_dtype = x.dtype
        value = x.float().unflatten(-1, (-1, head_dim))
        variance = value.square().mean(dim=-1, keepdim=True)
        value = value * torch.rsqrt(variance + self.eps)
        if z is not None:
            value = value * torch.sigmoid(z.float()).unflatten(-1, (-1, head_dim))
        return (value * self.weight.float()).flatten(-2).to(input_dtype)


@dataclass(frozen=True)
class _FP8Prefill:
    project: Callable[[torch.Tensor], torch.Tensor]

    def __call__(
        self, hidden_states: torch.Tensor, ctx: ForwardContext
    ) -> torch.Tensor | None:
        valid_rows = current_valid_rows()
        rows = hidden_states.shape[0] if valid_rows is None else valid_rows
        if (
            rows > 8192
            and ctx.forward_mode == ForwardMode.EXTEND
            and (not ctx.is_prefill_graph_dummy or is_warming_up())
            and BreakableCapture.current() is None
            and not is_current_stream_capturing(hidden_states.device)
        ):
            projected = self.project(hidden_states)
            # A startup dummy only warms FP8. The regular projection must still
            # run so FlashInfer can tune the BF16 GEMMs that decode uses.
            if not ctx.is_prefill_graph_dummy:
                return projected
        return None


class _Qwen4ExpDecoderMixin:
    """Hyper-connection and PLE behavior shared by both decoder layer kinds."""

    @staticmethod
    def _uses_sparse_moe(config: Qwen4ExpTextConfig) -> bool:
        return _qwen4_exp_uses_sparse_moe(config)

    @staticmethod
    def _uses_attention_output_gate(config: Qwen4ExpTextConfig) -> bool:
        return True

    def prefetches_ple(self, rows: int, ctx: ForwardContext) -> bool:
        """Whether the model starts this layer's PLE lookup before the layer
        runs: whenever the layer has a PLE block."""
        return self.ple is not None

    def _init_qwen4_exp_extensions(
        self,
        config: Qwen4ExpTextConfig,
        mapping: Mapping,
        layer_id: int,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        self.hc_count = int(config.hc_count)
        self.hidden_size = int(config.hidden_size)
        hc_config = HyperConnectionConfig(
            hc_count=self.hc_count,
            hidden_size=self.hidden_size,
            hc_lowrank=int(config.hc_lowrank),
            rms_norm_eps=float(config.rms_norm_eps),
            params_dtype=torch.get_default_dtype(),
            hc_per_branch_norm=True,
        )
        self.attn_hyper_connection = GatedResidualSimple(hc_config)
        self.mlp_hyper_connection = GatedResidualSimple(hc_config)
        self.ple = None
        one_based_layer_id = layer_id + 1
        ple_ids = sorted({int(value) for value in config.ple_layer_ids})
        if one_based_layer_id in ple_ids:
            layer_prefix = prefix.replace(".self_attn", "").replace(".linear_attn", "")
            self.ple = Qwen4ExpPLELayer(
                config=config,
                mapping=mapping,
                layer_id=layer_id,
                ple_layer_index=ple_ids.index(one_based_layer_id),
                quant_config=quant_config,
                prefix=add_prefix("ple", layer_prefix),
            )

    def can_combine_before_attention(self) -> bool:
        """Whether injection and the attention mixer have no intervening gather or PLE."""
        return self.ple is None and not self.comm_manager.needs_pre_attn_all_gather()

    def _prepare_attention(
        self,
        hidden_states: torch.Tensor,
        residuals,
        input_ids: torch.Tensor,
        ctx: ForwardContext,
    ):
        if residuals is not None:
            if self.can_combine_before_attention():
                return self.attn_hyper_connection.combine_mix(
                    hidden_states, residuals, ctx
                )
            hidden_states = self.attn_hyper_connection.combine(hidden_states, residuals)
        expected = self.hc_count * self.hidden_size
        if hidden_states.shape[-1] == self.hidden_size:
            hidden_states = hidden_states.repeat(1, self.hc_count)
        elif hidden_states.shape[-1] != expected:
            raise RuntimeError(
                f"Qwen4-Exp expected hidden width {self.hidden_size} or "
                f"{expected}, got {hidden_states.shape[-1]}"
            )
        hidden_states = self.comm_manager.pre_attn_comm(hidden_states, ctx)
        if self.ple is not None:
            # The PLE layer folds this residual add into its conv epilogue.
            hidden_states = self.ple(hidden_states, input_ids, ctx)
        return self.attn_hyper_connection.mix(hidden_states, normalized=None)

    def _finish_attention(
        self,
        attention_output: torch.Tensor,
        residuals,
        ctx: ForwardContext,
    ):
        if not ctx.forward_mode.is_idle():
            residual = residuals[0]
            if self.comm_manager.needs_pre_attn_all_gather():
                # mix() ran on the gathered rows, but post_attn_comm expects
                # the residual in the previous layer's scattered layout.
                residual = self.comm_manager.slice_scattered_rows(residual, ctx)
            attention_output, residual = self.comm_manager.post_attn_comm(
                attention_output, residual, ctx
            )
            residuals = self.attn_hyper_connection.norm_for(residual, residuals)
        # The MLP consumes this updated residual immediately, so inject the
        # attention output in the MLP's grouped norm before its mix projection.
        return self.mlp_hyper_connection.combine_mix(attention_output, residuals, ctx)

    def _run_mlp(self, mixed: torch.Tensor, residuals, ctx: ForwardContext):
        num_global_tokens, max_tokens_per_gpu = self.comm_manager.get_num_tokens(ctx)
        if self.is_moe:
            deferred_reduce = (
                not self.mlp.use_deepep
                and self.mlp.comm_manager.should_fuse(mixed.shape[0], ctx=None)
            )
            output = self.mlp(mixed, num_global_tokens, max_tokens_per_gpu, ctx)
            if deferred_reduce:
                output, _ = self.mlp.comm_manager.post_mlp_comm(
                    output, residuals[0], ctx
                )
        else:
            mixed = self.comm_manager.pre_mlp_comm(mixed, ctx)
            output = self.mlp(mixed)
            output, _ = self.comm_manager.post_mlp_comm(output, residuals[0], ctx)
        return output, residuals


def _capture_attention_input(
    mixed: torch.Tensor, aux_hidden_states: list[torch.Tensor] | None
) -> None:
    """Append a capture layer's attention input to ``aux_hidden_states``.

    The tap of a Qwen4 layer is the hidden-width input of its attention
    mixer: the gated hyper-connection mix of the normalized residual streams
    (``_prepare_attention``). EAGLE3 and DFLASH drafts are trained on this
    state (SGLang captures the attention-stage input of layer ``i + 1`` for
    target layer ``i``). The rows are full: ``mix`` runs after the
    pre-attention gather. Clone because the attention may reuse the buffer.
    """
    if aux_hidden_states is not None:
        aux_hidden_states.append(mixed.clone())


class Qwen4ExpLinearDecoderLayer(_Qwen4ExpDecoderMixin, Qwen3_5LinearDecoderLayer):
    """Qwen4-Exp GDN layer with a hyper-connection residual stream."""

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        mapping: Mapping,
        layer_id: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        alt_stream: torch.cuda.Stream | None = None,
        *,
        enable_fp8_attn_proj: bool,
    ) -> None:
        nn.Module.__init__(self)
        self.config = config
        self.mapping = mapping
        self.layer_id = layer_id
        self.linear_attn = Qwen3_5GatedDeltaNet(
            config,
            mapping,
            layer_id,
            quant_config,
            prefix=prefix,
            alt_stream=alt_stream,
            enable_fp8_attn_proj=enable_fp8_attn_proj,
        )
        self.is_moe = _qwen4_exp_uses_sparse_moe(config)
        self.mlp = build_qwen3_5_mlp(
            config,
            mapping,
            layer_id,
            quant_config,
            alt_stream,
            prefix.replace(".linear_attn", ""),
            self.is_moe,
        )
        self.input_layernorm = None
        self.post_attention_layernorm = None
        self.comm_manager = CommManager(
            mapping=mapping,
            layer_id=layer_id,
            is_moe=self.is_moe,
            prev_is_moe=self.is_moe,
            dense_batch_invariant=False,
            query_sharded=False,
        )
        if _qwen4_exp_uses_sigmoid_output_gate(config):
            self.linear_attn.norm = _Qwen4ExpRMSNormGated(
                self.linear_attn.head_v_dim,
                float(config.rms_norm_eps),
            )
        self._init_qwen4_exp_extensions(config, mapping, layer_id, quant_config, prefix)

    def forward(
        self,
        hidden_states: torch.Tensor,
        residual: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
        ctx: ForwardContext,
        input_ids: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None = None,
        **kwargs,
    ):
        del kwargs
        mixed, residuals = self._prepare_attention(
            hidden_states, residual, input_ids, ctx
        )
        _capture_attention_input(mixed, aux_hidden_states)
        attention_output = (
            mixed if ctx.forward_mode.is_idle() else self.linear_attn(mixed, None, ctx)
        )
        mixed, residuals = self._finish_attention(attention_output, residuals, ctx)
        return self._run_mlp(mixed, residuals, ctx)


class Qwen4ExpAttentionDecoderLayer(
    _Qwen4ExpDecoderMixin, Qwen3_5AttentionDecoderLayer
):
    """Qwen4-Exp full-attention layer with HC and optional QSA indexer."""

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        mapping: Mapping,
        layer_id: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        alt_stream: torch.cuda.Stream | None = None,
        *,
        enable_fp8_attn_proj: bool,
    ) -> None:
        nn.Module.__init__(self)
        self.config = config
        self.enable_fp8_attn_proj = enable_fp8_attn_proj
        self.prefill_input: _FP8Prefill | None = None
        self.mapping = mapping
        self._init_attention(config, mapping, layer_id, quant_config, prefix)
        self.is_moe = _qwen4_exp_uses_sparse_moe(config)
        self.mlp = build_qwen3_5_mlp(
            config,
            mapping,
            layer_id,
            quant_config,
            alt_stream,
            prefix.replace(".self_attn", ""),
            self.is_moe,
        )
        self.input_layernorm = None
        self.post_attention_layernorm = None
        self.comm_manager = CommManager(
            mapping=mapping,
            layer_id=layer_id,
            is_moe=self.is_moe,
            prev_is_moe=self.is_moe,
            dense_batch_invariant=False,
            query_sharded=False,
        )
        # FP8 prefill leaves verify overlap intact. Packed FP8 stays serial.
        self.qsa_fork = StreamFork(None if enable_fp8_attn_proj else alt_stream)
        self.indexer = None
        if getattr(config, "indexer_n_heads", None) is not None:
            from tokenspeed.runtime.layers.attention.qsa import QSAIndexer

            self.indexer = QSAIndexer(
                config=config,
                layer_id=layer_id,
                quant_config=quant_config,
                prefix=add_prefix("indexer", prefix),
                rotary_emb=self.rotary_emb,
            )
        self._init_qwen4_exp_extensions(config, mapping, layer_id, quant_config, prefix)

    def _can_overlap_qsa(
        self, hidden_states: torch.Tensor, ctx: ForwardContext
    ) -> bool:
        # Performance policy: four BF16 verify rows per request, up to BS128
        # on TP1. Other TP sizes retain the single-request policy.
        max_bs = 128 if self.attn_tp_size == 1 else 1
        return (
            self.indexer is not None
            and self.qsa_fork.aux_stream is not None
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and 1 <= ctx.bs <= max_bs
            and hidden_states.shape[0] == ctx.bs * 4
            and self.indexer.can_overlap(ctx, num_rows=hidden_states.shape[0])
        )

    def _project_attention_input(
        self, hidden_states: torch.Tensor, ctx: ForwardContext
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        if self.prefill_input is not None:
            qkv = self.prefill_input(hidden_states, ctx)
            if qkv is not None:
                return self._split_qkv(qkv)
        return self._project_qkv(hidden_states)

    def self_attention(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        ctx: ForwardContext,
    ) -> torch.Tensor:
        overlap = self._can_overlap_qsa(hidden_states, ctx)
        capturing = overlap and torch.cuda.is_current_stream_capturing()
        if overlap:
            # Project on main: GEMM providers can share stream-local workspace.
            raw_q, token_k = self.indexer._project_qk_raw(hidden_states)
            main_stream = torch.cuda.current_stream()
        with self.qsa_fork.scope(enable=overlap, overlap=True):
            if overlap:
                with self.qsa_fork.branch():
                    if not capturing:
                        for tensor in (raw_q, token_k, positions):
                            tensor.record_stream(self.qsa_fork.aux_stream)
                    selected_slots = self.indexer.forward_projected(
                        raw_q, token_k, positions, ctx
                    )
            q, k, v, gate = self._project_attention_input(hidden_states, ctx)
            if overlap:
                # Prologue remains the sole owner of head transforms and KV
                # writes. Core attention below consumes its prepared query.
                q = self.attn.prologue(q, k, v, positions, ctx).q
                k = v = None
            else:
                selected_slots = (
                    self.indexer(hidden_states, positions, ctx)
                    if self.indexer is not None
                    else None
                )
        if overlap and not capturing:
            selected_slots.record_stream(main_stream)
            ctx.attn_backend.sparse_topk.qsa_selection.selected_blocks.record_stream(
                main_stream
            )
        fuse_output_quant = self._should_fuse_output_quant(gate)
        attention_output = self._attn(
            positions,
            q,
            k,
            v,
            None if fuse_output_quant else gate,
            ctx,
            topk_indices=selected_slots,
        )
        return self._project_output(
            attention_output, gate if fuse_output_quant else None
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
        ctx: ForwardContext,
        input_ids: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None = None,
        **kwargs,
    ):
        del kwargs
        mixed, residuals = self._prepare_attention(
            hidden_states, residual, input_ids, ctx
        )
        _capture_attention_input(mixed, aux_hidden_states)
        attention_output = (
            mixed
            if ctx.forward_mode.is_idle()
            else self.self_attention(positions, mixed, ctx)
        )
        mixed, residuals = self._finish_attention(attention_output, residuals, ctx)
        return self._run_mlp(mixed, residuals, ctx)


class Qwen4ExpMonokernelLinearDecoderLayer(
    DeltaMonokernelLayer, Qwen4ExpLinearDecoderLayer
):
    """Qwen4-Exp GDN layer whose decode steps run as one monokernel launch."""


class Qwen4ExpMonokernelAttentionDecoderLayer(
    QSAMonokernelLayer, Qwen4ExpAttentionDecoderLayer
):
    """Qwen4-Exp QSA layer whose decode steps run as one monokernel launch."""


class Qwen4ExpModel(Qwen3_5ForCausalLM):
    """Qwen4-Exp decoder backbone returning logits-width and HC-width states."""

    ATTENTION_LAYER_CLS = Qwen4ExpAttentionDecoderLayer
    LINEAR_LAYER_CLS = Qwen4ExpLinearDecoderLayer
    # The layer classes with --decode-monokernel.
    MONOKERNEL_ATTENTION_LAYER_CLS = Qwen4ExpMonokernelAttentionDecoderLayer
    MONOKERNEL_LINEAR_LAYER_CLS = Qwen4ExpMonokernelLinearDecoderLayer
    # Its own forward has no final-norm tap, unlike the Qwen3.5 base loop.
    taps_final_norm_residual = False

    def decoder_layer_cls(self, layer_type: str) -> type:
        if not self._decode_monokernel():
            return super().decoder_layer_cls(layer_type)
        return {
            "attention": self.MONOKERNEL_ATTENTION_LAYER_CLS,
            "linear_attention": self.MONOKERNEL_LINEAR_LAYER_CLS,
        }[layer_type]

    def _decode_monokernel(self) -> bool:
        """Whether the layers are the monokernel classes
        (``--decode-monokernel``)."""
        return self.config.decode_monokernel

    def __init__(
        self,
        config: Qwen4ExpTextConfig,
        mapping: Mapping,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        *,
        enable_fp8_attn_proj: bool | None = None,
    ) -> None:
        super().__init__(
            config,
            mapping,
            quant_config,
            prefix,
            enable_fp8_attn_proj=enable_fp8_attn_proj,
        )
        self.norm = None
        hc_config = HyperConnectionConfig(
            hc_count=int(config.hc_count),
            hidden_size=int(config.hidden_size),
            hc_lowrank=int(config.hc_lowrank),
            rms_norm_eps=float(config.rms_norm_eps),
            params_dtype=torch.get_default_dtype(),
            hc_per_branch_norm=True,
        )
        self.hyper_connection_mixer = GatedResidualSimple(hc_config, use_combine=False)
        # The state that the monokernel layers share, set after loading by
        # enable_decode_monokernels. None with the regular layers.
        self.monokernel_state: MonokernelState | None = None
        self.qsa_indexers = tuple(
            layer.indexer
            for layer in self.layers
            if getattr(layer, "indexer", None) is not None
        )

    def _prepare_fp8_inputs(self) -> None:
        prepare = select_kernel(
            "gemm",
            "prepare_fp8_prefill",
            dense_format_signature(("x", "weight"), (torch.bfloat16, torch.bfloat16)),
        )
        for layer in self.layers:
            if isinstance(layer, Qwen4ExpLinearDecoderLayer):
                owner = layer.linear_attn
                if owner._split_in_proj:
                    raise ValueError(
                        "FP8 prefill requires a merged GDN input projection"
                    )
                linear = owner.in_proj_qkvzba
            else:
                owner = layer
                linear = layer.qkv_proj
            if (
                not isinstance(linear.quant_method, UnquantizedLinearMethod)
                or linear.weight.dtype != torch.bfloat16
                or linear.bias is not None
                or linear.gather_output
            ):
                raise ValueError(
                    "FP8 prefill requires local, bias-free BF16 projections"
                )
            owner.prefill_input = _FP8Prefill(prepare(linear.weight))

    def prepare_prefill_weights(self) -> None:
        """Prepare target-only prefill weights after checkpoint postprocessing."""
        fp8 = self.config.enable_fp8_prefill
        if (
            global_server_args_dict["numerics"] != "auto"
            or torch.are_deterministic_algorithms_enabled()
        ):
            if fp8:
                raise ValueError(
                    "FP8 prefill requires auto numerics without determinism"
                )
            return
        if fp8:
            if global_server_args_dict["batch_invariant_collectives"]:
                raise ValueError(
                    "FP8 prefill is incompatible with --batch-invariant-collectives"
                )
            self._prepare_fp8_inputs()
        sites = []
        for layer_id, layer in enumerate(self.layers):
            if layer_id and layer.can_combine_before_attention():
                sites.append(layer.attn_hyper_connection)
            sites.append(layer.mlp_hyper_connection)
        prepare_gated_residual_prefill_weights(sites)

    def _start_ple_prefetch(
        self, ple: Qwen4ExpPLELayer, input_ids: torch.Tensor, ctx: ForwardContext
    ) -> None:
        cap = BreakableCapture.current()
        if cap is not None and cap._capturing:
            cap.add_eager(lambda: ple.start_prefetch(input_ids, current_forward_ctx()))
        else:
            ple.start_prefetch(input_ids, ctx)

    @torch.no_grad()
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        ctx: ForwardContext,
        input_embeds: torch.Tensor | None = None,
        pp_proxy_tensors=None,
        input_deepstack_embeds: torch.Tensor | None = None,
    ):
        del pp_proxy_tensors
        hidden_states = (
            self.embed_tokens(input_ids) if input_embeds is None else input_embeds
        )
        rows = hidden_states.shape[0]
        if self.monokernel_state is not None:
            self.monokernel_state.start_step()
        if self.layers and self.layers[0].prefetches_ple(rows, ctx):
            self._start_ple_prefetch(self.layers[0].ple, input_ids, ctx)
        residual = None
        # EAGLE3/DFLASH taps: the attention inputs of ``layers_to_capture``.
        aux_hidden_states: list[torch.Tensor] = []
        for layer_id, layer in enumerate(self.layers):
            if layer_id + 1 < len(self.layers):
                next_layer = self.layers[layer_id + 1]
                if next_layer.prefetches_ple(rows, ctx):
                    self._start_ple_prefetch(next_layer.ple, input_ids, ctx)
            capture = layer_id in self.layers_to_capture
            hidden_states, residual = layer(
                positions=positions,
                hidden_states=hidden_states,
                residual=residual,
                ctx=ctx,
                input_ids=input_ids,
                aux_hidden_states=aux_hidden_states if capture else None,
            )
            if capture and ctx.target_capture_sink is not None:
                notify_target_capture(
                    ctx.target_capture_sink,
                    self._dflash_capture_idx_map,
                    layer_id,
                    aux_hidden_states,
                )
            if (
                input_deepstack_embeds is not None
                and input_deepstack_embeds.numel()
                and layer_id < 3
            ):
                if residual is not None:
                    hidden_states = layer.mlp_hyper_connection.combine(
                        hidden_states, residual
                    )
                    residual = None
                start = self.hidden_size * layer_id
                deepstack = input_deepstack_embeds[
                    :, start : start + self.hidden_size
                ].repeat(1, self.config.hc_count)
                hidden_states.add_(deepstack)

        if self.monokernel_state is not None:
            lm_head_input = self.monokernel_state.finish_step()
            if lm_head_input is not None:
                # The last layer's launch also ran the final mixer.
                return lm_head_input, [hidden_states]
        if self.layers and self.layers[-1].comm_manager.needs_final_all_gather():
            if residual is not None:
                hidden_states = self.layers[-1].mlp_hyper_connection.combine(
                    hidden_states, residual
                )
                residual = None
            hidden_states, _ = self.layers[-1].comm_manager.post_final_norm_comm(
                hidden_states, hidden_states, ctx
            )
        normalized = None
        if residual is not None:
            hidden_states, normalized = self.hyper_connection_mixer.combine_norm(
                hidden_states, residual
            )
        hidden_states, residuals = self.hyper_connection_mixer.mix(
            hidden_states, normalized=normalized
        )
        if self.layers_to_capture:
            return hidden_states, aux_hidden_states
        # Without taps, the MTP draft reads the HC-width state.
        return hidden_states, [residuals[0]]


def _normalize_checkpoint_name(name: str) -> str:
    if "language_model" in name:
        name = name.replace("model.language_model.", "model.")
    if ".self_attn." in name:
        name = name.replace(".self_attn", "")
    if "visual" in name:
        name = name.replace("attn.qkv.", "attn.qkv_proj.")
        name = name.replace("model.visual.", "visual.")
    return name


_PLE_SHARD_NAME = re.compile(r"^(.+)\.ngram_embedding(?:\.shard_(\d+))?\.weight$")


def _prescan_ple_scale(
    lookup: PLELookup,
    root: Path,
    resolve_shard: Callable[[str], tuple[int, int] | None],
) -> None:
    """Scan a safetensors checkpoint directory for PLE table shards.

    ``resolve_shard`` maps a checkpoint tensor name to its ``(shard index,
    split parts)`` tuple, or ``None`` for tensors outside the table. The
    per-rank absolute maximum across the matching shards feeds
    :meth:`PLELookup.set_online_scale`. Raises ``ValueError`` when ``root``
    has no standard safetensors layout or no matching PLE table.
    """
    index = root / "model.safetensors.index.json"
    if index.is_file():
        weight_map = json.loads(index.read_text())["weight_map"]
        files = {
            filename
            for name, filename in weight_map.items()
            if resolve_shard(name) is not None
        }
    elif (root / "model.safetensors").is_file():
        files = {"model.safetensors"}
    else:
        raise ValueError(
            f"Split online PLE quantization needs a standard safetensors "
            f"checkpoint in {root}"
        )

    local_amax = 0.0
    found = False
    for filename in sorted(files):
        with safe_open(root / filename, framework="pt", device="cpu") as checkpoint:
            for name in sorted(checkpoint.keys()):
                shard = resolve_shard(name)
                if shard is None:
                    continue
                found = True
                weight = checkpoint.get_slice(name)
                src, _ = lookup.shard_slices(weight.get_shape()[0], *shard)
                if src.stop > src.start:
                    local_amax = max(local_amax, lookup.shard_amax(weight[src]))
    if not found:
        raise ValueError(f"No matching PLE table in safetensors checkpoint {root}")
    lookup.set_online_scale(local_amax)


def _load_ple_weight_scale(
    module: nn.Module,
    name: str,
    loaded_weight: torch.Tensor,
) -> str | None:
    """Apply a checkpoint-wide scale for split, pre-quantized PLE shards."""

    suffix = ".ngram_embedding.weight_scale"
    if not name.endswith(suffix):
        return None
    module_name = name[: -len(suffix)]
    ple_embedding = dict(module.named_modules()).get(module_name)
    if not isinstance(ple_embedding, Qwen4ExpNGramEmbedding):
        return None
    ple_embedding.lookup.load_scale(loaded_weight)
    return f"{module_name}.lookup.ngram_embedding.weight"


def load_qwen4_exp_weights(
    module: nn.Module,
    config: Qwen4ExpTextConfig,
    mapping: Mapping,
    weights: Iterable[tuple[str, torch.Tensor]],
    *,
    quant_config: QuantizationConfig | None,
    include_visual: bool,
    remap_name: Callable[[str], str | None] | None = None,
) -> set[str]:
    """Load dense/MoE, PLE, QSA, and optional vision checkpoint tensors.

    ``quant_config`` is the module's quantization config; an AMD Quark MXFP4
    checkpoint with per-layer FP8 overrides streams through
    :func:`preprocess_mxfp4_checkpoint_weights` first (per-channel FP8 scales
    take the parameter layout).
    """

    weights = preprocess_mxfp4_checkpoint_weights(
        weights, quant_config, dequantize_mxfp4_module=lambda module: False
    )
    params = dict(module.named_parameters(remove_duplicate=False))
    buffers = dict(module.named_buffers())
    ple_modules = {
        name: child
        for name, child in module.named_modules()
        if isinstance(child, Qwen4ExpNGramEmbedding)
    }
    stacked = [
        ("qkv_proj", "q_proj", "q"),
        ("qkv_proj", "k_proj", "k"),
        ("qkv_proj", "v_proj", "v"),
        ("gate_up_proj", "gate_proj", 0),
        ("gate_up_proj", "up_proj", 1),
        # PLE fuses key_proj/value_proj into one kv_proj GEMM; route the
        # checkpoint shards to the merged parameter's row ranges.
        ("kv_proj", "key_proj", "key"),
        ("kv_proj", "value_proj", "value"),
        # The HC mix-down and inject projections share one fused GEMM; route
        # their checkpoint tensors to that parameter's row ranges.
        ("mix_inject_proj", "input_mix_weight_down", "mix"),
        ("mix_inject_proj", "block_inject_weight", "inject"),
    ]
    stacked += _gdn_in_proj_stacked_mapping(params)
    num_experts = getattr(config, "num_experts", None)
    moe_loader = None
    if num_experts is not None:
        moe_loader = build_moe_checkpoint_loader(
            params_dict=params,
            expert_schema=ExpertCheckpointSchema(
                gate_proj_name="gate_proj",
                down_proj_name="down_proj",
                up_proj_name="up_proj",
            ),
            fused_schema=ExpertCheckpointSchema(
                gate_up_fused_name="gate_up_proj",
                down_proj_name="down_proj",
            ),
            num_experts=int(num_experts),
            ep_rank=mapping.moe.ep_rank,
            ep_size=mapping.moe.ep_size,
        )
    loaded = set()
    ignored_suffixes = (
        ".bias",
        "_bias",
        ".k_scale",
        "_k_scale",
        ".v_scale",
        "_v_scale",
        ".weight_scale",
        "_weight_scale",
        ".input_scale",
        "_input_scale",
    )
    split_parts = int(getattr(config, "split_ngram_parts", 512))
    scanned = set()

    def checkpoint_shard(original_name, table_name):
        candidate = remap_name(original_name) if remap_name else original_name
        if candidate is None:
            return None
        match = _PLE_SHARD_NAME.fullmatch(_normalize_checkpoint_name(candidate))
        if match and match[1] == table_name:
            return (int(match[2]), split_parts) if match[2] else (0, 1)
        return None

    for original_name, loaded_weight in weights:
        name = original_name if remap_name is None else remap_name(original_name)
        if name is None or "rotary_emb.inv_freq" in name or "mtp" in name:
            continue
        if "visual" in name and not include_visual:
            continue
        name = _normalize_checkpoint_name(name)
        buffer_name = name.rsplit(".", 1)[-1]
        if ".ple.ple_embedding." in name and (
            buffer_name == "token_lookup" or buffer_name.startswith("hashstats_")
        ):
            continue
        if name in buffers and buffer_name in {
            "layer_multipliers",
            "ngram_heads_offsets",
            "ngram_heads_vocab_sizes",
        }:
            buffer = buffers[name]
            if buffer.shape != loaded_weight.shape:
                raise ValueError(
                    f"Shape mismatch for {name}: expected {tuple(buffer.shape)}, "
                    f"got {tuple(loaded_weight.shape)}"
                )
            buffer.copy_(loaded_weight.to(device=buffer.device, dtype=buffer.dtype))
            if buffer_name == "ngram_heads_vocab_sizes":
                owner = dict(module.named_modules())[name.rpartition(".")[0]]
                if isinstance(owner, Qwen4ExpNGramEmbedding):
                    owner.refresh_ngram_reciprocals()
            loaded.add(name)
            continue
        scale_name = _load_ple_weight_scale(module, name, loaded_weight)
        if scale_name is not None:
            loaded.add(scale_name)
            continue
        match = _PLE_SHARD_NAME.fullmatch(name)
        if match is not None:
            module_name, shard_index = match.groups()
            embedding = ple_modules.get(module_name)
            if embedding is not None:
                lookup = embedding.lookup
                shard = (int(shard_index), split_parts) if shard_index else (0, 1)
                if (
                    shard[1] > 1
                    and module_name not in scanned
                    and lookup.needs_online_quantization(loaded_weight)
                ):
                    if module._checkpoint_dir is None:
                        raise ValueError(
                            "Split online PLE quantization needs a standard "
                            "safetensors checkpoint"
                        )
                    _prescan_ple_scale(
                        lookup,
                        Path(module._checkpoint_dir),
                        lambda name, table=module_name: checkpoint_shard(name, table),
                    )
                    scanned.add(module_name)
                lookup.load_shard(
                    loaded_weight, *shard, prescanned=module_name in scanned
                )
                loaded.add(f"{module_name}.lookup.ngram_embedding.weight")
                continue
        for param_name, weight_name, shard_id in stacked:
            if weight_name not in name or "mlp.experts" in name or "visual" in name:
                continue
            mapped = name.replace(weight_name, param_name)
            if mapped not in params:
                continue
            loader = getattr(params[mapped], "weight_loader", default_weight_loader)
            loader(params[mapped], loaded_weight, shard_id)
            loaded.add(mapped)
            break
        else:
            if moe_loader is not None and moe_loader.matches(name):
                loaded.add(moe_loader.load(name, loaded_weight))
                continue
            if moe_loader is not None and moe_loader.is_expert_checkpoint_weight(name):
                continue
            if name.endswith(ignored_suffixes) and name not in params:
                continue
            if name not in params:
                logger.warning(f"Qwen4-Exp parameter {name!s} was not found")
                continue
            loader = getattr(params[name], "weight_loader", default_weight_loader)
            loader(params[name], loaded_weight)
            loaded.add(name)
    for embedding in ple_modules.values():
        table = embedding.lookup.shared_table
        if table is not None:
            table.publish()
    return loaded


class _Qwen4ExpTargetMixin:
    """Shared target weight and EAGLE3/DFLASH tap handling.

    A checkpoint names target layer ``i``; its tap is the attention input of
    layer ``i + 1`` (``_capture_attention_input``). The last layer has no
    next attention input, so it cannot be named.
    """

    supports_aux_capture = True

    def weight_update_rejection(self, *, distributed: bool) -> str | None:
        if self.model is not None and self.model.config.enable_fp8_prefill:
            return (
                "FP8 prefill uses a frozen projection copy. Restart to change weights."
            )
        return super().weight_update_rejection(distributed=distributed)

    def require_aux_capture(self) -> None:
        super().require_aux_capture()
        # The decode monokernels run whole layers in one launch and hand over
        # no attention input.
        if self.model._decode_monokernel():
            raise NotImplementedError(
                "Qwen4-Exp aux hidden-state capture (EAGLE3/DFLASH) does not "
                "support --decode-monokernel"
            )

    def _capture_indices(self, draft: str, layer_ids: list[int]) -> list[int]:
        num_layers = len(self.model.layers)
        invalid = [val for val in layer_ids if val + 1 >= num_layers]
        if invalid:
            raise ValueError(
                "Qwen4-Exp taps layer i + 1's attention input for target layer "
                f"i; got ids {invalid} for {num_layers} target layers."
            )
        return super()._capture_indices(draft, layer_ids)


class Qwen4ExpForCausalLM(_Qwen4ExpTargetMixin, BaseCausalLM):
    """Text-only Qwen4-Exp entry class."""

    supports_packed_verify = False

    bind_checkpoint_dir = bind_checkpoint_dir
    model_cls = Qwen4ExpModel

    def __init__(
        self,
        config,
        mapping: Mapping,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        text_config = getattr(config, "text_config", config)
        super().__init__(text_config, mapping, quant_config, prefix)
        self._checkpoint_dir: str | None = None

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        return load_qwen4_exp_weights(
            self,
            self.config,
            self.mapping,
            weights,
            quant_config=self.quant_config,
            include_visual=False,
        )

    def post_quant_warmup(self) -> None:
        self.model.prepare_prefill_weights()
        _warmup_qwen4_kernels(self.model)
        enable_decode_monokernels(self.model)

    @classmethod
    def get_model_config_for_expert_location(cls, config):
        config = getattr(config, "text_config", config)
        if getattr(config, "num_experts", None) is None:
            return None
        return ModelConfigForExpertLocation(
            num_layers=config.num_hidden_layers,
            num_logical_experts=config.num_experts,
            num_groups=None,
        )


class Qwen4ExpForConditionalGeneration(
    _Qwen4ExpTargetMixin, Qwen3_5ForConditionalGeneration
):
    """Multimodal Qwen4-Exp entry class using the Qwen3.5 vision tower."""

    bind_checkpoint_dir = bind_checkpoint_dir
    model_cls = Qwen4ExpModel

    def __init__(
        self,
        config: Qwen4ExpConfig,
        mapping: Mapping,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        is_multimodal_active: bool = True,
        mm_attention_backend: str | None = None,
    ) -> None:
        super().__init__(
            config,
            mapping,
            quant_config,
            prefix,
            is_multimodal_active,
            mm_attention_backend,
        )
        self._checkpoint_dir: str | None = None

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        return load_qwen4_exp_weights(
            self,
            self.config,
            self.mapping,
            weights,
            quant_config=self.quant_config,
            include_visual=self.is_multimodal_active,
        )

    def post_quant_warmup(self) -> None:
        self.model.prepare_prefill_weights()
        _warmup_qwen4_kernels(self.model)
        enable_decode_monokernels(self.model)

    @classmethod
    def get_model_config_for_expert_location(cls, config):
        return Qwen4ExpForCausalLM.get_model_config_for_expert_location(config)


class Qwen4MoeForCausalLM(Qwen4ExpForCausalLM):
    """Text-only entry for Qwen4 MoE checkpoints."""


class Qwen4MoeForConditionalGeneration(Qwen4ExpForConditionalGeneration):
    """Multimodal entry for Qwen4 MoE checkpoints."""


EntryClass = [
    Qwen4ExpForConditionalGeneration,
    Qwen4ExpForCausalLM,
    Qwen4MoeForConditionalGeneration,
    Qwen4MoeForCausalLM,
]
