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

"""Qwen4-Exp multi-token-prediction draft model."""

from __future__ import annotations

import copy
import re
from collections.abc import Iterable, Iterator
from typing import Any

import torch
from tokenspeed_kernel.ops.activation.triton import sigmoid_mul
from tokenspeed_kernel.ops.model.qwen4_exp.monokernel import (
    qwen4_exp_mtp_fuse_inputs,
    select_qwen4_exp_mtp_fuse_inputs_kernel,
)
from tokenspeed_kernel.ops.model.qwen4_exp.monokernel.triton import (
    MTP_FUSE_INPUTS_MAX_ROWS,
)
from torch import nn

from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.execution.context import (
    ForwardContext,
    report_collective_sizing,
)
from tokenspeed.runtime.layers.dense.fp8_weight_only import Fp8WeightOnlyLMHead
from tokenspeed.runtime.layers.dense.unquant import UnquantizedLinearMethod
from tokenspeed.runtime.layers.layernorm import GemmaRMSNorm
from tokenspeed.runtime.layers.linear import LinearBase, ReplicatedLinear
from tokenspeed.runtime.layers.logits_processor import LogitsMetadata, LogitsProcessor
from tokenspeed.runtime.layers.quantization.base_config import QuantizationConfig
from tokenspeed.runtime.layers.quantization.mxfp4 import (
    Mxfp4Config,
    quantize_bf16_to_mxfp4,
)
from tokenspeed.runtime.layers.quantization.utils import (
    should_exclude_quant_module,
    should_ignore_quant_layer,
)
from tokenspeed.runtime.layers.vocab_parallel_embedding import ParallelLMHead
from tokenspeed.runtime.model_loader.weight_utils import bind_checkpoint_dir
from tokenspeed.runtime.models.qwen4_exp import (
    Qwen4ExpAttentionDecoderLayer,
    Qwen4ExpModel,
    _warmup_qwen4_kernels,
    load_qwen4_exp_weights,
)
from tokenspeed.runtime.models.qwen4_exp_monokernel import (
    QSAMonokernelLayer,
    enable_decode_monokernels,
)
from tokenspeed.runtime.utils import add_prefix
from tokenspeed.runtime.utils.tensor import select_rows

# The draft's embedding input projection, BF16 in every Quark export.
_MTP_FC_EMBEDDING = "mtp.fc_embedding"


def _resolve_mtp_quant_config(
    quant_config: QuantizationConfig | None,
) -> QuantizationConfig | None:
    if quant_config is None:
        return None
    if should_exclude_quant_module("mtp.layers.0", quant_config.exclude_modules):
        return None
    if (
        not isinstance(quant_config, Mxfp4Config)
        or quant_config.quant_method != "quark"
    ):
        return quant_config
    # AMD Quark expands an ``mtp.*`` exclusion into the MTP layer's linear
    # module names only; its fused routed experts (and ``fc_embedding``) are
    # left out of the list but stay BF16 as well.
    if all(
        should_ignore_quant_layer(f"mtp.layers.0.{module}", quant_config.ignored_layers)
        for module in (
            "self_attn.qkv_proj",
            "self_attn.o_proj",
            "mlp.shared_expert.gate_up_proj",
            "mlp.shared_expert.down_proj",
        )
    ):
        return None
    # A quantized MTP layer (e.g. FP8 attention and MXFP4 experts) keeps the
    # draft's input projection BF16, but Quark leaves ``fc_embedding`` out of
    # the exclude list; exclude it here so it does not load as MXFP4.
    if should_ignore_quant_layer(_MTP_FC_EMBEDDING, quant_config.ignored_layers):
        return quant_config
    draft_config = copy.copy(quant_config)
    draft_config.ignored_layers = [*quant_config.ignored_layers, _MTP_FC_EMBEDDING]
    return draft_config


# The MTP layer's MoE block. The draft's MXFP4 expert config quantizes its
# routed experts (the block itself) and its shared expert's two projections,
# as the target's layers hold theirs.
_MTP_MOE_PREFIX = "mtp.layers.0.mlp"
_MTP_MXFP4_MODULES = (
    _MTP_MOE_PREFIX,
    f"{_MTP_MOE_PREFIX}.shared_expert.gate_up_proj",
    f"{_MTP_MOE_PREFIX}.shared_expert.down_proj",
)
# A routed or shared expert projection of the MTP layer in the checkpoint.
_MTP_EXPERT_WEIGHT = re.compile(
    r"mtp\.layers\.0\.mlp\.(experts\.\d+|shared_expert)"
    r"\.(gate|up|down)_proj\.weight"
)


def _mtp_mxfp4_experts_config(quant_config: QuantizationConfig | None) -> Mxfp4Config:
    """The quantization config of a draft whose BF16 routed and shared
    experts quantize to MXFP4 at load (``--speculative-draft-moe-quantization
    mxfp4``).

    It is the target's Quark MXFP4 scheme (weights and, when the target has
    them, dynamic MXFP4 or FP8 activations), with every module but the MTP
    layer's MoE block and its shared expert ignored: the experts take the
    target's MXFP4 MoE kernels (and its decode monokernel, which reads MXFP4
    routed experts next to an MXFP4 shared expert), and every other draft
    module stays BF16 as the checkpoint holds it.
    """
    if (
        not isinstance(quant_config, Mxfp4Config)
        or quant_config.quant_method != "quark"
        or _resolve_mtp_quant_config(quant_config) is not None
    ):
        raise ValueError(
            "--speculative-draft-moe-quantization mxfp4 needs an AMD Quark MXFP4 "
            "target whose checkpoint keeps the MTP layer BF16, got "
            f"{type(quant_config).__name__}"
        )
    return Mxfp4Config(
        ignored_layers=[
            f"re:(?!({'|'.join(re.escape(m) for m in _MTP_MXFP4_MODULES)})$)"
        ],
        is_checkpoint_mxfp4_serialized=True,
        is_w4a8_fp8=quant_config.is_w4a8_fp8,
        use_dynamic_mxfp4_activations=quant_config.use_dynamic_mxfp4_activations,
        quant_method=quant_config.quant_method,
        fp8_layer_patterns=[],
        fp8_table_patterns=[],
    )


def _draft_quant_config(
    quant_config: QuantizationConfig | None, moe_quantization: str
) -> QuantizationConfig | None:
    """The MTP draft's quantization config under
    ``--speculative-draft-moe-quantization`` (``moe_quantization``)."""
    if moe_quantization == "none":
        return _resolve_mtp_quant_config(quant_config)
    if moe_quantization == "mxfp4":
        return _mtp_mxfp4_experts_config(quant_config)
    raise ValueError(f"unknown draft MoE quantization {moe_quantization!r}")


def quantize_mtp_experts_to_mxfp4(
    weights: Iterable[tuple[str, torch.Tensor]], device: torch.device
) -> Iterator[tuple[str, torch.Tensor]]:
    """Serialize the MTP layer's BF16 routed and shared experts as MXFP4 in
    the stream.

    Each expert projection's ``weight`` becomes the packed E2M1 codes and a
    ``weight_scale`` of E8M0 exponents, as the target's Quark experts are
    stored (:func:`quantize_bf16_to_mxfp4`), so the MoE loader takes them like
    the target's. Every other tensor passes through.

    Args:
        weights: The checkpoint's ``(name, tensor)`` stream.
        device: Where to quantize.
    """
    for name, weight in weights:
        if _MTP_EXPERT_WEIGHT.fullmatch(name) is None:
            yield name, weight
            continue
        if weight.dtype != torch.bfloat16:
            raise ValueError(
                f"{name}: MXFP4 draft experts quantize the BF16 checkpoint "
                f"weights, got {weight.dtype}"
            )
        packed, scales = quantize_bf16_to_mxfp4(weight.to(device))
        yield name, packed
        yield f"{name}_scale", scales


def _check_only_experts_quantized(model: nn.Module) -> None:
    """Fail unless the MXFP4 expert config left every dense linear but the
    shared expert's projections BF16."""
    shared = tuple(
        module.removeprefix(_MTP_MOE_PREFIX) for module in _MTP_MXFP4_MODULES[1:]
    )
    quantized = [
        name
        for name, module in model.named_modules()
        if isinstance(module, LinearBase)
        and not isinstance(module.quant_method, UnquantizedLinearMethod)
        and not name.endswith(shared)
    ]
    if quantized:
        raise RuntimeError(
            "the MXFP4 draft expert config quantized dense draft modules "
            f"{quantized}; only the routed and shared experts take MXFP4"
        )


def _mtp_index_sharing_enabled(config) -> bool:
    text_config = getattr(config, "text_config", config)
    return bool(getattr(text_config, "index_share_for_mtp_iteration", False))


def _build_mtp_lm_head(config, mapping: Mapping, quant_config, prefix: str):
    if mapping.attn.has_dp and not mapping.lm_head.has_tp:
        return ReplicatedLinear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("model.shared_head.head", prefix),
        )
    return ParallelLMHead(
        config.vocab_size,
        config.hidden_size,
        quant_config=quant_config,
        prefix=add_prefix("model.shared_head.head", prefix),
        tp_rank=mapping.lm_head.tp_rank,
        tp_size=mapping.lm_head.tp_size,
        tp_group=mapping.lm_head.tp_group,
    )


class Qwen4ExpDraftAttentionDecoderLayer(Qwen4ExpAttentionDecoderLayer):
    """Qwen4-Exp draft attention that removes dead catch-up rows on step zero."""

    def _attn(
        self,
        positions: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        gate: torch.Tensor | None,
        ctx: ForwardContext,
        *,
        topk_indices: torch.Tensor | None,
    ) -> torch.Tensor:
        if ctx.draft_narrowing is None:
            return super()._attn(
                positions, q, k, v, gate, ctx, topk_indices=topk_indices
            )
        rows = ctx.gather_ids
        live_gate = None if gate is None else select_rows(gate, rows)
        if topk_indices is None:
            output = self.attn.attend_live_rows(q, k, v, positions, ctx)
            if live_gate is not None:
                sigmoid_mul(output, live_gate)
            return output
        # Sparse QSA attends the live rows in the round's own mode, and gates
        # them where it stores the output.
        ctx.draft_narrowing.publish_accepted_prefix()
        q = self.attn.prologue(q, k, v, positions, ctx).q
        return self.attn(
            select_rows(q, rows),
            k=None,
            v=None,
            positions=None,
            ctx=ctx,
            topk_indices=select_rows(topk_indices, rows),
            sigmoid_output_gate=live_gate,
        )

    def write_kv(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        locations: tuple[torch.Tensor, ...],
        ctx: ForwardContext,
    ) -> None:
        """The layer up to its prologue: write each row's K/V and index key."""
        slots, *index = locations
        mixed, _ = self._prepare_attention(hidden_states, None, input_ids, ctx)
        q, k, v, _ = self._project_qkv(mixed)
        self.attn.write_kv_at(q, k, v, positions, slots, ctx)
        if self.indexer is not None:
            self.indexer.write_split_keys(
                mixed, positions, tuple(index), ctx.token_to_kv_pool
            )

    def forward(self, *args, **kwargs):
        ctx = kwargs["ctx"]
        hidden_states = kwargs["hidden_states"]
        input_ids = kwargs["input_ids"]
        mixed, residuals = self._prepare_attention(
            hidden_states, kwargs["residual"], input_ids, ctx
        )
        attention_output = (
            mixed
            if ctx.forward_mode.is_idle()
            else self.self_attention(kwargs["positions"], mixed, ctx)
        )
        if ctx.draft_narrowing is not None and not ctx.forward_mode.is_idle():
            residuals = tuple(select_rows(value, ctx.gather_ids) for value in residuals)
        mixed, residuals = self._finish_attention(attention_output, residuals, ctx)
        return self._run_mlp(mixed, residuals, ctx)


class Qwen4ExpMonokernelDraftAttentionDecoderLayer(
    QSAMonokernelLayer, Qwen4ExpDraftAttentionDecoderLayer
):
    """The MTP draft's QSA layer whose decode steps run as one monokernel
    launch."""


class Qwen4ExpDraftModel(Qwen4ExpModel):
    ATTENTION_LAYER_CLS = Qwen4ExpDraftAttentionDecoderLayer
    MONOKERNEL_ATTENTION_LAYER_CLS = Qwen4ExpMonokernelDraftAttentionDecoderLayer

    def _decode_monokernel(self) -> bool:
        # Draft steps that reuse the first step's top-k keep the regular
        # layer: the monokernel selects its own top-k.
        return super()._decode_monokernel() and not _mtp_index_sharing_enabled(
            self.config
        )

    def __init__(self, config, mapping, quant_config=None, prefix: str = ""):
        if config.num_hidden_layers != 1:
            raise ValueError("Qwen4-Exp MTP requires exactly one decoder layer")
        super().__init__(
            config, mapping, quant_config, prefix, enable_fp8_attn_proj=False
        )


class Qwen4ExpForCausalLMNextN(nn.Module):
    """One-layer Qwen4-Exp MTP head used by TokenSpeed's MTP drafter."""

    bind_checkpoint_dir = bind_checkpoint_dir
    compute_dsa_topk_first_step = True
    # Later steps use draft-owned inputs, QSA indices and cache metadata.
    supports_draft_overlap = True

    def __init__(
        self,
        config,
        mapping: Mapping,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self._checkpoint_dir: str | None = None
        config = copy.deepcopy(getattr(config, "text_config", config))
        # --speculative-draft-moe-quantization, declared on every draft config.
        self.moe_quantization: str = config.draft_moe_quantization
        quant_config = _draft_quant_config(quant_config, self.moe_quantization)
        config.num_hidden_layers = 1
        config.layer_types = ["full_attention"]
        config.ple_layer_ids = []
        self.config = config
        self.index_share_for_mtp_iteration = _mtp_index_sharing_enabled(config)
        self.mapping = mapping
        self.quant_config = quant_config
        self.hidden_size = int(config.hidden_size)
        self.hc_count = int(config.hc_count)

        self.pre_fc_norm_embedding = GemmaRMSNorm(
            self.hidden_size, eps=config.rms_norm_eps
        )
        self.pre_fc_norm_hidden = GemmaRMSNorm(
            self.hidden_size * self.hc_count, eps=config.rms_norm_eps
        )
        self.fc_embedding = ReplicatedLinear(
            self.hidden_size,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("mtp.fc_embedding", prefix),
        )
        self.fc_hidden = ReplicatedLinear(
            self.hidden_size,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("mtp.fc_hidden", prefix),
        )
        self.model = Qwen4ExpDraftModel(
            config,
            mapping,
            quant_config,
            prefix=add_prefix("mtp", prefix),
        )
        for indexer in self.model.qsa_indexers:
            indexer.share_topk_for_mtp_iteration = self.index_share_for_mtp_iteration
        if self.moe_quantization != "none":
            _check_only_experts_quantized(self)
        self.lm_head = _build_mtp_lm_head(config, mapping, quant_config, prefix)
        # Set by post_quant_warmup when the draft layer runs the decode
        # monokernel: the kernel that runs _fuse_inputs in one launch for a
        # decode step's rows.
        self.fuse_inputs_kernel: Any | None = None
        self.logits_processor = LogitsProcessor(
            config,
            skip_all_gather=mapping.attn.has_dp,
            tp_rank=mapping.lm_head.tp_rank,
            tp_size=mapping.lm_head.tp_size,
            tp_group=mapping.lm_head.tp_group,
            do_argmax=True,
            attn_tp_size=mapping.attn.tp_size,
            dp_lm_head_tp=mapping.attn.has_dp and mapping.lm_head.has_tp,
        )

    def get_hot_token_id(self):
        return None

    def post_quant_warmup(self) -> None:
        _warmup_qwen4_kernels(self.model)
        # The draft layer is a monokernel layer unless the draft steps reuse
        # the first step's top-k (Qwen4ExpDraftModel._decode_monokernel).
        enable_decode_monokernels(self.model)
        if self.model.monokernel_state is not None and self._can_fuse_inputs():
            self.fuse_inputs_kernel = select_qwen4_exp_mtp_fuse_inputs_kernel(
                MTP_FUSE_INPUTS_MAX_ROWS
            )

    def _can_fuse_inputs(self) -> bool:
        """Whether the fused input kernel reads this model's weights as they are:
        4 streams, an unsharded embedding and BF16 linears without
        quantization."""
        linears = (self.fc_embedding, self.fc_hidden)
        return (
            self.hc_count == 4
            and self.model.embed_tokens.tp_size == 1
            and all(
                linear.weight.dtype == torch.bfloat16
                and linear.weight.shape == (self.hidden_size, self.hidden_size)
                for linear in linears
            )
        )

    def get_embed_and_head(self):
        return self.model.embed_tokens.weight, self.lm_head.weight

    def set_embed_and_head_module(
        self, embed: torch.Tensor, lm_head: nn.Module
    ) -> None:
        """Share the target head's weights, quantization method and scales together."""
        del self.model.embed_tokens.weight
        self.model.embed_tokens.weight = embed
        self.lm_head = lm_head
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    def quantize_lm_head(self, quantization: str) -> None:
        """Project the draft steps through a quantized copy of the shared head.

        Under ``--speculative-draft-lm-head-quantization fp8_weight_only``,
        called once after the target shares its head
        (``set_embed_and_head_module``): the draft's head becomes a
        weight-only FP8 copy of it (half the bytes each draft step streams),
        and the target's verify keeps the 16-bit head.

        Args:
            quantization: The flag's value, ``fp8_weight_only``.
        """
        if quantization != "fp8_weight_only":
            raise ValueError(f"unknown draft LM head quantization {quantization!r}")
        self.lm_head = Fp8WeightOnlyLMHead(self.lm_head)

    def set_embed_and_head(self, embed, head):
        del self.model.embed_tokens.weight
        del self.lm_head.weight
        self.model.embed_tokens.weight = embed
        self.lm_head.weight = head
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    @staticmethod
    def prepare_dsa_topk_for_mtp_decode(
        dsa_topk: tuple[Any | None, Any | None],
        gather_ids: torch.Tensor,
        *,
        num_prefill_rows: int = 0,
    ) -> tuple[Any | None, Any | None]:
        """Select one target-aligned QSA physical-slot row per draft request."""

        del num_prefill_rows
        prefill_topk, decode_topk = dsa_topk
        if decode_topk is None or decode_topk.shape[0] == 0:
            return dsa_topk
        return prefill_topk, select_rows(decode_topk, gather_ids)

    def begin_split_round(
        self, ctx: ForwardContext, rows: int
    ) -> tuple[torch.Tensor, ...]:
        """Start a split round: each row's K/V slot and index-key locations."""
        layer = self.model.layers[0]
        slots = ctx.attn_backend.padded_write_locations(
            layer.attn, ctx.forward_mode, rows
        )
        if layer.indexer is None:
            return (slots,)
        return (slots, *layer.indexer.split_round_locations(ctx, rows))

    @torch.no_grad()
    def write_draft_kv(
        self,
        ctx: ForwardContext,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        captured_hidden_states: torch.Tensor,
        locations: tuple[torch.Tensor, ...],
    ) -> None:
        """Step 0 over every row up to its prologue: write its K/V and index key."""
        fused = self._fuse_inputs(
            self.model.embed_tokens(input_ids), captured_hidden_states
        )
        self.model.layers[0].write_kv(positions, fused, input_ids, locations, ctx)

    def _fuse_inputs(
        self, input_embeds: torch.Tensor, captured_hidden_states: torch.Tensor
    ) -> torch.Tensor:
        embedded = self.pre_fc_norm_embedding(input_embeds)
        embedded, _ = self.fc_embedding(embedded)
        streams = self.pre_fc_norm_hidden(captured_hidden_states).unflatten(
            -1, (self.hc_count, self.hidden_size)
        )
        # One projection row per residual stream. The GEMM registry selects its
        # decode kernels for a 2-D activation only; a 3-D one reaches hipBLASLt.
        hidden, _ = self.fc_hidden(streams.flatten(0, 1))
        hidden = hidden.unflatten(0, streams.shape[:2])
        return (hidden + embedded.unsqueeze(-2)).flatten(-2)

    @torch.no_grad()
    def forward(
        self,
        ctx: ForwardContext,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        input_embeds: torch.Tensor | None = None,
        captured_hidden_states: torch.Tensor | None = None,
        **kwargs,
    ):
        del kwargs
        if captured_hidden_states is None and not ctx.forward_mode.is_idle():
            raise ValueError("Qwen4-Exp MTP requires captured HC hidden states")
        if ctx.forward_mode.is_idle():
            fused = self.model.embed_tokens.weight.new_empty(
                (0, self.hc_count * self.hidden_size)
            )
        else:
            if input_embeds is not None:
                raise ValueError("Qwen4-Exp MTP does not accept input_embeds")
            rows = input_ids.shape[0]
            if (
                self.fuse_inputs_kernel is not None
                and ctx.forward_mode.is_decode()
                and rows <= MTP_FUSE_INPUTS_MAX_ROWS
            ):
                # A decode step's rows: the norms, linears and stream add in
                # one launch (the same math as _fuse_inputs).
                fused = captured_hidden_states.new_empty(
                    rows, self.hc_count * self.hidden_size
                )
                qwen4_exp_mtp_fuse_inputs(
                    self.fuse_inputs_kernel,
                    input_ids,
                    self.model.embed_tokens.weight,
                    captured_hidden_states.contiguous(),
                    self.pre_fc_norm_embedding.weight,
                    self.pre_fc_norm_hidden.weight,
                    self.fc_embedding.weight,
                    self.fc_hidden.weight,
                    self.pre_fc_norm_embedding.variance_epsilon,
                    fused,
                )
            else:
                fused = self._fuse_inputs(
                    self.model.embed_tokens(input_ids), captured_hidden_states
                )
        with report_collective_sizing(ctx, ctx.bs, ctx.global_bs):
            try:
                hidden_states, aux_hidden_states = self.model(
                    input_ids,
                    positions,
                    ctx,
                    input_embeds=fused,
                )
            finally:
                if ctx.draft_narrowing is not None:
                    # Later draft steps carry physical slots through decode.
                    ctx.attn_backend.sparse_topk.clear_qsa()
            # The first draft step narrows verify rows to one per request.
            # Keep that row table active through the cross-DP head exchange.
            return self.logits_processor(
                input_ids,
                hidden_states,
                self.lm_head,
                LogitsMetadata.from_forward_context(ctx),
                aux_hidden_states,
            )

    def checkpoint_weight_name_filter(self, name: str) -> bool:
        return "mtp" in name or "shared_head" in name

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        def remap(name):
            if not self.checkpoint_weight_name_filter(name):
                return None
            if name.startswith(
                (
                    "mtp.fc_embedding.",
                    "mtp.fc_hidden.",
                    "mtp.pre_fc_norm_embedding.",
                    "mtp.pre_fc_norm_hidden.",
                )
            ):
                return name.replace("mtp.", "", 1)
            if "shared_head" in name:
                return "lm_head.weight"
            return name.replace("mtp.", "model.", 1)

        if self.moe_quantization == "mxfp4":
            weights = quantize_mtp_experts_to_mxfp4(
                weights, self.model.layers[0].mlp.experts.w13_weight.device
            )
        return load_qwen4_exp_weights(
            self,
            self.config,
            self.mapping,
            weights,
            quant_config=self.quant_config,
            include_visual=False,
            remap_name=remap,
        )


EntryClass = [Qwen4ExpForCausalLMNextN]
