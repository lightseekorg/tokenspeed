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

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel.ops.activation.triton import sigmoid_mul
from torch import nn

from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.execution.context import (
    ForwardContext,
    report_collective_sizing,
)
from tokenspeed.runtime.layers.layernorm import GemmaRMSNorm
from tokenspeed.runtime.layers.linear import ReplicatedLinear
from tokenspeed.runtime.layers.logits_processor import LogitsMetadata, LogitsProcessor
from tokenspeed.runtime.layers.moe import (
    ExpertCheckpointSchema,
    build_moe_checkpoint_loader,
)
from tokenspeed.runtime.layers.quantization.base_config import QuantizationConfig
from tokenspeed.runtime.layers.quantization.utils import (
    should_exclude_quant_module,
    should_ignore_quant_layer,
)
from tokenspeed.runtime.layers.vocab_parallel_embedding import ParallelLMHead
from tokenspeed.runtime.model_loader.weight_utils import default_weight_loader
from tokenspeed.runtime.models.base.causal_lm import tied_lm_head_logits_processor
from tokenspeed.runtime.models.qwen3_5 import (
    Qwen3_5AttentionDecoderLayer,
    Qwen3_5ForCausalLM,
)
from tokenspeed.runtime.utils import add_prefix

if TYPE_CHECKING:
    from tokenspeed.runtime.configs.protocols import ConfigLike as PretrainedConfig


logger = logging.getLogger(__name__)


def _resolve_mtp_quant_config(
    quant_config: QuantizationConfig | None,
) -> QuantizationConfig | None:
    # ModelOpt recipes may leave the MTP subtree unquantized even when the
    # target model is NVFP4. Honor that checkpoint contract during construction.
    if quant_config is not None and should_exclude_quant_module(
        "mtp.layers.0", quant_config.exclude_modules
    ):
        return None
    # AMD Quark lists the MTP layer's excluded linears in ignored_layers.
    if quant_config is not None and all(
        should_ignore_quant_layer(f"mtp.layers.0.{module}", quant_config.ignored_layers)
        for module in (
            "self_attn.qkv_proj",
            "self_attn.o_proj",
            "mlp.gate_up_proj",
            "mlp.down_proj",
        )
    ):
        return None
    return quant_config


class Qwen3_5DraftAttentionDecoderLayer(Qwen3_5AttentionDecoderLayer):
    """NextN draft variant: skip dead catch-up rows on the first draft step.

    On the first draft step the prologue writes the full ``N`` KV rows from the
    just-drafted tokens, then attention runs in DECODE mode with ``q`` sliced to
    ``bs``. Multi-step decode delegates to base.

    MIXED catch-up requires a backend that populates a decode-slot metadata
    under EXTEND/MIXED at draft init (e.g. trtllm-mha); MHA-family backends
    that assert ``not is_mixed()`` at metadata init are not supported.
    """

    def _attn(
        self,
        positions: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        gate: torch.Tensor | None,
        ctx: ForwardContext,
    ) -> torch.Tensor:
        if ctx.draft_narrowing is None:
            return super()._attn(positions, q, k, v, gate, ctx)
        attn_output = self.attn.attend_live_rows(q, k, v, positions, ctx)
        if gate is not None:
            sigmoid_mul(attn_output, gate.index_select(0, ctx.gather_ids))
        return attn_output

    def _maybe_narrow_residual(
        self,
        residual: torch.Tensor,
        ctx: ForwardContext,
    ) -> torch.Tensor:
        if ctx.draft_narrowing is None or ctx.forward_mode.is_idle():
            return residual
        return residual.index_select(0, ctx.gather_ids)

    def write_kv(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        slots: torch.Tensor,
        ctx: ForwardContext,
    ) -> None:
        """The layer up to its attention prologue: write each row's K/V to ``slots``."""
        # The layer's input norm as forward opens it without a residual.
        hidden_states, _ = self.comm_manager.input_reduce_norm(
            hidden_states, None, ctx=None
        )
        hidden_states = self.comm_manager.pre_attn_comm(hidden_states, ctx)
        q, k, v, _ = self._project_qkv(hidden_states)
        self.attn.write_kv_at(q, k, v, positions, slots, ctx)


class Qwen3_5DraftForCausalLM(Qwen3_5ForCausalLM):
    """Causal LM with the draft-variant attention layer injected.

    Restricted to single-layer drafts: the narrowing happens once, at this
    layer's attention, so a second layer would receive the already-narrowed
    ``[bs, H]`` rows.
    """

    ATTENTION_LAYER_CLS: type = Qwen3_5DraftAttentionDecoderLayer

    def __init__(
        self,
        config,
        mapping,
        quant_config=None,
        prefix: str = "",
    ) -> None:
        if config.num_hidden_layers != 1:
            raise ValueError(
                "Qwen3_5DraftForCausalLM requires num_hidden_layers == 1 "
                f"(got {config.num_hidden_layers}); the draft row narrowing "
                "happens once, at the single layer's attention."
            )
        super().__init__(
            config,
            mapping,
            quant_config=quant_config,
            prefix=prefix,
            enable_fp8_attn_proj=False,
        )


class Qwen3_5ForConditionalGenerationNextN(nn.Module):
    def __init__(
        self,
        config: PretrainedConfig,
        mapping: Mapping,
        quant_config=None,
        prefix: str = "",
    ) -> None:
        nn.Module.__init__(self)

        if hasattr(config, "text_config"):
            config = config.text_config

        quant_config = _resolve_mtp_quant_config(quant_config)

        self.config = config
        self.mapping = mapping
        self.quant_config = quant_config

        self.fc = nn.Linear(2 * config.hidden_size, config.hidden_size, bias=False)
        RMSNorm_cls = GemmaRMSNorm
        self.pre_fc_norm_embedding = RMSNorm_cls(
            config.hidden_size, config.rms_norm_eps
        )
        self.pre_fc_norm_hidden = RMSNorm_cls(config.hidden_size, config.rms_norm_eps)
        config.num_hidden_layers = 1
        config.full_attention_interval = 1
        self.model = Qwen3_5DraftForCausalLM(
            config,
            mapping=self.mapping,
            quant_config=quant_config,
            prefix=add_prefix("mtp", prefix),
        )

        if config.tie_word_embeddings:
            self.lm_head = self.model.embed_tokens
        else:
            if self.mapping.attn.has_dp and not self.mapping.lm_head.has_tp:
                self.lm_head = ReplicatedLinear(
                    config.hidden_size,
                    config.vocab_size,
                    bias=False,
                    quant_config=quant_config,
                    prefix=add_prefix("lm_head", prefix),
                )
            else:
                self.lm_head = ParallelLMHead(
                    config.vocab_size,
                    config.hidden_size,
                    quant_config=quant_config,
                    tp_rank=self.mapping.lm_head.tp_rank,
                    tp_size=self.mapping.lm_head.tp_size,
                    tp_group=self.mapping.lm_head.tp_group,
                    prefix=add_prefix("lm_head", prefix),
                )

        if config.tie_word_embeddings:
            self.logits_processor = tied_lm_head_logits_processor(
                LogitsProcessor, config, self.mapping, do_argmax=True
            )
        else:
            # The shared target head follows mapping.lm_head. Under attention DP
            # its replicated vocabulary can differ from the attention TP layout.
            self.logits_processor = LogitsProcessor(
                config,
                skip_all_gather=self.mapping.attn.has_dp,
                tp_rank=self.mapping.lm_head.tp_rank,
                tp_size=self.mapping.lm_head.tp_size,
                tp_group=self.mapping.lm_head.tp_group,
                do_argmax=True,
                attn_tp_size=self.mapping.attn.tp_size,
                dp_lm_head_tp=self.mapping.attn.has_dp and self.mapping.lm_head.has_tp,
            )

    def get_hot_token_id(self):
        return None

    def get_embed_and_head(self):
        return self.model.embed_tokens.weight, self.lm_head.weight

    def set_embed_and_head(self, embed, head):
        del self.model.embed_tokens.weight
        if not self.config.tie_word_embeddings:
            del self.lm_head.weight

        self.model.embed_tokens.weight = embed
        self.lm_head.weight = head
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    def set_embed_and_head_module(
        self, embed: torch.Tensor, lm_head: nn.Module
    ) -> None:
        del self.model.embed_tokens.weight
        self.model.embed_tokens.weight = embed
        self.lm_head = lm_head
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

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
        if captured_hidden_states is None and not ctx.forward_mode.is_idle():
            raise ValueError("Qwen3.5 MTP requires captured_hidden_states.")

        if ctx.forward_mode.is_idle():
            # IDLE forward: skip MTP-specific ops, just run the inner model
            # for NCCL collective participation.
            hidden_states = torch.zeros(
                0,
                self.config.hidden_size * 2,
                device=input_ids.device,
                dtype=self.model.embed_tokens.weight.dtype,
            )
        else:
            if input_embeds is not None:
                raise ValueError("input_embeds is not supported for nextn forward.")
            input_embeds = self.model.embed_tokens(input_ids)
            hidden_states = captured_hidden_states
            input_embeds = self.pre_fc_norm_embedding(input_embeds)
            hidden_states = self.pre_fc_norm_hidden(hidden_states)
            hidden_states = torch.cat([input_embeds, hidden_states], dim=-1)

        hidden_states = self.fc(hidden_states)

        with report_collective_sizing(ctx, ctx.bs, ctx.global_bs):
            hidden_states, _ = self.model(
                input_ids,
                positions,
                ctx,
                input_embeds=hidden_states,
            )

            # Keep the narrowed draft row counts active through the head exchange.
            logits_metadata = LogitsMetadata.from_forward_context(ctx)
            return self.logits_processor(
                input_ids, hidden_states, self.lm_head, logits_metadata
            )

    def begin_split_round(
        self, ctx: ForwardContext, rows: int
    ) -> tuple[torch.Tensor, ...]:
        """Start a split round: each of ``rows`` rows' draft K/V slot."""
        attn = self.model.layers[0].attn
        return (ctx.attn_backend.padded_write_locations(attn, ctx.forward_mode, rows),)

    @torch.no_grad()
    def write_draft_kv(
        self,
        ctx: ForwardContext,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        captured_hidden_states: torch.Tensor,
        locations: tuple[torch.Tensor, ...],
    ) -> None:
        """Step 0 over every row up to its prologue: write each row's draft K/V."""
        (slots,) = locations
        input_embeds = self.pre_fc_norm_embedding(self.model.embed_tokens(input_ids))
        hidden_states = self.pre_fc_norm_hidden(captured_hidden_states)
        hidden_states = self.fc(torch.cat([input_embeds, hidden_states], dim=-1))
        self.model.layers[0].write_kv(positions, hidden_states, slots, ctx)

    def checkpoint_weight_name_filter(self, name: str) -> bool:
        """Shard preselection for ``load_weights`` (see DefaultModelLoader).

        Accepts a superset of the checkpoint names ``load_weights`` consumes
        (it only processes MTP-branch weights), so shards without any MTP
        tensor are skipped entirely.
        """
        return "mtp" in name

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]):
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            ("qkv_proj", "q_proj", "q"),
            ("qkv_proj", "k_proj", "k"),
            ("qkv_proj", "v_proj", "v"),
            ("gate_up_proj", "gate_proj", 0),
            ("gate_up_proj", "up_proj", 1),
        ]

        num_experts = getattr(self.config, "num_experts", None)

        # Skip loading extra parameters for GPTQ/nvfp4 models.
        ignore_suffixes = (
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
        params_dict = dict(self.named_parameters(remove_duplicate=False))
        moe_loader = None
        if num_experts is not None:
            # MoE expert weights, scales, and activation scales are handled
            # by the checkpoint loader.
            moe_loader = build_moe_checkpoint_loader(
                params_dict=params_dict,
                expert_schema=ExpertCheckpointSchema(
                    gate_proj_name="gate_proj",
                    down_proj_name="down_proj",
                    up_proj_name="up_proj",
                ),
                fused_schema=ExpertCheckpointSchema(
                    gate_up_fused_name="gate_up_proj",
                    down_proj_name="down_proj",
                ),
                num_experts=num_experts,
                ep_rank=self.mapping.moe.ep_rank,
                ep_size=self.mapping.moe.ep_size,
            )
        loaded_params: set[str] = set()

        for name, loaded_weight in weights:
            if "rotary_emb.inv_freq" in name:
                continue

            # Only process MTP branch weights
            if "mtp" not in name:
                continue

            if name.startswith("mtp."):
                # Remove the mtp. prefix for processing
                name = name.replace("mtp.", "model.")

                name = name.replace("model.fc", "fc")
                name = name.replace("model.pre_fc", "pre_fc")

            if ".self_attn." in name:
                name = name.replace(".self_attn", "")

            # 1) Process stacked parameters (q_proj/k_proj/v_proj & gate_proj/up_proj)
            for param_name, weight_name, shard_id in stacked_params_mapping:
                # Skip non-matching weights
                if weight_name not in name:
                    continue

                # Skip MoE experts.* here, handled separately below
                if "mlp.experts" in name:
                    continue

                name_mapped = name.replace(weight_name, param_name)

                # Skip loading extra parameters for GPTQ/nvfp4 models.
                if (
                    name_mapped.endswith(ignore_suffixes)
                    and name_mapped not in params_dict
                ):
                    continue

                if name_mapped not in params_dict:
                    continue

                param = params_dict[name_mapped]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight, shard_id)
                name = name_mapped
                break
            else:
                # Skip loading extra bias for GPTQ models.
                if name.endswith((".bias", "_bias")) and name not in params_dict:
                    continue
                if moe_loader is not None:
                    if moe_loader.matches(name):
                        mapped_name = moe_loader.load(name, loaded_weight)
                        loaded_params.add(mapped_name)
                        continue
                    if moe_loader.is_expert_checkpoint_weight(name):
                        continue

                # Skip loading extra parameters for GPTQ/nvfp4 models.
                if name.endswith(ignore_suffixes) and name not in params_dict:
                    continue

                if name not in params_dict:
                    logger.warning(f"MTP weight not in params_dict: {name!s}")
                    continue
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)

            loaded_params.add(name)
        return loaded_params


class Qwen3_5MoeForConditionalGenerationNextN(Qwen3_5ForConditionalGenerationNextN):
    pass


class Qwen3_5MoeForCausalLMNextN(Qwen3_5MoeForConditionalGenerationNextN):
    """MTP draft head for text-only flat checkpoints."""


EntryClass = [
    Qwen3_5ForConditionalGenerationNextN,
    Qwen3_5MoeForConditionalGenerationNextN,
    Qwen3_5MoeForCausalLMNextN,
]
