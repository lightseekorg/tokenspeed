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

"""Inference-only DeepSeek NextN Speculative Decoding."""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import TYPE_CHECKING

import torch
from tokenspeed_kernel.ops.layernorm import nextn_input_rmsnorm
from torch import nn

from tokenspeed.runtime.distributed.comm_manager import CommManager
from tokenspeed.runtime.distributed.comm_ops import (
    acquire_all_reduce_outputs,
    all_reduce,
    can_acquire_all_reduce_outputs,
)
from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.execution.context import (
    ForwardContext,
    report_collective_sizing,
)
from tokenspeed.runtime.layers.layernorm import RMSNorm
from tokenspeed.runtime.layers.linear import ReplicatedLinear, RowParallelLinear
from tokenspeed.runtime.layers.logits_processor import LogitsMetadata, LogitsProcessor
from tokenspeed.runtime.layers.moe import (
    ExpertCheckpointSchema,
    build_moe_checkpoint_loader,
)
from tokenspeed.runtime.layers.quantization.base_config import QuantizationConfig
from tokenspeed.runtime.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from tokenspeed.runtime.model_loader.weight_utils import default_weight_loader
from tokenspeed.runtime.models.deepseek_v3 import (
    DeepseekV3DecoderLayer,
    DeepseekV3DraftAttentionMLA,
    DeepseekV3ForCausalLM,
    absorb_mla_kv_b_proj,
)
from tokenspeed.runtime.utils.env import global_server_args_dict

if TYPE_CHECKING:
    from tokenspeed.runtime.configs.protocols import ConfigLike as PretrainedConfig


logger = logging.getLogger(__name__)

# NextN-only weights that live on the draft model, not its decoder layer.
_NEXTN_SPEC_WEIGHT_NAMES = (
    "shared_head.norm",
    "eh_proj",
    "enorm",
    "hnorm",
)

_STACKED_PARAMS_MAPPING = (
    # (param_name, shard_name, shard_id)
    ("gate_up_proj", "gate_proj", 0),
    ("gate_up_proj", "up_proj", 1),
)


def nextn_zero_residual(mapping: Mapping, hidden_size: int) -> torch.Tensor | None:
    """The residual that ``project_nextn_input`` hands over with a partial
    projection: zero rows for as many rows as an all-reduce fuses with the
    norm after it (``--comm-fusion-max-num-tokens``), or None where none does.
    A draft registers it as a buffer, so it stays with the weights."""
    rows = global_server_args_dict["comm_fusion_max_num_tokens"]
    if mapping.attn.tp_size == 1 or rows <= 0:
        return None
    return torch.zeros((rows, hidden_size))


def project_nextn_input(
    eh_proj: RowParallelLinear,
    window: torch.Tensor,
    zero_residual: torch.Tensor | None,
    comm_manager: CommManager,
    *,
    ctx: ForwardContext | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Project a NextN draft's input and start its decoder layer.

    Args:
        eh_proj: The row-parallel projection, without its reduction
            (``reduce_results=False``).
        window: The input columns ``[rows, width]`` of this rank's shard.
        zero_residual: ``nextn_zero_residual`` of the draft.
        comm_manager: The decoder layer's, whose opening norm takes the rows.
        ctx: The forward, as that norm gets it.

    Returns:
        ``(hidden_states, residual)`` for the decoder layer: the projected
        rows and None, or, where the opening norm fuses the all-reduce, this
        rank's partial rows and a zero residual for it to complete.
    """
    rows = window.shape[0]
    if eh_proj.tp_size == 1:
        return eh_proj(window)[0], None
    if (
        zero_residual is not None
        and rows <= zero_residual.shape[0]
        and comm_manager.should_fuse_input(rows, ctx=ctx)
    ):
        return eh_proj(window)[0], zero_residual[:rows]
    return _project_and_reduce(eh_proj, window), None


def _project_and_reduce(
    eh_proj: RowParallelLinear, window: torch.Tensor
) -> torch.Tensor:
    """The projected rows, summed by an all-reduce of their own."""
    group, shape = eh_proj.tp_group, (window.shape[0], eh_proj.output_size)
    if can_acquire_all_reduce_outputs((shape,), window, group):
        # The projection writes its partial rows into the reduction's producer
        # memory, which the reduction reads in place.
        (partial,) = acquire_all_reduce_outputs((shape,), window, group)
        eh_proj(window, out=partial)
        return all_reduce((partial,), group)[0]
    return all_reduce(eh_proj(window)[0], group)


def warm_nextn_projection(
    eh_proj: RowParallelLinear,
    zero_residual: torch.Tensor | None,
    comm_manager: CommManager,
    num_tokens: int,
) -> None:
    """Compile the all-reduces of a prompt's projected rows during startup.

    The rows of a decode round go into the opening norm, so its warm-up runs no
    all-reduce of the projection. A prompt with more rows than the norm takes
    needs one, whose kernel depends on the payload: the row counts double from
    there to a whole prefill chunk, or from one row where the norm takes none.

    Args:
        eh_proj: The draft's projection, as in ``project_nextn_input``.
        zero_residual: ``nextn_zero_residual`` of the draft.
        comm_manager: The decoder layer's, as in ``project_nextn_input``.
        num_tokens: Rows of the largest prefill chunk.
    """
    if eh_proj.tp_size == 1:
        return
    fuses = zero_residual is not None and comm_manager.should_fuse_input(1, ctx=None)
    rows = zero_residual.shape[0] + 1 if fuses else 1
    while rows <= num_tokens:
        _project_and_reduce(
            eh_proj, eh_proj.weight.new_zeros((rows, eh_proj.input_size_per_partition))
        )
        rows *= 2


class DeepseekV3DraftDecoderLayer(DeepseekV3DecoderLayer):
    """Decoder layer that injects the draft attention and narrows residuals.

    Restricted to single-layer drafts: the narrowing happens once, at this
    layer's attention, so a second layer would receive the already-narrowed
    ``[bs, H]`` rows.
    """

    @property
    def attention_cls(self) -> type[nn.Module]:
        return DeepseekV3DraftAttentionMLA

    def narrow_residual(
        self,
        residual: torch.Tensor,
        ctx: ForwardContext,
    ) -> torch.Tensor:
        """Narrow residual to the draft attention's [bs, H] live rows."""
        if ctx.draft_narrowing is None:
            return residual
        return residual.index_select(0, ctx.gather_ids)


class DeepseekModelNextN(nn.Module):
    # The draft's decoder layer; a backbone variant swaps in its own.
    decoder_cls: type[nn.Module] = DeepseekV3DraftDecoderLayer
    # Whether the draft layer's modules are named after its checkpoint layer
    # (``model.layers.<num_hidden_layers>``), so per-module quantization
    # entries resolve for it, or keep unprefixed names.
    decoder_named_after_checkpoint_layer: bool = False

    def __init__(
        self,
        config: PretrainedConfig,
        mapping: Mapping,
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        super().__init__()
        self.mapping = mapping

        # The draft aliases the target's embedding table (set_embed_and_head),
        # which the DeepSeek-layout targets keep whole on every rank, so the
        # lookup is unsharded too: a vocab-sharded module would index that
        # table by shard-local ids, and would need an all-reduce.
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
        )

        self.enorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.hnorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # Row-parallel over the attention TP group: each rank reads its
        # 1 / tp_size of the [hidden, 2 * hidden] BF16 weight and builds only
        # the input columns it multiplies (eh_proj_input); the group's sum of
        # the partial rows (project_nextn_input) is the whole projection,
        # replicated as the decoder's rows are.
        self.eh_proj = RowParallelLinear(
            2 * config.hidden_size,
            config.hidden_size,
            bias=False,
            input_is_parallel=True,
            reduce_results=False,
            quant_config=None,
            tp_rank=self.mapping.attn.tp_rank,
            tp_size=self.mapping.attn.tp_size,
            tp_group=self.mapping.attn.tp_group,
        )

        self.alt_stream = torch.cuda.Stream()
        self.decoder = self.decoder_cls(
            config,
            0,
            mapping=self.mapping,
            quant_config=quant_config,
            is_nextn=True,
            prefix=(
                f"model.layers.{config.num_hidden_layers}"
                if self.decoder_named_after_checkpoint_layer
                else ""
            ),
            alt_stream=self.alt_stream,
        )

        self.shared_head = nn.Module()
        self.shared_head.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.register_buffer(
            "zero_residual",
            nextn_zero_residual(mapping, config.hidden_size),
            persistent=False,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        ctx: ForwardContext,
        captured_hidden_states: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, None]:
        if ctx.forward_mode.is_idle():
            # A DP idle forward carries no rows and exists only so this
            # rank joins the decoder's MoE collectives; there is no target
            # hidden state to fuse, so feed eh_proj an empty row block.
            fused = self.eh_proj.weight.new_zeros(
                (0, self.eh_proj.input_size_per_partition)
            )
        else:
            if captured_hidden_states is None:
                raise ValueError("DeepSeek NextN requires captured_hidden_states.")
            fused = self.eh_proj_input(input_ids, None, captured_hidden_states)

        hidden_states, residual = self.project_input(fused, ctx)
        hidden_states, residual = self.decoder(
            positions,
            hidden_states,
            ctx,
            residual,
        )

        if not ctx.forward_mode.is_idle():
            hidden_states, _ = self.decoder.comm_manager.final_norm(
                hidden_states, residual, ctx, self.shared_head.norm
            )
        return hidden_states, None

    def project_input(
        self, window: torch.Tensor, ctx: ForwardContext
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The decoder's ``(hidden_states, residual)`` from ``eh_proj_input``'s
        rows (``project_nextn_input``)."""
        return project_nextn_input(
            self.eh_proj,
            window,
            self.zero_residual,
            self.decoder.comm_manager,
            ctx=ctx,
        )

    def eh_proj_input(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor | None,
        captured_hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """This rank's input columns of ``eh_proj``.

        The whole input is ``[enorm(embed(input_ids)) | hnorm(hidden)]``, the
        embedding zeroed at position 0 when ``positions`` is given; one launch
        gathers, normalizes and keeps the window the rank's weight shard
        multiplies, bit-identical to the separate lookup, norms and
        concatenation.
        """
        width = self.eh_proj.input_size_per_partition
        return nextn_input_rmsnorm(
            self.embed_tokens.weight,
            input_ids,
            positions,
            captured_hidden_states,
            self.enorm.weight,
            self.hnorm.weight,
            self.enorm.variance_epsilon,
            column_start=self.eh_proj.tp_rank * width,
            width=width,
        )


class DeepseekNextNWeights:
    """Loads a DeepSeek-layout NextN layer into a single-layer draft."""

    def _nextn_layer_prefix(self, name: str) -> str | None:
        if not hasattr(self.config, "num_nextn_predict_layers"):
            raise ValueError("num_nextn_predict_layers is not in the config")
        if self.config.num_nextn_predict_layers != 1:
            raise ValueError("Only 1 nextn layer is supported")

        if self.config.num_nextn_predict_layers == self.config.num_hidden_layers:
            prefix = "model.layers.0"
            return prefix if name.startswith(prefix) else None

        if not name.startswith("model.layers."):
            return None
        name_parts = name.split(".")
        if len(name_parts) < 3:
            return None
        try:
            layer_id = int(name_parts[2])
        except ValueError:
            return None
        if layer_id < self.config.num_hidden_layers:
            return None
        return f"model.layers.{layer_id}"

    def _map_checkpoint_name(self, raw_name: str) -> str | None:
        nextn_layer_prefix = self._nextn_layer_prefix(raw_name)
        if nextn_layer_prefix is None:
            return None
        # Use shared head and embed weights from target model
        if "shared_head.head" in raw_name or "embed_tokens" in raw_name:
            return None
        if "rotary_emb.inv_freq" in raw_name:
            return None

        if any(weight_name in raw_name for weight_name in _NEXTN_SPEC_WEIGHT_NAMES):
            return raw_name.replace(nextn_layer_prefix, "model")
        return raw_name.replace(nextn_layer_prefix, "model.decoder")

    def _nextn_param(
        self, params_dict: dict[str, nn.Parameter], name: str
    ) -> nn.Parameter | None:
        """The parameter a plain checkpoint tensor loads into; None skips it."""
        return params_dict[name]

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> None:
        # Fuse q_a_proj and kv_a_proj_with_mqa along output dimension when q_lora_rank is not None
        fuse_qkv_a_proj = hasattr(self.config, "q_lora_rank") and (
            self.config.q_lora_rank is not None
        )
        cached_a_proj = self._pending_a_proj

        params_dict = dict(self.named_parameters())
        # MoE expert weights, scales, and activation scales are handled
        # by the checkpoint loader.
        moe_loader = build_moe_checkpoint_loader(
            params_dict=params_dict,
            expert_schema=ExpertCheckpointSchema(
                gate_proj_name="gate_proj",
                down_proj_name="down_proj",
                up_proj_name="up_proj",
            ),
            num_experts=self.config.n_routed_experts,
            ep_rank=self.mapping.moe.ep_rank,
            ep_size=self.mapping.moe.ep_size,
        )
        for raw_name, loaded_weight in weights:
            name = self._map_checkpoint_name(raw_name)
            if name is None:
                continue
            for param_name, weight_name, shard_id in _STACKED_PARAMS_MAPPING:
                # Skip non-stacked layers and experts (experts handled below).
                if weight_name not in name:
                    continue
                # We have mlp.experts[0].gate_proj in the checkpoint.
                # Since moe_loader handles the experts below,
                # we need to skip here BEFORE we update the name, otherwise
                # name will be updated to mlp.experts[0].gate_up_proj, which
                # will then be updated below by moe_loader
                # for mlp.experts[0].gate_gate_up_proj, which breaks load.
                if ("mlp.experts." in name) and name not in params_dict:
                    continue
                name = name.replace(weight_name, param_name)
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue
                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                # Skip loading extra bias for GPTQ models.
                if name.endswith(".bias") and name not in params_dict:
                    continue
                if moe_loader.matches(name):
                    moe_loader.load(name, loaded_weight)
                    continue

                if fuse_qkv_a_proj and (
                    "q_a_proj" in name or "kv_a_proj_with_mqa" in name
                ):
                    cached_a_proj[name] = loaded_weight
                    q_a_proj_name = (
                        name
                        if "q_a_proj" in name
                        else name.replace("kv_a_proj_with_mqa", "q_a_proj")
                    )
                    kv_a_proj_name = (
                        name
                        if "kv_a_proj_with_mqa" in name
                        else name.replace("q_a_proj", "kv_a_proj_with_mqa")
                    )

                    # When both q_a_proj and kv_a_proj_with_mqa has been cached, load the fused weight to parameter
                    if (
                        q_a_proj_name in cached_a_proj
                        and kv_a_proj_name in cached_a_proj
                    ):

                        q_a_proj_weight = cached_a_proj[q_a_proj_name]
                        kv_a_proj_weight = cached_a_proj[kv_a_proj_name]
                        fused_weight = torch.cat(
                            [q_a_proj_weight, kv_a_proj_weight], dim=0
                        )

                        if "q_a_proj" in name:
                            param_name = name.replace(
                                "q_a_proj", "fused_qkv_a_proj_with_mqa"
                            )
                        else:
                            param_name = name.replace(
                                "kv_a_proj_with_mqa", "fused_qkv_a_proj_with_mqa"
                            )
                        param = params_dict[param_name]

                        weight_loader = getattr(
                            param, "weight_loader", default_weight_loader
                        )
                        weight_loader(param, fused_weight)
                        cached_a_proj.pop(q_a_proj_name)
                        cached_a_proj.pop(kv_a_proj_name)
                    else:
                        # The stream owns ``loaded_weight`` only until the next
                        # tensor is requested: the half that waits is a copy.
                        cached_a_proj[name] = loaded_weight.clone()
                else:
                    # Experts this rank owns were consumed by ``moe_loader``
                    # above; under ep_size > 1 the remaining expert weights
                    # belong to other ranks.
                    if ".mlp.experts." in name:
                        continue
                    param = self._nextn_param(params_dict, name)
                    if param is None:
                        continue
                    weight_loader = getattr(
                        param, "weight_loader", default_weight_loader
                    )
                    weight_loader(param, loaded_weight)
        self.post_load_weights()

    def begin_weight_update(self) -> None:
        super().begin_weight_update()
        self._pending_a_proj.clear()

    def abort_weight_update(self) -> None:
        super().abort_weight_update()
        self._pending_a_proj.clear()

    def end_weight_update(self) -> None:
        """Close the session; a half-arrived ``q_a``/``kv_a`` pair fails it.

        Raises:
            RuntimeError: One side of a ``q_a_proj`` / ``kv_a_proj_with_mqa``
                pair was streamed without the other, so the fused projection
                still holds the previous weights.
        """
        if self._pending_a_proj:
            unpaired = sorted(self._pending_a_proj)
            self.abort_weight_update()
            raise RuntimeError(
                f"{type(self).__name__}: the update streamed {unpaired} without "
                "the partner tensor the fused q/kv a-projection needs"
            )
        super().end_weight_update()


class DeepseekV3ForCausalLMNextN(DeepseekNextNWeights, DeepseekV3ForCausalLM):

    def __init__(
        self,
        config: PretrainedConfig,
        mapping: Mapping,
        quant_config: QuantizationConfig | None = None,
    ) -> None:
        nn.Module.__init__(self)
        self.config = config
        self.mapping = mapping
        # ``q_a_proj`` / ``kv_a_proj_with_mqa`` checkpoint tensors waiting for
        # their partner before the fused projection is written. Kept on the
        # instance because a live update streams the checkpoint in chunks and
        # the pair may straddle a ``load_weights`` call.
        self._pending_a_proj: dict[str, torch.Tensor] = {}

        # FP4 quantization is not used for the NextN draft model.
        # The NVIDIA FP4 checkpoint stores NextN MoE weights in BF16,
        # so the draft model runs entirely in BF16.
        if quant_config is not None and quant_config.get_name() == "nvfp4":
            logger.warning(
                "Overriding DeepseekV3ForCausalLMNextN quant config: "
                "FP4 quantization not used for NextN draft model."
            )
            quant_config = None

        self.quant_config = quant_config

        self.model = DeepseekModelNextN(
            config, mapping=self.mapping, quant_config=quant_config
        )

        # The draft shares the target's LM-head layout (mapping.lm_head):
        # replicated under attention DP unless --lm-head-tp-size shards it.
        if self.mapping.attn.has_dp and not self.mapping.lm_head.has_tp:
            self.lm_head = ReplicatedLinear(
                config.hidden_size,
                config.vocab_size,
                bias=False,
            )
        else:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                quant_config=quant_config,
                tp_rank=self.mapping.lm_head.tp_rank,
                tp_size=self.mapping.lm_head.tp_size,
                tp_group=self.mapping.lm_head.tp_group,
            )
        self.logits_processor = LogitsProcessor(
            config,
            skip_all_gather=self.mapping.attn.has_dp,
            do_argmax=True,
            tp_rank=self.mapping.lm_head.tp_rank,
            tp_size=self.mapping.lm_head.tp_size,
            tp_group=self.mapping.lm_head.tp_group,
            attn_tp_size=self.mapping.attn.tp_size,
            dp_lm_head_tp=self.mapping.attn.has_dp and self.mapping.lm_head.has_tp,
        )

    @torch.no_grad()
    def forward(
        self,
        ctx: ForwardContext,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        captured_hidden_states: torch.Tensor | None = None,
    ) -> torch.Tensor:
        with report_collective_sizing(ctx, ctx.bs, ctx.global_bs):
            hidden_states, _ = self.model(
                input_ids,
                positions,
                ctx,
                captured_hidden_states=captured_hidden_states,
            )
            # Keep the narrowed draft row counts active through the head exchange.
            logits_metadata = LogitsMetadata.from_forward_context(ctx)
            return self.logits_processor(
                input_ids, hidden_states, self.lm_head, logits_metadata
            )

    def warmup_prefill_boundaries(self, num_tokens: int) -> None:
        """Warm the all-reduce between a prompt's projection and its layer."""
        warm_nextn_projection(
            self.model.eh_proj,
            self.model.zero_residual,
            self.model.decoder.comm_manager,
            num_tokens,
        )

    def get_hot_token_id(self):
        # MTP drafts every vocab token; the hot-token-id mechanism is an
        # EAGLE3-only optimization (see deepseek_v3.py:2063, llama_eagle3.py).
        return None

    def checkpoint_weight_name_filter(self, name: str) -> bool:
        """Shard preselection for ``load_weights`` (see DefaultModelLoader).

        Accepts a superset of the checkpoint names ``load_weights`` consumes:
        the NextN layer(s) stored at/after ``num_hidden_layers``, or the
        whole checkpoint when it is a standalone draft.
        """
        num_nextn_layers = getattr(self.config, "num_nextn_predict_layers", None)
        if num_nextn_layers == self.config.num_hidden_layers:
            # Standalone draft checkpoint: every shard holds draft weights.
            return True
        if not name.startswith("model.layers."):
            return False
        name_list = name.split(".")
        if len(name_list) < 3:
            return False
        try:
            return int(name_list[2]) >= self.config.num_hidden_layers
        except ValueError:
            return False

    def post_load_weights(self):
        absorb_mla_kv_b_proj(self.model.decoder.self_attn)


EntryClass = [DeepseekV3ForCausalLMNextN]
