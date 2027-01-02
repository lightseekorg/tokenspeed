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

"""Base transformer model: embed -> layers -> norm."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn

from tokenspeed.runtime.distributed.mapping import Mapping
from tokenspeed.runtime.execution.context import ForwardContext
from tokenspeed.runtime.layers.layernorm import RMSNorm
from tokenspeed.runtime.layers.quantization import QuantizationConfig
from tokenspeed.runtime.layers.vocab_parallel_embedding import VocabParallelEmbedding
from tokenspeed.runtime.models.base.aux_capture import (  # noqa: F401 (re-export)
    AuxCaptureModelMixin,
    notify_target_capture,
)
from tokenspeed.runtime.models.base.decoder_layer import BaseDecoderLayer
from tokenspeed.runtime.utils import add_prefix, make_layers

if TYPE_CHECKING:
    from tokenspeed.runtime.configs.protocols import ConfigLike as PretrainedConfig


class BaseTransformerModel(AuxCaptureModelMixin, nn.Module):

    # The final norm's residual is the last layer's tap (capture num_layers + 1).
    taps_final_norm_residual = True
    layer_cls: type[BaseDecoderLayer] = BaseDecoderLayer

    def __init__(
        self,
        config: PretrainedConfig,
        mapping: Mapping,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:

        super().__init__()

        self.config = config
        self.quant_config = quant_config
        self.mapping = mapping
        self.padding_idx: int | None = getattr(config, "pad_token_id", None)
        self.vocab_size: int = config.vocab_size

        self.embed_tokens = self.resolve_embed(config, prefix)
        self.layers = self.resolve_layers(config, quant_config, prefix)
        self.norm = self.resolve_norm(config)
        self.init_aux_capture()

    def resolve_embed(self, config: PretrainedConfig, prefix: str) -> nn.Module:
        return VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            tp_rank=self.mapping.attn.tp_rank,
            tp_size=self.mapping.attn.tp_size,
            tp_group=self.mapping.attn.tp_group,
            prefix=add_prefix("embed_tokens", prefix),
        )

    def resolve_layers(
        self,
        config: PretrainedConfig,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> nn.ModuleList:
        return make_layers(
            config.num_hidden_layers,
            lambda idx, prefix: self.layer_cls(
                config=config,
                layer_id=idx,
                mapping=self.mapping,
                quant_config=quant_config,
                prefix=prefix,
            ),
            prefix=add_prefix("layers", prefix),
        )

    def resolve_norm(self, config: PretrainedConfig) -> nn.Module:
        return RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        ctx: ForwardContext,
        input_embeds: torch.Tensor | None = None,
        input_deepstack_embeds: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, list[torch.Tensor] | None]:
        """Run the embedding, the decoder layers and the final norm.

        ``input_deepstack_embeds`` holds visual deepstack features, one
        hidden-width slice per early layer, added to that layer's output.
        """

        hidden_states = input_embeds
        residual = None

        if input_embeds is None:
            # When TP > 1 and fused allreduce+norm is available, skip the
            # NCCL allreduce in the embedding and let the first decoder layer
            # fuse it with the input layernorm via the fused all-reduce kernel.
            first_layer = self.layers[0]
            fuse_embed_reduce = (
                self.embed_tokens.tp_size > 1
                and first_layer.comm_manager.should_fuse_input(
                    input_ids.shape[0], ctx=None
                )
            )
            # A query-sharded forward (LongCat) embeds only this rank's rows.
            hidden_states = self.embed_tokens(
                input_ids,
                reduce_results=not fuse_embed_reduce,
                query_shard=ctx.query_shard,
            )
            if fuse_embed_reduce:
                residual = torch.zeros_like(hidden_states)

        aux_hidden_states: list[torch.Tensor] = []
        deepstack = (
            ()
            if input_deepstack_embeds is None or input_deepstack_embeds.numel() == 0
            else input_deepstack_embeds.split(self.config.hidden_size, dim=-1)
        )

        for i, layer in enumerate(self.layers):

            taps = self.layer_taps(i, aux_hidden_states)

            hidden_states, residual = layer(
                positions,
                hidden_states,
                ctx,
                residual,
                aux_hidden_states=taps,
            )

            self.hand_over_tap(i, taps, ctx)

            if i < len(deepstack):
                # Add to the residual, since hidden_states may still be a partial sum.
                residual = residual + deepstack[i]

        if not ctx.forward_mode.is_idle():

            last_rows = hidden_states
            hidden_states, final_residual = layer.comm_manager.final_norm(
                hidden_states, residual, ctx, self.norm
            )
            if residual is None:
                # The last layer added its residual: its rows are complete.
                final_residual = last_rows

            # Capture index num_layers + 1 (the last layer's output) selects the
            # final norm's output residual as an aux state, gathered across
            # attn-TP as the in-loop captures are.
            final_idx = len(self.layers) + 1
            taps = self.layer_taps(final_idx, aux_hidden_states)
            if taps is not None and final_residual is not None:
                final_residual = layer.comm_manager.gather_final_residual(
                    final_residual, ctx
                )
                taps.append(final_residual.clone())
                self.hand_over_tap(final_idx, taps, ctx)

        return hidden_states, self.aux_capture_output(aux_hidden_states)
