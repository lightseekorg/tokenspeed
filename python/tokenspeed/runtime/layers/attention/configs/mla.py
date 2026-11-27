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

from dataclasses import dataclass
from typing import ClassVar

import torch
from tokenspeed_kernel.ops.attention.prologue import packed_mxfp8_row_bytes
from tokenspeed_kernel.ops.kvcache.mla_mxfp4 import mla_mxfp4_row_bytes

from tokenspeed.runtime.configs.model_config import ModelConfig
from tokenspeed.runtime.layers.attention.configs.base import (
    AttnConfig,
    SoftmaxAttnConfig,
    block_draft_is_causal,
    is_block_drafter,
    model_wide_kwargs,
    resolve_cache_layer_types,
    resolve_dtype,
)
from tokenspeed.runtime.utils.server_args import ServerArgs


@dataclass(kw_only=True)
class MLAConfig(SoftmaxAttnConfig):
    is_latent_kv: ClassVar[bool] = True

    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int
    scaling: float
    kv_cache_dim: int
    min_kv_split: int | None = None

    @classmethod
    def _spec_kwargs(
        cls, server_args: ServerArgs, model_config: ModelConfig, is_draft: bool
    ) -> dict:
        """MLA component fields, shared with the DSA subclass."""
        cache_layer_types = resolve_cache_layer_types(
            model_config.hf_config,
            num_layers=model_config.num_attention_layers,
            is_draft=is_draft,
            draft_block_decode=is_block_drafter(
                server_args.speculative_algorithm, is_draft
            ),
        )
        return dict(
            backend_name=(
                server_args.attention_backend
                if not is_draft
                else server_args.drafter_attention_backend
            ),
            num_attention_heads=model_config.num_attention_heads,
            num_kv_heads=model_config.num_key_value_heads,
            head_dim=model_config.head_dim,
            attn_tp_size=server_args.attn_tp_size or server_args.mapping.attn.tp_size,
            kv_lora_rank=model_config.kv_lora_rank,
            qk_nope_head_dim=model_config.qk_nope_head_dim,
            qk_rope_head_dim=model_config.qk_rope_head_dim,
            v_head_dim=model_config.v_head_dim,
            scaling=model_config.scaling,
            kv_cache_dim=model_config.kv_lora_rank + model_config.qk_rope_head_dim,
            cache_layer_types=cache_layer_types,
            min_kv_split=server_args.min_kv_split,
        )

    @classmethod
    def generate(
        cls, server_args: ServerArgs, model_config: ModelConfig, is_draft: bool = False
    ) -> AttnConfig:
        draft_block_decode = is_block_drafter(
            server_args.speculative_algorithm, is_draft
        )
        draft_block_causal = draft_block_decode and block_draft_is_causal(
            model_config.hf_config
        )
        spec = cls(**cls._spec_kwargs(server_args, model_config, is_draft))
        draft_slides = False
        if draft_block_decode and not spec.is_dsa:
            from tokenspeed.runtime.models.dflash import get_dflash_window_tokens

            draft_slides = (
                get_dflash_window_tokens(
                    model_config.hf_config, model_config.num_attention_layers
                )
                is not None
            )
        # MXFP4 latent rows are bytes (mla_mxfp4_row_bytes); AttnConfig
        # refuses them outside DSA.
        mxfp4 = server_args.kv_cache_dtype == "mxfp4"
        return AttnConfig(
            components=(spec,),
            **model_wide_kwargs(
                server_args,
                model_config,
                is_draft,
                kv_cache_dtype=(
                    torch.uint8 if mxfp4 else resolve_dtype(server_args.kv_cache_dtype)
                ),
                kv_cache_mxfp4=mxfp4,
                draft_block_decode=draft_block_decode,
                draft_block_causal=draft_block_causal,
                # An MTP depth plans the target's own DSA attention and
                # computes the same query-context shard, sharing the target's
                # history gather. Plain MLA cannot shard, and __post_init__
                # refuses it as a target.
                shards_query_context=spec.is_dsa,
                # MLA DCP decode reads no sliding window. A block draft whose
                # every layer slides keeps that window whole on each rank
                # instead, in a group its recipe leaves unsharded.
                shards_kv_history=not draft_slides,
            ),
        )

    def cache_row_elements(self, config: AttnConfig) -> int:
        """Stored latent-row elements, including packed scale bytes and padding."""
        if config.kv_cache_dtype is torch.uint8 and config.kv_cache_mxfp8:
            return packed_mxfp8_row_bytes(self.kv_cache_dim)
        return self.kv_cache_dim

    def cache_cell_size(self, config: AttnConfig) -> int:
        if config.kv_cache_quant_method == "per_token_head":
            cell_size = (
                self.kv_lora_rank * torch._utils._element_size(config.kv_cache_dtype)
                + self.qk_rope_head_dim * torch._utils._element_size(config.dtype)
                + 1 * torch._utils._element_size(torch.float32)
            )
        elif config.kv_cache_mxfp4:
            cell_size = mla_mxfp4_row_bytes(self.kv_lora_rank, self.qk_rope_head_dim)
        else:
            cell_size = self.cache_row_elements(config) * torch._utils._element_size(
                config.kv_cache_dtype
            )
        return cell_size
