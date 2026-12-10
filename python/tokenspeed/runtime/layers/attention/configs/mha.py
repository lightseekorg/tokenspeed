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

import enum
from dataclasses import dataclass

import torch

from tokenspeed.runtime.configs.model_config import ModelConfig
from tokenspeed.runtime.layers.attention.configs.base import (
    AttnConfig,
    SoftmaxAttnConfig,
    block_draft_is_causal,
    is_block_drafter,
    model_wide_kwargs,
    mxfp4_row_bytes,
    resolve_cache_layer_types,
    resolve_dtype,
)
from tokenspeed.runtime.utils.server_args import ServerArgs


class MHACacheFormat(enum.Enum):
    """Physical layouts for MHA key and value rows."""

    DENSE = enum.auto()
    MXFP8 = enum.auto()
    FP4 = enum.auto()
    MXFP4 = enum.auto()

    @classmethod
    def from_config(cls, config: AttnConfig) -> MHACacheFormat:
        """Resolve the layout selected by an attention config."""
        if config.kv_cache_mxfp4:
            if config.kv_cache_mxfp8:
                raise ValueError("MXFP4 KV cache cannot use MXFP8 scales")
            return cls.MXFP4
        if config.kv_cache_dtype is torch.float4_e2m1fn_x2:
            if config.kv_cache_mxfp8:
                raise ValueError("FP4 KV cache cannot use MXFP8 scales")
            return cls.FP4
        if config.kv_cache_mxfp8:
            return cls.MXFP8
        return cls.DENSE


def mha_kv_cache_dtype(
    kv_cache_dtype: str,
    speculative_algorithm: str | None,
    drafter_attention_backend: str | None,
    is_draft: bool,
) -> str:
    """The ``--kv-cache-dtype`` an MHA cache gets: a block drafter's cache
    stays BF16 unless the drafter attends with trtllm."""
    if (
        is_block_drafter(speculative_algorithm, is_draft)
        and drafter_attention_backend != "trtllm"
    ):
        return "bfloat16"
    return kv_cache_dtype


@dataclass(kw_only=True)
class MHAConfig(SoftmaxAttnConfig):
    # Mixed full+sliding models are ONE component carrying the inherited
    # per-layer cache_layer_types/window vectors; the per-layer kv-head counts
    # live on the cache-pool spec (``CachePoolSpec.layer_kv_head_counts``).

    # BLASST skip-softmax sparsity, gluon MHA prefill only (gfx950); see
    # ServerArgs.skip_softmax_threshold.
    skip_softmax_threshold: float = 0.0

    @classmethod
    def generate(
        cls, server_args: ServerArgs, model_config: ModelConfig, is_draft: bool = False
    ) -> AttnConfig:
        draft_block_decode = is_block_drafter(
            server_args.speculative_algorithm, is_draft
        )
        kv_cache_dtype = mha_kv_cache_dtype(
            server_args.kv_cache_dtype,
            server_args.speculative_algorithm,
            server_args.drafter_attention_backend,
            is_draft,
        )

        hf_config = model_config.hf_config
        cache_layer_types = resolve_cache_layer_types(
            hf_config,
            num_layers=model_config.num_attention_layers,
            is_draft=is_draft,
            draft_block_decode=draft_block_decode,
        )
        # The retention window belongs to the storage labels: a block drafter
        # has none of its own (its window is a compute mask on its layers).
        sliding_window_tokens = (
            None if draft_block_decode else getattr(hf_config, "sliding_window", None)
        )
        spec = cls(
            backend_name=(
                server_args.attention_backend
                if not is_draft
                else server_args.drafter_attention_backend
            ),
            num_attention_heads=model_config.num_attention_heads,
            num_kv_heads=model_config.num_key_value_heads,
            head_dim=model_config.head_dim,
            attn_tp_size=server_args.attn_tp_size or server_args.mapping.attn.tp_size,
            cache_layer_types=cache_layer_types,
            sliding_window_tokens=sliding_window_tokens,
            skip_softmax_threshold=server_args.skip_softmax_threshold,
        )
        return AttnConfig(
            components=(spec,),
            **model_wide_kwargs(
                server_args,
                model_config,
                is_draft,
                kv_cache_dtype=resolve_dtype(kv_cache_dtype),
                kv_cache_mxfp8=kv_cache_dtype == "mxfp8",
                kv_cache_mxfp4=kv_cache_dtype == "mxfp4",
                draft_block_decode=draft_block_decode,
                draft_block_causal=(
                    draft_block_decode and block_draft_is_causal(hf_config)
                ),
                shards_kv_history=False,
            ),
        )

    def cache_cell_size(self, config: AttnConfig) -> int:
        kv_heads = max(self.num_kv_heads // self.attn_tp_size, 1)
        cache_format = MHACacheFormat.from_config(config)
        if cache_format is MHACacheFormat.FP4:
            # Packed E2M1: half a byte per channel, plus one E4M3 scale byte
            # per 16 channels, K and V each.
            return kv_heads * self.head_dim + kv_heads * self.head_dim // 8
        if cache_format is MHACacheFormat.MXFP4:
            # K and V: head_dim/2 E2M1 bytes plus one UE8M0 byte per 32.
            return kv_heads * mxfp4_row_bytes(self.head_dim) * 2
        cell = (
            kv_heads
            * self.head_dim
            * 2
            * torch._utils._element_size(config.kv_cache_dtype)
        )
        if cache_format is MHACacheFormat.MXFP8:
            # One UE8M0 byte per 32 fp8 data bytes.
            cell += cell // 32
        return cell
