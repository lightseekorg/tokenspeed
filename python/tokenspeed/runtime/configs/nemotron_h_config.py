# SPDX-License-Identifier: MIT AND Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 LightSeek Foundation
# SPDX-FileCopyrightText: Copyright 2024-2025 NVIDIA Corporation and The HuggingFace Inc. team
#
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

"""Nemotron-H configuration with the cache-layer view the runtime plans from.

A Nemotron-H block is one of Mamba2, attention, MoE or MLP. Only Mamba2 and
attention blocks own cache state, so they get dense cache-layer ids in block
order; MoE and MLP blocks have none. Every cache-facing property below is in
cache-layer id space, which is also the ``layer_id`` each mixer passes to the
attention backend.
"""

from __future__ import annotations

from transformers import PretrainedConfig

from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (
    FULL_ATTENTION,
    LINEAR_ATTENTION,
)

_CACHE_LABELS = {"mamba": LINEAR_ATTENTION, "attention": FULL_ATTENTION}
# Older configs use "mamba"/"attention"; newer ones use the full names.
_BLOCK_TYPE_ALIASES = {"linear_attention": "mamba", "full_attention": "attention"}


class NemotronHConfig(PretrainedConfig):
    """Nemotron-H configuration with dense cache-layer numbering.

    Subclasses must define an explicit ``__init__`` calling ``super().__init__``;
    otherwise ``PretrainedConfig.__init_subclass__`` generates a dataclass
    ``__init__`` that skips ``NemotronHConfig.__init__`` and its defaults.
    """

    model_type = "nemotron_h"
    attribute_map = {
        "layer_types": "layers_block_type",
        "num_local_experts": "n_routed_experts",
    }
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = 131072,
        hidden_size: int = 4096,
        layers_block_type: list[str] | None = None,
        tie_word_embeddings: bool = False,
        use_cache: bool = True,
        num_logits_to_keep: int = 1,
        pad_token_id: int | None = 0,
        bos_token_id: int | None = 1,
        eos_token_id: int | list[int] | None = 2,
        num_attention_heads: int = 32,
        num_key_value_heads: int | None = 8,
        head_dim: int = 128,
        max_position_embeddings: int = 4096,
        attention_bias: bool = False,
        attention_dropout: float | int = 0.0,
        sliding_window: int | None = None,
        intermediate_size: int = 21504,
        mlp_hidden_act: str = "relu2",
        mlp_bias: bool = False,
        use_mamba_kernels: bool = True,
        ssm_state_size: int = 128,
        mamba_num_heads: int = 128,
        mamba_head_dim: int = 64,
        mamba_hidden_act: str = "silu",
        n_groups: int = 8,
        conv_kernel: int = 4,
        expand: int = 2,
        time_step_min: float = 0.001,
        time_step_max: float = 0.1,
        time_step_limit: list[float] | tuple[float, ...] = (0.0, float("inf")),
        time_step_floor: float = 1e-4,
        use_conv_bias: bool = True,
        chunk_size: int = 128,
        mamba_proj_bias: bool = False,
        mamba_ssm_cache_dtype: str = "float32",
        n_routed_experts: int = 8,
        output_router_logits: bool = False,
        n_shared_experts: int = 1,
        moe_intermediate_size: int = 7688,
        moe_shared_expert_intermediate_size: int = 7688,
        moe_latent_size: int | None = None,
        moe_shared_expert_overlap: bool = True,
        num_experts_per_tok: int = 2,
        routed_scaling_factor: float | int = 1.0,
        n_group: int = 1,
        topk_group: int = 1,
        norm_topk_prob: bool = True,
        num_nextn_predict_layers: int = 0,
        mtp_layers_block_type: list[str] | None = None,
        use_bias: bool = False,
        initializer_range: float = 0.02,
        layer_norm_epsilon: float = 1e-5,
        residual_in_fp32: bool = False,
        hidden_dropout: float | int = 0.0,
        rescale_prenorm_residual: bool = True,
        **kwargs,
    ) -> None:
        if "mamba_n_groups" in kwargs:
            n_groups = kwargs.pop("mamba_n_groups")
        if "mamba_d_conv" in kwargs:
            conv_kernel = kwargs.pop("mamba_d_conv")
        if "mamba_expand" in kwargs:
            expand = kwargs.pop("mamba_expand")
        if "mamba_dt_min" in kwargs:
            time_step_min = kwargs.pop("mamba_dt_min")
        if "mamba_dt_max" in kwargs:
            time_step_max = kwargs.pop("mamba_dt_max")
        if "mamba_dt_limit" in kwargs:
            time_step_limit = kwargs.pop("mamba_dt_limit")
        if "mamba_dt_init_floor" in kwargs:
            time_step_floor = kwargs.pop("mamba_dt_init_floor")
        if "mamba_conv_bias" in kwargs:
            use_conv_bias = kwargs.pop("mamba_conv_bias")
        if "mamba_chunk_size" in kwargs:
            chunk_size = kwargs.pop("mamba_chunk_size")

        if "layer_types" in kwargs:
            layer_types = kwargs.pop("layer_types")
            if layers_block_type is None:
                layers_block_type = layer_types
        if "hybrid_override_pattern" in kwargs:
            pattern = kwargs.pop("hybrid_override_pattern")
            if layers_block_type is None:
                layers_block_type = self._pattern_to_list(pattern)
        if layers_block_type is None:
            layers_block_type = ["mamba", "moe", "attention", "mlp"]

        if "mtp_hybrid_override_pattern" in kwargs:
            pattern = kwargs.pop("mtp_hybrid_override_pattern")
            if mtp_layers_block_type is None:
                mtp_layers_block_type = self._pattern_to_list(pattern)
        if mtp_layers_block_type is None:
            mtp_layers_block_type = ["attention", "moe"]

        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        # Assign layers_block_type after super().__init__ so PretrainedConfig.__init__'s
        # bound validate_layer_type() does not see "mlp" via the layer_types alias.
        self.layers_block_type = None
        self.tie_word_embeddings = tie_word_embeddings
        self.use_cache = use_cache
        self.num_logits_to_keep = num_logits_to_keep
        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.max_position_embeddings = max_position_embeddings
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.sliding_window = sliding_window
        self.intermediate_size = intermediate_size
        self.mlp_hidden_act = mlp_hidden_act
        self.mlp_bias = mlp_bias
        self.use_mamba_kernels = use_mamba_kernels
        self.ssm_state_size = ssm_state_size
        self.mamba_num_heads = mamba_num_heads
        self.mamba_head_dim = mamba_head_dim
        self.mamba_hidden_act = mamba_hidden_act
        self.n_groups = n_groups
        self.conv_kernel = conv_kernel
        self.expand = expand
        self.time_step_min = time_step_min
        self.time_step_max = time_step_max
        self.time_step_limit = time_step_limit
        self.time_step_floor = time_step_floor
        self.use_conv_bias = use_conv_bias
        self.chunk_size = chunk_size
        self.mamba_proj_bias = mamba_proj_bias
        self.mamba_ssm_cache_dtype = mamba_ssm_cache_dtype
        self.n_routed_experts = n_routed_experts
        self.output_router_logits = output_router_logits
        self.n_shared_experts = n_shared_experts
        self.moe_intermediate_size = moe_intermediate_size
        self.moe_shared_expert_intermediate_size = moe_shared_expert_intermediate_size
        self.moe_latent_size = moe_latent_size
        self.moe_shared_expert_overlap = moe_shared_expert_overlap
        self.num_experts_per_tok = num_experts_per_tok
        self.routed_scaling_factor = routed_scaling_factor
        self.n_group = n_group
        self.topk_group = topk_group
        self.norm_topk_prob = norm_topk_prob
        self.num_nextn_predict_layers = num_nextn_predict_layers
        self.mtp_layers_block_type = mtp_layers_block_type
        self.use_bias = use_bias
        self.initializer_range = initializer_range
        self.layer_norm_epsilon = layer_norm_epsilon
        self.residual_in_fp32 = residual_in_fp32
        self.hidden_dropout = hidden_dropout
        self.rescale_prenorm_residual = rescale_prenorm_residual
        super().__init__(**kwargs)
        self.layers_block_type = layers_block_type
        self.validate_layer_type()

    @property
    def block_types(self) -> list[str]:
        """Per block: "mamba", "attention", "moe" or "mlp"."""
        layers_block_type = self._checked_layers_block_type()
        return [_BLOCK_TYPE_ALIASES.get(t, t) for t in layers_block_type]

    @property
    def mtp_block_types(self) -> list[str]:
        """The MTP head's blocks, spelled like ``block_types``."""
        return [_BLOCK_TYPE_ALIASES.get(t, t) for t in self.mtp_layers_block_type]

    @property
    def num_hidden_layers(self) -> int:
        return len(self._checked_layers_block_type())

    @num_hidden_layers.setter
    def num_hidden_layers(self, value) -> None:
        pass

    @property
    def hybrid_override_pattern(self) -> str:
        return self._list_to_pattern(self._checked_layers_block_type())

    def _checked_layers_block_type(self) -> list[str]:
        assert self.layers_block_type is not None
        return self.layers_block_type

    @property
    def mtp_hybrid_override_pattern(self) -> str:
        return self._list_to_pattern(self.mtp_layers_block_type)

    @staticmethod
    def _list_to_pattern(layers_list: list[str]) -> str:
        reverse_mapping = {
            "mamba": "M",
            "linear_attention": "M",
            "moe": "E",
            "attention": "*",
            "full_attention": "*",
            "mlp": "-",
        }
        return "".join(reverse_mapping[layer_type] for layer_type in layers_list)

    @staticmethod
    def _pattern_to_list(pattern: str) -> list[str]:
        pattern_mapping = {"M": "mamba", "E": "moe", "*": "attention", "-": "mlp"}
        return [pattern_mapping[char] for char in pattern]

    def validate(self) -> None:
        self.validate_layer_type()
        for validator in PretrainedConfig.__class_validators__:
            if validator.__name__ == "validate_layer_type":
                continue
            validator(self)

    def validate_layer_type(self) -> None:
        if not isinstance(self.layers_block_type, list):
            raise ValueError(
                "`layers_block_type` must be a list of strings. "
                f"Got type: {type(self.layers_block_type)}"
            )
        valid_types = {
            "mamba",
            "linear_attention",
            "attention",
            "full_attention",
            "moe",
            "mlp",
        }
        if not all(block_type in valid_types for block_type in self.layers_block_type):
            invalid = set(self.layers_block_type) - valid_types
            raise ValueError(
                f"`layers_block_type` contains invalid types: {invalid}. "
                f"Must be one of: {valid_types}"
            )
        if self.num_nextn_predict_layers > 0:
            if not isinstance(self.mtp_layers_block_type, list):
                raise ValueError(
                    "`mtp_layers_block_type` must be a list of strings. "
                    f"Got type: {type(self.mtp_layers_block_type)}"
                )
            if not all(
                block_type in valid_types for block_type in self.mtp_layers_block_type
            ):
                invalid = set(self.mtp_layers_block_type) - valid_types
                raise ValueError(
                    f"`mtp_layers_block_type` contains invalid types: {invalid}. "
                    f"Must be one of: {valid_types}"
                )

    @property
    def cache_layer_ids(self) -> list[int | None]:
        """Per block, its cache-layer id, or None for a block without cache state."""
        ids: list[int | None] = []
        next_id = 0
        for block_type in self.block_types:
            if block_type in _CACHE_LABELS:
                ids.append(next_id)
                next_id += 1
            else:
                ids.append(None)
        return ids

    @property
    def cache_layer_types(self) -> list[str]:
        """Cache-group label of each cache layer, in cache-layer id order."""
        return [
            _CACHE_LABELS[block_type]
            for block_type in self.block_types
            if block_type in _CACHE_LABELS
        ]

    @property
    def linear_layer_ids(self) -> list[int]:
        """Cache-layer ids of the Mamba2 blocks."""
        return [
            i
            for i, label in enumerate(self.cache_layer_types)
            if label == LINEAR_ATTENTION
        ]

    @property
    def full_attention_layer_ids(self) -> list[int]:
        """Cache-layer ids of the attention blocks."""
        return [
            i
            for i, label in enumerate(self.cache_layer_types)
            if label == FULL_ATTENTION
        ]


__all__ = ["NemotronHConfig"]
