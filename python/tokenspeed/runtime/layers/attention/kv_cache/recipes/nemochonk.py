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

"""NemoChonk (Mistral 5) hybrid cache recipe: Sparse-MQA DSA + GDP state + MTP.

Every component shares one LCM cache arena at prefix granularity 64 (the DSA
kernel page size, so no page subdivision is needed):

* **Target sparse-MQA layers** (12 on Flash, 8 on Nano):
  - ``latent_kv``: 528 B/token packed FP8 ``[K e4m3 (256) | V e4m3 (256) | 4 fp32
    pow2 scales]`` (``uint8``, shape ``(64, 1, 528)``), or 1024 B/token BF16
    ``[K | V]`` when ``--kv-cache-dtype bfloat16`` overrides FP8.
  - ``index_k``: 132 B/token ``fp8_scaled`` index-K plane (``uint8``, shape
    ``(64, 132)``) on its own plane, sharing the ``full_attention`` group so it
    is allocated, prefix-matched, transferred, and freed with the KV rows.
* **GDP linear-attention layers** (40 on Flash, 32 on Nano):
  - Split into ``ceil(num_gdp / num_target_attn)`` state groups (4 groups of 10
    on Flash, 4 groups of 8 on Nano) so every state layer rides in a target
    attention layer's ``slot.{occurrence}`` plane with zero extra planes.
  - ``conv_state``: BF16 ``((1 + n) * H_k * D_k + n * H_v * D_v) / tp`` by
    ``conv_kernel_size - 1`` (built from ``LinearAttnConfig.conv_state_shape``).
  - ``recurrent_state``: FP32 ``(H_v / tp, D_v, D_k)`` (built from
    ``LinearAttnConfig.temporal_state_shape``).
* **MTP draft layer** (1 layer on Flash and Nano):
  - Joins ``full_attention`` on its own ``slot.{occurrence}`` plane: 1024 B/token
    BF16 ``[K | V]`` (``bfloat16``, shape ``(64, 1, 512)``) plus its own 132 B/token
    ``index_k`` plane.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace
from functools import cached_property

import torch
from typing_extensions import override

from tokenspeed.runtime.layers.attention.configs.base import AttnConfig
from tokenspeed.runtime.layers.attention.configs.dsa import (
    DSAConfig,
    dsa_history_gather_workspace_bytes,
    dsa_kvp_history_prefill,
)
from tokenspeed.runtime.layers.attention.configs.linear_attn import LinearAttnConfig
from tokenspeed.runtime.layers.attention.kv_cache.recipes.base import CacheRecipe
from tokenspeed.runtime.layers.attention.kv_cache.recipes.cache_runtime import (
    require_positive_int,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.ordinary import (
    index_k_field,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import (
    CacheFieldSpec,
    CacheLayout,
    cache_dtype_name,
    scatter_stored_dtype_name,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (
    FULL_ATTENTION,
    LINEAR_ATTENTION,
    CacheGroupDeclaration,
)

NEMOCHONK_PREFIX_GRANULARITY = 64


def _require_dsa_config(config: AttnConfig, role: str) -> DSAConfig:
    spec = config.component(DSAConfig)
    if spec is None:
        raise TypeError(f"NemoChonk {role} cache requires a DSA component")
    return spec


def _require_linear_config(config: AttnConfig) -> LinearAttnConfig:
    spec = config.component(LinearAttnConfig)
    if spec is None:
        raise TypeError("NemoChonk target cache requires a linear-attention component")
    return spec


def _target_layer_types(config: AttnConfig, num_layers: int) -> tuple[str, ...]:
    num_layers = require_positive_int("num_attention_layers", num_layers)
    linear_layer_ids = _require_linear_config(config).layer_ids
    if len(linear_layer_ids) != len(set(linear_layer_ids)) or any(
        layer_id < 0 or layer_id >= num_layers for layer_id in linear_layer_ids
    ):
        raise ValueError(
            "NemoChonk linear-attention layer ids must be unique and inside "
            f"[0, {num_layers})"
        )
    linear_set = set(linear_layer_ids)
    layer_types = tuple(
        LINEAR_ATTENTION if layer_id in linear_set else FULL_ATTENTION
        for layer_id in range(num_layers)
    )
    if FULL_ATTENTION not in layer_types or LINEAR_ATTENTION not in layer_types:
        raise ValueError(
            "NemoChonk cache requires both GDP linear-attention and sparse-MQA "
            "full-attention layers"
        )
    return layer_types


def _balanced_state_groups(layer_types: tuple[str, ...]) -> tuple[str, ...]:
    """Assign GDP layers evenly across ``ceil(num_gdp / num_attn)`` state groups.

    Unlike ``split_recurrent_state_groups`` (which resets per ``*`` layer and
    overflows by +1 when a model has leading and trailing ``M`` runs as both
    NemoChonk checkpoints do), round-robin balancing guarantees every state
    group has at most ``num_attn`` occurrences (Nano: 4 groups of 8; Flash: 4
    groups of 10), so every GDP state aliases existing target ``slot.*`` planes
    and adds zero extra planes with or without an MTP draft layer.
    """
    num_attn = sum(t == FULL_ATTENTION for t in layer_types)
    num_linear = sum(t == LINEAR_ATTENTION for t in layer_types)
    num_groups = math.ceil(num_linear / num_attn)
    groups: list[str] = []
    linear_idx = 0
    for layer_type in layer_types:
        if layer_type == FULL_ATTENTION:
            groups.append(FULL_ATTENTION)
        else:
            groups.append(f"{LINEAR_ATTENTION}_{linear_idx % num_groups}")
            linear_idx += 1
    return tuple(groups)


class NemoChonkRecipe(CacheRecipe):
    """NemoChonk hybrid cache: packed FP8 Sparse-MQA + index-K + GDP state + BF16 MTP."""

    family = "nemochonk"
    uses_paged_state_verify = True

    @cached_property
    def _target_dsa(self) -> DSAConfig:
        return _require_dsa_config(self.attn_config, "target")

    @cached_property
    def _target_linear(self) -> LinearAttnConfig:
        # GDP state is verified in FP32 only; refuse a BF16 request instead of
        # silently keeping FP32 or serving an unverified state precision.
        if self.server_args.mamba_ssm_dtype != "float32":
            raise ValueError(
                "NemoChonk GDP keeps its recurrent state in FP32; "
                f"--mamba-ssm-dtype {self.server_args.mamba_ssm_dtype} is unsupported"
            )
        return _require_linear_config(self.attn_config)

    @cached_property
    def target_layer_types(self) -> tuple[str, ...]:
        return _target_layer_types(self.attn_config, self.num_target_layers)

    @cached_property
    def target_group_ids(self) -> tuple[str, ...]:
        return _balanced_state_groups(self.target_layer_types)

    @cached_property
    def group_ids(self) -> tuple[str, ...]:
        return self.target_group_ids + (FULL_ATTENTION,) * self.num_draft_layers

    @cached_property
    def layer_types(self) -> tuple[str, ...]:
        return tuple(
            FULL_ATTENTION if group_id == FULL_ATTENTION else LINEAR_ATTENTION
            for group_id in self.group_ids
        )

    @property
    @override
    def prefix_granularity(self) -> int:
        return NEMOCHONK_PREFIX_GRANULARITY

    @property
    @override
    def max_padding_fraction(self) -> float:
        # Index-K and BF16 MTP planes widen the arena beyond the GDP-only state slab.
        return float("inf")

    @override
    def groups(self) -> tuple[CacheGroupDeclaration, ...]:
        shard_count = self.attn_config.kvp_size
        return tuple(
            (
                (
                    replace(spec, shard_count=shard_count)
                    if spec.group_id == FULL_ATTENTION
                    else spec
                ),
                fields,
            )
            for spec, fields in super().groups()
        )

    def _latent_field(
        self, config: AttnConfig, layer_id: int, plane_id: str
    ) -> CacheFieldSpec:
        spec = _require_dsa_config(
            config, "target" if layer_id < self.num_target_layers else "draft"
        )
        row_elements = spec.cache_row_elements(config)
        return CacheFieldSpec(
            f"layer.{layer_id}.latent_kv",
            plane_id,
            (self.prefix_granularity, 1, row_elements),
            scatter_stored_dtype_name(config.kv_cache_dtype),
        )

    @override
    def fields_for_layer(
        self, layer_id: int, group_id: str, occurrence: int
    ) -> tuple[CacheFieldSpec, ...]:
        if group_id == FULL_ATTENTION:
            is_draft_layer = layer_id >= self.num_target_layers
            config = self.draft_attn_config if is_draft_layer else self.attn_config
            if config is None:
                raise TypeError(
                    "NemoChonk draft attention layer requires a draft attention config"
                )
            # Keep draft MTP latent planes distinct from target slot.* planes so
            # GDP state groups can only ever alias target attention planes.
            plane_id = (
                f"draft.slot.{layer_id - self.num_target_layers}"
                if is_draft_layer
                else f"slot.{occurrence}"
            )
            latent = self._latent_field(config, layer_id, plane_id)
            return (
                latent,
                index_k_field(config, self.prefix_granularity, layer_id),
            )
        # GDP state: BF16 conv_state + FP32 recurrent_state, built directly from
        # LinearAttnConfig (which accounts for num_householder in conv_state_shape).
        plane_id = f"slot.{occurrence}"
        linear = self._target_linear
        return (
            CacheFieldSpec(
                f"layer.{layer_id}.conv_state",
                plane_id,
                linear.conv_state_shape,
                cache_dtype_name(torch.bfloat16),
                exact_page_stride=False,
            ),
            CacheFieldSpec(
                f"layer.{layer_id}.recurrent_state",
                plane_id,
                linear.temporal_state_shape,
                cache_dtype_name(torch.float32),
                exact_page_stride=False,
            ),
        )

    @override
    def packing(self, groups: tuple[CacheGroupDeclaration, ...]) -> Mapping[str, int]:
        fields_by_group = {spec.group_id: fields for spec, fields in groups}
        attn_page_bytes = sum(
            field.payload_bytes
            for field in fields_by_group[FULL_ATTENTION]
            if field.plane_id == "slot.0"
        )
        first_state = f"{LINEAR_ATTENTION}_0"
        gdp_state_bytes = sum(
            field.payload_bytes
            for field in fields_by_group[first_state]
            if field.plane_id == "slot.0"
        )
        # Smallest attention packing whose slot.0 plane holds one full GDP layer state.
        full_packing = max(1, math.ceil(gdp_state_bytes / attn_page_bytes))
        state_packing = max(1, (full_packing * attn_page_bytes) // gdp_state_bytes)
        return {
            spec.group_id: (
                full_packing if spec.group_id == FULL_ATTENTION else state_packing
            )
            for spec, _ in groups
        }

    @override
    def check_layout(self, layout: CacheLayout) -> None:
        """One latent plane + one index-K plane per attention layer (target + MTP).

        GDP state groups alias the target attention ``slot.*`` planes, so they
        must add zero planes.
        """
        num_attn_layers = sum(group_id == FULL_ATTENTION for group_id in self.group_ids)
        expected = 2 * num_attn_layers
        if len(layout.plane_bytes) != expected:
            raise ValueError(
                f"NemoChonk LCM requires {num_attn_layers} latent planes plus "
                f"{num_attn_layers} index-K planes ({expected} total), got "
                f"{len(layout.plane_bytes)}"
            )

    @override
    def workspace_bytes(self) -> int:
        """GDP verify scratch (when speculating) plus DSA KVP history gather workspace."""
        total = 0
        if dsa_kvp_history_prefill(self.attn_config):
            total += dsa_history_gather_workspace_bytes(
                self.attn_config, max_model_len=self.attn_config.context_len
            )
        if (
            self.num_draft_layers > 0
            and self.server_args.disaggregation_mode != "prefill"
        ):
            verify_rows = self.attn_config.max_bs * (
                int(self.server_args.speculative_num_draft_tokens or 1) + 1
            )
            gdp_state_per_row = sum(
                field.payload_bytes
                for spec, fields in self.groups()
                if spec.attn_kind == "state"
                for field in fields
            )
            total += verify_rows * gdp_state_per_row
        return total

    @override
    def select_num_lcm_blocks(self, layout: CacheLayout, *, max_lcm_blocks: int) -> int:
        if self.token_limit is None:
            return max_lcm_blocks
        return min(
            max_lcm_blocks, max(1, self.parents_needed(layout, self.token_limit))
        )

    @override
    def token_capacity(self, layout: CacheLayout, num_lcm_blocks: int) -> int:
        upper = self.token_limit
        if upper is None:
            full_packing = dict(layout.group_packing)[FULL_ATTENTION]
            upper = (
                num_lcm_blocks
                * full_packing
                * self._shard_counts[FULL_ATTENTION]
                * layout.prefix_granularity
            )
        return self._capacity_from_parents(layout, num_lcm_blocks, upper_bound=upper)
