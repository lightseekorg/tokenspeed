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

"""Kimi-K3 cache recipe: MLA latents plus KDA recurrent state groups.

The MLA layers and the KDA state layers live in one arena at P=128. MLA pages
are dense and pin the smallest packing whose plane width covers one per-layer
KDA state (12 at attn tp=8 with the default FP32 state, 6 with BF16); the state
groups pack to match the MLA plane's byte width so no parent is wasted. KDA
decode history lives outside the arena, in request-slot workspace.

Kimi-K3.1 (a DSA target config) adds one index-K plane per MLA target layer
in the full-attention group, beside its latent plane: the index keys share
the latent rows' pages, prefix matches, transfers and lifetime. Index-K
planes hold no KDA state, so they do not change the packing.

A draft's layers join the full-attention group: MLA latent planes for an MLA
draft, K and V planes for a GQA (MHA) block draft. A GQA or MLA block draft
whose every layer slides owns a sliding-window group instead, which retains
only its window and which KVP leaves unsharded. Its layers share the target's
``slot.0..`` MLA planes across separate cache groups (1 latent plane per MLA
draft layer; K and V planes per GQA draft layer), adding extra slot planes only
when the draft needs more slot planes than the target has MLA layers.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace
from functools import cached_property

import torch
from typing_extensions import override

from tokenspeed.runtime.layers.attention.configs.base import (
    AttnConfig,
    SoftmaxAttnConfig,
)
from tokenspeed.runtime.layers.attention.configs.dsa import (
    DSAConfig,
    dsa_history_gather_workspace_bytes,
    dsa_kvp_history_prefill,
)
from tokenspeed.runtime.layers.attention.configs.linear_attn import LinearAttnConfig
from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig
from tokenspeed.runtime.layers.attention.configs.mla import MLAConfig
from tokenspeed.runtime.layers.attention.kv_cache.recipes.base import (
    CacheRecipe,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.cache_runtime import (
    require_positive_int,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.kda import (
    kda_recurrent_state_dtype,
    kda_state_fields,
    kda_verify_workspace_bytes,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.ordinary import (
    index_k_field,
    mha_layer_fields,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import (
    CacheFieldSpec,
    CacheLayout,
    scatter_stored_dtype_name,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (
    FULL_ATTENTION,
    LINEAR_ATTENTION,
    CacheGroupDeclaration,
    SlidingWindowTokens,
)

_SLIDING_ATTENTION = "sliding_attention"
DRAFT_SLIDING_ATTENTION = "draft_sliding_attention"
_DRAFT_PAGE_STRIDE_ALIGNMENT_BYTES = 16

_KIMI_K3_LAYERS = 93
_KIMI_K3_KDA_LAYERS = 69
_KIMI_K3_MLA_LAYERS = 24
_KIMI_K3_PREFIX_GRANULARITY = 128
_KIMI_K3_STATE_GROUPS = 3


def _one_based_layers(value: object, name: str, num_layers: int) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{name} must be a list or tuple of 1-based layer numbers")
    layers = tuple(value)
    if any(isinstance(layer, bool) or not isinstance(layer, int) for layer in layers):
        raise ValueError(f"{name} must contain integer layer numbers")
    if len(layers) != len(set(layers)):
        raise ValueError(f"{name} contains duplicate layer numbers")
    if any(layer < 1 or layer > num_layers for layer in layers):
        raise ValueError(f"{name} contains a layer outside 1..{num_layers}")
    return tuple(sorted(layers))


class KimiK3Recipe(CacheRecipe):
    """Kimi-K3: MLA full-attention layers plus three KDA state groups.

    Draft layers are continuation layers of the one big model and join the
    target's full-attention group, sharing its packing and page-id space:
    an MLA draft as latent planes, a GQA block draft as K and V planes. A GQA
    or MLA block draft that only reads a sliding window keeps its pages in a
    sliding-window group of its own (:attr:`draft_window_tokens`), inside the
    target's MLA planes without page sharding.
    """

    family = "kimi_k3"
    uses_paged_state_verify = True

    # ---- layer vocabulary ----

    @property
    def _text_config(self):
        return self.model_config.hf_text_config

    @cached_property
    def target_group_ids(self) -> tuple[str, ...]:
        """Map every target layer to one full-attention or KDA cache group."""
        num_layers = require_positive_int(
            "num_hidden_layers", self._text_config.num_hidden_layers
        )
        linear = self._text_config.linear_attn_config
        if not isinstance(linear, Mapping):
            raise TypeError("linear_attn_config must be a mapping")
        kda_layers = _one_based_layers(
            linear.get("kda_layers"), "linear_attn_config.kda_layers", num_layers
        )
        kda_layer_ids = tuple(layer - 1 for layer in kda_layers)
        kda_layer_id_set = set(kda_layer_ids)
        full_layer_ids = tuple(
            layer_id
            for layer_id in range(num_layers)
            if layer_id not in kda_layer_id_set
        )
        if not kda_layer_ids or not full_layer_ids:
            raise ValueError(
                "Kimi-K3 cache requires both KDA and full-attention layers, got "
                f"{len(kda_layer_ids)} and {len(full_layer_ids)}"
            )
        if num_layers == _KIMI_K3_LAYERS and (
            len(kda_layer_ids) != _KIMI_K3_KDA_LAYERS
            or len(full_layer_ids) != _KIMI_K3_MLA_LAYERS
        ):
            raise ValueError(
                f"{_KIMI_K3_LAYERS}-layer Kimi-K3 requires "
                f"{_KIMI_K3_KDA_LAYERS} KDA and {_KIMI_K3_MLA_LAYERS} MLA "
                f"layers, got {len(kda_layer_ids)} and {len(full_layer_ids)}"
            )
        if len(kda_layer_ids) % _KIMI_K3_STATE_GROUPS:
            raise ValueError(
                "Kimi-K3 cache requires the KDA layer count to divide into "
                f"{_KIMI_K3_STATE_GROUPS} state groups, got {len(kda_layer_ids)}"
            )
        if "full_attn_layers" in linear:
            declared = [
                layer
                for layer in linear["full_attn_layers"]
                if not (isinstance(layer, int) and layer > num_layers)
            ]
            declared_full = _one_based_layers(
                declared,
                "linear_attn_config.full_attn_layers",
                num_layers,
            )
            if declared_full != tuple(layer_id + 1 for layer_id in full_layer_ids):
                raise ValueError(
                    "linear_attn_config.full_attn_layers must equal the "
                    "kda_layers complement"
                )

        group_ids = [FULL_ATTENTION] * num_layers
        per_group = len(kda_layer_ids) // _KIMI_K3_STATE_GROUPS
        for index, layer_id in enumerate(kda_layer_ids):
            group_ids[layer_id] = f"{LINEAR_ATTENTION}_{index // per_group}"
        return tuple(group_ids)

    @property
    @override
    def num_target_layers(self) -> int:
        return len(self.target_group_ids)

    @cached_property
    def draft_window_tokens(self) -> int | None:
        """Retained window for an all-sliding GQA or MLA block draft, or None.

        Such a draft owns a sliding-window group: its layers read nothing
        older than the window, so the group keeps that window rather than the
        whole history. KVP leaves it unsharded: PD cannot transfer K/V head
        rows out of a page-sharded group for GQA, and MLA DCP cannot combine
        ``local_visible_lens`` with a sliding window.
        """
        config = self.draft_attn_config
        if not self.num_draft_layers or not config.draft_block_decode:
            return None
        softmax = config.component(SoftmaxAttnConfig)
        if isinstance(softmax, DSAConfig) or not isinstance(
            softmax, (MHAConfig, MLAConfig)
        ):
            return None
        hf_config = getattr(self.draft_model_config, "hf_config", None)
        if hf_config is None:
            return None
        from tokenspeed.runtime.layers.attention.configs.base import (
            get_dflash_sliding_window_tokens,
        )

        return get_dflash_sliding_window_tokens(
            hf_config, num_layers=self.num_draft_layers
        )

    @cached_property
    def group_ids(self) -> tuple[str, ...]:
        draft_group = (
            FULL_ATTENTION
            if self.draft_window_tokens is None
            else DRAFT_SLIDING_ATTENTION
        )
        return self.target_group_ids + (draft_group,) * self.num_draft_layers

    @cached_property
    def layer_types(self) -> tuple[str, ...]:
        return tuple(
            (
                FULL_ATTENTION
                if group_id == FULL_ATTENTION
                else (
                    _SLIDING_ATTENTION
                    if group_id == DRAFT_SLIDING_ATTENTION
                    else LINEAR_ATTENTION
                )
            )
            for group_id in self.group_ids
        )

    @property
    @override
    def sliding_window_tokens(self) -> SlidingWindowTokens:
        if self.draft_window_tokens is None:
            return None
        return (None,) * self.num_target_layers + (
            self.draft_window_tokens,
        ) * self.num_draft_layers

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

    # ---- geometry ----

    @property
    @override
    def prefix_granularity(self) -> int:
        return _KIMI_K3_PREFIX_GRANULARITY

    @property
    @override
    def max_padding_fraction(self) -> float:
        # Draft MLA and K3.1 index-K planes widen the arena past the target-only bound.
        if self.num_draft_layers or self.num_index_k_planes:
            return float("inf")
        return 0.25

    # ---- fields ----

    @cached_property
    def num_index_k_planes(self) -> int:
        """Index-K planes: one per target MLA layer under a DSA target
        config (Kimi-K3.1), none for Kimi-K3. Draft layers never get one."""
        if not isinstance(self.attn_config.component(MLAConfig), DSAConfig):
            return 0
        return sum(group_id == FULL_ATTENTION for group_id in self.target_group_ids)

    @cached_property
    def _kda_shapes(self):
        """(conv shape, recurrent shape) per rank, from the linear component.

        Geometry, TP width, and divisibility validation live on
        ``LinearAttnConfig`` (sourced from ``mapping.linear_attn``); the
        recipe only validates the cache-dtype contract around them.
        """
        cache_dtype = self.attn_config.kv_cache_dtype
        if cache_dtype not in (torch.float8_e4m3fn, torch.bfloat16):
            raise ValueError(
                "Kimi-K3 cache requires mla_cache_dtype in "
                f"{{torch.float8_e4m3fn, torch.bfloat16}}, got {cache_dtype}"
            )
        if self.attn_config.kv_cache_quant_method == "per_token_head":
            raise ValueError("Kimi-K3 cache does not support per_token_head MLA cache")
        if getattr(self._text_config, "mla_use_nope", None) is not True:
            raise ValueError("Kimi-K3 cache requires mla_use_nope=True")
        linear_attn = self.attn_config.component(LinearAttnConfig)
        if linear_attn is None:
            raise ValueError("Kimi-K3 cache requires a linear-attention component")
        return (linear_attn.conv_state_shape, linear_attn.temporal_state_shape)

    @cached_property
    def _recurrent_dtype(self) -> torch.dtype:
        return kda_recurrent_state_dtype(self.server_args)

    def _mla_latent_field(
        self, config: AttnConfig, layer_id: int, plane_id: str
    ) -> CacheFieldSpec:
        spec = config.component(MLAConfig)
        latent_width = spec.kv_lora_rank + spec.qk_rope_head_dim
        return CacheFieldSpec(
            f"layer.{layer_id}.latent_kv",
            plane_id,
            (self.prefix_granularity, 1, latent_width),
            scatter_stored_dtype_name(config.kv_cache_dtype),
        )

    @override
    def fields_for_layer(
        self, layer_id: int, group_id: str, occurrence: int
    ) -> tuple[CacheFieldSpec, ...]:
        plane_id = f"slot.{occurrence}"
        if group_id == DRAFT_SLIDING_ATTENTION:
            if isinstance(
                self.draft_attn_config.component(SoftmaxAttnConfig), MLAConfig
            ):
                # Sliding MLA block draft: one contiguous latent plane per
                # layer, matching FULL_ATTENTION without page sharding.
                return (
                    self._mla_latent_field(self.draft_attn_config, layer_id, plane_id),
                )
            fields = mha_layer_fields(
                self.draft_attn_config, self.prefix_granularity, layer_id, occurrence
            )
            # K and V take one MLA plane each. The attention kernels read the
            # view's page stride, and the KV write needs it 16-byte aligned.
            return (
                tuple(
                    replace(
                        field,
                        plane_id=f"slot.{2 * occurrence + index}",
                        exact_page_stride=False,
                        page_stride_alignment_bytes=_DRAFT_PAGE_STRIDE_ALIGNMENT_BYTES,
                    )
                    for index, field in enumerate(fields[:2])
                )
                + fields[2:]
            )
        if group_id == FULL_ATTENTION:
            config = (
                self.attn_config
                if layer_id < self.num_target_layers
                else self.draft_attn_config
            )
            if isinstance(config.component(SoftmaxAttnConfig), MHAConfig):
                # A GQA block draft (the target's layers are always MLA): K
                # and V pages in planes of their own, at this plan's page size.
                return mha_layer_fields(
                    config, self.prefix_granularity, layer_id, occurrence
                )
            latent = self._mla_latent_field(config, layer_id, plane_id)
            if isinstance(config.component(MLAConfig), DSAConfig):
                # Own plane (latent stride = payload), same group: moves with latent.
                return (
                    latent,
                    index_k_field(config, self.prefix_granularity, layer_id),
                )
            return (latent,)
        conv_shape, recurrent_shape = self._kda_shapes
        return kda_state_fields(
            layer_id,
            plane_id,
            conv_shape=conv_shape,
            recurrent_shape=recurrent_shape,
            recurrent_state_dtype=self._recurrent_dtype,
        )

    # ---- packing: state groups match the MLA plane's byte width ----

    @override
    def packing(self, groups: tuple[CacheGroupDeclaration, ...]) -> Mapping[str, int]:
        fields_by_group = {spec.group_id: fields for spec, fields in groups}
        # First MLA layer's latent page: KDA state rides beside it in plane slot.0.
        mla_page_bytes = sum(
            field.payload_bytes
            for field in fields_by_group[FULL_ATTENTION]
            if field.plane_id == "slot.0"
        )
        first_state = f"{LINEAR_ATTENTION}_0"
        linear_plane_bytes = sum(
            field.payload_bytes
            for field in fields_by_group[first_state]
            if field.plane_id == "slot.0"
        )
        # The smallest packing whose plane width covers one per-layer KDA
        # state, so the state page rides inside the MLA plane at the least
        # parent granularity. Attn tp=8 gives the historical 12; attention-DP
        # (tp < 8) grows the state 8/tp-fold and the packing follows it up,
        # while larger tp shrinks the state and the parent with it.
        mla_packing = max(1, -(-linear_plane_bytes // mla_page_bytes))
        if DRAFT_SLIDING_ATTENTION in fields_by_group:
            key = fields_by_group[DRAFT_SLIDING_ATTENTION][0]
            if key.exact_page_stride:
                # Contiguous sliding-window latent planes require
                # mla_plane_bytes to be an exact multiple of payload_bytes so
                # LatentPlanes.from_buffers sees payload_bytes == stride.
                step = key.payload_bytes // math.gcd(mla_page_bytes, key.payload_bytes)
                mla_packing = -(-mla_packing // step) * step
        linear_packing = max(1, mla_packing * mla_page_bytes // linear_plane_bytes)
        packing = {
            spec.group_id: (
                mla_packing if spec.group_id == FULL_ATTENTION else linear_packing
            )
            for spec, _ in groups
        }
        if DRAFT_SLIDING_ATTENTION in fields_by_group:
            key = fields_by_group[DRAFT_SLIDING_ATTENTION][0]
            mla_plane_bytes = mla_packing * mla_page_bytes
            if key.exact_page_stride:
                draft_packing = mla_plane_bytes // key.payload_bytes
            else:
                # As many K (or V) pages as fit one MLA plane at an aligned
                # stride. KVP does not shard the group, so a sharded arena
                # holds fewer window tokens per parent than history tokens.
                stride_unit = math.lcm(
                    key.element_size, key.page_stride_alignment_bytes
                )
                draft_packing = next(
                    (
                        count
                        for count in range(mla_plane_bytes // key.payload_bytes, 0, -1)
                        if mla_plane_bytes % (count * stride_unit) == 0
                    ),
                    None,
                )
            if draft_packing is None or draft_packing < 1:
                raise ValueError(
                    f"a draft K page of {key.payload_bytes} bytes does not fit "
                    f"the {mla_plane_bytes}-byte MLA plane"
                )
            packing[DRAFT_SLIDING_ATTENTION] = draft_packing
        return packing

    @override
    def check_layout(self, layout: CacheLayout) -> None:
        """One plane per MLA layer, the planes of a draft in the MLA group,
        and one index-K plane per DSA layer -- no more.

        The KDA state groups pack to the MLA plane's byte width precisely so
        they ride inside those planes; a plane of their own means the packing
        did not divide and the parent grew.

        A draft layer in the MLA group costs one plane when it plans the
        target's attention (an MTP depth or MLA draft: one latent) and two when
        it plans its own family (a DFlash GQA stack: K and V head rows),
        because the planes a layer occupies are the fields its config declares.
        A sliding draft group shares the ``slot.0..`` planes with the target's
        MLA layers across separate cache groups: one latent plane per layer for
        a sliding MLA draft, or two equally wide K and V planes per layer for a
        sliding GQA draft (since GQA kernels read V at K's page stride). That
        gives ``max(num_mla_layers, num_draft_planes)`` slot planes in total,
        adding planes only when the sliding draft needs more than the target.
        """
        num_mla_layers = sum(
            group_id == FULL_ATTENTION for group_id in self.target_group_ids
        )
        planes_per_draft_layer = (
            1
            if self.draft_attn_config is None
            or self.draft_attn_config.component(MLAConfig) is not None
            else 2
        )
        draft_slides = self.draft_window_tokens is not None
        num_draft_planes = planes_per_draft_layer * self.num_draft_layers
        if draft_slides:
            # Sliding draft layers share slot.0.. planes with target MLA
            # layers across separate cache groups rather than adding new ones.
            expected = max(num_mla_layers, num_draft_planes) + self.num_index_k_planes
        else:
            expected = num_mla_layers + num_draft_planes + self.num_index_k_planes
        if len(layout.plane_bytes) != expected:
            if draft_slides:
                raise ValueError(
                    f"Kimi-K3 LCM with sliding draft requires "
                    f"{max(num_mla_layers, num_draft_planes)} slot planes plus "
                    f"{self.num_index_k_planes} index-K planes, got "
                    f"{len(layout.plane_bytes)}"
                )
            raise ValueError(
                f"Kimi-K3 LCM requires {num_mla_layers} target planes (one per "
                f"MLA layer) plus {num_draft_planes} draft planes and "
                f"{self.num_index_k_planes} index-K planes, got "
                f"{len(layout.plane_bytes)}"
            )
        if draft_slides and planes_per_draft_layer == 2:
            plane_bytes = dict(layout.plane_bytes)
            for occurrence in range(self.num_draft_layers):
                key_plane, value_plane = (
                    plane_bytes[f"slot.{2 * occurrence + index}"] for index in range(2)
                )
                if key_plane != value_plane:
                    raise ValueError(
                        f"Kimi-K3 draft layer {occurrence} has K and V planes of "
                        f"{key_plane} and {value_plane} bytes; they must match"
                    )

    # ---- extras ----

    @override
    def workspace_bytes(self) -> int:
        """Execution-slot KDA history and verify staging, plus DSA prefill gathers."""
        history = 0
        if dsa_kvp_history_prefill(self.attn_config):
            history = dsa_history_gather_workspace_bytes(
                self.attn_config, max_model_len=self.attn_config.context_len
            )
        if self.server_args.disaggregation_mode == "prefill":
            return history
        width = max(int(self.attn_config.speculative_num_draft_tokens or 1), 1)
        return history + kda_verify_workspace_bytes(
            self.attn_config,
            self.groups(),
            draft_token_num=width,
        )

    # ---- capacity: the scheduler's concurrency decides, then a search ----

    @override
    def select_num_lcm_blocks(self, layout: CacheLayout, *, max_lcm_blocks: int) -> int:
        if self.token_limit is None:
            return max_lcm_blocks
        # A token limit caps history, not the unsharded KDA working set.
        # Use the same per-group demand as the inverse capacity calculation.
        return min(max_lcm_blocks, self.parents_needed(layout, self.token_limit))

    @override
    def token_capacity(self, layout: CacheLayout, num_lcm_blocks: int) -> int:
        upper = self.token_limit
        if upper is None:
            # Search bound in logical tokens, not per-rank physical rows.
            # parents_needed still accounts for unsharded KDA state/reservations.
            full_packing = dict(layout.group_packing)[FULL_ATTENTION]
            upper = (
                num_lcm_blocks
                * full_packing
                * self._shard_counts[FULL_ATTENTION]
                * layout.prefix_granularity
            )
        return self._capacity_from_parents(layout, num_lcm_blocks, upper_bound=upper)
