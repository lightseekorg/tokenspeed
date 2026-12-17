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

"""The four ordinary cache families: MHA, MLA, DSA, MSA.

One recipe serves all four, and a heterogeneous draft too: what a layer costs
is dispatched on the attention config that owns it, so an MLA target with an
MHA draft is just layers with two different geometries in one plan.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import cached_property

import torch
from typing_extensions import override

from tokenspeed.runtime.configs.model_config import ModelConfig
from tokenspeed.runtime.configs.qwen3_5_config import QWEN3_5_ARCHITECTURES
from tokenspeed.runtime.configs.qwen4_exp_config import QWEN4_ARCHITECTURES
from tokenspeed.runtime.layers.attention.configs.base import (
    SoftmaxAttnConfig,
)
from tokenspeed.runtime.layers.attention.configs.dsa import (
    DSAConfig,
    dsa_history_gather_workspace_bytes,
    dsa_kvp_history_prefill,
)
from tokenspeed.runtime.layers.attention.kernel_page_sizes import MSA_PAGE_SIZE
from tokenspeed.runtime.layers.attention.kv_cache.recipes.base import (
    CacheRecipe,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import (
    CacheFieldSpec,
    CacheLayout,
    cache_dtype_name,
    mxfp8_kv_scale_fields,
    scatter_stored_dtype_name,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (
    DRAFT_SLIDING_ATTENTION,
    FULL_ATTENTION,
    MXFP8_KV_SCALE_TILE_TOKENS,
    SLIDING_ATTENTION,
    CacheGroupDeclaration,
    SlidingWindowTokens,
    layer_attn_kind_windows,
    layer_group_ids,
)
from tokenspeed.runtime.utils.env import envs
from tokenspeed.runtime.utils.hf_transformers_utils import model_loader_architectures

# The identity grain when no kernel needs a wider page: a flexible kernel runs
# at the block span, and 64 tokens is the page of the fixed-page MHA, MLA and
# DSA kernels (kernel_page_sizes.py).
_MIN_PREFIX_GRANULARITY = 64

_QWEN3_MHA_ARCHITECTURES = frozenset(
    {
        "Qwen3ForCausalLM",
        "Qwen3MoeForCausalLM",
        "Qwen3ASRForConditionalGeneration",
        "Qwen3OmniMoeForConditionalGeneration",
    }
)
_QWEN_MHA_ARCHITECTURES = (
    _QWEN3_MHA_ARCHITECTURES | QWEN3_5_ARCHITECTURES | QWEN4_ARCHITECTURES
)


class OrdinaryRecipe(CacheRecipe):
    """MHA / MLA / DSA / MSA: one cache group per attention structure.

    Capacity comes from the profiled bytes-per-token rather than the parent
    size, and every group packs one CacheBlock per parent -- the identity
    grain is the block span.
    """

    def __init__(self, *, family, **kwargs) -> None:
        super().__init__(**kwargs)
        self.family = family
        self._uses_flat_kv: bool = False
        # Standalone cache plans can carry only the target's layer geometry.
        model = self.model_config
        if family == "mha" and isinstance(model, ModelConfig):
            profile = model.model_profile
            # A plugin profile supplies its hybrid family facts. Only Qwen3
            # MHA architectures get the Qwen layout default with a profile.
            qwen_architectures = (
                _QWEN_MHA_ARCHITECTURES if profile is None else _QWEN3_MHA_ARCHITECTURES
            )
            self._uses_flat_kv = (
                (profile is None or profile.cache_family is None)
                and not qwen_architectures.isdisjoint(
                    model_loader_architectures(model.hf_config)
                )
                and envs.TOKENSPEED_QWEN_FLAT_KV.get()
            )

    @property
    @override
    def uses_flat_kv(self) -> bool:
        return self._uses_flat_kv

    # ---- layer vocabulary ----

    @cached_property
    def group_ids(self) -> tuple[str, ...]:
        ids = _config_group_ids(self.attn_config, self.num_target_layers)
        if self.draft_attn_config is None:
            return ids
        if self.draft_window_tokens is not None:
            return ids + (DRAFT_SLIDING_ATTENTION,) * self.num_draft_layers
        return ids + _config_group_ids(self.draft_attn_config, self.num_draft_layers)

    @cached_property
    def layer_types(self) -> tuple[str, ...]:
        """Merged labels, target then draft, always one per layer.

        A side whose config labels cannot align per layer resolves to
        full-history rather than mislabeling a group: plain MLA/DSA configs
        declare no labels at all, and a NextN draft inherits the target
        hf_config's ``layer_types`` (one draft layer against 61 target
        labels).
        """
        target = tuple(self.attn_config.component(SoftmaxAttnConfig).cache_layer_types)
        if len(target) != self.num_target_layers:
            target = (FULL_ATTENTION,) * self.num_target_layers
        if self.draft_attn_config is None:
            return target
        if self.draft_window_tokens is not None:
            return target + (SLIDING_ATTENTION,) * self.num_draft_layers
        draft = tuple(
            self.draft_attn_config.component(SoftmaxAttnConfig).cache_layer_types
        )
        if len(draft) != self.num_draft_layers:
            draft = (FULL_ATTENTION,) * self.num_draft_layers
        return target + draft

    @property
    @override
    def sliding_window_tokens(self) -> SlidingWindowTokens:
        """A per-layer target window list covers only the target's layers, so
        with a draft the target and draft windows are resolved separately and
        concatenated: each draft layer takes the window given by its own layer
        type and the draft config. A single target window is returned
        unchanged and, as before, also applies to sliding draft layers. Block
        drafters mark their layers full-history, except a block draft whose
        every layer slides: it keeps :attr:`draft_window_tokens` in a group of
        its own.
        """
        target = self.attn_config.component(SoftmaxAttnConfig).sliding_window_tokens
        num_target = self.num_target_layers
        if self.draft_window_tokens is not None:
            return (
                tuple(
                    window
                    for _, window in layer_attn_kind_windows(
                        self.layer_types[:num_target], target
                    )
                )
                + (self.draft_window_tokens,) * self.num_draft_layers
            )
        if self.draft_attn_config is None or not isinstance(target, Sequence):
            return target
        draft_spec = self.draft_attn_config.component(SoftmaxAttnConfig)
        # Without one layer type per draft layer, the draft layers default to
        # full-history and have no window.
        draft = (
            draft_spec.sliding_window_tokens
            if len(tuple(draft_spec.cache_layer_types)) == self.num_draft_layers
            else None
        )
        return tuple(
            window
            for labels, windows in (
                (self.layer_types[:num_target], target),
                (self.layer_types[num_target:], draft),
            )
            for _, window in layer_attn_kind_windows(labels, windows)
        )

    @override
    def groups(self) -> tuple[CacheGroupDeclaration, ...]:
        groups = super().groups()
        if self.family not in ("mla", "dsa") or self.attn_config.kvp_size == 1:
            return groups
        # A draft window group stays unsharded (see draft_window_tokens).
        return tuple(
            (
                (
                    spec
                    if spec.group_id == DRAFT_SLIDING_ATTENTION
                    else replace(spec, shard_count=self.attn_config.kvp_size)
                ),
                fields,
            )
            for spec, fields in groups
        )

    @override
    def workspace_bytes(self) -> int:
        """The query-context-parallel history gather workspace of GPU DSA:
        one whole history of latent rows plus index-K rows packed in the
        plane's format, reserved before the arena is sized
        (``AttnConfig.__post_init__`` has already pinned the family to GPU DSA
        for ``qcp_size > 1``). One workspace serves the target and a draft that
        gathers into the target's buffers, so those two must pack index-K rows
        in the same format; a draft naming another is refused here, where both
        configs are visible. A draft that takes no query-context shard
        (``qcp_size == 1``: its own ordinary attention, as under DFlash) runs
        no gather and shares no workspace, so its format is not constrained.
        A KVP prefill over gathered histories (``dsa_kvp_history_prefill``)
        reserves the same workspace for the target alone."""
        if dsa_kvp_history_prefill(self.attn_config):
            return dsa_history_gather_workspace_bytes(
                self.attn_config, max_model_len=self.attn_config.context_len
            )
        if self.attn_config.qcp_size == 1:
            return 0
        target = self.attn_config.component(DSAConfig)
        if (
            self.draft_attn_config is not None
            and self.draft_attn_config.qcp_size > 1
            and target is not None
        ):
            draft = self.draft_attn_config.component(DSAConfig)
            draft_format = None if draft is None else draft.index_k_format
            if draft_format != target.index_k_format:
                raise ValueError(
                    "query context parallelism shares one history gather "
                    "workspace between the target and the draft, so both must "
                    "store index keys in one format; the target's "
                    f"index_k_format is {target.index_k_format!r}, the draft's "
                    f"{draft_format!r}"
                )
        return dsa_history_gather_workspace_bytes(
            self.attn_config, max_model_len=self.attn_config.context_len
        )

    @override
    def token_capacity(self, layout: CacheLayout, num_lcm_blocks: int) -> int:
        capacity = super().token_capacity(layout, num_lcm_blocks)
        if self.token_limit is not None:
            capacity = min(
                capacity,
                self.token_limit // self.prefix_granularity * self.prefix_granularity,
            )
        return capacity

    # ---- geometry ----

    @property
    @override
    def prefix_granularity(self) -> int:
        """The block span, so it holds whole pages of every kernel reading it.

        That is the lcm of a fixed-page leaf's page (the registry pins it on
        the side's config), the MSA sparse page, and the MHA MXFP8 scale tile,
        never below ``_MIN_PREFIX_GRANULARITY``.
        """
        configs = [self.attn_config]
        if self.draft_attn_config is not None:
            configs.append(self.draft_attn_config)
        pages = [_MIN_PREFIX_GRANULARITY]
        pages += [c.kernel_page_size for c in configs if c.kernel_page_size is not None]
        if self.family == "msa":
            pages.append(MSA_PAGE_SIZE)
        # Packed latent rows carry their scales inline, without a page-scale tile.
        if any(
            c.kv_cache_mxfp8 and not c.component(SoftmaxAttnConfig).is_latent_kv
            for c in configs
        ):
            pages.append(MXFP8_KV_SCALE_TILE_TOKENS)
        return math.lcm(*pages)

    @property
    @override
    def alignment(self) -> int:
        return 1

    @property
    @override
    def max_padding_fraction(self) -> float:
        # One-block packing fixes each group's stride regardless of its layer
        # count or cache dtype. Small groups can therefore have arbitrary tail
        # padding; the profiled byte budget still bounds the arena capacity.
        return float("inf")

    @override
    def packing(self, groups: tuple[CacheGroupDeclaration, ...]) -> Mapping[str, int]:
        """One CacheBlock per parent: the block span is the identity grain."""
        return {spec.group_id: 1 for spec, _ in groups}

    # ---- fields ----

    @override
    def fields_for_layer(
        self, layer_id: int, group_id: str, occurrence: int
    ) -> tuple[CacheFieldSpec, ...]:
        if layer_id < self.num_target_layers:
            config, local_layer_id = self.attn_config, layer_id
        else:
            config = self.draft_attn_config
            local_layer_id = layer_id - self.num_target_layers
        fields = _config_layer_fields(
            config,
            prefix_granularity=self.prefix_granularity,
            layer_id=layer_id,
            local_layer_id=local_layer_id,
            occurrence=occurrence,
        )
        if group_id != DRAFT_SLIDING_ATTENTION:
            return fields
        # Groups share a plane by occurrence, and a plane gives one page
        # stride per group. A draft window page differs in size from the
        # target pages at the same occurrence, so it gets planes of its own.
        return tuple(
            replace(field, plane_id=f"draft.{field.plane_id}") for field in fields
        )

    # ---- capacity: logical token caps after resident storage sizing ----

    @override
    def select_num_lcm_blocks(self, layout: CacheLayout, *, max_lcm_blocks: int) -> int:
        parent_tokens = self.prefix_granularity
        if self.token_limit is None:
            return max_lcm_blocks
        # The KVP shard count, not layout packing: a layout that packs more
        # than one CacheBlock per parent without sharding must keep the
        # unsharded floor semantics of _capped_parents.
        shard_count = max(self._shard_counts.values())
        if shard_count > 1:
            logical_pages = self.token_limit // parent_tokens
            if logical_pages < 1:
                raise ValueError(
                    "The configured token limit must hold at least one cache page"
                )
            return min(max_lcm_blocks, (logical_pages + shard_count - 1) // shard_count)
        return self._capped_parents(max_lcm_blocks, parent_tokens=parent_tokens)


def _config_group_ids(config, num_layers: int) -> tuple[str, ...]:
    """Per-layer group ids for one ordinary attention config."""
    from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig
    from tokenspeed.runtime.layers.attention.configs.msa import MSAConfig

    spec = config.component(SoftmaxAttnConfig)
    if isinstance(spec, MHAConfig | MSAConfig):
        layer_types = tuple(spec.cache_layer_types)
        if layer_types:
            ids = tuple(
                layer_group_ids(
                    layer_types=layer_types,
                    sliding_window_tokens=spec.sliding_window_tokens,
                )
            )
            if len(ids) != num_layers:
                raise ValueError("cache group ids must cover every layer")
            return ids
    return (FULL_ATTENTION,) * num_layers


def _config_layer_fields(
    config,
    *,
    prefix_granularity: int,
    layer_id: int,
    local_layer_id: int,
    occurrence: int,
) -> tuple[CacheFieldSpec, ...]:
    """What one layer costs, dispatched on the config that owns the layer.

    Every field holds ``prefix_granularity`` rows: one block spans the grain.
    """
    from tokenspeed.runtime.layers.attention.configs.dsa import DSAConfig
    from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig
    from tokenspeed.runtime.layers.attention.configs.mla import MLAConfig
    from tokenspeed.runtime.layers.attention.configs.msa import MSAConfig

    spec = config.component(SoftmaxAttnConfig)
    rows = prefix_granularity
    if isinstance(spec, DSAConfig):
        return _mla_layer_fields(config, rows, layer_id, occurrence) + (
            index_k_field(config, rows, layer_id),
        )
    if isinstance(spec, MSAConfig):
        fields = mha_layer_fields(config, rows, layer_id, occurrence)
        if local_layer_id in spec.sparse_layer_ids:
            fields += (index_k_field(config, rows, layer_id),)
        return fields
    if isinstance(spec, MLAConfig):
        return _mla_layer_fields(config, rows, layer_id, occurrence)
    if isinstance(spec, MHAConfig):
        return mha_layer_fields(config, rows, layer_id, occurrence)
    raise TypeError(f"no ordinary cache recipe for {type(spec).__name__}")


def mha_layer_fields(config, rows: int, layer_id: int, occurrence: int):
    """One MHA layer's K/V pages, with mxfp8 scale planes when enabled."""
    spec = config.component(SoftmaxAttnConfig)
    mxfp8 = bool(config.kv_cache_mxfp8)
    if mxfp8 and rows != MXFP8_KV_SCALE_TILE_TOKENS:
        raise AssertionError(
            f"mxfp8 KV cache requires {MXFP8_KV_SCALE_TILE_TOKENS}-row pages, "
            f"got {rows} (the attention kernel consumes the interleaved paged "
            "scale layout)"
        )
    kv_heads = max(spec.num_kv_heads // spec.attn_tp_size, 1)
    head_dim = spec.head_dim
    if rows <= 0 or kv_heads <= 0 or head_dim <= 0:
        raise ValueError("MHA full-attention geometry must be positive")
    shape = (rows, kv_heads, head_dim)
    kv_dtype = (
        # MXFP8 writes go through dtype-aware kernels, so the arena keeps the
        # fp8 view; the scatter-written paths fall back to uint8.
        cache_dtype_name(torch.float8_e4m3fn)
        if mxfp8
        else scatter_stored_dtype_name(config.kv_cache_dtype)
    )
    fields = (
        CacheFieldSpec(f"layer.{layer_id}.k", f"unit.{occurrence}.k", shape, kv_dtype),
        CacheFieldSpec(f"layer.{layer_id}.v", f"unit.{occurrence}.v", shape, kv_dtype),
    )
    if not mxfp8:
        return fields
    return fields + mxfp8_kv_scale_fields(
        layer_id=layer_id,
        occurrence=occurrence,
        kv_heads=kv_heads,
        head_dim=head_dim,
        prefix_granularity=rows,
    )


def _mla_layer_fields(config, rows: int, layer_id: int, occurrence: int):
    """One MLA layer's latent page, split into planes when quantized."""
    spec = config.component(SoftmaxAttnConfig)
    if rows <= 0:
        raise ValueError("MLA full-attention geometry must be positive")
    if config.kv_cache_quant_method != "per_token_head":
        row_elements = spec.cache_row_elements(config)
        return (
            CacheFieldSpec(
                f"layer.{layer_id}.latent_kv",
                f"slot.{occurrence}",
                (rows, 1, row_elements),
                scatter_stored_dtype_name(config.kv_cache_dtype),
            ),
        )
    return tuple(
        CacheFieldSpec(
            f"layer.{layer_id}.{name}",
            f"layer.{layer_id}.{name}",
            shape,
            dtype,
        )
        for name, shape, dtype in (
            (
                "latent_kv",
                (rows, 1, spec.kv_lora_rank),
                scatter_stored_dtype_name(config.kv_cache_dtype),
            ),
            (
                "latent_scale",
                (rows, 1, 1),
                cache_dtype_name(torch.float32),
            ),
            (
                "rope_k",
                (rows, 1, spec.qk_rope_head_dim),
                cache_dtype_name(config.dtype),
            ),
        )
    )


def index_k_field(config, rows: int, layer_id: int) -> CacheFieldSpec:
    """The sparse indexer's key rows for one layer (DSA bytes, MSA elements).

    Args:
        config: The attention config owning the layer.
        rows: Token rows per cache page: the recipe's prefix granularity.
        layer_id: The layer's id in the merged plan.
    """
    from tokenspeed.runtime.layers.attention.configs.dsa import (
        DSAConfig,
        index_k_plane_dtype,
        index_k_row_bytes,
    )
    from tokenspeed.runtime.layers.attention.configs.msa import MSAConfig

    spec = config.component(SoftmaxAttnConfig)
    if isinstance(spec, MSAConfig) and spec.index_cache_dtype in ("nvfp4", "mxfp4"):
        return CacheFieldSpec(
            f"layer.{layer_id}.index_k",
            f"layer.{layer_id}.index_k",
            (
                rows,
                spec.index_head_dim // 2
                + spec.index_head_dim
                // (16 if spec.index_cache_dtype == "nvfp4" else 32),
            ),
            "uint8",
        )
    if isinstance(spec, DSAConfig):
        # One plane layout per index_k_format: FP8 or MXFP4 keys plus scales
        # as uint8 bytes, or the bf16 keys unquantized (configs/dsa.py).
        if spec.index_k_format in ("fp8_scaled", "mxfp4"):
            return CacheFieldSpec(
                f"layer.{layer_id}.index_k",
                f"layer.{layer_id}.index_k",
                (rows, index_k_row_bytes(spec.index_head_dim, spec.index_k_format)),
                "uint8",
            )
        return CacheFieldSpec(
            f"layer.{layer_id}.index_k",
            f"layer.{layer_id}.index_k",
            (rows, spec.index_head_dim),
            cache_dtype_name(index_k_plane_dtype(spec.index_k_format)),
        )
    return CacheFieldSpec(
        f"layer.{layer_id}.index_k",
        f"layer.{layer_id}.index_k",
        (rows, spec.index_head_dim),
        cache_dtype_name(config.dtype),
    )
