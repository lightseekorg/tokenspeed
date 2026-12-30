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

"""The cache pipeline every model family runs: layers, group, pack, bind."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from functools import cached_property
from typing import TYPE_CHECKING, ClassVar

from tokenspeed.runtime.distributed.pp_stage import pp_target_cache_windows
from tokenspeed.runtime.execution.request_slots import RequestSlotLayout
from tokenspeed.runtime.layers.attention.configs.base import (
    SoftmaxAttnConfig,
)
from tokenspeed.runtime.layers.attention.configs.dsa import DSAConfig
from tokenspeed.runtime.layers.attention.configs.mha import MHAConfig
from tokenspeed.runtime.layers.attention.configs.mla import MLAConfig
from tokenspeed.runtime.layers.attention.kv_cache.recipes import (
    configured_token_limit,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.flat_kv import pack_flat_kv
from tokenspeed.runtime.layers.attention.kv_cache.recipes.ownership import (
    pipeline_cache_ownership,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import (
    CacheFieldSpec,
    CacheLayout,
    cache_field_layer_id,
    pack,
    uses_atom_pages,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.scheduler_bridge import (
    SchedulerLimits,
    capacity_model,
    scheduler_role,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (
    CacheGroupDeclaration,
    CacheGroupSpec,
    SlidingWindowTokens,
    group,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.storage import (
    compute_offload_capacity,
    independent_offload_page_counts,
    plan_cache_storage,
)

if TYPE_CHECKING:
    from tokenspeed.runtime.layers.attention.kv_cache.offload_config import (
        KVOffloadPolicy,
    )
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.setup import (
        CacheModelFamily,
        CacheSetup,
    )
    from tokenspeed.runtime.layers.attention.qsa.bf16_scratch import (
        QSABf16ScratchPlan,
    )


class CacheRecipe(ABC):
    """One model family's cache recipe.

    The pipeline is the same for every family and lives once, in :meth:`setup_for_layers`:

    ``layers -> group -> pack -> bind``

    A family fills in the seams -- which layers exist and how they collapse
    into groups, what bytes each layer costs, how tightly groups pack into a
    physical parent, and which model limits cap the agreed capacity. It never
    restates the order of the stages.
    """

    # Set as a class attribute by every subclass; OrdinaryRecipe takes it per
    # instance because its four families differ by nothing else.
    family: CacheModelFamily
    # Families whose linear backend verifies decode rounds from paged state
    # set this; their ``workspace_bytes``, less the pool's own share
    # (``pool_workspace_bytes``), is that backend's staging, which the
    # registry allocates when the pool binds.
    uses_paged_state_verify: ClassVar[bool] = False

    @property
    def peer_state_abi(self) -> dict | None:
        """State encoding for cross-layout reads, when this recipe supports them."""
        return None

    def __init__(
        self,
        *,
        server_args,
        model_config,
        attn_config,
        draft_model_config,
        draft_attn_config,
        cache_budget_bytes: int,
        probe_batch_rows: int | None,
        decode_input_tokens: int,
        overlap_schedule_depth: int,
    ) -> None:
        self.server_args = server_args
        self.model_config = model_config
        self.attn_config = attn_config
        self.draft_model_config = draft_model_config
        self.draft_attn_config = draft_attn_config
        self.cache_budget_bytes = cache_budget_bytes
        # A probe sizes the arena by a block-count floor instead of by budget.
        self.probe_batch_rows = probe_batch_rows
        self.decode_input_tokens = decode_input_tokens
        self.overlap_schedule_depth = overlap_schedule_depth

    # ------------------------------------------------------------------
    # The pipeline. One place, one order.
    # ------------------------------------------------------------------

    def setup(self) -> CacheSetup:
        """Build a complete, local cache without distributed capacity agreement."""
        from tokenspeed.runtime.layers.attention.kv_cache.recipes.capacity import (
            local_cache_capacity,
        )

        return self.setup_for_layers(
            resident_cache_window=(0, len(self.layer_types)),
            synchronize_capacity=local_cache_capacity,
        )

    def setup_for_layers(
        self,
        *,
        resident_cache_window: tuple[int, int],
        synchronize_capacity: Callable[[int, str | None], int],
    ) -> CacheSetup:
        """Pack globally, agree on resident capacity, then bind the complete plan.

        The runtime supplies the stage's cache-layer window and a collective
        over capacity limits (probe builds agree on their minimum demand).
        Errors travel through the same callback so a rank with insufficient
        memory cannot leave its peers waiting in a collective.
        """
        from tokenspeed.runtime.layers.attention.kv_cache.recipes.setup import (
            CachePoolSpec,
            CacheSetup,
        )

        groups = self.groups()
        layout = self.pack_groups(groups)
        self.check_layout(layout)
        if type(self).num_lcm_blocks is not CacheRecipe.num_lcm_blocks:
            raise TypeError(
                "cache recipes must override select_num_lcm_blocks, not "
                "num_lcm_blocks: resident memory limits are owned by the runtime"
            )
        specs = tuple(spec for spec, _ in groups)
        policy = self.offload_policy()
        independent_ids = () if policy is None else policy.independent_group_ids
        probe_parents = None
        if self.probe_batch_rows is not None:
            probe_parents = max(
                1,
                self.probe_batch_rows,
                self.parents_needed(layout, 1),
                sum(
                    -(
                        -self.probe_batch_rows
                        // (packing * self._shard_counts[group_id])
                    )
                    for group_id, packing in layout.group_packing
                    if group_id not in independent_ids
                ),
            )
        offload = (
            None
            if policy is None
            else policy.bind(
                request_slots=RequestSlotLayout(
                    self.attn_config.max_resident_requests
                ).capacity,
                device_rows=RequestSlotLayout(
                    self.attn_config.max_resident_requests
                ).capacity
                * (policy.hot_tokens + policy.reserved_tokens),
                require_registered_host=bool(
                    getattr(self.server_args, "enable_memory_saver", False)
                ),
            )
        )
        offload_device = None if offload is None else self.attn_config.device
        unit = layout.bind(1).narrow_to_layers(*resident_cache_window)
        workspace_bytes = self.workspace_bytes()
        local_limit, error = 0, None
        independent_counts = {}
        try:
            if offload is not None:
                # Offload policies currently bind complete model field sets.
                # A partial stage must not price full-model hot/history pools
                # as if they were resident-only allocations.
                if unit.fields != layout.fields:
                    raise ValueError("PP offload requires stage-local storage policies")
                independent_counts = independent_offload_page_counts(layout, offload)
                if probe_parents is not None and independent_counts:
                    # Validate the full host budget above, then size the throwaway
                    # probe arena to its fabricated batch instead of mapping and
                    # registering the full serving Host pool twice at startup.
                    probe_independent_pages = 1 + max(
                        1,
                        self.probe_batch_rows,
                        self.scheduler_limits.max_resident_requests,
                    )
                    independent_counts = {
                        group_id: min(pages, probe_independent_pages)
                        for group_id, pages in independent_counts.items()
                    }
                elif self.token_limit is not None and independent_counts:
                    model = capacity_model(
                        self._group_specs,
                        prefix_granularity=layout.prefix_granularity,
                        virtual_packing={
                            group_id: packing * self._shard_counts[group_id]
                            for group_id, packing in layout.group_packing
                        },
                        limits=self.scheduler_limits,
                        independent_group_ids=self.independent_group_ids,
                    )
                    group_pages = model.concurrent_group_pages(
                        max_total_tokens=self.token_limit,
                        max_context_len=self.scheduler_limits.max_context_len,
                    )
                    group_indices = {
                        spec.group_id: idx for idx, spec in enumerate(self._group_specs)
                    }
                    independent_counts = {
                        group_id: min(
                            pages, max(2, 1 + group_pages[group_indices[group_id]])
                        )
                        for group_id, pages in independent_counts.items()
                    }
                local_limit, offload = compute_offload_capacity(
                    layout,
                    specs,
                    offload=offload,
                    device_budget_bytes=self.cache_budget_bytes - workspace_bytes,
                    max_lcm_blocks=self.parent_id_limit(layout),
                    probe_lcm_blocks=probe_parents,
                    device=offload_device,
                    independent_group_page_counts=independent_counts,
                )
            elif probe_parents is not None:
                local_limit = probe_parents
            else:
                local_limit = min(
                    self._budgeted_parents(
                        self.cache_budget_bytes - workspace_bytes,
                        unit.resident_block_bytes,
                    ),
                    self.parent_id_limit(layout),
                )
        except ValueError as exc:
            error = str(exc)
        capacity = synchronize_capacity(local_limit, error)
        num_lcm_blocks = (
            self.select_num_lcm_blocks(layout, max_lcm_blocks=capacity)
            if self.probe_batch_rows is None
            else capacity
        )
        if not 1 <= num_lcm_blocks <= capacity:
            raise ValueError("recipe capacity must fit the agreed parent limit")
        if (
            self.probe_batch_rows is None
            and self.token_limit is not None
            and independent_counts
            and len(independent_counts) == len(specs)
        ):
            capped_tokens = self.token_capacity(layout, num_lcm_blocks)
            spec_by_id = {spec.group_id: spec for spec in specs}
            packing_by_id = dict(layout.group_packing)
            independent_counts = {
                group_id: min(
                    pages,
                    1
                    + (
                        max(
                            1,
                            math.ceil(
                                capped_tokens / spec_by_id[group_id].block_granularity
                            ),
                        )
                        if spec_by_id[group_id].attn_kind != "state"
                        else num_lcm_blocks * packing_by_id[group_id]
                    ),
                )
                for group_id, pages in independent_counts.items()
            }
        memory_plan = layout.bind(
            num_lcm_blocks, independent_group_page_counts=independent_counts
        )
        storage_plan = plan_cache_storage(
            memory_plan, specs, offload=offload, device=offload_device
        )
        resident_storage = plan_cache_storage(
            memory_plan.narrow_to_layers(*resident_cache_window),
            specs,
            offload=offload,
            device=offload_device,
        )
        if (
            self.probe_batch_rows is None
            and resident_storage.device_budget_bytes + workspace_bytes
            > self.cache_budget_bytes
        ):
            raise ValueError("resident cache storage exceeds the planned budget")
        return CacheSetup(
            spec=CachePoolSpec(
                family=self.family,
                memory_plan=memory_plan,
                layer_types=self.layer_types,
                # The same declarations the layout was packed from, so plan and
                # specs cannot name different groups.
                cache_group_specs=tuple(spec for spec, _ in groups),
                token_capacity=self.token_capacity(layout, num_lcm_blocks),
                layer_kv_head_counts=self.layer_kv_head_counts,
                pool_options=self.pool_options(),
                storage_plan=storage_plan,
            ),
            num_draft_layers=self.num_draft_layers,
            cache_budget_bytes=(
                self.cache_budget_bytes
                if self.probe_batch_rows is None
                else workspace_bytes + resident_storage.device_budget_bytes
            ),
            fixed_workspace_bytes=workspace_bytes,
            pool_workspace_bytes=self.pool_workspace_bytes(),
            local_parent_limit=local_limit,
            agreed_parent_limit=capacity,
            uses_paged_state_verify=self.uses_paged_state_verify,
        )

    def offload_policy(self) -> KVOffloadPolicy | None:
        """Reject enabled offloading by default; return None when disabled.

        Recipes supporting offloading must override this method to translate
        the runtime configuration into a model-specific storage policy.
        """
        if self.server_args.kv_offload_config is not None:
            raise ValueError("this cache recipe does not support --kv-offload-config")
        return None

    # ------------------------------------------------------------------
    # Seams: the layer vocabulary
    #
    # Subclasses mark every seam they fill with @override, so a renamed or
    # mistyped seam fails type checking instead of silently falling back to
    # the default below. The abstract seam is the exception: ABC already
    # refuses to instantiate a subclass that misses it.
    # ------------------------------------------------------------------

    @property
    @abstractmethod
    def layer_types(self) -> tuple[str, ...]:
        """Per-layer cache-group label, target layers then draft layers.

        Always one label per merged layer -- consumers size the model from
        ``len(layer_types)`` -- so a family whose config declares no labels
        resolves them (full-history) instead of returning fewer.
        """

    @property
    def group_ids(self) -> tuple[str, ...]:
        """Per-layer cache group id, target layers then draft layers.

        Only the default per-layer :meth:`groups` walk consumes this seam:
        it is the storage policy "layer i's fields go to group_ids[i]".
        Families that override :meth:`groups` wholesale express that policy
        directly in their field declarations and need not implement it.
        """
        raise NotImplementedError(
            f"{type(self).__name__} uses the default per-layer groups() walk "
            "but does not define group_ids"
        )

    @property
    def sliding_window_tokens(self) -> SlidingWindowTokens:
        """Sliding-window sizes for :attr:`layer_types`: one value for every
        sliding layer, or one entry per layer.

        Returns the target config's windows, which the default per-layer
        :meth:`groups` walk reads; recipes that append draft layers override it.
        """
        return self.attn_config.component(SoftmaxAttnConfig).sliding_window_tokens

    @property
    def num_target_layers(self) -> int:
        """Leading layers that belong to the target model."""
        return self.model_config.num_attention_layers

    @property
    def num_draft_layers(self) -> int:
        """Trailing layers that belong to the draft model, zero without one.

        A draft's layers are continuation layers of the merged plan, so their
        count is a fact of the draft config -- override this only to constrain
        it further, never to restate it.
        """
        if self.draft_attn_config is None:
            return 0
        return self.draft_model_config.num_attention_layers

    @cached_property
    def draft_window_tokens(self) -> int | None:
        """The window a block draft whose every layer slides retains, or None
        when the draft joins the full-attention group.

        Such a draft owns a sliding-window group: its layers read nothing
        older than the window, so the group keeps that window rather than the
        whole history. KVP leaves it unsharded: PD cannot transfer a GQA
        draft's K/V head rows out of a page-sharded group, and MLA DCP decode
        reads no sliding window, so an MLA draft whose layers all slide is
        configured without KVP (``MLAConfig.generate``), as every GQA draft is.
        """
        config = self.draft_attn_config
        softmax = config.component(SoftmaxAttnConfig) if self.num_draft_layers else None
        if (
            not isinstance(softmax, (MHAConfig, MLAConfig))
            or isinstance(softmax, DSAConfig)
            or not config.draft_block_decode
        ):
            return None
        from tokenspeed.runtime.models.dflash import get_dflash_window_tokens

        return get_dflash_window_tokens(
            self.draft_model_config.hf_config, self.num_draft_layers
        )

    @property
    def layer_kv_head_counts(self) -> tuple[int, ...] | None:
        """Per-layer KV head count, when a family's layers differ."""
        return None

    # ------------------------------------------------------------------
    # Seams: geometry knobs
    # ------------------------------------------------------------------

    @property
    @abstractmethod
    def prefix_granularity(self) -> int:
        """Scheduler-wide identity grain in tokens.

        Every recipe declares its own: a multiple of each history group's
        ``block_granularity``, sized for the kernels that read those blocks.
        No launch option overrides it; the memory plan carries it from here.
        """

    @property
    def alignment(self) -> int:
        """Byte alignment for plane sizes."""
        return 256

    @property
    def max_padding_fraction(self) -> float:
        """Padding budget a group may waste inside its parent."""
        return 0.25

    @cached_property
    def token_limit(self) -> int | None:
        """The configured token cap, if any: --max-total-tokens or the CI cap."""
        return configured_token_limit(self.server_args)

    @property
    def pd_disaggregation_enabled(self) -> bool:
        return bool(self.attn_config.pd_disaggregation_enabled)

    # ------------------------------------------------------------------
    # Seams: groups
    # ------------------------------------------------------------------

    def fields_for_layer(
        self, layer_id: int, group_id: str, occurrence: int
    ) -> tuple[CacheFieldSpec, ...]:
        """The bytes this layer costs its group.

        ``occurrence`` is the layer's slot in its group's plane numbering.
        Families whose groups are not per-layer override :meth:`groups`
        instead and need not implement this.
        """
        raise NotImplementedError

    def groups(self) -> tuple[CacheGroupDeclaration, ...]:
        """Declare this family's cache groups, spec and fields together.

        The default walks the layers once (:func:`spec.group`). Families with
        groups that are not per-layer either append whole-group declarations
        here or replace the walk entirely.
        """
        return group(
            layer_types=self.layer_types,
            group_ids=self.group_ids,
            sliding_window_tokens=self.sliding_window_tokens,
            prefix_granularity=self.prefix_granularity,
            fields_for_layer=self.fields_for_layer,
            pd_disaggregation_enabled=self.pd_disaggregation_enabled,
        )

    def check_layout(self, layout: CacheLayout) -> None:
        """Assert whatever this family requires of the packed parent.

        Runs once, between pack and bind: the layout is final but nothing has
        been sized or allocated yet.
        """

    def packing(
        self, groups: Sequence[CacheGroupDeclaration]
    ) -> Mapping[str, int] | None:
        """How many of each group's CacheBlocks share one physical parent.

        ``None`` lets :func:`plan.pack` derive it from byte ratios and the
        exact-page-stride constraints the fields impose.
        """
        return None

    @property
    def uses_flat_kv(self) -> bool:
        """Whether this recipe packs its groups in the shared FlatKV layout."""
        return False

    @cached_property
    def _stage_cache_windows(self) -> tuple[tuple[int, int], ...]:
        num_target_layers = len(self.layer_types) - self.num_draft_layers
        owners = pipeline_cache_ownership(
            num_target_layers,
            self.num_draft_layers,
            pp_target_cache_windows(
                self.server_args.mapping, self.model_config, num_target_layers
            ),
        )
        return tuple(owner.resident_cache_window for owner in owners)

    def pack_groups(self, groups: Sequence[CacheGroupDeclaration]) -> CacheLayout:
        """Apply the recipe's physical layout to its declared cache groups."""
        packing = self.packing(groups)
        if self.uses_flat_kv:
            return pack_flat_kv(
                groups,
                stage_cache_windows=(
                    self._stage_cache_windows if self.server_args.mapping.has_pp else ()
                ),
                prefix_granularity=self.prefix_granularity,
                alignment=self.alignment,
                packing=packing,
            )
        return pack(
            groups,
            prefix_granularity=self.prefix_granularity,
            cache_blocks_per_lcm_block=packing,
            alignment=self.alignment,
            max_padding_fraction=self.max_padding_fraction,
        )

    # ------------------------------------------------------------------
    # Seams: capacity
    # ------------------------------------------------------------------

    def num_lcm_blocks(self, layout: CacheLayout) -> int:
        """Standalone full-layout sizing; families override the selection seam."""
        usable_bytes = self.cache_budget_bytes - self.workspace_bytes()
        return self.select_num_lcm_blocks(
            layout,
            max_lcm_blocks=min(
                self._budgeted_parents(usable_bytes, layout.lcm_block_bytes),
                self.parent_id_limit(layout),
            ),
        )

    def parent_id_limit(self, layout: CacheLayout) -> int:
        """Keep scheduler block IDs and translated kernel page IDs in int32."""
        # The null parent's virtual slots also occupy IDs in this range.
        limit = 2**31 // self._max_packing(layout) - 1
        if not self.uses_flat_kv:
            return limit
        specs = {spec.group_id: spec for spec in self._group_specs}
        packing = dict(layout.group_packing)
        for field in layout.fields:
            if field.group_id in self.independent_group_ids:
                continue
            spec = specs[field.group_id]
            if not uses_atom_pages(spec, field.field_id):
                continue
            layer_id = cache_field_layer_id(field.field_id)
            page_size = self._flat_kv_kernel_page_size(spec, layer_id)
            subpages = spec.block_granularity // page_size
            atom_pages = field.page_stride_bytes // field.payload_bytes * subpages
            limit = min(
                limit,
                ((1 << 31) - subpages)
                // (packing[field.group_id] * spec.shard_count * atom_pages),
            )
        return limit

    def _flat_kv_kernel_page_size(self, spec: CacheGroupSpec, layer_id: int) -> int:
        from tokenspeed.runtime.layers.attention.backends.paged.mha import (
            MHAAttnBackend,
        )

        config = (
            self.attn_config
            if layer_id < self.num_target_layers
            else self.draft_attn_config
        )
        return MHAAttnBackend.resolve_kernel_page_size(config, spec.block_granularity)

    def select_num_lcm_blocks(self, layout: CacheLayout, *, max_lcm_blocks: int) -> int:
        """Apply model/token constraints to an already agreed memory limit."""
        return self._capped_parents(
            max_lcm_blocks,
            parent_tokens=self._max_packing(layout) * layout.prefix_granularity,
        )

    def _budgeted_parents(self, usable_bytes: int, parent_bytes: int) -> int:
        """Parents a byte budget affords beyond the reserved null parent.

        The one place the budget floor is checked, so every family fails the
        same way when it cannot hold the null parent plus one usable parent.
        """
        if parent_bytes <= 0:
            raise ValueError("resident cache must contain at least one physical plane")
        budgeted = usable_bytes // parent_bytes - 1
        if budgeted < 1:
            raise ValueError(
                f"{self.family} cache budget must hold a null parent and one "
                f"usable LCM parent of {parent_bytes / (1 << 30):.2f} GiB each, "
                f"but the cache budget leaves {usable_bytes / (1 << 30):.2f} GiB "
                "after this family's fixed workspaces"
            )
        return budgeted

    def _capped_parents(self, budgeted: int, *, parent_tokens: int) -> int:
        """Trim a budget-derived parent count to the configured token limit.

        The one place the token limit turns into a parent count, so a family
        that sizes its budget differently still reads the limit the same way.
        """
        if self.token_limit is None:
            return budgeted
        requested = self.token_limit // parent_tokens
        if requested < 1:
            raise ValueError(
                "the configured token limit must hold at least one LCM parent "
                f"({parent_tokens} child tokens)"
            )
        return min(budgeted, requested)

    def token_capacity(self, layout: CacheLayout, num_lcm_blocks: int) -> int:
        """Tokens the scheduler may admit against these parents.

        The one definition of child-token capacity: parents times the tightest
        packing times the identity grain.
        """
        return num_lcm_blocks * self._max_packing(layout) * layout.prefix_granularity

    @cached_property
    def scheduler_limits(self) -> SchedulerLimits:
        """The concurrency the cache has to hold at once.

        The one place a recipe reads them, so per-group page demand and the
        capacity search cannot size against different numbers. Under a probe
        the concurrency is the probe's own fabricated batch, not the
        scheduler's -- the arena it sizes serves a capture, not requests --
        unless verify scratch lives in the pool, which then needs a row per
        request whatever pool is bound.
        """
        serving_limits = self.probe_batch_rows is None or self.verify_scratch_in_pool()
        max_batch_size = (
            self.attn_config.max_bs
            if serving_limits
            else min(self.attn_config.max_bs, self.probe_batch_rows)
        )
        return SchedulerLimits(
            role=scheduler_role(self.server_args.disaggregation_mode),
            max_batch_size=max_batch_size,
            max_resident_requests=(
                self.attn_config.max_resident_requests
                if serving_limits
                else max_batch_size
            ),
            max_scheduled_tokens=int(self.server_args.chunked_prefill_size),
            max_context_len=self.attn_config.context_len,
            decode_input_tokens=self.decode_input_tokens,
            overlap_schedule_depth=self.overlap_schedule_depth,
            disable_prefix_cache=not self.server_args.enable_prefix_caching,
        )

    def parents_needed(self, layout: CacheLayout, token_capacity: int) -> int:
        """Physical parents this capacity needs at the configured concurrency.

        The scheduler's own capacity model answers, over the groups as the
        scheduler will read them, so the pool is sized with the per-request
        working set the Scheduler later bounds requests with. Reads only
        capacity-independent facts of the layout, so it can probe a layout
        directly instead of binding a stand-in plan first.
        """
        model = capacity_model(
            self._group_specs,
            prefix_granularity=layout.prefix_granularity,
            virtual_packing={
                group_id: packing * self._shard_counts[group_id]
                for group_id, packing in layout.group_packing
            },
            limits=self.scheduler_limits,
            independent_group_ids=self.independent_group_ids,
        )
        return model.lcm_blocks_needed_for(
            model.concurrent_group_pages(
                max_total_tokens=token_capacity,
                max_context_len=self.scheduler_limits.max_context_len,
            )
        )

    def _capacity_from_parents(
        self, layout: CacheLayout, num_lcm_blocks: int, *, upper_bound: int
    ) -> int:
        """Largest capacity these parents admit, by monotonic binary search.

        The inverse of :meth:`parents_needed`, for families that size parents
        from per-group demand instead of the flat packing product.
        """
        if num_lcm_blocks <= 0:
            raise ValueError("num_lcm_blocks must be positive")
        if upper_bound <= 0:
            raise ValueError("upper_bound must be positive")
        low, high = 0, upper_bound
        while low < high:
            candidate = (low + high + 1) // 2
            if self.parents_needed(layout, candidate) <= num_lcm_blocks:
                low = candidate
            else:
                high = candidate - 1
        if low == 0:
            raise ValueError(
                f"num_lcm_blocks={num_lcm_blocks} cannot admit one token with "
                f"the configured {self.family} cache scheduler limits"
            )
        return low

    @cached_property
    def independent_group_ids(self) -> tuple[str, ...]:
        policy = self.offload_policy()
        return () if policy is None else policy.independent_group_ids

    @cached_property
    def _group_specs(self) -> tuple[CacheGroupSpec, ...]:
        return tuple(spec for spec, _ in self.groups())

    @cached_property
    def _shard_counts(self) -> dict[str, int]:
        return {spec.group_id: spec.shard_count for spec in self._group_specs}

    def _max_packing(self, layout: CacheLayout) -> int:
        """Virtual CacheBlocks per parent of the most finely packed group."""
        return max(
            (
                count * self._shard_counts[group_id]
                for group_id, count in layout.group_packing
                if group_id not in self.independent_group_ids
            ),
            default=1,
        )

    # ------------------------------------------------------------------
    # Seams: extras
    # ------------------------------------------------------------------

    def workspace_bytes(self) -> int:
        """Cache-adjacent fixed allocation this family also needs."""
        return 0

    def pool_workspace_bytes(self) -> int:
        """The share of :meth:`workspace_bytes` the cache pool allocates
        itself; the attention backends allocate the rest."""
        return 0

    @cached_property
    def qsa_bf16_scratch_plan(self) -> QSABf16ScratchPlan | None:
        """The QSA BF16 prefill scratch this engine reserves, or None.

        ``--enable-qsa-prefill-bf16-scratch`` serves families with QSA
        sparse-attention layers, which override this seam and count the plan
        in ``workspace_bytes``; every other family refuses the flag.
        """
        if self.server_args.enable_qsa_prefill_bf16_scratch:
            raise ValueError(
                "--enable-qsa-prefill-bf16-scratch serves QSA sparse-attention "
                f"models; this model's cache family is {self.family!r}"
            )
        return None

    def verify_scratch_in_pool(self) -> bool:
        """Whether speculative verify stages its scratch in the bound pool.

        A family that does needs a row per request at the serving concurrency
        from whichever pool is bound, so its probe arena keeps that concurrency.
        """
        return False

    def pool_options(self) -> object | None:
        """Family-specific options the pool constructor needs."""
        return None
