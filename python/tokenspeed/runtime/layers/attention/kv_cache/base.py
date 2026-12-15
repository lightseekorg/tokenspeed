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

from abc import ABC, abstractmethod
from collections.abc import Iterable
from collections.abc import Set as AbstractSet
from typing import TYPE_CHECKING, ClassVar

import torch
from tokenspeed_kernel.ops.attention.prologue import HeadKVCache, LatentKVCache

from tokenspeed.runtime.layers.attention.kv_cache.arena import CacheArena
from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import (
    cache_field_layer_id,
    cache_field_plane,
    is_flat_kv_plane,
    is_mxfp8_scale_field,
    uses_atom_pages,
)
from tokenspeed.runtime.layers.paged_attention import PagedAttention
from tokenspeed.runtime.utils import get_colorful_logger

if TYPE_CHECKING:
    from tokenspeed.runtime.cache.l2.layerwise_load import LayerwiseLoadTracker

logger = get_colorful_logger(__name__)


def _layer_plane(
    field_id: str, first_layer: int, num_layers: int
) -> tuple[int, str] | None:
    """Split a planned field id into this view's local layer id and plane.

    Returns None for fields outside the view's layer window.
    """
    local_layer = cache_field_layer_id(field_id) - first_layer
    if not 0 <= local_layer < num_layers:
        return None
    return local_layer, cache_field_plane(field_id)


def derive_state_groups_by_layer(
    arena: CacheArena,
    *,
    first_layer: int,
    num_layers: int,
    state_layer_ids: Iterable[int],
    state_field_suffixes: Iterable[str],
) -> dict[int, str]:
    """Map each recurrent layer to the state group holding its fields.

    The memory plan is the single record of which group a layer's fields were
    declared in, so the mapping is read back from the planned fields rather
    than carried as a parallel per-layer tuple.

    Args:
        arena: The cache arena whose plan and group specs to read.
        first_layer: This view's first layer in the merged plan.
        num_layers: Number of layers in this view's window.
        state_layer_ids: View-local ids of the recurrent (state) layers.
        state_field_suffixes: Field ID suffixes that make up the pool's
            recurrent state.

    Returns:
        View-local layer id -> state group id, one entry per state
        layer whose fields the plan declares inside this view's window.

    Raises:
        ValueError: a state layer's fields span more than one state group.
    """
    state_groups = {
        spec.group_id for spec in arena.cache_group_specs if spec.attn_kind == "state"
    }
    wanted = set(state_layer_ids)
    wanted_suffixes = set(state_field_suffixes)
    mapping: dict[int, str] = {}
    for field in arena.plan.fields:
        located = _layer_plane(field.field_id, first_layer, num_layers)
        if located is None:
            continue
        layer_id, suffix = located
        if layer_id not in wanted or suffix not in wanted_suffixes:
            continue
        if field.group_id not in state_groups:
            continue
        existing = mapping.setdefault(layer_id, field.group_id)
        if existing != field.group_id:
            raise ValueError(
                f"layer {layer_id} has state fields in more than one cache "
                f"group: {existing!r} and {field.group_id!r}"
            )
    return mapping


def derive_history_groups_by_layer(
    arena: CacheArena,
    *,
    first_layer: int,
    num_layers: int,
    kv_planes: Iterable[str],
) -> dict[int, str]:
    """Map each attention layer to the history group holding its KV.

    The counterpart of :func:`derive_state_groups_by_layer` for the paged
    side: read back from the planned fields, restricted to the planes this
    view's kernels write KV through (``layer_plane_bindings``), so a layer
    that also owns indexer or state planes in other groups still resolves to
    the one group its ``PagedAttention`` rides.

    Args:
        arena: The cache arena whose plan and group specs to read.
        first_layer: This view's first layer in the merged plan.
        num_layers: Number of layers in this view's window.
        kv_planes: Plane names of the KV fields (e.g. ``k``/``v`` or
            ``latent_kv``).

    Returns:
        View-local layer id -> history group id, one entry per layer
        whose KV planes the plan declares inside this view's window.

    Raises:
        ValueError: a layer's KV planes span more than one history group.
    """
    history = {
        str(spec.group_id)
        for spec in arena.cache_group_specs
        if spec.attn_kind != "state"
    }
    wanted_planes = set(kv_planes)
    mapping: dict[int, str] = {}
    for field in arena.plan.fields:
        located = _layer_plane(field.field_id, first_layer, num_layers)
        if located is None:
            continue
        layer_id, plane = located
        if plane not in wanted_planes or str(field.group_id) not in history:
            continue
        existing = mapping.setdefault(layer_id, str(field.group_id))
        if existing != str(field.group_id):
            raise ValueError(
                f"layer {layer_id} has KV planes in more than one history "
                f"cache group: {existing!r} and {field.group_id!r}"
            )
    return mapping


def derive_paged_group_ids(
    arena: CacheArena, *, first_layer: int, num_layers: int
) -> tuple[str, ...]:
    """The history cache groups this view's layers deposit KV in.

    Read back from the planned fields like the state mapping above: a
    group counts when some per-layer field inside the view's layer window
    is declared in it. This is the group set a ``CacheGroupRouter`` builds
    one paged leaf for — a draft view over a shared arena sees only the
    groups its own layers use, never the target's whole set.

    Args:
        arena: The cache arena whose plan and group specs to read.
        first_layer: This view's first layer in the merged plan.
        num_layers: Number of layers in this view's window.

    Returns:
        Sorted group ids, possibly empty (a view with no paged layers).
    """
    history = {
        str(spec.group_id)
        for spec in arena.cache_group_specs
        if spec.attn_kind != "state"
    }
    found: set[str] = set()
    for field in arena.plan.fields:
        if _layer_plane(field.field_id, first_layer, num_layers) is None:
            continue
        if field.group_id in history:
            found.add(str(field.group_id))
    return tuple(sorted(found))


class CachePool(ABC):
    """One model's typed layer window onto a shared cache arena.

    A pool owns no memory and no geometry: ``self.arena`` owns the
    allocation, the field views, the plan and the scheduler contract, and
    callers that want any of those ask the arena directly. What a pool
    adds is per-view: the dtype its kernels read these bytes as, where its
    layer window starts in the merged plan, and the per-layer buffers its
    kernels index. Target and draft are therefore two pools over one
    arena -- and may read it as different dtypes.
    """

    # Whether the pool zeroes newly granted pages that no write fills whole
    # (the scheduler's ``pages_to_zero``). A reused page otherwise keeps its
    # previous owner's bytes, which a state-aliasing pool would read as state
    # and which attention multiplies by P = 0 past the new owner's length:
    # finite bytes are harmless there, NaN ones are not.
    requires_page_zeroing: bool = False

    # Whether every access a prefill graph replay makes to this view's layer
    # fields, in a captured segment or an eager break, goes through an
    # accessor that waits for the layer's Host load (``wait_for_layer`` on
    # ``layerwise_load_tracker``). Only then may a replay wait before each
    # captured segment for the layers its capture noted; otherwise it waits
    # for the whole Host load before its first segment. Set it only on a pool
    # whose accessors, and the code reaching them in a replay, were audited.
    # A subclass does not inherit it (see __init_subclass__).
    layer_accesses_wait_for_load: ClassVar[bool] = False

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        # The audit behind layer_accesses_wait_for_load covers one class: a
        # subclass adds or overrides accessors, so it declares it itself.
        if "layer_accesses_wait_for_load" not in cls.__dict__:
            cls.layer_accesses_wait_for_load = False

    def __init__(
        self,
        arena: CacheArena,
        dtype: torch.dtype,
        rank: int,
        *,
        field_layer_offset: int = 0,
    ):
        self.arena = arena
        self.dtype = dtype
        self.rank = rank
        self.layer_fields: dict[tuple[int, str], str] = {}
        if dtype in (torch.float8_e5m2, torch.float8_e4m3fn):
            #  Store as torch.uint8 because Tensor.index_put is not implemented for torch.float8_e5m2
            self.store_dtype = torch.uint8
        else:
            self.store_dtype = dtype
        self._field_layer_offset = int(field_layer_offset)
        if self._field_layer_offset < 0:
            raise ValueError("field_layer_offset must be non-negative")
        # default state for optional layer-wise transfer control
        self.layerwise_load_tracker = None
        logger.info(
            f"Initialized cache view over {arena.size:d} slots as {dtype!s}, layers "
            f"from {self._field_layer_offset:d}, rank {rank:d}",
        )

    @property
    def paged_group_ids(self) -> tuple[str, ...]:
        """History groups this view's layers write KV into (sorted);
        the router builds one paged leaf per id."""
        return derive_paged_group_ids(
            self.arena,
            first_layer=self._field_layer_offset,
            num_layers=self.layer_num,
        )

    def atom_pages_per_block(
        self, group_id: str, kernel_page_size: int, *, write_slot_dtype: torch.dtype
    ) -> int:
        """Return atom pages per scheduler block for a kernel page table.

        FlatKV history and MHA window fields fold their stride into atom IDs.
        State and QSA recent windows retain scheduler IDs.
        The plan checks flattened rows against ``write_slot_dtype``. The
        router stores int64 slots; a narrow reader can use the same geometry
        to validate its own address limit.
        """
        specs = {spec.group_id: spec for spec in self.arena.cache_group_specs}
        spec = specs[group_id]
        granularity = spec.block_granularity
        if kernel_page_size <= 0 or granularity % kernel_page_size:
            raise ValueError(
                f"cache group {group_id!r}: block_granularity {granularity} "
                f"is not divisible by kernel page size {kernel_page_size}"
            )
        ratio = granularity // kernel_page_size
        multipliers = set()
        for field in self.arena.plan.fields:
            if (
                field.group_id != group_id
                or _layer_plane(
                    field.field_id, self._field_layer_offset, self.layer_num
                )
                is None
            ):
                continue
            if not is_flat_kv_plane(field.plane_id) or not uses_atom_pages(
                spec, field.field_id
            ):
                multipliers.add(ratio)
                continue
            if not is_mxfp8_scale_field(field) and (
                field.shape[0] != spec.rows_per_page or field.shape[0] % ratio
            ):
                raise ValueError(
                    f"cache field {field.field_id!r} has incompatible atom rows"
                )
            atom_count, remainder = divmod(field.page_stride_bytes, field.payload_bytes)
            if remainder:
                raise ValueError(
                    f"cache field {field.field_id!r}: page stride "
                    f"{field.page_stride_bytes} is not divisible by page "
                    f"payload {field.payload_bytes}"
                )
            multipliers.add(atom_count * ratio)
        if not multipliers:
            multipliers.add(ratio)
        if len(multipliers) != 1:
            raise ValueError(
                f"cache group {group_id!r} needs one atom-page multiplier for "
                f"every layer sharing its page table, got {sorted(multipliers)}"
            )
        multiplier = multipliers.pop()
        self.arena.plan.validate_kernel_page_range(
            group_id,
            atom_pages_per_block=multiplier,
            kernel_subpages=ratio,
            kernel_page_size=kernel_page_size,
            max_write_slot=torch.iinfo(write_slot_dtype).max,
            shard_count=spec.shard_count,
        )
        return multiplier

    def validate_int32_read_slots(
        self, group_id: str, kernel_page_size: int, *, consumer: str
    ) -> None:
        """Check the flattened rows of a reader that consumes the group's virtual table."""
        try:
            self.atom_pages_per_block(
                group_id, kernel_page_size, write_slot_dtype=torch.int32
            )
        except ValueError as exc:
            raise ValueError(f"{consumer} read slots must fit int32: {exc}") from exc

    def history_group_by_layer(self) -> dict[int, str]:
        """View-local layer id -> the history group its KV planes
        ride; what ``bind_cache_groups`` stamps onto the model's
        ``PagedAttention`` layers."""
        return derive_history_groups_by_layer(
            self.arena,
            first_layer=self._field_layer_offset,
            num_layers=self.layer_num,
            kv_planes=self.layer_plane_bindings,
        )

    def _field_layer_id(self, layer_id: int) -> int:
        """Map this compute view's local layer id into the merged plan.

        Callers pass the id their own model numbers the layer with, which for a
        draft view means ``0..num_draft_layers-1``. Reject anything outside the
        window: a global id offset a second time would silently address another
        model's planes.
        """
        if not 0 <= layer_id < self.layer_num:
            raise ValueError(
                f"layer {layer_id} is outside this cache view's window of "
                f"{self.layer_num} layers (ids are local to the view)"
            )
        return self._field_layer_offset + layer_id

    @property
    def field_layer_range(self) -> range:
        """Global model-layer ids owned by this compute view.

        Cache-plan field ids use global layer numbers, while target and draft
        pools expose local layer numbers to their models.  Consumers that
        inspect the shared plan use this range to keep only fields belonging
        to their own view instead of accidentally including the adjacent
        target or draft window.
        """

        return range(
            self._field_layer_offset,
            self._field_layer_offset + self.layer_num,
        )

    # Per-layer plane name -> the attribute holding its per-layer list.
    # Subclasses declare only the planes their kernels read; a plane they do
    # not name is not this view's concern.
    layer_plane_bindings: ClassVar[dict[str, str]] = {}

    def _bind_layer_planes(self) -> None:
        """Arrange this view's planned per-layer fields into kernel buffers.

        The plan names every field, its dtype, its shape and which layer it
        belongs to, and the arena already materialized every view in the
        shape it is addressed by. Walk the plan once, keep the fields inside
        this view's layer window, and file each under the attribute its
        kernels read.
        """
        self.layer_fields.clear()
        lists = {
            attribute: [None] * self.layer_num
            for attribute in self.layer_plane_bindings.values()
        }
        for field in self.arena.plan.fields:
            located = _layer_plane(
                field.field_id, self._field_layer_offset, self.layer_num
            )
            if located is None:
                continue
            layer_id, plane = located
            self.layer_fields[(layer_id, plane)] = field.field_id
            attribute = self.layer_plane_bindings.get(plane)
            if attribute is None:
                continue
            lists[attribute][layer_id] = self.arena.compute_field(field.field_id)
        for attribute, values in lists.items():
            setattr(self, attribute, values)

    def register_layerwise_load_tracker(
        self, layerwise_load_tracker: LayerwiseLoadTracker
    ) -> None:
        self.layerwise_load_tracker = layerwise_load_tracker

    def cache_transfer_layout(self):
        """Return the transfer layout consumed by this compute view.

        Returns ``None`` when independent Host offloading excludes every field
        in this view; callers combining target and draft views validate the
        merged layout for at least one device-resident field.
        """
        from tokenspeed.runtime.cache.transfer.layout import (
            select_layer_fields,
        )

        try:
            field_ids, consumers = select_layer_fields(
                self.arena.plan.fields,
                first_layer=self._field_layer_offset,
                num_layers=self.layer_num,
            )
        except (AttributeError, IndexError, ValueError) as exc:
            raise RuntimeError(str(exc)) from exc
        return self._build_cache_transfer_layout(field_ids, consumers)

    def _build_cache_transfer_layout(self, field_ids, consumers):
        from tokenspeed.runtime.cache.transfer.layout import layout_from_lcm_plan

        storage_plan = None
        regions = None
        if isinstance(self.arena, CacheArena) and self.arena.offload is not None:
            independent = self.arena.runtime_contract.independent_group_ids
            if not independent:
                raise ValueError(
                    "KV offloading without independent_host_groups does not "
                    "support L2 or snapshot transfers"
                )
            field_ids = frozenset(
                field.field_id
                for field in self.arena.plan.fields
                if field.field_id in field_ids and field.group_id not in independent
            )
            consumers = tuple(
                tuple(fid for fid in consumer if fid in field_ids)
                for consumer in consumers
            )
            if not field_ids:
                return None
            storage_plan = self.arena.storage_plan
            regions = self.arena.regions

        local_group_ids = {
            field.group_id
            for field in self.arena.plan.fields
            if field.field_id in field_ids
        }
        scheduler_group_ids = tuple(
            spec.group_id
            for spec in self.arena.cache_group_specs
            if spec.group_id in local_group_ids
        )
        return layout_from_lcm_plan(
            self.arena.plan,
            None if storage_plan is not None else self.arena.buffer,
            consumers=consumers,
            group_ids=scheduler_group_ids or None,
            field_ids=field_ids,
            storage_plan=storage_plan,
            regions=regions,
        )

    @torch.no_grad()
    def clear_kv_buffers(
        self,
        *,
        freshly_restored_host_regions: AbstractSet[str] = frozenset(),
    ) -> None:
        """Zero the shared cache arena after sleep/wake remaps its storage."""
        # The event loop visits both target and draft pools; both name the
        # same arena, and zeroing it twice is harmless.
        if freshly_restored_host_regions:
            self.arena.clear(
                freshly_restored_host_regions=freshly_restored_host_regions
            )
        else:
            self.arena.clear()

    # ------------------------------------------------------------------
    # What every cache view owes its kernels. Abstract, so a subclass that
    # forgets one fails at construction instead of at the first write.
    # ------------------------------------------------------------------

    @abstractmethod
    def get_key_buffer(self, layer_id: int) -> torch.Tensor:
        """This layer's K plane, in the shape its kernels read."""

    @abstractmethod
    def get_value_buffer(self, layer_id: int) -> torch.Tensor:
        """This layer's V plane, in the shape its kernels read."""

    @abstractmethod
    def get_kv_buffer(self, layer_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Both of this layer's planes at once."""

    @abstractmethod
    def set_kv_buffer(
        self,
        layer: PagedAttention,
        loc: torch.Tensor,
        cache_k: torch.Tensor,
        cache_v: torch.Tensor,
    ) -> None:
        """Scatter one forward pass's K/V into this layer's planes."""

    def kv_write_target(
        self, layer_id: int, slots: torch.Tensor, write_mask: torch.Tensor | None
    ) -> HeadKVCache | LatentKVCache:
        """Where the attention prologue writes this layer's rows at ``slots``;
        ``write_mask`` skips the rows another KVP rank owns."""
        raise NotImplementedError(
            f"{type(self).__name__} serves no attention prologue writes"
        )
