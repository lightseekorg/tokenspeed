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
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.

"""Pack cache groups into stage-local FlatKV planes."""

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace

from tokenspeed.runtime.layers.attention.kv_cache.recipes.plan import (
    FLAT_KV_PLANE,
    CacheLayout,
    cache_field_layer_id,
    is_mxfp8_scale_field,
    pack,
    uses_atom_pages,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import (
    FULL_ATTENTION,
    CacheGroupDeclaration,
)
from tokenspeed.runtime.utils.common import round_up


def pack_flat_kv(
    groups: Sequence[CacheGroupDeclaration],
    *,
    stage_cache_windows: Sequence[tuple[int, int]],
    prefix_granularity: int,
    alignment: int,
    packing: Mapping[str, int] | None,
) -> CacheLayout:
    """Place each stage's fields together and keep its groups independently paged.

    Args:
        groups: Each scheduler group spec paired with its declared fields.
        stage_cache_windows: Half-open layer index ranges ``[start, end)``,
            one per pipeline stage. An empty sequence uses a single arena.
        prefix_granularity: Scheduler-wide prefix matching grain in tokens.
        alignment: Byte alignment for plane sizes.
        packing: Map from group IDs to cache block counts per LCM parent.
            With ``None``, the stage with the fewest full-attention blocks
            per parent determines the common count.

    Returns:
        The capacity-independent FlatKV layout with field offsets and strides.
    """
    plane_by_layer = {
        layer_id: f"{FLAT_KV_PLANE}.{stage}"
        for stage, (start, end) in enumerate(stage_cache_windows)
        for layer_id in range(start, end)
    }
    payload_groups = []
    scale_fields_by_group = {}
    for spec, fields in groups:
        payload_fields = []
        scale_fields = []
        for field in fields:
            plane_id = (
                plane_by_layer[cache_field_layer_id(field.field_id)]
                if stage_cache_windows
                else FLAT_KV_PLANE
            )
            if is_mxfp8_scale_field(field):
                scale_fields.append(field)
                continue
            payload_fields.append(
                replace(
                    field,
                    plane_id=plane_id,
                    exact_page_stride=False,
                    page_stride_alignment_bytes=math.lcm(
                        field.page_stride_alignment_bytes,
                        (
                            field.payload_bytes
                            if uses_atom_pages(spec, field.field_id)
                            else field.element_size
                        ),
                    ),
                )
            )
        payload_groups.append((spec, tuple(payload_fields)))
        if scale_fields:
            scale_fields_by_group[spec.group_id] = scale_fields

    # Each stage starts at a prologue-compatible row address in the arena.
    alignment = math.lcm(alignment, 16)
    if packing is None:
        packing = _packing(payload_groups, prefix_granularity, alignment)
    options = {
        "prefix_granularity": prefix_granularity,
        "cache_blocks_per_lcm_block": packing,
        "alignment": alignment,
        "max_padding_fraction": float("inf"),
    }
    layout = pack(payload_groups, **options)
    if not scale_fields_by_group:
        return layout

    # MXFP8 readers index dense interleaved scale pages with the K/V atom
    # ID. A plane scaled down by the payload-to-scale ratio gives both views
    # the same number of atom pages between consecutive scheduler blocks.
    payload_by_id = {field.field_id: field for field in layout.fields}
    groups_with_scales = []
    for spec, fields in payload_groups:
        scales = []
        for field in scale_fields_by_group.get(spec.group_id, ()):
            kv = payload_by_id[field.field_id.removesuffix("_scale")]
            if kv.shape[-1] != 128:
                raise ValueError("MXFP8 MHA kernels require 128-wide K/V heads")
            byte_ratio, remainder = divmod(kv.payload_bytes, field.payload_bytes)
            if remainder or byte_ratio == 0:
                raise ValueError(
                    f"MXFP8 scale field {field.field_id!r} cannot match its K/V atoms"
                )
            scales.append(
                replace(
                    field,
                    plane_id=f"{kv.plane_id}.mxfp8_scales.{byte_ratio}",
                    exact_page_stride=False,
                    page_stride_alignment_bytes=kv.page_stride_bytes // byte_ratio,
                )
            )
        groups_with_scales.append((spec, (*fields, *scales)))
    return pack(groups_with_scales, **options)


def _packing(
    groups: Sequence[CacheGroupDeclaration], prefix_granularity: int, alignment: int
) -> dict[str, int]:
    """Choose one set of group block counts for every pipeline stage."""
    by_plane: dict[str, dict[str, tuple[int, int]]] = {}
    for spec, fields in groups:
        for field in sorted(fields, key=lambda field: field.field_id):
            stage = by_plane.setdefault(field.plane_id, {})
            size, stride_alignment = stage.get(spec.group_id, (0, 1))
            stage[spec.group_id] = (
                round_up(size, field.element_size) + field.payload_bytes,
                math.lcm(
                    stride_alignment,
                    field.element_size,
                    field.page_stride_alignment_bytes,
                ),
            )

    parent_bytes_by_plane = {}
    kv_counts = []
    for plane_id, stage in by_plane.items():
        kv_size, kv_alignment = stage.get(FULL_ATTENTION, (1, 1))
        kv_stride = round_up(kv_size, kv_alignment)
        parent_alignment = math.lcm(
            alignment, kv_stride, *(align for _, align in stage.values())
        )
        parent_bytes = round_up(
            max(size for size, _ in stage.values()), parent_alignment
        )
        parent_bytes_by_plane[plane_id] = parent_bytes
        if FULL_ATTENTION in stage:
            kv_counts.append(parent_bytes // kv_stride)
    packing = {spec.group_id: 1 for spec, _ in groups}
    if kv_counts:
        packing[FULL_ATTENTION] = min(kv_counts)

    if len(by_plane) > 1:
        # Reconciling full-history counts can shrink a larger stage's parent.
        seed = pack(
            groups,
            prefix_granularity=prefix_granularity,
            cache_blocks_per_lcm_block=packing,
            alignment=alignment,
            max_padding_fraction=float("inf"),
        )
        parent_bytes_by_plane = dict(seed.plane_bytes)

    limits: dict[str, list[tuple[int, int]]] = {}
    for plane_id, parent_bytes in parent_bytes_by_plane.items():
        for group_id, (payload, stride_alignment) in by_plane[plane_id].items():
            if group_id != FULL_ATTENTION:
                limits.setdefault(group_id, []).append(
                    (parent_bytes // payload, parent_bytes // stride_alignment)
                )
    for group_id, constraints in limits.items():
        divisor = math.gcd(*(factor for _, factor in constraints))
        upper = min(divisor, *(count for count, _ in constraints))
        packing[group_id] = next(
            count for count in range(upper, 0, -1) if divisor % count == 0
        )
    return packing
