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

"""Host compression settings use the same merged cache geometry as raw L2."""

import json
from dataclasses import replace

import numpy as np
import pytest

from tokenspeed.runtime.cache.host_storage import HostCachePlan
from tokenspeed.runtime.cache.l2.huffman.config import HuffmanSettings
from tokenspeed.runtime.cache.l2.huffman.storage import HuffmanLayout
from tokenspeed.runtime.cache.l2.huffman.tables import calibrate
from tokenspeed.runtime.cache.transfer.layout import (
    CacheField,
    CacheGroupLayout,
    CacheTransferLayout,
)
from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import CacheGroupSpec

_ONLINE = {
    "packing": 3,
    "online": {"groups_per_kind": 4, "target_pages": 7},
}


def _layout():
    fields = tuple(
        CacheField(f"layer.{i}.{kind}", 0, i * 8192 + j * 4096, 16384, 4096)
        for i in range(2)
        for j, kind in enumerate(("k", "v"))
    )
    layout = CacheTransferLayout(
        8,
        (
            CacheGroupLayout(
                "state", 1, (CacheField("state", 0, 200000, 32768, 32768),)
            ),
            CacheGroupLayout("kv", 1, fields),
        ),
        (np.empty(500000, dtype=np.uint8),),
        (("state",), ("layer.0.k", "layer.0.v"), (), ("layer.1.k", "layer.1.v")),
    )
    specs = (
        CacheGroupSpec("state", "state", replayable=False),
        CacheGroupSpec(
            "kv",
            "full_history",
            rows_per_page=128,
            entry_stride_tokens=1,
            replayable=False,
        ),
    )
    return layout, specs


def test_online_uses_compact_parent_and_charges_overflow_against_host_budget():
    layout, specs = _layout()
    raw = HostCachePlan.build(layout, group_specs=specs, block_alignment=1)
    size = raw.parent_bytes
    assert raw.packing == raw.virtual_packing == (1, 2)
    settings = HuffmanSettings.from_json(json.dumps(_ONLINE))
    config = settings.resolve(layout, specs, parent_bytes=size)
    assert (config.group_id, config.channels, config.tokens_per_page, config.parts) == (
        "kv",
        32,
        64,
        2,
    )
    assert config.slot_bytes == 5376
    plan = HuffmanLayout.plan(
        total_parents=12,
        parent_bytes=size,
        block_bytes=16384,
        parts=config.parts,
        slot_bytes=config.slot_bytes,
        alignment=config.alignment,
    )
    assert (plan.parents, plan.packing, plan.blocks) == (12, 3, 36)
    assert plan.tail_bytes == 2820 and plan.tail_stride == 2944
    assert plan.tail_slots_per_parent == 10


@pytest.mark.parametrize(
    "size, block, parts, slot, alignment",
    [
        (32768, 16384, 2, 5376, 128),
        (58834944, 3407872, 4, 700416, 128),
        (8192, 6144, 1, 1536, 128),
        (16384, 8192, 2, 2048, 128),
    ],
)
def test_tail_rows_stay_within_their_assigned_parent(
    size, block, parts, slot, alignment
):
    plan = HuffmanLayout.plan(
        total_parents=511,
        parent_bytes=size,
        block_bytes=block,
        parts=parts,
        slot_bytes=slot,
        alignment=alignment,
    )
    ids = np.arange(plan.parents * plan.tail_slots_per_parent, dtype=np.int32)
    rows = plan.tail_row_ids(ids)
    starts = rows.astype(np.int64) * plan.tail_stride
    ends = starts + plan.tail_bytes
    assert np.array_equal(starts // size, ids // plan.tail_slots_per_parent)
    assert np.array_equal((ends - 1) // size, ids // plan.tail_slots_per_parent)
    assert np.all(ends[:-1] <= starts[1:])
    assert rows[-1] < plan.tail_rows
    assert plan.tail_row_ids(np.array([-1], dtype=np.int32)).item() == -1


def test_chunk_blocks_only_changes_transfer_batch_size():
    layout, specs = _layout()
    plan = HostCachePlan.build(layout, group_specs=specs, block_alignment=1)
    default = HuffmanSettings.from_json(json.dumps(_ONLINE)).resolve(
        layout, specs, parent_bytes=plan.parent_bytes
    )
    small = HuffmanSettings.from_json(
        json.dumps(_ONLINE | {"chunk_blocks": 1})
    ).resolve(layout, specs, parent_bytes=plan.parent_bytes)
    assert default.chunk_blocks == layout.num_lcm_blocks
    assert small.chunk_blocks == 1
    assert small == replace(default, chunk_blocks=1)


def test_offline_table_uses_participating_layers_and_byte_channels(tmp_path):
    layout, specs = _layout()
    path = tmp_path / "codebook.npz"
    settings = HuffmanSettings.from_json(
        json.dumps(dict(packing=3, table_path=str(path)))
    )
    with pytest.raises(FileNotFoundError):
        settings.resolve(layout, specs, parent_bytes=32768)
    table = calibrate(np.zeros((1, 2, 2, 64, 32), dtype=np.uint8), groups_per_kind=2)
    table.save(path)
    config = settings.resolve(layout, specs, parent_bytes=32768)
    np.testing.assert_array_equal(config.calibration.codes(), table.codes())


@pytest.mark.parametrize(
    "override",
    [
        {"packing": True},
        {"chunk_blocks": 0},
        {"chunk_blocks": 2**31},
        {"chunk_blocks": True},
        {"packing": 0},
        {"tail_count": 8},
        {"unexpected": 1},
        {"table_path": "table.npz"},
        {"online": None},
        {"online": {"groups_per_kind": 0, "target_pages": 1}},
    ],
)
def test_invalid_options_rejected_at_parse(override):
    with pytest.raises(ValueError, match="--kvstore-huffman-config"):
        HuffmanSettings.from_json(json.dumps(_ONLINE | override))


@pytest.mark.parametrize(
    "override",
    [
        {"packing": 2},
        {"chunk_blocks": 9},
        {"packing": 9999},
        {"group_id": "state"},
        {"online": {"groups_per_kind": 65, "target_pages": 1}},
    ],
)
def test_incompatible_geometry_fails_before_allocation(override):
    settings = HuffmanSettings.from_json(json.dumps(_ONLINE | override))
    with pytest.raises(ValueError):
        settings.resolve(*_layout(), parent_bytes=32768)


@pytest.mark.parametrize("parents, error", [(1, ValueError), (2**30, OverflowError)])
def test_tail_reservation_requires_addressable_prefix_blocks(parents, error):
    with pytest.raises(error):
        HuffmanLayout.plan(
            total_parents=parents,
            parent_bytes=8192,
            block_bytes=4096,
            parts=2,
            slot_bytes=1280,
            alignment=128,
        )
