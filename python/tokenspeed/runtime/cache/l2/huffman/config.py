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

"""Resolve opt-in Host KV compression from the rank's merged cache layout."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import msgspec

from tokenspeed.runtime.cache.l2.huffman.storage import HuffmanLayout
from tokenspeed.runtime.cache.l2.huffman.tables import HuffmanTables

if TYPE_CHECKING:
    from tokenspeed.runtime.cache.host_storage import HostCachePlan
    from tokenspeed.runtime.cache.transfer.layout import CacheTransferLayout
    from tokenspeed.runtime.layers.attention.kv_cache.recipes.spec import CacheGroupSpec


class OnlineCalibration(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """Learn a table from the first target_pages transferred codec pages."""

    groups_per_kind: int
    target_pages: int

    def __post_init__(self) -> None:
        if self.target_pages <= 0 or not 1 <= self.groups_per_kind <= 128:
            raise ValueError(
                "expected positive target_pages and 1 to 128 groups_per_kind"
            )


@dataclass(frozen=True, slots=True)
class HuffmanConfig:
    """Storage and transfer geometry for a single full-history group."""

    group_id: str
    parts: int
    slot_bytes: int
    tail_count: int
    alignment: int
    channels: int
    tokens_per_page: int
    calibration: OnlineCalibration | HuffmanTables
    chunk_blocks: int
    layers_per_chunk: int

    def capacity(self, plan: HostCachePlan, *, total_parents: int) -> HuffmanLayout:
        """Reserve overflow space inside the agreed Host budget before allocation."""
        from tokenspeed_kernel.ops.kvcache.huffman import validate_huffman_slot

        group = next(g for g in plan.layout.groups if g.group_id == self.group_id)
        validate_huffman_slot(
            layers=len(group.fields) // 2,
            tokens=self.tokens_per_page,
            channels=self.channels,
            slot_bytes=self.slot_bytes,
        )
        return HuffmanLayout.plan(
            total_parents=total_parents,
            parent_bytes=plan.parent_bytes,
            block_bytes=sum(f.payload_bytes for f in group.fields),
            parts=self.parts,
            slot_bytes=self.slot_bytes,
            tail_count=self.tail_count,
            alignment=self.alignment,
        )


class HuffmanSettings(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """User-selected density, overflow capacity and one source for the codebook."""

    packing: int
    tail_count: int
    group_id: str | None = None
    online: OnlineCalibration | None = None
    table_path: str | None = None
    chunk_blocks: int | None = None

    @classmethod
    def from_json(cls, value: str) -> HuffmanSettings:
        """Parse the CLI option without opening files on the launcher."""
        try:
            return msgspec.json.decode(value, type=cls)
        except msgspec.DecodeError as exc:
            raise ValueError(f"--kvstore-huffman-config: {exc}") from exc

    def __post_init__(self) -> None:
        if not 1 <= self.tail_count < 2**31 or not 1 <= self.packing < 2**31:
            raise ValueError("packing and tail_count must be positive int32 values")
        if self.chunk_blocks is not None and not 1 <= self.chunk_blocks < 2**31:
            raise ValueError("chunk_blocks must be a positive int32 value")
        if (self.online is None) == (self.table_path is None):
            raise ValueError("choose exactly one of online and table_path")
        if self.table_path == "" or self.group_id == "":
            raise ValueError("table_path and group_id cannot be empty")

    def resolve(
        self,
        layout: CacheTransferLayout,
        group_specs: Sequence[CacheGroupSpec],
        *,
        parent_bytes: int,
    ) -> HuffmanConfig:
        """Size slots within a compact parent, independent of the snapshot pool."""
        candidates = [
            spec
            for spec in group_specs
            if spec.attn_kind == "full_history"
            and (self.group_id is None or spec.group_id == self.group_id)
        ]
        if len(candidates) != 1:
            raise ValueError(
                "Huffman requires one full-history group; specify group_id when ambiguous"
            )
        spec = candidates[0]
        if spec.shard_count != 1 or spec.entry_stride_tokens != 1:
            raise ValueError("Huffman requires unsharded, token-addressed KV")
        group = next(g for g in layout.groups if g.group_id == spec.group_id)
        rows = spec.rows_per_page
        assert rows is not None
        field_bytes = group.fields[0].payload_bytes
        channels, remainder = divmod(field_bytes, rows)
        if (
            remainder
            or len(group.fields) % 2
            or any(f.payload_bytes != field_bytes for f in group.fields)
        ):
            raise ValueError(
                "Huffman requires equal K/V fields with whole byte channels"
            )
        layers = len(group.fields) // 2
        block_bytes = len(group.fields) * field_bytes
        # Keep codec pages within 64 tokens and never split a token or pad a block.
        tokens = math.gcd(64, rows)
        parts = rows // tokens
        alignment = math.gcd(128, parent_bytes)
        slot = parent_bytes // (self.packing * parts * alignment) * alignment
        if (
            self.packing <= parent_bytes // block_bytes
            or alignment % 4
            or slot <= 4
            or parent_bytes // (parts * slot) != self.packing
        ):
            raise ValueError(
                "packing must increase raw KV density and fit aligned slots"
            )
        if self.tail_count < parts:
            raise ValueError("tail_count must cover at least one whole KV block")
        device_blocks = layout.num_lcm_blocks * group.cache_blocks_per_lcm_block
        chunk_blocks = self.chunk_blocks
        if chunk_blocks is None:
            # Default to 32 MiB of raw scratch per direction or one larger block.
            chunk_blocks = min(device_blocks, max(1, (32 << 20) // block_bytes))
        elif chunk_blocks > device_blocks:
            raise ValueError("chunk_blocks exceeds the Device group's block count")
        return HuffmanConfig(
            group_id=group.group_id,
            parts=parts,
            slot_bytes=slot,
            tail_count=self.tail_count,
            alignment=alignment,
            channels=channels,
            tokens_per_page=tokens,
            calibration=self._resolve_calibration(
                layers=layers, channels=channels, parts=parts
            ),
            chunk_blocks=chunk_blocks,
            layers_per_chunk=min(4, layers),
        )

    def _resolve_calibration(
        self, *, layers: int, channels: int, parts: int
    ) -> OnlineCalibration | HuffmanTables:
        if self.online is not None:
            if self.online.groups_per_kind > layers * channels:
                raise ValueError("more Huffman groups than layer-channel pairs")
            # Before calibration every page uses a tail. A partly reserved block
            # cannot be submitted to complete the sample.
            if self.online.target_pages > self.tail_count // parts * parts:
                raise ValueError(
                    "tail_count cannot cover the online calibration sample"
                )
            return self.online
        assert self.table_path is not None
        return HuffmanTables.load(
            Path(self.table_path), layers=layers, channels=channels
        )
