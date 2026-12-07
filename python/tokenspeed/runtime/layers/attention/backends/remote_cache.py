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

"""Owned host-side destination metadata for a remote-prefill admission."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tokenspeed_engine import scheduler


@dataclass(frozen=True)
class RemoteCacheAdmission:
    """One admitted request's expected frontier and raw destination blocks.

    The frontier is the absolute prompt length, including any cached prefix.
    Rows use the scheduler's page units and retain null holes and padding.
    Completion of the transfer is signalled separately.
    """

    request_id: str
    position: int
    block_tables: Mapping[str, tuple[int, ...]]

    @classmethod
    def from_prefill(
        cls, batch: scheduler.Forward.Batch, slots: Sequence[int]
    ) -> Mapping[int, RemoteCacheAdmission]:
        """Snapshot only the admitted prefix of the batch, indexed by slot."""
        tables = batch.block_tables
        ids = batch.request_ids
        lengths = batch.prefill_lengths
        count = len(slots)
        if (
            len(ids) < count
            or len(lengths) < count
            or any(len(rows) < count for rows in tables.values())
        ):
            raise ValueError("Remote cache metadata does not cover all admitted slots")
        admissions = {}
        for row, slot in enumerate(slots):
            if slot < 0 or slot in admissions or lengths[row] < 0 or not ids[row]:
                raise ValueError(
                    "Invalid request, slot or frontier in remote cache admission"
                )
            admissions[slot] = cls(
                request_id=ids[row],
                position=int(lengths[row]),
                block_tables=MappingProxyType(
                    {
                        group: tuple(int(block) for block in rows[row])
                        for group, rows in tables.items()
                    }
                ),
            )
        return MappingProxyType(admissions)
