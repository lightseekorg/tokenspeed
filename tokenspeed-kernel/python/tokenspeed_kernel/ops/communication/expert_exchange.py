# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: Copyright (c) 2026 LightSeek Foundation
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

"""One layer of peer-addressable scratch for online expert redistribution."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from itertools import accumulate

import torch
import torch.distributed as dist
from tokenspeed_kernel.ops.communication.fabric import (
    FabricRowAllocator,
    group_has_fabric,
    group_host_span,
)
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import FormatSignature

logger = logging.getLogger(__name__)


def _gather(group: dist.ProcessGroup, item):
    with torch.inference_mode(False):
        items = [None] * group.size()
        dist.all_gather_object(items, item, group=group)
    return items


class ExpertExchangeWorkspace:
    """One local row per EP rank, shared by serial target and draft updates.

    Only the mapped tensor owns GPU memory here. No views or remote addresses
    survive a communication workspace release.
    """

    def __init__(
        self, allocator: FabricRowAllocator, group: dist.ProcessGroup, size: int
    ):
        self.allocator = allocator
        self.group = group
        g = allocator.granularity
        self.row_bytes = ((size + g - 1) // g) * g
        self.rows: torch.Tensor | None = None

    def try_map(self) -> bool:
        """All ranks either retain the new mappings or drop them before warmup."""
        exchanged = False

        def exchange(payload: bytes) -> list[bytes]:
            nonlocal exchanged
            exchanged = True
            handles = _gather(self.group, payload)
            if not all(handles):
                raise RuntimeError("an EP peer could not export its staging buffer")
            return handles

        rows = None
        try:
            rows, _ = self.allocator.map_rows(
                range(self.group.size() + 1),
                self.row_bytes,
                rank=self.group.rank(),
                granularity=self.allocator.granularity,
                exchange_handles=exchange,
            )
        except RuntimeError as error:
            # Allocation/export can fail before peers call exchange(). Complete
            # that collective too, then agree on import/map success separately.
            if not exchanged:
                _gather(self.group, b"")
            logger.warning(f"Expert exchange fabric mapping failed: {error}")
        if not all(_gather(self.group, rows is not None)):
            return False
        self.rows = rows
        return True

    def release(self) -> None:
        """Drop mappings after the last synchronized exchange."""
        self.rows = None

    def restore(self) -> None:
        """Remap on all peers before accepting another update."""
        if self.rows is None and not self.try_map():
            raise RuntimeError("Cannot restore expert exchange fabric mappings")

    def close(self) -> None:
        self.release()


class ExpertExchange:
    """Stage remote and local transfers before replacing any live slots."""

    def __init__(
        self,
        workspace: ExpertExchangeWorkspace,
        group: dist.ProcessGroup,
        sizes: tuple[int, ...],
        max_copies: int,
        *,
        reused_workspace: bool = False,
    ):
        from tokenspeed_kernel.ops.communication._triton import (  # noqa: F401
            expert_exchange,
        )

        self.workspace = workspace
        self.reused_workspace = reused_workspace
        self.group = group
        self._copy = select_kernel(
            "communication",
            "copy_expert_slots",
            FormatSignature(()),
            traits={},
            solution=None,
            override=None,
        )
        self._words = tuple(n // 8 for n in sizes)
        self._offsets = tuple(accumulate(sizes, initial=0))[:-1]
        self._slot_bytes = sum(sizes)
        device = workspace.allocator.device
        self._descriptors = torch.empty(
            (max_copies, 2 * len(sizes)), dtype=torch.int64, device=device
        )
        self._fence = torch.zeros(1, dtype=torch.int32, device=device)

    @property
    def metadata_bytes(self) -> int:
        return self._descriptors.nbytes + self._fence.nbytes

    @property
    def staging_bytes(self) -> int:
        """Count the mapped row only for the exchange that reserved it."""
        return self.metadata_bytes + (
            0 if self.reused_workspace else self.workspace.row_bytes
        )

    def transfer(
        self,
        tensors: Sequence[torch.Tensor],
        sends: Sequence[tuple[int, int, int]],
        writes: Sequence[tuple[int, int]],
    ) -> None:
        """Move one layer. Every EP peer participates, including idle ranks.

        Args:
            tensors: The live slot-major fields.
            sends: Source slot, destination EP rank and its staging slot.
            writes: Destination live slot and local staging slot to read.
        """
        rows = self.workspace.rows
        if rows is None:
            raise RuntimeError("Expert exchange workspace is suspended")
        # Resolve all addresses for this update, including after a remap.
        base = rows.data_ptr()
        local = len(tensors[0])
        pointers = [(t.data_ptr(), t.stride(0) * t.element_size()) for t in tensors]

        def live(slot: int) -> tuple[int, ...]:
            if not 0 <= slot < local:
                raise ValueError(f"Invalid live expert slot {slot}")
            return tuple(ptr + slot * stride for ptr, stride in pointers)

        def staged(rank: int, slot: int) -> tuple[int, ...]:
            if not 0 <= rank < len(rows) or not 0 <= slot < local:
                raise ValueError(f"Invalid expert staging destination {(rank, slot)}")
            start = base + rank * self.workspace.row_bytes + slot * self._slot_bytes
            return tuple(start + offset for offset in self._offsets)

        pairs = [live(src) + staged(peer, dst) for src, peer, dst in sends]
        pairs.extend(staged(self.group.rank(), src) + live(dst) for dst, src in writes)
        if pairs:
            # The pinned allocation stays valid until the async copy completes.
            cpu = torch.tensor(pairs, device="cpu", dtype=torch.int64, pin_memory=True)
            self._descriptors[: len(pairs)].copy_(cpu, non_blocking=True)
        if sends:
            self._copy(self._descriptors[: len(sends)], self._words)
        # Both fences are stream ordered. Finish all reads from live slots
        # before overwriting them, and all reads of staging before reusing it.
        dist.all_reduce(self._fence, op=dist.ReduceOp.MAX, group=self.group)
        if writes:
            self._copy(self._descriptors[len(sends) : len(pairs)], self._words)
        dist.all_reduce(self._fence, op=dist.ReduceOp.MAX, group=self.group)


def try_create_expert_exchange(
    *,
    group: dist.ProcessGroup,
    cpu_group: dist.ProcessGroup,
    ranks: Sequence[int],
    weights: dict[int, tuple[torch.Tensor, ...]],
    redundant: int,
    shared: ExpertExchangeWorkspace | None,
) -> ExpertExchange | None:
    """Select a transport collectively at startup, before sizing the KV arena.

    The caller validates identical field shapes across local layers. EP peers
    must also agree on layer ownership, layout, and scratch reuse.
    """
    if len(ranks) == 1 or group_host_span(ranks) is None or not group_has_fabric(ranks):
        return None
    reference = next(iter(weights.values()))
    device = reference[0].device if reference else torch.device("cpu")
    local = len(reference[0]) if reference else 0
    sizes = tuple(t[0].nbytes for t in reference)
    size = local * sum(sizes)
    compatible = (
        device.type == "cuda"
        and dist.get_process_group_ranks(group) == list(ranks)
        and dist.get_process_group_ranks(cpu_group) == list(ranks)
        and all(
            t.device == device
            and t.data_ptr() % 8 == 0
            and (local == 1 or t.stride(0) >= t[0].numel())
            and t.stride(0) * t.element_size() % 8 == 0
            for fields in weights.values()
            for t in fields
        )
        and all(n and n % 8 == 0 for n in sizes)
        # Grid Y covers the fields in 1024-word tiles.
        and sum((n + 8191) // 8192 for n in sizes) <= 65535
    )
    workspace = None
    if (
        compatible
        and shared is not None
        and shared.group is cpu_group
        and shared.allocator.device == device
        and shared.row_bytes >= size
    ):
        workspace = shared
    elif compatible:
        try:
            allocator = FabricRowAllocator(device, host=False)
            workspace = ExpertExchangeWorkspace(allocator, cpu_group, size)
        except (ImportError, RuntimeError) as error:
            logger.warning(f"Expert exchange fabric unavailable: {error}")

    reuse = workspace is not None and workspace is shared
    signature = None
    if workspace is not None:
        signature = (
            tuple(sorted(weights)),
            local,
            redundant,
            sizes,
            workspace.allocator.granularity,
            reuse,
        )
    # Even a rank that declined fabric must participate in the agreement.
    signatures = _gather(cpu_group, signature)
    if workspace is None or any(peer != signature for peer in signatures):
        return None
    if not reuse and not workspace.try_map():
        return None
    # A card sends at most one copy per slot plus all redundant copies.
    # Same-card staging and final writes each need at most one row per slot.
    return ExpertExchange(
        workspace, group, sizes, 3 * local + redundant, reused_workspace=reuse
    )
