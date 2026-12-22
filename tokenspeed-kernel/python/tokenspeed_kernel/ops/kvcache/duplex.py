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

"""Batched copy-engine exchange of packed Host and strided Device blocks."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
from tokenspeed_kernel.ops.kvcache.host_transfer import (
    BlockTransferBatch,
    HostTransferGeometry,
)
from tokenspeed_kernel.thirdparty.cuda.memcpy_batch import copy_batch, supports_duplex

__all__ = ["DuplexRows", "split_duplex", "supports_duplex", "submit_duplex"]


class DuplexRows(NamedTuple):
    """Each group's loads begin with the pages whose old bytes must be saved."""

    loads: BlockTransferBatch
    write_hosts: tuple[np.ndarray, ...]
    ordered: BlockTransferBatch


def split_duplex(
    writes: BlockTransferBatch,
    loads: BlockTransferBatch,
    geometry: HostTransferGeometry,
) -> DuplexRows | None:
    """Match by local group and block, leaving other evictions behind the store fence."""
    ordered_d, ordered_h, load_d, load_h, write_h = [], [], [], [], []
    # Groups share physical Host parents. Never overwrite a load source,
    # including through a different group's packing.
    parents = set()
    for g, (wd, wh, ld, lh) in enumerate(
        zip(
            writes.device_groups,
            writes.host_groups,
            loads.device_groups,
            loads.host_groups,
            strict=True,
        )
    ):
        for column, limit in (
            (wd, geometry.max_device_block_id(g)),
            (ld, geometry.max_device_block_id(g)),
            (wh, geometry.max_host_block_id(g)),
            (lh, geometry.max_host_block_id(g)),
        ):
            if len(column) and (column.min() < 1 or column.max() > limit):
                raise ValueError("duplex block outside transfer geometry")
        packing = geometry.host_group_packing[g]
        # Sibling blocks in one group occupy disjoint ranges. A parent
        # reused by another group can have entirely different boundaries.
        if np.intersect1d(lh, wh).size:
            return None
        group_parents = np.unique((np.concatenate((lh, wh)) - 1) // packing)
        if not parents.isdisjoint(group_parents):
            return None
        parents.update(group_parents)
        if any(len(np.unique(c)) != len(c) for c in (wd, wh, ld)):
            return None
        _, wi, li = np.intersect1d(wd, ld, assume_unique=True, return_indices=True)
        ordered_d.append(np.delete(wd, wi))
        ordered_h.append(np.delete(wh, wi))
        write_h.append(wh[wi])
        load_d.append(np.concatenate((ld[li], np.delete(ld, li))))
        load_h.append(np.concatenate((lh[li], np.delete(lh, li))))
    if not any(len(h) for h in write_h):
        return None
    return DuplexRows(
        BlockTransferBatch.from_group_pairs(load_d, load_h),
        tuple(write_h),
        BlockTransferBatch.from_group_pairs(ordered_d, ordered_h),
    )


def submit_duplex(
    rows: DuplexRows,
    geometry: HostTransferGeometry,
    buffers,
    host,
    write_stream,
    load_stream,
    events,
    submitted,
) -> None:
    """Submit on the owning device's worker. Publish a layer only after recording its event."""
    torch.cuda.set_device(buffers[0].device)
    if (
        not host.is_pinned()
        or not host.is_contiguous()
        or host.nbytes < geometry.num_host_lcm_blocks * geometry.host_lcm_block_bytes
    ):
        raise ValueError("duplex requires the complete pinned Host storage")
    bases = [b.data_ptr() for b in buffers]
    host_base = host.data_ptr()
    fields = geometry.host_rows.tolist()
    saved = torch.cuda.Event()
    for (offset, count), event, ready in zip(
        geometry.layer_slices, events, submitted, strict=True
    ):
        paired, extra = [], []
        for g, buf, zero, stride, block, field, packing, size in fields[
            offset : offset + count
        ]:
            ids = rows.loads.device_groups[g]
            if not len(ids):
                continue
            if zero + int(ids.max()) * stride + size > buffers[buf].nbytes:
                raise ValueError("duplex field outside device buffer")
            device = bases[buf] + zero + ids * stride

            def host_addresses(blocks):
                parent, child = np.divmod(blocks - 1, packing)
                return (
                    host_base
                    + parent * geometry.host_lcm_block_bytes
                    + child * block
                    + field
                )

            incoming = host_addresses(rows.loads.host_groups[g])
            n = len(rows.write_hosts[g])
            sizes = np.full(len(ids), size, dtype=np.int64)
            if n:
                paired.append(
                    (
                        device[:n],
                        incoming[:n],
                        sizes[:n],
                        host_addresses(rows.write_hosts[g]),
                    )
                )
            if n < len(ids):
                extra.append((device[n:], incoming[n:], sizes[n:]))
        if paired:
            dev, src, sizes, dst = (np.concatenate(col) for col in zip(*paired))
            # Bound submission latency without fragmenting small layers.
            step = min(1024, max(64, (len(dev) + 15) // 16))
            for start in range(0, len(dev), step):
                tile = slice(start, start + step)
                copy_batch(dst[tile], dev[tile], sizes[tile], write_stream)
                saved.record(write_stream)
                load_stream.wait_event(saved)
                copy_batch(dev[tile], src[tile], sizes[tile], load_stream)
        if extra:
            dev, src, sizes = (np.concatenate(col) for col in zip(*extra))
            for start in range(0, len(dev), 1024):
                tile = slice(start, start + 1024)
                copy_batch(dev[tile], src[tile], sizes[tile], load_stream)
        event.record(load_stream)
        ready.set_result(None)
