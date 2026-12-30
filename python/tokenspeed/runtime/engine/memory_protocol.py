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

"""Cumulative host capabilities and serving-rank version agreement.

Protocol 2 agrees on weight-load prerequisites and commits. Protocol 3 keeps
those guarantees and also coordinates memory transitions across the replica.
Ascend ranks must agree before starting saver-specific HCCL collectives.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch.distributed as dist

if TYPE_CHECKING:
    from tokenspeed.runtime.cache.host_storage import HostL2Allocator

# v2 coordinates weight-load prerequisites, outcomes and commits. It retains
# the mainline memory drain/synchronization behavior.
WEIGHT_UPDATE_PROTOCOL = 2
# v3 retains v2 and adds replica-wide release/resume request agreement,
# preflight/drain checks and device-completion acknowledgements.
WEIGHT_UPDATE_WITH_MEMORY_TRANSITIONS_PROTOCOL = 3
# v4 adds a replica-wide Host cache clear before releasing weight storage.
HOST_CACHE_SLEEP_PROTOCOL = 4
# v5 guards the snapshot pool independently of the Host L2 prefix index.
SNAPSHOT_SLEEP_PROTOCOL = 5


def check_memory_protocol(
    group: dist.ProcessGroup,
    *,
    replica_memory_transitions: bool,
    host_l2_allocator: HostL2Allocator | None,
    snapshot_allocator: HostL2Allocator | None = None,
) -> None:
    """Reject a mixed Ascend replica before a rank starts saver-specific work."""
    if group.size() == 1:
        return
    protocol = (
        WEIGHT_UPDATE_WITH_MEMORY_TRANSITIONS_PROTOCOL
        if replica_memory_transitions
        else WEIGHT_UPDATE_PROTOCOL
    )
    # Preserve the original integer handshake for built-in allocation. External
    # pools size and refuse L2 differently, so all ranks must select the same backend.
    local: int | tuple[int, str] = protocol
    if host_l2_allocator is not None:
        cls = type(host_l2_allocator)
        local = (protocol, f"{cls.__module__}.{cls.__qualname__}")
    if snapshot_allocator is not None:
        cls = type(snapshot_allocator)
        l2 = "built-in" if isinstance(local, int) else local[1]
        local = (protocol, f"{l2}, snapshot={cls.__module__}.{cls.__qualname__}")
    peers = [None] * group.size()
    dist.all_gather_object(peers, local, group=group)
    versions = [p if isinstance(p, int) else p[0] for p in peers]
    if any(version != protocol for version in versions):
        raise RuntimeError(
            "Memory protocol mismatch before serving. "
            f"Versions in rank order: {versions}. "
            "Use the same memory protocol on every serving rank."
        )
    if any(peer != local for peer in peers):
        allocators = ["built-in" if isinstance(p, int) else p[1] for p in peers]
        raise RuntimeError(
            f"Host L2 allocator mismatch or snapshot allocator mismatch before serving. Allocators in rank order: {allocators}"
        )
