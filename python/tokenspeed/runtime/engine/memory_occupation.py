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

"""Device memory a sleeping engine releases (``release_memory_occupation``)
and restores on wake, one :class:`MemoryRegion` per tag.

The Rust control plane drains the engine and orders the regions (the KV
cache first, NCCL last; resume in reverse); the data plane frees and
restores each one. Each tag is released and restored independently, so the
RL loop can resume weights (and NCCL), push fresh weights, then resume the KV
cache:

- ``weights``: model parameters (CPU backup, or discard until a complete
  replica-committed update; frozen draft allocations retain CPU backup);
- ``kv_cache``: the cache arena (Ascend can back up an unchanged target's KV);
- ``cuda_graph``: the decode CUDA graph memory pool (discarded; every replay
  rewrites it before reading);
- ``acl_graph``: the Ascend decode graph pool (discarded or backed up to
  host memory according to the backend policy);
- ``nccl``: NCCL communicator buffers (suspended and resumed in place); only
  on an engine whose NCCL can suspend a communicator.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class MemoryRegion:
    """How one releasable tag frees and restores its device memory.

    Attributes:
        release: Frees the memory; runs once the scheduler has drained.
        resume: Restores the memory and whatever state must accompany it
            (zeroed KV, transfer-engine registration) before scheduling
            resumes.
    """

    release: Callable[[], None]
    resume: Callable[[], None]


def memory_regions(
    device,
    adapter,
    *,
    graph_tag: Literal["cuda_graph", "acl_graph"],
    nccl_suspendable: bool,
    synchronize_kv_before_registration: bool,
) -> dict[str, MemoryRegion]:
    """The releasable device-memory regions of an engine, keyed by tag.

    The memory-saver ``adapter`` unmaps and re-maps the allocator regions;
    the device handle does the data-plane work that must surround them.
    Which pools and peers that work touches is the handle's business; this
    side only says when. ``nccl_suspendable`` says whether the process's
    NCCL can suspend communicators; without it there is no ``nccl`` region.
    ``graph_tag`` selects the engine's graph pool.
    ``synchronize_kv_before_registration`` fences the KV clear before the
    transfer engine registers the re-mapped arena on devices that need it.
    """

    def release_kv_cache() -> None:
        # Wait for in-flight copies and deregister the arena from the PD
        # transfer engine before its memory goes away.
        device.prepare_kv_release()
        adapter.pause(tag="kv_cache")

    def resume_kv_cache() -> None:
        restored_host = device.before_kv_resume()
        try:
            adapter.resume(tag="kv_cache")
        except BaseException:
            rollback = getattr(device, "rollback_kv_resume_host", None)
            if rollback is not None:
                rollback()
            raise
        # Finish restoring or clearing the arena before exposing it to PD.
        if restored_host:
            device.finish_kv_resume(
                synchronize_before_registration=synchronize_kv_before_registration,
                freshly_restored_host_regions=restored_host,
            )
        else:
            device.finish_kv_resume(
                synchronize_before_registration=synchronize_kv_before_registration
            )

    def allocator_region(tag: str) -> MemoryRegion:
        def release() -> None:
            device.synchronize()
            adapter.pause(tag=tag)

        return MemoryRegion(release=release, resume=lambda: adapter.resume(tag=tag))

    regions = {
        "kv_cache": MemoryRegion(release=release_kv_cache, resume=resume_kv_cache),
        "weights": MemoryRegion(
            release=lambda: device.release_weights(adapter),
            resume=lambda: device.resume_weights(adapter),
        ),
        graph_tag: allocator_region(graph_tag),
    }
    if nccl_suspendable:
        regions["nccl"] = MemoryRegion(
            release=device.suspend_nccl, resume=device.resume_nccl
        )
    return regions
