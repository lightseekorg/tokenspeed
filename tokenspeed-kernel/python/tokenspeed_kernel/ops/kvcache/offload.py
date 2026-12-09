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

"""Public sparse KV residency API; NVIDIA uses the CuTe DSL implementation."""

import torch
from tokenspeed_kernel.ops.kvcache.cute_dsl import (
    accepted_ids,
    current_slots,
)
from tokenspeed_kernel.ops.kvcache.cute_dsl import (
    cute_dsl_offload_copy_rows as copy_rows,
)
from tokenspeed_kernel.ops.kvcache.cute_dsl import (
    cute_dsl_offload_materialize as materialize,
)
from tokenspeed_kernel.ops.kvcache.cute_dsl import (
    reset_lru,
    seed_locations,
    seed_rows,
)

_MAX_PACKED_SLOTS = 24 * 1024
_MAX_RING_SLOTS = 4096
_MAX_SHARED_ENTRIES = 65534


def ring_table_slots(reserved: int) -> int:
    """Power-of-two shared hash size (load <= 0.67) for reserved/ring tags."""
    if reserved <= 0:
        return 0
    min_slots = max(2, (reserved * 3 + 1) // 2)
    slots = 1 << (min_slots - 1).bit_length()
    return slots if slots <= _MAX_RING_SLOTS else 0


def _hash_plan(
    queries: int,
    topk: int,
    *,
    hot: int | None = None,
    reserved: int = 0,
    device: torch.device | str | None = None,
) -> tuple[int, bool, int]:
    """Return ``(table_slots, shared, ring_slots)`` for HashResolve."""
    entries = queries * topk
    if entries <= 0:
        raise ValueError("offload selection width must be positive")
    global_pow2 = 1 << (2 * entries - 1).bit_length()
    if entries > _MAX_SHARED_ENTRIES or torch.version.hip is not None:
        return global_pow2, False, 0
    if device is None:
        if not torch.cuda.is_available():
            return global_pow2, False, 0
    elif torch.device(device).type != "cuda":
        return global_pow2, False, 0

    limit = torch.cuda.get_device_properties(device).shared_memory_per_block_optin
    # HashResolve allocates 32 int32 scan counters, int64 current slots, an
    # optional int64 ring table, the packed main table, and uint16 positions.
    # Each allocation starts on a 16-byte boundary.
    base_scratch = 32 * 4 + ((queries * 8 + 15) // 16) * 16 + entries * 2

    # Prefer a single shared table when it fits: avoids a second hash pass.
    three_half = ((entries * 3 + 1) // 2 + 1023) & ~1023
    for slots in (global_pow2, three_half):
        if slots <= _MAX_PACKED_SLOTS and slots * 8 + base_scratch <= limit:
            return slots, True, 0

    # When a single table overflows SMEM (e.g. W16 on SM90 or smaller-SMEM
    # GPUs), pre-filter reserved/ring tags in a small power-of-two SMEM table
    # so the main table only needs to hold min(entries, hot) ordinary keys.
    ring_slots = ring_table_slots(reserved) if hot is not None else 0
    if ring_slots > 0 and hot is not None and hot < entries:
        ring_pow2 = 1 << (2 * hot - 1).bit_length()
        ring_three_half = ((hot * 3 + 1) // 2 + 1023) & ~1023
        ring_scratch = base_scratch + ring_slots * 8
        for slots in (ring_pow2, ring_three_half):
            if slots <= _MAX_PACKED_SLOTS and slots * 8 + ring_scratch <= limit:
                return slots, True, ring_slots

    return global_pow2, False, 0


def hash_geometry(
    queries: int,
    topk: int,
    *,
    hot: int | None = None,
    reserved: int = 0,
    device: torch.device | str | None = None,
) -> tuple[int, bool]:
    """Return table slots and shared placement on the cache device.

    Prefers a single packed SMEM table when it fits. When a single table would
    overflow SMEM and ``hot`` plus a bounded ``reserved`` region are supplied,
    falls back to a two-tier SMEM plan that short-circuits reserved/ring tags
    before main-table insertion so the main table only needs to size for
    ``hot`` ordinary keys. Otherwise budgets a global table.

    With no explicit device, use the current CUDA device. CPU planning
    conservatively budgets a global table.
    """
    slots, shared, _ = _hash_plan(
        queries, topk, hot=hot, reserved=reserved, device=device
    )
    return slots, shared


__all__ = [
    "accepted_ids",
    "copy_rows",
    "current_slots",
    "hash_geometry",
    "materialize",
    "reset_lru",
    "ring_table_slots",
    "seed_locations",
    "seed_rows",
]
