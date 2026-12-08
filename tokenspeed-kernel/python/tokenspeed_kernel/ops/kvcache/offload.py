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


def hash_geometry(
    queries: int, topk: int, *, device: torch.device | str | None = None
) -> tuple[int, bool]:
    """Return table slots and shared placement on the cache device.

    With no explicit device, use the current CUDA device. CPU planning
    conservatively budgets a global table.
    """
    entries = queries * topk
    if entries <= 0:
        raise ValueError("offload selection width must be positive")
    pow2 = 1 << (2 * entries - 1).bit_length()
    three_half = ((entries * 3 + 1) // 2 + 1023) & ~1023
    if min(pow2, three_half) > _MAX_PACKED_SLOTS or torch.version.hip is not None:
        return pow2, False
    if device is None:
        if not torch.cuda.is_available():
            return pow2, False
    elif torch.device(device).type != "cuda":
        return pow2, False

    limit = torch.cuda.get_device_properties(device).shared_memory_per_block_optin
    # HashResolve allocates 32 int32 scan counters, int64 current slots, the
    # packed table, and uint16 positions. The table starts at a 16-byte boundary.
    scratch = 32 * 4 + ((queries * 8 + 15) // 16) * 16 + entries * 2
    for slots in (pow2, three_half):
        if slots <= _MAX_PACKED_SLOTS and slots * 8 + scratch <= limit:
            return slots, True
    return pow2, False


__all__ = [
    "accepted_ids",
    "copy_rows",
    "current_slots",
    "hash_geometry",
    "materialize",
    "reset_lru",
    "seed_locations",
    "seed_rows",
]
