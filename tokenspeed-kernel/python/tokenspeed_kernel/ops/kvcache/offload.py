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

_SMEM_PACKED_POW2_LIMIT = 192 * 1024
_SMEM_PACKED_MAX_ENTRIES = 65535


def hash_geometry(queries: int, topk: int) -> tuple[int, bool]:
    """Return table slots and shared placement for a fixed selection geometry.

    Shared tables pack ``(key_47b << 16) | owner_16b`` into one 8-byte slot so
    shapes up to 16,384 selections (e.g. W8 x TopK=2048 at 1.5x = 24,576 slots,
    192 KiB) stay entirely in SM90 shared memory alongside per-entry slot cache.
    Larger shapes use budgeted global tables.
    """
    entries = queries * topk
    if entries <= 0:
        raise ValueError("offload selection width must be positive")
    pow2 = 1 << (2 * entries - 1).bit_length()
    if entries <= _SMEM_PACKED_MAX_ENTRIES:
        if pow2 * 8 <= _SMEM_PACKED_POW2_LIMIT:
            return pow2, True
        three_half = ((entries * 3 + 1) // 2 + 1023) & ~1023
        if three_half * 8 <= _SMEM_PACKED_POW2_LIMIT:
            return three_half, True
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
