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

"""Copy slot tensors directly between live weights and mapped staging rows."""

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.platform import CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import FormatSignature


@triton.jit
def _copy_expert_slots(
    pointers,
    WORDS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Cycle through the peers for each tile. A row is the source pointers
    # followed by the destination pointers for one complete expert.
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    field = 0
    boundary = 0
    first = 0
    size = WORDS[0]
    for j in tl.static_range(1, len(WORDS)):
        boundary += tl.cdiv(WORDS[j - 1], BLOCK)
        field = tl.where(tile >= boundary, j, field)
        first = tl.where(tile >= boundary, boundary, first)
        size = tl.where(tile >= boundary, WORDS[j], size)

    address = pointers + row * (2 * len(WORDS)) + field
    src = tl.load(address).to(tl.pointer_type(tl.uint64))
    dst = tl.load(address + len(WORDS)).to(tl.pointer_type(tl.uint64))
    offset = (tile - first).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(src + offset, offset < size, other=0)
    tl.store(dst + offset, value, offset < size)


@register_kernel(
    "communication",
    "copy_expert_slots",
    name="triton_copy_expert_slots",
    solution="triton",
    signatures={FormatSignature(())},
    capability=CapabilityRequirement(vendors=frozenset({"nvidia"})),
    priority=Priority.SPECIALIZED,
)
def triton_copy_expert_slots(pointers: torch.Tensor, words: tuple[int, ...]) -> None:
    """Copy one layer's pointer pairs. Only the model's field sizes specialize."""
    block = 1024
    tiles = sum(triton.cdiv(n, block) for n in words)
    _copy_expert_slots[(len(pointers), tiles)](pointers, words, block, num_warps=4)
