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

"""A vocabulary-sharded embedding read from its owner's shard in one launch.

Every rank's shard of the table lies at the same offset of the group's
symmetric heap, so a row's owner shard is a heap-base delta away: each rank
reads every row itself (no partial lookup, no all-reduce) and writes it
``HC`` times (the residual streams of the first layer).
"""

from __future__ import annotations

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options
from tokenspeed_kernel_amd._triton import compile_ahead, gl, gluon

NUM_WARPS = 2
BLOCK = gl.constexpr(1024)


@gluon.jit
def gluon_peer_embed_gfx950(
    ids,
    out,
    weight,
    bases,
    RANK: gl.constexpr,
    W: gl.constexpr,
    PER: gl.constexpr,
    VOCAB: gl.constexpr,
    H: gl.constexpr,
    HC: gl.constexpr,
):
    row = gl.program_id(0)
    layout: gl.constexpr = gl.BlockedLayout([8], [64], [gl.num_warps()], [0])
    cols = gl.program_id(1) * BLOCK + gl.arange(0, BLOCK, layout)
    token = gl.minimum(gl.maximum(gl.load(ids + row).to(gl.int64), 0), VOCAB - 1)
    owner = token // PER
    src = weight
    if W > 1:
        delta = gl.load(bases + owner) - gl.load(bases + RANK)
        src = (weight.to(gl.pointer_type(gl.int8), bitcast=True) + delta).to(
            gl.pointer_type(gl.bfloat16), bitcast=True
        )
    values = gl.load(src + (token - owner * PER) * H + cols, mask=cols < H)
    for k in gl.static_range(HC):
        gl.store(out + (row * HC + k).to(gl.int64) * H + cols, values, mask=cols < H)


def launch_peer_embed_gfx950(
    ids: torch.Tensor,
    out: torch.Tensor,
    weight: torch.Tensor,
    bases: torch.Tensor | None,
    rank: int,
    world: int,
    vocab: int,
    warmup: bool = False,
) -> None:
    """``out[r, k] = table[ids[r]]`` for every ``k`` (with ``warmup``, compile
    and load the launch only).

    Args:
        ids: ``[rows]`` token ids.
        out: ``[rows, HC, H]`` BF16, contiguous.
        weight: This rank's ``[per, H]`` BF16 shard on the symmetric heap (ids
            ``per rank ..``), contiguous.
        bases: int64 ``[world]`` heap bases; None at world 1.
        rank: This rank in the group.
        world: Ranks of the group.
        vocab: Real ids (the shards' padding is never read).
    """
    rows, hc, hidden = out.shape
    args = (
        ids,
        out,
        weight,
        bases if bases is not None else ids,
        rank,
        world,
        weight.shape[0],
        vocab,
        hidden,
        hc,
    )
    grid = (rows, -(-hidden // BLOCK.value))
    if warmup:
        compile_ahead(
            gluon_peer_embed_gfx950,
            *args,
            num_warps=NUM_WARPS,
            **extern_compile_options(),
        )
        return
    gluon_peer_embed_gfx950[grid](
        *args, num_warps=NUM_WARPS, **extern_compile_options()
    )
