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

"""Package-prefill top-k reduction that publishes finished row tiles to their owners.

Under TP the routed MoE's output on every rank is a partial over its slice of
the expert intermediate, which a reduce-scatter sums: owner ``q`` takes rows
``[q * L, (q + 1) * L)`` (``L = rows / 8``) from every rank. This reduction
writes the same rows, with the same bits, as the plain top-k reduction
(``gluon_mxfp4_moe_stage2_reduce_kernel``), but finishes them in rounds a
consumer can follow while it runs:

* Rows form 8 owner ranges, each cut into 256-row tiles from its first row
  (only an owner's last tile can be partial). Every program walks the tiles
  in order, so tile ``c`` of every owner finishes before the programs move
  on to tile ``c + 1``'s rows.
* A fixed grid of ``8 * GROUPS`` programs owns (owner, row group) pairs: in
  round ``c`` program ``(q, g)`` sums and stores rows
  ``q * L + c * 256 + g * ROWS`` onward, ``ROWS`` of them, with
  write-through stores (peers read them over xGMI). When they have landed it
  adds 1 to ``counters[c]`` on owner ``q``'s symmetric heap. A program whose
  group holds no row of a partial tile adds nothing.
* Per call each rank therefore adds ``routed_publish_counts(rows)[c]`` to
  ``counters[c]`` of every owner; the consumer waits for 8 times that.

Nothing here waits on a consumer, and the counters are never reset; the
consumer tracks the running targets.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator, NamedTuple

import torch
from tokenspeed_kernel_amd._extern import extern_compile_options, wait_vmem
from tokenspeed_kernel_amd._triton import gl, gluon, triton

# Rows of one owner tile; the consumer pulls whole tiles.
ROUTED_PUBLISH_TILE_ROWS = 256
# Rows a program sums per round (one row per wave), and owner groups per tile.
_GROUP_ROWS = 8
_GROUPS = ROUTED_PUBLISH_TILE_ROWS // _GROUP_ROWS
_NUM_WARPS = _GROUP_ROWS
_OWNERS = 8


class RoutedRowsPublish(NamedTuple):
    """Where finished routed row tiles are published.

    ``counters`` is this rank's copy of the symmetric int32 ``[8]`` tile
    counters, ``heap_bases`` the 8 ranks' symmetric heap base addresses and
    ``rank`` this rank's index into them.
    """

    counters: torch.Tensor
    heap_bases: tuple[int, ...]
    rank: int


def routed_publish_counts(rows: int) -> tuple[int, ...]:
    """Increments one rank adds to tile ``c`` of every owner per call of ``rows`` rows.

    One per row group holding a row of the tile: ``ceil(tile_rows / 8)``.
    """
    if rows <= 0 or rows % _OWNERS:
        raise ValueError(
            f"published routed rows must be a positive multiple of 8, got {rows}"
        )
    local_rows = rows // _OWNERS
    tiles = triton.cdiv(local_rows, ROUTED_PUBLISH_TILE_ROWS)
    return tuple(
        triton.cdiv(
            min(ROUTED_PUBLISH_TILE_ROWS, local_rows - tile * ROUTED_PUBLISH_TILE_ROWS),
            _GROUP_ROWS,
        )
        for tile in range(tiles)
    )


def _publish_launch_metadata(grid, kernel, args):
    """Report the reduction's traffic to Proton."""
    rows = args["LOCAL_ROWS"] * _OWNERS
    n, top_k = args["N"], args["TOP_K"]
    element = args["out_ptr"].element_size()
    return {"name": kernel.name, "bytes": rows * n * element * (top_k + 1)}


@gluon.jit(
    launch_metadata=_publish_launch_metadata,
    do_not_specialize=("LOCAL_ROWS",),
)
def gluon_mxfp4_moe_stage2_reduce_publish_rows_gfx950(
    partials_ptr,
    out_ptr,
    counters,
    heap_base_0,
    heap_base_1,
    heap_base_2,
    heap_base_3,
    heap_base_4,
    heap_base_5,
    heap_base_6,
    heap_base_7,
    stride_pt,
    stride_ps,
    stride_ot,
    # Follows the token count; runtime so every batch shape shares one binary.
    LOCAL_ROWS,
    N: gl.constexpr,
    TOP_K: gl.constexpr,
    RANK: gl.constexpr,
    TILE_ROWS: gl.constexpr,
    GROUPS: gl.constexpr,
    BLOCK_N: gl.constexpr,
):
    """Sum each row's ``TOP_K`` partial slots in slot order, in owner tile rounds.

    ``partials`` is ``[rows, TOP_K, N]`` BF16 and ``out`` ``[rows, N]``; the
    FP32 slot order and the single BF16 rounding match
    ``gluon_mxfp4_moe_stage2_reduce_kernel``.
    """
    GROUP_ROWS: gl.constexpr = gl.num_warps()
    gl.static_assert(TILE_ROWS == GROUPS * GROUP_ROWS)
    gl.static_assert(N % BLOCK_N == 0)
    # One row a wave, eight BF16 columns a lane.
    layout: gl.constexpr = gl.BlockedLayout([1, 8], [1, 64], [GROUP_ROWS, 1], [1, 0])
    pid = gl.program_id(0)
    owner = pid // GROUPS
    group = pid % GROUPS
    offs_m = gl.arange(0, GROUP_ROWS, layout=gl.SliceLayout(1, layout))
    offs_n = gl.arange(0, BLOCK_N, layout=gl.SliceLayout(0, layout))
    # The same rows and lanes over two adjacent column chunks.
    pair_layout: gl.constexpr = gl.BlockedLayout(
        [1, 2, 8], [1, 1, 64], [GROUP_ROWS, 1, 1], [2, 1, 0]
    )
    offs_m2 = gl.arange(
        0, GROUP_ROWS, layout=gl.SliceLayout(1, gl.SliceLayout(2, pair_layout))
    )
    offs_h2 = gl.arange(0, 2, layout=gl.SliceLayout(0, gl.SliceLayout(2, pair_layout)))
    offs_n2 = gl.arange(
        0, BLOCK_N, layout=gl.SliceLayout(0, gl.SliceLayout(1, pair_layout))
    )
    heaps = (
        heap_base_0,
        heap_base_1,
        heap_base_2,
        heap_base_3,
        heap_base_4,
        heap_base_5,
        heap_base_6,
        heap_base_7,
    )
    counter_offset = counters.to(gl.uint64) - heaps[RANK]
    owner_first = owner * LOCAL_ROWS
    tiles = gl.cdiv(LOCAL_ROWS, TILE_ROWS)
    for tile in range(tiles):
        first = tile * TILE_ROWS + group * GROUP_ROWS
        tile_end = gl.minimum((tile + 1) * TILE_ROWS, LOCAL_ROWS)
        if first < tile_end:
            row_mask = (first + offs_m < tile_end)[:, None]
            rows = owner_first + first + offs_m
            part = (
                partials_ptr + rows[:, None].to(gl.int64) * stride_pt + offs_n[None, :]
            )
            dst = out_ptr + rows[:, None].to(gl.int64) * stride_ot + offs_n[None, :]
            rows2 = owner_first + first + offs_m2
            row_mask2 = (first + offs_m2 < tile_end)[:, None, None]
            cols2 = offs_h2[None, :, None] * BLOCK_N + offs_n2[None, None, :]
            part2 = partials_ptr + rows2[:, None, None].to(gl.int64) * stride_pt + cols2
            dst2 = out_ptr + rows2[:, None, None].to(gl.int64) * stride_ot + cols2
            # Column chunks go two at a time, so a lane keeps 32 bytes of each
            # slot in flight; an odd last chunk goes alone.
            for pair in gl.static_range(N // (2 * BLOCK_N)):
                col = pair * 2 * BLOCK_N
                acc2 = gl.zeros([GROUP_ROWS, 2, BLOCK_N], gl.float32, pair_layout)
                for slot in gl.static_range(TOP_K):
                    acc2 += gl.load(
                        part2 + slot * stride_ps + col, mask=row_mask2, other=0.0
                    ).to(gl.float32)
                gl.store(
                    dst2 + col,
                    acc2.to(out_ptr.type.element_ty),
                    mask=row_mask2,
                    cache_modifier=".wt",
                )
            if N % (2 * BLOCK_N) != 0:
                col = N - BLOCK_N
                acc = gl.zeros([GROUP_ROWS, BLOCK_N], gl.float32, layout)
                for slot in gl.static_range(TOP_K):
                    acc += gl.load(
                        part + slot * stride_ps + col, mask=row_mask, other=0.0
                    ).to(gl.float32)
                gl.store(
                    dst + col,
                    acc.to(out_ptr.type.element_ty),
                    mask=row_mask,
                    cache_modifier=".wt",
                )
            # Every wave's write-through stores land before the tile counts.
            wait_vmem()
            gl.barrier()
            for peer in gl.static_range(8):
                if owner == peer:
                    gl.atomic_add(
                        (heaps[peer] + counter_offset).to(gl.pointer_type(gl.int32))
                        + tile,
                        1,
                        sem="relaxed",
                        scope="sys",
                    )


def launch_gluon_mxfp4_moe_stage2_reduce_publish_rows_gfx950(
    partials: torch.Tensor,
    out: torch.Tensor,
    publish: RoutedRowsPublish,
) -> None:
    """Sum ``partials`` over its top-k slots into ``out``, publishing row tiles.

    Args:
        partials: BF16 per-route rows ``[rows, top_k, N]`` with unit column
            stride (row ``token``, slot ``s``), as the package stage 2 writes.
        out: BF16 ``[rows, N]`` destination with unit column stride, the
            routed partial peers read (symmetric memory).
        publish: The tile counters and heaps (``RoutedRowsPublish``).
    """
    rows, top_k, n = partials.shape
    if (
        out.shape != (rows, n)
        or out.dtype != torch.bfloat16
        or partials.dtype != torch.bfloat16
        or out.stride(1) != 1
        or partials.stride(2) != 1
        or rows % _OWNERS
        or n % 256
    ):
        raise ValueError(
            "publishing reduction needs BF16 [rows, top_k, N] partials and a "
            "[rows, N] destination with unit columns, rows a multiple of 8 and "
            "N a multiple of 256"
        )
    counters = publish.counters
    if (
        len(publish.heap_bases) != _OWNERS
        or not 0 <= publish.rank < _OWNERS
        or counters.dtype != torch.int32
        or counters.numel() < len(routed_publish_counts(rows))
    ):
        raise ValueError("publishing reduction needs 8 heaps and int32 tile counters")
    gluon_mxfp4_moe_stage2_reduce_publish_rows_gfx950[(_OWNERS * _GROUPS,)](
        partials,
        out,
        counters,
        *publish.heap_bases,
        partials.stride(0),
        partials.stride(1),
        out.stride(0),
        rows // _OWNERS,
        N=n,
        TOP_K=top_k,
        RANK=publish.rank,
        TILE_ROWS=ROUTED_PUBLISH_TILE_ROWS,
        GROUPS=_GROUPS,
        BLOCK_N=512,
        num_warps=_NUM_WARPS,
        **extern_compile_options(),
    )


# A publish target the next package prefill's top-k reduction takes; see
# ``publishing_package_prefill_rows``.
_PUBLISH_NEXT: list[RoutedRowsPublish] = []


@contextmanager
def publishing_package_prefill_rows(publish: RoutedRowsPublish) -> Iterator[None]:
    """Make the next package prefill inside the block publish its finished rows.

    That prefill runs its down GEMM in reduce mode whatever its row count and
    reduces through ``gluon_mxfp4_moe_stage2_reduce_publish_rows_gfx950``
    into its ``out``; leaving the block clears an unused target.
    """
    _PUBLISH_NEXT.append(publish)
    try:
        yield
    finally:
        _PUBLISH_NEXT.clear()


def take_package_prefill_publish() -> RoutedRowsPublish | None:
    """The publish target for this package prefill, consumed by the call."""
    return _PUBLISH_NEXT.pop() if _PUBLISH_NEXT else None


@contextmanager
def withheld_package_prefill_publish() -> Iterator[None]:
    """Hide the pending publish target from the package prefills inside the block.

    For the extra prefills a call runs before its own (kernel warmup), so the
    target stays for the call that finalizes the caller's rows.
    """
    held = take_package_prefill_publish()
    try:
        yield
    finally:
        if held is not None:
            _PUBLISH_NEXT.append(held)


__all__ = [
    "ROUTED_PUBLISH_TILE_ROWS",
    "RoutedRowsPublish",
    "launch_gluon_mxfp4_moe_stage2_reduce_publish_rows_gfx950",
    "publishing_package_prefill_rows",
    "routed_publish_counts",
    "take_package_prefill_publish",
    "withheld_package_prefill_publish",
]
