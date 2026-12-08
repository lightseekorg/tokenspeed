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

"""Gather packed MXFP8 table rows that are row-sharded over an Iris heap.

Every rank holds the same-sized shard of a table at one heap offset: rank r
owns global rows [r * rows_per_rank, (r + 1) * rows_per_rank). A lookup reads
its row from the owner's heap directly (a peer load over the node fabric), so
no collective runs. Each packed row is D E4M3 codes then D / 32 UE8M0 scale
bytes, canonicalized in place after loading, so valid rows copy their bytes;
ids outside [0, rows) give zero codes and the canonical floor exponent.
"""

import torch
from tokenspeed_kernel._triton import gl, gluon, tl, triton
from tokenspeed_kernel.ops.communication._iris import (
    HEAP_HEADROOM_BYTES,
    allocation_bytes,
    iris,
)

# The canonical UE8M0 exponent of an all-zero group (1e-4 amax floor), in
# every byte of a scale word.
_FLOOR_WORD = 0x6969696969696969
_NUM_WARPS = 4


@gluon.jit(
    do_not_specialize=[
        "n_entries",
        "n_columns",
        "index_stride_token",
        "index_stride_column",
        "shard_offset",
        "rows_per_rank",
        "n_rows",
    ],
    do_not_specialize_on_alignment=["ids_ptr"],
)
def _iris_mxfp8_row_gather_kernel(
    bases_ptr,
    ids_ptr,
    codes_ptr,
    scales_ptr,
    n_entries,
    n_columns,
    index_stride_token,
    index_stride_column,
    shard_offset,
    rows_per_rank,
    n_rows,
    CODE_WORDS: gl.constexpr,
    SCALE_WORDS: gl.constexpr,
    FLOOR_WORD: gl.constexpr,
    NUM_WARPS: gl.constexpr,
):
    # One packed row is CODE_WORDS code words then SCALE_WORDS scale words,
    # 8 bytes each. A warp moves 4 rows; a program 4 * NUM_WARPS rows.
    layout: gl.constexpr = gl.BlockedLayout(
        [1, CODE_WORDS // 16], [4, 16], [NUM_WARPS, 1], [1, 0]
    )
    BLOCK_ROWS: gl.constexpr = 4 * NUM_WARPS
    pid = gl.program_id(0).to(gl.int64)

    entry = pid * BLOCK_ROWS + gl.arange(
        0, BLOCK_ROWS, layout=gl.SliceLayout(1, layout)
    )
    live = entry < n_entries
    token = entry // n_columns
    column = entry % n_columns
    idx = gl.load(
        ids_ptr + token * index_stride_token + column * index_stride_column,
        mask=live,
        other=-1,
    ).to(gl.int64)
    valid = live & (idx >= 0) & (idx < n_rows)
    owner = gl.where(valid, idx // rows_per_rank, 0)
    local = gl.where(valid, idx - owner * rows_per_rank, 0)
    base = gl.load(bases_ptr + owner, mask=valid, other=0)
    row_address = base + shard_offset + local * ((CODE_WORDS + SCALE_WORDS) * 8)
    rows = tl.cast(row_address, gl.pointer_type(gl.uint64))

    # Scale words share the code layout; its column tile is wider, so
    # threads holding the same scale word load and store the same value.
    for part in gl.static_range(2):
        if part == 0:
            words = gl.arange(0, CODE_WORDS, layout=gl.SliceLayout(0, layout))
            source = rows[:, None] + words[None, :]
            other = 0
            out = (
                tl.cast(codes_ptr, gl.pointer_type(gl.uint64))
                + entry[:, None] * CODE_WORDS
            )
        else:
            words = gl.arange(0, SCALE_WORDS, layout=gl.SliceLayout(0, layout))
            source = rows[:, None] + CODE_WORDS + words[None, :]
            other = FLOOR_WORD
            out = (
                tl.cast(scales_ptr, gl.pointer_type(gl.uint64))
                + entry[:, None] * SCALE_WORDS
            )
        values = gl.load(
            source, mask=valid[:, None] & (words[None, :] >= 0), other=other
        )
        gl.store(
            out + words[None, :], values, mask=live[:, None] & (words[None, :] >= 0)
        )


def iris_mxfp8_row_gather(
    bases: torch.Tensor,
    shard_offset: int,
    rows_per_rank: int,
    n_rows: int,
    dim: int,
    indices: torch.Tensor,
    codes: torch.Tensor | None,
    scales: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gather canonical packed MXFP8 rows of a table sharded over Iris heaps.

    Args:
        bases: CUDA int64 ``[world]`` heap base of every rank, as mapped here.
        shard_offset: Byte offset of every rank's shard in its heap.
        rows_per_rank: Rows in one shard; rank r owns rows from r * rows_per_rank.
        n_rows: Global rows; other ids give zero rows.
        dim: Codes per row, a multiple of 256. A packed row is dim + dim / 32
            bytes: codes then canonical UE8M0 scales.
        indices: CUDA int32/int64 ``[tokens, columns]`` row ids, any strides.
        codes: Contiguous E4M3 ``[tokens, columns * dim]`` output, or None.
        scales: Contiguous uint8 ``[tokens, columns * dim / 32]`` output, or
            None. Pass both outputs or neither.

    Returns:
        ``(codes, scales)``.
    """
    if dim % 256:
        raise ValueError("Iris MXFP8 row gather needs rows of whole 256-code blocks")
    if indices.ndim != 2 or indices.dtype not in (torch.int32, torch.int64):
        raise TypeError("Iris MXFP8 row gather takes int32/int64 [tokens, columns] ids")
    tokens, columns = indices.shape
    if (codes is None) != (scales is None):
        raise ValueError("Pass both MXFP8 row gather outputs or neither")
    if codes is None:
        codes = torch.empty(
            tokens, columns * dim, dtype=torch.float8_e4m3fn, device=indices.device
        )
        scales = torch.empty(
            tokens, columns * dim // 32, dtype=torch.uint8, device=indices.device
        )
    entries = tokens * columns
    if entries == 0:
        return codes, scales
    block_rows = 4 * _NUM_WARPS
    _iris_mxfp8_row_gather_kernel[(triton.cdiv(entries, block_rows),)](
        bases,
        indices,
        codes,
        scales,
        entries,
        columns,
        indices.stride(0),
        indices.stride(1),
        shard_offset,
        rows_per_rank,
        n_rows,
        CODE_WORDS=dim // 8,
        SCALE_WORDS=dim // 256,
        FLOOR_WORD=_FLOOR_WORD,
        NUM_WARPS=_NUM_WARPS,
        num_warps=_NUM_WARPS,
    )
    return codes, scales


def create_row_shards(
    shapes: list[tuple[int, int]], device: torch.device
) -> tuple[object, list[torch.Tensor], torch.Tensor, list[int]]:
    """Allocate uint8 row shards in a dedicated Iris heap; every world rank calls it.

    The heap is a second Iris context sized for exactly these shards, so the
    shared communication heap keeps its own sizing.

    Args:
        shapes: ``(rows_per_rank, width)`` of each table's shard.
        device: This rank's CUDA device.

    Returns:
        ``(context, shards, bases, offsets)``: the context that owns the heap
        (keep it alive), each zeroed ``[rows_per_rank, width]`` local shard,
        the CUDA int64 heap base of every world rank as mapped here, and each
        shard's byte offset, the same in every rank's heap.
    """
    index = torch.cuda.current_device() if device.index is None else device.index
    size = sum(allocation_bytes(shape, torch.uint8) for shape in shapes)
    context = iris.iris(heap_size=size + HEAP_HEADROOM_BYTES, device=index)
    shards = [context.zeros(shape, dtype=torch.uint8) for shape in shapes]
    bases = context.get_heap_bases().to(device=f"cuda:{index}", dtype=torch.int64)
    local = int(bases[context.cur_rank])
    offsets = [shard.data_ptr() - local for shard in shards]
    return context, shards, bases.contiguous(), offsets
