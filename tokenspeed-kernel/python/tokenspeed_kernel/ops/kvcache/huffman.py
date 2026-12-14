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

"""Host KV codebook preparation and device operations."""

import numpy as np
import torch
from tokenspeed_kernel.selection import select_kernel
from tokenspeed_kernel.signature import dense_tensor_format, format_signature

STREAM_BYTES = 512


def validate_huffman_slot(
    *, layers: int, tokens: int, channels: int, slot_bytes: int
) -> None:
    """Validate a Host slot against the stream directory and minimum payload.

    Each K and V field holds up to 512 bytes per stream. Even a one-bit
    codebook needs a whole number of 32-bit words per nonempty stream.
    """
    if min(layers, tokens, channels, slot_bytes) <= 0 or slot_bytes % 4:
        raise ValueError("expected positive dimensions and a word-aligned slot")
    field_bytes = tokens * channels
    width = (field_bytes + STREAM_BYTES - 1) // STREAM_BYTES
    streams = 2 * layers * width
    if streams > 65535 or slot_bytes < 4 * (1 + streams):
        raise ValueError("stream directory must fit in one scan and in each slot")
    short, extra = divmod(field_bytes, width)
    words = (width - extra) * ((short + 31) // 32) + extra * ((short + 32) // 32)
    if slot_bytes < 4 * (1 + streams + 2 * layers * words):
        raise ValueError("packing leaves too little room even for one-bit codes")


def huffman_lookups(
    codes: np.ndarray, lengths: np.ndarray
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build CPU int32 encode and decode tables from right-aligned prefix codes.

    Both inputs have shape [groups, 256]. Bit widths must be in [1, 11].
    Copy the returned tables into persistent storage once per codebook.
    """
    if (
        codes.ndim != 2
        or codes.shape[1] != 256
        or lengths.shape != codes.shape
        or not 1 <= len(codes) <= 256
        or codes.dtype != np.uint16
        or lengths.dtype != np.uint8
        or lengths.min() < 1
        or lengths.max() > 11
    ):
        raise ValueError("invalid Huffman codebook")
    widths = lengths.astype(np.int32)
    starts = codes.astype(np.int32) << (11 - widths)
    spans = 1 << (11 - widths)
    lut = np.empty((len(codes), 2048), dtype=np.int32)
    for row in range(len(codes)):
        symbols = starts[row].argsort()
        sizes = spans[row, symbols]
        ends = np.cumsum(sizes)
        if ends[-1] != 2048 or not np.array_equal(ends - sizes, starts[row, symbols]):
            raise ValueError("overlapping or incomplete prefix codes")
        lut[row] = np.repeat(symbols | (widths[row, symbols] << 8), sizes)
    return torch.from_numpy((widths << 16) | codes), torch.from_numpy(lut)


def _select(mode: str, pages: torch.Tensor):
    from tokenspeed_kernel.ops.kvcache._triton import huffman  # noqa: F401

    return select_kernel(
        "kvcache", mode, format_signature(pages=dense_tensor_format(pages.dtype))
    )


def kv_byte_histogram(pages: torch.Tensor, counts: torch.Tensor) -> None:
    """Add [page, 2, layer, token, channel] bytes to int64 counts [2, layer, channel, 256]."""
    _select("kv_byte_histogram", pages)(pages, counts)


def huffman_encode(
    pages: torch.Tensor,
    groups: torch.Tensor,
    enc: torch.Tensor,
    slots: torch.Tensor,
    tails: torch.Tensor,
) -> None:
    """Encode byte pages to int32 slots and reserved uint8 tails on the current stream.

    Each uint8 input page has shape [2, layers, tokens, channels]. Groups must
    contain valid encoding table row IDs for [2, layers, channels]. Each slot
    needs room for the directory and each tail must hold any remaining raw
    bytes. Use disjoint buffers. A zero first word marks a raw page.
    """
    _select("huffman_encode", pages)(pages, groups, enc, slots, tails)


def huffman_decode(
    pages: torch.Tensor,
    groups: torch.Tensor,
    lut: torch.Tensor,
    slots: torch.Tensor,
    tails: torch.Tensor,
    *,
    first_layer: int,
    layer_count: int,
) -> None:
    """Restore [first_layer, first_layer + layer_count) in each byte page.

    Supply trusted slots and tails with the writer's groups and matching decode
    lookup table. Other layers of the destination remain untouched.
    """
    _select("huffman_decode", pages)(
        pages,
        groups,
        lut,
        slots,
        tails,
        first_layer=first_layer,
        layer_count=layer_count,
    )


def huffman_fields(
    pages: torch.Tensor,
    arena: torch.Tensor,
    fields: torch.Tensor,
    pairs: torch.Tensor,
    *,
    first_layer: int,
    layer_count: int,
    gather: bool,
) -> None:
    """Gather from an arena or scatter packed pages to selected K/V layers.

    Supply trusted int64 [2, layers, 2] byte offsets and strides and one
    [device ID, Host ID] pair per block. Each block contains the same number
    of consecutive pages. The arena and scratch must be disjoint.
    """
    from tokenspeed_kernel.ops.kvcache._triton import huffman_transfer  # noqa: F401

    _select("huffman_fields", pages)(
        pages,
        arena,
        fields,
        pairs,
        first_layer=first_layer,
        layer_count=layer_count,
        gather=gather,
    )


def huffman_host(
    pages: torch.Tensor,
    pairs: torch.Tensor,
    tail_ids: torch.Tensor,
    slots: torch.Tensor,
    tails: torch.Tensor,
    host_slots: torch.Tensor,
    host_tails: torch.Tensor,
    *,
    write: bool,
    first_layer: int,
    layer_count: int,
) -> None:
    """Move used words and raw spills between GPU scratch and pinned Host rows.

    Use pages for geometry. Write all layers or read only the selected range.
    Host slots are [parent, block, page, word] and tails are [tail, byte].
    Use trusted one-based Host block IDs in pairs[:, 1] and a zero-based
    tail ID per raw page. Writes require distinct destinations. Keep both
    pools and the ID tables alive until the stream completes.
    """
    from tokenspeed_kernel.ops.kvcache._triton import huffman_transfer  # noqa: F401

    _select("huffman_host", pages)(
        pages,
        pairs,
        tail_ids,
        slots,
        tails,
        host_slots,
        host_tails,
        write=write,
        first_layer=first_layer,
        layer_count=layer_count,
    )
