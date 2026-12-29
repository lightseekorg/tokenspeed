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

"""Parallel Huffman coding for packed byte pages. See the KV cache README."""

from typing import NamedTuple

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.kvcache.huffman import STREAM_BYTES as _STREAM_BYTES
from tokenspeed_kernel.platform import CapabilityRequirement
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures

_CAPABILITY = CapabilityRequirement(vendors=frozenset({"nvidia", "amd"}))
_SIGNATURES = format_signatures(("pages",), "dense", {torch.uint8})
_LANES = 128


@triton.jit(do_not_specialize=["stride"])
def _histogram(
    pages,
    counts,
    stride,
    TOKENS: tl.constexpr,
    CHANNELS: tl.constexpr,
    SIZE: tl.constexpr,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    page = (pid // tl.cdiv(SIZE, TILE)).to(tl.int64)
    i = (pid % tl.cdiv(SIZE, TILE)) * TILE + tl.arange(0, TILE)
    symbol = tl.load(pages + page * stride + i, i < SIZE, 0).to(tl.int32)
    channel = (i // (TOKENS * CHANNELS)) * CHANNELS + i % CHANNELS
    tl.atomic_add(
        counts + channel.to(tl.int64) * 256 + symbol, 1, mask=i < SIZE, sem="relaxed"
    )


@triton.jit
def _lookup(
    pages,
    groups,
    enc,
    i,
    valid,
    CHANNELS: tl.constexpr,
):
    g = tl.load(groups + i % CHANNELS, valid, 0).to(tl.int32)
    x = tl.load(pages + i, valid, 0).to(tl.int32)
    return tl.load(enc + g * 256 + x, valid, 0)


@triton.jit(do_not_specialize=["stride"])
def _measure(
    pages,
    groups,
    enc,
    slots,
    stride,
    FIELD_BYTES: tl.constexpr,
    CHANNELS: tl.constexpr,
    WIDTH: tl.constexpr,
    WORDS: tl.constexpr,
    STEPS: tl.constexpr,
    TILE: tl.constexpr,
):
    pid = tl.program_id(0)
    page = (pid // tl.cdiv(WIDTH, TILE)).to(tl.int64)
    field = tl.program_id(1)
    lane = (pid % tl.cdiv(WIDTH, TILE)) * TILE + tl.arange(0, TILE)
    i = tl.arange(0, STEPS)[:, None] * WIDTH + lane[None, :]
    valid = (i < FIELD_BYTES) & (lane[None, :] < WIDTH)
    packed = _lookup(
        pages + page * stride + field * FIELD_BYTES,
        groups + field * CHANNELS,
        enc,
        i,
        valid,
        CHANNELS,
    )
    bits = tl.sum(packed >> 16, axis=0)
    tl.store(
        slots + page * WORDS + 1 + field * WIDTH + lane, (bits + 31) // 32, lane < WIDTH
    )


@triton.jit
def _plan(slots, STREAMS: tl.constexpr, WORDS: tl.constexpr, TILE: tl.constexpr):
    base = slots + tl.program_id(0).to(tl.int64) * WORDS
    lane = tl.arange(0, TILE)
    sizes = tl.load(base + 1 + lane, lane < STREAMS, 0)
    total = tl.sum(sizes, axis=0) + 1 + STREAMS
    starts = tl.cumsum(sizes, axis=0) - sizes + 1 + STREAMS
    # The directory doubles as scratch until all sizes have been read.
    tl.debug_barrier()
    tl.store(base + 1 + lane, starts, lane < STREAMS)
    tl.store(base, tl.where(total <= WORDS, total, 0))


@triton.jit
def _raw(
    page,
    slot,
    tail,
    tile,
    field,
    FIELD_BYTES: tl.constexpr,
    WORDS: tl.constexpr,
    TILES: tl.constexpr,
    ENCODE: tl.constexpr,
):
    # Word zero is the raw marker. Remaining slot bytes precede the tail.
    split: tl.constexpr = (WORDS - 1) * 4
    head = (slot + 1).to(tl.pointer_type(tl.uint8))
    for j in range(0, FIELD_BYTES, 1024 * TILES):
        offset = tile * 1024 + j + tl.arange(0, 1024)
        i = field * FIELD_BYTES + offset
        first = (i < split) & (offset < FIELD_BYTES)
        last = (i >= split) & (offset < FIELD_BYTES)
        if ENCODE:
            x = tl.load(page + i, offset < FIELD_BYTES, 0)
            tl.store(head + i, x, first)
            tl.store(tail + (i - split), x, last)
        else:
            a = tl.load(head + i, first, 0)
            b = tl.load(tail + (i - split), last, 0)
            tl.store(page + i, tl.where(first, a, b), offset < FIELD_BYTES)


@triton.jit(do_not_specialize=["stride", "first_layer"])
def _transfer(
    pages,
    groups,
    table,
    slots,
    tails,
    stride,
    first_layer,
    LAYERS: tl.constexpr,
    FIELD_BYTES: tl.constexpr,
    CHANNELS: tl.constexpr,
    WIDTH: tl.constexpr,
    WORDS: tl.constexpr,
    TAIL: tl.constexpr,
    LANES: tl.constexpr,
    ENCODE: tl.constexpr,
):
    tiles: tl.constexpr = tl.cdiv(WIDTH, LANES)
    pid = tl.program_id(0)
    page_id = (pid // tiles).to(tl.int64)
    tile = pid % tiles
    # A field is one layer of either keys or values. Decode only the
    # requested layer range, even for a page stored as raw bytes.
    count = tl.num_programs(1) // 2
    field = (
        (tl.program_id(1) // count) * LAYERS + first_layer + tl.program_id(1) % count
    )
    page = pages + page_id * stride
    slot = slots + page_id * WORDS
    end = tl.load(slot)
    if end == 0:
        _raw(
            page,
            slot,
            tails + page_id * TAIL,
            tile,
            field,
            FIELD_BYTES,
            WORDS,
            tiles,
            ENCODE,
        )
        return
    page = page + field * FIELD_BYTES
    groups = groups + field * CHANNELS
    lane = tile * LANES + tl.arange(0, LANES)
    stream = field * WIDTH + lane
    cursor = tl.load(slot + stream + 1, lane < WIDTH, 0)
    if not ENCODE:
        limit = tl.load(
            slot + stream + 2, (lane < WIDTH) & (stream + 1 < 2 * LAYERS * WIDTH), end
        )
    buf = tl.full((LANES,), 0, tl.uint64)
    bits = tl.full((LANES,), 0, tl.int32)
    for step in tl.range(0, tl.cdiv(FIELD_BYTES, WIDTH), 2, loop_unroll_factor=4):
        i = step * WIDTH + lane
        valid = (lane < WIDTH) & (i < FIELD_BYTES)
        if ENCODE:
            packed = _lookup(page, groups, table, i, valid, CHANNELS)
            # A pair adds at most 22 bits to at most 31 pending bits, so
            # one flush suffices. The masked lookup adds zero for an odd tail.
            j = i + WIDTH
            second = _lookup(
                page, groups, table, j, (lane < WIDTH) & (j < FIELD_BYTES), CHANNELS
            )
            shift = second >> 16
            width = (packed >> 16) + shift
            code = ((packed & 65535) << shift) | (second & 65535)
            buf = (buf << width.to(tl.uint64)) | code.to(tl.uint64)
            bits += width
            flush = bits >= 32
            word = buf >> tl.maximum(bits - 32, 0).to(tl.uint64)
            tl.store(slot + cursor, word.to(tl.int32), flush & valid)
            cursor += flush.to(tl.int32)
            bits -= flush.to(tl.int32) * 32
        else:
            # Two lookups need at most 22 bits. A refill leaves at most
            # 53 bits in the accumulator. Pad the final lookup with zeros.
            refill = bits < 22
            word = tl.load(slot + cursor, valid & refill & (cursor < limit), 0)
            buf = tl.where(refill, (buf << 32) | word.to(tl.uint32).to(tl.uint64), buf)
            cursor += refill.to(tl.int32)
            bits += refill.to(tl.int32) * 32
            for delta in tl.static_range(2):
                pos = i + delta * WIDTH
                active = (lane < WIDTH) & (pos < FIELD_BYTES)
                prefix = ((buf >> (bits - 11).to(tl.uint64)) & 2047).to(tl.int32)
                g = tl.load(groups + pos % CHANNELS, active, 0).to(tl.int32)
                decoded = tl.load(table + g * 2048 + prefix, active, 0)
                tl.store(page + pos, decoded & 255, active)
                bits -= decoded >> 8
    if ENCODE:
        word = buf << (32 - bits).to(tl.uint64)
        tl.store(slot + cursor, word.to(tl.int32), (lane < WIDTH) & (bits > 0))


def _check(tensor, dtype, shape, device):
    if (
        tensor.device != device
        or tensor.dtype != dtype
        or tensor.shape != shape
        or not tensor.is_contiguous()
    ):
        raise ValueError(f"expected contiguous {dtype} {shape} on {device}")


class _PageLayout(NamedTuple):
    count: int
    layers: int
    tokens: int
    channels: int
    page_bytes: int


def _layout(pages: torch.Tensor) -> _PageLayout:
    if (
        pages.ndim != 5
        or pages.dtype != torch.uint8
        or pages.shape[1] != 2
        or pages.device.type != "cuda"
    ):
        raise ValueError("expected GPU uint8 pages [page, 2, layer, token, channel]")
    n, _, layers, tokens, channels = pages.shape
    size = 2 * layers * tokens * channels
    if (
        size == 0
        or size > (1 << 31) - 1024
        or (n and not pages[0].is_contiguous())
        or (n > 1 and pages.stride(0) < size)
    ):
        raise ValueError("invalid page layout or in-page index range")
    return _PageLayout(n, layers, tokens, channels, size)


@register_kernel(
    "kvcache",
    "kv_byte_histogram",
    name="triton_kv_byte_histogram",
    solution="triton",
    signatures=_SIGNATURES,
    capability=_CAPABILITY,
    priority=Priority.PORTABLE,
)
def triton_kv_byte_histogram(pages, counts):
    """Accumulate selected byte pages into caller-owned int64 channel counts."""
    layout = _layout(pages)
    _check(counts, torch.int64, (2, layout.layers, layout.channels, 256), pages.device)
    if layout.count:
        _histogram[(layout.count * triton.cdiv(layout.page_bytes, 1024),)](
            pages,
            counts,
            pages.stride(0),
            layout.tokens,
            layout.channels,
            layout.page_bytes,
            1024,
        )


def _run(pages, groups, table, slots, tails, *, encode, first_layer, layer_count):
    layout = _layout(pages)
    if encode:
        layer_count = layout.layers
    if first_layer < 0 or layer_count <= 0 or first_layer + layer_count > layout.layers:
        raise ValueError("invalid layer range")
    device = pages.device
    _check(groups, torch.uint8, (2, layout.layers, layout.channels), device)
    if table.ndim != 2 or not 1 <= table.shape[0] <= 256:
        raise ValueError("expected 1 to 256 Huffman groups")
    _check(table, torch.int32, (table.shape[0], 256 if encode else 2048), device)
    field_bytes = layout.tokens * layout.channels
    width = triton.cdiv(field_bytes, _STREAM_BYTES)
    streams = 2 * layout.layers * width
    if slots.ndim != 2 or slots.shape[1] < 1 + streams or streams > 65535:
        raise ValueError("stream directory must fit in one scan and in each slot")
    words = slots.shape[1]
    _check(slots, torch.int32, (layout.count, words), device)
    tail = max(0, layout.page_bytes - 4 * (words - 1))
    _check(tails, torch.uint8, (layout.count, tail), device)
    if not layout.count:
        return
    if encode:
        # Group 32 adjacent byte streams for coalesced reads on wide fields.
        # Keep the smaller reduction for narrow fields with few active lanes.
        tile = 32 if width >= 32 else 8
        _measure[(layout.count * triton.cdiv(width, tile), 2 * layout.layers)](
            pages,
            groups,
            table,
            slots,
            pages.stride(0),
            field_bytes,
            layout.channels,
            width,
            words,
            _STREAM_BYTES,
            tile,
            num_warps=8 if tile == 32 else 4,
        )
        _plan[(layout.count,)](slots, streams, words, triton.next_power_of_2(streams))
    lanes = min(_LANES, triton.next_power_of_2(width))
    _transfer[(layout.count * triton.cdiv(width, lanes), 2 * layer_count)](
        pages,
        groups,
        table,
        slots,
        tails,
        pages.stride(0),
        first_layer,
        layout.layers,
        field_bytes,
        layout.channels,
        width,
        words,
        tail,
        lanes,
        encode,
        num_warps=max(1, lanes // 32),
    )


@register_kernel(
    "kvcache",
    "huffman_encode",
    name="triton_huffman_encode",
    solution="triton",
    signatures=_SIGNATURES,
    capability=_CAPABILITY,
    priority=Priority.PORTABLE,
)
def triton_huffman_encode(pages, groups, enc, slots, tails):
    """Encode all pages into disjoint caller-provided slots and raw tails."""
    _run(
        pages,
        groups,
        enc,
        slots,
        tails,
        encode=True,
        first_layer=0,
        layer_count=None,
    )


@register_kernel(
    "kvcache",
    "huffman_decode",
    name="triton_huffman_decode",
    solution="triton",
    signatures=_SIGNATURES,
    capability=_CAPABILITY,
    priority=Priority.PORTABLE,
)
def triton_huffman_decode(
    pages, groups, lut, slots, tails, *, first_layer, layer_count
):
    """Restore a batch using the same immutable channel assignments as the writer."""
    _run(
        pages,
        groups,
        lut,
        slots,
        tails,
        encode=False,
        first_layer=first_layer,
        layer_count=layer_count,
    )
