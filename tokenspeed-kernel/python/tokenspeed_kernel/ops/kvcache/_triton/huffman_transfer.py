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

"""Copy bounded batches between an LCM arena, codec scratch and mapped Host storage."""

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.kvcache._triton.huffman import (
    _CAPABILITY,
    _SIGNATURES,
    _STREAM_BYTES,
    _check,
    _layout,
)
from tokenspeed_kernel.platform import current_platform
from tokenspeed_kernel.registry import Priority, register_kernel


@triton.jit(do_not_specialize=["first_layer"])
def _fields(
    arena,
    fields,
    pairs,
    pages,
    first_layer,
    LAYERS: tl.constexpr,
    PARTS: tl.constexpr,
    FIELD: tl.constexpr,
    GATHER: tl.constexpr,
    TILE: tl.constexpr,
):
    page = (tl.program_id(0) // tl.cdiv(FIELD, TILE)).to(tl.int64)
    offset = (tl.program_id(0) % tl.cdiv(FIELD, TILE)) * TILE + tl.arange(0, TILE)
    count = tl.num_programs(1) // 2
    field = (
        (tl.program_id(1) // count) * LAYERS + first_layer + tl.program_id(1) % count
    )
    block = tl.load(pairs + (page // PARTS) * 2)
    base = tl.load(fields + field * 2) + block * tl.load(fields + field * 2 + 1)
    mapped = arena + base + (page % PARTS) * FIELD + offset
    packed = pages + (page * 2 * LAYERS + field) * FIELD + offset
    if GATHER:
        tl.store(packed, tl.load(mapped, offset < FIELD, 0), offset < FIELD)
    else:
        tl.store(mapped, tl.load(packed, offset < FIELD, 0), offset < FIELD)


@register_kernel(
    "kvcache",
    "huffman_fields",
    name="triton_huffman_fields",
    solution="triton",
    signatures=_SIGNATURES,
    capability=_CAPABILITY,
    priority=Priority.PORTABLE,
)
def triton_huffman_fields(
    pages, arena, fields, pairs, *, first_layer, layer_count, gather
):
    layout = _layout(pages)
    if (
        not pages.is_contiguous()
        or not 0 <= first_layer < first_layer + layer_count <= layout.layers
    ):
        raise ValueError("invalid packed pages or layer range")
    _check(arena, torch.uint8, (arena.numel(),), pages.device)
    _check(fields, torch.int64, (2, layout.layers, 2), pages.device)
    _check(pairs, torch.int64, (len(pairs), 2), pages.device)
    if not layout.count or not len(pairs) or layout.count % len(pairs):
        raise ValueError("expected whole cache blocks")
    size = layout.tokens * layout.channels
    # Share each pair and field lookup across a wider tile on large rows.
    tile = 8192 if size >= 8192 else 1024
    _fields[(layout.count * triton.cdiv(size, tile), 2 * layer_count)](
        arena,
        fields,
        pairs,
        pages,
        first_layer,
        layout.layers,
        layout.count // len(pairs),
        size,
        gather,
        tile,
    )


@triton.jit
def _slot(
    pairs,
    host_slots,
    page,
    parent_stride,
    PACK: tl.constexpr,
    PARTS: tl.constexpr,
    WORDS: tl.constexpr,
):
    block = tl.load(pairs + (page // PARTS) * 2 + 1) - 1
    parent = host_slots.to(tl.pointer_type(tl.int32)) + (block // PACK) * parent_stride
    return parent + ((block % PACK) * PARTS + page % PARTS) * WORDS


@triton.jit(
    do_not_specialize=["parent_stride", "tail_stride"],
    do_not_specialize_on_alignment=["tail_ids"],
)
def _store(
    pairs,
    tail_ids,
    slots,
    tails,
    host_slots,
    host_tails,
    parent_stride,
    tail_stride,
    PACK: tl.constexpr,
    PARTS: tl.constexpr,
    WORDS: tl.constexpr,
    TAIL: tl.constexpr,
    TILE: tl.constexpr,
):
    tiles: tl.constexpr = tl.cdiv(WORDS * 4, TILE)
    # A raw page shares each program between the slot and its tail.
    # The tail can be longer than the slot.
    span: tl.constexpr = tl.cdiv(max(WORDS * 4, TAIL), TILE)
    page = (tl.program_id(0) // span).to(tl.int64)
    tile = tl.program_id(0) % span
    slot = slots + page * WORDS
    used = tl.load(slot)
    if tile < tiles:
        head = _slot(pairs, host_slots, page, parent_stride, PACK, PARTS, WORDS)
        i = tile * (TILE // 4) + tl.arange(0, TILE // 4)
        mask = i < tl.where(used == 0, WORDS, used)
        tl.store(head + i, tl.load(slot + i, mask, 0), mask)
    if (used == 0) & (tile < tl.cdiv(TAIL, TILE)):
        tail_id = tl.load(tail_ids + page).to(tl.int64)
        i = tile * TILE + tl.arange(0, TILE)
        remote = host_tails.to(tl.pointer_type(tl.uint8)) + tail_id * tail_stride + i
        tl.store(remote, tl.load(tails + page * TAIL + i, i < TAIL, 0), i < TAIL)


@triton.jit(
    do_not_specialize=[
        "parent_stride",
        "tail_stride",
        "first_layer",
        "layer_count",
        "span",
    ],
    do_not_specialize_on_alignment=["tail_ids"],
)
def _load(
    pairs,
    tail_ids,
    slots,
    tails,
    host_slots,
    host_tails,
    parent_stride,
    tail_stride,
    PACK: tl.constexpr,
    PARTS: tl.constexpr,
    WORDS: tl.constexpr,
    TAIL: tl.constexpr,
    first_layer,
    layer_count,
    span,
    FIELD: tl.constexpr,
    LAYERS: tl.constexpr,
    WIDTH: tl.constexpr,
    TILE: tl.constexpr,
):
    page = (tl.program_id(0) // span).to(tl.int64)
    tile = tl.program_id(0) % span
    kind = tl.program_id(1)
    field = kind * LAYERS + first_layer
    head = _slot(pairs, host_slots, page, parent_stride, PACK, PARTS, WORDS)
    slot = slots + page * WORDS
    used = tl.load(head)
    if (tile == 0) & (kind == 0):
        tl.store(slot, used)
    if used == 0:
        split: tl.constexpr = (WORDS - 1) * 4
        i = tile * TILE + tl.arange(0, TILE)
        offset = field * FIELD + i
        valid = i < layer_count * FIELD
        left = valid & (offset < split)
        right = valid & (offset >= split)
        src = (head + 1).to(tl.pointer_type(tl.uint8))
        dst = (slot + 1).to(tl.pointer_type(tl.uint8))
        tl.store(dst + offset, tl.load(src + offset, left, 0), left)
        tail_id = tl.load(tail_ids + page).to(tl.int64)
        remote = host_tails.to(tl.pointer_type(tl.uint8)) + tail_id * tail_stride
        tl.store(
            tails + page * TAIL + offset - split,
            tl.load(remote + offset - split, right, 0),
            right,
        )
    else:
        # Preserve slot-relative offsets. The last stream also needs the
        # next field's start, or the slot length for the last V field.
        lo = field * WIDTH + 1
        hi = (field + layer_count) * WIDTH + 1
        if tile == 0:
            # With all layers selected, V owns the shared directory entry.
            entries = layer_count * WIDTH + (
                (hi <= 2 * LAYERS * WIDTH) & (layer_count < LAYERS)
            ).to(tl.int32)
            for j in tl.range(0, entries, 256):
                k = j + tl.arange(0, 256)
                tl.store(
                    slot + lo + k, tl.load(head + lo + k, k < entries, 0), k < entries
                )
        first = tl.load(head + lo)
        end = tl.load(head + hi, hi <= 2 * LAYERS * WIDTH, used)
        word = first + tile * (TILE // 4) + tl.arange(0, TILE // 4)
        tl.store(slot + word, tl.load(head + word, word < end, 0), word < end)


@register_kernel(
    "kvcache",
    "huffman_host",
    name="triton_huffman_host",
    solution="triton",
    signatures=_SIGNATURES,
    capability=_CAPABILITY,
    priority=Priority.PORTABLE,
)
def triton_huffman_host(
    pages,
    pairs,
    tail_ids,
    slots,
    tails,
    host_slots,
    host_tails,
    *,
    write,
    first_layer,
    layer_count,
):
    if host_slots.ndim != 4 or host_tails.ndim != 2:
        raise ValueError("invalid Host slot or tail layout")
    _parents, pack, parts, words = host_slots.shape
    tail = host_tails.shape[1]
    for host, dtype in ((host_slots, torch.int32), (host_tails, torch.uint8)):
        if (
            host.device.type != "cpu"
            or host.dtype != dtype
            or not host.numel()
            or not host.is_pinned()
            or not host[0].is_contiguous()
            or host.stride(0) < host[0].numel()
        ):
            raise ValueError("expected nonoverlapping pinned Host rows")
    layout = _layout(pages)
    device = pages.device
    width = triton.cdiv(layout.tokens * layout.channels, _STREAM_BYTES)
    streams = 2 * layout.layers * width
    if (
        layout.count != len(pairs) * parts
        or not 0 <= first_layer < first_layer + layer_count <= layout.layers
        or (write and layer_count != layout.layers)
        or words < 1 + streams
        or streams > 65535
        or tail != layout.page_bytes - 4 * (words - 1)
    ):
        raise ValueError("inconsistent Host page layout or layer range")
    if device.type != "cuda" or not layout.count or max(tail, words * 4) > 2**31 - 1024:
        raise ValueError("invalid device workspace")
    _check(pairs, torch.int64, (len(pairs), 2), device)
    _check(tail_ids, torch.int32, (layout.count,), device)
    _check(slots, torch.int32, (layout.count, words), device)
    _check(tails, torch.uint8, (layout.count, tail), device)
    platform = current_platform()
    args = (
        pairs,
        tail_ids,
        slots,
        tails,
        platform.device_visible_data_ptr(host_slots),
        platform.device_visible_data_ptr(host_tails),
        host_slots.stride(0),
        host_tails.stride(0),
        pack,
        parts,
        words,
        tail,
    )
    if write:
        size = max(words * 4, tail)
        tile = 4096 if size >= 4096 else 1024
        _store[(layout.count * triton.cdiv(size, tile),)](*args, tile)
    else:
        # Each stream can use up to eleven bits per byte, rounded to words.
        max_bytes = layer_count * width * triton.cdiv(_STREAM_BYTES * 11, 32) * 4
        span = triton.cdiv(max_bytes, 2048)
        _load[(layout.count * span, 2)](
            *args,
            first_layer,
            layer_count,
            span,
            layout.tokens * layout.channels,
            layout.layers,
            width,
            2048,
        )
