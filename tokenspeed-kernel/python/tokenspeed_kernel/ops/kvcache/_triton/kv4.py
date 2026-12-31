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

"""Unit-scale E4M3 writes and direct transfers to packed, mapped Host pages."""

import torch
from tokenspeed_kernel._triton import tl, triton
from tokenspeed_kernel.ops.kvcache.kv4 import KV4Pages
from tokenspeed_kernel.platform import CapabilityRequirement, current_platform
from tokenspeed_kernel.registry import Priority, register_kernel
from tokenspeed_kernel.signature import format_signatures

_CAPABILITY = CapabilityRequirement(vendors=frozenset({"nvidia"}))
_SIGNATURES = format_signatures(("data",), "dense", {torch.uint8})


@triton.jit
def _magnitudes(raw):
    mag = raw.to(tl.int32) & 127
    # E4M3FN has two NaN patterns. Exclude them from the finite scale.
    finite = tl.where(mag == 127, 0, mag)
    scale = tl.max(finite, axis=1)
    return mag, scale, scale[:, None] * 127 + finite


@triton.jit
def _round_kv4(raw, table):
    # Round in registers before the only store. A padded or dummy slot may
    # occur more than once, so never read the destination back for rounding.
    groups = tl.reshape(raw, (raw.numel // 16, 16))
    mag, _, index = _magnitudes(groups)
    value = tl.load(table + index)
    signed = tl.where(value == 0, 0, (groups.to(tl.int32) & 128) | value)
    result = tl.where(mag == 127, 127, signed)
    return tl.reshape(result.to(tl.uint8), raw.shape)


@triton.jit
def _pack(src, dst, codes, i, FIELD: tl.constexpr, TILE: tl.constexpr):
    raw = tl.reshape(tl.load(src + i, i < FIELD, 0), (TILE // 16, 16))
    mag, scale, index = _magnitudes(raw)
    code = tl.load(codes + index).to(tl.int32) | ((raw.to(tl.int32) & 128) >> 4)
    # Negative zero is canonicalized to zero on first write, leaving code 8 for NaN.
    code = tl.where(mag == 127, 8, tl.where(mag == 0, 0, code))
    lo, hi = tl.split(tl.reshape(code, (TILE // 2, 2)))
    byte = tl.program_id(0) * (TILE // 2) + tl.arange(0, TILE // 2)
    group = tl.program_id(0) * (TILE // 16) + tl.arange(0, TILE // 16)
    tl.store(dst + byte, lo | (hi << 4), byte < FIELD // 2)
    tl.store(dst + FIELD // 2 + group, scale, group < FIELD // 16)


@triton.jit
def _unpack(src, dst, levels, i, FIELD: tl.constexpr, TILE: tl.constexpr):
    byte = tl.program_id(0) * (TILE // 2) + tl.arange(0, TILE // 2)
    group = tl.program_id(0) * (TILE // 16) + tl.arange(0, TILE // 16)
    packed = tl.load(src + byte, byte < FIELD // 2, 0).to(tl.int32)
    scale = tl.load(src + FIELD // 2 + group, group < FIELD // 16, 0).to(tl.int32)
    code = tl.reshape(tl.join(packed & 15, packed >> 4), (TILE // 16, 16))
    value = tl.load(levels + scale[:, None] * 8 + (code & 7))
    raw = tl.where(code == 8, 127, value | ((code & 8) << 4))
    tl.store(dst + i, tl.reshape(raw, (TILE,)), i < FIELD)


@triton.jit(
    do_not_specialize=["first_layer", "parent_stride"],
    do_not_specialize_on_alignment=["first_layer", "parent_stride"],
)
def _transfer(
    arena,
    host,
    fields,
    pairs,
    table,
    first_layer,
    parent_stride,
    PACK: tl.constexpr,
    PAGE: tl.constexpr,
    FIELD: tl.constexpr,
    TARGET: tl.constexpr,
    WRITE: tl.constexpr,
    TILE: tl.constexpr,
):
    pair = tl.program_id(2).to(tl.int64) * 2
    block = tl.load(pairs + pair)
    child = tl.load(pairs + pair + 1) - 1
    page = (
        host.to(tl.pointer_type(tl.uint8))
        + (child // PACK) * parent_stride
        + (child % PACK) * PAGE
    )
    field = tl.program_id(1).to(tl.int64) + first_layer * 2
    device = (
        arena + tl.load(fields + field * 2) + block * tl.load(fields + field * 2 + 1)
    )
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    compressed: tl.constexpr = FIELD // 16 * 9
    if field < TARGET:
        slot = page + field * compressed
        if WRITE:
            _pack(device, slot, table, i, FIELD, TILE)
        else:
            _unpack(slot, device, table, i, FIELD, TILE)
    else:
        # The draft shares the parent, but never the target's numerical format.
        raw = page + TARGET * compressed + (field - TARGET) * FIELD
        if WRITE:
            tl.store(raw + i, tl.load(device + i, i < FIELD, 0), i < FIELD)
        else:
            tl.store(device + i, tl.load(raw + i, i < FIELD, 0), i < FIELD)


@register_kernel(
    "kvcache",
    "transfer_kv4_pages",
    name="triton_transfer_kv4_pages",
    solution="triton",
    signatures=_SIGNATURES,
    capability=_CAPABILITY,
    priority=Priority.PORTABLE,
)
def triton_transfer_kv4_pages(
    pages: KV4Pages, pairs, *, first_layer, layer_count, write
):
    table = pages.codebook.codes if write else pages.codebook.levels
    host = current_platform().device_visible_data_ptr(pages.host)
    tiles = triton.cdiv(pages.field_bytes, 1024)
    # The third grid dimension is limited to 65535 independent page pairs.
    for chunk in pairs.split(65535):
        if len(chunk):
            _transfer[(tiles, 2 * layer_count, len(chunk))](
                pages.arena,
                host,
                pages.fields,
                chunk,
                table,
                first_layer,
                pages.host.stride(0),
                pages.packing,
                pages.page_bytes,
                pages.field_bytes,
                pages.target_layers * 2,
                write,
                1024,
            )
