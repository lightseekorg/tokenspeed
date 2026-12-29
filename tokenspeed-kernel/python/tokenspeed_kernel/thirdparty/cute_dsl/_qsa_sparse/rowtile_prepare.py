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

"""Prepare request-local masks and contiguous BF16 KV for ten-row sparse attention."""

from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import torch
from cutlass import BFloat16, Int16, Int32, Int64, Uint8, Uint32, cute
from cutlass.cute.runtime import make_fake_tensor
from tokenspeed_kernel.thirdparty.cute_dsl._qsa_sparse.union_builder import (
    _rank,
    _scan_bitmap,
    _visible_tokens,
)
from tokenspeed_kernel.thirdparty.cute_dsl.conversion import cvt_e4m3x2_bf16x2
from tokenspeed_kernel.thirdparty.cute_dsl.k3_decode.common.primitives import (
    load_words,
    store_words,
)

_ROWS = 10
_THREADS = 512
_HEADER = 24  # request geometry, total population and 16 warp sums


@cute.jit
def _range(pages, req, start, width, page_size, pool_rows):
    # A four-token block never straddles a page. Store its width in the low two bits.
    encoded = Int32(-1)
    if width > 0:
        page_col = start >> 8 if page_size == 256 else start // page_size
        page = pages[Int64(req), Int64(page_col)]
        physical = Int64(page) * page_size + (start - page_col * page_size)
        if (page > 0) & (physical < pool_rows):
            width = Int32(min(Int64(width), pool_rows - physical))
            encoded = start | (width - 1)
    return encoded


@cute.jit
def _or(ptr, bits):
    cute.arch.atomic_or(ptr, bits, sem="relaxed", scope="cta")


@cute.jit
def _range_mask(encoded):
    return (Uint32(1) << ((encoded & 3) + 1)) - Uint32(1)


@cute.jit
def _mark_query(masks, bits, prefix, row, encoded):
    if encoded >= 0:
        rank = _rank(bits, prefix, encoded & ~3)
        word = (rank // 128 * _ROWS + row) * 4 + rank % 128 // 32
        offset = rank % 32
        mask = _range_mask(encoded)
        _or(masks.iterator + word, mask << offset)
        last = rank + (encoded & 3)
        if last // 32 != rank // 32:
            # The next word may be in the next 128-token tile, across all its rows.
            word = (last // 128 * _ROWS + row) * 4 + last % 128 // 32
            _or(masks.iterator + word, mask >> (32 - offset))


@cute.kernel
def _qsa_build_rowtile_ranges(
    blocks: cute.Tensor,
    pos: cute.Tensor,
    cu_q: cute.Tensor,
    lengths: cute.Tensor,
    pages: cute.Tensor,
    slots: cute.Tensor,
    masks: cute.Tensor,
    meta: cute.Tensor,
    words: Int32,
    page_size: Int32,
    pool_rows: Int64,
    sentinel: Int32,
):
    group, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    sm = cute.arch.get_dyn_smem(Int32)
    header = cute.make_tensor(sm, cute.make_layout(_HEADER))
    bits = cute.make_tensor(
        cute.recast_ptr(sm + _HEADER, dtype=Uint32), cute.make_layout(words)
    )
    prefix = cute.make_tensor(sm + _HEADER + words, cute.make_layout(words))
    local_masks = cute.make_tensor(
        cute.recast_ptr(sm + _HEADER + 2 * words, dtype=Uint32),
        cute.make_layout(Int32(masks.shape[1])),
    )
    if tid == 0:
        remaining, req, packed_start = group, Int32(0), Int32(0)
        # Host counts determine grid.x. Device cumulative offsets mirror those counts.
        while remaining >= 0 and req < cute.size(lengths):
            first, end = cu_q[Int64(req)], cu_q[Int64(req) + 1]
            fresh = end - first
            count = fresh // _ROWS + Int32(fresh % _ROWS != 0)
            if remaining < count:
                row = first + remaining * _ROWS
                header[0], header[1], header[2] = req, row, min(_ROWS, end - row)
                header[3], header[4] = lengths[Int64(req)], packed_start
            remaining -= count
            packed_start += lengths[Int64(req)]
            req += 1
    cute.arch.sync_threads()
    req, first_row, rows = header[0], header[1], header[2]
    kv_len, packed_start = header[3], header[4]
    live_words = (kv_len + 31) // 32
    for w in range(tid, live_words, _THREADS):
        bits[w] = Uint32(0)
    cute.arch.sync_threads()

    # Each lane owns one selected four-token block per row, plus at most one private tail.
    # Cache validated ranges so the mask pass never re-reads the selected blocks or pages.
    ranges = cute.make_rmem_tensor((_ROWS + 1,), Int32)
    for j in cutlass.range_constexpr(_ROWS + 1):
        encoded = Int32(-1)
        if cutlass.const_expr(j < _ROWS):
            if (j < rows) & (tid < Int32(blocks.shape[1])):
                row = Int64(first_row) + j
                visible = min(_visible_tokens(pos, row), Int64(kv_len))
                block = blocks[row, Int64(tid)]
                if (block >= 0) & (Int64(block) < (visible >> 2)):
                    encoded = _range(
                        pages, req, block * 4, Int32(4), page_size, pool_rows
                    )
        else:
            if tid < rows:
                visible = Int32(
                    max(
                        Int64(0),
                        min(
                            _visible_tokens(pos, Int64(first_row) + tid), Int64(kv_len)
                        ),
                    )
                )
                encoded = _range(
                    pages, req, visible & ~3, visible & 3, page_size, pool_rows
                )
        ranges[j] = encoded
        if encoded >= 0:
            start = encoded & ~3
            _or(bits.iterator + start // 32, _range_mask(encoded) << (start % 32))
    cute.arch.sync_threads()
    warp_sums = cute.make_tensor(sm + 8, cute.make_layout(_THREADS // 32))
    total = cute.make_tensor(sm + 5, cute.make_layout(1))
    _scan_bitmap(bits, prefix, warp_sums, total, live_words, tid, _THREADS)
    count = total[0]
    tiles = (count + 127) // 128
    slot_ptr = slots.iterator + Int64(group) * Int32(slots.shape[1])
    for w in range(tid, live_words, _THREADS):
        word = Uint32(bits[w])
        col = prefix[w]
        while word != Uint32(0):
            low = word & (Uint32(0) - word)
            bit = Int32(cute.arch.popc(low - Uint32(1))) & ~3
            n = Int32(cute.arch.popc((word >> bit) & Uint32(15)))
            slot = packed_start + w * 32 + bit
            if (n == 4) & (col % 4 == 0):
                store_words(slot_ptr + col, (slot, slot + 1, slot + 2, slot + 3))
            else:
                for i in range(n):
                    slots[Int64(group), Int64(col + i)] = slot + i
            word = Uint32(word & ~(Uint32(15) << bit))
            col += n
    for i in range(count + tid, tiles * 128, _THREADS):
        slots[Int64(group), Int64(i)] = sentinel
    mask_words = tiles * _ROWS * 4
    for i in range(tid, mask_words, _THREADS):
        local_masks[i] = Uint32(0)
    cute.arch.sync_threads()
    for j in cutlass.range_constexpr(_ROWS):
        _mark_query(local_masks, bits, prefix, j, ranges[j])
    _mark_query(local_masks, bits, prefix, tid, ranges[_ROWS])
    cute.arch.sync_threads()
    for i in range(tid, mask_words, _THREADS):
        masks[Int64(group), Int64(i)] = Int32(local_masks[i])
    if tid == 0:
        store_words(meta.iterator + Int64(group) * 4, (first_row, rows, count, tiles))


@cute.jit
def _pack_words(source, dest, valid):
    if valid:
        raw = load_words(source, count=4, mutable=True, cache_policy="")
        words = [
            cvt_e4m3x2_bf16x2(Int16(raw[i // 2] >> (16 * (i % 2)))) for i in range(8)
        ]
        store_words(dest, words)
    else:
        store_words(dest, (Uint32(0),) * 8)


@cute.kernel
def _qsa_pack_rowtile_kv(
    k: cute.Pointer,
    v: cute.Pointer,
    pk: cute.Pointer,
    pv: cute.Pointer,
    pages: cute.Tensor,
    lengths: cute.Tensor,
    pool_rows: Int64,
    total: Int32,
    page_size: Int32,
):
    tile, req, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    lane = tid % 32
    if (tile == 0) & (req == 0) & (tid < 32):
        end = Int64(total) * 256 + lane * 8
        store_words(pk + end, (Uint32(0),) * 8)
        store_words(pv + end, (Uint32(0),) * 8)
    start = Int32(0)
    for i in range(req):
        start += lengths[Int64(i)]
    for offset in cutlass.range_constexpr(0, 16, 4):
        row = tile * 16 + tid // 32 + offset
        if row < lengths[Int64(req)]:
            col = row >> 8 if page_size == 256 else row // page_size
            page = pages[Int64(req), Int64(col)]
            physical = Int64(page) * page_size + (row - col * page_size)
            valid = (page > 0) & (physical < pool_rows)
            src = (physical if valid else Int64(0)) * 128 + lane * 4
            dst = (Int64(start) + row) * 256 + lane * 8
            _pack_words(k + src, pk + dst, valid)
            _pack_words(v + src, pv + dst, valid)


@cute.jit
def _launch(
    selected_blocks: cute.Tensor,
    positions: cute.Tensor,
    cu_q: cute.Tensor,
    lengths: cute.Tensor,
    page_table: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    slots: cute.Tensor,
    masks: cute.Tensor,
    meta: cute.Tensor,
    packed_k: cute.Tensor,
    packed_v: cute.Tensor,
    high: Int32,
    page_size: Int32,
    stream: cuda.CUstream,
):
    rows, topk = Int32(selected_blocks.shape[0]), Int32(selected_blocks.shape[1])
    batch = Int32(lengths.shape[0])
    groups, capacity = Int32(slots.shape[0]), Int32(slots.shape[1])
    total, pool_rows = Int32(packed_k.shape[0] - 1), Int64(k.shape[0])
    words = (high + 31) // 32 + 1
    mask_words = capacity // 128 * _ROWS * 4
    blocks = cute.make_tensor(
        selected_blocks.iterator,
        cute.make_layout((rows, topk), stride=(selected_blocks.layout.stride[0], 1)),
    )
    positions = cute.make_tensor(positions.iterator, cute.make_layout(rows))
    cu_q = cute.make_tensor(cu_q.iterator, cute.make_layout(batch + 1))
    lengths = cute.make_tensor(lengths.iterator, cute.make_layout(batch))
    pages = cute.make_tensor(
        page_table.iterator,
        cute.make_layout(
            (batch, (high // page_size + Int32(high % page_size != 0))),
            stride=(page_table.layout.stride[0], 1),
        ),
    )
    slots = cute.make_tensor(
        slots.iterator, cute.make_layout((groups, capacity), stride=(capacity, 1))
    )
    masks = cute.make_tensor(
        masks.iterator, cute.make_layout((groups, mask_words), stride=(mask_words, 1))
    )
    meta = cute.make_tensor(meta.iterator, cute.make_layout((groups, 4), stride=(4, 1)))
    _qsa_build_rowtile_ranges(
        blocks,
        positions,
        cu_q,
        lengths,
        pages,
        slots,
        masks,
        meta,
        words,
        page_size,
        pool_rows,
        total,
    ).launch(
        grid=(groups, 1, 1),
        block=(_THREADS, 1, 1),
        smem=Int64(_HEADER + 2 * words + mask_words) * 4,
        stream=stream,
    )
    _qsa_pack_rowtile_kv(
        cute.recast_ptr(k.iterator, dtype=Uint32),
        cute.recast_ptr(v.iterator, dtype=Uint32),
        cute.recast_ptr(packed_k.iterator, dtype=Uint32),
        cute.recast_ptr(packed_v.iterator, dtype=Uint32),
        pages,
        lengths,
        pool_rows,
        total,
        page_size,
    ).launch(grid=((high + 15) // 16, batch, 1), block=(128, 1, 1), stream=stream)


def _fake_vector(dtype):
    return make_fake_tensor(
        dtype, (cute.sym_int64(),), stride=(1,), assumed_align=dtype.width // 8
    )


def _fake_matrix():
    sym = cute.sym_int64
    return make_fake_tensor(Int32, (sym(), sym()), stride=(sym(), 1), assumed_align=4)


def _fake_head_tensor(dtype, heads, align):
    return make_fake_tensor(
        dtype,
        (cute.sym_int64(), heads, 256),
        stride=(heads * 256, 256, 1),
        assumed_align=align,
    )


def _fake_masks(group):
    sym = cute.sym_int64
    return make_fake_tensor(
        Int32,
        (sym(), sym(), group, 4),
        stride=(sym(), group * 4, 4, 1),
        assumed_align=4,
    )


@cache
def _compile(device, position_dtype, kv_heads, group):
    with torch.cuda.device(device):
        return cute.compile(
            _launch,
            _fake_matrix(),
            _fake_vector(position_dtype),
            _fake_vector(Int32),
            _fake_vector(Int32),
            _fake_matrix(),
            _fake_head_tensor(Uint8, kv_heads, 4),
            _fake_head_tensor(Uint8, kv_heads, 4),
            _fake_matrix(),
            _fake_masks(group),
            _fake_matrix(),
            _fake_head_tensor(BFloat16, kv_heads, 16),
            _fake_head_tensor(BFloat16, kv_heads, 16),
            Int32(1),
            Int32(4),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )


def prepare(
    blocks, pos, cu_q, lengths, pages, k, v, slots, masks, meta, pk, pv, high, page_size
):
    """Build membership and pack the visible KV on the caller's stream."""
    # Torch exposes byte views of E4M3 without copying. The pack kernel reads uint32 words.
    fn = _compile(
        k.device.index,
        Int64 if pos.dtype == torch.int64 else Int32,
        k.size(1),
        masks.size(2),
    )
    fn(
        blocks,
        pos,
        cu_q,
        lengths,
        pages,
        k.view(torch.uint8),
        v.view(torch.uint8),
        slots,
        masks,
        meta,
        pk,
        pv,
        high,
        page_size,
    )
