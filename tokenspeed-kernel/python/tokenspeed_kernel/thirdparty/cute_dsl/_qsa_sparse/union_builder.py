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

"""Build request-local six-query QSA unions and pack BF16 queries in one CTA per group.

The bitmap gives each complete block a deterministic rank. The first lane
to mark a rank writes its physical slots while all readers contribute bits.
A warp appends incomplete blocks in first-reader order after the ranked slots.
"""

from collections.abc import Sequence
from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import torch
from cutlass import BFloat16, Int32, Int64, Uint32, cute
from cutlass.cute.runtime import make_fake_tensor
from tokenspeed_kernel.thirdparty.cute_dsl.k3_decode.common.primitives import (
    load_words,
    store_words,
)

_GROUP = 6
_THREADS = 256
# Five CTA scalars, six tail starts, six tail lengths, and eight warp sums.
_HEADER_WORDS = 32


def byte_union_shared_bytes(context_tokens: int, topk: int) -> int:
    """Shared memory per CTA for the page table's token span and selection width."""
    bitmap_words = (context_tokens + 127) // 128
    return (_HEADER_WORDS + 2 * bitmap_words + _GROUP * topk) * 4


@cute.jit
def _physical_block(pages, owner, block, page_size, page_shift):
    # A page can start within int32 but end beyond it for non-power-of-two sizes.
    slot = Int32(-1)
    if block >= 0:
        if page_shift >= 2:
            shift = page_shift - 2
            col = block >> shift
            if col < Int32(pages.shape[1]):
                page = pages[Int64(owner), Int64(col)]
                if (page > 0) & (page <= (Int32(0x7FFFFFFF) >> page_shift)):
                    slot = (page << page_shift) + (
                        block & ((Int32(1) << shift) - 1)
                    ) * 4
        else:
            per_page = page_size // 4
            col = block // per_page
            if col < Int32(pages.shape[1]):
                page = pages[Int64(owner), Int64(col)]
                physical = Int64(page) * Int64(page_size) + Int64(block % per_page) * 4
                if (page > 0) & (physical <= 0x7FFFFFFC):
                    slot = Int32(physical)
    return slot


@cute.jit
def _rank(bits, prefix, block):
    bit = Uint32(1) << (block & 31)
    return prefix[block >> 5] + Int32(
        cute.arch.popc(bits[block >> 5] & (bit - Uint32(1)))
    )


@cute.jit
def _scan_bitmap(
    bits, prefix, warp_sums, total_out, bitmap_words, tid, threads: cutlass.Constexpr
):
    """Write each bitmap word's exclusive population count and the total population."""
    span = (bitmap_words + threads - 1) // threads
    begin = min(tid * span, bitmap_words)
    end = min(begin + span, bitmap_words)
    count = Int32(0)
    for word in range(begin, end):
        count += Int32(cute.arch.popc(bits[word]))
    total = count
    for shift in cutlass.range_constexpr(5):
        other = cute.arch.shuffle_sync_up(total, 1 << shift)
        if tid % 32 >= (1 << shift):
            total += other
    if tid % 32 == 31:
        warp_sums[tid // 32] = total
    cute.arch.sync_threads()
    rank = total - count
    for warp in cutlass.range_constexpr(threads // 32 - 1):
        if tid // 32 > warp:
            rank += warp_sums[warp]
    for word in range(begin, end):
        prefix[word] = rank
        rank += Int32(cute.arch.popc(bits[word]))
    if tid == threads - 1:
        total_out[0] = rank
    cute.arch.sync_threads()


@cute.jit
def _visible_tokens(positions, row):
    position = Int64(positions[row])
    if cutlass.const_expr(positions.element_type is Int64):
        # The page table covers fewer than 2**31 tokens. At and beyond this
        # position every addressable full block is visible and no tail is in range.
        position = min(position, Int64(0x7FFFFFFF))
    return position + 1


@cute.jit
def _tails(
    positions,
    pages,
    group_slots,
    header,
    bits,
    prefix,
    owner,
    first,
    nrows,
    full_count,
    page_size,
    page_shift,
):
    # The first warp handles one tail per lane. A block selected by another
    # query uses its full rank. Otherwise the first reader emits the longest
    # visible tail and every query keeps its own reader count.
    tid, _, _ = cute.arch.thread_idx()
    visible = _visible_tokens(positions, Int64(first) + min(tid, nrows - 1))
    block = Int32(visible >> 2)
    tail = Int32(visible & 3) if (tid < nrows) & (visible > 0) else Int32(0)
    physical = Int32(-1)
    if tail > 0:
        physical = _physical_block(pages, owner, block, page_size, page_shift)
    if physical < 0:
        tail = Int32(0)

    leader = tid
    length = tail
    for other in cutlass.range_constexpr(_GROUP):
        other_block = cute.arch.shuffle_sync(block, other)
        other_tail = cute.arch.shuffle_sync(tail, other)
        if (other_block == block) & (other_tail > 0):
            leader = min(leader, Int32(other))
            length = max(length, other_tail)

    full_rank = Int32(-1)
    if tail > 0:
        if (bits[block >> 5] & (Uint32(1) << (block & 31))) != Uint32(0):
            full_rank = _rank(bits, prefix, block)
    extra = length if (tid == leader) & (tail > 0) & (full_rank < 0) else Int32(0)
    # The whole warp participates, but only the first _GROUP lanes add slots.
    total = extra
    for shift in cutlass.range_constexpr((_GROUP - 1).bit_length()):
        previous = cute.arch.shuffle_sync_up(total, 1 << shift)
        if tid >= (1 << shift):
            total += previous
    start = full_count * 4 + cute.arch.shuffle_sync(total - extra, leader)
    if full_rank >= 0:
        start = full_rank * 4
    if tid < nrows:
        header[5 + tid], header[11 + tid] = start, tail
        for token in range(extra):
            group_slots[start + token] = physical + token
    return full_count * 4 + cute.arch.shuffle_sync(total, _GROUP - 1)


@cute.jit
def _pack_q(q, packed, group, first, nrows, tid):
    # One 128-bit transaction holds eight BF16 elements. The two KV heads
    # are contiguous in source rows and separated by six rows in the output.
    query_heads = q.shape[1]
    head_vectors = (query_heads // 2) * 256 // 8
    target = packed.iterator + Int64(group) * (_GROUP * query_heads * 256)
    for step in cutlass.range_constexpr(_GROUP * head_vectors // _THREADS):
        vec = tid + step * _THREADS
        row = vec // head_vectors
        a = target + vec * 8
        b = a + _GROUP * head_vectors * 8
        if row < nrows:
            src = (
                q.iterator
                + (Int64(first) + row) * (query_heads * 256)
                + (vec % head_vectors) * 8
            )
            store_words(a, load_words(src, count=4, mutable=True, cache_policy=""))
            store_words(
                b,
                load_words(
                    src + head_vectors * 8, count=4, mutable=True, cache_policy=""
                ),
            )
        else:
            zero = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
            store_words(a, zero)
            store_words(b, zero)


@cute.kernel
def _qsa_build_byte_union_kernel(
    blocks: cute.Tensor,
    positions: cute.Tensor,
    pages: cute.Tensor,
    cu_q: cute.Tensor,
    q: cute.Tensor,
    slots: cute.Tensor,
    readers: cute.Tensor,
    meta: cute.Tensor,
    packed: cute.Tensor,
    page_size: Int32,
    page_shift: Int32,
    bitmap_words: Int32,
):
    group, _, _ = cute.arch.block_idx()
    tid, _, _ = cute.arch.thread_idx()
    topk = Int32(blocks.shape[1])
    sm = cute.arch.get_dyn_smem(Int32)
    header = cute.make_tensor(sm, cute.make_layout(_HEADER_WORDS))
    bits = cute.make_tensor(
        cute.recast_ptr(sm + _HEADER_WORDS, dtype=Uint32),
        cute.make_layout(bitmap_words),
    )
    prefix = cute.make_tensor(
        sm + _HEADER_WORDS + bitmap_words, cute.make_layout(bitmap_words)
    )
    membership = cute.make_tensor(
        cute.recast_ptr(sm + _HEADER_WORDS + 2 * bitmap_words, dtype=Uint32),
        cute.make_layout(_GROUP * topk),
    )
    if tid == 0:
        remaining = group
        request = Int32(0)
        owner, first, nrows = Int32(-1), Int32(0), Int32(0)
        while (request < Int32(pages.shape[0])) & (owner < 0):
            start, end = cu_q[Int64(request)], cu_q[Int64(request) + 1]
            if (start >= 0) & (end >= start) & (end <= Int32(blocks.shape[0])):
                length = end - start
                groups = length // _GROUP + Int32(length % _GROUP != 0)
                if remaining < groups:
                    owner = request
                    first = start + remaining * _GROUP
                    nrows = min(_GROUP, end - first)
                remaining -= groups
            else:
                request = Int32(pages.shape[0]) - 1
            request += 1
        header[0], header[1], header[2] = first, nrows, owner
    for word in range(tid, bitmap_words, _THREADS):
        bits[word] = Uint32(0)
    cute.arch.sync_threads()
    first, nrows, owner = header[0], header[1], header[2]
    extent = Int32(slots.shape[1])
    slot_ptr = slots.iterator + Int64(group) * extent
    word_ptr = cute.recast_ptr(
        readers.iterator + Int64(group) * (extent // 4), dtype=Uint32
    )
    group_slots = cute.make_tensor(slot_ptr, cute.make_layout(extent))
    group_words = cute.make_tensor(word_ptr, cute.make_layout(extent // 4))
    if owner >= 0:
        # Visit one row at a time to share its visibility bound across columns.
        for member in range(nrows):
            row = first + member
            visible = _visible_tokens(positions, Int64(row))
            for col in range(tid, topk, _THREADS):
                block = blocks[Int64(row), Int64(col)]
                if (block >= 0) & (Int64(block) < (visible >> 2)):
                    physical = _physical_block(
                        pages, owner, block, page_size, page_shift
                    )
                    if physical >= 0:
                        cute.arch.atomic_or(
                            bits.iterator + (block >> 5),
                            Uint32(1) << (block & 31),
                            sem="relaxed",
                            scope="cta",
                        )
        cute.arch.sync_threads()

        warp_sums = cute.make_tensor(sm + 17, cute.make_layout(_THREADS // 32))
        total_out = cute.make_tensor(sm + 3, cute.make_layout(1))
        _scan_bitmap(bits, prefix, warp_sums, total_out, bitmap_words, tid, _THREADS)
        full_count = total_out[0]
        for index in range(tid, full_count, _THREADS):
            membership[index] = Uint32(0)
        if tid < 32:
            num_slots = _tails(
                positions,
                pages,
                group_slots,
                header,
                bits,
                prefix,
                owner,
                first,
                nrows,
                full_count,
                page_size,
                page_shift,
            )
            if tid == 0:
                header[4] = num_slots
                store_words(
                    meta.iterator + Int64(group) * 4,
                    (first, nrows, num_slots, (num_slots + 127) // 128),
                )
        cute.arch.sync_threads()
        num_slots = header[4]
        tiles = (num_slots + 127) // 128
        for member in range(nrows):
            row = first + member
            visible = _visible_tokens(positions, Int64(row))
            for col in range(tid, topk, _THREADS):
                block = blocks[Int64(row), Int64(col)]
                if (
                    (block >= 0)
                    & (Int64(block) < (visible >> 2))
                    & ((block >> 5) < bitmap_words)
                ):
                    selected_word = bits[block >> 5]
                    if (selected_word & (Uint32(1) << (block & 31))) != Uint32(0):
                        rank = _rank(bits, prefix, block)
                        previous = cute.arch.atomic_or(
                            membership.iterator + rank,
                            Uint32(1) << member,
                            sem="relaxed",
                            scope="cta",
                        )
                        # The first query claiming this rank writes all four physical
                        # slots. Other queries only contribute their membership bits.
                        if previous == Uint32(0):
                            slot = _physical_block(
                                pages, owner, block, page_size, page_shift
                            )
                            store_words(
                                slot_ptr + 4 * rank,
                                (slot, slot + 1, slot + 2, slot + 3),
                            )
        for col in range(num_slots + tid, tiles * 128, _THREADS):
            group_slots[col] = Int32(0)
        cute.arch.sync_threads()
        for word in range(tid, tiles * 32, _THREADS):
            value = Uint32(0)
            if word < full_count:
                value = Uint32(membership[word] * Uint32(0x01010101))
            group_words[word] = value
        cute.arch.sync_threads()
        if tid < 3 * nrows:
            row, token = tid // 3, tid % 3
            if token < header[11 + row]:
                col = header[5 + row] + token
                cute.arch.atomic_or(
                    word_ptr + col // 4,
                    Uint32(1) << (8 * (col % 4) + row),
                    sem="relaxed",
                    scope="cta",
                )
        _pack_q(q, packed, group, first, nrows, tid)
    else:
        if tid < 4:
            meta[Int64(group), tid] = Int32(0)


@cute.jit
def _launch(
    blocks: cute.Tensor,
    positions: cute.Tensor,
    pages: cute.Tensor,
    cu_q: cute.Tensor,
    q: cute.Tensor,
    slots: cute.Tensor,
    readers: cute.Tensor,
    meta: cute.Tensor,
    packed: cute.Tensor,
    page_size: Int32,
    page_shift: Int32,
    bitmap_words: Int32,
    stream: cuda.CUstream,
):
    _qsa_build_byte_union_kernel(
        blocks,
        positions,
        pages,
        cu_q,
        q,
        slots,
        readers,
        meta,
        packed,
        page_size,
        page_shift,
        bitmap_words,
    ).launch(
        grid=(meta.shape[0], 1, 1),
        block=(_THREADS, 1, 1),
        smem=Int64(
            (_HEADER_WORDS + 2 * bitmap_words + _GROUP * Int32(blocks.shape[1])) * 4
        ),
        stream=stream,
    )


@cache
def _compile(device_index, position_dtype, query_heads):
    # Input tables may be strided views. Counts, row strides, pool extents, and
    # page geometry are runtime arguments even when compiling from a one-row case.
    sym = cute.sym_int64

    def matrix():
        return make_fake_tensor(
            Int32, (sym(), sym()), stride=(sym(), sym()), assumed_align=4
        )

    def vector(dtype):
        return make_fake_tensor(
            dtype, (sym(),), stride=(sym(),), assumed_align=dtype.width // 8
        )

    def output_matrix():
        return make_fake_tensor(
            Int32, (sym(), sym()), stride=(sym(), 1), assumed_align=16
        )

    def queries(heads):
        return make_fake_tensor(
            BFloat16,
            (sym(), heads, 256),
            stride=(heads * 256, 256, 1),
            assumed_align=16,
        )

    with torch.cuda.device(device_index):
        return cute.compile(
            _launch,
            matrix(),
            vector(Int64 if position_dtype == torch.int64 else Int32),
            matrix(),
            vector(Int32),
            queries(query_heads),
            output_matrix(),
            output_matrix(),
            make_fake_tensor(Int32, (sym(), 4), stride=(4, 1), assumed_align=16),
            queries(_GROUP * query_heads),
            Int32(4),
            Int32(2),
            Int32(1),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi --opt-level 3",
        )


def build_qsa_byte_union_and_pack_q(
    blocks: torch.Tensor,
    positions: torch.Tensor,
    page_table: torch.Tensor,
    cu_q: torch.Tensor,
    q: torch.Tensor,
    *,
    extend_lens: Sequence[int],
    page_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build the physical token union and pack six contiguous queries per request.

    Args:
        blocks: Int32 [rows, topk] logical four-token block IDs, with negative
            padding and at most 512 candidates per row. Repeated IDs are deduplicated.
        positions: Int32 or int64 [rows] inclusive query positions. Each row also sees
            the zero to three visible tokens of its final incomplete block.
        page_table: Int32 [requests, pages] physical page IDs. Nonpositive IDs
            denote holes. Live logical pages within a request map to distinct pages.
        cu_q: Int32 [requests + 1] cumulative query row counts on the GPU.
        q: Aligned contiguous BF16 [rows, Hq, 256] queries, with 16 or 24
            query heads for two KV heads.
        extend_lens: Host counts whose cumulative sums match cu_q. A group
            contains at most six rows and never crosses a request boundary.
        page_size: Tokens per physical page, a positive multiple of four.

    Returns:
        Int32 slots [groups, capacity], int32 reader words [groups, capacity/4],
        int32 metadata [groups, 4], and BF16 queries [groups, 6 * Hq, 256].
        Each token byte in a reader word contains its query membership bits,
        with the first token in the least significant byte. Metadata contains
        the first row, row count, unique token count and live 128-token tile count.
        Only live tiles are initialized, including zeroed padding in the last tile.
        Queries are packed by KV head, query row and query head. Missing rows are zero.
    """
    if blocks.ndim != 2 or page_table.ndim != 2:
        raise ValueError("blocks and page_table must be matrices")
    rows, topk = blocks.shape
    if topk > 512:
        raise ValueError("QSA byte unions support at most 512 blocks per query")
    if page_size <= 0 or page_size % 4:
        raise ValueError("QSA page_size must be a positive multiple of four")
    batch, pages = page_table.shape
    if positions.shape != (rows,) or cu_q.shape != (batch + 1,):
        raise ValueError("positions or query offsets have the wrong shape")
    if max(rows, batch, pages * page_size, page_size) >= 2**31:
        raise ValueError("QSA union metadata exceeds int32 bounds")
    if (
        len(extend_lens) != batch
        or any(n < 0 for n in extend_lens)
        or sum(extend_lens) != rows
    ):
        raise ValueError("host extend lengths do not cover the query rows")
    tensors = (blocks, page_table, cu_q)
    if not blocks.is_cuda or any(
        t.dtype != torch.int32 or t.device != blocks.device for t in tensors
    ):
        raise ValueError("blocks, page_table and cu_q must be int32 on one CUDA device")
    if positions.device != blocks.device or positions.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError("positions must be int32 or int64 on the same CUDA device")
    if (
        q.device != blocks.device
        or q.dtype != torch.bfloat16
        or q.shape not in ((rows, 16, 256), (rows, 24, 256))
        or not q.is_contiguous()
        or q.data_ptr() % 16
    ):
        raise ValueError(
            "Packed QSA queries must be aligned contiguous BF16 on the input GPU "
            "with shape [rows, 16 or 24, 256]"
        )
    groups = sum((n + _GROUP - 1) // _GROUP for n in extend_lens)
    capacity = (_GROUP * (4 * topk + 3) + 127) // 128 * 128
    bitmap_words = (pages * page_size + 127) // 128
    shared_bytes = byte_union_shared_bytes(pages * page_size, topk)
    if (
        groups
        and shared_bytes
        > torch.cuda.get_device_properties(blocks.device).shared_memory_per_block_optin
    ):
        raise ValueError(
            f"QSA union bitmap and block membership need {shared_bytes} bytes of shared memory"
        )
    slots = blocks.new_empty((groups, capacity))
    reader_words = blocks.new_empty((groups, capacity // 4))
    meta = blocks.new_empty((groups, 4))
    packed_q = q.new_empty((groups, _GROUP * q.shape[1], 256))
    if groups:
        shift = page_size.bit_length() - 1 if page_size & (page_size - 1) == 0 else -1
        compiled = _compile(blocks.device.index, positions.dtype, q.shape[1])
        compiled(
            blocks,
            positions,
            page_table,
            cu_q,
            q,
            slots,
            reader_words,
            meta,
            packed_q,
            page_size,
            shift,
            bitmap_words,
        )
    return slots, reader_words, meta, packed_q
