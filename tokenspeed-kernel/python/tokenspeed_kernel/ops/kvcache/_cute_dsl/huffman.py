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

"""Encode one page per CTA and flush adjacent streams to mapped Host memory."""

import cuda.bindings.driver as cuda
import cutlass
from cutlass import Int32, Int64, Uint8, Uint32, cute, utils
from tokenspeed_kernel.ops.kvcache.huffman import STREAM_BYTES


@cute.jit
def _byte_index(value: Uint8):
    # CuTe can sign-extend a byte when converting directly to Int32.
    return Int32(value) & 255


@cute.jit
def _inclusive_sum(value: Int32, lane: Int32):
    for shift in cutlass.range_constexpr(5):
        previous = cute.arch.shuffle_sync_up(value, 1 << shift)
        if lane >= (1 << shift):
            value += previous
    return value


@cute.jit
def _offset(starts: cute.Tensor, relative: cute.Tensor, stream: Int32):
    return starts[stream // 32] + (relative[stream] & 65535)


class HuffmanWrite:
    def __init__(self, layout, *, pack, parts, words):
        self.streams = layout.streams
        self.width = layout.width
        self.channels = layout.channels
        self.period = layout.channels // layout.width
        self.field_bytes = layout.width * STREAM_BYTES
        self.entries = layout.entries
        self.relative_words = layout.relative_words
        self.start_words = layout.start_words
        self.pack, self.parts, self.words = pack, parts, words
        self.warps, self.threads = layout.warps, layout.warps * 32
        self.window_words = layout.window_words

    @cute.jit
    def __call__(
        self,
        ptrs: tuple,
        pages: Int32,
        parent_stride: Int64,
        tail_stride: Int64,
        stream: cuda.CUstream,
    ):
        arrays = tuple(
            cute.make_tensor(p, cute.make_layout((1 << 63) - 1)) for p in ptrs
        )
        self.huffman_write(arrays, parent_stride, tail_stride).launch(
            grid=(pages, 1, 1),
            block=(self.threads, 1, 1),
            min_blocks_per_mp=1,
            stream=stream,
        )

    @cute.jit
    def _source(self, fields, groups, device, part, stream):
        field, column = stream // self.width, stream % self.width
        base = (
            fields[2 * field] + device * fields[2 * field + 1] + part * self.field_bytes
        )
        # The same byte channels repeat in each 16-symbol tile.
        banks = tuple(
            _byte_index(groups[field * self.channels + j * self.width + column]) * 256
            for j in range(self.period)
        )
        return base + column, banks

    @cute.jit
    def _measure(self, arena, base, banks, table):
        bits = Int32(0)
        front = Int32(0)
        for i in range(0, STREAM_BYTES, 16):
            for j in cutlass.range_constexpr(16):
                symbol = _byte_index(arena[base + (i + j) * self.width])
                bits += table[banks[j % self.period] + symbol] >> 16
            if i + 16 == STREAM_BYTES // 2:
                front = bits
        return (bits + 31) // 32, front

    @cute.jit
    def _encode_half(self, arena, base, banks, table, scratch, pos, bits):
        # The back lane starts with zeros where the front lane's last
        # partial word will go. A pair of codes adds at most 22 bits.
        buf = Uint32(0)
        for i in range(0, STREAM_BYTES // 2, 16):
            for j in cutlass.range_constexpr(0, 16, 2):
                a = _byte_index(arena[base + (i + j) * self.width])
                b = _byte_index(arena[base + (i + j + 1) * self.width])
                x = table[banks[j % self.period] + a]
                y = table[banks[(j + 1) % self.period] + b]
                right = y >> 16
                width = (x >> 16) + right
                code = Uint32(((x & 65535) << right) | (y & 65535))
                bits += width
                if bits >= 32:
                    bits -= 32
                    scratch[pos] = (buf << Uint32(width - bits)) | (
                        code >> Uint32(bits)
                    )
                    pos += 1
                buf = (buf << Uint32(width)) | code
        return pos, bits, buf

    @cute.jit
    def _window(self, source: tuple, starts, relative, scratch, slot, first, lane):
        arena, fields, groups, table, device, part = source
        # Warp lanes t and t+16 own the two halves of stream t. If the
        # aligned span exceeds scratch, eight streams always fit (8*176+31).
        begin = _offset(starts, relative, first)
        count = Int32(16)
        if _offset(starts, relative, first + 16) - (begin & -32) > self.window_words:
            count = Int32(8)
        lo = first
        while lo < first + 16:
            begin = _offset(starts, relative, lo)
            end = _offset(starts, relative, lo + count)
            base = begin & -32
            pos, bits, buf = Int32(0), Int32(0), Uint32(0)
            if lane % 16 < count:
                stream = lo + lane % 16
                src, banks = self._source(fields, groups, device, part, stream)
                pos = _offset(starts, relative, stream) - base
                if lane >= 16:
                    front = relative[stream] >> 16
                    src += self.field_bytes // 2
                    pos += front // 32
                    bits = front % 32
                pos, bits, buf = self._encode_half(
                    arena, src, banks, table, scratch, pos, bits
                )
                if lane >= 16 and bits > 0:
                    scratch[pos] = buf << Uint32(32 - bits)
            cute.arch.sync_warp()
            # Back has now written the shared boundary word. Only the front
            # lane merges into it, and only when the split is unaligned.
            if lane < count and bits > 0:
                scratch[pos] = scratch[pos] | (buf << Uint32(32 - bits))
            cute.arch.sync_warp()
            # Only the first and last warp stores can be partial. Even the
            # shortest eight streams occupy 128 words.
            if base + lane >= begin:
                slot[base + lane] = scratch[lane]
            for i in range(32 + lane, end - base, 32):
                slot[base + i] = scratch[i]
            cute.arch.sync_warp()
            lo += count

    @cute.jit
    def _raw(self, arena, fields, device, part, slot, tails, tail_offset, tid):
        cut = 4 * (self.words - 1)
        head = cute.make_tensor(
            cute.recast_ptr(slot.iterator + 1, dtype=Uint8), cute.make_layout(cut)
        )
        for field in range(self.streams // self.width):
            src = (
                fields[2 * field]
                + device * fields[2 * field + 1]
                + part * self.field_bytes
            )
            for i in range(tid, self.field_bytes, self.threads):
                offset = field * self.field_bytes + i
                value = arena[src + i]
                if offset < cut:
                    head[offset] = value
                else:
                    tails[tail_offset + (offset - cut)] = value

    @cute.kernel
    def huffman_write(self, arrays: tuple, parent_stride: Int64, tail_stride: Int64):
        arena, fields, groups, enc, pairs, ids, slots, tails = arrays
        page = Int64(cute.arch.block_idx()[0])
        pair, part = page // self.parts, page % self.parts
        device, block = pairs[2 * pair], pairs[2 * pair + 1] - 1
        parent = (block // self.pack) * parent_stride
        offset = parent + ((block % self.pack) * self.parts + part) * self.words
        slot = cute.make_tensor(slots.iterator + offset, cute.make_layout(self.words))
        tid = cute.arch.thread_idx()[0]
        warp, lane = tid // 32, tid % 32

        smem = utils.SmemAllocator()
        windows = smem.allocate_tensor(
            Uint32, cute.make_layout(self.warps * self.window_words), byte_alignment=16
        )
        table = smem.allocate_tensor(
            Int32, cute.make_layout(self.entries), byte_alignment=16
        )
        relative = smem.allocate_tensor(
            Int32, cute.make_layout(self.relative_words), byte_alignment=16
        )
        starts = smem.allocate_tensor(
            Int32, cute.make_layout(self.start_words), byte_alignment=16
        )
        for i in range(tid, self.entries, self.threads):
            table[i] = enc[i]
        cute.arch.sync_threads()

        for group in range(warp, self.streams // 32, self.warps):
            stream = group * 32 + lane
            src, banks = self._source(fields, groups, device, part, stream)
            words, front = self._measure(arena, src, banks, table)
            prefix = _inclusive_sum(words, lane)
            # 256 * 11 bits and 32 * 176 words each fit in 16 bits.
            relative[stream] = (front << 16) | (prefix - words)
            if lane == 31:
                starts[group] = prefix
        cute.arch.sync_threads()

        if warp == 0:
            total = Int32(1 + self.streams)
            for i in range(0, self.streams // 32, 32):
                group = i + lane
                size = Int32(0)
                if group < self.streams // 32:
                    size = starts[group]
                prefix = _inclusive_sum(size, lane)
                if group < self.streams // 32:
                    starts[group] = total + prefix - size
                total += cute.arch.shuffle_sync(prefix, 31)
            if lane == 0:
                starts[self.streams // 32] = total
                relative[self.streams] = Int32(0)
        cute.arch.sync_threads()

        used = starts[self.streams // 32]
        if used <= self.words:
            for stream in range(tid, self.streams, self.threads):
                slot[1 + stream] = Uint32(_offset(starts, relative, stream))
            scratch = cute.make_tensor(
                windows.iterator + warp * self.window_words,
                cute.make_layout(self.window_words),
            )
            source = (arena, fields, groups, table, device, part)
            for window in range(warp, self.streams // 16, self.warps):
                self._window(source, starts, relative, scratch, slot, window * 16, lane)
        else:
            self._raw(
                arena,
                fields,
                device,
                part,
                slot,
                tails,
                Int64(ids[page]) * tail_stride,
                tid,
            )
            used = Int32(0)
        cute.arch.sync_threads()
        if tid == 0:
            slot[0] = Uint32(used)
