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

"""Request-private selection hash and stable batch LRU (ordinary CTAs)."""

import cuda.bindings.driver as cuda
import cutlass
from cutlass import Int32, Int64, Uint16, Uint32, Uint64, cute, utils
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

_MAX_I64 = (1 << 63) - 1
_ORDINARY_FLAG = 1 << 62
_DEST_MASK = _ORDINARY_FLAG - 1


@dsl_user_op
def fail(*, loc=None, ip=None):
    # An unconditional device trap survives release builds. No CPU polling.
    llvm.inline_asm(
        None,
        [],
        "trap;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _copy_h2d_16b(src_addr: Int64, dst_addr: Int64, *, loc=None, ip=None):
    # Bypass L1 on pinned-Host loads (.cv) and device stores (.cg) so concurrent
    # projections keep L1 residency while incoming hot KV still warms L2.
    llvm.inline_asm(
        None,
        [src_addr.ir_value(loc=loc, ip=ip), dst_addr.ir_value(loc=loc, ip=ip)],
        "{ .reg .b64 lo, hi; "
        "ld.global.cv.v2.b64 {lo, hi}, [$0]; "
        "st.global.cg.v2.b64 [$1], {lo, hi}; }",
        "l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _copy_d2h_16b(src_addr: Int64, dst_addr: Int64, *, loc=None, ip=None):
    # Read device KV through L2 (.cg) and write through (.wt) back to Host.
    llvm.inline_asm(
        None,
        [src_addr.ir_value(loc=loc, ip=ip), dst_addr.ir_value(loc=loc, ip=ip)],
        "{ .reg .b64 lo, hi; "
        "ld.global.cg.v2.b64 {lo, hi}, [$0]; "
        "st.global.wt.v2.b64 [$1], {lo, hi}; }",
        "l,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def bucket(key: Int64, size: cutlass.Constexpr):
    x = Uint32(key) ^ Uint32(key >> 32)
    x = (x ^ (x >> 16)) * Uint32(0x7FEB352D)
    x = (x ^ (x >> 15)) * Uint32(0x846CA68B)
    h = x ^ (x >> 16)
    if cutlass.const_expr((size & (size - 1)) == 0):
        return Int32(h & Uint32(size - 1))
    else:
        return Int32((Uint64(h) * Uint64(size)) >> 32)


@cute.jit
def next_pos(pos: Int32, size: cutlass.Constexpr):
    if cutlass.const_expr((size & (size - 1)) == 0):
        return (pos + 1) & (size - 1)
    else:
        p = pos + 1
        if p == size:
            p = Int32(0)
        return p


@cute.jit
def lookup(table: cute.Tensor, key: Int64, size: cutlass.Constexpr):
    pos = bucket(key, size)
    count = Int32(0)
    found = Int32(-1)
    active = key > 0
    while active and count < size:
        old = table[pos]
        if old == key:
            found = pos
        active = (old != key) and (old != -1)
        pos = next_pos(pos, size)
        count += 1
    if active:
        fail()
    return found


@cute.jit
def lookup_packed(table: cute.Tensor, key: Int64, size: cutlass.Constexpr):
    pos = bucket(key, size)
    count = Int32(0)
    owner = Int32(-1)
    active = key > 0
    while active and count < size:
        packed = table[pos]
        tag = packed >> 16
        if tag == key:
            owner = Int32(packed & 65535)
        active = (tag != key) and (packed != 0)
        pos = next_pos(pos, size)
        count += 1
    if active:
        fail()
    return owner


@cute.jit
def block_prefix(value: Int32, scratch: cute.Tensor):
    """Inclusive stable prefix for 1024 threads; returns prefix and total."""
    tid = cute.arch.thread_idx()[0]
    lane = tid % 32
    warp = tid // 32
    x = value
    for shift in cutlass.range_constexpr(5):
        prev = cute.arch.shuffle_sync_up(x, 1 << shift)
        if lane >= (1 << shift):
            x += prev
    if lane == 31:
        scratch[warp] = x
    cute.arch.sync_threads()
    if warp == 0:
        y = scratch[lane]
        for shift in cutlass.range_constexpr(5):
            prev = cute.arch.shuffle_sync_up(y, 1 << shift)
            if lane >= (1 << shift):
                y += prev
        scratch[lane] = y
    cute.arch.sync_threads()
    prefix = x
    if warp > 0:
        prefix += scratch[warp - 1]
    total = scratch[31]
    # No caller may reuse the shared counters before every lane has read them.
    cute.arch.sync_threads()
    return prefix, total


class HashResolve:
    def __init__(self, hot, stride, queries, width, table_size, shared, ring_size):
        self.h, self.s, self.q, self.n = hot, stride, queries, width
        self.t, self.shared, self.ring_t = table_size, shared, ring_size

    @cute.jit
    def __call__(self, ptrs: tuple, batch: Int32, stream: cuda.CUstream):
        arrays = tuple(cute.make_tensor(p, cute.make_layout(_MAX_I64)) for p in ptrs)
        self.hash_resolve_lru(arrays).launch(
            grid=(batch, 1, 1), block=(1024, 1, 1), stream=stream
        )

    @cute.kernel
    def hash_resolve_lru(self, arrays: tuple):
        (
            selected,
            rids,
            keys,
            current,
            miss_ids,
            miss_dst,
            output,
            lru,
            order,
            free_counts,
            miss_counts,
            dest,
            global_keys,
            global_owners,
        ) = arrays
        b = Int64(cute.arch.block_idx()[0])
        tid = cute.arch.thread_idx()[0]
        r = Int64(rids[b])
        smem = utils.SmemAllocator()
        scan = smem.allocate_tensor(Int32, cute.make_layout(32), byte_alignment=16)
        if cutlass.const_expr(self.shared):
            cur_smem = smem.allocate_tensor(
                Int64, cute.make_layout(self.q), byte_alignment=16
            )
            if cutlass.const_expr(self.ring_t > 0):
                ring_table = smem.allocate_tensor(
                    Int64, cute.make_layout(self.ring_t), byte_alignment=16
                )
            table = smem.allocate_tensor(
                Int64, cute.make_layout(self.t), byte_alignment=16
            )
            pos_cache = smem.allocate_tensor(
                Uint16, cute.make_layout(self.n), byte_alignment=16
            )
        else:
            table = cute.make_tensor(
                global_keys.iterator + b * self.t, cute.make_layout(self.t)
            )
            owners = cute.make_tensor(
                global_owners.iterator + b * self.t, cute.make_layout(self.t)
            )
        for i in range(tid, self.n, 1024):
            miss_ids[b * self.n + i] = -1
            miss_dst[b * self.n + i] = -1
            output[b * self.n + i] = -1
            dest[b * self.n + i] = _MAX_I64
        if tid == 0:
            free_counts[b] = 0
            miss_counts[b] = 0
        if r > 0:
            if cutlass.const_expr(self.shared):
                for qi in range(tid, self.q, 1024):
                    cur_smem[qi] = current[b * self.q + qi]
                if cutlass.const_expr(self.ring_t > 0):
                    for i in range(tid, self.ring_t, 1024):
                        ring_table[i] = 0
                for i in range(tid, self.t, 1024):
                    table[i] = 0
            else:
                for i in range(tid, self.t, 1024):
                    table[i] = -1
                    owners[i] = 2147483647
            cute.arch.sync_threads()
            if cutlass.const_expr(self.shared and (self.ring_t > 0)):
                for slot in range(self.h + tid, self.s, 1024):
                    tag = Int64(keys[r * self.s + slot])
                    if tag > 0:
                        if tag >= (1 << 47):
                            fail()
                        packed_ring = (tag << 16) | Int64(slot - self.h)
                        rpos = bucket(tag, self.ring_t)
                        rprobes = Int32(0)
                        ractive = True
                        while ractive and rprobes < self.ring_t:
                            old = cute.arch.atomic_cas(
                                ring_table.iterator + rpos,
                                cmp=Int64(0),
                                val=packed_ring,
                                sem="relaxed",
                                scope="cta",
                            )
                            if (old >> 16) == tag:
                                if packed_ring < old:
                                    cute.arch.atomic_min(
                                        ring_table.iterator + rpos,
                                        packed_ring,
                                        sem="relaxed",
                                        scope="cta",
                                    )
                            ractive = (old != 0) and ((old >> 16) != tag)
                            if ractive:
                                rpos = next_pos(rpos, self.ring_t)
                            rprobes += 1
                        if ractive:
                            fail()
                cute.arch.sync_threads()
            for i in range(tid, self.n, 1024):
                g = Int64(selected[b * self.n + i])
                pos = Int32(65535)
                if g > 0:
                    ring_rel = Int32(-1)
                    if cutlass.const_expr(self.shared and (self.ring_t > 0)):
                        ring_rel = lookup_packed(ring_table, g, self.ring_t)
                    if ring_rel >= 0:
                        output[b * self.n + i] = output.element_type(
                            r * self.s + self.h + ring_rel
                        )
                    else:
                        pos = bucket(g, self.t)
                        probes = Int32(0)
                        active = True
                        if cutlass.const_expr(self.shared):
                            if g >= (1 << 47):
                                fail()
                            packed = (g << 16) | Int64(i)
                        while active and probes < self.t:
                            if cutlass.const_expr(self.shared):
                                old = cute.arch.atomic_cas(
                                    table.iterator + pos,
                                    cmp=Int64(0),
                                    val=packed,
                                    sem="relaxed",
                                    scope="cta",
                                )
                                if (old >> 16) == g:
                                    if packed < old:
                                        cute.arch.atomic_min(
                                            table.iterator + pos,
                                            packed,
                                            sem="relaxed",
                                            scope="cta",
                                        )
                                active = (old != 0) and ((old >> 16) != g)
                            else:
                                old = cute.arch.atomic_cas(
                                    table.iterator + pos,
                                    cmp=Int64(-1),
                                    val=g,
                                    sem="relaxed",
                                    scope="cta",
                                )
                                if (old == -1) or (old == g):
                                    cute.arch.atomic_min(
                                        owners.iterator + pos,
                                        Int32(i),
                                        sem="relaxed",
                                        scope="cta",
                                    )
                                    active = False
                            if active:
                                pos = next_pos(pos, self.t)
                            probes += 1
                        if active:
                            fail()
                if cutlass.const_expr(self.shared):
                    pos_cache[i] = Uint16(pos)
            cute.arch.sync_threads()
            free = Int32(0)
            # Keep exactly the existing reverse-free / forward-protected layout.
            for start in range(0, self.h, 1024):
                j = start + tid
                slot = Int32(0)
                protect = False
                if j < self.h:
                    slot = lru[r * self.h + j]
                    tag = keys[r * self.s + slot]
                    owner = Int32(-1)
                    if cutlass.const_expr(self.shared):
                        owner = lookup_packed(table, tag, self.t)
                    else:
                        pos = lookup(table, tag, self.t)
                        if pos >= 0:
                            owner = owners[pos]
                    protect = owner >= 0
                    if protect:
                        cute.arch.atomic_min(
                            dest.iterator + b * self.n + owner,
                            Int64(r * self.s + slot) | Int64(_ORDINARY_FLAG),
                            sem="relaxed",
                            scope="cta",
                        )
                    for qi in cutlass.range_constexpr(self.q):
                        if cutlass.const_expr(self.shared):
                            protect = protect or (cur_smem[qi] == r * self.s + slot)
                        else:
                            protect = protect or (
                                current[b * self.q + qi] == r * self.s + slot
                            )
                is_free = Int32((j < self.h) and not protect)
                rank, total = block_prefix(is_free, scan)
                if j < self.h:
                    if protect:
                        order[b * self.h + j - free - rank] = slot
                    else:
                        order[b * self.h + self.h - 1 - free - (rank - 1)] = slot
                free += total
            if cutlass.const_expr(not (self.shared and (self.ring_t > 0))):
                for slot in range(self.h + tid, self.s, 1024):
                    tag = keys[r * self.s + slot]
                    owner = Int32(-1)
                    if cutlass.const_expr(self.shared):
                        owner = lookup_packed(table, tag, self.t)
                    else:
                        pos = lookup(table, tag, self.t)
                        if pos >= 0:
                            owner = owners[pos]
                    if owner >= 0:
                        cute.arch.atomic_min(
                            dest.iterator + b * self.n + owner,
                            Int64(r * self.s + slot),
                            sem="relaxed",
                            scope="cta",
                        )
            cute.arch.sync_threads()
            misses = Int32(0)
            for start in range(0, self.n, 1024):
                i = start + tid
                g = Int64(-1)
                missing = False
                if i < self.n:
                    owner = Int32(-1)
                    if cutlass.const_expr(self.shared):
                        pos = Int32(pos_cache[i])
                        if pos != 65535:
                            packed = table[pos]
                            g = packed >> 16
                            owner = Int32(packed & 65535)
                    else:
                        g = Int64(selected[b * self.n + i])
                        if g > 0:
                            pos = lookup(table, g, self.t)
                            owner = owners[pos]
                    missing = (owner == i) and (dest[b * self.n + i] == _MAX_I64)
                rank, total = block_prefix(Int32(missing), scan)
                if missing:
                    ordinal = misses + rank - 1
                    miss_ids[b * self.n + ordinal] = g
                    miss_dst[b * self.n + ordinal] = Int64(i)
                misses += total
            # Validate the whole union before publishing any tag/LRU changes.
            if misses > free:
                fail()
            if tid == 0:
                free_counts[b] = free
                miss_counts[b] = misses
            cute.arch.sync_threads()
            for ordinal in range(tid, misses, 1024):
                g = miss_ids[b * self.n + ordinal]
                owner = miss_dst[b * self.n + ordinal]
                slot = order[b * self.h + self.h - 1 - ordinal]
                d = r * self.s + slot
                keys[d] = g
                miss_dst[b * self.n + ordinal] = d
                dest[b * self.n + owner] = d
            cute.arch.sync_threads()
            for i in range(tid, self.n, 1024):
                owner = Int32(-1)
                if cutlass.const_expr(self.shared):
                    pos = Int32(pos_cache[i])
                    if pos != 65535:
                        owner = Int32(table[pos] & 65535)
                else:
                    g = Int64(selected[b * self.n + i])
                    if g > 0:
                        pos = lookup(table, g, self.t)
                        owner = owners[pos]
                if owner >= 0:
                    # The bound runtime hot pool fits attention's int32 read ABI;
                    # write destinations and replacement scratch remain int64.
                    output[b * self.n + i] = output.element_type(
                        dest[b * self.n + owner] & Int64(_DEST_MASK)
                    )
            for j in range(tid, self.h, 1024):
                source = Int32(0)
                if j < free - misses:
                    source = self.h - 1 - (j + misses)
                elif j < free:
                    source = self.h - 1 - (j - (free - misses))
                else:
                    source = j - free
                lru[r * self.h + j] = order[b * self.h + source]


@cute.jit
def _host_page_and_row(
    g: Int64,
    page_tokens: cutlass.Constexpr,
    page_shift: Int32,
    page_mask: Int32,
):
    if cutlass.const_expr((page_tokens & (page_tokens - 1)) == 0):
        return g >> Int64(page_shift), g & Int64(page_mask)
    else:
        return g // Int64(page_tokens), g % Int64(page_tokens)


class CopyRows:
    def __init__(self, row_units, writeback, bypass_16b, page_tokens):
        self.row = row_units
        self.writeback = writeback
        self.bypass_16b = bypass_16b
        self.page_tokens = page_tokens

    @cute.jit
    def __call__(
        self,
        host_arg,
        dev_arg,
        src: cute.Pointer,
        dst: cute.Pointer,
        n: Int32,
        page_shift: Int32,
        page_mask: Int32,
        host_page_stride: Int64,
        stream: cuda.CUstream,
    ):
        src_t = cute.make_tensor(src, cute.make_layout(_MAX_I64))
        dst_t = cute.make_tensor(dst, cute.make_layout(_MAX_I64))
        if cutlass.const_expr(self.bypass_16b):
            self.copy_rows_16b(
                host_arg,
                dev_arg,
                src_t,
                dst_t,
                page_shift,
                page_mask,
                host_page_stride,
            ).launch(grid=(n, 1, 1), block=(128, 1, 1), stream=stream)
        else:
            host_t = cute.make_tensor(host_arg, cute.make_layout(_MAX_I64))
            dev_t = cute.make_tensor(dev_arg, cute.make_layout(_MAX_I64))
            self.copy_rows(
                (host_t, dev_t, src_t, dst_t),
                page_shift,
                page_mask,
                host_page_stride,
            ).launch(grid=(n, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def copy_rows_16b(
        self,
        host_base: Int64,
        dev_base: Int64,
        src: cute.Tensor,
        dst: cute.Tensor,
        page_shift: Int32,
        page_mask: Int32,
        host_page_stride_bytes: Int64,
    ):
        row = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        g, d = Int64(src[row]), Int64(dst[row])
        if (g > 0) and (d >= 0):
            row_bytes = Int64(self.row) * 16
            page_id, row_in_page = _host_page_and_row(
                g, self.page_tokens, page_shift, page_mask
            )
            h_row = (
                host_base + page_id * host_page_stride_bytes + row_in_page * row_bytes
            )
            d_row = dev_base + d * row_bytes
            for col in range(tid, self.row, 128):
                off = Int64(col) * 16
                if cutlass.const_expr(self.writeback):
                    _copy_d2h_16b(d_row + off, h_row + off)
                else:
                    _copy_h2d_16b(h_row + off, d_row + off)

    @cute.kernel
    def copy_rows(
        self,
        args: tuple,
        page_shift: Int32,
        page_mask: Int32,
        host_page_stride_units: Int64,
    ):
        host, device, src, dst = args
        row = cute.arch.block_idx()[0]
        tid = cute.arch.thread_idx()[0]
        g, d = Int64(src[row]), Int64(dst[row])
        if (g > 0) and (d >= 0):
            page_id, row_in_page = _host_page_and_row(
                g, self.page_tokens, page_shift, page_mask
            )
            h_base = page_id * host_page_stride_units + row_in_page * Int64(self.row)
            d_base = d * Int64(self.row)
            for col in range(tid, self.row, 128):
                h = h_base + col
                v = d_base + col
                if cutlass.const_expr(self.writeback):
                    host[h] = device[v]
                else:
                    device[v] = host[h]


_PERSISTENT_CTAS_PER_REQ = 8
_WARPS_PER_CTA = 4
_PERSISTENT_WARPS_PER_REQ = _PERSISTENT_CTAS_PER_REQ * _WARPS_PER_CTA


class CopyRowsCompacted:
    """Persistent-grid Host->GPU copy over compacted per-request miss lists."""

    def __init__(self, row_units, width, bypass_16b, page_tokens):
        self.row = row_units
        self.width = width
        self.bypass_16b = bypass_16b
        self.page_tokens = page_tokens

    @cute.jit
    def __call__(
        self,
        host_arg,
        dev_arg,
        src: cute.Pointer,
        dst: cute.Pointer,
        counts: cute.Pointer,
        batch: Int32,
        page_shift: Int32,
        page_mask: Int32,
        host_page_stride: Int64,
        stream: cuda.CUstream,
    ):
        meta = tuple(
            cute.make_tensor(p, cute.make_layout(_MAX_I64)) for p in (src, dst, counts)
        )
        if cutlass.const_expr(self.bypass_16b):
            self.copy_rows_compacted_16b(
                host_arg,
                dev_arg,
                meta,
                page_shift,
                page_mask,
                host_page_stride,
            ).launch(
                grid=(batch, _PERSISTENT_CTAS_PER_REQ, 1),
                block=(_WARPS_PER_CTA * 32, 1, 1),
                stream=stream,
            )
        else:
            host_t = cute.make_tensor(host_arg, cute.make_layout(_MAX_I64))
            dev_t = cute.make_tensor(dev_arg, cute.make_layout(_MAX_I64))
            self.copy_rows_compacted(
                (host_t, dev_t, *meta),
                page_shift,
                page_mask,
                host_page_stride,
            ).launch(
                grid=(batch, _PERSISTENT_CTAS_PER_REQ, 1),
                block=(_WARPS_PER_CTA * 32, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def copy_rows_compacted_16b(
        self,
        host_base: Int64,
        dev_base: Int64,
        meta: tuple,
        page_shift: Int32,
        page_mask: Int32,
        host_page_stride_bytes: Int64,
    ):
        src, dst, counts = meta
        b = Int64(cute.arch.block_idx()[0])
        cnt = Int32(counts[b])
        if cnt > 0:
            cta = cute.arch.block_idx()[1]
            tid = cute.arch.thread_idx()[0]
            warp = tid // 32
            lane = tid % 32
            base = b * self.width
            row_bytes = Int64(self.row) * 16
            for k in range(cta * _WARPS_PER_CTA + warp, cnt, _PERSISTENT_WARPS_PER_REQ):
                g, d = Int64(src[base + k]), Int64(dst[base + k])
                if (g > 0) and (d >= 0):
                    page_id, row_in_page = _host_page_and_row(
                        g, self.page_tokens, page_shift, page_mask
                    )
                    h_row = (
                        host_base
                        + page_id * host_page_stride_bytes
                        + row_in_page * row_bytes
                    )
                    d_row = dev_base + d * row_bytes
                    for col in range(lane, self.row, 32):
                        off = Int64(col) * 16
                        _copy_h2d_16b(h_row + off, d_row + off)

    @cute.kernel
    def copy_rows_compacted(
        self,
        args: tuple,
        page_shift: Int32,
        page_mask: Int32,
        host_page_stride_units: Int64,
    ):
        host, device, src, dst, counts = args
        b = Int64(cute.arch.block_idx()[0])
        cnt = Int32(counts[b])
        if cnt > 0:
            cta = cute.arch.block_idx()[1]
            tid = cute.arch.thread_idx()[0]
            warp = tid // 32
            lane = tid % 32
            base = b * self.width
            for k in range(cta * _WARPS_PER_CTA + warp, cnt, _PERSISTENT_WARPS_PER_REQ):
                g, d = Int64(src[base + k]), Int64(dst[base + k])
                if (g > 0) and (d >= 0):
                    page_id, row_in_page = _host_page_and_row(
                        g, self.page_tokens, page_shift, page_mask
                    )
                    h_base = page_id * host_page_stride_units + row_in_page * Int64(
                        self.row
                    )
                    d_base = d * Int64(self.row)
                    for col in range(lane, self.row, 32):
                        device[d_base + col] = host[h_base + col]


class RowMetadata:
    def __init__(self, mode, hot, stride, queries, cyclic):
        self.mode, self.h, self.s, self.q, self.c = mode, hot, stride, queries, cyclic

    @cute.jit
    def __call__(self, ptrs: tuple, n: Int32, extra: tuple, stream: cuda.CUstream):
        arrays = tuple(cute.make_tensor(p, cute.make_layout(_MAX_I64)) for p in ptrs)
        self.row_metadata(arrays, n, extra).launch(
            grid=(n // 256 + (n % 256 != 0), 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def row_metadata(self, arrays: tuple, n: Int32, extra: tuple):
        i = cute.arch.block_idx()[0] * 256 + cute.arch.thread_idx()[0]
        if i < n:
            if cutlass.const_expr(self.mode == "current"):
                rids, positions, full, keys, out = arrays
                r, p, g = Int64(rids[i // self.q]), Int32(positions[i]), Int64(full[i])
                d = Int64(0)
                if cutlass.const_expr(self.c > 0):
                    d = r * self.s + self.h + p % self.c
                else:
                    if p < self.h:
                        d = r * self.s + p
                    else:
                        d = r * self.s + self.h + i % self.q
                if g > 0:
                    keys[d] = g
                    out[i] = d
                else:
                    out[i] = 0
            elif cutlass.const_expr(self.mode == "accepted"):
                full, accepted, out = arrays
                g = Int64(-1)
                if i % self.q < accepted[i // self.q]:
                    g = full[i]
                out[i] = g
            elif cutlass.const_expr(self.mode == "reset_all"):
                arrays[0][i] = i % self.h
            elif cutlass.const_expr(self.mode == "reset"):
                rids, lru = arrays
                lru[Int64(rids[i // self.h]) * self.h + i % self.h] = i % self.h
            elif cutlass.const_expr(self.mode == "mark_seeded"):
                rids, seeded = arrays
                r = rids[i]
                if r > 0:
                    seeded[r] = 1
            elif cutlass.const_expr(self.mode == "seed_locations"):
                table, positions, requests, history, hot_rows = arrays
                table_stride, table_width, page_size = extra
                b, index = i // (self.h + self.c), i % (self.h + self.c)
                length = max(Int32(positions[b * self.q]), 0)
                r = Int64(requests[b])
                token, slot = Int32(index), Int32(index)
                valid = False
                if cutlass.const_expr(self.c > 0):
                    tail = min(length, self.c - self.q)
                    ordinary = Int32(0)
                    if length < self.h:
                        ordinary = length - tail
                    if index >= self.h:
                        token = length - tail + index - self.h
                        slot = self.h + token % self.c
                        valid = index - self.h < tail
                    else:
                        valid = index < ordinary
                else:
                    valid = (length < self.h) and (token < length)
                page_index = token // page_size
                full = Int64(-1)
                if valid and (page_index >= 0) and (page_index < table_width):
                    page = table[Int64(b) * table_stride + page_index]
                    if page > 0:
                        full = Int64(page) * page_size + token % page_size
                history[i] = full
                d = Int64(-1)
                if full > 0:
                    d = r * self.s + slot
                hot_rows[i] = d


class SeedRows:
    """Persistent-grid seed copy with immediate early exit for seeded requests."""

    def __init__(self, row_units, bypass_16b, page_tokens):
        self.row = row_units
        self.bypass_16b = bypass_16b
        self.page_tokens = page_tokens

    @cute.jit
    def __call__(
        self,
        host_arg,
        dev_arg,
        meta_ptrs: tuple,
        batch: Int32,
        width: Int32,
        page_shift: Int32,
        page_mask: Int32,
        host_page_stride: Int64,
        stream: cuda.CUstream,
    ):
        meta = tuple(cute.make_tensor(p, cute.make_layout(_MAX_I64)) for p in meta_ptrs)
        if cutlass.const_expr(self.bypass_16b):
            self.seed_rows_16b(
                host_arg,
                dev_arg,
                meta,
                width,
                page_shift,
                page_mask,
                host_page_stride,
            ).launch(
                grid=(batch, _PERSISTENT_CTAS_PER_REQ, 1),
                block=(_WARPS_PER_CTA * 32, 1, 1),
                stream=stream,
            )
        else:
            host_t = cute.make_tensor(host_arg, cute.make_layout(_MAX_I64))
            dev_t = cute.make_tensor(dev_arg, cute.make_layout(_MAX_I64))
            self.seed_rows(
                (host_t, dev_t, *meta),
                width,
                page_shift,
                page_mask,
                host_page_stride,
            ).launch(
                grid=(batch, _PERSISTENT_CTAS_PER_REQ, 1),
                block=(_WARPS_PER_CTA * 32, 1, 1),
                stream=stream,
            )

    @cute.kernel
    def seed_rows_16b(
        self,
        host_base: Int64,
        dev_base: Int64,
        meta: tuple,
        width: Int32,
        page_shift: Int32,
        page_mask: Int32,
        host_page_stride_bytes: Int64,
    ):
        keys, seeded, rids, full, hot = meta
        b = Int64(cute.arch.block_idx()[0])
        r = Int64(rids[b])
        if (r > 0) and (seeded[r] == 0):
            cta = cute.arch.block_idx()[1]
            tid = cute.arch.thread_idx()[0]
            warp = tid // 32
            lane = tid % 32
            base = b * Int64(width)
            row_bytes = Int64(self.row) * 16
            for s in range(
                cta * _WARPS_PER_CTA + warp, width, _PERSISTENT_WARPS_PER_REQ
            ):
                g, d = Int64(full[base + s]), Int64(hot[base + s])
                if (g > 0) and (d >= 0):
                    page_id, row_in_page = _host_page_and_row(
                        g, self.page_tokens, page_shift, page_mask
                    )
                    h_row = (
                        host_base
                        + page_id * host_page_stride_bytes
                        + row_in_page * row_bytes
                    )
                    d_row = dev_base + d * row_bytes
                    for col in range(lane, self.row, 32):
                        off = Int64(col) * 16
                        _copy_h2d_16b(h_row + off, d_row + off)
                    if lane == 0:
                        keys[d] = g

    @cute.kernel
    def seed_rows(
        self,
        arrays: tuple,
        width: Int32,
        page_shift: Int32,
        page_mask: Int32,
        host_page_stride_units: Int64,
    ):
        host, device, keys, seeded, rids, full, hot = arrays
        b = Int64(cute.arch.block_idx()[0])
        r = Int64(rids[b])
        if (r > 0) and (seeded[r] == 0):
            cta = cute.arch.block_idx()[1]
            tid = cute.arch.thread_idx()[0]
            warp = tid // 32
            lane = tid % 32
            base = b * Int64(width)
            for s in range(
                cta * _WARPS_PER_CTA + warp, width, _PERSISTENT_WARPS_PER_REQ
            ):
                g, d = Int64(full[base + s]), Int64(hot[base + s])
                if (g > 0) and (d >= 0):
                    page_id, row_in_page = _host_page_and_row(
                        g, self.page_tokens, page_shift, page_mask
                    )
                    h_base = page_id * host_page_stride_units + row_in_page * Int64(
                        self.row
                    )
                    d_base = d * Int64(self.row)
                    for col in range(lane, self.row, 32):
                        device[d_base + col] = host[h_base + col]
                    if lane == 0:
                        keys[d] = g
