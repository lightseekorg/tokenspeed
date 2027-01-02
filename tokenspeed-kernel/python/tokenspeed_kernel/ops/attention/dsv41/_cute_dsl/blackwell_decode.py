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

"""CuTe DSL paged attention with 16 query heads on the MMA N axis."""

from functools import cache

import cutlass
import cutlass.utils.blackwell_helpers as sm100
import torch
from cuda.bindings.driver import CUstream
from cutlass import BFloat16, Float32, Int16, Int32, Int64, Uint8, Uint32, cute
from cutlass._mlir.dialects import nvvm
from cutlass.cute.nvgpu import OperandMajorMode, tcgen05
from cutlass.cute.runtime import make_ptr
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.memory import SmemAllocator
from tokenspeed_kernel.platform import pdl_enabled
from tokenspeed_kernel.thirdparty.cute_dsl.conversion import (
    cvt_e4m3x2_bf16x2,
    cvt_fp4x8_e2m1_bf16x8,
    mul_bf16x2,
)
from tokenspeed_kernel.thirdparty.cute_dsl.primitives import (
    fma2,
    load_words,
    mul2,
    mx_exponent,
    mx_rescale,
    pack_fp8,
    store_words,
)
from tokenspeed_kernel.thirdparty.flash_mla import INTERLEAVED_KV


@dsl_user_op
def _after_sync(*, loc=None, ip=None):
    nvvm.tcgen05_fence(nvvm.Tcgen05FenceKind.AFTER_THREAD_SYNC, loc=loc, ip=ip)


@cute.jit
def _read(ptr, offset):
    return cute.make_tensor(ptr + offset, cute.make_layout(1))[0]


@cute.jit
def _write(ptr, offset, value):
    view = cute.make_tensor(ptr + offset, cute.make_layout(1))
    view[0] = value


@cute.jit
def _kv_tile(
    cache,
    slots,
    lens,
    stride,
    ids_stride,
    pages,
    row,
    tile,
    smem,
    mask,
    tid,
    fp4: cutlass.Constexpr,
):
    width = 256 if cutlass.const_expr(fp4) else 512
    nscale = 32 if cutlass.const_expr(fp4) else 16
    length = _read(lens, row)
    # Four lanes per row let each warp gather eight independent rows.
    # Split the 512 channels into eight 128-byte swizzled shared tiles.
    lane0 = tid % 4
    for i in cutlass.range_constexpr(2):
        r = tid // 4 + 32 * i
        at = Int64(tile) * 64 + r
        slot = _read(slots, row * ids_stride + at)
        valid = (at < length) & (slot >= 0) & ((slot >> 6) < pages)
        base = cache + Int64(slot >> 6) * stride
        if lane0 == 0:
            mask[r] = Int32(valid)
        if cutlass.const_expr(INTERLEAVED_KV):
            values = base + (slot & 63) * (width + nscale)
            scales = values + width
        else:
            values = base + (slot & 63) * width
            scales = base + 64 * width + (slot & 63) * nscale
        for chunk in cutlass.range_constexpr(8):
            lane = lane0 + 4 * chunk
            # Each thread fills two adjacent eight-channel chunks of one SW128 box.
            dest = smem + chunk * 4096 + r * 64
            sf = Int32(0)
            if valid:
                if cutlass.const_expr(fp4):
                    sf = Int32(_read(scales, lane))
                else:
                    sf = Int32(_read(scales, lane // 2))
            if cutlass.const_expr(fp4):
                factor = cvt_e4m3x2_bf16x2(Int16(sf * 257))
            else:
                exp = (sf << 7) if sf != 0 else Int32(64)
                factor = exp | (exp << 16)
            raw = cute.make_rmem_tensor((2 if cutlass.const_expr(fp4) else 4,), Int32)
            raw.fill(0)
            if valid:
                if cutlass.const_expr(fp4):
                    packed = load_words(
                        values + lane * 8, count=2, mutable=True, cache_policy=""
                    )
                    for v in cutlass.range_constexpr(2):
                        raw[v] = Int32(packed[v])
                else:
                    packed = load_words(
                        values + lane * 16, count=4, mutable=True, cache_policy=""
                    )
                    for v in cutlass.range_constexpr(4):
                        raw[v] = Int32(packed[v])
            for z in cutlass.range_constexpr(2):
                if cutlass.const_expr(fp4):
                    vec = cvt_fp4x8_e2m1_bf16x8(raw[z])
                else:
                    vec = [
                        cvt_e4m3x2_bf16x2(Int16(raw[2 * z + j // 2] >> ((j % 2) * 16)))
                        for j in range(4)
                    ]
                scaled = [mul_bf16x2(vec[j], factor) for j in range(4)]
                offset = ((2 * lane0 + z) ^ (r % 8)) * 8
                store_words(dest + offset, scaled, shared=True)


@cute.jit
def _mma(mma, a, b, c, accumulate: cutlass.Constexpr):
    for ki in cutlass.range_constexpr(cute.size(a, mode=[2])):
        mma.set(tcgen05.Field.ACCUMULATE, accumulate or ki != 0)
        cute.gemm(mma, c, a[None, None, ki], b[None, None, ki], c)


class H16Kernel:
    def __init__(self, pdl, count):
        self.pdl = pdl
        self.count = count

    @cute.jit
    def __call__(
        self,
        Q: cute.Pointer,
        Sw: cute.Pointer,
        Si: cute.Pointer,
        Sl: cute.Pointer,
        G: cute.Pointer,
        Gi: cute.Pointer,
        Gl: cute.Pointer,
        Part: cute.Pointer,
        Stat: cute.Pointer,
        rows: Int32,
        tiles: Int32,
        sw_tiles: Int32,
        scale: Float32,
        qs: Int64,
        qh: Int64,
        ss: Int64,
        si: Int64,
        sp: Int64,
        gs: Int64,
        gi: Int64,
        gp: Int64,
        sink: cute.Pointer,
        codes: cute.Pointer,
        scales: cute.Pointer,
        pos: cute.Pointer,
        freq: cute.Pointer,
        aligned: Int32,
        pstride: Int64,
        fstride: Int64,
        maxpos: Int32,
        stream: CUstream,
    ):
        # Both MMAs put the head axis on N. K and V are transposed
        # views of one decoded tile, so we never reread the cache for PV.
        qk = sm100.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            OperandMajorMode.K,
            OperandMajorMode.K,
            Float32,
            tcgen05.CtaGroup.ONE,
            (64, 16),
        )
        pv = sm100.make_trivial_tiled_mma(
            BFloat16,
            BFloat16,
            OperandMajorMode.MN,
            OperandMajorMode.K,
            Float32,
            tcgen05.CtaGroup.ONE,
            (128, 16),
        )
        kl = sm100.make_smem_layout_a(qk, (64, 16, 512), BFloat16, 1)
        ql = sm100.make_smem_layout_b(qk, (64, 16, 512), BFloat16, 1)
        vl = sm100.make_smem_layout_a(pv, (512, 16, 64), BFloat16, 1)
        pl = sm100.make_smem_layout_b(pv, (512, 16, 64), BFloat16, 1)

        @cute.struct
        class Shared:
            kv: cute.struct.Align[cute.struct.MemRange[BFloat16, 64 * 512], 1024]
            q: cute.struct.Align[cute.struct.MemRange[BFloat16, 16 * 512], 1024]
            p: cute.struct.Align[cute.struct.MemRange[BFloat16, 16 * 64], 1024]
            scores: cute.struct.MemRange[Float32, 16 * 66]
            valid: cute.struct.MemRange[Int32, 64]
            bar: cute.struct.MemRange[Int64, 1]
            tbase: Int32

        self._h16_split_cute(
            qk,
            pv,
            kl,
            ql,
            vl,
            pl,
            Shared,
            Q,
            Sw,
            Si,
            Sl,
            G,
            Gi,
            Gl,
            Part,
            Stat,
            tiles,
            sw_tiles,
            scale,
            qs,
            qh,
            ss,
            si,
            sp,
            gs,
            gi,
            gp,
        ).launch(grid=(rows, tiles, 1), block=(128, 1, 1), stream=stream)
        self._h16_reduce_cute(
            Part,
            Stat,
            sink,
            codes,
            scales,
            pos,
            freq,
            rows,
            aligned,
            pstride,
            fstride,
            maxpos,
            tiles,
        ).launch(
            grid=(64, aligned, 1), block=(32, 1, 1), stream=stream, use_pdl=self.pdl
        )

    @cute.kernel
    def _h16_split_cute(
        self,
        qk: cute.TiledMma,
        pv: cute.TiledMma,
        kl: cute.ComposedLayout,
        ql: cute.ComposedLayout,
        vl: cute.ComposedLayout,
        pl: cute.ComposedLayout,
        Shared: cutlass.Constexpr,
        Q: cute.Pointer,
        Sw: cute.Pointer,
        Si: cute.Pointer,
        Sl: cute.Pointer,
        G: cute.Pointer,
        Gi: cute.Pointer,
        Gl: cute.Pointer,
        Part: cute.Pointer,
        Stat: cute.Pointer,
        tiles: Int32,
        sw_tiles: Int32,
        scale: Float32,
        qs: Int64,
        qh: Int64,
        ss: Int64,
        si: Int64,
        sp: Int64,
        gs: Int64,
        gi: Int64,
        gp: Int64,
    ):
        tid, _, _ = cute.arch.thread_idx()
        row32, tile, _ = cute.arch.block_idx()
        row = Int64(row32)
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        buf = SmemAllocator().allocate(Shared)
        bar = buf.bar.data_ptr()
        if tid == 0:
            cute.arch.mbarrier_init(bar, 1)
        cute.arch.mbarrier_init_fence()
        if warp == 0:
            cute.arch.alloc_tmem(64, buf.tbase.ptr)
            cute.arch.relinquish_tmem_alloc_permit()
        t = qk.get_slice(0)
        u = pv.get_slice(0)
        qk_coords = t.partition_C(cute.make_identity_tensor((64, 16)))
        pv_coords = u.partition_C(cute.make_identity_tensor((512, 16)))
        sK = buf.kv.get_tensor(kl.outer, swizzle=kl.inner)
        sV = buf.kv.get_tensor(vl.outer, swizzle=vl.inner)
        sQ = buf.q.get_tensor(ql.outer, swizzle=ql.inner)
        sP = buf.p.get_tensor(pl.outer, swizzle=pl.inner)
        mask = buf.valid.get_tensor(cute.make_layout(64))
        # Two extra columns put the two half-warps in different banks.
        scores = buf.scores.get_tensor(cute.make_layout((16, 64), stride=(66, 1)))
        h = tid // 8
        j = tid % 8
        for b in cutlass.range_constexpr(8):
            words = load_words(
                Q + row * qs + Int64(h) * qh + b * 64 + j * 8,
                count=4,
                mutable=True,
                cache_policy="",
            )
            store_words(
                buf.q.data_ptr() + b * 1024 + h * 64 + ((h % 8) ^ j) * 8,
                words,
                shared=True,
            )
        if tile < sw_tiles:
            _kv_tile(
                Sw, Si, Sl, ss, si, sp, row, tile, buf.kv.data_ptr(), mask, tid, False
            )
        else:
            _kv_tile(
                G,
                Gi,
                Gl,
                gs,
                gi,
                gp,
                row,
                tile - sw_tiles,
                buf.kv.data_ptr(),
                mask,
                tid,
                True,
            )
        # The merge waits on the completed partials before reading them.
        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_launch_dependents()
        cute.arch.sync_threads()
        tptr = cute.arch.retrieve_tmem_ptr(Float32, 16, buf.tbase.ptr)
        k = t.make_fragment_A(sK)[None, None, None, 0]
        q = t.make_fragment_B(sQ)[None, None, None, 0]
        c = cute.make_tensor(
            tptr, t.make_fragment_C(t.partition_shape_C((64, 16))).layout
        )
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_threads()
        if warp == 0:
            _mma(qk, k, q, c, False)
            with cute.arch.elect_one():
                tcgen05.commit(bar)
        cute.arch.mbarrier_wait(bar, 0)
        _after_sync()
        copy = tcgen05.make_tmem_copy(
            cute.make_copy_atom(
                tcgen05.copy.Ld16x32bx2Op(tcgen05.copy.Repetition(8)), Float32
            ),
            c,
        )
        cp = copy.get_slice(tid)
        src = cp.partition_S(c)
        dst = cp.partition_D(qk_coords)
        r = cute.make_rmem_tensor(dst.shape, Float32)
        cute.copy(copy, src, r)
        cute.arch.fence_view_async_tmem_load()
        for i in cutlass.range_constexpr(8):
            slot, head = dst[i]
            scores[head, slot] = (
                r[i] * scale if mask[slot] != 0 else Float32(-float("inf"))
            )
        cute.arch.sync_threads()
        x = cute.make_rmem_tensor((8,), Float32)
        for i in cutlass.range_constexpr(8):
            x[i] = scores[h, j + i * 8]
        mx = x.load().reduce(cute.ReductionOp.MAX, Float32(-float("inf")), 0)
        peak = cute.arch.warp_reduction_max(mx, threads_in_group=8)
        m = peak if peak != Float32(-float("inf")) else Float32(0)
        probs = cute.math.exp2(x.load() - m, fastmath=True)
        den = cute.arch.warp_reduction_sum(
            probs.reduce(cute.ReductionOp.ADD, Float32(0), 0), threads_in_group=8
        )
        ph = probs.to(BFloat16)
        high = buf.p.get_tensor(
            cute.make_layout((16, 64), stride=(64, 1)), swizzle=pl.inner
        )
        for i in cutlass.range_constexpr(8):
            high[h, j + i * 8] = ph[i]
        start = row * tiles + tile
        if j == 0:
            _write(Stat, start * 32 + h, m)
            _write(Stat, start * 32 + 16 + h, den)
        v = u.make_fragment_A(sV)[None, None, None, 0]
        p = u.make_fragment_B(sP)[None, None, None, 0]
        # All warps have consumed QK before we reuse its tensor memory.
        o = cute.make_tensor(
            tptr, u.make_fragment_C(u.partition_shape_C((512, 16))).layout
        )
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_threads()
        if warp == 0:
            _after_sync()
            _mma(pv, v, p, o, False)
            with cute.arch.elect_one():
                tcgen05.commit(bar)
        cute.arch.mbarrier_wait(bar, 1)
        _after_sync()
        copy_o = tcgen05.make_tmem_copy(
            cute.make_copy_atom(
                tcgen05.copy.Ld32x32bOp(tcgen05.copy.Repetition(16)), Float32
            ),
            o,
        )
        thr = copy_o.get_slice(tid)
        src_o = thr.partition_S(o)
        tgt = thr.partition_D(pv_coords)
        val = cute.make_rmem_tensor(tgt.shape, Float32)
        cute.copy(copy_o, src_o, val)
        cute.arch.fence_view_async_tmem_load()
        out = cute.make_tensor(
            Part + start * 8192, cute.make_layout((512, 16), stride=(1, 512))
        )
        for i in cutlass.range_constexpr(64):
            out[tgt[i]] = val[i]
        cute.arch.sync_threads()
        if warp == 0:
            cute.arch.dealloc_tmem(tptr, 64)

    @cute.kernel
    def _h16_reduce_cute(
        self,
        part: cute.Pointer,
        stats: cute.Pointer,
        sink: cute.Pointer,
        codes: cute.Pointer,
        scales: cute.Pointer,
        pos: cute.Pointer,
        freq: cute.Pointer,
        rows: Int32,
        aligned: Int32,
        pstride: Int64,
        fstride: Int64,
        maxpos: Int32,
        tiles: Int32,
    ):
        # One warp writes 128 channels and one packed scale word.
        # All lanes participate in the softmax, including the tail lanes.
        bid, row, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = tid % 32
        block = bid
        head = block // 4
        chunk = block % 4
        if cutlass.const_expr(self.pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
        offset = Int64(block) * aligned + row
        if row >= rows:
            if lane == 0:
                _write(scales, offset, Int32(0))
        else:
            den = Float32(0)
            peak = Float32(-float("inf"))
            if lane < tiles:
                idx = (Int64(row) * tiles + lane) * 32 + head
                den = _read(stats, idx + 16)
                peak = _read(stats, idx)
            if den == Float32(0):
                peak = Float32(-float("inf"))
            # Merge the tile maxima in log2 units. The zero-valued sink
            # belongs to the whole selection and enters the denominator once.
            logit = _read(sink, head) * Float32(1.4426950408889634)
            m = cute.arch.fmax(cute.arch.warp_reduction_max(peak), logit)
            if m == Float32(-float("inf")) or m == Float32(float("inf")):
                m = Float32(0)
            factor = cute.math.exp2(peak - m, fastmath=True)
            total = cute.arch.warp_reduction_sum(factor * den) + cute.math.exp2(
                logit - m, fastmath=True
            )
            inv = Float32(0)
            if total > Float32(0) and logit != Float32(float("inf")):
                inv = Float32(1) / total
            col = chunk * 128 + lane * 4
            base = part + (Int64(row) * tiles * 16 + head) * 512 + col
            x0, x1, x2, x3 = Float32(0), Float32(0), Float32(0), Float32(0)
            # Each lane owns four consecutive channels. The lanes holding
            # tile weights broadcast them to the entire warp. A lane past
            # the tile count has zero mass and uses a valid load address.
            for i in cutlass.range_constexpr(self.count):
                a, b, c, d = load_words(
                    base + Int64(min(i, tiles - 1)) * 8192,
                    count=4,
                    word_type="f32",
                    result_type=Float32,
                    mutable=True,
                    cache_policy="",
                )
                f = cute.arch.shuffle_sync(factor, i)
                x0, x1 = fma2((a, b), (f, f), (x0, x1))
                x2, x3 = fma2((c, d), (f, f), (x2, x3))
            val = cute.make_rmem_tensor((4,), Float32)
            x = (x0, x1, x2, x3)
            for j in cutlass.range_constexpr(4):
                val[j] = (
                    Float32(BFloat16(x[j] * inv)) if inv > Float32(0) else Float32(0)
                )
            # Match the model's BF16 rounding on both sides of inverse RoPE.
            if col >= 448:
                t = Int64(_read(pos, Int64(row) * pstride))
                if t < 0:
                    t = Int64(0)
                cute.testing.assert_(t < maxpos, "Invalid inverse RoPE position")
                # The assertion may be compiled out. Match the masked Triton
                # loads (cos=1, sin=0) by leaving an invalid row unrotated.
                if t < maxpos:
                    for j in cutlass.range_constexpr(2):
                        ix = t * fstride + (col - 448) // 2 + j
                        c = _read(freq, ix)
                        s = _read(freq, ix + 32)
                        even, odd = val[j * 2], val[j * 2 + 1]
                        a, b = mul2((even, odd), (c, c))
                        d, e = mul2((odd, even), (s, s))
                        val[j * 2] = Float32(BFloat16(a - d))
                        val[j * 2 + 1] = Float32(BFloat16(b + e))
            # Eight lanes share one UE8M0 exponent (32 values).
            mx = Float32(1.0e-4)
            for j in cutlass.range_constexpr(4):
                mx = cute.arch.fmax(mx, abs(val[j]))
            mx = cute.arch.warp_reduction_max(mx, threads_in_group=8)
            exp = mx_exponent(mx)
            factor_out = mx_rescale(exp)
            words = pack_fp8(
                (
                    val[0] * factor_out,
                    val[1] * factor_out,
                    val[2] * factor_out,
                    val[3] * factor_out,
                )
            )
            _write(
                codes,
                ((Int64(head // 8) * rows + row) * 1024 + (head % 8) * 128 + col // 4),
                words,
            )
            packed = exp
            for j in cutlass.range_constexpr(1, 4):
                packed = packed | (cute.arch.shuffle_sync(exp, 8 * j) << (8 * j))
            if lane == 0:
                _write(scales, offset, packed)


def _ptr(dtype, addr):
    return make_ptr(dtype, addr, cute.AddressSpace.gmem, assumed_align=dtype.width // 8)


@cache
def _build(index_types, count, enable_pdl, device):
    # Batch and page geometry are runtime values. Only the integer dtypes,
    # tile bucket and launch policy affect code generation on one device.
    with torch.cuda.device(device):
        return cute.compile(
            H16Kernel(enable_pdl, count),
            _ptr(BFloat16, 0),
            _ptr(Uint8, 0),
            _ptr(index_types[0], 0),
            _ptr(index_types[1], 0),
            _ptr(Uint8, 0),
            _ptr(index_types[2], 0),
            _ptr(index_types[3], 0),
            _ptr(Float32, 0),
            _ptr(Float32, 0),
            Int32(1),
            Int32(2),
            Int32(1),
            Float32(0.0625),
            *[Int64(1) for _ in range(8)],
            _ptr(Float32, 0),
            _ptr(Uint32, 0),
            _ptr(Int32, 0),
            _ptr(index_types[4], 0),
            _ptr(Float32, 0),
            Int32(4),
            Int64(1),
            Int64(64),
            Int32(1),
            CUstream(0),
        )


def launch_h16_decode(
    q,
    swa_cache,
    swa_slots,
    swa_lens,
    global_cache,
    global_slots,
    global_lens,
    sink,
    scale,
    positions,
    inverse_rope,
):
    """Run the two CuTe kernels on the current stream with graph-owned scratch."""
    rows = q.size(0)
    sw_tiles = swa_slots.size(1) // 64
    tiles = sw_tiles + global_slots.size(1) // 64
    aligned = (rows + 3) // 4 * 4
    partial = torch.empty((rows, tiles, 16, 512), dtype=torch.float32, device=q.device)
    stats = torch.empty((rows, tiles, 2, 16), dtype=torch.float32, device=q.device)
    codes = torch.empty((2, rows, 4096), dtype=torch.float8_e4m3fn, device=q.device)
    scales = torch.empty((2, 32, aligned), dtype=torch.int32, device=q.device)
    # The canonical 128 SWA plus 512 global slots fill exactly ten tiles.
    # Smaller selections share one of four power-of-two bounds.
    count = 10 if tiles == 10 else 1 << (tiles - 1).bit_length()
    idx = tuple(
        Int32 if t.dtype == torch.int32 else Int64
        for t in (swa_slots, swa_lens, global_slots, global_lens, positions)
    )
    fn = _build(idx, count, pdl_enabled(), q.device.index)
    fn(
        _ptr(BFloat16, q.data_ptr()),
        _ptr(Uint8, swa_cache.data_ptr()),
        _ptr(idx[0], swa_slots.data_ptr()),
        _ptr(idx[1], swa_lens.data_ptr()),
        _ptr(Uint8, global_cache.data_ptr()),
        _ptr(idx[2], global_slots.data_ptr()),
        _ptr(idx[3], global_lens.data_ptr()),
        _ptr(Float32, partial.data_ptr()),
        _ptr(Float32, stats.data_ptr()),
        Int32(rows),
        Int32(tiles),
        Int32(sw_tiles),
        Float32(scale * 1.4426950408889634),
        Int64(q.stride(0)),
        Int64(q.stride(1)),
        Int64(swa_cache.stride(0)),
        Int64(swa_slots.stride(0)),
        Int64(len(swa_cache)),
        Int64(global_cache.stride(0)),
        Int64(global_slots.stride(0)),
        Int64(len(global_cache)),
        _ptr(Float32, sink.data_ptr()),
        _ptr(Uint32, codes.data_ptr()),
        _ptr(Int32, scales.data_ptr()),
        _ptr(idx[4], positions.data_ptr()),
        _ptr(Float32, inverse_rope.data_ptr()),
        Int32(aligned),
        Int64(positions.stride(0)),
        Int64(inverse_rope.stride(0)),
        Int32(len(inverse_rope)),
        CUstream(torch.cuda.current_stream(q.device).cuda_stream),
    )
    return codes.transpose(0, 1), scales.permute(2, 0, 1)[:rows]
