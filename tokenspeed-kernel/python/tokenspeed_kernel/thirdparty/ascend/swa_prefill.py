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

"""Ascend SWA row transforms adapted from DeepInfer 70081482 (Apache-2.0).

The SIMD norm, interleaved RoPE and E4M3 round trip are derived from
tilelang_ops/asc/{fused_transform,kv_quant}. TokenSpeed supplies row maps
and a page-planar cache with an optional unquantized BF16 RoPE tail.
"""

import tilelang
from tile_kernels import get_num_vec_cores
from tile_kernels.quant.rstd import make_rstd_impl
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S


@tilelang.jit
def _fused_swa_rows(
    group_size,
    value_bytes,
    scale_bytes,
    eps,
    pos_dtype,
    slot_dtype,
    src_dtype,
    dst_dtype,
    cache_only,
):
    rows = T.dynamic("rows")
    out_rows = T.dynamic("out_rows")
    pages = T.dynamic("pages")
    table_rows = T.dynamic("table_rows")
    row_stride = T.dynamic("row_stride", dtype="int64")
    page_stride = T.dynamic("page_stride", dtype="int64")
    pos_stride = T.dynamic("pos_stride", dtype="int64")
    slot_stride = T.dynamic("slot_stride", dtype="int64")
    table_stride = T.dynamic("table_stride", dtype="int64")
    cores = get_num_vec_cores()
    # A pair fills one SIMD vector of per-group statistics at decode batch sizes.
    tile = 2 if cache_only else 16
    data_bytes = value_bytes + 2 * (512 - value_bytes)
    rstd = make_rstd_impl(512, eps)
    # V4 stores its last 64 channels in BF16 and preserves its existing RMS order.
    v4_decode_norm = cache_only and value_bytes < 512

    @T.macro
    def pack(even, odd):
        return T.reinterpret(
            S.vor(T.reinterpret(even, "uint16x128"), T.reinterpret(odd, "uint16x128")),
            "bfloat16x128",
        )

    # Registers hold interleaved even/odd lanes from 128 BF16 channels.
    # Only the second half of the final register pair belongs to RoPE.
    @T.macro
    def rotate(even, odd, angles):
        lanes = S.vand(S.vci(0, T.int32), S.vdup(31, T.int32))
        cos = S.vselr(angles, lanes)
        sin = S.vselr(angles, S.vadds(lanes, 32))
        re = S.alloc_var(T.float32)
        im = S.alloc_var(T.float32)
        re = S.vmul(odd, S.vneg(sin))
        S.vmula(re, even, cos)
        im = S.vmul(odd, cos)
        S.vmula(im, even, sin)
        leading = S.pset(32, "PAT_VL32")
        return S.vsel(even, re, leading), S.vsel(odd, im, leading)

    @T.macro
    def group_max(even, odd):
        maxima = S.vcgmax(S.vmax(S.vabs(even), S.vabs(odd)))
        if group_size == 32:
            e, o = S.vdintlv(maxima, maxima)
            result = S.vmax(e, o)
        else:
            lanes = T.reinterpret(S.vci(0, T.int32), "uint32x64")
            merged = S.alloc_var(T.float32)
            merged = maxima
            for i in T.unroll(2, explicit=True):
                merged = S.vmax(
                    merged, S.vselr(merged, S.vxor(lanes, S.vdup(1 << i, T.uint32)))
                )
            result = S.vselr(merged, S.vmuls(S.vand(lanes, S.vdup(1, T.uint32)), 4))
        return result

    @T.macro
    def restore(codes, inverse):
        bits = T.reinterpret(inverse, "uint16x128")
        mag = S.vand(bits, S.vdup(0x7FFF, T.uint16))
        scales = S.vsub(S.vdup(0x7F00, T.uint16), mag)
        scales = S.vsel(S.vdup(0x7F80, T.uint16), scales, S.vcmps(mag, 0, op="eq"))
        scales = S.vsel(S.vdup(0, T.uint16), scales, S.vcmps(mag, 0x7F00, op="ge"))
        even = T.reinterpret(S.vcvt(codes, T.float32, part=0), "uint32x64")
        odd = T.reinterpret(S.vcvt(codes, T.float32, part=1), "uint32x64")
        decoded = T.reinterpret(S.vor(S.vshrs(even, 16), odd), "bfloat16x128")
        return S.vmul(decoded, T.reinterpret(scales, "bfloat16x128"))

    @T.macro
    def write_rows(x, weight, positions, angles, slots, cache, out, source, target):
        with T.Kernel(cores) as core:
            x_ub = T.alloc_shared((tile, 512), T.bfloat16)
            w_ub = T.alloc_shared((512,), T.bfloat16)
            cs_ub = T.alloc_shared((tile, 64), T.float32)
            y_ub = T.alloc_shared((tile, 512), T.bfloat16)
            q_ub = T.alloc_shared((tile, 512), T.float8_e4m3fn)
            q_bytes = T.view(q_ub, (tile, 512), T.uint8)
            y_bytes = T.view(y_ub, (tile, 1024), T.uint8)
            sf_ub = T.alloc_shared((tile, 32), T.uint8)
            amax_ub = T.alloc_shared((tile, 32), T.float32)
            inv_ub = T.alloc_shared((tile, 32), T.bfloat16)
            exp_ub = T.alloc_shared((tile, 32), T.uint32)
            T.annotate_buffer_versions(
                {
                    x_ub: 2,
                    cs_ub: 2,
                    y_ub: 2,
                    q_ub: 2,
                    sf_ub: 2,
                    amax_ub: 2,
                    inv_ub: 2,
                    exp_ub: 2,
                    w_ub: 1,
                }
            )
            T.copy(weight, w_ub)
            for block in T.Persistent(
                [T.ceildiv(rows, tile)], cores, core, group_size=1, num_stages=2
            ):
                start = T.cast(block, T.int64) * tile
                count = T.min(tile, rows - start)
                for h in T.serial(count):
                    if cache_only:
                        src = start + h
                    else:
                        src = T.cast(source[start + h], T.int64)
                    pos = T.max(T.cast(positions[src], T.int64), 0)
                    T.device_assert(
                        pos < table_rows, msg="SWA position exceeds RoPE table"
                    )
                    T.copy(x[src, :], x_ub[h, :], l2_cache_ctrl="NOTALLOC_KEEP")
                    T.copy(angles[pos, :], cs_ub[h, :])
                with T.SimdVF():
                    maxima_mask = S.pset(32, "PAT_VL" + str(128 // group_size))
                    weights = S.alloc_local((8,), T.float32)
                    for p in T.unroll(4, explicit=True):
                        w = S.vld(w_ub[p * 128])
                        weights[2 * p] = S.vcvt(w, T.float32, part=0)
                        weights[2 * p + 1] = S.vcvt(w, T.float32, part=1)
                    sums = S.alloc_var(T.float32)
                    sums = S.vdup(0.0, T.float32)
                    for h in T.serial(T.uint16(count)):
                        if v4_decode_norm:
                            # Match the FP32 reduction of the V4 decode cache writer.
                            # Each pair here covers 128 contiguous BF16 channels.
                            square = S.alloc_local((8,), T.float32)
                            for p in T.unroll(4, explicit=True):
                                v = S.vld(x_ub[h, p * 128])
                                e = S.vcvt(v, T.float32, part=0)
                                o = S.vcvt(v, T.float32, part=1)
                                lo, hi = S.vintlv(e, o)
                                square[2 * p] = S.vmul(lo, lo)
                                square[2 * p + 1] = S.vmul(hi, hi)
                            even = S.vadd(
                                S.vadd(square[0], square[4]),
                                S.vadd(square[2], square[6]),
                            )
                            odd = S.vadd(
                                S.vadd(square[1], square[5]),
                                S.vadd(square[3], square[7]),
                            )
                            total = S.vadd(even, odd)
                        else:
                            # V4.1 uses the same four chains for prefill and decode.
                            accum = S.alloc_local((4,), T.float32)
                            for a in T.unroll(4, explicit=True):
                                accum[a] = S.vdup(0.0, T.float32)
                            for p in T.unroll(4, explicit=True):
                                v = S.vld(x_ub[h, p * 128])
                                e = S.vcvt(v, T.float32, part=0)
                                o = S.vcvt(v, T.float32, part=1)
                                S.vmula(accum[(2 * p) % 4], e, e)
                                S.vmula(accum[(2 * p + 1) % 4], o, o)
                            for a in T.unroll(1, 4, explicit=True):
                                accum[0] = S.vadd(accum[0], accum[a])
                            total = accum[0]
                        sums = S.vsel(
                            S.vdupv(S.vcadd(total)),
                            sums,
                            S.vcmps(S.vci(0, T.int32), h, op="eq"),
                        )
                    if v4_decode_norm:
                        root = S.vsqrt(S.vadds(S.vmuls(sums, 1.0 / 512), eps))
                        inv_rms = S.vdiv(
                            S.vdup(1.0, T.float32), root, precision="exact"
                        )
                    else:
                        inv_rms = rstd(sums)
                    for h in T.serial(T.uint16(count)):
                        inv = S.vselr(inv_rms, S.vdup(h, T.uint32))
                        for p in T.unroll(4, explicit=True):
                            v = S.vld(x_ub[h, p * 128])
                            e = S.alloc_var(T.bfloat16)
                            o = S.alloc_var(T.bfloat16)
                            e = S.vcvt(
                                S.vmul(
                                    S.vmul(S.vcvt(v, T.float32, part=0), inv),
                                    weights[2 * p],
                                ),
                                T.bfloat16,
                                part=0,
                            )
                            o = S.vcvt(
                                S.vmul(
                                    S.vmul(S.vcvt(v, T.float32, part=1), inv),
                                    weights[2 * p + 1],
                                ),
                                T.bfloat16,
                                part=1,
                            )
                            if p == 3:
                                re, im = rotate(
                                    S.vcvt(e, T.float32, part=0),
                                    S.vcvt(o, T.float32, part=1),
                                    S.vld(cs_ub[h, 0]),
                                )
                                e = S.vcvt(re, T.bfloat16, part=0)
                                o = S.vcvt(im, T.bfloat16, part=1)
                            S.vsts(x_ub[h, p * 128], pack(e, o))
                            maxima = group_max(
                                S.vcvt(e, T.float32, part=0),
                                S.vcvt(o, T.float32, part=1),
                            )
                            S.vsts(
                                amax_ub[h, p * 8],
                                maxima,
                                maxima_mask,
                                extent=8,
                            )
                with T.SimdVF():
                    quant_mask = S.pset(32)
                    scale_mask = S.pset(32, "PAT_VL" + str(scale_bytes))
                    prefix_mask = S.pset(16, "PAT_VL64")
                    for i in T.serial(T.uint16(T.ceildiv(count * 32, 64))):
                        amax = S.vmaxs(S.vld(amax_ub[(i * 64) // 32, 0]), 1.0e-4)
                        bits = T.reinterpret(S.vmuls(amax, 1.0 / 448.0), "uint32x64")
                        exponent = S.vadds(
                            S.vshrs(S.vsub(bits, S.vdup(1, T.uint32)), 23), 1
                        )
                        recip = T.reinterpret(
                            S.vshls(S.vsub(S.vdup(254, T.uint32), exponent), 23),
                            "float32x64",
                        )
                        S.vsts(
                            inv_ub[(i * 64) // 32, 0],
                            S.vcvt(recip, T.bfloat16),
                            dist="PK_B32",
                        )
                        S.vsts(exp_ub[(i * 64) // 32, 0], exponent)
                    S.mem_bar("VST_VLD")
                    for h in T.serial(T.uint16(count)):
                        sfs = S.alloc_var(T.uint32)
                        sfs = S.vdup(0, T.uint32)
                        for p in T.unroll(4, explicit=True):
                            v = S.vld(x_ub[h, p * 128])
                            inv = S.alloc_var(T.bfloat16)
                            inv = S.vld(inv_ub[h, p * 8], dist="E2B_B16")
                            for k in T.unroll(
                                (group_size // 16).bit_length() - 1, explicit=True
                            ):
                                inv, _ = S.vintlv(inv, inv)
                            scaled = S.vmul(v, inv)
                            q0 = S.vcvt(
                                S.vcvt(scaled, T.float32, part=0),
                                T.float8_e4m3fn,
                                part=0,
                            )
                            q1 = S.vcvt(
                                S.vcvt(scaled, T.float32, part=1),
                                T.float8_e4m3fn,
                                part=1,
                            )
                            codes = T.reinterpret(
                                S.vor(
                                    T.reinterpret(q0, "uint32x64"),
                                    T.reinterpret(q1, "uint32x64"),
                                ),
                                "float8_e4m3fnx256",
                            )
                            S.vsts(
                                q_ub[h, p * 128],
                                codes,
                                quant_mask,
                                dist="PK_B32",
                                extent=128,
                            )
                            if cache_only:
                                if value_bytes == 448 and p == 3:
                                    S.vsts(y_ub[h, p * 128], v)
                            else:
                                restored = restore(codes, inv)
                                if value_bytes == 448 and p == 3:
                                    S.vsts(
                                        y_ub[h, p * 128],
                                        S.vsel(restored, v, prefix_mask),
                                    )
                                else:
                                    S.vsts(y_ub[h, p * 128], restored)
                            lanes = T.reinterpret(S.vci(0, T.int32), "uint32x64")
                            relative = S.vsub(
                                lanes, S.vdup(p * (128 // group_size), T.uint32)
                            )
                            scales = S.vld(exp_ub[h, p * 8], dist="BLK")
                            sfs = S.vsel(
                                S.vselr(
                                    scales,
                                    S.vand(
                                        relative,
                                        S.vdup(128 // group_size - 1, T.uint32),
                                    ),
                                ),
                                sfs,
                                S.vcmps(relative, 128 // group_size, op="lt"),
                            )
                        sfs = S.vsel(
                            sfs,
                            S.vdup(0, T.uint32),
                            S.vcmps(
                                T.reinterpret(S.vci(0, T.int32), "uint32x64"),
                                value_bytes // group_size,
                                op="lt",
                            ),
                        )
                        S.vsts(
                            sf_ub[h, 0],
                            T.reinterpret(sfs, "uint8x256"),
                            scale_mask,
                            dist="PK4_B32",
                            extent=scale_bytes,
                        )
                for h in T.serial(count):
                    if not cache_only:
                        dst = T.cast(target[start + h], T.int64)
                        T.copy(y_ub[h, :], out[dst, :])
                    if cache_only:
                        src = start + h
                    else:
                        src = T.cast(source[start + h], T.int64)
                    slot = T.cast(slots[src], T.int64)
                    if slot >= 64 and slot < T.cast(pages, T.int64) * 64:
                        page = slot // 64
                        offset = (slot % 64) * data_bytes
                        T.copy(
                            q_bytes[h, :value_bytes],
                            cache[page, offset : offset + value_bytes],
                        )
                        if value_bytes == 448:
                            T.copy(
                                y_bytes[h, 896:1024],
                                cache[page, offset + 448 : offset + 576],
                            )
                        # Each page has one data plane followed by one scale plane.
                        sf_offset = 64 * data_bytes + (slot % 64) * scale_bytes
                        T.copy(
                            sf_ub[h, :scale_bytes],
                            cache[page, sf_offset : sf_offset + scale_bytes],
                        )

    if cache_only:

        @T.prim_func
        def fused_decode_norm_rope_store_planar_swa(
            x: T.StridedTensor((rows, 512), (row_stride, 1), T.bfloat16),
            weight: T.Tensor((512,), T.bfloat16),
            positions: T.StridedTensor((rows,), (pos_stride,), pos_dtype),
            angles: T.StridedTensor((table_rows, 64), (table_stride, 1), T.float32),
            slots: T.StridedTensor((rows,), (slot_stride,), slot_dtype),
            cache: T.StridedTensor(
                (pages, 64 * (data_bytes + scale_bytes)), (page_stride, 1), T.uint8
            ),
        ):
            # Cache-only specialization eliminates the workspace and both row maps.
            write_rows(x, weight, positions, angles, slots, cache, x, positions, slots)

        return fused_decode_norm_rope_store_planar_swa

    @T.prim_func
    def fused_norm_rope_cast_store_planar_swa(
        x: T.StridedTensor((rows, 512), (row_stride, 1), T.bfloat16),
        weight: T.Tensor((512,), T.bfloat16),
        positions: T.StridedTensor((rows,), (pos_stride,), pos_dtype),
        angles: T.StridedTensor((table_rows, 64), (table_stride, 1), T.float32),
        slots: T.StridedTensor((rows,), (slot_stride,), slot_dtype),
        cache: T.StridedTensor(
            (pages, 64 * (data_bytes + scale_bytes)), (page_stride, 1), T.uint8
        ),
        out: T.Tensor((out_rows, 512), T.bfloat16),
        source: T.Tensor((rows,), src_dtype),
        target: T.Tensor((rows,), dst_dtype),
    ):
        write_rows(x, weight, positions, angles, slots, cache, out, source, target)

    return fused_norm_rope_cast_store_planar_swa


def ascend_swa_prefill(
    values,
    weight,
    eps,
    positions,
    table,
    slots,
    cache,
    out,
    src,
    dst,
    group_size,
    value_bytes,
    scale_bytes,
):
    kernel = _fused_swa_rows(
        group_size,
        value_bytes,
        scale_bytes,
        eps,
        *(str(x.dtype).removeprefix("torch.") for x in (positions, slots, src, dst)),
        cache_only=False,
    )
    kernel(values, weight, positions, table, slots, cache, out, src, dst)


def ascend_swa_decode(
    values,
    weight,
    eps,
    positions,
    table,
    slots,
    cache,
    group_size,
    value_bytes,
    scale_bytes,
):
    pos_dtype = str(positions.dtype).removeprefix("torch.")
    slot_dtype = str(slots.dtype).removeprefix("torch.")
    kernel = _fused_swa_rows(
        group_size,
        value_bytes,
        scale_bytes,
        eps,
        pos_dtype,
        slot_dtype,
        pos_dtype,
        slot_dtype,
        cache_only=True,
    )
    kernel(values, weight, positions, table, slots, cache)
