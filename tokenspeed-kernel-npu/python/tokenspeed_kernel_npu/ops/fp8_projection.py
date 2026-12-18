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

"""Ascend 950 uses two packed UE8M0 exponents per int16 scale word."""

from functools import lru_cache

import deep_gemm
import torch
import torch_npu
from tokenspeed_kernel._triton import tl, triton


@triton.jit(do_not_specialize=["N"])
def _clamp_ue8m0_min_kernel(X, N, MIN_VAL: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    v = tl.load(X + offs, mask=mask, other=MIN_VAL).to(tl.int32)
    v = tl.maximum(v, MIN_VAL)
    tl.store(X + offs, v.to(tl.uint8), mask=mask)


def grouped_weight_scales(scales: torch.Tensor, groups: int) -> torch.Tensor:
    # Canonical per-row bytes are already K-major. Pair adjacent exponents
    # without conversion; doing so also preserves the live weight scale storage.
    return scales.view(groups, scales.shape[0] // groups, -1).view(torch.int16)


def weight_scales(scales: torch.Tensor) -> torch.Tensor:
    return scales.view(torch.int16)


def ascend_quantize_grouped_fp8_projection_input(x: torch.Tensor):
    tokens, groups, width = x.shape
    if not tokens:
        return (
            x.new_empty(x.shape, dtype=torch.float8_e4m3fn),
            x.new_empty((0, groups, width // 64), dtype=torch.int16),
        )
    codes, scales = torch_npu.npu_dynamic_mx_quant(
        x,
        axis=-1,
        round_mode="rint",
        dst_type=torch_npu.float8_e4m3fn,
        block_size=32,
        scale_alg=1,
        max_low_bound=1e-4,
    )
    # CANN assigns exponent 0 to an all-zero block. DeepInfer floors amax at
    # 1e-4, giving a minimum exponent byte of 105 even for that block.
    # Avoid aclnnClampMin on uint8, which falls back to AICPU (~0.3 ms/call).
    raw = scales.view(torch.uint8).contiguous()
    numel = raw.numel()
    if numel:
        block = 4096
        _clamp_ue8m0_min_kernel[(triton.cdiv(numel, block),)](raw, numel, 105, block)
    packed = raw.view(torch.int16)
    return codes, packed.reshape(tokens, groups, width // 64)


def deepgemm_ascend_grouped_fp8_projection(x, x_scales, weight, scales, out):
    deep_gemm.fp8_einsum(
        "bhr,hdr->bhd", (x, x_scales), (weight, scales), out, recipe=(1, 1, 32)
    )
    return out


def deepgemm_ascend_grouped_fp8_projection_fp8(
    x, x_scales, weight, scales, out, out_scales
):
    deep_gemm.fp8_einsum(
        "bhr,hdr->bhd",
        (x, x_scales),
        (weight, scales),
        (out, out_scales),
        recipe=(1, 1, 32),
    )


def deepgemm_ascend_fp8_projection(x, x_scales, weight, scales, out):
    deep_gemm.fp8_fp4_gemm_nt((x, x_scales), (weight, scales), out, recipe=(1, 1, 32))
    return out


def ascend_deepgemm_bf16_linear_fp32(hidden_states, weight, *, enable_pdl):
    if enable_pdl:
        raise ValueError("Ascend BF16 GEMM does not support PDL")
    out = torch.empty(
        (hidden_states.shape[0], weight.shape[0]),
        dtype=torch.float32,
        device=hidden_states.device,
    )
    if hidden_states.shape[0]:
        deep_gemm.bf16_gemm_nt(hidden_states.contiguous(), weight, out)
    return out


def ascend_deepgemm_bf16_head_kn_fp32(hidden_states, weight, *, enable_pdl):
    """Project against the contiguous K-by-vocabulary cache in FP32."""
    if enable_pdl:
        raise ValueError("Ascend BF16 GEMM does not support PDL")
    out = hidden_states.new_empty(
        (hidden_states.shape[0], weight.shape[0]), dtype=torch.float32
    )
    deep_gemm.bf16_gemm_nn(hidden_states.contiguous(), weight.t(), out)
    return out


def ascend_deepgemm_bf16_add_fp32(
    hidden_states: torch.Tensor, weight: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    if hidden_states.shape[0]:
        deep_gemm.bf16_gemm_nt(hidden_states.contiguous(), weight, out, c=out)
    return out


def deepgemm_ascend_grouped_fp8_output_projection(
    x, x_scales, a, a_scales, b, b_scales
):
    """Run both projections with a single launch on a full 32-core partition."""
    experimental = getattr(deep_gemm, "experimental", None)
    fused = getattr(experimental, "v41f_wv_o_proj", None)
    if fused is None:
        raise RuntimeError(
            "Fused V4.1 output projection requires DeepGEMM experimental.v41f_wv_o_proj"
        )
    if deep_gemm.get_num_sms() != 32:
        raise ValueError(
            "Ascend v41f_wv_o_proj requires a 32 AI-core execution partition"
        )
    out = torch.empty((x.shape[0], b.shape[0]), device=x.device, dtype=torch.bfloat16)
    if x.shape[0]:
        fused((x, x_scales), (a, a_scales), (b, b_scales), out)
    return out


@lru_cache(maxsize=8)
def ascend_dsv41_global_rope_scatter_kernel(pos_dtype_name: str, slot_dtype_name: str):
    """Cached TileLang SIMD kernel for global key RoPE + FP4/E4M3 quantization + planar scatter."""
    import tilelang
    from tile_kernels.config import get_num_vec_cores
    from tilelang.ascend import language as T
    from tilelang.ascend.language import simd as S

    pos_ty = T.int64 if pos_dtype_name == "int64" else T.int32
    slot_ty = T.int64 if slot_dtype_name == "int64" else T.int32
    cores = get_num_vec_cores()
    tile = 2

    @tilelang.jit(out_idx=None, target="ascend")
    def _build():
        rows = T.dynamic("rows")
        pages = T.dynamic("pages")
        table_rows = T.dynamic("table_rows")
        row_stride = T.dynamic("row_stride", dtype="int64")
        page_stride = T.dynamic("page_stride", dtype="int64")
        pos_stride = T.dynamic("pos_stride", dtype="int64")
        slot_stride = T.dynamic("slot_stride", dtype="int64")
        table_stride = T.dynamic("table_stride", dtype="int64")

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

        @T.prim_func
        def _ascend_global_rope_scatter(
            x: T.StridedTensor((rows, 512), (row_stride, 1), T.bfloat16),
            positions: T.StridedTensor((rows,), (pos_stride,), pos_ty),
            angles: T.StridedTensor((table_rows, 64), (table_stride, 1), T.float32),
            slots: T.StridedTensor((rows,), (slot_stride,), slot_ty),
            cache: T.StridedTensor((pages, 64 * 288), (page_stride, 1), T.uint8),
        ) -> None:
            with T.Kernel(cores) as core:
                x_ub = T.alloc_shared((tile, 512), T.bfloat16)
                cs_ub = T.alloc_shared((tile, 64), T.float32)
                q_ub = T.alloc_shared((tile, 512), T.float4_e2m1fn)
                q_bytes = T.view(q_ub, (tile, 256), T.uint8)
                sf_ub = T.alloc_shared((tile, 32), T.uint8)
                T.annotate_buffer_versions({x_ub: 2, cs_ub: 2, q_ub: 2, sf_ub: 2})

                for block in T.Persistent(
                    [T.ceildiv(rows, tile)], cores, core, group_size=1, num_stages=2
                ):
                    start = T.cast(block, T.int64) * tile
                    count = T.min(tile, rows - start)
                    for h in T.serial(count):
                        src = start + h
                        pos = T.max(T.cast(positions[src], T.int64), 0)
                        T.device_assert(
                            pos < table_rows,
                            msg="Global RoPE position is outside the cosine/sine table",
                        )
                        T.copy(x[src, :], x_ub[h, :], l2_cache_ctrl="NOTALLOC_KEEP")
                        T.copy(angles[pos, :], cs_ub[h, :])
                    with T.SimdVF():
                        lanes_i32 = S.vci(0, T.int32)
                        lanes_u32 = T.reinterpret(lanes_i32, "uint32x64")
                        group_lanes = S.vshrs(lanes_u32, 3)
                        sf_mask = S.pset(32, "PAT_VL32")
                        for h in T.serial(T.uint16(count)):
                            sfs = S.alloc_var(T.uint32)
                            sfs = S.vdup(0, T.uint32)
                            for p in T.unroll(4, explicit=True):
                                v = S.vld(x_ub[h, p * 128])
                                e = S.alloc_var(T.float32)
                                o = S.alloc_var(T.float32)
                                e = S.vcvt(v, T.float32, part=0)
                                o = S.vcvt(v, T.float32, part=1)
                                if p == 3:
                                    re, im = rotate(e, o, S.vld(cs_ub[h, 0]))
                                    e_b = S.vcvt(re, T.bfloat16, part=0)
                                    o_b = S.vcvt(im, T.bfloat16, part=1)
                                    e = S.vcvt(e_b, T.float32, part=0)
                                    o = S.vcvt(o_b, T.float32, part=1)
                                mx = S.vcgmax(S.vmax(S.vabs(e), S.vabs(o)))
                                clamped = S.vmaxs(mx, 6.0 * (2.0**-9))
                                sc_raw = S.vdiv(
                                    clamped, S.vdup(6.0, T.float32), precision="exact"
                                )
                                sc_f8 = S.vcvt(sc_raw, T.float8_e4m3fn, part=0)
                                sc_u32 = T.reinterpret(sc_f8, "uint32x64")
                                if p == 0:
                                    sfs = sc_u32
                                else:
                                    shifted = S.vselr(
                                        sc_u32,
                                        S.vsub(lanes_u32, S.vdup(p * 8, T.uint32)),
                                    )
                                    sfs = S.vsel(
                                        shifted,
                                        sfs,
                                        S.vcmps(lanes_i32, p * 8, op="ge"),
                                    )
                                sc_dec = S.vcvt(sc_f8, T.float32, part=0)
                                sc_bcast = S.vselr(sc_dec, group_lanes)
                                qe = S.vdiv(e, sc_bcast, precision="exact")
                                qo = S.vdiv(o, sc_bcast, precision="exact")
                                qe_u16 = T.reinterpret(qe, "uint16x128")
                                qo_u16 = T.reinterpret(qo, "uint16x128")
                                low_e, hi_e = S.vdintlv(qe_u16, qe_u16)
                                low_o, hi_o = S.vdintlv(qo_u16, qo_u16)
                                rto_e = S.vor(hi_e, S.vmins(low_e, 1))
                                rto_o = S.vor(hi_o, S.vmins(low_o, 1))
                                packed_u16, _ = S.vintlv(rto_e, rto_o)
                                packed_bf = T.reinterpret(packed_u16, "bfloat16x128")
                                S.vsts(
                                    q_ub[h, p * 128],
                                    S.vcvt(packed_bf, T.float4_e2m1fn),
                                    dist="PK4_B32",
                                )
                            S.vsts(
                                sf_ub[h, 0],
                                T.reinterpret(sfs, "uint8x256"),
                                sf_mask,
                                dist="PK4_B32",
                                extent=32,
                            )
                    for h in T.serial(count):
                        slot = T.cast(slots[start + h], T.int64)
                        if slot >= 0 and slot // 64 < T.cast(pages, T.int64):
                            page = slot // 64
                            pr = slot % 64
                            T.copy(
                                q_bytes[h, :256],
                                cache[page, pr * 256 : pr * 256 + 256],
                            )
                            T.copy(
                                sf_ub[h, :32],
                                cache[
                                    page, 64 * 256 + pr * 32 : 64 * 256 + pr * 32 + 32
                                ],
                            )

        return _ascend_global_rope_scatter

    return _build()


@lru_cache(maxsize=16)
def ascend_dsv41_index_key_norm_rope_scatter_kernel(
    eps: float, pos_dtype_name: str, slot_dtype_name: str
):
    """Cached TileLang SIMD kernel for index-key RMSNorm + RoPE + MXFP4 planar scatter."""
    import tilelang
    from tile_kernels.config import get_num_vec_cores
    from tilelang.ascend import language as T
    from tilelang.ascend.language import simd as S

    pos_ty = T.int64 if pos_dtype_name == "int64" else T.int32
    slot_ty = T.int64 if slot_dtype_name == "int64" else T.int32
    cores = get_num_vec_cores()
    tile = 4

    @tilelang.jit(out_idx=None, target="ascend")
    def _build():
        rows = T.dynamic("rows")
        pages = T.dynamic("pages")
        table_rows = T.dynamic("table_rows")
        row_stride = T.dynamic("row_stride", dtype="int64")
        page_stride = T.dynamic("page_stride", dtype="int64")
        pos_stride = T.dynamic("pos_stride", dtype="int64")
        slot_stride = T.dynamic("slot_stride", dtype="int64")
        table_stride = T.dynamic("table_stride", dtype="int64")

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

        @T.prim_func
        def _ascend_index_key_norm_rope_scatter(
            x: T.StridedTensor((rows, 128), (row_stride, 1), T.bfloat16),
            weight: T.Tensor((128,), T.bfloat16),
            positions: T.StridedTensor((rows,), (pos_stride,), pos_ty),
            angles: T.StridedTensor((table_rows, 64), (table_stride, 1), T.float32),
            slots: T.StridedTensor((rows,), (slot_stride,), slot_ty),
            cache: T.StridedTensor((pages, 64 * 68), (page_stride, 1), T.uint8),
        ) -> None:
            with T.Kernel(cores) as core:
                x_ub = T.alloc_shared((tile, 128), T.bfloat16)
                w_ub = T.alloc_shared((128,), T.bfloat16)
                cs_ub = T.alloc_shared((tile, 64), T.float32)
                q_ub = T.alloc_shared((tile, 128), T.float4_e2m1fn)
                q_bytes = T.view(q_ub, (tile, 64), T.uint8)
                sf_ub = T.alloc_shared((tile, 32), T.uint8)
                T.annotate_buffer_versions(
                    {x_ub: 2, cs_ub: 2, q_ub: 2, sf_ub: 2, w_ub: 1}
                )
                T.copy(weight, w_ub)

                for block in T.Persistent(
                    [T.ceildiv(rows, tile)], cores, core, group_size=1, num_stages=2
                ):
                    start = T.cast(block, T.int64) * tile
                    count = T.min(tile, rows - start)
                    for h in T.serial(count):
                        src = start + h
                        pos = T.max(T.cast(positions[src], T.int64), 0)
                        T.device_assert(
                            pos < table_rows,
                            msg="RoPE position is outside the cosine/sine table",
                        )
                        T.copy(x[src, :], x_ub[h, :], l2_cache_ctrl="NOTALLOC_KEEP")
                        T.copy(angles[pos, :], cs_ub[h, :])
                    with T.SimdVF():
                        w_v = S.vld(w_ub[0])
                        w_e = S.vcvt(w_v, T.float32, part=0)
                        w_o = S.vcvt(w_v, T.float32, part=1)
                        group_lanes = S.vshrs(
                            T.reinterpret(S.vci(0, T.int32), "uint32x64"), 4
                        )
                        sf_mask = S.pset(32, "PAT_VL4")
                        sums = S.alloc_var(T.float32)
                        sums = S.vdup(0.0, T.float32)
                        for h in T.serial(T.uint16(count)):
                            v = S.vld(x_ub[h, 0])
                            e = S.vcvt(v, T.float32, part=0)
                            o = S.vcvt(v, T.float32, part=1)
                            total = S.vadd(S.vmul(e, e), S.vmul(o, o))
                            sums = S.vsel(
                                S.vdupv(S.vcadd(total)),
                                sums,
                                S.vcmps(S.vci(0, T.int32), h, op="eq"),
                            )
                        inv_rms = S.vdiv(
                            S.vdup(1.0, T.float32),
                            S.vsqrt(S.vadds(S.vmuls(sums, 1.0 / 128.0), eps)),
                            precision="exact",
                        )
                        for h in T.serial(T.uint16(count)):
                            inv = S.vselr(inv_rms, S.vdup(h, T.uint32))
                            v = S.vld(x_ub[h, 0])
                            ne = S.vcvt(
                                S.vmul(S.vmul(S.vcvt(v, T.float32, part=0), inv), w_e),
                                T.bfloat16,
                                part=0,
                            )
                            no = S.vcvt(
                                S.vmul(S.vmul(S.vcvt(v, T.float32, part=1), inv), w_o),
                                T.bfloat16,
                                part=1,
                            )
                            re, im = rotate(
                                S.vcvt(ne, T.float32, part=0),
                                S.vcvt(no, T.float32, part=1),
                                S.vld(cs_ub[h, 0]),
                            )
                            e_b = S.vcvt(re, T.bfloat16, part=0)
                            o_b = S.vcvt(im, T.bfloat16, part=1)
                            e = S.vcvt(e_b, T.float32, part=0)
                            o = S.vcvt(o_b, T.float32, part=1)
                            m16 = S.vcgmax(S.vmax(S.vabs(e), S.vabs(o)))
                            me, mo = S.vdintlv(m16, m16)
                            m32 = S.vmax(me, mo)
                            scaled_max = S.vmuls(
                                S.vmaxs(m32, 6.0 * (2.0**-126)), 1.0 / 6.0
                            )
                            bits = T.reinterpret(scaled_max, "uint32x64")
                            exp_u32 = S.vadds(
                                S.vshrs(S.vsub(bits, S.vdup(1, T.uint32)), 23), 1
                            )
                            S.vsts(
                                sf_ub[h, 0],
                                T.reinterpret(exp_u32, "uint8x256"),
                                sf_mask,
                                dist="PK4_B32",
                                extent=4,
                            )
                            sc_f32 = T.reinterpret(S.vshls(exp_u32, 23), "float32x64")
                            sc_bcast = S.vselr(sc_f32, group_lanes)
                            qe = S.vdiv(e, sc_bcast, precision="exact")
                            qo = S.vdiv(o, sc_bcast, precision="exact")
                            qe_u16 = T.reinterpret(qe, "uint16x128")
                            qo_u16 = T.reinterpret(qo, "uint16x128")
                            low_e, hi_e = S.vdintlv(qe_u16, qe_u16)
                            low_o, hi_o = S.vdintlv(qo_u16, qo_u16)
                            rto_e = S.vor(hi_e, S.vmins(low_e, 1))
                            rto_o = S.vor(hi_o, S.vmins(low_o, 1))
                            packed_u16, _ = S.vintlv(rto_e, rto_o)
                            packed_bf = T.reinterpret(packed_u16, "bfloat16x128")
                            S.vsts(
                                q_ub[h, 0],
                                S.vcvt(packed_bf, T.float4_e2m1fn),
                                dist="PK4_B32",
                            )
                    for h in T.serial(count):
                        slot = T.cast(slots[start + h], T.int64)
                        if slot >= 0 and slot // 64 < T.cast(pages, T.int64):
                            page = slot // 64
                            pr = slot % 64
                            T.copy(q_bytes[h, :64], cache[page, pr * 64 : pr * 64 + 64])
                            T.copy(
                                sf_ub[h, :4],
                                cache[page, 4096 + pr * 4 : 4096 + pr * 4 + 4],
                            )

        return _ascend_index_key_norm_rope_scatter

    return _build()


@lru_cache(maxsize=32)
def ascend_dsv41_dspark_rows_kernel(
    has_norm: bool,
    has_rope: bool,
    has_window: bool,
    has_out: bool,
    eps: float,
    pos_dtype_name: str,
    slot_dtype_name: str,
):
    """Cached TileLang SIMD kernel for DSpark rows (RMSNorm + RoPE + E4M3/E8M0 round-trip + scatter)."""
    import tilelang
    from tile_kernels.config import get_num_vec_cores
    from tilelang.ascend import language as T
    from tilelang.ascend.language import simd as S

    pos_ty = T.int64 if pos_dtype_name == "int64" else T.int32
    slot_ty = T.int64 if slot_dtype_name == "int64" else T.int32
    cores = get_num_vec_cores()
    tile = 2

    @tilelang.jit(out_idx=None, target="ascend")
    def _build():
        rows = T.dynamic("rows")
        pages = T.dynamic("pages")
        page_rows = T.dynamic("page_rows")
        table_rows = T.dynamic("table_rows")
        x0 = T.dynamic("x0", dtype="int64")
        pos0 = T.dynamic("pos0", dtype="int64")
        cs0 = T.dynamic("cs0", dtype="int64")
        slot0 = T.dynamic("slot0", dtype="int64")
        w0 = T.dynamic("w0", dtype="int64")
        o0 = T.dynamic("o0", dtype="int64")

        @T.macro
        def pack_bf16(even, odd):
            return T.reinterpret(
                S.vor(
                    T.reinterpret(even, "uint16x128"),
                    T.reinterpret(odd, "uint16x128"),
                ),
                "bfloat16x128",
            )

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

        @T.prim_func
        def _ascend_dspark_rows(
            x: T.StridedTensor((rows, 512), (x0, 1), T.bfloat16),
            weight: T.Tensor((512,), T.bfloat16),
            positions: T.StridedTensor((rows,), (pos0,), pos_ty),
            angles: T.StridedTensor((table_rows, 64), (cs0, 1), T.float32),
            slots: T.StridedTensor((rows,), (slot0,), slot_ty),
            window: T.StridedTensor((pages, page_rows, 512), (w0, 512, 1), T.bfloat16),
            out: T.StridedTensor((rows, 512), (o0, 1), T.bfloat16),
        ) -> None:
            with T.Kernel(cores) as core:
                x_ub = T.alloc_shared((tile, 512), T.bfloat16)
                y_ub = T.alloc_shared((tile, 512), T.bfloat16)
                w_ub = T.alloc_shared((512,), T.bfloat16)
                cs_ub = T.alloc_shared((tile, 64), T.float32)
                T.annotate_buffer_versions({x_ub: 2, y_ub: 2, cs_ub: 2, w_ub: 1})
                if has_norm:
                    T.copy(weight, w_ub)

                for block in T.Persistent(
                    [T.ceildiv(rows, tile)], cores, core, group_size=1, num_stages=2
                ):
                    start = T.cast(block, T.int64) * tile
                    count = T.min(tile, rows - start)
                    for h in T.serial(count):
                        src = start + h
                        T.copy(x[src, :], x_ub[h, :], l2_cache_ctrl="NOTALLOC_KEEP")
                        if has_rope:
                            pos = T.max(T.cast(positions[src], T.int64), 0)
                            T.device_assert(
                                pos < table_rows,
                                msg="DSpark RoPE position is outside the cosine/sine table",
                            )
                            T.copy(angles[pos, :], cs_ub[h, :])
                    with T.SimdVF():
                        group_lanes = S.vshrs(
                            T.reinterpret(S.vci(0, T.int32), "uint32x64"), 4
                        )
                        weights = S.alloc_local((8,), T.float32)
                        if has_norm:
                            for p in T.unroll(4, explicit=True):
                                wv = S.vld(w_ub[p * 128])
                                weights[2 * p] = S.vcvt(wv, T.float32, part=0)
                                weights[2 * p + 1] = S.vcvt(wv, T.float32, part=1)
                        inv_rms = S.alloc_var(T.float32)
                        inv_rms = S.vdup(1.0, T.float32)
                        if has_norm:
                            sums = S.alloc_var(T.float32)
                            sums = S.vdup(0.0, T.float32)
                            for h in T.serial(T.uint16(count)):
                                accum = S.alloc_local((4,), T.float32)
                                for a in T.unroll(4, explicit=True):
                                    accum[a] = S.vdup(0.0, T.float32)
                                for p in T.unroll(4, explicit=True):
                                    v = S.vld(x_ub[h, p * 128])
                                    ev = S.vcvt(v, T.float32, part=0)
                                    ov = S.vcvt(v, T.float32, part=1)
                                    S.vmula(accum[(2 * p) % 4], ev, ev)
                                    S.vmula(accum[(2 * p + 1) % 4], ov, ov)
                                for a in T.unroll(1, 4, explicit=True):
                                    accum[0] = S.vadd(accum[0], accum[a])
                                sums = S.vsel(
                                    S.vdupv(S.vcadd(accum[0])),
                                    sums,
                                    S.vcmps(S.vci(0, T.int32), h, op="eq"),
                                )
                            inv_rms = S.vdiv(
                                S.vdup(1.0, T.float32),
                                S.vsqrt(S.vadds(S.vmuls(sums, 1.0 / 512.0), eps)),
                                precision="exact",
                            )
                        for h in T.serial(T.uint16(count)):
                            inv = S.vselr(inv_rms, S.vdup(h, T.uint32))
                            for p in T.unroll(4, explicit=True):
                                v = S.vld(x_ub[h, p * 128])
                                e = S.alloc_var(T.float32)
                                o = S.alloc_var(T.float32)
                                e = S.vcvt(v, T.float32, part=0)
                                o = S.vcvt(v, T.float32, part=1)
                                if has_norm:
                                    eb = S.vcvt(
                                        S.vmul(S.vmul(e, inv), weights[2 * p]),
                                        T.bfloat16,
                                        part=0,
                                    )
                                    ob = S.vcvt(
                                        S.vmul(S.vmul(o, inv), weights[2 * p + 1]),
                                        T.bfloat16,
                                        part=1,
                                    )
                                    e = S.vcvt(eb, T.float32, part=0)
                                    o = S.vcvt(ob, T.float32, part=1)
                                if has_rope:
                                    if p == 3:
                                        re, im = rotate(e, o, S.vld(cs_ub[h, 0]))
                                        eb = S.vcvt(re, T.bfloat16, part=0)
                                        ob = S.vcvt(im, T.bfloat16, part=1)
                                        e = S.vcvt(eb, T.float32, part=0)
                                        o = S.vcvt(ob, T.float32, part=1)
                                # In-register 1x32 E4M3/UE8M0 round-trip
                                m16 = S.vcgmax(S.vmax(S.vabs(e), S.vabs(o)))
                                me, mo = S.vdintlv(m16, m16)
                                m32 = S.vmax(me, mo)
                                amax = S.vmaxs(m32, 1.0e-4)
                                bits = T.reinterpret(
                                    S.vmuls(amax, 1.0 / 448.0), "uint32x64"
                                )
                                exp_u32 = S.vadds(
                                    S.vshrs(S.vsub(bits, S.vdup(1, T.uint32)), 23), 1
                                )
                                sc_f32 = T.reinterpret(
                                    S.vshls(exp_u32, 23), "float32x64"
                                )
                                inv_f32 = T.reinterpret(
                                    S.vshls(S.vsub(S.vdup(254, T.uint32), exp_u32), 23),
                                    "float32x64",
                                )
                                sc_b = S.vselr(sc_f32, group_lanes)
                                inv_b = S.vselr(inv_f32, group_lanes)
                                qe = S.vcvt(S.vmul(e, inv_b), T.float8_e4m3fn, part=0)
                                qo = S.vcvt(S.vmul(o, inv_b), T.float8_e4m3fn, part=1)
                                dec_e = S.vmul(S.vcvt(qe, T.float32, part=0), sc_b)
                                dec_o = S.vmul(S.vcvt(qo, T.float32, part=1), sc_b)
                                re_b = S.vcvt(dec_e, T.bfloat16, part=0)
                                ro_b = S.vcvt(dec_o, T.bfloat16, part=1)
                                S.vsts(y_ub[h, p * 128], pack_bf16(re_b, ro_b))
                    for h in T.serial(count):
                        src = start + h
                        if has_out:
                            T.copy(y_ub[h, :], out[src, :])
                        if has_window:
                            slot = T.cast(slots[src], T.int64)
                            if slot >= 0 and slot // T.cast(
                                page_rows, T.int64
                            ) < T.cast(pages, T.int64):
                                pg = slot // T.cast(page_rows, T.int64)
                                rw = slot % T.cast(page_rows, T.int64)
                                T.copy(y_ub[h, :], window[pg, rw, :])

        return _ascend_dspark_rows

    return _build()


@lru_cache(maxsize=32)
def ascend_dsv41_dspark_workspace_kernel(
    has_norm: bool,
    has_rope: bool,
    eps: float,
    idx_dtype_name: str,
    pos_dtype_name: str,
):
    """Cached fused TileLang kernel for DSpark workspace (history gather + current SIMD rows)."""
    import tilelang
    from tile_kernels.config import get_num_vec_cores
    from tilelang.ascend import language as T
    from tilelang.ascend.language import simd as S

    idx_ty = T.int64 if idx_dtype_name == "int64" else T.int32
    pos_ty = T.int64 if pos_dtype_name == "int64" else T.int32
    cores = get_num_vec_cores()
    tile = 2
    chunk = 64

    @tilelang.jit(
        out_idx=None,
        target="ascend",
        pass_configs={
            tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
        },
    )
    def _build():
        batch = T.dynamic("batch")
        history = T.dynamic("history")
        tokens = T.dynamic("tokens")
        pages = T.dynamic("pages")
        page_rows = T.dynamic("page_rows")
        table_rows = T.dynamic("table_rows")
        total_cols = T.dynamic("total_cols")
        x0 = T.dynamic("x0", dtype="int64")
        pos0 = T.dynamic("pos0", dtype="int64")
        cs0 = T.dynamic("cs0", dtype="int64")
        w0 = T.dynamic("w0", dtype="int64")
        p0 = T.dynamic("p0", dtype="int64")
        r0 = T.dynamic("r0", dtype="int64")
        o0 = T.dynamic("o0", dtype="int64")

        @T.macro
        def pack_bf16(even, odd):
            return T.reinterpret(
                S.vor(
                    T.reinterpret(even, "uint16x128"),
                    T.reinterpret(odd, "uint16x128"),
                ),
                "bfloat16x128",
            )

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

        @T.prim_func
        def _ascend_dspark_workspace(
            x: T.StridedTensor((tokens, 512), (x0, 1), T.bfloat16),
            weight: T.Tensor((512,), T.bfloat16),
            positions: T.StridedTensor((tokens,), (pos0,), pos_ty),
            angles: T.StridedTensor((table_rows, 64), (cs0, 1), T.float32),
            window: T.StridedTensor((pages, page_rows, 512), (w0, 512, 1), T.bfloat16),
            page: T.StridedTensor((batch, history), (p0, 1), idx_ty),
            row: T.StridedTensor((batch, history), (r0, 1), idx_ty),
            out: T.StridedTensor((batch, total_cols, 512), (o0, 512, 1), T.bfloat16),
        ) -> None:
            num_chunks = T.ceildiv(history, chunk)
            hist_tiles = batch * num_chunks
            with T.Kernel(cores) as core:
                # History gather buffers (64 KB x 2 = 128 KB UB)
                page_ub = T.alloc_shared((chunk,), idx_ty)
                row_ub = T.alloc_shared((chunk,), idx_ty)
                buf_ub = T.alloc_shared((chunk, 512), T.bfloat16)
                # Current row SIMD buffers (~9 KB UB)
                x_ub = T.alloc_shared((tile, 512), T.bfloat16)
                y_ub = T.alloc_shared((tile, 512), T.bfloat16)
                w_ub = T.alloc_shared((512,), T.bfloat16)
                cs_ub = T.alloc_shared((tile, 64), T.float32)
                T.annotate_buffer_versions(
                    {
                        buf_ub: 2,
                        x_ub: 2,
                        y_ub: 2,
                        cs_ub: 2,
                        w_ub: 1,
                    }
                )
                # Phase 1: History gather (run-length coalesced up to 64 rows per burst)
                if history > 0:
                    for tid in T.Persistent(
                        [hist_tiles], cores, core, group_size=1, num_stages=2
                    ):
                        req = T.cast(tid // num_chunks, T.int64)
                        c_idx = tid % num_chunks
                        c_start = c_idx * chunk
                        c_len = T.min(chunk, history - c_start)
                        T.copy(page[req, c_start : c_start + c_len], page_ub[:c_len])
                        T.copy(row[req, c_start : c_start + c_len], row_ub[:c_len])
                        pos = T.alloc_var(T.int32)
                        pos = 0
                        while pos < c_len:
                            p_val = T.cast(page_ub[pos], T.int64)
                            r_val = T.cast(row_ub[pos], T.int64)
                            T.device_assert(
                                p_val >= 0
                                and p_val < T.cast(pages, T.int64)
                                and r_val >= 0
                                and r_val < T.cast(page_rows, T.int64),
                                msg="DSpark workspace history address is outside its field",
                            )
                            run = T.alloc_var(T.int32)
                            run = 1
                            while (
                                pos + run < c_len
                                and r_val + run < T.cast(page_rows, T.int64)
                                and T.cast(page_ub[pos + run], T.int64) == p_val
                                and T.cast(row_ub[pos + run], T.int64) == r_val + run
                            ):
                                run = run + 1
                            T.copy(
                                window[p_val, r_val : r_val + run, 0:512],
                                buf_ub[0:run, 0:512],
                                l2_cache_ctrl="NOTALLOC_KEEP",
                            )
                            T.copy(
                                buf_ub[0:run, 0:512],
                                out[req, c_start + pos : c_start + pos + run, 0:512],
                            )
                            pos = pos + run

                # Phase 2: Current block rows (norm + RoPE + E4M3 round-trip)
                if has_norm:
                    T.copy(weight, w_ub)
                for blk in T.Persistent(
                    [T.ceildiv(tokens, tile)], cores, core, group_size=1, num_stages=2
                ):
                    start = T.cast(blk, T.int64) * tile
                    count = T.min(tile, tokens - start)
                    for h in T.serial(count):
                        src = start + h
                        T.copy(x[src, :], x_ub[h, :], l2_cache_ctrl="NOTALLOC_KEEP")
                        if has_rope:
                            pos = T.max(T.cast(positions[src], T.int64), 0)
                            T.device_assert(
                                pos < table_rows,
                                msg="DSpark RoPE position is outside the cosine/sine table",
                            )
                            T.copy(angles[pos, :], cs_ub[h, :])
                    with T.SimdVF():
                        group_lanes = S.vshrs(
                            T.reinterpret(S.vci(0, T.int32), "uint32x64"), 4
                        )
                        weights = S.alloc_local((8,), T.float32)
                        if has_norm:
                            for p in T.unroll(4, explicit=True):
                                wv = S.vld(w_ub[p * 128])
                                weights[2 * p] = S.vcvt(wv, T.float32, part=0)
                                weights[2 * p + 1] = S.vcvt(wv, T.float32, part=1)
                        inv_rms = S.alloc_var(T.float32)
                        inv_rms = S.vdup(1.0, T.float32)
                        if has_norm:
                            sums = S.alloc_var(T.float32)
                            sums = S.vdup(0.0, T.float32)
                            for h in T.serial(T.uint16(count)):
                                accum = S.alloc_local((4,), T.float32)
                                for a in T.unroll(4, explicit=True):
                                    accum[a] = S.vdup(0.0, T.float32)
                                for p in T.unroll(4, explicit=True):
                                    v = S.vld(x_ub[h, p * 128])
                                    ev = S.vcvt(v, T.float32, part=0)
                                    ov = S.vcvt(v, T.float32, part=1)
                                    S.vmula(accum[(2 * p) % 4], ev, ev)
                                    S.vmula(accum[(2 * p + 1) % 4], ov, ov)
                                for a in T.unroll(1, 4, explicit=True):
                                    accum[0] = S.vadd(accum[0], accum[a])
                                sums = S.vsel(
                                    S.vdupv(S.vcadd(accum[0])),
                                    sums,
                                    S.vcmps(S.vci(0, T.int32), h, op="eq"),
                                )
                            inv_rms = S.vdiv(
                                S.vdup(1.0, T.float32),
                                S.vsqrt(S.vadds(S.vmuls(sums, 1.0 / 512.0), eps)),
                                precision="exact",
                            )
                        for h in T.serial(T.uint16(count)):
                            inv = S.vselr(inv_rms, S.vdup(h, T.uint32))
                            for p in T.unroll(4, explicit=True):
                                v = S.vld(x_ub[h, p * 128])
                                e = S.alloc_var(T.float32)
                                o = S.alloc_var(T.float32)
                                e = S.vcvt(v, T.float32, part=0)
                                o = S.vcvt(v, T.float32, part=1)
                                if has_norm:
                                    eb = S.vcvt(
                                        S.vmul(S.vmul(e, inv), weights[2 * p]),
                                        T.bfloat16,
                                        part=0,
                                    )
                                    ob = S.vcvt(
                                        S.vmul(S.vmul(o, inv), weights[2 * p + 1]),
                                        T.bfloat16,
                                        part=1,
                                    )
                                    e = S.vcvt(eb, T.float32, part=0)
                                    o = S.vcvt(ob, T.float32, part=1)
                                if has_rope:
                                    if p == 3:
                                        re, im = rotate(e, o, S.vld(cs_ub[h, 0]))
                                        eb = S.vcvt(re, T.bfloat16, part=0)
                                        ob = S.vcvt(im, T.bfloat16, part=1)
                                        e = S.vcvt(eb, T.float32, part=0)
                                        o = S.vcvt(ob, T.float32, part=1)
                                m16 = S.vcgmax(S.vmax(S.vabs(e), S.vabs(o)))
                                me, mo = S.vdintlv(m16, m16)
                                m32 = S.vmax(me, mo)
                                amax = S.vmaxs(m32, 1.0e-4)
                                bits = T.reinterpret(
                                    S.vmuls(amax, 1.0 / 448.0), "uint32x64"
                                )
                                exp_u32 = S.vadds(
                                    S.vshrs(S.vsub(bits, S.vdup(1, T.uint32)), 23), 1
                                )
                                sc_f32 = T.reinterpret(
                                    S.vshls(exp_u32, 23), "float32x64"
                                )
                                inv_f32 = T.reinterpret(
                                    S.vshls(S.vsub(S.vdup(254, T.uint32), exp_u32), 23),
                                    "float32x64",
                                )
                                sc_b = S.vselr(sc_f32, group_lanes)
                                inv_b = S.vselr(inv_f32, group_lanes)
                                qe = S.vcvt(S.vmul(e, inv_b), T.float8_e4m3fn, part=0)
                                qo = S.vcvt(S.vmul(o, inv_b), T.float8_e4m3fn, part=1)
                                dec_e = S.vmul(S.vcvt(qe, T.float32, part=0), sc_b)
                                dec_o = S.vmul(S.vcvt(qo, T.float32, part=1), sc_b)
                                re_b = S.vcvt(dec_e, T.bfloat16, part=0)
                                ro_b = S.vcvt(dec_o, T.bfloat16, part=1)
                                S.vsts(y_ub[h, p * 128], pack_bf16(re_b, ro_b))
                    for h in T.serial(count):
                        src = start + h
                        blk_sz = T.cast(total_cols - history, T.int64)
                        req = src // blk_sz
                        col = T.cast(history, T.int64) + (src % blk_sz)
                        T.copy(y_ub[h, :], out[req, col, :])

        return _ascend_dspark_workspace

    return _build()
