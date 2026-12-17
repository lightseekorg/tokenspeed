# MIT License
#
# Copyright (c) 2026 LightSeek Foundation <contact@lightseek.org>
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
"""Fused preparation of the V4.1 decode indexer's MXFP4 queries on Ascend 950."""

import tilelang
import torch
from tile_kernels import get_num_vec_cores
from tile_kernels.quant.common import get_cast_output_config, get_sf_and_inv_asc
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S


@tilelang.jit
def _index_q_kernel(pos_dtype, weight_scale, config):
    rows = T.dynamic("rows")
    npos = T.dynamic("npos")
    q_stride = T.dynamic("q_stride", dtype="int64")
    w_stride = T.dynamic("w_stride", dtype="int64")
    p_stride = T.dynamic("p_stride", dtype="int64")
    a_stride = T.dynamic("a_stride", dtype="int64")
    cores = get_num_vec_cores()

    @T.prim_func
    def dsv41_decode_index_q_rope_fp4(
        q: T.StridedTensor((rows, 4096), (q_stride, 1), T.bfloat16),
        w: T.StridedTensor((rows, 32), (w_stride, 1), T.bfloat16),
        pos: T.StridedTensor((rows,), (p_stride,), pos_dtype),
        table: T.StridedTensor((npos, 64), (a_stride, 1), T.float32),
        codes: T.Tensor((rows, 4096), T.float4_e2m1fn),
        scales: T.Tensor((rows, 128), T.uint8),
        weights: T.Tensor((rows, 32), T.bfloat16),
    ):
        # Sixteen heads give exactly 64 groups of 32 for the scale vector.
        with T.Kernel(cores) as core:
            x = T.alloc_shared((2048,), T.bfloat16)
            wc = T.alloc_shared((128,), T.bfloat16)
            angles = T.alloc_shared((64,), T.float32)
            y = T.alloc_shared((2048,), T.bfloat16)
            maxima = T.alloc_shared((64,), T.float32)
            inv = T.alloc_shared((64,), T.bfloat16)
            packed = T.alloc_shared((2048,), T.float4_e2m1fn)
            sf = T.alloc_shared((64,), T.uint8)
            wo = T.alloc_shared((128,), T.bfloat16)
            T.annotate_buffer_versions(
                {
                    x: 2,
                    wc: 2,
                    angles: 2,
                    y: 1,
                    maxima: 1,
                    inv: 1,
                    packed: 2,
                    sf: 2,
                    wo: 2,
                }
            )
            for tile in T.Persistent(
                [rows * 2], cores, core, group_size=1, num_stages=2
            ):
                row = T.cast(tile // 2, T.int64)
                offset = (tile % 2) * 16
                p = T.max(T.cast(pos[row], T.int64), 0)
                T.copy(
                    q[row, offset * 128 : offset * 128 + 2048],
                    x,
                    l2_cache_ctrl="NOTALLOC_KEEP",
                )
                T.copy(table[p, :], angles)
                T.copy(w[row, offset : offset + 16], wc[:16])
                with T.SimdVF():
                    lanes = S.vand(S.vci(0, T.int32), S.vdup(31, T.int32))
                    coeff = S.vld(angles[0])
                    cos = S.vselr(coeff, lanes)
                    sin = S.vselr(coeff, S.vadds(lanes, 32))
                    keep = S.pset(32, "PAT_VL32")
                    # Cast back to BF16 before finding the scale, as in apply_rotary.
                    for h in T.serial(16):
                        v = S.vld(x[h * 128])
                        even = S.vcvt(v, T.float32, part=0)
                        odd = S.vcvt(v, T.float32, part=1)
                        real = S.alloc_var(T.float32)
                        imag = S.alloc_var(T.float32)
                        real = S.vmul(odd, S.vneg(sin))
                        S.vmula(real, even, cos)
                        imag = S.vmul(odd, cos)
                        S.vmula(imag, even, sin)
                        re = S.vcvt(S.vsel(even, real, keep), T.bfloat16, part=0)
                        im = S.vcvt(S.vsel(odd, imag, keep), T.bfloat16, part=1)
                        value = S.vor(
                            T.reinterpret(re, "uint16x128"),
                            T.reinterpret(im, "uint16x128"),
                        )
                        S.vsts(y[h * 128], T.reinterpret(value, "bfloat16x128"))
                    raw_w = S.vcvt(S.vld(wc[0], dist="UNPK_B16"), T.float32)
                    scaled_w = S.vmuls(raw_w, weight_scale)
                    S.vsts(wo[0], S.vcvt(scaled_w, T.bfloat16), dist="PK_B32")
                    S.mem_bar("VST_VLD")
                    eight = S.pset(32, "PAT_VL8")
                    sign_mask = S.vdup(0x7FFF, T.uint16)
                    for pair in T.serial(8):
                        a, b = S.vld2(y[pair * 256], dist="DINTLV_B16")
                        ma = S.vand(T.reinterpret(a, "uint16x128"), sign_mask)
                        mb = S.vand(T.reinterpret(b, "uint16x128"), sign_mask)
                        peak = S.vcgmax(S.vmax(ma, mb))
                        fp, _ = S.vintlv(
                            S.vdup(0.0, T.bfloat16), T.reinterpret(peak, "bfloat16x128")
                        )
                        S.vsts(
                            maxima[8 * pair],
                            T.reinterpret(fp, "float32x64"),
                            eight,
                            extent=8,
                        )
                    S.mem_bar("VST_VLD")
                    exp, reciprocal = get_sf_and_inv_asc(S.vld(maxima[0]), config)
                    S.vsts(sf[0], T.reinterpret(exp, "uint8x256"), dist="PK4_B32")
                    S.vsts(inv[0], S.vcvt(reciprocal, T.bfloat16), dist="PK_B32")
                    S.mem_bar("VST_VLD")
                    for pair in T.serial(8):
                        left, right = S.vld2(y[pair * 256], dist="DINTLV_B16")
                        mul = S.vld(inv[8 * pair], dist="E2B_B16")
                        lo, hi = S.vintlv(S.vmul(left, mul), S.vmul(right, mul))
                        S.vsts(
                            packed[pair * 256],
                            S.vcvt(lo, T.float4_e2m1fn),
                            dist="PK4_B32",
                        )
                        S.vsts(
                            packed[pair * 256 + 128],
                            S.vcvt(hi, T.float4_e2m1fn),
                            dist="PK4_B32",
                        )
                T.copy(packed, codes[row, offset * 128 : offset * 128 + 2048])
                T.copy(sf, scales[row, offset * 4 : offset * 4 + 64])
                T.copy(wo[:16], weights[row, offset : offset + 16])

    return dsv41_decode_index_q_rope_fp4


def can_fuse_index_query(q, weights):
    """Accept contiguous heads in a row-aligned joint projection."""
    x, pos, table = q.values, q.positions, q.cos_sin_cache
    return (
        x.device.type == "npu"
        and 0 < x.size(0) <= 1024
        and x.shape[1:] == (32, 128)
        and x.stride()[1:] == (128, 1)
        and x.stride(0) >= 4096
        and x.stride(0) % 16 == 0
        and x.dtype == weights.dtype == torch.bfloat16
        and weights.shape == x.shape[:2]
        and weights.stride(1) == 1
        and weights.stride(0) % 16 == 0
        and pos.shape == x.shape[:1]
        and pos.dtype in (torch.int32, torch.int64)
        and table.dtype == torch.float32
        and table.shape[1:] == (64,)
        and table.stride(1) == 1
        and weights.device == pos.device == table.device == x.device
    )


def fused_index_query(query, head_weights, positions, table, weight_scale):
    rows = query.size(0)
    cfg = get_cast_output_config("e2m1", (1, 32), round_sf=True, use_packed_ue8m0=True)
    kernel = _index_q_kernel(
        str(positions.dtype).removeprefix("torch."), weight_scale, cfg
    )
    codes = query.new_empty((rows, 2048), dtype=torch.int8)
    scales = query.new_empty((rows, 128), dtype=torch.uint8)
    weights = query.new_empty((rows, 32))
    kernel(
        query.view(rows, 4096), head_weights, positions, table, codes, scales, weights
    )
    return (
        codes.view(torch.uint8).view(rows, 32, 64),
        scales.view(torch.int32),
    ), weights
