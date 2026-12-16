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

"""Ascend SIMD loader for TokenSpeed's page-planar FP4 global history.

The SIMD unpacking is adapted from deepseek-ai/DeepInfer's Ascend paged
KV loader (Apache-2.0, see THIRDPARTYNOTICES). TokenSpeed reads its own
request spans, resolves its own page tables and writes its BF16 workspace.
"""

import tile_kernels
import tilelang
import tilelang.ascend.language as T


@tilelang.jit(
    out_idx=None,
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
        tilelang.PassConfigKey.TIR_DISABLE_VECTORIZE: True,
    },
)
def _load_planar_history(table_dtype):
    pages = T.dynamic("pages")
    page_stride = T.dynamic("page_stride", dtype="int64")
    requests = T.dynamic("requests")
    table_rows = T.dynamic("table_rows")
    table_cols = T.dynamic("table_cols")
    table_stride = T.dynamic("table_stride", dtype="int64")
    out_rows = T.dynamic("out_rows")
    vector_cores = tile_kernels.get_num_vec_cores()
    tile_rows = 32

    @T.prim_func
    def load_planar_history(
        cache: T.StridedTensor((pages, 18432), (page_stride, 1), T.uint8),
        table: T.StridedTensor(
            (table_rows, table_cols), (table_stride, 1), table_dtype
        ),
        spans: T.Tensor((requests, 3), T.int64),
        out: T.Tensor((out_rows, 512), T.bfloat16),
    ):
        with T.Kernel(vector_cores) as pid:
            # The vector loads unpack up to 256 bytes, including on the last row.
            codes = T.alloc_shared((tile_rows + 1, 256), T.uint8)
            scales = T.alloc_shared((tile_rows + 8, 32), T.uint8)
            result = T.alloc_shared((tile_rows, 512), T.bfloat16)
            for req in T.serial(requests):
                request = spans[req, 0]
                first = spans[req, 1]
                count = spans[req, 2]
                for tile in T.Persistent(
                    [T.ceildiv(count, tile_rows)],
                    vector_cores,
                    pid,
                    group_size=1,
                    num_stages=1,
                ):
                    begin = T.int64(tile) * tile_rows
                    size = T.int32(T.min(count - begin, tile_rows))
                    col = begin // 64
                    block = T.alloc_var(T.int64, 0)
                    if request >= 0 and request < table_rows and col < table_cols:
                        block = T.int64(table[request, col])
                    if block > 0 and block < pages:
                        byte = (begin % 64) * 256
                        sf_byte = 64 * 256 + (begin % 64) * 32
                        code_bytes = T.view(
                            codes, shape=((tile_rows + 1) * 256,), dtype=T.uint8
                        )
                        scale_bytes = T.view(
                            scales, shape=((tile_rows + 8) * 32,), dtype=T.uint8
                        )
                        T.copy(
                            cache[block, byte : byte + size * 256],
                            code_bytes[: size * 256],
                        )
                        T.copy(
                            cache[block, sf_byte : sf_byte + size * 32],
                            scale_bytes[: size * 32],
                        )
                        with T.SimdVF():
                            lanes = T.simd.pset(16)
                            # FP32 -> BF16 leaves each scale in an even register lane.
                            group = T.simd.vshrs(T.simd.vci(0, T.int16), 4, lanes)
                            first_scale = T.simd.vshls(group, 1, lanes)
                            for row in T.serial(size):
                                raw_sf = T.simd.vld(scales[row, 0], dist="UNPK4_B8")
                                sf32 = T.simd.vcvt(
                                    T.reinterpret("float8_e4m3fnx256", raw_sf),
                                    T.float32,
                                    part=0,
                                )
                                words = T.reinterpret(
                                    "uint16x128", T.simd.vcvt(sf32, T.bfloat16)
                                )
                                for part in T.unroll(4, explicit=True):
                                    indices = T.reinterpret(
                                        "uint16x128",
                                        T.simd.vadds(first_scale, part * 16, lanes),
                                    )
                                    sf = T.reinterpret(
                                        "bfloat16x128", T.simd.vselr(words, indices)
                                    )
                                    packed = T.simd.vld(
                                        codes[row, part * 64], dist="UNPK4_B8"
                                    )
                                    val = T.simd.vcvt(
                                        T.reinterpret("float4_e2m1fnx512", packed),
                                        T.bfloat16,
                                        part=0,
                                    )
                                    T.simd.vsts(
                                        result[row, part * 128],
                                        T.simd.vmul(val, sf, lanes),
                                        lanes,
                                        dist="NORM_B16",
                                    )
                    else:
                        with T.SimdVF():
                            lanes = T.simd.pset(16)
                            zero = T.simd.vdup(0, T.uint16, lanes)
                            for row in T.serial(size):
                                for part in T.unroll(4, explicit=True):
                                    T.simd.vsts(
                                        result[row, part * 128],
                                        T.reinterpret("bfloat16x128", zero),
                                        lanes,
                                        dist="NORM_B16",
                                    )
                    T.copy(
                        result[:size, :], out[first + begin : first + begin + size, :]
                    )

    return load_planar_history


def ascend_tile_load_global_histories(cache, table, spans, out, max_rows):
    flat = cache.as_strided((cache.size(0), 64 * 288), (cache.stride(0), 1))
    _load_planar_history(str(table.dtype).removeprefix("torch."))(
        flat, table, spans, out
    )
