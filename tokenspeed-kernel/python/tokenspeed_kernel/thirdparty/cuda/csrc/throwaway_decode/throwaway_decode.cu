// Copyright (c) 2026 LightSeek Foundation
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "score.cuh"
#include "select.cuh"
#include "tvm_ffi_utils.h"

namespace throwaway {
void check(TensorView tensor, DLDataType dtype, int device, int ndim) {
  CHECK_INPUT(tensor);
  TVM_FFI_ICHECK(tensor.device().device_id == device && tensor.dtype() == dtype &&
                 tensor.ndim() == ndim);
  TVM_FFI_ICHECK(reinterpret_cast<uintptr_t>(tensor.data_ptr()) % 16 == 0);
}

void map(desc& d, void* ptr, CUtensorMapDataType type, int x, int y, int z, int X, int Y, int sy,
         int sz2, bool swizzle) {
  cuuint64_t shape[] = {unsigned(x), unsigned(y), unsigned(z)};
  cuuint64_t strides[] = {unsigned(sy), unsigned(sz2)};
  cuuint32_t tile[] = {unsigned(X), unsigned(Y), 1};
  cuuint32_t step[] = {1, 1, 1};
  auto e = cuTensorMapEncodeTiled(
      &d, type, z ? 3 : 2, ptr, shape, strides, tile, step, CU_TENSOR_MAP_INTERLEAVE_NONE,
      swizzle ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_NONE,
      CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TVM_FFI_ICHECK(e == CUDA_SUCCESS) << "TMA descriptor encoding failed: " << int(e);
}

void launch(TensorView q, TensorView sq, TensorView k, TensorView w, TensorView seq,
            TensorView table, TensorView logits, int64_t sms) {
  int device = q.device().device_id;
  check(q, dl_uint8, device, 3);
  check(sq, dl_int32, device, 2);
  check(k, dl_uint8, device, 2);
  check(w, dl_bfloat16, device, 2);
  CHECK_INPUT(seq);
  CHECK_INPUT(table);
  TVM_FFI_ICHECK(seq.device().device_id == device && table.device().device_id == device &&
                 seq.dtype() == dl_int32 && table.dtype() == dl_int32);
  TVM_FFI_ICHECK(seq.ndim() == 1 && table.ndim() == 2 && table.size(0) == seq.size(0));
  check(logits, dl_bfloat16, device, 2);
  int64_t batch = seq.size(0), rows = batch * 6;
  TVM_FFI_ICHECK(batch > 0 && batch <= 65535 && sms > 0 && sms <= 65535);
  TVM_FFI_ICHECK(k.size(1) == 68 && k.size(0) % 64 == 0 && k.size(0) > 0 && k.size(0) <= INT_MAX);
  TVM_FFI_ICHECK(w.size(0) == rows && w.size(1) == 32 && sq.size(0) == rows && sq.size(1) == 32);
  TVM_FFI_ICHECK(q.size(0) == rows && q.size(1) == 32 && q.size(2) == 64);
  TVM_FFI_ICHECK(table.size(1) > 0 && table.size(1) <= (INT_MAX - 256) / 64);
  TVM_FFI_ICHECK(logits.size(0) == rows && logits.size(1) == table.size(1) * 64);
  // The score grid partitions the tile count using unsigned 32-bit products.
  TVM_FFI_ICHECK(std::max(batch, sms) * ((logits.size(1) + 255) / 256) <= UINT_MAX);
  int pages = k.size(0) / 64;
  desc a, bq, c, d, e;
  map(a, q.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, 64, batch * 192, 0, 64, 192, 64, 0, true);
  map(bq, sq.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT32, 32, rows, 0, 32, 6, 128, 0, false);
  map(c, k.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT8, 64, 64, pages, 64, 64, 64, 4352, true);
  map(d, (char*)k.data_ptr() + 4096, CU_TENSOR_MAP_DATA_TYPE_UINT32, 64, pages, 0, 64, 1, 4352, 0,
      false);
  map(e, w.data_ptr(), CU_TENSOR_MAP_DATA_TYPE_UINT16, 32, rows, 0, 32, 6, 64, 0, false);
  constexpr int bytes = sizeof(Storage);
  TVM_FFI_ICHECK(cudaFuncSetAttribute(score, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) ==
                 cudaSuccess);
  score<<<std::max(batch, sms), 512, bytes, get_stream(q.device())>>>(
      (const int*)table.data_ptr(), (const int*)seq.data_ptr(), table.size(1), logits.size(1),
      batch, (bf*)logits.data_ptr(), a, bq, c, d, e);
  TVM_FFI_ICHECK(cudaGetLastError() == cudaSuccess);
}

// With more rows than SMs, three 512-thread CTAs share each row. This
// keeps four CTAs resident per SM without duplicating the entire sample.
void select_slots(TensorView logits, TensorView seq, TensorView table, TensorView out,
                  TensorView lens, int64_t sms) {
  int device = logits.device().device_id;
  check(logits, dl_bfloat16, device, 2);
  check(out, dl_int32, device, 2);
  CHECK_INPUT(lens);
  CHECK_INPUT(seq);
  CHECK_INPUT(table);
  TVM_FFI_ICHECK(seq.device().device_id == device && table.device().device_id == device &&
                 lens.device().device_id == device && lens.dtype() == dl_int32 &&
                 seq.dtype() == dl_int32 && table.dtype() == dl_int32);
  TVM_FFI_ICHECK(seq.ndim() == 1 && table.ndim() == 2 && table.size(0) == seq.size(0) &&
                 lens.ndim() == 1);
  int64_t rows = seq.size(0) * 6;
  TVM_FFI_ICHECK(rows > 0 && seq.size(0) <= 65535 && sms > 0 && sms <= 65535);
  TVM_FFI_ICHECK(logits.size(0) == rows && logits.size(1) == table.size(1) * 64);
  TVM_FFI_ICHECK(logits.size(1) > 0 && logits.size(1) <= INT_MAX - 65536);
  TVM_FFI_ICHECK(out.size(0) == rows && out.size(1) == 2048 && lens.size(0) == rows);
  int budget = 2 * sms / rows;
  auto fn = budget >= 8   ? selection::launch<8, 1024>
            : budget >= 5 ? selection::launch<5, 1024>
            : budget >= 4 ? selection::launch<4, 1024>
            : budget >= 3 ? selection::launch<3, 1024>
            : budget >= 2 ? selection::launch<2, 1024>
                          : selection::launch<3, 512>;
  auto status =
      fn(static_cast<const unsigned short*>(logits.data_ptr()), logits.size(1),
         static_cast<const int*>(seq.data_ptr()), static_cast<const int*>(table.data_ptr()),
         table.size(1), static_cast<int*>(out.data_ptr()), static_cast<int*>(lens.data_ptr()), rows,
         get_stream(logits.device()));
  TVM_FFI_ICHECK(status == cudaSuccess) << cudaGetErrorString(status);
}
}  // namespace throwaway
TVM_FFI_DLL_EXPORT_TYPED_FUNC(paged_scores, throwaway::launch);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(select_slots, throwaway::select_slots);
