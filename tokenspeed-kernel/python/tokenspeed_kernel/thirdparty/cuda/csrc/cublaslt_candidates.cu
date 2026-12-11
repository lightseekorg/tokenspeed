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

#include <cublasLt.h>
#include <cuda_runtime.h>
#include <tvm/ffi/container/map.h>
#include <tvm/ffi/function.h>

#include <array>
#include <memory>
#include <sstream>
#include <type_traits>
#include <vector>

#include "tvm_ffi_utils.h"

namespace {
using tvm::ffi::Function;
using tvm::ffi::Map;
using tvm::ffi::String;
using tvm::ffi::Tensor;

void check(cublasStatus_t status) {
  TVM_FFI_ICHECK_EQ(status, CUBLAS_STATUS_SUCCESS) << "cuBLASLt warmup";
}

template <typename T, auto Destroy, typename Create, typename... Args>
auto descriptor(Create create, Args... args) {
  T handle{};
  check(create(&handle, args...));
  return std::unique_ptr<std::remove_pointer_t<T>, decltype(Destroy)>(handle, Destroy);
}

auto layout(int64_t rows, int64_t cols) {
  return descriptor<cublasLtMatrixLayout_t, cublasLtMatrixLayoutDestroy>(
      cublasLtMatrixLayoutCreate, CUDA_R_16BF, rows, cols, rows);
}

// PyTorch's public tuning file represents a cuBLASLt configuration by these attributes.
String solution_name(const cublasLtMatmulAlgo_t& algo) {
  constexpr std::array attrs = {CUBLASLT_ALGO_CONFIG_ID,
                                CUBLASLT_ALGO_CONFIG_TILE_ID,
                                CUBLASLT_ALGO_CONFIG_STAGES_ID,
                                CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                                CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME,
                                CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING,
                                CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION,
                                CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID,
                                CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID};
  constexpr std::array names = {"id",      "tile",   "stages", "splitk", "red",
                                "swizzle", "custom", "inner",  "cluster"};
  std::ostringstream name;
  name << "Gemm_Cublaslt";
  for (size_t i = 0; i < attrs.size(); ++i) {
    uint32_t value = 0;
    size_t written = 0;
    const size_t bytes = i < 7 ? sizeof(uint32_t) : sizeof(uint16_t);
    check(cublasLtMatmulAlgoConfigGetAttribute(&algo, attrs[i], &value, bytes, &written));
    TVM_FFI_ICHECK_EQ(written, bytes);
    name << '_' << names[i] << '_' << value;
  }
  return name.str();
}

struct Problem {
  std::unique_ptr<std::remove_pointer_t<cublasLtHandle_t>, decltype(&cublasLtDestroy)> lt =
      descriptor<cublasLtHandle_t, cublasLtDestroy>(cublasLtCreate);
  std::unique_ptr<std::remove_pointer_t<cublasLtMatmulDesc_t>, decltype(&cublasLtMatmulDescDestroy)>
      op = descriptor<cublasLtMatmulDesc_t, cublasLtMatmulDescDestroy>(
          cublasLtMatmulDescCreate, CUBLAS_COMPUTE_32F, CUDA_R_32F);
  decltype(layout(1, 1)) weight, input, output;
  Problem(int64_t m, int64_t n, int64_t k)
      : weight(layout(k, n)), input(layout(k, m)), output(layout(n, m)) {
    cublasOperation_t transpose = CUBLAS_OP_T;
    check(cublasLtMatmulDescSetAttribute(op.get(), CUBLASLT_MATMUL_DESC_TRANSA, &transpose,
                                         sizeof(transpose)));
  }
};

Map<String, Function> candidates(Tensor x, Tensor weight, Tensor out, Tensor workspace,
                                 int64_t neighbor_rows, int count) {
  for (const auto& tensor : {x, weight, out, workspace}) {
    TVM_FFI_ICHECK(tensor.device().device_type == kDLCUDA &&
                   tensor.device().device_id == x.device().device_id);
    TVM_FFI_ICHECK(tensor.IsContiguous());
  }
  for (const auto& tensor : {x, weight, out}) {
    TVM_FFI_ICHECK(tensor.ndim() == 2 && encode_dlpack_dtype(tensor.dtype()) == bfloat16_code);
  }
  TVM_FFI_ICHECK(workspace.ndim() == 1 && encode_dlpack_dtype(workspace.dtype()) == uint8_code);
  auto m = x.size(0), n = weight.size(0), k = x.size(1);
  TVM_FFI_ICHECK(weight.size(1) == k && out.size(0) == m && out.size(1) == n);
  TVM_FFI_ICHECK(neighbor_rows > 0 && neighbor_rows <= m && count > 0);
  size_t capacity = workspace.size(0);
  auto p = std::make_shared<Problem>(m, n, k);
  auto pref = descriptor<cublasLtMatmulPreference_t, cublasLtMatmulPreferenceDestroy>(
      cublasLtMatmulPreferenceCreate);
  check(cublasLtMatmulPreferenceSetAttribute(pref.get(), CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                             &capacity, sizeof(capacity)));
  Map<String, Function> result;
  std::vector<cublasLtMatmulHeuristicResult_t> suggestions(count);
  // Borrow suggestions at the neighboring width, but validate and execute only at m.
  for (auto rows : {m, neighbor_rows}) {
    auto in = layout(k, rows), y = layout(n, rows);
    int found = 0;
    check(cublasLtMatmulAlgoGetHeuristic(p->lt.get(), p->op.get(), p->weight.get(), in.get(),
                                         y.get(), y.get(), pref.get(), count, suggestions.data(),
                                         &found));
    for (int i = 0; i < found; ++i) {
      const auto& suggestion = suggestions[i];
      if (suggestion.state != CUBLAS_STATUS_SUCCESS) continue;
      auto algo = suggestion.algo;
      cublasLtMatmulHeuristicResult_t checked{};
      auto status =
          cublasLtMatmulAlgoCheck(p->lt.get(), p->op.get(), p->weight.get(), p->input.get(),
                                  p->output.get(), p->output.get(), &algo, &checked);
      if (status != CUBLAS_STATUS_SUCCESS || checked.state != CUBLAS_STATUS_SUCCESS ||
          checked.workspaceSize > capacity)
        continue;
      auto name = solution_name(algo);
      if (result.count(name)) continue;
      result.Set(
          name, Function::FromTyped([p, algo, x, weight, out, workspace, capacity](int64_t stream) {
            const float alpha = 1, beta = 0;
            check(cublasLtMatmul(p->lt.get(), p->op.get(), &alpha, weight.data_ptr(),
                                 p->weight.get(), x.data_ptr(), p->input.get(), &beta,
                                 out.data_ptr(), p->output.get(), out.data_ptr(), p->output.get(),
                                 &algo, workspace.data_ptr(), capacity,
                                 reinterpret_cast<cudaStream_t>(stream)));
          }));
    }
  }
  return result;
}
}  // namespace
TVM_FFI_DLL_EXPORT_TYPED_FUNC(bf16_projection_candidates, candidates);
