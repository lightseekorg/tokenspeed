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

// Stand-alone trtllm-gen MXFP4 SiTU FC1 of the fused MoE: the same runner options
// and cubins as FlashInfer's PermuteGemm1, launched with a caller-chosen config.

#include <map>
#include <memory>
#include <string>
#include <tuple>

#include <tvm/ffi/extra/cuda/device_guard.h>

#include "flashinfer/trtllm/batched_gemm/KernelRunner.h"
#include "flashinfer/trtllm/batched_gemm/trtllmGen_bmm_export/BatchedGemmInterface.h"
#include "flashinfer/trtllm/fused_moe/runner.h"
#include "tvm_ffi_utils.h"

namespace {

namespace btg = batchedGemm::trtllm::gen;
using tensorrt_llm::kernels::TrtllmGenBatchedGemmRunner;
using tensorrt_llm::kernels::TrtllmGenBatchedGemmRunnerOptions;

// Gemm 1 is the SiTU FC1 (MXFP8 out); gemm 2 the BF16 FC2, queried for its scale layout.
TrtllmGenBatchedGemmRunner& runner(int64_t gemm, int64_t tile) {
  TVM_FFI_ICHECK(gemm == 1 || gemm == 2);
  int device;
  TVM_FFI_ICHECK(cudaGetDevice(&device) == cudaSuccess);
  using RunnerKey = std::tuple<int, int64_t, int64_t>;
  static thread_local std::map<RunnerKey, std::unique_ptr<TrtllmGenBatchedGemmRunner>> cache;
  auto& slot = cache[{device, gemm, tile}];
  if (!slot) {
    // Weights are the MMA's A side (transposed output), as in the fused MoE.
    TrtllmGenBatchedGemmRunnerOptions const options{
        .dtypeA = btg::Dtype::MxE2m1,
        .dtypeB = btg::Dtype::MxE4m3,
        .dtypeC = gemm == 1 ? btg::Dtype::MxE4m3 : btg::Dtype::Bfloat16,
        .actType = tensorrt_llm::kernels::ActType::SiTuGlu,
        .eltwiseActType = tensorrt_llm::kernels::EltwiseActType::None,
        .fusedAct = gemm == 1,
        .routeAct = gemm == 1,
        .staticBatch = false,
        .transposeMmaOutput = true,
        .tileSize = static_cast<int32_t>(tile),
        .epilogueTileM = 128,
        .useShuffledMatrix = true,
        .weightLayout = batchedGemm::gemm::MatrixLayout::MajorK};
    slot = std::make_unique<TrtllmGenBatchedGemmRunner>(options);
  }
  return *slot;
}

int32_t max_ctas(int64_t tokens, int64_t top_k, int64_t experts, int64_t tile) {
  return tensorrt_llm::kernels::trtllmgen_moe::Routing::getMaxNumCtasInBatchDim(
      static_cast<int32_t>(tokens), static_cast<int32_t>(top_k), static_cast<int32_t>(experts),
      static_cast<int32_t>(tile));
}

}  // namespace

tvm::ffi::String mxfp4_fc2_input_sf_layout(int64_t tile, int64_t config) {
  return tvm::ffi::String(btg::sfLayoutToString(runner(2, tile).getSfLayoutB(static_cast<int32_t>(config))));
}

int64_t mxfp4_fc2_mma_k(int64_t config) {
  return batchedGemm::batchedGemm::BatchedGemmInterface().getBatchedGemmConfigs()[config].mOptions.mMmaK;
}

int64_t mxfp4_situ_fc1_workspace(int64_t tile, int64_t hidden, int64_t intermediate, int64_t experts,
                                 int64_t tokens, int64_t top_k, int64_t config) {
  return static_cast<int64_t>(runner(1, tile).getWorkspaceSizeInBytes(
      tokens, 2 * intermediate, hidden, {}, tokens, experts, max_ctas(tokens, top_k, experts, tile),
      static_cast<int32_t>(config)));
}

void mxfp4_situ_fc1(TensorView x, TensorView x_scale, TensorView w, TensorView w_scale, TensorView alpha,
                    TensorView beta, TensorView out, TensorView out_scale, TensorView permuted_to_token,
                    TensorView num_ctas, TensorView num_padded, TensorView cta_expert, TensorView cta_limit,
                    TensorView workspace, int64_t tile, int64_t top_k, int64_t config, bool enable_pdl) {
  int64_t const tokens = x.size(0), hidden = x.size(1), experts = w.size(0), n = w.size(1);
  TVM_FFI_ICHECK_EQ(2 * w.size(2), hidden);
  TVM_FFI_ICHECK_EQ(out.size(1), n / 2);
  ffi::CUDADeviceGuard guard(x.device().device_id);
  runner(1, tile).run(
      tokens, n, hidden, {}, tokens, experts, max_ctas(tokens, top_k, experts, tile), x.data_ptr(),
      x_scale.data_ptr(), w.data_ptr(), w_scale.data_ptr(), /* perTokensSfA */ nullptr,
      /* perTokensSfB */ nullptr, /* scaleC */ nullptr, /* scaleGateC */ nullptr, /* bias */ nullptr,
      static_cast<float const*>(alpha.data_ptr()), static_cast<float const*>(beta.data_ptr()),
      /* clampLimit */ nullptr, out.data_ptr(), out_scale.data_ptr(),
      static_cast<int32_t const*>(permuted_to_token.data_ptr()),
      static_cast<int32_t const*>(num_padded.data_ptr()), static_cast<int32_t const*>(cta_expert.data_ptr()),
      static_cast<int32_t const*>(cta_limit.data_ptr()), static_cast<int32_t const*>(num_ctas.data_ptr()),
      /* permutedIdxToBiasRowIdx */ nullptr, workspace.data_ptr(), get_stream(x.device()),
      x.device().device_id, static_cast<int32_t>(config), enable_pdl);
}

namespace flashinfer {
namespace trtllm_cubin_loader {
#include <flashinfer/cubin_loader.h>
}
}  // namespace flashinfer

TVM_FFI_DLL_EXPORT_TYPED_FUNC(mxfp4_fc2_input_sf_layout, mxfp4_fc2_input_sf_layout);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(mxfp4_fc2_mma_k, mxfp4_fc2_mma_k);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(mxfp4_situ_fc1_workspace, mxfp4_situ_fc1_workspace);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(mxfp4_situ_fc1, mxfp4_situ_fc1);
