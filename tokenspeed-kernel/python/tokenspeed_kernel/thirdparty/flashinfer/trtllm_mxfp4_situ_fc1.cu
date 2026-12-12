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

// The fused MoE's trtllm-gen MXFP4 SiTU FC1 and FC2 runners (FlashInfer's options and cubins) by config index.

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

static auto const& gemm_config(int64_t config) {
  batchedGemm::batchedGemm::BatchedGemmInterface bmm;
  TVM_FFI_ICHECK(config >= 0 && config < static_cast<int64_t>(bmm.getNumBatchedGemmConfigs()));
  return bmm.getBatchedGemmConfigs()[config];
}

tvm::ffi::String mxfp4_gemm_config_name(int64_t config) {
  return tvm::ffi::String(gemm_config(config).mFunctionName);
}

// MMA K, split-K slices and cluster Z (K-split CTAs) of a batched-GEMM config.
tvm::ffi::Array<int64_t> mxfp4_gemm_config_k(int64_t config) {
  auto const& options = gemm_config(config).mOptions;
  return {options.mMmaK, options.mNumSlicesForSplitK, options.mClusterDimZ};
}

// Every FC1 (gemm 1) or FC2 (gemm 2) config of the tile, whatever the call shape.
tvm::ffi::Array<int64_t> mxfp4_tile_configs(int64_t gemm, int64_t tile) {
  auto const passing = runner(gemm, tile).getPassingConfigIndices();
  return tvm::ffi::Array<int64_t>(passing.begin(), passing.end());
}

// The tile's FC2 configs valid for a call shape; empty when none is.
tvm::ffi::Array<int64_t> mxfp4_fc2_valid_configs(int64_t tile, int64_t hidden, int64_t intermediate,
                                                 int64_t experts, int64_t tokens, int64_t top_k) {
  try {
    auto const valid = runner(2, tile).getValidConfigIndices(tokens, hidden, intermediate, {}, tokens, experts,
                                                             max_ctas(tokens, top_k, experts, tile));
    return tvm::ffi::Array<int64_t>(valid.begin(), valid.end());
  } catch (tensorrt_llm::kernels::NoValidConfigError const&) {
    return {};
  }
}

// Gemm 1: [tokens, hidden] x [2I, hidden] -> I; gemm 2: [rows, I] x [hidden, I] -> hidden.
int64_t mxfp4_situ_workspace(int64_t gemm, int64_t tile, int64_t hidden, int64_t intermediate,
                             int64_t experts, int64_t tokens, int64_t top_k, int64_t config) {
  int64_t const n = gemm == 1 ? 2 * intermediate : hidden, k = gemm == 1 ? hidden : intermediate;
  return static_cast<int64_t>(runner(gemm, tile).getWorkspaceSizeInBytes(
      tokens, n, k, {}, tokens, experts, max_ctas(tokens, top_k, experts, tile), static_cast<int32_t>(config)));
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

// The trtllm-gen FC2 alone on FC1 rows: the reference a registered down projection must match bit for bit.
void mxfp4_fc2(TensorView x, TensorView x_scale, TensorView w, TensorView w_scale, TensorView out,
               TensorView num_ctas, TensorView num_padded, TensorView cta_expert, TensorView cta_limit,
               TensorView workspace, int64_t tokens, int64_t tile, int64_t top_k, int64_t config, bool enable_pdl) {
  int64_t const experts = w.size(0), hidden = w.size(1), intermediate = 2 * w.size(2);
  TVM_FFI_ICHECK_EQ(x.size(1), intermediate);
  TVM_FFI_ICHECK_EQ(out.size(1), hidden);
  ffi::CUDADeviceGuard guard(x.device().device_id);
  runner(2, tile).run(
      tokens, hidden, intermediate, {}, tokens, experts, max_ctas(tokens, top_k, experts, tile), x.data_ptr(),
      x_scale.data_ptr(), w.data_ptr(), w_scale.data_ptr(), /* perTokensSfA */ nullptr,
      /* perTokensSfB */ nullptr, /* scaleC */ nullptr, /* scaleGateC */ nullptr, /* bias */ nullptr,
      /* alpha */ nullptr, /* beta */ nullptr, /* clampLimit */ nullptr, out.data_ptr(), /* outSfC */ nullptr,
      /* routeMap */ nullptr, static_cast<int32_t const*>(num_padded.data_ptr()),
      static_cast<int32_t const*>(cta_expert.data_ptr()), static_cast<int32_t const*>(cta_limit.data_ptr()),
      static_cast<int32_t const*>(num_ctas.data_ptr()), /* permutedIdxToBiasRowIdx */ nullptr,
      workspace.data_ptr(), get_stream(x.device()), x.device().device_id, static_cast<int32_t>(config),
      enable_pdl);
}

namespace flashinfer {
namespace trtllm_cubin_loader {
#include <flashinfer/cubin_loader.h>
}
}  // namespace flashinfer

TVM_FFI_DLL_EXPORT_TYPED_FUNC(mxfp4_fc2_input_sf_layout, mxfp4_fc2_input_sf_layout);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(mxfp4_gemm_config_name, mxfp4_gemm_config_name);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(mxfp4_gemm_config_k, mxfp4_gemm_config_k);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(mxfp4_tile_configs, mxfp4_tile_configs);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(mxfp4_fc2_valid_configs, mxfp4_fc2_valid_configs);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(mxfp4_situ_workspace, mxfp4_situ_workspace);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(mxfp4_fc2, mxfp4_fc2);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(mxfp4_situ_fc1, mxfp4_situ_fc1);
