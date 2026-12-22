/*
 * Copyright (c) 2026 LightSeek Foundation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 */

#include <type_traits>

#include "flashinfer/comm/trtllm_mnnvl_allreduce_fusion.cuh"
#include "tvm_ffi_utils.h"
using namespace flashinfer::trtllm_mnnvl_allreduce_fusion;
using tvm::ffi::Optional;

void trtllm_mnnvl_mhc(
    TensorView x, TensorView residual, TensorView post, TensorView comb, TensorView pre,
    TensorView weight, TensorView residual_out, TensorView norm_out, double eps,
    int64_t rank, int64_t multicast_ptr, int64_t local_ptr,
    TensorView peers, TensorView flags, int64_t capacity_bytes, bool use_oneshot,
    bool pdl) {
  TVM_FFI_ICHECK(x.ndim() == 2);
  int64_t tokens = x.size(0), hidden = x.size(1), nranks = peers.numel();
  TVM_FFI_ICHECK(nranks == 2 || nranks == 4 || nranks == 8 || nranks == 16);
  TVM_FFI_ICHECK(hidden == 5120 && tokens > 0 && tokens <= details::kMnnvlTwoShotMaxToken);
  TVM_FFI_ICHECK(rank >= 0 && rank < nranks && multicast_ptr && local_ptr);
  for (auto t : {x, residual, weight, residual_out, norm_out}) {
    TVM_FFI_ICHECK(t.IsContiguous() && t.device().device_type == kDLCUDA);
    TVM_FFI_ICHECK(t.device().device_id == x.device().device_id);
    TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(t.dtype()), bfloat16_code);
  }
  for (auto t : {post, comb, pre}) {
    TVM_FFI_ICHECK(t.IsContiguous() && t.device().device_type == kDLCUDA);
    TVM_FFI_ICHECK(t.device().device_id == x.device().device_id);
    TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(t.dtype()), float32_code);
  }
  TVM_FFI_ICHECK(residual.numel() == tokens * 4 * hidden);
  TVM_FFI_ICHECK(residual_out.numel() == residual.numel());
  TVM_FFI_ICHECK(norm_out.numel() == x.numel() && weight.numel() == hidden);
  TVM_FFI_ICHECK(post.numel() == tokens * 4 && pre.numel() == tokens * 4);
  TVM_FFI_ICHECK(comb.numel() == tokens * 16 && eps > 0);
  TVM_FFI_ICHECK(peers.ndim() == 1 && peers.IsContiguous() && flags.numel() >= 9);
  TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(flags.dtype()), encode_dlpack_dtype(dl_uint32));
  TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(peers.dtype()), encode_dlpack_dtype(dl_int64));
  for (auto t : {peers, flags}) {
    TVM_FFI_ICHECK(t.IsContiguous() && t.device().device_type == kDLCUDA);
    TVM_FFI_ICHECK(t.device().device_id == x.device().device_id);
  }
  // Communication slots scale with group size, independently of HC's four streams.
  int64_t const lane_tokens = use_oneshot ? tokens * nranks
      : 2 * ((tokens + nranks - 1) / nranks) * nranks;
  int64_t const payload_bytes = lane_tokens * hidden * sizeof(__nv_bfloat16);
  TVM_FFI_ICHECK(capacity_bytes >= payload_bytes);
  cudaSetDevice(x.device().device_id);
  AllReduceFusionParams<__nv_bfloat16> params{};
  params.nranks = nranks;
  params.rank = rank;
  params.size = tokens * hidden;
  params.hidden_dim = hidden;
  params.allreduce_in = x.data_ptr();
  params.residual_in = residual.data_ptr();
  params.residual_out = residual_out.data_ptr();
  params.mhc_post = static_cast<float*>(post.data_ptr());
  params.mhc_pre = static_cast<float*>(pre.data_ptr());
  params.mhc_comb = static_cast<float*>(comb.data_ptr());
  params.rms_gamma = weight.data_ptr();
  params.norm_out = norm_out.data_ptr();
  params.rms_eps = eps;
  params.use_oneshot = use_oneshot;
  params.pattern = AllReduceFusionPattern::kAllReduceMhcNorm;
  params.trigger_completion_at_end = true;
  params.stream = get_stream(x.device());
  MnnvlCommArgs comm{reinterpret_cast<void*>(multicast_ptr),
                    reinterpret_cast<void*>(local_ptr),
                    reinterpret_cast<uint32_t*>(flags.data_ptr()),
                    reinterpret_cast<void* const*>(peers.data_ptr())};
  auto status = mnnvl_dispatch_ranks(params.nranks, [&](auto ranks) {
    return mnnvl_allreduce_fusion_kernel_launcher<AllReduceFusionPattern::kAllReduceMhcNorm,
                                                 __nv_bfloat16, decltype(ranks)::value>(
        params, comm, pdl, /*fp32_acc=*/false);
  });
  TVM_FFI_ICHECK(status == cudaSuccess) << cudaGetErrorString(status);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_mnnvl_mhc, trtllm_mnnvl_mhc);

namespace {
using BF = __nv_bfloat16;
using Vector = flashinfer::vec_t<BF, 8>;
using Params = AllReduceFusionParams<BF>;
constexpr int kHidden = 5120;
constexpr int kRouted = 6;
constexpr int kGroup = 32;

// The tensor parallel expert output still has one row per route. Sum the
// routes in FP32, add the shared expert, then round the local shard once.
// Permuted rows use the GEMM's padded stride. A missing route contributes
// nothing, including when a different EP rank owns that expert.
struct Routes {
  BF const* values;
  int const* index;
  void const* weights;
  BF const* shared;
  int64_t stride;
};

template <typename Weight>
__device__ __forceinline__ Vector local_moe(Routes const& src, int token, int channel) {
  Vector expert[kRouted], shared;
  int idx[kRouted];
  float weight[kRouted];
#pragma unroll
  for (int i = 0; i < kRouted; ++i) {
    idx[i] = src.index[token * kRouted + i];
    weight[i] = static_cast<float>(static_cast<Weight const*>(src.weights)[token * kRouted + i]);
  }
  if (src.shared) shared.load(src.shared + token * kHidden + channel);
#pragma unroll
  for (int i = 0; i < kRouted; ++i) {
    if (idx[i] >= 0) expert[i].load(src.values + idx[i] * src.stride + channel);
  }
  Vector result;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float x = 0.f;
#pragma unroll
    for (int i = 0; i < kRouted; ++i) {
      if (idx[i] >= 0) x = fmaf(weight[i], static_cast<float>(expert[i][j]), x);
    }
    if (src.shared) x += static_cast<float>(shared[j]);
    result[j] = static_cast<BF>(x);
  }
  return result;
}

// Each group of four adjacent lanes supplies 32 channels to the next
// projection. Compute ceil(log2(amax / 448)) from the FP32 bits so ties
// at exact powers of two follow the Triton quantizer.
__device__ __forceinline__ void store_input(Params const& p, Vector v, int token, int lane) {
  float amax = 1.e-4f;
#pragma unroll
  for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(static_cast<float>(v[j])));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2));
  unsigned bits = __float_as_uint(amax * (1.f / 448.f));
  unsigned exp = (bits + 0x7fffffu) >> 23;
  auto out = static_cast<uint8_t*>(p.scale_out);
  if ((lane & 3) == 0) {
    int col = lane / 4;
    out[(col / 4) * 512 + token % 32 * 16 + token / 32 * 4 + col % 4] = exp;
  }
  float scale = __uint_as_float((254u - exp) << 23);
  flashinfer::vec_t<__nv_fp8_e4m3, 8> codes;
#pragma unroll
  for (int j = 0; j < 8; ++j)
    codes[j] = static_cast<__nv_fp8_e4m3>(static_cast<float>(v[j]) * scale);
  codes.store(static_cast<__nv_fp8_e4m3*>(p.quant_out) + token * kHidden + lane * 8);
}

struct MhcJoin : FusedOp<AllReduceFusionPattern::kAllReduceMhcNorm, BF> {
  using Base = FusedOp<AllReduceFusionPattern::kAllReduceMhcNorm, BF>;
  __device__ __forceinline__ MhcJoin(Params const& p, int token, int lane)
      : Base(p, token * (kHidden / 8) + lane, lane) {}
  __device__ __forceinline__ Vector finish(Vector x, Vector gamma, int token) {
    return rms_norm(mhc_post_pre(x, token), gamma);
  }
};

template <typename Weight, int NRanks, bool Quantize>
__global__ void moe_join_mxfp8(Params p, MnnvlCommArgs comm, Routes routes) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  cudaGridDependencySynchronize();
  int const token = blockIdx.x;
  int const lane = cooperative_groups::this_cluster().thread_rank();
  int const channels = lane * 8;
  MnnvlLamportFlags flags(comm.buffer_flags);
  MhcJoin join(p, token, lane);
  Vector gamma;
  gamma.load(static_cast<BF*>(p.rms_gamma) + channels);
  join.load_upstream_inputs();
  Vector contribution = local_moe<Weight>(routes, token, channels);
  if constexpr (Quantize) {
    // Give each padding word of the 128-row scale tile a unique writer.
    for (int word = token * (kHidden / 8) + lane; word < 128 * (kHidden / 128);
         word += gridDim.x * (kHidden / 8)) {
      if ((word % 128) / 4 + (word % 4) * 32 >= gridDim.x)
        static_cast<uint32_t*>(p.scale_out)[word] = 0;
    }
  }
  auto sum = mnnvl_oneshot_exchange<BF, NRanks, false>(contribution, flags, comm, token,
                                                       kHidden, lane, p.rank);
  auto norm = join.finish(sum, gamma, token);
  norm.store(static_cast<BF*>(p.norm_out) + token * kHidden + channels);
  if constexpr (Quantize) store_input(p, norm, token, lane);
  flags.wait_and_update(gridDim.x * NRanks * kHidden * sizeof(BF));
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}
}  // namespace

void trtllm_moe_join(
    TensorView routed, TensorView index, TensorView weights, Optional<TensorView> shared,
    TensorView residual, TensorView post, TensorView comb, TensorView pre, TensorView gamma,
    TensorView residual_out, TensorView norm_out, Optional<TensorView> codes,
    Optional<TensorView> scales, double eps, int64_t rank, int64_t nranks, int64_t multicast_ptr,
    int64_t local_ptr, TensorView flags, int64_t capacity, bool pdl) {
  TVM_FFI_ICHECK(weights.ndim() == 2 && weights.size(1) == kRouted);
  int64_t const rows = weights.size(0);
  TVM_FFI_ICHECK(rows > 0 && rows <= 128 && eps > 0);
  TVM_FFI_ICHECK(nranks == 2 || nranks == 4 || nranks == 8 || nranks == 16);
  TVM_FFI_ICHECK(rank >= 0 && rank < nranks && multicast_ptr && local_ptr);
  TVM_FFI_ICHECK(capacity >= rows * nranks * kHidden * static_cast<int64_t>(sizeof(BF)));
  auto check = [&](TensorView x, int64_t dtype, int64_t count) {
    TVM_FFI_ICHECK(x.IsContiguous() && x.device().device_type == kDLCUDA &&
                   x.device().device_id == routed.device().device_id);
    TVM_FFI_ICHECK(encode_dlpack_dtype(x.dtype()) == dtype && x.numel() == count);
  };
  TVM_FFI_ICHECK(routed.ndim() == 2 && routed.size(1) >= kHidden && routed.size(1) % 8 == 0);
  check(routed, bfloat16_code, routed.numel());
  check(index, encode_dlpack_dtype(dl_int32), rows * kRouted);
  auto wt = encode_dlpack_dtype(weights.dtype());
  TVM_FFI_ICHECK(wt == bfloat16_code || wt == encode_dlpack_dtype(dl_float32));
  check(weights, wt, rows * kRouted);
  // The standalone MoE finalizer also accepts an empty shared tensor.
  bool const has_shared = shared.has_value() && shared.value().numel() != 0;
  if (has_shared) check(shared.value(), bfloat16_code, rows * kHidden);
  for (auto x : {residual, residual_out}) check(x, bfloat16_code, rows * 4 * kHidden);
  for (auto x : {post, pre}) check(x, encode_dlpack_dtype(dl_float32), rows * 4);
  check(comb, encode_dlpack_dtype(dl_float32), rows * 16);
  check(gamma, bfloat16_code, kHidden);
  check(norm_out, bfloat16_code, rows * kHidden);
  TVM_FFI_ICHECK(codes.has_value() == scales.has_value());
  if (codes.has_value()) {
    check(codes.value(), float8_e4m3fn_code, rows * kHidden);
    check(scales.value(), encode_dlpack_dtype(dl_uint8), 128 * kHidden / kGroup);
  }
  TVM_FFI_ICHECK(flags.numel() >= 9);
  check(flags, encode_dlpack_dtype(dl_uint32), flags.numel());
  TVM_FFI_ICHECK(cudaSetDevice(routed.device().device_id) == cudaSuccess);
  Params p{};
  p.nranks = nranks;
  p.rank = rank;
  p.hidden_dim = kHidden;
  p.size = rows * kHidden;
  p.rms_eps = eps;
  p.residual_in = residual.data_ptr();
  p.residual_out = residual_out.data_ptr();
  p.mhc_pre = static_cast<float*>(pre.data_ptr());
  p.mhc_post = static_cast<float*>(post.data_ptr());
  p.mhc_comb = static_cast<float*>(comb.data_ptr());
  p.rms_gamma = gamma.data_ptr();
  p.norm_out = norm_out.data_ptr();
  if (codes.has_value()) {
    p.quant_out = codes.value().data_ptr();
    p.scale_out = scales.value().data_ptr();
  }
  MnnvlCommArgs comm{reinterpret_cast<void*>(multicast_ptr), reinterpret_cast<void*>(local_ptr),
                     static_cast<uint32_t*>(flags.data_ptr()), nullptr};
  Routes r{static_cast<BF const*>(routed.data_ptr()), static_cast<int const*>(index.data_ptr()),
           weights.data_ptr(), has_shared ? static_cast<BF const*>(shared.value().data_ptr()) : nullptr,
           routed.size(1)};
  auto [threads, blocks] = mnnvl_oneshot_grid_config(rows, kHidden, 8);
  TVM_FFI_ICHECK(threads > 0);
  cudaLaunchConfig_t cfg{};
  cudaLaunchAttribute attrs[2]{};
  cfg.stream = get_stream(routed.device());
  cfg.gridDim = dim3(rows, blocks, 1);
  cfg.blockDim = threads;
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = pdl;
  attrs[1].id = cudaLaunchAttributeClusterDimension;
  attrs[1].val.clusterDim.x = 1;
  attrs[1].val.clusterDim.y = blocks;
  attrs[1].val.clusterDim.z = 1;
  cfg.attrs = attrs;
  cfg.numAttrs = 2;
  auto launch = [&](auto ranks, auto quantize) {
    constexpr int nr = decltype(ranks)::value;
    constexpr bool emit_fp8 = decltype(quantize)::value;
    return wt == bfloat16_code
               ? cudaLaunchKernelEx(&cfg, moe_join_mxfp8<BF, nr, emit_fp8>, p, comm, r)
               : cudaLaunchKernelEx(&cfg, moe_join_mxfp8<float, nr, emit_fp8>, p, comm, r);
  };
  auto status = mnnvl_dispatch_ranks(p.nranks, [&](auto ranks) {
    return codes.has_value() ? launch(ranks, std::true_type{}) : launch(ranks, std::false_type{});
  });
  TVM_FFI_ICHECK(status == cudaSuccess) << cudaGetErrorString(status);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(trtllm_moe_join, trtllm_moe_join);
