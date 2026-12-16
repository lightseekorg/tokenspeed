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
 */

// Vectorized warp-shuffle BF16 [L, H] -> Sentinel-safe MXFP8 (E4M3 + UE8M0
// int32) quantizer for Kimi-K3 one-sided GenPhase MegaMoE.

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <tvm/ffi/extra/cuda/device_guard.h>

#include <cstdint>
#include <limits>

#include "tvm_ffi_utils.h"

namespace {

__device__ __forceinline__ uint8_t sanitize_e4m3_sentinel(uint8_t b) {
  return (b == 0xFFu) ? 0x7Fu : b;
}

constexpr int kExperts = 896;
constexpr int kLatent = 3584;
constexpr int kTopK = 16;

__device__ __forceinline__ float router_sigmoid(float logit) {
  return __fdiv_rn(1.0f, 1.0f + expf(-logit));
}

// MegaGate's per-lane sort-four and warp winner selection, extended to seven
// 128-expert waves for K3. Include the expert ID in each key to resolve ties.
__device__ __forceinline__ void compare_router_keys(uint64_t &a, uint64_t &b) {
  if (b > a) {
    const uint64_t tmp = a;
    a = b;
    b = tmp;
  }
}

__device__ __forceinline__ int warp_gate_top16(const float *logits,
                                               const float *bias) {
  constexpr int waves = kExperts / 128;
  const int lane = threadIdx.x % 32;
  uint64_t ranked[waves][4];
#pragma unroll
  for (int wave = 0; wave < waves; ++wave) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int expert = wave * 128 + lane * 4 + i;
      const float choice = router_sigmoid(logits[expert]) + bias[expert];
      const float score = isnan(choice) ? -INFINITY : choice;
      const uint32_t bits = __float_as_uint(score == 0.0f ? 0.0f : score);
      const uint32_t ordered =
          bits & 0x80000000u ? ~bits : (bits ^ 0x80000000u);
      ranked[wave][i] = (static_cast<uint64_t>(ordered) << 32) |
                        ~static_cast<uint32_t>(expert);
    }
    auto &group = ranked[wave];
    compare_router_keys(group[0], group[1]);
    compare_router_keys(group[2], group[3]);
    compare_router_keys(group[0], group[2]);
    compare_router_keys(group[1], group[3]);
    compare_router_keys(group[1], group[2]);
  }
  int winner = -1;
#pragma unroll 1
  for (int slot = 0; slot < kTopK; ++slot) {
    uint64_t local = 0;
#pragma unroll
    for (int wave = 0; wave < waves; ++wave)
      if (ranked[wave][0] > local) local = ranked[wave][0];
    const uint32_t score = static_cast<uint32_t>(local >> 32);
    const uint32_t best_score = __reduce_max_sync(0xffffffffu, score);
    const uint32_t inverted_id = static_cast<uint32_t>(local);
    const uint32_t best_id =
        __reduce_max_sync(0xffffffffu, score == best_score ? inverted_id : 0u);
    if (slot == lane) winner = static_cast<int>(~best_id);
    if (score == best_score && inverted_id == best_id) {
#pragma unroll
      for (int wave = 0; wave < waves; ++wave) {
        auto &group = ranked[wave];
        if (group[0] == local) {
          group[0] = group[1];
          group[1] = group[2];
          group[2] = group[3];
          group[3] = 0;
        }
      }
    }
  }
  return winner;
}

__device__ __forceinline__ void rank_row(int64_t tile, const float *router,
                                         const float *bias, float *weights,
                                         int32_t *indices) {
  const int tid = threadIdx.x;
  if (tid >= 32) return;
  __shared__ float chosen_scores[kTopK];
  const float *logits = router + tile * (kExperts + kLatent);
  const int expert = warp_gate_top16(logits, bias);
  if (tid < kTopK) {
    int slot = 0;
#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
      slot += __shfl_sync(0xffffu, expert, k) < expert;
    }
    const float score = router_sigmoid(logits[expert]);
    chosen_scores[slot] = score;
    __syncwarp(0xffffu);
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < kTopK; ++k) sum += chosen_scores[k];
    const float normalized = __fdiv_rn(score, sum != 0.0f ? sum : 1.0f);
    weights[tile * kTopK + slot] = normalized;
    indices[tile * kTopK + slot] = expert;
  }
}

// In the joint launch, the first CTA per row ranks the router prefix.
// The remaining CTAs quantize the latent suffix independently.
template <typename Input>
__global__ void cuda_quant_mxfp8_sentinel_safe(
    const Input *__restrict__ latent, uint8_t *__restrict__ x_fp8,
    int32_t *__restrict__ x_sf, int64_t num_tokens, int64_t k_blocks,
    int64_t latent_stride_m, int64_t x_stride_m, int64_t x_sf_stride_m,
    int64_t x_sf_stride_k, const float *bias, float *weights,
    int32_t *indices) {
  int64_t tile = blockIdx.x;
  if constexpr (sizeof(Input) == sizeof(float)) {
    if (tile < num_tokens) {
      rank_row(tile, latent, bias, weights, indices);
      return;
    }
    tile -= num_tokens;
    latent += kExperts;
  }
  const int64_t warp_global = tile * (blockDim.x >> 5) + (threadIdx.x >> 5);
  const int64_t total_warps = num_tokens * k_blocks;
  if (warp_global >= total_warps) return;

  const int64_t token = warp_global / k_blocks;
  const int64_t k_block = warp_global % k_blocks;
  const int lane = threadIdx.x & 31;
  const int64_t col_start = k_block * 128 + lane * 4;

  const Input *src = latent + token * latent_stride_m + col_start;
  float2 f0, f1;
  if constexpr (sizeof(Input) == sizeof(float)) {
    const float4 v = *reinterpret_cast<const float4 *>(src);
    f0 = __bfloat1622float2(__floats2bfloat162_rn(v.x, v.y));
    f1 = __bfloat1622float2(__floats2bfloat162_rn(v.z, v.w));
  } else {
    const uint2 raw = *reinterpret_cast<const uint2 *>(src);
    f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.x));
    f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw.y));
  }

  float amax =
      fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 4, 8));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 2, 8));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, 1, 8));
  amax = fmaxf(amax, 1.0e-4f);

  const float scale = amax * (1.0f / 448.0f);
  const uint32_t sbits = __float_as_uint(scale);
  uint32_t sexp =
      ((sbits >> 23) & 0xFFu) + (((sbits & 0x7FFFFFu) != 0u) ? 1u : 0u);
  sexp = (sexp < 1u) ? 1u : ((sexp > 254u) ? 254u : sexp);
  const float inv_scale = (sexp <= 253u) ? __uint_as_float((254u - sexp) << 23)
                                         : __uint_as_float(0x00400000u);

  const uint8_t q0 = sanitize_e4m3_sentinel(
      static_cast<uint8_t>(__nv_fp8_e4m3(f0.x * inv_scale).__x));
  const uint8_t q1 = sanitize_e4m3_sentinel(
      static_cast<uint8_t>(__nv_fp8_e4m3(f0.y * inv_scale).__x));
  const uint8_t q2 = sanitize_e4m3_sentinel(
      static_cast<uint8_t>(__nv_fp8_e4m3(f1.x * inv_scale).__x));
  const uint8_t q3 = sanitize_e4m3_sentinel(
      static_cast<uint8_t>(__nv_fp8_e4m3(f1.y * inv_scale).__x));
  const uint32_t packed_fp8 =
      static_cast<uint32_t>(q0) | (static_cast<uint32_t>(q1) << 8) |
      (static_cast<uint32_t>(q2) << 16) | (static_cast<uint32_t>(q3) << 24);
  *reinterpret_cast<uint32_t *>(x_fp8 + token * x_stride_m + col_start) =
      packed_fp8;

  const uint32_t e0 = __shfl_sync(0xffffffff, sexp, 0);
  const uint32_t e1 = __shfl_sync(0xffffffff, sexp, 8);
  const uint32_t e2 = __shfl_sync(0xffffffff, sexp, 16);
  const uint32_t e3 = __shfl_sync(0xffffffff, sexp, 24);
  if (lane == 0) {
    x_sf[token * x_sf_stride_m + k_block * x_sf_stride_k] =
        static_cast<int32_t>(e0 | (e1 << 8) | (e2 << 16) | (e3 << 24));
  }
}

void QuantMxfp8SentinelSafe(TensorView latent, TensorView x_fp8,
                            TensorView x_sf) {
  TVM_FFI_CHECK(latent.ndim() == 2 && x_fp8.ndim() == 2 && x_sf.ndim() == 2,
                ValueError)
      << "latent, x_fp8, and x_sf must be 2D tensors";
  TVM_FFI_CHECK(latent.device().device_type == kDLCUDA, ValueError)
      << "latent must be a CUDA tensor";
  TVM_FFI_CHECK(latent.dtype() == dl_bfloat16, ValueError)
      << "latent must be bfloat16";
  TVM_FFI_CHECK(x_fp8.dtype() == dl_uint8, ValueError) << "x_fp8 must be uint8";
  TVM_FFI_CHECK(x_sf.dtype() == dl_int32, ValueError) << "x_sf must be int32";
  const int64_t rows = latent.size(0);
  const int64_t hidden = latent.size(1);
  TVM_FFI_CHECK(hidden > 0 && hidden % 128 == 0, ValueError)
      << "hidden must be a positive multiple of 128, got " << hidden;
  const int64_t k_blocks = hidden / 128;
  TVM_FFI_CHECK(x_fp8.size(0) == rows && x_fp8.size(1) == hidden, ValueError)
      << "x_fp8 shape mismatch: expected (" << rows << ", " << hidden << ")";
  TVM_FFI_CHECK(x_sf.size(0) == rows && x_sf.size(1) >= k_blocks, ValueError)
      << "x_sf shape mismatch: expected at least (" << rows << ", " << k_blocks
      << ")";
  TVM_FFI_CHECK(latent.stride(1) == 1 && x_fp8.stride(1) == 1, ValueError)
      << "latent and x_fp8 must be contiguous along the hidden dimension";
  const DLDevice dev = latent.device();
  TVM_FFI_CHECK(x_fp8.device().device_type == dev.device_type &&
                    x_fp8.device().device_id == dev.device_id &&
                    x_sf.device().device_type == dev.device_type &&
                    x_sf.device().device_id == dev.device_id,
                ValueError)
      << "latent, x_fp8, and x_sf must reside on the same CUDA device";
  if (rows == 0) return;
  TVM_FFI_CHECK(x_sf.stride(1) == 1 &&
                    (rows == 1 ||
                     (x_fp8.stride(0) >= hidden && x_sf.stride(0) >= k_blocks)),
                ValueError)
      << "outputs require contiguous columns and non-overlapping rows";
  TVM_FFI_CHECK(
      reinterpret_cast<std::uintptr_t>(x_sf.data_ptr()) % alignof(int32_t) == 0,
      ValueError)
      << "x_sf must be 4-byte aligned";
  TVM_FFI_CHECK(
      reinterpret_cast<std::uintptr_t>(latent.data_ptr()) % alignof(uint2) ==
              0 &&
          latent.stride(0) % 4 == 0,
      ValueError)
      << "latent base pointer and row stride must be 8-byte aligned";
  TVM_FFI_CHECK(
      reinterpret_cast<std::uintptr_t>(x_fp8.data_ptr()) % alignof(uint32_t) ==
              0 &&
          x_fp8.stride(0) % static_cast<int64_t>(alignof(uint32_t)) == 0,
      ValueError)
      << "x_fp8 base pointer and row stride must be 4-byte aligned";
  const int64_t total_warps = rows * k_blocks;
  constexpr int64_t warps_per_cta = 8;
  const int64_t blocks =
      total_warps / warps_per_cta + (total_warps % warps_per_cta != 0);
  TVM_FFI_CHECK(blocks <= std::numeric_limits<int>::max(), ValueError)
      << "grid blocks overflow int32: " << blocks;
  tvm::ffi::CUDADeviceGuard guard(dev.device_id);
  cuda_quant_mxfp8_sentinel_safe<<<static_cast<int>(blocks),
                                   static_cast<int>(warps_per_cta * 32), 0,
                                   get_stream(dev)>>>(
      static_cast<const __nv_bfloat16 *>(latent.data_ptr()),
      static_cast<uint8_t *>(x_fp8.data_ptr()),
      static_cast<int32_t *>(x_sf.data_ptr()), rows, k_blocks, latent.stride(0),
      x_fp8.stride(0), x_sf.stride(0), x_sf.stride(1), nullptr, nullptr,
      nullptr);
  const cudaError_t err = cudaGetLastError();
  TVM_FFI_CHECK(err == cudaSuccess, RuntimeError) << cudaGetErrorString(err);
}

void RankAndStage(TensorView projected, TensorView bias, TensorView weights,
                  TensorView ids, TensorView fp8, TensorView sf) {
  const DLDevice dev = projected.device();
  TVM_FFI_CHECK(dev.device_type == kDLCUDA && projected.ndim() == 2, ValueError)
      << "Expected a CUDA projection matrix";
  const int64_t rows = projected.size(0);
  TVM_FFI_CHECK(rows > 0 && rows <= 128, ValueError)
      << "Invalid joint row count";
  auto check = [&](TensorView t, DLDataType dtype, int64_t cols) {
    TVM_FFI_CHECK(t.device().device_type == kDLCUDA &&
                      t.device().device_id == dev.device_id &&
                      t.dtype() == dtype && t.ndim() == 2 &&
                      t.size(0) == rows && t.size(1) == cols &&
                      t.stride(1) == 1 && t.stride(0) == cols &&
                      reinterpret_cast<uintptr_t>(t.data_ptr()) % 4 == 0,
                  ValueError)
        << "Invalid K3 staging matrix";
  };
  check(projected, dl_float32, kExperts + kLatent);
  check(weights, dl_float32, kTopK);
  check(ids, dl_int32, kTopK);
  check(fp8, dl_uint8, kLatent);
  TVM_FFI_CHECK(reinterpret_cast<uintptr_t>(projected.data_ptr()) % 16 == 0 &&
                    bias.ndim() == 1 && bias.size(0) == kExperts &&
                    bias.dtype() == dl_float32 && bias.stride(0) == 1 &&
                    bias.device().device_type == kDLCUDA &&
                    bias.device().device_id == dev.device_id &&
                    reinterpret_cast<uintptr_t>(bias.data_ptr()) % 4 == 0,
                ValueError)
      << "Invalid projection alignment or router bias";
  TVM_FFI_CHECK(sf.ndim() == 2 && sf.size(1) >= kLatent / 128, ValueError)
      << "Invalid packed scale width";
  check(sf, dl_int32, sf.size(1));
  tvm::ffi::CUDADeviceGuard guard(dev.device_id);
  constexpr int blocks = kLatent / 128;
  cuda_quant_mxfp8_sentinel_safe<<<rows + rows * blocks / 4, 128, 0,
                                   get_stream(dev)>>>(
      static_cast<const float *>(projected.data_ptr()),
      static_cast<uint8_t *>(fp8.data_ptr()),
      static_cast<int32_t *>(sf.data_ptr()), rows, blocks, projected.stride(0),
      fp8.stride(0), sf.stride(0), 1,
      static_cast<const float *>(bias.data_ptr()),
      static_cast<float *>(weights.data_ptr()),
      static_cast<int32_t *>(ids.data_ptr()));
  const auto err = cudaGetLastError();
  TVM_FFI_CHECK(err == cudaSuccess, RuntimeError) << cudaGetErrorString(err);
}
}  // namespace

TVM_FFI_DLL_EXPORT_TYPED_FUNC(rank_and_stage, RankAndStage);

TVM_FFI_DLL_EXPORT_TYPED_FUNC(quant_mxfp8_sentinel_safe,
                              QuantMxfp8SentinelSafe);
