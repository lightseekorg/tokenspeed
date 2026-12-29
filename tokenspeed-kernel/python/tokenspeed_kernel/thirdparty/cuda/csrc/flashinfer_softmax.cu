/*
 * Copyright (c) 2026 LightSeek Foundation
 *
 * Vendored from flashinfer/sampling.cuh (Apache-2.0), with the kernel
 * template split on input vs output dtype so bf16/fp16 input folds the
 * upcast into the kernel's load. Output is always fp32.
 * Local change: at a few rows the map-reduce normalize runs one block per (row, slice).
 * Local change: an optional per-row top-k skips greedy rows (top-k 1).
 */

#include <flashinfer/allocator.h>
#include <flashinfer/math.cuh>
#include <flashinfer/reduce_ops.cuh>
#include <flashinfer/sampling.cuh>
#include <flashinfer/utils.cuh>
#include <flashinfer/vec_dtypes.cuh>

#include "tvm_ffi_utils.h"

using tvm::ffi::Optional;

namespace tokenspeed {

using flashinfer::AlignedAllocator;
using flashinfer::MaxReduceOp;
using flashinfer::ceil_div;
using flashinfer::round_up;
using flashinfer::vec_t;
using flashinfer::sampling::OnlineSoftmaxTempStorage;
using flashinfer::sampling::PartialSoftmaxResult;

// Compute (x - max_val) * inv_temp with explicit non-FMA rounding so Pass 1,
// Pass 2, dense, and sparse kernels match bit-for-bit across architectures
// (sm_90, sm_100, sm_103) while keeping max_val in unscaled logit units.
__device__ __forceinline__ float scaled_diff(float x, float max_val, float inv_temp) {
  return __fmul_rn(__fsub_rn(x, max_val), inv_temp);
}

__device__ __forceinline__ float raw_inv_temp(float temperature) {
  // Fast math can flush 1 / T to zero for large finite T; treat it the same as
  // T == 0 so finite logits collapse uniformly to 0 while -inf/+inf/NaN stay intact.
  return temperature == 0.f ? 0.f : 1.f / temperature;
}

__device__ __forceinline__ float normalize_zero_inv_temp_logit(float x, bool zero_inv_temp) {
  if (!zero_inv_temp) return x;
  return isfinite(x) ? 0.f : x;
}

struct ScaledFloat2SoftmaxReduceOp {
  float inv_temp;

  __device__ __forceinline__ float2 operator()(const float2& a, const float2& b) const {
    const float ninf = -cuda::std::numeric_limits<float>::infinity();
    if (a.x == ninf) return b;
    if (b.x == ninf) return a;
    float new_max = max(a.x, b.x);
    float new_denom = __fadd_rn(__fmul_rn(a.y, __expf(scaled_diff(a.x, new_max, inv_temp))),
                                __fmul_rn(b.y, __expf(scaled_diff(b.x, new_max, inv_temp))));
    return make_float2(new_max, new_denom);
  }
};

template <uint32_t BLOCK_THREADS, uint32_t VEC_SIZE, typename DTypeIn,
          typename DTypeOut, bool CACHE_INPUT>
__global__ void OnlineSoftmaxFusedKernel(DTypeIn* logits, DTypeOut* output,
                                         float* temperature_arr, float temperature_val,
                                         const int32_t* skip_top_ks, uint32_t d) {
  const uint32_t bx = blockIdx.x;
  const uint32_t tx = threadIdx.x;
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  // The preceding PDL producer may still be writing per-request temperatures.
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  // Greedy rows (top-k 1) leave their output row unwritten; read after the wait.
  if (skip_top_ks != nullptr && skip_top_ks[bx] == 1) return;
  float temperature = temperature_arr == nullptr ? temperature_val : temperature_arr[bx];
  const float r_inv_temp = raw_inv_temp(temperature);
  const bool zero_inv_temp = r_inv_temp == 0.f;
  const float inv_temp = zero_inv_temp ? 1.f : r_inv_temp;

  using TempStorage = OnlineSoftmaxTempStorage<BLOCK_THREADS>;
  extern __shared__ __align__(alignof(TempStorage)) uint8_t smem[];
  auto& temp_storage = reinterpret_cast<TempStorage&>(smem);

  float* smem_vec_base = nullptr;
  if constexpr (CACHE_INPUT) {
    constexpr size_t vec_alignment = alignof(vec_t<float, VEC_SIZE>);
    size_t aligned_offset = round_up(sizeof(TempStorage), vec_alignment);
    smem_vec_base = reinterpret_cast<float*>(smem + aligned_offset);
  }

  vec_t<DTypeIn, VEC_SIZE> in_vec;
  float raw[VEC_SIZE];

  float running_max = -cuda::std::numeric_limits<float>::infinity();
  float threadlocal_running_denominator = 0.0f;

  // Pass 1: max (in unscaled logit units) + denominator.
#pragma unroll 2
  for (uint32_t i = 0; i < ceil_div(d, BLOCK_THREADS * VEC_SIZE); ++i) {
    in_vec.fill(-cuda::std::numeric_limits<DTypeIn>::infinity());
    bool in_bounds = (i * BLOCK_THREADS + tx) * VEC_SIZE < d;
    if (in_bounds) {
      in_vec.cast_load(logits + bx * d + (i * BLOCK_THREADS + tx) * VEC_SIZE);
    }

#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; ++j) {
      raw[j] = normalize_zero_inv_temp_logit(static_cast<float>(in_vec[j]), zero_inv_temp);
    }

    if constexpr (CACHE_INPUT) {
      if (in_bounds) {
        vec_t<float, VEC_SIZE> cache_vec;
#pragma unroll
        for (uint32_t j = 0; j < VEC_SIZE; ++j) {
          cache_vec[j] = raw[j];
        }
        cache_vec.store(smem_vec_base + (i * BLOCK_THREADS + tx) * VEC_SIZE);
      }
    }

    float thread_max = -cuda::std::numeric_limits<float>::infinity();
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; ++j) {
      thread_max = max(thread_max, raw[j]);
    }
    float block_max = cub::BlockReduce<float, BLOCK_THREADS>(temp_storage.block_prim.reduce)
                          .Reduce(thread_max, MaxReduceOp{});
    if (tx == 0) {
      temp_storage.shared_state.max_val = block_max;
    }
    __syncthreads();
    block_max = temp_storage.shared_state.max_val;
    if (block_max != -cuda::std::numeric_limits<float>::infinity()) {
      float threadlocal_sum = 0.0f;
#pragma unroll
      for (uint32_t j = 0; j < VEC_SIZE; ++j) {
        threadlocal_sum += __expf(scaled_diff(raw[j], block_max, inv_temp));
      }
      float new_max = max(running_max, block_max);
      threadlocal_running_denominator = __fadd_rn(
          __fmul_rn(threadlocal_running_denominator,
                    __expf(scaled_diff(running_max, new_max, inv_temp))),
          __fmul_rn(threadlocal_sum, __expf(scaled_diff(block_max, new_max, inv_temp))));
      running_max = new_max;
    }
  }

  float running_denominator =
      cub::BlockReduce<float, BLOCK_THREADS>(temp_storage.block_prim.reduce)
          .Sum(threadlocal_running_denominator);
  if (tx == 0) {
    temp_storage.shared_state.denominator = running_denominator;
  }
  __syncthreads();
  running_denominator = temp_storage.shared_state.denominator;

  const float final_max = running_max;
  const float inv_denominator = 1.0f / running_denominator;

  // Pass 2: normalize and store.
  vec_t<DTypeOut, VEC_SIZE> prob_vec;
  for (uint32_t i = 0; i < ceil_div(d, BLOCK_THREADS * VEC_SIZE); ++i) {
    bool in_bounds = (i * BLOCK_THREADS + tx) * VEC_SIZE < d;
    if (in_bounds) {
      if constexpr (CACHE_INPUT) {
        vec_t<float, VEC_SIZE> cache_vec;
        cache_vec.load(smem_vec_base + (i * BLOCK_THREADS + tx) * VEC_SIZE);
#pragma unroll
        for (uint32_t j = 0; j < VEC_SIZE; ++j) {
          raw[j] = cache_vec[j];
        }
      } else {
        in_vec.cast_load(logits + bx * d + (i * BLOCK_THREADS + tx) * VEC_SIZE);
#pragma unroll
        for (uint32_t j = 0; j < VEC_SIZE; ++j) {
          raw[j] = normalize_zero_inv_temp_logit(static_cast<float>(in_vec[j]), zero_inv_temp);
        }
      }

#pragma unroll
      for (uint32_t j = 0; j < VEC_SIZE; ++j) {
        float p = __expf(scaled_diff(raw[j], final_max, inv_temp)) * inv_denominator;
        prob_vec[j] = static_cast<DTypeOut>(p);
      }

      prob_vec.cast_store(output + bx * d + (i * BLOCK_THREADS + tx) * VEC_SIZE);
    }
  }
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}

template <uint32_t BLOCK_THREADS, uint32_t VEC_SIZE, typename DTypeIn>
__global__ void OnlineSoftmaxMapKernel(DTypeIn* logits,
                                       PartialSoftmaxResult* partial_results,
                                       float* temperature_arr, float temperature_val,
                                       const int32_t* skip_top_ks, uint32_t d,
                                       uint32_t num_slices) {
  const uint32_t bx = blockIdx.x;
  const uint32_t by = blockIdx.y;  // slice index
  const uint32_t tx = threadIdx.x;
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  // Acquire producer writes before loading temperature, not only logits.
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  // Greedy rows (top-k 1) leave their output row unwritten; read after the wait.
  if (skip_top_ks != nullptr && skip_top_ks[bx] == 1) return;
  float temperature = temperature_arr == nullptr ? temperature_val : temperature_arr[bx];
  const float r_inv_temp = raw_inv_temp(temperature);
  const bool zero_inv_temp = r_inv_temp == 0.f;
  const float inv_temp = zero_inv_temp ? 1.f : r_inv_temp;

  const uint32_t vec_alignment_elems = alignof(vec_t<DTypeIn, VEC_SIZE>) / sizeof(DTypeIn);
  const uint32_t slice_stride = round_up(ceil_div(d, num_slices), vec_alignment_elems);
  const uint32_t slice_start = by * slice_stride;
  if (slice_start >= d) return;
  const uint32_t slice_size = min((by + 1) * slice_stride, d) - slice_start;

  using TempStorage = OnlineSoftmaxTempStorage<BLOCK_THREADS>;
  extern __shared__ __align__(alignof(TempStorage)) uint8_t smem[];
  auto& temp_storage = reinterpret_cast<TempStorage&>(smem);

  vec_t<DTypeIn, VEC_SIZE> in_vec;
  float raw[VEC_SIZE];
  float running_max = -cuda::std::numeric_limits<float>::infinity();
  float threadlocal_running_denominator = 0.0f;

#pragma unroll 2
  for (uint32_t i = 0; i < ceil_div(slice_size, BLOCK_THREADS * VEC_SIZE); ++i) {
    in_vec.fill(-cuda::std::numeric_limits<DTypeIn>::infinity());
    if ((i * BLOCK_THREADS + tx) * VEC_SIZE < slice_size) {
      in_vec.cast_load(logits + bx * d + slice_start + (i * BLOCK_THREADS + tx) * VEC_SIZE);
    }

    float thread_max = -cuda::std::numeric_limits<float>::infinity();
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; ++j) {
      raw[j] = normalize_zero_inv_temp_logit(static_cast<float>(in_vec[j]), zero_inv_temp);
      thread_max = max(thread_max, raw[j]);
    }

    float block_max = cub::BlockReduce<float, BLOCK_THREADS>(temp_storage.block_prim.reduce)
                          .Reduce(thread_max, MaxReduceOp{});
    if (tx == 0) {
      temp_storage.shared_state.max_val = block_max;
    }
    __syncthreads();
    block_max = temp_storage.shared_state.max_val;

    if (block_max != -cuda::std::numeric_limits<float>::infinity()) {
      float threadlocal_sum = 0.0f;
#pragma unroll
      for (uint32_t j = 0; j < VEC_SIZE; ++j) {
        threadlocal_sum += __expf(scaled_diff(raw[j], block_max, inv_temp));
      }
      float new_max = max(running_max, block_max);
      threadlocal_running_denominator = __fadd_rn(
          __fmul_rn(threadlocal_running_denominator,
                    __expf(scaled_diff(running_max, new_max, inv_temp))),
          __fmul_rn(threadlocal_sum, __expf(scaled_diff(block_max, new_max, inv_temp))));
      running_max = new_max;
    }
  }

  float running_denominator =
      cub::BlockReduce<float, BLOCK_THREADS>(temp_storage.block_prim.reduce)
          .Sum(threadlocal_running_denominator);
  if (tx == 0) {
    temp_storage.shared_state.denominator = running_denominator;
    partial_results[bx * num_slices + by] = {running_max, running_denominator};
  }
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}

template <uint32_t BLOCK_THREADS, uint32_t VEC_SIZE, typename DTypeIn, typename DTypeOut>
__global__ void OnlineSoftmaxReduceKernel(DTypeIn* logits, DTypeOut* output,
                                          PartialSoftmaxResult* partial_results,
                                          float* temperature_arr, float temperature_val,
                                          const int32_t* skip_top_ks, uint32_t d,
                                          uint32_t num_slices) {
  const uint32_t bx = blockIdx.x;
  const uint32_t by = blockIdx.y;  // write slice: every slice block combines the same partials
  const uint32_t tx = threadIdx.x;
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  // All dependent inputs, including temperature, must follow the acquire.
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  // Greedy rows (top-k 1) leave their output row unwritten; read after the wait.
  if (skip_top_ks != nullptr && skip_top_ks[bx] == 1) return;
  float temperature = temperature_arr == nullptr ? temperature_val : temperature_arr[bx];
  const float r_inv_temp = raw_inv_temp(temperature);
  const bool zero_inv_temp = r_inv_temp == 0.f;
  const float inv_temp = zero_inv_temp ? 1.f : r_inv_temp;

  using TempStorage = OnlineSoftmaxTempStorage<BLOCK_THREADS>;
  extern __shared__ __align__(alignof(TempStorage)) uint8_t smem[];
  auto& temp_storage = reinterpret_cast<TempStorage&>(smem);

  const ScaledFloat2SoftmaxReduceOp reduce_op{inv_temp};
  float2 thread_aggregate = make_float2(-cuda::std::numeric_limits<float>::infinity(), 0.0f);

  for (uint32_t i = tx; i < num_slices; i += BLOCK_THREADS) {
    PartialSoftmaxResult partial = partial_results[bx * num_slices + i];
    float2 partial_pair = make_float2(partial.max_val, partial.denominator);
    thread_aggregate = reduce_op(thread_aggregate, partial_pair);
  }

  float2 block_result = cub::BlockReduce<float2, BLOCK_THREADS>(temp_storage.block_prim.reduce_pair)
                            .Reduce(thread_aggregate, reduce_op);

  if (tx == 0) {
    temp_storage.shared_state.max_val = block_result.x;
    temp_storage.shared_state.denominator = block_result.y;
  }
  __syncthreads();

  const float final_max = temp_storage.shared_state.max_val;
  const float inv_denominator = 1.0f / temp_storage.shared_state.denominator;

  const uint32_t vec_alignment_elems = alignof(vec_t<DTypeIn, VEC_SIZE>) / sizeof(DTypeIn);
  const uint32_t slice_stride = round_up(ceil_div(d, gridDim.y), vec_alignment_elems);
  const uint32_t slice_start = by * slice_stride;
  const uint32_t slice_size = slice_start < d ? min((by + 1) * slice_stride, d) - slice_start : 0;
  const uint32_t offset = bx * d + slice_start;

  vec_t<DTypeIn, VEC_SIZE> in_vec;
  vec_t<DTypeOut, VEC_SIZE> prob_vec;

  for (uint32_t i = 0; i < ceil_div(slice_size, BLOCK_THREADS * VEC_SIZE); ++i) {
    bool in_bounds = (i * BLOCK_THREADS + tx) * VEC_SIZE < slice_size;
    if (in_bounds) {
      in_vec.cast_load(logits + offset + (i * BLOCK_THREADS + tx) * VEC_SIZE);
#pragma unroll
      for (uint32_t j = 0; j < VEC_SIZE; ++j) {
        const float x =
            normalize_zero_inv_temp_logit(static_cast<float>(in_vec[j]), zero_inv_temp);
        float p = __expf(scaled_diff(x, final_max, inv_temp)) * inv_denominator;
        prob_vec[j] = static_cast<DTypeOut>(p);
      }
      prob_vec.cast_store(output + offset + (i * BLOCK_THREADS + tx) * VEC_SIZE);
    }
  }
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}

template <typename DTypeIn, typename DTypeOut>
cudaError_t OnlineSoftmax(DTypeIn* logits, DTypeOut* output, uint32_t batch_size, uint32_t d,
                          float* temperature_arr, float temperature_val,
                          const int32_t* skip_top_ks, void* workspace_buffer,
                          size_t workspace_buffer_size_in_bytes, bool enable_pdl,
                          cudaStream_t stream = 0) {
  constexpr uint32_t SMALL_BATCH_THRESHOLD = 128;
  constexpr uint32_t LARGE_VOCAB_THRESHOLD = 24576;
  constexpr uint32_t DEFAULT_SLICE_SIZE = 8192;

  // Size vec by max(in, out) so store transactions stay <= 16 bytes.
  constexpr size_t kMaxDtypeSize =
      sizeof(DTypeIn) > sizeof(DTypeOut) ? sizeof(DTypeIn) : sizeof(DTypeOut);
  const uint32_t vec_size = std::gcd(16 / kMaxDtypeSize, d);
  auto compute_capacity = flashinfer::GetCudaComputeCapability();

  DISPATCH_COMPUTE_CAP_NUM_THREADS(
      compute_capacity, BLOCK_THREADS, {DISPATCH_ALIGNED_VEC_SIZE(vec_size, VEC_SIZE, {
        if (batch_size <= SMALL_BATCH_THRESHOLD && d >= LARGE_VOCAB_THRESHOLD) {
          uint32_t num_slices = ceil_div(d, DEFAULT_SLICE_SIZE);
          const size_t partial_buffer_size = batch_size * num_slices * sizeof(PartialSoftmaxResult);
          if (workspace_buffer_size_in_bytes < partial_buffer_size) {
            return cudaErrorInvalidValue;
          }

          AlignedAllocator allocator(workspace_buffer, workspace_buffer_size_in_bytes);
          auto partial_results = allocator.aligned_alloc<PartialSoftmaxResult>(
              partial_buffer_size, alignof(PartialSoftmaxResult), "softmax_workspace");

          dim3 phase1_nblks(batch_size, num_slices);
          dim3 phase1_nthrs(BLOCK_THREADS);
          size_t smem_size = sizeof(OnlineSoftmaxTempStorage<BLOCK_THREADS>);

          auto phase1_kernel = OnlineSoftmaxMapKernel<BLOCK_THREADS, VEC_SIZE, DTypeIn>;
          FLASHINFER_CUDA_CALL(cudaFuncSetAttribute(
              phase1_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
          if (enable_pdl) {
            cudaLaunchAttribute attribute[1];
            attribute[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attribute[0].val.programmaticStreamSerializationAllowed = 1;
            cudaLaunchConfig_t config{
                phase1_nblks, phase1_nthrs, smem_size, stream, attribute, 1};
            FLASHINFER_CUDA_CALL(cudaLaunchKernelEx(&config, phase1_kernel, logits, partial_results,
                                                    temperature_arr, temperature_val, skip_top_ks,
                                                    d, num_slices));
          } else {
            void* args[] = {&logits, &partial_results, &temperature_arr,
                            &temperature_val, &skip_top_ks, &d, &num_slices};
            FLASHINFER_CUDA_CALL(cudaLaunchKernel((void*)phase1_kernel, phase1_nblks, phase1_nthrs,
                                                  args, smem_size, stream));
          }

          // Slices fill the SMs at a few rows; once the rows alone fill a third, whole rows win.
          int device, num_sms;
          FLASHINFER_CUDA_CALL(cudaGetDevice(&device));
          FLASHINFER_CUDA_CALL(
              cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device));
          const uint32_t write_slices =
              batch_size * 3 <= static_cast<uint32_t>(num_sms) ? num_slices : 1;
          dim3 phase2_nblks(batch_size, write_slices);
          dim3 phase2_nthrs(BLOCK_THREADS);
          auto phase2_kernel = OnlineSoftmaxReduceKernel<BLOCK_THREADS, VEC_SIZE, DTypeIn, DTypeOut>;
          FLASHINFER_CUDA_CALL(cudaFuncSetAttribute(
              phase2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
          if (enable_pdl) {
            cudaLaunchAttribute attribute[1];
            attribute[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attribute[0].val.programmaticStreamSerializationAllowed = 1;
            cudaLaunchConfig_t config{
                phase2_nblks, phase2_nthrs, smem_size, stream, attribute, 1};
            FLASHINFER_CUDA_CALL(cudaLaunchKernelEx(&config, phase2_kernel, logits, output,
                                                    partial_results, temperature_arr,
                                                    temperature_val, skip_top_ks, d, num_slices));
          } else {
            void* args[] = {&logits, &output, &partial_results, &temperature_arr,
                            &temperature_val, &skip_top_ks, &d, &num_slices};
            FLASHINFER_CUDA_CALL(cudaLaunchKernel((void*)phase2_kernel, phase2_nblks, phase2_nthrs,
                                                  args, smem_size, stream));
          }
        } else {
          int device, smem_max;
          FLASHINFER_CUDA_CALL(cudaGetDevice(&device));
          FLASHINFER_CUDA_CALL(cudaDeviceGetAttribute(
              &smem_max, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
          uint32_t cache_threshold = 0;
          if (smem_max > (int)sizeof(OnlineSoftmaxTempStorage<BLOCK_THREADS>)) {
            cache_threshold =
                (smem_max - sizeof(OnlineSoftmaxTempStorage<BLOCK_THREADS>)) / sizeof(float) -
                VEC_SIZE;
          }
          const bool cache_input = d <= cache_threshold;

          dim3 nblks(batch_size);
          dim3 nthrs(BLOCK_THREADS);

          const size_t smem_logits_bytes = (round_up(d, VEC_SIZE) + VEC_SIZE) * sizeof(float);
          uint32_t smem_size = sizeof(OnlineSoftmaxTempStorage<BLOCK_THREADS>) +
                               (cache_input ? smem_logits_bytes : 0);

          DISPATCH_SOFTMAX_CACHE_INPUT(cache_input, CACHE_INPUT, {
            auto kernel =
                OnlineSoftmaxFusedKernel<BLOCK_THREADS, VEC_SIZE, DTypeIn, DTypeOut, CACHE_INPUT>;
            FLASHINFER_CUDA_CALL(cudaFuncSetAttribute(
                kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_size));
            if (enable_pdl) {
              cudaLaunchAttribute attribute[1];
              attribute[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
              attribute[0].val.programmaticStreamSerializationAllowed = 1;
              cudaLaunchConfig_t config{nblks, nthrs, smem_size, stream, attribute, 1};
              FLASHINFER_CUDA_CALL(cudaLaunchKernelEx(&config, kernel, logits, output,
                                                      temperature_arr, temperature_val,
                                                      skip_top_ks, d));
            } else {
              void* args[] = {&logits, &output, &temperature_arr, &temperature_val,
                              &skip_top_ks, &d};
              FLASHINFER_CUDA_CALL(
                  cudaLaunchKernel((void*)kernel, nblks, nthrs, args, smem_size, stream));
            }
          });
        }
      })});
  return cudaSuccess;
}

template <uint32_t BLOCK_THREADS, uint32_t VEC_SIZE>
__global__ void SparseOnlineSoftmaxFusedKernel(const int32_t* ids, const float* scores,
                                               float* output, const float* temperature_arr,
                                               float temperature_val, uint32_t vocab_size,
                                               uint32_t top_k) {
  const uint32_t bx = blockIdx.x;
  const uint32_t tx = threadIdx.x;
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  const float temperature = temperature_arr == nullptr ? temperature_val : temperature_arr[bx];
  const float r_inv_temp = raw_inv_temp(temperature);
  const bool zero_inv_temp = r_inv_temp == 0.f;
  const float inv_temp = zero_inv_temp ? 1.f : r_inv_temp;

  constexpr uint32_t TILE_SIZE = BLOCK_THREADS * VEC_SIZE;
  using TempStorage = OnlineSoftmaxTempStorage<BLOCK_THREADS>;
  __shared__ TempStorage temp_storage;
  __shared__ __align__(16) float scratch[TILE_SIZE];

  const float ninf = -cuda::std::numeric_limits<float>::infinity();
  vec_t<float, VEC_SIZE> ninf_vec;
  ninf_vec.fill(ninf);

  vec_t<float, VEC_SIZE> in_vec;
  float running_max = ninf;
  float threadlocal_running_denominator = 0.0f;

  const uint64_t row_base = static_cast<uint64_t>(bx) * top_k;
  const uint32_t num_tiles = ceil_div(vocab_size, TILE_SIZE);
  for (uint32_t i = 0; i < num_tiles; ++i) {
    const uint32_t tile_start = i * TILE_SIZE;
    ninf_vec.store(scratch + tx * VEC_SIZE);
    __syncthreads();
    for (uint32_t c = tx; c < top_k; c += BLOCK_THREADS) {
      int32_t id = ids[row_base + c];
      if (id >= 0) {
        uint32_t within = static_cast<uint32_t>(id) - tile_start;
        if (within < TILE_SIZE && static_cast<uint32_t>(id) < vocab_size) {
          scratch[within] = normalize_zero_inv_temp_logit(scores[row_base + c], zero_inv_temp);
        }
      }
    }
    __syncthreads();

    in_vec.fill(ninf);
    if (tile_start + tx * VEC_SIZE < vocab_size) {
      in_vec.load(scratch + tx * VEC_SIZE);
    }

    float thread_max = ninf;
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; ++j) {
      thread_max = max(thread_max, in_vec[j]);
    }
    float block_max = cub::BlockReduce<float, BLOCK_THREADS>(temp_storage.block_prim.reduce)
                          .Reduce(thread_max, MaxReduceOp{});
    if (tx == 0) {
      temp_storage.shared_state.max_val = block_max;
    }
    __syncthreads();
    block_max = temp_storage.shared_state.max_val;
    if (block_max != -cuda::std::numeric_limits<float>::infinity()) {
      float threadlocal_sum = 0.0f;
#pragma unroll
      for (uint32_t j = 0; j < VEC_SIZE; ++j) {
        threadlocal_sum += __expf(scaled_diff(in_vec[j], block_max, inv_temp));
      }
      float new_max = max(running_max, block_max);
      threadlocal_running_denominator = __fadd_rn(
          __fmul_rn(threadlocal_running_denominator,
                    __expf(scaled_diff(running_max, new_max, inv_temp))),
          __fmul_rn(threadlocal_sum, __expf(scaled_diff(block_max, new_max, inv_temp))));
      running_max = new_max;
    }
    __syncthreads();
  }

  float running_denominator =
      cub::BlockReduce<float, BLOCK_THREADS>(temp_storage.block_prim.reduce)
          .Sum(threadlocal_running_denominator);
  if (tx == 0) {
    temp_storage.shared_state.denominator = running_denominator;
  }
  __syncthreads();

  const float final_max = running_max;
  const float inv_denominator = 1.0f / temp_storage.shared_state.denominator;
  for (uint32_t c = tx; c < top_k; c += BLOCK_THREADS) {
    const float s = normalize_zero_inv_temp_logit(scores[row_base + c], zero_inv_temp);
    output[row_base + c] = __expf(scaled_diff(s, final_max, inv_temp)) * inv_denominator;
  }
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}

template <uint32_t BLOCK_THREADS, uint32_t VEC_SIZE>
__global__ void SparseOnlineSoftmaxMapKernel(const int32_t* ids, const float* scores,
                                             PartialSoftmaxResult* partial_results,
                                             const float* temperature_arr, float temperature_val,
                                             uint32_t vocab_size, uint32_t top_k,
                                             uint32_t num_slices) {
  const uint32_t bx = blockIdx.x;
  const uint32_t by = blockIdx.y;
  const uint32_t tx = threadIdx.x;
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  const float temperature = temperature_arr == nullptr ? temperature_val : temperature_arr[bx];
  const float r_inv_temp = raw_inv_temp(temperature);
  const bool zero_inv_temp = r_inv_temp == 0.f;
  const float inv_temp = zero_inv_temp ? 1.f : r_inv_temp;

  const uint32_t vec_alignment_elems = alignof(vec_t<float, VEC_SIZE>) / sizeof(float);
  const uint32_t slice_stride = round_up(ceil_div(vocab_size, num_slices), vec_alignment_elems);
  const uint32_t slice_start = by * slice_stride;
  if (slice_start >= vocab_size) {
    if (tx == 0) {
      partial_results[static_cast<uint64_t>(bx) * num_slices + by] = {
          -cuda::std::numeric_limits<float>::infinity(), 0.0f};
    }
    return;
  }
  const uint32_t slice_size = min((by + 1) * slice_stride, vocab_size) - slice_start;

  using TempStorage = OnlineSoftmaxTempStorage<BLOCK_THREADS>;
  __shared__ TempStorage temp_storage;
  __shared__ __align__(16) float scratch[8192];

  const float ninf = -cuda::std::numeric_limits<float>::infinity();
  const float4 ninf4 = make_float4(ninf, ninf, ninf, ninf);
  float4* scratch4 = reinterpret_cast<float4*>(scratch);
  const uint32_t num_float4 = ceil_div(slice_size, 4u);
  for (uint32_t i = tx; i < num_float4; i += BLOCK_THREADS) {
    scratch4[i] = ninf4;
  }
  __syncthreads();

  const uint64_t row_base = static_cast<uint64_t>(bx) * top_k;
  for (uint32_t c = tx; c < top_k; c += BLOCK_THREADS) {
    int32_t id = ids[row_base + c];
    if (id >= 0) {
      uint32_t within = static_cast<uint32_t>(id) - slice_start;
      if (within < slice_size) {
        scratch[within] = normalize_zero_inv_temp_logit(scores[row_base + c], zero_inv_temp);
      }
    }
  }
  __syncthreads();

  vec_t<float, VEC_SIZE> in_vec;
  float running_max = ninf;
  float threadlocal_running_denominator = 0.0f;

  const uint32_t iters = ceil_div(slice_size, BLOCK_THREADS * VEC_SIZE);
#pragma unroll 2
  for (uint32_t i = 0; i < iters; ++i) {
    in_vec.fill(ninf);
    if ((i * BLOCK_THREADS + tx) * VEC_SIZE < slice_size) {
      in_vec.load(scratch + (i * BLOCK_THREADS + tx) * VEC_SIZE);
    }

    float thread_max = ninf;
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; ++j) {
      thread_max = max(thread_max, in_vec[j]);
    }

    float block_max = cub::BlockReduce<float, BLOCK_THREADS>(temp_storage.block_prim.reduce)
                          .Reduce(thread_max, MaxReduceOp{});
    if (tx == 0) {
      temp_storage.shared_state.max_val = block_max;
    }
    __syncthreads();
    block_max = temp_storage.shared_state.max_val;

    if (block_max != -cuda::std::numeric_limits<float>::infinity()) {
      float threadlocal_sum = 0.0f;
#pragma unroll
      for (uint32_t j = 0; j < VEC_SIZE; ++j) {
        threadlocal_sum += __expf(scaled_diff(in_vec[j], block_max, inv_temp));
      }
      float new_max = max(running_max, block_max);
      threadlocal_running_denominator = __fadd_rn(
          __fmul_rn(threadlocal_running_denominator,
                    __expf(scaled_diff(running_max, new_max, inv_temp))),
          __fmul_rn(threadlocal_sum, __expf(scaled_diff(block_max, new_max, inv_temp))));
      running_max = new_max;
    }
    __syncthreads();
  }

  float running_denominator =
      cub::BlockReduce<float, BLOCK_THREADS>(temp_storage.block_prim.reduce)
          .Sum(threadlocal_running_denominator);
  if (tx == 0) {
    partial_results[static_cast<uint64_t>(bx) * num_slices + by] = {running_max,
                                                                     running_denominator};
  }
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}

template <uint32_t REDUCE_THREADS>
__global__ void SparseOnlineSoftmaxReduceKernel(const float* scores, float* output,
                                                const PartialSoftmaxResult* partial_results,
                                                const float* temperature_arr, float temperature_val,
                                                uint32_t top_k, uint32_t num_slices) {
  const uint32_t bx = blockIdx.x;
  const uint32_t tx = threadIdx.x;
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  const float temperature = temperature_arr == nullptr ? temperature_val : temperature_arr[bx];
  const float r_inv_temp = raw_inv_temp(temperature);
  const bool zero_inv_temp = r_inv_temp == 0.f;
  const float inv_temp = zero_inv_temp ? 1.f : r_inv_temp;

  using PairReduce = cub::BlockReduce<float2, REDUCE_THREADS>;
  __shared__ typename PairReduce::TempStorage reduce_tmp;
  __shared__ float2 final_norm;

  const ScaledFloat2SoftmaxReduceOp reduce_op{inv_temp};
  float2 thread_aggregate = make_float2(-cuda::std::numeric_limits<float>::infinity(), 0.0f);
  const uint64_t partial_base = static_cast<uint64_t>(bx) * num_slices;
  for (uint32_t i = tx; i < num_slices; i += REDUCE_THREADS) {
    PartialSoftmaxResult partial = partial_results[partial_base + i];
    thread_aggregate = reduce_op(thread_aggregate, make_float2(partial.max_val, partial.denominator));
  }
  float2 block_result = PairReduce(reduce_tmp).Reduce(thread_aggregate, reduce_op);
  if (tx == 0) {
    final_norm = make_float2(block_result.x, 1.0f / block_result.y);
  }
  __syncthreads();

  const float final_max = final_norm.x;
  const float inv_denominator = final_norm.y;
  const uint64_t row_base = static_cast<uint64_t>(bx) * top_k;
  for (uint32_t c = tx; c < top_k; c += REDUCE_THREADS) {
    const float s = normalize_zero_inv_temp_logit(scores[row_base + c], zero_inv_temp);
    output[row_base + c] = __expf(scaled_diff(s, final_max, inv_temp)) * inv_denominator;
  }
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}

template <typename Kernel, typename... Args>
cudaError_t LaunchWithOptionalPdl(Kernel kernel, dim3 grid, dim3 block, size_t smem,
                                  cudaStream_t stream, bool enable_pdl, Args... args) {
  if (enable_pdl) {
    cudaLaunchAttribute attribute[1];
    attribute[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{grid, block, smem, stream, attribute, 1};
    return cudaLaunchKernelEx(&config, kernel, args...);
  }
  kernel<<<grid, block, smem, stream>>>(args...);
  return cudaGetLastError();
}

template <uint32_t BLOCK_THREADS, uint32_t VEC_SIZE>
cudaError_t LaunchSparseOnlineSoftmax(const int32_t* ids, const float* scores, float* output,
                                      uint32_t batch_size, uint32_t top_k, uint32_t vocab_size,
                                      const float* temperature_arr, float temperature_val,
                                      void* workspace_buffer, size_t workspace_buffer_size_in_bytes,
                                      bool enable_pdl, cudaStream_t stream) {
  constexpr uint32_t LARGE_VOCAB_THRESHOLD = 24576;
  constexpr uint32_t DEFAULT_SLICE_SIZE = 8192;
  if (vocab_size >= LARGE_VOCAB_THRESHOLD) {
    const uint32_t num_slices = ceil_div(vocab_size, DEFAULT_SLICE_SIZE);
    const size_t partial_buffer_size =
        static_cast<size_t>(batch_size) * num_slices * sizeof(PartialSoftmaxResult);
    if (workspace_buffer_size_in_bytes < partial_buffer_size) {
      return cudaErrorInvalidValue;
    }
    AlignedAllocator allocator(workspace_buffer, workspace_buffer_size_in_bytes);
    auto partial_results = allocator.aligned_alloc<PartialSoftmaxResult>(
        partial_buffer_size, alignof(PartialSoftmaxResult), "sparse_softmax_workspace");

    FLASHINFER_CUDA_CALL(LaunchWithOptionalPdl(
        SparseOnlineSoftmaxMapKernel<BLOCK_THREADS, VEC_SIZE>, dim3(batch_size, num_slices),
        dim3(BLOCK_THREADS), 0, stream, enable_pdl, ids, scores, partial_results, temperature_arr,
        temperature_val, vocab_size, top_k, num_slices));

    if (num_slices <= 32) {
      FLASHINFER_CUDA_CALL(LaunchWithOptionalPdl(
          SparseOnlineSoftmaxReduceKernel<32>, dim3(batch_size), dim3(32), 0, stream, enable_pdl,
          scores, output, partial_results, temperature_arr, temperature_val, top_k, num_slices));
    } else {
      FLASHINFER_CUDA_CALL(LaunchWithOptionalPdl(
          SparseOnlineSoftmaxReduceKernel<BLOCK_THREADS>, dim3(batch_size), dim3(BLOCK_THREADS), 0,
          stream, enable_pdl, scores, output, partial_results, temperature_arr, temperature_val,
          top_k, num_slices));
    }
  } else {
    FLASHINFER_CUDA_CALL(LaunchWithOptionalPdl(
        SparseOnlineSoftmaxFusedKernel<BLOCK_THREADS, VEC_SIZE>, dim3(batch_size),
        dim3(BLOCK_THREADS), 0, stream, enable_pdl, ids, scores, output, temperature_arr,
        temperature_val, vocab_size, top_k));
  }
  return cudaSuccess;
}

cudaError_t SparseOnlineSoftmax(const int32_t* ids, const float* scores, float* output,
                                uint32_t batch_size, uint32_t top_k, uint32_t vocab_size,
                                const float* temperature_arr, float temperature_val,
                                void* workspace_buffer, size_t workspace_buffer_size_in_bytes,
                                bool enable_pdl, cudaStream_t stream = 0) {
  if (batch_size == 0 || top_k == 0) {
    return cudaSuccess;
  }
  const uint32_t vec_size = std::gcd(16u / static_cast<uint32_t>(sizeof(float)), vocab_size);
  auto compute_capacity = flashinfer::GetCudaComputeCapability();

  DISPATCH_COMPUTE_CAP_NUM_THREADS(compute_capacity, BLOCK_THREADS, {
    if (vec_size == 4) {
      return LaunchSparseOnlineSoftmax<BLOCK_THREADS, 4>(
          ids, scores, output, batch_size, top_k, vocab_size, temperature_arr, temperature_val,
          workspace_buffer, workspace_buffer_size_in_bytes, enable_pdl, stream);
    } else if (vec_size == 2) {
      return LaunchSparseOnlineSoftmax<BLOCK_THREADS, 2>(
          ids, scores, output, batch_size, top_k, vocab_size, temperature_arr, temperature_val,
          workspace_buffer, workspace_buffer_size_in_bytes, enable_pdl, stream);
    } else {
      return LaunchSparseOnlineSoftmax<BLOCK_THREADS, 1>(
          ids, scores, output, batch_size, top_k, vocab_size, temperature_arr, temperature_val,
          workspace_buffer, workspace_buffer_size_in_bytes, enable_pdl, stream);
    }
  });
  return cudaSuccess;
}

}  // namespace tokenspeed

void softmax(TensorView workspace_buffer, TensorView logits, TensorView output,
             Optional<TensorView> maybe_temperature_arr, double temperature_val,
             Optional<TensorView> maybe_skip_top_ks, bool enable_pdl) {
  CHECK_INPUT(workspace_buffer);
  CHECK_INPUT(logits);
  CHECK_INPUT(output);
  CHECK_DIM(2, logits);
  CHECK_DIM(2, output);
  CHECK_SHAPE(logits, output);

  TVM_FFI_ICHECK(output.dtype() == dl_float32)
      << "softmax output must be fp32, got " << output.dtype().code << " "
      << output.dtype().bits;

  if (maybe_temperature_arr.has_value()) {
    CHECK_INPUT(maybe_temperature_arr.value());
    TVM_FFI_ICHECK(maybe_temperature_arr.value().dtype() == dl_float32)
        << "temperature tensor must be fp32";
  }
  if (maybe_skip_top_ks.has_value()) {
    CHECK_INPUT(maybe_skip_top_ks.value());
    TVM_FFI_ICHECK(maybe_skip_top_ks.value().dtype() == dl_int32)
        << "skip_top_ks tensor must be int32";
  }

  unsigned int batch_size = logits.size(0);
  unsigned int vocab_size = logits.size(1);

  cudaSetDevice(logits.device().device_id);
  auto stream = get_stream(logits.device());

  bool ok = DISPATCH_DLPACK_DTYPE_TO_CTYPE_FP32_FP16(logits.dtype(), c_type, [&] {
    cudaError_t status = tokenspeed::OnlineSoftmax<c_type, float>(
        static_cast<c_type*>(logits.data_ptr()),
        static_cast<float*>(output.data_ptr()),
        batch_size,
        vocab_size,
        maybe_temperature_arr.has_value()
            ? static_cast<float*>(maybe_temperature_arr.value().data_ptr())
            : nullptr,
        static_cast<float>(temperature_val),
        maybe_skip_top_ks.has_value()
            ? static_cast<const int32_t*>(maybe_skip_top_ks.value().data_ptr())
            : nullptr,
        workspace_buffer.data_ptr(),
        get_element_size(workspace_buffer) * workspace_buffer.size(0),
        enable_pdl,
        stream);
    TVM_FFI_ICHECK(status == cudaSuccess)
        << "OnlineSoftmax launch failed: " << cudaGetErrorString(status);
    return true;
  });
  TVM_FFI_ICHECK(ok) << "softmax: unsupported input dtype.";
}

void sparse_softmax(TensorView workspace_buffer, TensorView ids, TensorView scores,
                    TensorView output, Optional<TensorView> maybe_temperature_arr,
                    double temperature_val, int64_t vocab_size, bool enable_pdl) {
  CHECK_INPUT(workspace_buffer);
  CHECK_INPUT(ids);
  CHECK_INPUT(scores);
  CHECK_INPUT(output);
  CHECK_DIM(2, ids);
  CHECK_DIM(2, scores);
  CHECK_DIM(2, output);
  CHECK_SHAPE(ids, scores);
  CHECK_SHAPE(scores, output);
  CHECK_DEVICE(ids, scores);
  CHECK_DEVICE(output, scores);

  TVM_FFI_ICHECK(ids.dtype() == dl_int32) << "sparse_softmax ids must be int32";
  TVM_FFI_ICHECK(scores.dtype() == dl_float32) << "sparse_softmax scores must be fp32";
  TVM_FFI_ICHECK(output.dtype() == dl_float32) << "sparse_softmax output must be fp32";
  TVM_FFI_ICHECK(vocab_size > 0) << "sparse_softmax vocab_size must be positive";

  if (maybe_temperature_arr.has_value()) {
    CHECK_INPUT(maybe_temperature_arr.value());
    CHECK_DEVICE(maybe_temperature_arr.value(), scores);
    TVM_FFI_ICHECK(maybe_temperature_arr.value().dtype() == dl_float32)
        << "temperature tensor must be fp32";
    TVM_FFI_ICHECK_EQ(maybe_temperature_arr.value().size(0), scores.size(0));
  }

  unsigned int batch_size = scores.size(0);
  unsigned int top_k = scores.size(1);

  cudaSetDevice(scores.device().device_id);
  auto stream = get_stream(scores.device());
  cudaError_t status = tokenspeed::SparseOnlineSoftmax(
      static_cast<const int32_t*>(ids.data_ptr()),
      static_cast<const float*>(scores.data_ptr()),
      static_cast<float*>(output.data_ptr()),
      batch_size,
      top_k,
      static_cast<uint32_t>(vocab_size),
      maybe_temperature_arr.has_value()
          ? static_cast<const float*>(maybe_temperature_arr.value().data_ptr())
          : nullptr,
      static_cast<float>(temperature_val),
      workspace_buffer.data_ptr(),
      get_element_size(workspace_buffer) * workspace_buffer.size(0),
      enable_pdl,
      stream);
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "SparseOnlineSoftmax launch failed: " << cudaGetErrorString(status);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(softmax, softmax);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(sparse_softmax, sparse_softmax);
