/*
 * Copyright (c) 2024 by FlashInfer team.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#include <flashinfer/sampling.cuh>

#include "tvm_ffi_utils.h"

using namespace flashinfer;
using tvm::ffi::Optional;

namespace {

struct PositiveProb {
  __device__ __forceinline__ bool operator()(float x) const { return x > 0.0f; }
};

struct SparseChainInputs {
  int32_t* predicts;
  int32_t* accept_index;
  int32_t* accept_token_num;
  const int32_t* candidates;
  const float* uniform_samples;
  const float* uniform_samples_for_final_sampling;
  const float* target_probs;
  const float* draft_q;
  const int32_t* draft_q_ids;
  const int32_t* draft_q_slot;
  const int32_t* draft_q_pos;
  const int32_t* draft_pool_indices;
  float* partial;
  uint32_t batch_size;
  uint32_t num_draft_tokens;
  uint32_t draft_q_nodes;
  uint32_t num_slots;
  uint32_t top_k;
  uint32_t vocab_size;
  uint32_t num_tiles;
};

template <uint32_t BLOCK_THREADS, uint32_t VEC_SIZE>
__device__ __forceinline__ void sparse_subtract_tile(
    const SparseChainInputs& a, uint32_t b, uint32_t pool_idx, uint32_t r,
    uint32_t tile, float* map, vec_t<float, VEC_SIZE>& dst) {
  constexpr uint32_t TILE_SIZE = BLOCK_THREADS * VEC_SIZE;
  const uint32_t tx = threadIdx.x;
  const uint32_t start = tile * TILE_SIZE;
  const uint32_t col = start + tx * VEC_SIZE;

  dst.fill(0.0f);
  if (col < a.vocab_size) {
    dst.load(a.target_probs + (static_cast<uint64_t>(b) * a.num_draft_tokens + r) * a.vocab_size +
             col);
  }

  vec_t<float, VEC_SIZE> zero_vec;
  zero_vec.fill(0.0f);
  zero_vec.store(map + tx * VEC_SIZE);
  __syncthreads();

  if (r < a.num_draft_tokens - 1) {
    int32_t q_slot = a.draft_q_slot[static_cast<uint64_t>(pool_idx) * a.draft_q_nodes + r + 1];
    if (q_slot >= 0 && static_cast<uint32_t>(q_slot) < a.num_slots) {
      const uint64_t q_base =
          (static_cast<uint64_t>(pool_idx) * a.num_slots + static_cast<uint32_t>(q_slot)) *
          a.top_k;
      for (uint32_t c = tx; c < a.top_k; c += BLOCK_THREADS) {
        float v = a.draft_q[q_base + c];
        if (v > 0.0f) {
          int32_t id = a.draft_q_ids[q_base + c];
          if (id >= 0 && static_cast<uint32_t>(id) < a.vocab_size) {
            uint32_t within = static_cast<uint32_t>(id) - start;
            if (within < TILE_SIZE) {
              map[within] = v;
            }
          }
        }
      }
    }
  }
  __syncthreads();

  if (col < a.vocab_size) {
    vec_t<float, VEC_SIZE> p_vec;
    p_vec.load(map + tx * VEC_SIZE);
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; ++j) {
      dst[j] = max(dst[j] - p_vec[j], 0.0f);
    }
  }
}

__device__ __forceinline__ float lookup_sparse_q(
    const SparseChainInputs& a, uint32_t pool_idx, uint32_t step, int32_t q_slot,
    int32_t draft_id) {
  const uint64_t q_base =
      (static_cast<uint64_t>(pool_idx) * a.num_slots + static_cast<uint32_t>(q_slot)) * a.top_k;
  int32_t hint = a.draft_q_pos[static_cast<uint64_t>(pool_idx) * a.draft_q_nodes + step + 1];
  if (hint >= 0 && static_cast<uint32_t>(hint) < a.top_k &&
      a.draft_q_ids[q_base + hint] == draft_id) {
    return a.draft_q[q_base + hint];
  }
  for (uint32_t c = 0; c < a.top_k; ++c) {
    if (a.draft_q_ids[q_base + c] == draft_id) {
      return a.draft_q[q_base + c];
    }
  }
  return 0.0f;
}

template <uint32_t BLOCK_THREADS, uint32_t VEC_SIZE>
__global__ void SparseChainVerifySumsKernel(SparseChainInputs a) {
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  constexpr uint32_t TILE_SIZE = BLOCK_THREADS * VEC_SIZE;
  const uint32_t b = blockIdx.y;
  const uint32_t tile = blockIdx.x;
  const uint32_t tx = threadIdx.x;
  const uint32_t pool_idx =
      a.draft_pool_indices ? static_cast<uint32_t>(a.draft_pool_indices[b]) : b;

  __shared__ uint32_t chosen;
  __shared__ __align__(16) float map[TILE_SIZE];
  __shared__ typename sampling::BlockReduce<float, BLOCK_THREADS, sampling::REDUCE_ALGO>::TempStorage
      reduce;

  if (a.num_draft_tokens <= 32) {
    if (tx < 32) {
      bool ok = false;
      int32_t draft_id = 0;
      if (tx < a.num_draft_tokens - 1) {
        draft_id = a.candidates[static_cast<uint64_t>(b) * a.num_draft_tokens + 1 + tx];
        int32_t q_slot =
            a.draft_q_slot[static_cast<uint64_t>(pool_idx) * a.draft_q_nodes + 1 + tx];
        if (q_slot >= 0 && static_cast<uint32_t>(q_slot) < a.num_slots && draft_id >= 0 &&
            static_cast<uint32_t>(draft_id) < a.vocab_size) {
          float q_val = lookup_sparse_q(a, pool_idx, tx, q_slot, draft_id);
          float p_val =
              a.target_probs[(static_cast<uint64_t>(b) * a.num_draft_tokens + tx) * a.vocab_size +
                             static_cast<uint32_t>(draft_id)];
          ok = a.uniform_samples[static_cast<uint64_t>(b) * a.num_draft_tokens + tx] * q_val <
               p_val;
        }
      }
      uint32_t r = static_cast<uint32_t>(__ffs(__ballot_sync(0xffffffffu, !ok)) - 1);
      if (tx == 0) {
        chosen = r;
      }
      if (tile == 0) {
        const uint64_t row_base = static_cast<uint64_t>(b) * a.num_draft_tokens;
        if (tx == 0) {
          a.accept_token_num[b] = static_cast<int32_t>(r);
        }
        if (tx <= r) {
          a.accept_index[row_base + tx] = static_cast<int32_t>(row_base + tx);
        }
        if (tx < r) {
          a.predicts[row_base + tx] = draft_id;
        }
      }
    }
  } else if (tx == 0) {
    const uint64_t row_base = static_cast<uint64_t>(b) * a.num_draft_tokens;
    uint32_t r = 0;
    if (tile == 0) {
      a.accept_index[row_base] = static_cast<int32_t>(row_base);
    }
    for (uint32_t step = 0; step + 1 < a.num_draft_tokens; ++step) {
      int32_t draft_id = a.candidates[row_base + 1 + step];
      int32_t q_slot =
          a.draft_q_slot[static_cast<uint64_t>(pool_idx) * a.draft_q_nodes + 1 + step];
      bool ok = false;
      if (q_slot >= 0 && static_cast<uint32_t>(q_slot) < a.num_slots && draft_id >= 0 &&
          static_cast<uint32_t>(draft_id) < a.vocab_size) {
        float q_val = lookup_sparse_q(a, pool_idx, step, q_slot, draft_id);
        float p_val =
            a.target_probs[(row_base + step) * a.vocab_size + static_cast<uint32_t>(draft_id)];
        ok = a.uniform_samples[row_base + step] * q_val < p_val;
      }
      if (!ok) {
        break;
      }
      if (tile == 0) {
        a.predicts[row_base + step] = draft_id;
        a.accept_index[row_base + step + 1] = static_cast<int32_t>(row_base + step + 1);
      }
      r = step + 1;
    }
    chosen = r;
    if (tile == 0) {
      a.accept_token_num[b] = static_cast<int32_t>(r);
    }
  }
  __syncthreads();

  vec_t<float, VEC_SIZE> v;
  sparse_subtract_tile<BLOCK_THREADS, VEC_SIZE>(a, b, pool_idx, chosen, tile, map, v);
  float src[VEC_SIZE];
#pragma unroll
  for (uint32_t j = 0; j < VEC_SIZE; ++j) {
    src[j] = v[j];
  }
  float mass =
      sampling::BlockReduce<float, BLOCK_THREADS, sampling::REDUCE_ALGO>(reduce)
          .template Sum<VEC_SIZE>(src);
  if (tx == 0) {
    a.partial[static_cast<uint64_t>(b) * a.num_tiles + tile] = mass;
  }
}

template <uint32_t BLOCK_THREADS, uint32_t VEC_SIZE, bool DETERMINISTIC>
__global__ void SparseChainVerifyDrawKernel(SparseChainInputs a) {
  constexpr uint32_t TILE_SIZE = BLOCK_THREADS * VEC_SIZE;
  using Tmp =
      sampling::SamplingTempStorage<BLOCK_THREADS, sampling::SCAN_ALGO, sampling::REDUCE_ALGO>;
  const uint32_t b = blockIdx.x;
  const uint32_t tx = threadIdx.x;
  const uint32_t pool_idx =
      a.draft_pool_indices ? static_cast<uint32_t>(a.draft_pool_indices[b]) : b;

  extern __shared__ __align__(16) uint8_t smem[];
  auto* work = reinterpret_cast<Tmp*>(smem);
  size_t map_off = round_up(sizeof(Tmp), static_cast<size_t>(16));
  auto* map = reinterpret_cast<float*>(smem + map_off);
  size_t cdf_off = round_up(map_off + TILE_SIZE * sizeof(float), static_cast<size_t>(16));
  auto* cdf = reinterpret_cast<float*>(smem + cdf_off);
  __shared__ float u;

  for (uint32_t i = tx; i < a.num_tiles; i += BLOCK_THREADS) {
    cdf[i] = a.partial[static_cast<uint64_t>(b) * a.num_tiles + i];
  }
  __syncthreads();

  if (tx == 0) {
    float x = 0.0f;
    for (uint32_t i = 0; i < a.num_tiles; ++i) {
      x = __fadd_rn(x, cdf[i]);
      cdf[i] = x;
    }
    u = __fmul_rn(x, a.uniform_samples_for_final_sampling[b]);
    work->sampled_id = static_cast<int32_t>(a.vocab_size - 1);
  }
  __syncthreads();

  const uint32_t r = static_cast<uint32_t>(a.accept_token_num[b]);
  uint32_t lo = 0;
  uint32_t hi = a.num_tiles;
  while (lo < hi) {
    uint32_t mid = (lo + hi) >> 1;
    if (cdf[mid] > u) {
      hi = mid;
    } else {
      lo = mid + 1;
    }
  }
  if (lo < a.num_tiles) {
    float prefix = lo > 0 ? cdf[lo - 1] : 0.0f;
    vec_t<float, VEC_SIZE> v;
    sparse_subtract_tile<BLOCK_THREADS, VEC_SIZE>(a, b, pool_idx, r, lo, map, v);
    sampling::DeviceSamplingFromProb<VEC_SIZE, BLOCK_THREADS, sampling::SCAN_ALGO,
                                     sampling::REDUCE_ALGO, DETERMINISTIC, false>(
        lo, a.vocab_size, PositiveProb{}, u, v, prefix, work);
  }
  __syncthreads();

  if (tx == 0) {
    a.predicts[static_cast<uint64_t>(b) * a.num_draft_tokens + r] = work->sampled_id;
  }
}

template <uint32_t BLOCK_THREADS, uint32_t VEC_SIZE, bool DETERMINISTIC>
cudaError_t LaunchSparseChainVerify(const SparseChainInputs& inputs, bool enable_pdl,
                                    cudaStream_t stream) {
  constexpr uint32_t TILE_SIZE = BLOCK_THREADS * VEC_SIZE;
  using Tmp =
      sampling::SamplingTempStorage<BLOCK_THREADS, sampling::SCAN_ALGO, sampling::REDUCE_ALGO>;
  const size_t map_off = round_up(sizeof(Tmp), static_cast<size_t>(16));
  const size_t cdf_off = round_up(map_off + TILE_SIZE * sizeof(float), static_cast<size_t>(16));
  const size_t draw_smem = cdf_off + static_cast<size_t>(inputs.num_tiles) * sizeof(float);

  auto sums_kernel = SparseChainVerifySumsKernel<BLOCK_THREADS, VEC_SIZE>;
  auto draw_kernel = SparseChainVerifyDrawKernel<BLOCK_THREADS, VEC_SIZE, DETERMINISTIC>;
  cudaError_t status = cudaSuccess;
  if (draw_smem > 48 * 1024) {
    status = cudaFuncSetAttribute(
        draw_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(draw_smem));
    if (status != cudaSuccess) {
      return status;
    }
  }
  if (enable_pdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(inputs.num_tiles, inputs.batch_size);
    cfg.blockDim = dim3(BLOCK_THREADS);
    cfg.stream = stream;
    cudaLaunchAttribute attr = {};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.numAttrs = 1;
    cfg.attrs = &attr;
    status = cudaLaunchKernelEx(&cfg, sums_kernel, inputs);
  } else {
    sums_kernel<<<dim3(inputs.num_tiles, inputs.batch_size), BLOCK_THREADS, 0, stream>>>(inputs);
    status = cudaGetLastError();
  }
  if (status != cudaSuccess) {
    return status;
  }
  // Regular stream dependency between sums and draw is required because
  // draw consumes all num_tiles partial masses written by sums.
  draw_kernel<<<inputs.batch_size, BLOCK_THREADS, draw_smem, stream>>>(inputs);
  return cudaGetLastError();
}

}  // namespace

void verify_chain_greedy(
    TensorView predicts,
    TensorView accept_index,
    TensorView accept_token_num,
    TensorView candidates,
    TensorView target_predict,
    uint64_t batch_size,
    uint64_t num_draft_tokens,
    bool enable_pdl)
{
  int bs = static_cast<int>(batch_size);
  int draft_tokens = static_cast<int>(num_draft_tokens);
  TVM_FFI_ICHECK_EQ(bs, accept_index.size(0));
  TVM_FFI_ICHECK_EQ(draft_tokens, accept_index.size(1));
  TVM_FFI_ICHECK_EQ(bs, accept_token_num.size(0));
  TVM_FFI_ICHECK_EQ(bs, candidates.size(0));
  TVM_FFI_ICHECK_EQ(draft_tokens, candidates.size(1));
  TVM_FFI_ICHECK_EQ(bs, target_predict.size(0));
  TVM_FFI_ICHECK_EQ(predicts.dtype(), dl_int32);
  TVM_FFI_ICHECK_EQ(accept_index.dtype(), dl_int32);
  TVM_FFI_ICHECK_EQ(accept_token_num.dtype(), dl_int32);
  TVM_FFI_ICHECK_EQ(candidates.dtype(), dl_int32);
  TVM_FFI_ICHECK_EQ(target_predict.dtype(), dl_int64);

  auto stream = get_stream(predicts.device());
  cudaError_t status = sampling::VerifyChainGreedy(
    static_cast<int32_t*>(predicts.data_ptr()),
    static_cast<int32_t*>(accept_index.data_ptr()),
    static_cast<int32_t*>(accept_token_num.data_ptr()),
    static_cast<int32_t*>(candidates.data_ptr()),
    static_cast<int64_t*>(target_predict.data_ptr()),
    bs,
    draft_tokens,
    enable_pdl,
    stream
  );
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "VerifyChainGreedy failed with error code " << cudaGetErrorString(status);
}

void chain_speculative_sampling_target_only(
    TensorView predicts,
    TensorView accept_index,
    TensorView accept_token_num,
    TensorView candidates,
    TensorView uniform_samples,
    TensorView uniform_samples_for_final_sampling,
    TensorView target_probs,
    Optional<TensorView> draft_probs,
    double threshold_single,
    double threshold_acc,
    bool deterministic,
    bool use_draft_prob,
    double reject_draft_prob_threshold,
    bool enable_pdl,
    Optional<TensorView> draft_pool_indices
) {
  CHECK_INPUT(candidates);
  CHECK_INPUT(uniform_samples);
  CHECK_INPUT(uniform_samples_for_final_sampling);
  CHECK_INPUT(target_probs);
  auto device = target_probs.device();
  CHECK_DIM(1, predicts);
  CHECK_DIM(2, accept_index);
  CHECK_DIM(1, accept_token_num);
  CHECK_DIM(2, candidates);
  CHECK_DIM(2, uniform_samples);
  CHECK_DIM(3, target_probs);
  unsigned int batch_size = uniform_samples.size(0);
  unsigned int num_draft_tokens = candidates.size(1);
  unsigned int vocab_size = target_probs.size(2);
  TVM_FFI_ICHECK_EQ(batch_size, candidates.size(0));
  TVM_FFI_ICHECK_EQ(batch_size, target_probs.size(0));
  TVM_FFI_ICHECK_EQ(num_draft_tokens, uniform_samples.size(1));
  TVM_FFI_ICHECK_EQ(num_draft_tokens, target_probs.size(1));
  TVM_FFI_ICHECK_EQ(vocab_size, target_probs.size(2));
  TVM_FFI_ICHECK_EQ(batch_size, accept_index.size(0));
  TVM_FFI_ICHECK_EQ(batch_size, accept_token_num.size(0));
  TVM_FFI_ICHECK_GE(threshold_single, 0);
  TVM_FFI_ICHECK_GE(1, threshold_single);
  TVM_FFI_ICHECK_GE(threshold_acc, 0);
  TVM_FFI_ICHECK_GE(1, threshold_acc);
  // A real probability never exceeds 1, so the sentinel test
  // (draft_prob > threshold) must stay false for every recorded row.
  TVM_FFI_ICHECK_GE(reject_draft_prob_threshold, 1.0)
      << "reject_draft_prob_threshold must be >= 1.0";
  TVM_FFI_ICHECK(!use_draft_prob || draft_probs.has_value())
      << "use_draft_prob requires the recorded draft_probs";

  const int32_t* draft_pool_indices_ptr = nullptr;
  if (draft_pool_indices.has_value()) {
    TVM_FFI_ICHECK(use_draft_prob && draft_probs.has_value())
        << "draft_pool_indices requires recorded draft-probability verification";
    CHECK_INPUT(draft_pool_indices.value());
    CHECK_DIM(1, draft_pool_indices.value());
    CHECK_DEVICE(draft_pool_indices.value(), target_probs);
    TVM_FFI_ICHECK_EQ(draft_pool_indices.value().dtype(), dl_int32);
    TVM_FFI_ICHECK_EQ(draft_pool_indices.value().size(0), batch_size);
    draft_pool_indices_ptr = static_cast<const int32_t*>(draft_pool_indices.value().data_ptr());
  }
  float* draft_probs_ptr = nullptr;
  if (draft_probs.has_value()) {
    CHECK_INPUT(draft_probs.value());
    CHECK_DIM(3, draft_probs.value());
    CHECK_DEVICE(draft_probs.value(), target_probs);
    TVM_FFI_ICHECK_EQ(draft_probs.value().dtype(), dl_float32);
    if (!draft_pool_indices.has_value()) {
      TVM_FFI_ICHECK_EQ(batch_size, draft_probs.value().size(0));
    }
    TVM_FFI_ICHECK_EQ(num_draft_tokens, draft_probs.value().size(1));
    TVM_FFI_ICHECK_EQ(vocab_size, draft_probs.value().size(2));
    draft_probs_ptr = static_cast<float*>(draft_probs.value().data_ptr());
  }

  auto stream = get_stream(target_probs.device());
  cudaError_t status = sampling::ChainSpeculativeSamplingTargetOnly<float, int32_t>(
      static_cast<int32_t*>(predicts.data_ptr()),
      static_cast<int32_t*>(accept_index.data_ptr()),
      static_cast<int32_t*>(accept_token_num.data_ptr()),
      static_cast<int32_t*>(candidates.data_ptr()),
      static_cast<float*>(uniform_samples.data_ptr()),
      static_cast<float*>(uniform_samples_for_final_sampling.data_ptr()),
      static_cast<float*>(target_probs.data_ptr()),
      draft_probs_ptr,
      draft_pool_indices_ptr,
      static_cast<uint32_t>(batch_size),
      static_cast<uint32_t>(num_draft_tokens),
      static_cast<uint32_t>(vocab_size),
      use_draft_prob,
      static_cast<float>(reject_draft_prob_threshold),
      static_cast<float>(threshold_single),
      static_cast<float>(threshold_acc),
      deterministic,
      enable_pdl,
      stream);

    TVM_FFI_ICHECK(status == cudaSuccess)
      << "ChainSpeculativeSamplingTargetOnly failed with error code " << cudaGetErrorString(status);
}

void chain_speculative_sampling_sparse_q(
    TensorView predicts,
    TensorView accept_index,
    TensorView accept_token_num,
    TensorView candidates,
    TensorView uniform_samples,
    TensorView uniform_samples_for_final_sampling,
    TensorView target_probs,
    TensorView draft_q,
    TensorView draft_q_ids,
    TensorView draft_q_slot,
    TensorView draft_q_pos,
    Optional<TensorView> draft_pool_indices,
    TensorView scratch,
    bool deterministic,
    bool enable_pdl) {
  CHECK_INPUT(predicts);
  CHECK_INPUT(accept_index);
  CHECK_INPUT(accept_token_num);
  CHECK_INPUT(candidates);
  CHECK_INPUT(uniform_samples);
  CHECK_INPUT(uniform_samples_for_final_sampling);
  CHECK_INPUT(target_probs);
  CHECK_INPUT(draft_q);
  CHECK_INPUT(draft_q_ids);
  CHECK_INPUT(draft_q_slot);
  CHECK_INPUT(draft_q_pos);
  CHECK_INPUT(scratch);

  CHECK_DIM(1, predicts);
  CHECK_DIM(2, accept_index);
  CHECK_DIM(1, accept_token_num);
  CHECK_DIM(2, candidates);
  CHECK_DIM(2, uniform_samples);
  CHECK_DIM(1, uniform_samples_for_final_sampling);
  CHECK_DIM(3, target_probs);
  CHECK_DIM(3, draft_q);
  CHECK_DIM(3, draft_q_ids);
  CHECK_DIM(2, draft_q_slot);
  CHECK_DIM(2, draft_q_pos);
  CHECK_DIM(2, scratch);

  CHECK_DEVICE(predicts, target_probs);
  CHECK_DEVICE(accept_index, target_probs);
  CHECK_DEVICE(accept_token_num, target_probs);
  CHECK_DEVICE(candidates, target_probs);
  CHECK_DEVICE(uniform_samples, target_probs);
  CHECK_DEVICE(uniform_samples_for_final_sampling, target_probs);
  CHECK_DEVICE(draft_q, target_probs);
  CHECK_DEVICE(draft_q_ids, target_probs);
  CHECK_DEVICE(draft_q_slot, target_probs);
  CHECK_DEVICE(draft_q_pos, target_probs);
  CHECK_DEVICE(scratch, target_probs);

  TVM_FFI_ICHECK_EQ(predicts.dtype(), dl_int32);
  TVM_FFI_ICHECK_EQ(accept_index.dtype(), dl_int32);
  TVM_FFI_ICHECK_EQ(accept_token_num.dtype(), dl_int32);
  TVM_FFI_ICHECK_EQ(candidates.dtype(), dl_int32);
  TVM_FFI_ICHECK_EQ(uniform_samples.dtype(), dl_float32);
  TVM_FFI_ICHECK_EQ(uniform_samples_for_final_sampling.dtype(), dl_float32);
  TVM_FFI_ICHECK_EQ(target_probs.dtype(), dl_float32);
  TVM_FFI_ICHECK_EQ(draft_q.dtype(), dl_float32);
  TVM_FFI_ICHECK_EQ(draft_q_ids.dtype(), dl_int32);
  TVM_FFI_ICHECK_EQ(draft_q_slot.dtype(), dl_int32);
  TVM_FFI_ICHECK_EQ(draft_q_pos.dtype(), dl_int32);
  TVM_FFI_ICHECK_EQ(scratch.dtype(), dl_float32);

  const uint32_t batch_size = static_cast<uint32_t>(candidates.size(0));
  const uint32_t num_draft_tokens = static_cast<uint32_t>(candidates.size(1));
  const uint32_t vocab_size = static_cast<uint32_t>(target_probs.size(2));
  const uint32_t pool_rows = static_cast<uint32_t>(draft_q.size(0));
  const uint32_t num_slots = static_cast<uint32_t>(draft_q.size(1));
  const uint32_t top_k = static_cast<uint32_t>(draft_q.size(2));
  const uint32_t draft_q_nodes = static_cast<uint32_t>(draft_q_slot.size(1));

  TVM_FFI_ICHECK_GE(num_draft_tokens, 1u);
  TVM_FFI_ICHECK_GE(vocab_size, 1u);
  TVM_FFI_ICHECK_GE(top_k, 1u);
  TVM_FFI_ICHECK_EQ(predicts.size(0), static_cast<int64_t>(batch_size) * num_draft_tokens);
  TVM_FFI_ICHECK_EQ(accept_index.size(0), batch_size);
  TVM_FFI_ICHECK_EQ(accept_index.size(1), num_draft_tokens);
  TVM_FFI_ICHECK_EQ(accept_token_num.size(0), batch_size);
  TVM_FFI_ICHECK_EQ(uniform_samples.size(0), batch_size);
  TVM_FFI_ICHECK_EQ(uniform_samples.size(1), num_draft_tokens);
  TVM_FFI_ICHECK_EQ(uniform_samples_for_final_sampling.size(0), batch_size);
  TVM_FFI_ICHECK_EQ(target_probs.size(0), batch_size);
  TVM_FFI_ICHECK_EQ(target_probs.size(1), num_draft_tokens);
  TVM_FFI_ICHECK_EQ(draft_q_ids.size(0), pool_rows);
  TVM_FFI_ICHECK_EQ(draft_q_ids.size(1), num_slots);
  TVM_FFI_ICHECK_EQ(draft_q_ids.size(2), top_k);
  TVM_FFI_ICHECK_EQ(draft_q_slot.size(0), pool_rows);
  TVM_FFI_ICHECK_GE(draft_q_nodes, num_draft_tokens);
  TVM_FFI_ICHECK_EQ(draft_q_pos.size(0), pool_rows);
  TVM_FFI_ICHECK_EQ(draft_q_pos.size(1), draft_q_nodes);

  const int32_t* draft_pool_indices_ptr = nullptr;
  if (draft_pool_indices.has_value()) {
    CHECK_INPUT(draft_pool_indices.value());
    CHECK_DIM(1, draft_pool_indices.value());
    CHECK_DEVICE(draft_pool_indices.value(), target_probs);
    TVM_FFI_ICHECK_EQ(draft_pool_indices.value().dtype(), dl_int32);
    TVM_FFI_ICHECK_EQ(draft_pool_indices.value().size(0), batch_size);
    draft_pool_indices_ptr = static_cast<const int32_t*>(draft_pool_indices.value().data_ptr());
  } else {
    TVM_FFI_ICHECK_GE(pool_rows, batch_size);
  }

  if (batch_size == 0) {
    return;
  }

  constexpr uint32_t BLOCK_THREADS = 1024;
  const uint32_t vec_size = std::gcd(16u / static_cast<uint32_t>(sizeof(float)), vocab_size);
  const uint32_t num_tiles = ceil_div(vocab_size, BLOCK_THREADS * vec_size);
  TVM_FFI_ICHECK_EQ(scratch.size(0), batch_size);
  TVM_FFI_ICHECK_GE(scratch.size(1), static_cast<int64_t>(num_tiles));

  SparseChainInputs inputs{
      static_cast<int32_t*>(predicts.data_ptr()),
      static_cast<int32_t*>(accept_index.data_ptr()),
      static_cast<int32_t*>(accept_token_num.data_ptr()),
      static_cast<const int32_t*>(candidates.data_ptr()),
      static_cast<const float*>(uniform_samples.data_ptr()),
      static_cast<const float*>(uniform_samples_for_final_sampling.data_ptr()),
      static_cast<const float*>(target_probs.data_ptr()),
      static_cast<const float*>(draft_q.data_ptr()),
      static_cast<const int32_t*>(draft_q_ids.data_ptr()),
      static_cast<const int32_t*>(draft_q_slot.data_ptr()),
      static_cast<const int32_t*>(draft_q_pos.data_ptr()),
      draft_pool_indices_ptr,
      static_cast<float*>(scratch.data_ptr()),
      batch_size,
      num_draft_tokens,
      draft_q_nodes,
      num_slots,
      top_k,
      vocab_size,
      num_tiles,
  };

  cudaSetDevice(target_probs.device().device_id);
  auto stream = get_stream(target_probs.device());
  cudaError_t status = cudaSuccess;
  DISPATCH_DETERMINISTIC(deterministic, DETERMINISTIC, {
    if (vec_size == 4) {
      status = LaunchSparseChainVerify<BLOCK_THREADS, 4, DETERMINISTIC>(inputs, enable_pdl, stream);
    } else if (vec_size == 2) {
      status = LaunchSparseChainVerify<BLOCK_THREADS, 2, DETERMINISTIC>(inputs, enable_pdl, stream);
    } else {
      status = LaunchSparseChainVerify<BLOCK_THREADS, 1, DETERMINISTIC>(inputs, enable_pdl, stream);
    }
  });
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "chain_speculative_sampling_sparse_q failed with error code "
      << cudaGetErrorString(status);
}
