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
#include <cstdint>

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
  int64_t* partial;
  uint32_t batch_size;
  uint32_t num_draft_tokens;
  uint32_t draft_q_nodes;
  uint32_t num_slots;
  uint32_t top_k;
  uint32_t vocab_size;
  uint32_t num_tiles;
  bool target_aligned;
};

template <uint32_t VEC_SIZE>
__device__ __forceinline__ void load_target_vec(const float* ptr, bool aligned,
                                                vec_t<float, VEC_SIZE>& dst) {
  if (aligned) {
    dst.load(ptr);
  } else {
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; ++j) {
      dst[j] = ptr[j];
    }
  }
}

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
    load_target_vec<VEC_SIZE>(
        a.target_probs + (static_cast<uint64_t>(b) * a.num_draft_tokens + r) * a.vocab_size + col,
        a.target_aligned, dst);
  }

  if (r >= a.num_draft_tokens - 1) {
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; ++j) {
      dst[j] = max(dst[j], 0.0f);
    }
    return;
  }

  int32_t q_slot = a.draft_q_slot[static_cast<uint64_t>(pool_idx) * a.draft_q_nodes + r + 1];
  if (q_slot < 0 || static_cast<uint32_t>(q_slot) >= a.num_slots) {
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; ++j) {
      dst[j] = max(dst[j], 0.0f);
    }
    return;
  }

  vec_t<float, VEC_SIZE> zero_vec;
  zero_vec.fill(0.0f);
  zero_vec.store(map + tx * VEC_SIZE);
  __syncthreads();

  const uint64_t q_base =
      (static_cast<uint64_t>(pool_idx) * a.num_slots + static_cast<uint32_t>(q_slot)) * a.top_k;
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

template <typename Inputs>
__device__ __forceinline__ float lookup_sparse_q(
    const Inputs& a, uint32_t pool_idx, uint32_t step, int32_t q_slot, int32_t draft_id) {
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
__global__ void __launch_bounds__(BLOCK_THREADS) SparseChainVerifySumsKernel(SparseChainInputs a) {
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
  __shared__ typename sampling::BlockReduce<int64_t, BLOCK_THREADS, sampling::REDUCE_ALGO>::TempStorage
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
  int64_t src[VEC_SIZE];
#pragma unroll
  for (uint32_t j = 0; j < VEC_SIZE; ++j) {
    src[j] = sampling::SamplingMass<int64_t>(v[j]);
  }
  int64_t mass =
      sampling::BlockReduce<int64_t, BLOCK_THREADS, sampling::REDUCE_ALGO>(reduce)
          .template Sum<VEC_SIZE>(src);
  if (tx == 0) {
    a.partial[static_cast<uint64_t>(b) * a.num_tiles + tile] = mass;
  }
}

struct SparseTileDraw {
  int64_t cutoff;
  int64_t prefix;
  uint32_t tile;
};

template <uint32_t BLOCK_THREADS, typename Storage>
__device__ __forceinline__ SparseTileDraw SelectSparseTile(
    const int64_t* partial, uint32_t num_tiles, float coin, Storage& work, void* scratch) {
  const uint32_t tx = threadIdx.x;
  if (num_tiles > BLOCK_THREADS) {
    // Q62 addition is exact in any reduction order. Reduce the full row first,
    // then scan one tile per thread at a time, carrying the preceding mass.
    auto& draw = *static_cast<SparseTileDraw*>(scratch);
    int64_t local = 0;
    for (uint32_t i = tx; i < num_tiles; i += BLOCK_THREADS) local += partial[i];
    const int64_t total =
        sampling::BlockReduce<int64_t, BLOCK_THREADS, sampling::REDUCE_ALGO>(work.block_prim.reduce)
            .Sum(local);
    if (tx == 0) {
      draw = {sampling::ChainDrawCutoff(coin, total), 0, num_tiles};
    }
    __syncthreads();

    int64_t running = 0;
    for (uint32_t base = 0; base < num_tiles; base += BLOCK_THREADS) {
      const uint32_t tile = base + tx;
      const int64_t mass = tile < num_tiles ? partial[tile] : 0;
      int64_t before, chunk_mass;
      sampling::BlockScan<int64_t, BLOCK_THREADS, sampling::SCAN_ALGO>(work.block_prim.scan)
          .ExclusiveSum(mass, before, chunk_mass);
      __syncthreads();
      before += running;
      running += chunk_mass;
      if (running > draw.cutoff) {
        if (before <= draw.cutoff && draw.cutoff < before + mass) {
          draw.prefix = before;
          draw.tile = tile;
        }
        __syncthreads();
        break;
      }
    }
    return draw;
  }

  auto* cdf = static_cast<int64_t*>(scratch);
  auto& u = cdf[num_tiles];

  if (tx < num_tiles) cdf[tx] = partial[tx];
  __syncthreads();
  if (tx == 0) {
    int64_t total = 0;
    for (uint32_t i = 0; i < num_tiles; ++i) {
      total += cdf[i];
      cdf[i] = total;
    }
    u = sampling::ChainDrawCutoff(coin, total);
  }
  __syncthreads();

  uint32_t lo = 0;
  uint32_t hi = num_tiles;
  while (lo < hi) {
    const uint32_t mid = (lo + hi) >> 1;
    if (cdf[mid] > u) {
      hi = mid;
    } else {
      lo = mid + 1;
    }
  }
  return {u, lo > 0 ? cdf[lo - 1] : 0, lo};
}

template <uint32_t BLOCK_THREADS, uint32_t VEC_SIZE, bool DETERMINISTIC>
__global__ void __launch_bounds__(BLOCK_THREADS) SparseChainVerifyDrawKernel(SparseChainInputs a) {
  constexpr uint32_t TILE_SIZE = BLOCK_THREADS * VEC_SIZE;
  using Fixed = sampling::SamplingTempStorage<BLOCK_THREADS, sampling::SCAN_ALGO,
                                              sampling::REDUCE_ALGO, int64_t>;
  using FP64 = sampling::SamplingTempStorage<BLOCK_THREADS, sampling::SCAN_ALGO,
                                             sampling::REDUCE_ALGO, double>;
  static_assert(sizeof(FP64) <= sizeof(Fixed) && alignof(FP64) <= alignof(Fixed));
  const uint32_t b = blockIdx.x;
  const uint32_t tx = threadIdx.x;
  const uint32_t pool_idx =
      a.draft_pool_indices ? static_cast<uint32_t>(a.draft_pool_indices[b]) : b;
  const uint32_t r = static_cast<uint32_t>(a.accept_token_num[b]);
  const uint64_t row = static_cast<uint64_t>(b) * a.num_draft_tokens + r;
  const float coin = a.uniform_samples_for_final_sampling[b];

  extern __shared__ __align__(16) uint8_t smem[];
  auto* work = reinterpret_cast<Fixed*>(smem);
  const size_t map_off = round_up(sizeof(Fixed), static_cast<size_t>(16));
  auto* map = reinterpret_cast<float*>(smem + map_off);
  if (tx == 0) work->sampled_id = static_cast<int32_t>(a.vocab_size);
  const auto* partial = a.partial + static_cast<uint64_t>(b) * a.num_tiles;
  auto draw = SelectSparseTile<BLOCK_THREADS>(partial, a.num_tiles, coin, *work, map + TILE_SIZE);
  auto load_residual = [&](uint32_t tile) {
    vec_t<float, VEC_SIZE> v;
    sparse_subtract_tile<BLOCK_THREADS, VEC_SIZE>(a, b, pool_idx, r, tile, map, v);
    return v;
  };
  if (draw.tile < a.num_tiles) {
    sampling::DeviceSamplingFromProb<VEC_SIZE, BLOCK_THREADS, sampling::SCAN_ALGO,
                                     sampling::REDUCE_ALGO, DETERMINISTIC, false>(
        draw.tile, a.vocab_size, PositiveProb{}, draw.cutoff, load_residual(draw.tile),
        draw.prefix, work);
  }
  int sampled = work->sampled_id;
  if (sampled == a.vocab_size) {
    // Reuse the dense FP64 reduction order for boundary draws and sub-tick rows.
    __syncthreads();
    auto& fp64 = *reinterpret_cast<FP64*>(smem);
    sampled = sampling::DrawChainToken<VEC_SIZE, DETERMINISTIC>(
        load_residual, a.vocab_size, coin, fp64);
    if (sampled == a.vocab_size) {
      bool rejected_proposal = false;
      if (r + 1 < a.num_draft_tokens) {
        const int32_t slot =
            a.draft_q_slot[static_cast<uint64_t>(pool_idx) * a.draft_q_nodes + r + 1];
        const int32_t id = a.candidates[row + 1];
        rejected_proposal = static_cast<uint32_t>(slot) < a.num_slots &&
                            static_cast<uint32_t>(id) < a.vocab_size &&
                            lookup_sparse_q(a, pool_idx, r, slot, id) > 0;
      }
      sampled = rejected_proposal
                    ? sampling::EmptyResidualTargetMode(a.target_probs + row * a.vocab_size,
                                                        a.vocab_size, fp64)
                    : a.vocab_size - 1;
    }
  }
  if (tx == 0) {
    a.predicts[row] = sampled;
  }
}

template <typename Kernel, typename... Args>
cudaError_t LaunchWithOptionalPdl(Kernel kernel, dim3 grid, dim3 block, size_t smem,
                                  bool enable_pdl, cudaStream_t stream, Args... args) {
  if (enable_pdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr = {};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.numAttrs = 1;
    cfg.attrs = &attr;
    return cudaLaunchKernelEx(&cfg, kernel, args...);
  }
  kernel<<<grid, block, smem, stream>>>(args...);
  return cudaGetLastError();
}

template <uint32_t BLOCK_THREADS, uint32_t VEC_SIZE, bool DETERMINISTIC>
cudaError_t LaunchSparseChainVerify(const SparseChainInputs& inputs, bool enable_pdl,
                                    cudaStream_t stream) {
  constexpr uint32_t TILE_SIZE = BLOCK_THREADS * VEC_SIZE;
  using Tmp =
      sampling::SamplingTempStorage<BLOCK_THREADS, sampling::SCAN_ALGO, sampling::REDUCE_ALGO, int64_t>;
  const size_t map_off = round_up(sizeof(Tmp), static_cast<size_t>(16));
  const size_t cdf_off = round_up(map_off + TILE_SIZE * sizeof(float), static_cast<size_t>(16));
  const size_t tile_scratch = inputs.num_tiles > BLOCK_THREADS
                                  ? sizeof(SparseTileDraw)
                                  : (inputs.num_tiles + 1) * sizeof(int64_t);
  const size_t draw_smem = cdf_off + tile_scratch;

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
  status = LaunchWithOptionalPdl(sums_kernel, dim3(inputs.num_tiles, inputs.batch_size),
                                 dim3(BLOCK_THREADS), 0, enable_pdl, stream, inputs);
  if (status != cudaSuccess) {
    return status;
  }
  // Regular stream dependency between sums and draw is required because
  // draw consumes all num_tiles partial masses written by sums.
  draw_kernel<<<inputs.batch_size, BLOCK_THREADS, draw_smem, stream>>>(inputs);
  return cudaGetLastError();
}

struct SparseBlockInputs {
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
  uint32_t header_size;
  uint32_t row_stride;
  bool strict_sums;
  bool target_aligned;
};

template <uint32_t BLOCK_THREADS, uint32_t VEC_SIZE>
__device__ __forceinline__ void sparse_block_subtract_tile(
    const SparseBlockInputs& a, uint32_t b, uint32_t pool_idx, uint32_t r, uint32_t tile,
    uint32_t m, float* map, vec_t<float, VEC_SIZE>& dst, float w, int& sh_has_q) {
  constexpr uint32_t TILE_SIZE = BLOCK_THREADS * VEC_SIZE;
  const uint32_t tx = threadIdx.x;
  const uint32_t start = tile * TILE_SIZE;
  const uint32_t col = start + tx * VEC_SIZE;

  dst.fill(0.0f);
  if (col < a.vocab_size) {
    load_target_vec<VEC_SIZE>(
        a.target_probs + (static_cast<uint64_t>(b) * a.num_draft_tokens + r) * a.vocab_size + col,
        a.target_aligned, dst);
  }

  if (r >= m) {
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; ++j) {
      dst[j] = fmaxf(dst[j], 0.0f);
    }
    return;
  }

  const int32_t q_slot =
      a.draft_q_slot[static_cast<uint64_t>(pool_idx) * a.draft_q_nodes + r + 1];
  if (q_slot < 0 || static_cast<uint32_t>(q_slot) >= a.num_slots) {
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; ++j) {
      dst[j] = fmaxf(__fmul_rn(w, dst[j]), 0.0f);
    }
    return;
  }

  if (tx == 0) {
    sh_has_q = 0;
  }
  __syncthreads();

  const uint64_t q_base =
      (static_cast<uint64_t>(pool_idx) * a.num_slots + static_cast<uint32_t>(q_slot)) * a.top_k;
  bool any_hit = false;
  for (uint32_t c = tx; c < a.top_k; c += BLOCK_THREADS) {
    float qv = a.draft_q[q_base + c];
    if (qv > 0.0f) {
      int32_t id = a.draft_q_ids[q_base + c];
      if (id >= 0 && static_cast<uint32_t>(id) < a.vocab_size) {
        if (static_cast<uint32_t>(id) - start < TILE_SIZE) {
          any_hit = true;
        }
      }
    }
  }
  if (__any_sync(0xffffffffu, any_hit) && (tx & 31u) == 0u) {
    atomicExch(&sh_has_q, 1);
  }
  __syncthreads();

  if (!sh_has_q) {
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; ++j) {
      dst[j] = fmaxf(__fmul_rn(w, dst[j]), 0.0f);
    }
    return;
  }

  vec_t<float, VEC_SIZE> zero_vec;
  zero_vec.fill(0.0f);
  zero_vec.store(map + tx * VEC_SIZE);
  __syncthreads();

  for (uint32_t c = tx; c < a.top_k; c += BLOCK_THREADS) {
    float qv = a.draft_q[q_base + c];
    if (qv > 0.0f) {
      int32_t id = a.draft_q_ids[q_base + c];
      if (id >= 0 && static_cast<uint32_t>(id) < a.vocab_size) {
        uint32_t within = static_cast<uint32_t>(id) - start;
        if (within < TILE_SIZE) {
          map[within] = qv;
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
      dst[j] = fmaxf(__fsub_rn(__fmul_rn(w, dst[j]), p_vec[j]), 0.0f);
    }
  }
}

__global__ void SparseBlockVerifyDecideKernel(SparseBlockInputs a) {
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  constexpr uint32_t BLOCK_WARPS = 8;
  const uint32_t b = blockIdx.x;
  const uint32_t tx = threadIdx.x;
  const uint32_t wid = tx >> 5;
  const uint32_t lane = tx & 31u;
  const uint32_t n = a.num_draft_tokens;
  const uint32_t pool_idx =
      a.draft_pool_indices ? static_cast<uint32_t>(a.draft_pool_indices[b]) : b;

  __shared__ float sh_w[32];
  __shared__ uint32_t sh_m;
  __shared__ uint32_t sh_flags[32];

  if (wid == 0) {
    const uint64_t row_base = static_cast<uint64_t>(b) * n;
    float p = 0.0f;
    float q = 0.0f;
    bool live = false;
    if (lane + 1 < n) {
      int32_t draft_id = a.candidates[row_base + 1 + lane];
      int32_t q_slot =
          a.draft_q_slot[static_cast<uint64_t>(pool_idx) * a.draft_q_nodes + 1 + lane];
      if (q_slot >= 0 && static_cast<uint32_t>(q_slot) < a.num_slots && draft_id >= 0 &&
          static_cast<uint32_t>(draft_id) < a.vocab_size) {
        q = lookup_sparse_q(a, pool_idx, lane, q_slot, draft_id);
        p = a.target_probs[(row_base + lane) * a.vocab_size + static_cast<uint32_t>(draft_id)];
        live = (q > 0.0f) && isfinite(q) && (p >= 0.0f) && isfinite(p);
      }
    }
    uint32_t m = static_cast<uint32_t>(__ffs(__ballot_sync(0xffffffffu, !live)) - 1);
    float w = 1.0f;
    if (lane == 0) {
      sh_w[0] = 1.0f;
      sh_m = m;
    }
    for (uint32_t j = 0; j + 1 < n; ++j) {
      float pj = __shfl_sync(0xffffffffu, p, j);
      float qj = __shfl_sync(0xffffffffu, q, j);
      w = (j < m) ? fminf(1.0f, __fdiv_rn(__fmul_rn(w, pj), qj)) : 0.0f;
      if (lane == j) {
        sh_w[j + 1] = w;
      }
    }
    sh_flags[lane] = 0u;
  }
  __syncthreads();

  float* z = a.partial + static_cast<uint64_t>(b) * a.row_stride;
  uint32_t* z_meta = reinterpret_cast<uint32_t*>(z + n);
  const uint32_t m = sh_m;
  const uint64_t row_base = static_cast<uint64_t>(b) * n;

  if (m == 0 || a.uniform_samples[row_base + m - 1] < sh_w[m]) {
    const uint32_t r_cert = m;
    if (tx < 32) {
      if (tx < n) {
        z[tx] = sh_w[tx];
      }
      if (tx == 0) {
        z_meta[0] = m;
        z_meta[1] = r_cert;
        z_meta[2] = 0u;
        a.accept_token_num[b] = static_cast<int32_t>(r_cert);
      }
      if (tx <= r_cert) {
        a.accept_index[row_base + tx] = static_cast<int32_t>(row_base + tx);
      }
      if (tx < r_cert) {
        a.predicts[row_base + tx] = a.candidates[row_base + 1 + tx];
      }
    }
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
    asm volatile("griddepcontrol.launch_dependents;");
#endif
    return;
  }

  // Warps 1..7 evaluate candidate prefix lengths j in [1, m - 1] in parallel.
  if (wid >= 1) {
    for (uint32_t j = wid; j < m; j += (BLOCK_WARPS - 1)) {
      const float wj = sh_w[j];
      const float coin = a.uniform_samples[row_base + j - 1];
      if (wj == 1.0f) {
        if (lane == 0) {
          sh_flags[j] = (coin < 1.0f) ? 1u : 0u;
        }
      } else if (wj <= 0.0f) {
        if (lane == 0) {
          sh_flags[j] = 0u;
        }
      } else {
        const int32_t q_slot =
            a.draft_q_slot[static_cast<uint64_t>(pool_idx) * a.draft_q_nodes + j + 1];
        if (a.strict_sums || q_slot < 0 || static_cast<uint32_t>(q_slot) >= a.num_slots) {
          if (lane == 0) {
            sh_flags[j] = 2u;
          }
          continue;
        }
        const uint64_t q_base =
            (static_cast<uint64_t>(pool_idx) * a.num_slots + static_cast<uint32_t>(q_slot)) *
            a.top_k;
        const float* trow = a.target_probs + (row_base + j) * a.vocab_size;
        double sum_mn = 0.0;
        double sum_pos = 0.0;
        double sum_p = 0.0;
        bool bad_q = false;
        for (uint32_t idx = lane; idx < a.top_k; idx += 32u) {
          float qv = a.draft_q[q_base + idx];
          if (qv > 0.0f) {
            if (!isfinite(qv)) {
              bad_q = true;
            } else {
              int32_t id = a.draft_q_ids[q_base + idx];
              if (id >= 0 && static_cast<uint32_t>(id) < a.vocab_size) {
                float pv = trow[static_cast<uint32_t>(id)];
                if (!isfinite(pv) || pv < 0.0f) {
                  bad_q = true;
                } else {
                  float wp = __fmul_rn(wj, pv);
                  sum_mn += static_cast<double>(fminf(wp, qv));
                  sum_pos += static_cast<double>(fmaxf(__fsub_rn(wp, qv), 0.0f));
                  sum_p += static_cast<double>(pv);
                }
              }
            }
          }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
          sum_mn += __shfl_down_sync(0xffffffffu, sum_mn, off);
          sum_pos += __shfl_down_sync(0xffffffffu, sum_pos, off);
          sum_p += __shfl_down_sync(0xffffffffu, sum_p, off);
        }
        bool any_bad = __any_sync(0xffffffffu, bad_q);
        if (lane == 0) {
          constexpr double EPS_P = 1.0e-4;
          constexpr double EPS_H = 1.0e-5;
          if (any_bad || !isfinite(sum_mn) || !isfinite(sum_p) || sum_p > 1.0 + EPS_P) {
            sh_flags[j] = 2u;
          } else {
            double z_sp = static_cast<double>(wj) - sum_mn;
            double slack = static_cast<double>(wj) * EPS_P;
            double z_lo = fmax(sum_pos, z_sp - slack);
            double z_hi = fmax(sum_pos, z_sp + slack);
            double omw = 1.0 - static_cast<double>(wj);
            float h_lo = static_cast<float>(fmax(0.0, z_lo / (z_lo + omw) - EPS_H));
            float h_hi = static_cast<float>(fmin(1.0, z_hi / (z_hi + omw) + EPS_H));
            sh_flags[j] = (coin < h_lo) ? 1u : ((coin < h_hi) ? 2u : 0u);
          }
        }
      }
    }
  }
  __syncthreads();

  if (tx < 32) {
    uint32_t pass_mask = 1u;
    uint32_t ambig_mask = 0u;
    for (uint32_t j = 1; j < m; ++j) {
      if (sh_flags[j] & 1u) {
        pass_mask |= (1u << j);
      }
      if (sh_flags[j] & 2u) {
        ambig_mask |= (1u << j);
      }
    }
    const uint32_t r_cert = static_cast<uint32_t>(31 - __clz(pass_mask));
    const uint32_t higher_mask = (r_cert >= 31u) ? 0u : (~((1u << (r_cert + 1u)) - 1u));
    const uint32_t ambig = ambig_mask & higher_mask;
    if (tx < n) {
      z[tx] = sh_w[tx];
    }
    if (tx == 0) {
      z_meta[0] = m;
      z_meta[1] = r_cert;
      z_meta[2] = ambig;
    }
    if (ambig == 0u) {
      if (tx == 0) {
        a.accept_token_num[b] = static_cast<int32_t>(r_cert);
      }
      if (tx <= r_cert) {
        a.accept_index[row_base + tx] = static_cast<int32_t>(row_base + tx);
      }
      if (tx < r_cert) {
        a.predicts[row_base + tx] = a.candidates[row_base + 1 + tx];
      }
    }
  }
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  asm volatile("griddepcontrol.launch_dependents;");
#endif
}

template <uint32_t BLOCK_THREADS, uint32_t VEC_SIZE>
__global__ void SparseBlockVerifySumsKernel(SparseBlockInputs a) {
#if (__CUDACC_VER_MAJOR__ >= 12 && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  constexpr uint32_t TILE_SIZE = BLOCK_THREADS * VEC_SIZE;
  const uint32_t b = blockIdx.y;
  const uint32_t tile = blockIdx.x;
  const uint32_t tx = threadIdx.x;
  const uint32_t pool_idx =
      a.draft_pool_indices ? static_cast<uint32_t>(a.draft_pool_indices[b]) : b;

  __shared__ __align__(16) float map[TILE_SIZE];
  __shared__ typename sampling::BlockReduce<float, BLOCK_THREADS, sampling::REDUCE_ALGO>::TempStorage
      reduce;
  __shared__ int sh_has_q;

  float* z = a.partial + static_cast<uint64_t>(b) * a.row_stride;
  const uint32_t n = a.num_draft_tokens;
  const uint32_t* z_meta = reinterpret_cast<const uint32_t*>(z + n);
  const uint32_t m = z_meta[0];
  const uint32_t r_cert = z_meta[1];
  const uint32_t ambig = z_meta[2];

  uint32_t todo = (1u << r_cert) | ambig;
  while (todo != 0u) {
    uint32_t r = static_cast<uint32_t>(__ffs(todo) - 1);
    todo &= (todo - 1u);
    vec_t<float, VEC_SIZE> v;
    float w = (r == m) ? 1.0f : z[r];
    sparse_block_subtract_tile<BLOCK_THREADS, VEC_SIZE>(
        a, b, pool_idx, r, tile, m, map, v, w, sh_has_q);
    float src[VEC_SIZE];
#pragma unroll
    for (uint32_t j = 0; j < VEC_SIZE; ++j) {
      src[j] = v[j];
    }
    float mass =
        sampling::BlockReduce<float, BLOCK_THREADS, sampling::REDUCE_ALGO>(reduce)
            .template Sum<VEC_SIZE>(src);
    if (tx == 0) {
      z[a.header_size + static_cast<uint64_t>(r) * a.num_tiles + tile] = mass;
    }
    if (todo != 0u) {
      __syncthreads();
    }
  }
}

template <uint32_t BLOCK_THREADS, uint32_t VEC_SIZE, bool DETERMINISTIC>
__global__ void SparseBlockVerifyDrawKernel(SparseBlockInputs a) {
  constexpr uint32_t TILE_SIZE = BLOCK_THREADS * VEC_SIZE;
  using Tmp =
      sampling::SamplingTempStorage<BLOCK_THREADS, sampling::SCAN_ALGO, sampling::REDUCE_ALGO>;
  const uint32_t b = blockIdx.x;
  const uint32_t tx = threadIdx.x;
  const uint32_t n = a.num_draft_tokens;
  const uint32_t pool_idx =
      a.draft_pool_indices ? static_cast<uint32_t>(a.draft_pool_indices[b]) : b;

  extern __shared__ __align__(16) uint8_t smem[];
  auto* work = reinterpret_cast<Tmp*>(smem);
  size_t map_off = round_up(sizeof(Tmp), static_cast<size_t>(16));
  auto* map = reinterpret_cast<float*>(smem + map_off);
  size_t cdf_off = round_up(map_off + TILE_SIZE * sizeof(float), static_cast<size_t>(16));
  auto* cdf = reinterpret_cast<float*>(smem + cdf_off);
  __shared__ float u;
  __shared__ uint32_t chosen;
  __shared__ int sh_has_q;
  __shared__ int fallback_target;
  __shared__ int32_t sh_last_pos_tile;

  float* z = a.partial + static_cast<uint64_t>(b) * a.row_stride;
  const uint32_t* z_meta = reinterpret_cast<const uint32_t*>(z + n);
  const uint32_t m = z_meta[0];
  const uint32_t r_cert = z_meta[1];
  const uint32_t ambig = z_meta[2];
  const uint64_t row_base = static_cast<uint64_t>(b) * n;

  if (ambig == 0u) {
    if (tx == 0) {
      chosen = r_cert;
    }
    __syncthreads();
  } else {
    if (tx < 32) {
      bool pass = (tx == r_cert);
      if (tx > r_cert && tx < m && ((ambig & (1u << tx)) != 0u)) {
        const float* tile_row = z + a.header_size + static_cast<uint64_t>(tx) * a.num_tiles;
        float x = 0.0f;
        for (uint32_t i = 0; i < a.num_tiles; ++i) {
          x = __fadd_rn(x, tile_row[i]);
        }
        float w = z[tx];
        float den = __fadd_rn(x, __fsub_rn(1.0f, w));
        float h = (den > 0.0f) ? __fdiv_rn(x, den) : 1.0f;
        pass = a.uniform_samples[row_base + tx - 1] < h;
      }
      uint32_t r = static_cast<uint32_t>(31 - __clz(__ballot_sync(0xffffffffu, pass) | 1u));
      if (tx == 0) {
        chosen = r;
        a.accept_token_num[b] = static_cast<int32_t>(r);
      }
      if (tx <= r) {
        a.accept_index[row_base + tx] = static_cast<int32_t>(row_base + tx);
      }
      if (tx < r) {
        a.predicts[row_base + tx] = a.candidates[row_base + 1 + tx];
      }
    }
    __syncthreads();
  }

  const uint32_t r = chosen;
  const float* chosen_tiles = z + a.header_size + static_cast<uint64_t>(r) * a.num_tiles;
  for (uint32_t i = tx; i < a.num_tiles; i += BLOCK_THREADS) {
    cdf[i] = chosen_tiles[i];
  }
  __syncthreads();

  if (tx == 0) {
    float x = 0.0f;
    int32_t last_pos_tile = -1;
    for (uint32_t i = 0; i < a.num_tiles; ++i) {
      float m_i = cdf[i];
      if (m_i > 0.0f) {
        last_pos_tile = static_cast<int32_t>(i);
      }
      x = __fadd_rn(x, m_i);
      cdf[i] = x;
    }
    fallback_target = (!(x > 0.0f) || !isfinite(x)) ? 1 : 0;
    sh_last_pos_tile = last_pos_tile;
    u = __fmul_rn(x, a.uniform_samples_for_final_sampling[b]);
    work->sampled_id = static_cast<int32_t>(a.vocab_size);
    work->last_valid_id = -1;
  }
  __syncthreads();

  if (fallback_target && r < m) {
    // Degenerate zero-residual rejection caused by FP32 rounding: fall back to
    // drawing from the full target law at position r (matches torch_block_verify).
    for (uint32_t tile = 0; tile < a.num_tiles; ++tile) {
      vec_t<float, VEC_SIZE> v;
      sparse_block_subtract_tile<BLOCK_THREADS, VEC_SIZE>(
          a, b, pool_idx, r, tile, 0u, map, v, 1.0f, sh_has_q);
      float src[VEC_SIZE];
#pragma unroll
      for (uint32_t j = 0; j < VEC_SIZE; ++j) {
        src[j] = v[j];
      }
      float mass =
          sampling::BlockReduce<float, BLOCK_THREADS, sampling::REDUCE_ALGO>(work->block_prim.reduce)
              .template Sum<VEC_SIZE>(src);
      if (tx == 0) {
        cdf[tile] = mass;
      }
      __syncthreads();
    }
    if (tx == 0) {
      float x = 0.0f;
      int32_t last_pos_tile = -1;
      for (uint32_t i = 0; i < a.num_tiles; ++i) {
        float m_i = cdf[i];
        if (m_i > 0.0f) {
          last_pos_tile = static_cast<int32_t>(i);
        }
        x = __fadd_rn(x, m_i);
        cdf[i] = x;
      }
      sh_last_pos_tile = last_pos_tile;
      u = __fmul_rn(x, a.uniform_samples_for_final_sampling[b]);
    }
    __syncthreads();
  }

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
  if (lo == a.num_tiles && sh_last_pos_tile >= 0) {
    lo = static_cast<uint32_t>(sh_last_pos_tile);
  }
  if (lo < a.num_tiles) {
    float prefix = lo > 0 ? cdf[lo - 1] : 0.0f;
    vec_t<float, VEC_SIZE> v;
    const uint32_t eff_m = fallback_target ? 0u : m;
    const float w = (r >= eff_m) ? 1.0f : z[r];
    sparse_block_subtract_tile<BLOCK_THREADS, VEC_SIZE>(
        a, b, pool_idx, r, lo, eff_m, map, v, w, sh_has_q);
    sampling::DeviceSamplingFromProb<VEC_SIZE, BLOCK_THREADS, sampling::SCAN_ALGO,
                                     sampling::REDUCE_ALGO, DETERMINISTIC, true>(
        lo, a.vocab_size, PositiveProb{}, u, v, prefix, work);
  }
  __syncthreads();

  if (tx == 0) {
    int32_t sampled = work->sampled_id;
    if (sampled == static_cast<int32_t>(a.vocab_size)) {
      sampled = (work->last_valid_id >= 0) ? work->last_valid_id
                                           : static_cast<int32_t>(a.vocab_size - 1);
    }
    a.predicts[row_base + r] = sampled;
  }
}

template <uint32_t BLOCK_THREADS, uint32_t VEC_SIZE, bool DETERMINISTIC>
cudaError_t LaunchSparseBlockVerify(const SparseBlockInputs& inputs, bool enable_pdl,
                                    cudaStream_t stream) {
  constexpr uint32_t TILE_SIZE = BLOCK_THREADS * VEC_SIZE;
  using Tmp =
      sampling::SamplingTempStorage<BLOCK_THREADS, sampling::SCAN_ALGO, sampling::REDUCE_ALGO>;
  const size_t map_off = round_up(sizeof(Tmp), static_cast<size_t>(16));
  const size_t cdf_off = round_up(map_off + TILE_SIZE * sizeof(float), static_cast<size_t>(16));
  const size_t draw_smem = cdf_off + static_cast<size_t>(inputs.num_tiles) * sizeof(float);

  auto decide_kernel = SparseBlockVerifyDecideKernel;
  auto sums_kernel = SparseBlockVerifySumsKernel<BLOCK_THREADS, VEC_SIZE>;
  auto draw_kernel = SparseBlockVerifyDrawKernel<BLOCK_THREADS, VEC_SIZE, DETERMINISTIC>;

  cudaError_t status = cudaSuccess;
  if (draw_smem > 48 * 1024) {
    status = cudaFuncSetAttribute(
        draw_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(draw_smem));
    if (status != cudaSuccess) {
      return status;
    }
  }
  status = LaunchWithOptionalPdl(decide_kernel, dim3(inputs.batch_size), dim3(256), 0, enable_pdl,
                                 stream, inputs);
  if (status != cudaSuccess) {
    return status;
  }
  status = LaunchWithOptionalPdl(sums_kernel, dim3(inputs.num_tiles, inputs.batch_size),
                                 dim3(BLOCK_THREADS), 0, enable_pdl, stream, inputs);
  if (status != cudaSuccess) {
    return status;
  }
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

namespace {

struct ValidatedSparseMeta {
  uint32_t batch_size;
  uint32_t num_draft_tokens;
  uint32_t vocab_size;
  uint32_t pool_rows;
  uint32_t num_slots;
  uint32_t top_k;
  uint32_t draft_q_nodes;
  const int32_t* draft_pool_indices_ptr;
};

ValidatedSparseMeta ValidateSparseVerifyTensors(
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
    uint32_t max_draft_tokens) {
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

  const uint32_t batch_size = static_cast<uint32_t>(candidates.size(0));
  const uint32_t num_draft_tokens = static_cast<uint32_t>(candidates.size(1));
  const uint32_t vocab_size = static_cast<uint32_t>(target_probs.size(2));
  const uint32_t pool_rows = static_cast<uint32_t>(draft_q.size(0));
  const uint32_t num_slots = static_cast<uint32_t>(draft_q.size(1));
  const uint32_t top_k = static_cast<uint32_t>(draft_q.size(2));
  const uint32_t draft_q_nodes = static_cast<uint32_t>(draft_q_slot.size(1));

  TVM_FFI_ICHECK_GE(num_draft_tokens, 1u);
  if (max_draft_tokens > 0u) {
    TVM_FFI_ICHECK_LE(num_draft_tokens, max_draft_tokens);
  }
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
  return ValidatedSparseMeta{
      batch_size, num_draft_tokens, vocab_size, pool_rows,
      num_slots,  top_k,            draft_q_nodes, draft_pool_indices_ptr,
  };
}

}  // namespace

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
  const auto meta = ValidateSparseVerifyTensors(
      predicts, accept_index, accept_token_num, candidates, uniform_samples,
      uniform_samples_for_final_sampling, target_probs, draft_q, draft_q_ids, draft_q_slot,
      draft_q_pos, draft_pool_indices, scratch, /*max_draft_tokens=*/0u);
  if (meta.batch_size == 0) {
    return;
  }

  constexpr uint32_t BLOCK_THREADS = 1024;
  const uint32_t vec_size = std::gcd(16u / static_cast<uint32_t>(sizeof(float)), meta.vocab_size);
  const uint32_t num_tiles = ceil_div(meta.vocab_size, BLOCK_THREADS * vec_size);
  TVM_FFI_ICHECK_EQ(scratch.dtype(), dl_int64);
  TVM_FFI_ICHECK_EQ(scratch.size(0), meta.batch_size);
  TVM_FFI_ICHECK_GE(scratch.size(1), static_cast<int64_t>(num_tiles));

  const bool target_aligned =
      (reinterpret_cast<uintptr_t>(target_probs.data_ptr()) % (vec_size * sizeof(float))) == 0;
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
      meta.draft_pool_indices_ptr,
      static_cast<int64_t*>(scratch.data_ptr()),
      meta.batch_size,
      meta.num_draft_tokens,
      meta.draft_q_nodes,
      meta.num_slots,
      meta.top_k,
      meta.vocab_size,
      num_tiles,
      target_aligned,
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

void block_speculative_sampling_sparse_q(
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
    bool strict_sums,
    bool enable_pdl) {
  const auto meta = ValidateSparseVerifyTensors(
      predicts, accept_index, accept_token_num, candidates, uniform_samples,
      uniform_samples_for_final_sampling, target_probs, draft_q, draft_q_ids, draft_q_slot,
      draft_q_pos, draft_pool_indices, scratch, /*max_draft_tokens=*/32u);
  if (meta.batch_size == 0) {
    return;
  }

  constexpr uint32_t BLOCK_THREADS = 1024;
  const uint32_t vec_size = std::gcd(16u / static_cast<uint32_t>(sizeof(float)), meta.vocab_size);
  const uint32_t num_tiles = ceil_div(meta.vocab_size, BLOCK_THREADS * vec_size);
  const uint32_t header_size = round_up(meta.num_draft_tokens + 3u, 4u);
  const uint32_t row_stride = header_size + meta.num_draft_tokens * num_tiles;
  TVM_FFI_ICHECK_EQ(scratch.dtype(), dl_float32);
  TVM_FFI_ICHECK_EQ(scratch.size(0), meta.batch_size);
  TVM_FFI_ICHECK_GE(scratch.size(1), static_cast<int64_t>(row_stride));

  const bool target_aligned =
      (reinterpret_cast<uintptr_t>(target_probs.data_ptr()) % (vec_size * sizeof(float))) == 0;
  SparseBlockInputs inputs{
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
      meta.draft_pool_indices_ptr,
      static_cast<float*>(scratch.data_ptr()),
      meta.batch_size,
      meta.num_draft_tokens,
      meta.draft_q_nodes,
      meta.num_slots,
      meta.top_k,
      meta.vocab_size,
      num_tiles,
      header_size,
      row_stride,
      strict_sums,
      target_aligned,
  };

  cudaSetDevice(target_probs.device().device_id);
  auto stream = get_stream(target_probs.device());
  cudaError_t status = cudaSuccess;
  DISPATCH_DETERMINISTIC(deterministic, DETERMINISTIC, {
    if (vec_size == 4) {
      status = LaunchSparseBlockVerify<BLOCK_THREADS, 4, DETERMINISTIC>(inputs, enable_pdl, stream);
    } else if (vec_size == 2) {
      status = LaunchSparseBlockVerify<BLOCK_THREADS, 2, DETERMINISTIC>(inputs, enable_pdl, stream);
    } else {
      status = LaunchSparseBlockVerify<BLOCK_THREADS, 1, DETERMINISTIC>(inputs, enable_pdl, stream);
    }
  });
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "block_speculative_sampling_sparse_q failed with error code "
      << cudaGetErrorString(status);
}
