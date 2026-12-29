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
 * Token-parallel AttnRes forward for Blackwell (SM10x) at decode row counts.
 *
 * Online v2 runs one persistent CTA per SM and walks its tokens and their
 * sources in 3-source chunks with a reduction per chunk, so a few hundred rows
 * leave most of the chip on one serial chain. Here one cluster of CLUSTER
 * (1, 2 or 4) CTAs owns one token: it bulk-copies all of the token's sources
 * into shared memory at once, reduces the per-source statistics in a single
 * exchange, and writes the mix. Each of its 256 threads keeps online v2's
 * columns, accumulation order, reduction trees and 3-source online-softmax
 * steps, so the output and the updated layer residual match online v2 bit for
 * bit. The whole grid must be resident to beat online v2, which the caller
 * checks with attn_res_fwd_token_resident_rows.
 */
#include "attn_res_token.cuh"

#include <cuda_bf16.h>

#include <cfloat>
#include <cstdint>
#include <cuda_runtime.h>
#include <type_traits>

namespace attn_res_token {

constexpr int H = 7168;
constexpr int K_TILE = 1024;
constexpr int WARPS = 8;  // online v2's consumer warps per token
constexpr int THREADS_PER_GROUP = 128;
constexpr int CHUNK = 3;  // online v2's sources per online-softmax step
constexpr int SLICES = 4;
constexpr int PAIRS = 14;  // float2 columns per thread: 3 slices of 4, then 2
constexpr float LOG2_E = 1.4426950408889634f;

__device__ __forceinline__ float2 float2_mul(const float2& a, const float2& b) {
  float2 result;
  asm("mul.f32x2 %0, %1, %2;\n"
      : "=l"(reinterpret_cast<uint64_t&>(result))
      : "l"(reinterpret_cast<uint64_t const&>(a)),
        "l"(reinterpret_cast<uint64_t const&>(b)));
  return result;
}

__device__ __forceinline__ float2 float2_fma(const float2& a, const float2& b,
                                             const float2& c) {
  float2 result;
  asm("fma.rn.f32x2 %0, %1, %2, %3;\n"
      : "=l"(reinterpret_cast<uint64_t&>(result))
      : "l"(reinterpret_cast<uint64_t const&>(a)),
        "l"(reinterpret_cast<uint64_t const&>(b)),
        "l"(reinterpret_cast<uint64_t const&>(c)));
  return result;
}

// The fast-math scalar products online v2 rounds (flush to zero), two at a time.
__device__ __forceinline__ float2 float2_mul_ftz(const float2& a, const float2& b) {
  float2 result;
  asm("mul.ftz.f32x2 %0, %1, %2;\n"
      : "=l"(reinterpret_cast<uint64_t&>(result))
      : "l"(reinterpret_cast<uint64_t const&>(a)),
        "l"(reinterpret_cast<uint64_t const&>(b)));
  return result;
}

__device__ __forceinline__ float add_rn(float a, float b) {
  float d;
  asm("add.rn.f32 %0, %1, %2;" : "=f"(d) : "f"(a), "f"(b));
  return d;
}

// Online v2's xor-butterfly warp sums of V values, each level exchanging only half of those held.
template <int V>
__device__ __forceinline__ float warp_scatter_sum(const float (&values)[V], int lane,
                                                  int& index) {
  constexpr int P = 32;
  float held[P];
#pragma unroll
  for (int i = 0; i < P; i++) {
    held[i] = i < V ? values[i] : 0.f;
  }
  int base = 0;
  int real = V;  // values of the lane's slots [0, real) that are not padding
  int count = V;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    if (count > 1) {
      const int half = (count + 1) / 2;
      const bool upper = (lane & offset) != 0;
#pragma unroll
      for (int i = 0; i < P / 2; i++) {
        if (i < half) {
          const float low = held[i];
          const float high = i + half < P ? held[i + half] : 0.f;
          const float send = upper ? low : high;
          const float keep = upper ? high : low;
          held[i] = add_rn(keep, __shfl_xor_sync(0xffffffff, send, offset));
        }
      }
      base += upper ? half : 0;
      real = upper ? max(real - half, 0) : min(real, half);
      count = half;
    } else {
      held[0] = add_rn(held[0], __shfl_xor_sync(0xffffffff, held[0], offset));
    }
  }
  index = real > 0 ? base : V;
  return held[0];
}

// Lane bits of the plain (non-scattering) butterfly levels of warp_scatter_sum<V>.
template <int V>
__device__ __forceinline__ constexpr int stat_lane_mask() {
  int mask = 0;
  int count = V;
  for (int offset = 16; offset > 0; offset >>= 1) {
    if (count > 1) {
      count = (count + 1) / 2;
    } else {
      mask |= offset;
    }
  }
  return mask;
}

// Exact BF16x2 -> FP32x2 in two integer ops (the intrinsic spends three).
__device__ __forceinline__ float2 widen(uint32_t word) {
  return make_float2(__uint_as_float(word << 16), __uint_as_float(word & 0xffff0000u));
}

__device__ __forceinline__ float2 widen(__nv_bfloat162 pair) {
  return widen(*reinterpret_cast<const uint32_t*>(&pair));
}

__device__ __forceinline__ uint32_t smem_addr(const void* pointer) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(pointer));
}

__device__ __forceinline__ void mbarrier_arm(uint64_t* barrier, uint32_t bytes) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(smem_addr(barrier)));
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(
                   smem_addr(barrier)),
               "r"(bytes));
}

__device__ __forceinline__ void mbarrier_wait_cluster(uint64_t* barrier) {
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "WAIT:\n"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n"
      "@p bra DONE;\n"
      "bra WAIT;\n"
      "DONE:\n"
      "}\n" ::"r"(smem_addr(barrier))
      : "memory");
}

__device__ __forceinline__ void mbarrier_wait_cta(uint64_t* barrier) {
  asm volatile(
      "{\n"
      ".reg .pred p;\n"
      "WAIT:\n"
      "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n"
      "@p bra DONE;\n"
      "bra WAIT;\n"
      "DONE:\n"
      "}\n" ::"r"(smem_addr(barrier))
      : "memory");
}

__device__ __forceinline__ void push_float(const float* local, float value,
                                           uint64_t* barrier, uint32_t peer) {
  asm volatile(
      "{ .reg .b32 dst, bar;\n"
      "mapa.shared::cluster.u32 dst, %0, %2;\n"
      "mapa.shared::cluster.u32 bar, %3, %2;\n"
      "st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [dst], %1, [bar]; }\n" ::"r"(
          smem_addr(local)),
      "f"(value), "r"(peer), "r"(smem_addr(barrier))
      : "memory");
}

// First hidden column of slice ``si`` for a thread, as online v2 assigns them.
__device__ __forceinline__ int slice_column(int si, int group, int thread_in_group) {
  return si < SLICES - 1
             ? (si * 2 + group) * K_TILE + thread_in_group * 8
             : 6 * K_TILE + group * (K_TILE / 2) + thread_in_group * 4;
}

// One source's 28 columns of this thread as 14 BF16 pairs.
struct Row {
  __nv_bfloat162 pair[PAIRS];
};

__device__ __forceinline__ Row load_row(const bf16_t* row, const int (&column)[SLICES]) {
  Row value;
#pragma unroll
  for (int si = 0; si < SLICES - 1; si++) {
    *reinterpret_cast<uint4*>(&value.pair[si * 4]) =
        *reinterpret_cast<const uint4*>(row + column[si]);
  }
  *reinterpret_cast<uint2*>(&value.pair[12]) =
      *reinterpret_cast<const uint2*>(row + column[SLICES - 1]);
  return value;
}

__device__ __forceinline__ void store_row(bf16_t* row, const int (&column)[SLICES],
                                          const Row& value) {
#pragma unroll
  for (int si = 0; si < SLICES - 1; si++) {
    *reinterpret_cast<uint4*>(row + column[si]) =
        *reinterpret_cast<const uint4*>(&value.pair[si * 4]);
  }
  *reinterpret_cast<uint2*>(row + column[SLICES - 1]) =
      *reinterpret_cast<const uint2*>(&value.pair[12]);
}

// One source's CTA columns in shared memory: three 16-byte slices, then an 8-byte one, thread-major.
template <int THREADS>
struct Slot {
  static constexpr int BYTES = THREADS * (3 * 16 + 8);
  char* base;

  __device__ __forceinline__ char* slice(int si, int tid) const {
    return si < SLICES - 1 ? base + (si * THREADS + tid) * 16
                           : base + 3 * THREADS * 16 + tid * 8;
  }

  // Bulk-copies slice ``piece`` of all the CTA's threads, contiguous from thread 0's column.
  __device__ __forceinline__ void stage(const bf16_t* row, int piece, int first_column,
                                        uint64_t* barrier) const {
    const int bytes = piece < SLICES - 1 ? THREADS * 16 : THREADS * 8;
    asm volatile(
        "cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(
            smem_addr(slice(piece, 0))),
        "l"(row + first_column), "r"(bytes), "r"(smem_addr(barrier))
        : "memory");
  }

  __device__ __forceinline__ Row read(int tid) const {
    Row value;
#pragma unroll
    for (int si = 0; si < SLICES - 1; si++) {
      *reinterpret_cast<uint4*>(&value.pair[si * 4]) =
          *reinterpret_cast<const uint4*>(slice(si, tid));
    }
    *reinterpret_cast<uint2*>(&value.pair[12]) =
        *reinterpret_cast<const uint2*>(slice(SLICES - 1, tid));
    return value;
  }

  __device__ __forceinline__ void write(int tid, const Row& value) const {
#pragma unroll
    for (int si = 0; si < SLICES - 1; si++) {
      *reinterpret_cast<uint4*>(slice(si, tid)) =
          *reinterpret_cast<const uint4*>(&value.pair[si * 4]);
    }
    *reinterpret_cast<uint2*>(slice(SLICES - 1, tid)) =
        *reinterpret_cast<const uint2*>(&value.pair[12]);
  }
};

constexpr int GROUP = 3;  // sources per load barrier
constexpr int MAX_GROUPS = (12 + GROUP - 1) / GROUP;

struct Exchange {
  alignas(16) uint64_t loaded[MAX_GROUPS];
  alignas(16) uint64_t stats_ready;
  alignas(16) uint64_t norm_ready;
  alignas(16) float2 stats[WARPS][12];
  float norm[WARPS];
};

template <int N, int CLUSTER, bool HAS_DELTA, bool HAS_OUTPUT_NORM>
__global__ void __launch_bounds__(WARPS / CLUSTER * 32) attn_res_fwd_token_kernel(
    const bf16_t* __restrict__ block_res, bf16_t* __restrict__ layer_res,
    const bf16_t* __restrict__ delta, const bf16_t* __restrict__ res_w,
    const bf16_t* __restrict__ rms_w, bf16_t* __restrict__ output,
    int block_stride_m, int block_stride_r, float rms_eps,
    const bf16_t* __restrict__ output_norm_weight, float output_norm_eps) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1100
  static_assert(N >= 1 && N <= 12);
  constexpr int LOCAL_WARPS = WARPS / CLUSTER;
  constexpr int THREADS = LOCAL_WARPS * 32;
  constexpr int NUM_CHUNKS = (N + CHUNK - 1) / CHUNK;
  constexpr int NUM_GROUPS = (N + GROUP - 1) / GROUP;
  __shared__ Exchange exchange;
  extern __shared__ __align__(16) char staged[];
  auto slot = [&](int n) { return Slot<THREADS>{staged + n * Slot<THREADS>::BYTES}; };

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int rank = static_cast<int>(blockIdx.x) % CLUSTER;
  const int token = static_cast<int>(blockIdx.x) / CLUSTER;
  // The online v2 thread whose columns and partial sums this thread reproduces.
  const int comp_tid = rank * THREADS + tid;
  const int comp_wid = comp_tid >> 5;
  const int group = comp_wid >= 4 ? 1 : 0;
  const int thread_in_group = comp_tid & (THREADS_PER_GROUP - 1);
  int column[SLICES];
#pragma unroll
  for (int si = 0; si < SLICES; si++) {
    column[si] = slice_column(si, group, thread_in_group);
  }
  // Thread 0's group and columns bound the CTA's contiguous piece of each slice.
  const int first_tid = rank * THREADS;
  const int first_group = (first_tid >> 5) >= 4 ? 1 : 0;
  const int first_in_group = first_tid & (THREADS_PER_GROUP - 1);
  bf16_t* layer_row = layer_res + static_cast<long long>(token) * H;
  auto source_row = [&](int n) -> const bf16_t* {
    if (n < N - 1) {
      return block_res + static_cast<long long>(token) * block_stride_m +
             static_cast<long long>(n) * block_stride_r;
    }
    return layer_row;
  };

  if (tid == 0) {
#pragma unroll
    for (int g = 0; g < NUM_GROUPS; g++) {
      const int rows = N - g * GROUP < GROUP ? N - g * GROUP : GROUP;
      mbarrier_arm(&exchange.loaded[g], rows * Slot<THREADS>::BYTES);
    }
    if constexpr (CLUSTER > 1) {
      mbarrier_arm(&exchange.stats_ready, WARPS * N * sizeof(float2));
      mbarrier_arm(&exchange.norm_ready, WARPS * sizeof(float));
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if constexpr (CLUSTER > 1) {
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  __syncthreads();

  // Weights are not produced upstream, so they load before the PDL wait.
  float q[PAIRS * 2];
  {
    const Row rms = load_row(rms_w, column);
    const Row res = load_row(res_w, column);
#pragma unroll
    for (int p = 0; p < PAIRS; p++) {
      float2 product = float2_mul_ftz(widen(rms.pair[p]), widen(res.pair[p]));
      q[2 * p] = product.x;
      q[2 * p + 1] = product.y;
    }
  }
  Row out_weight;
  if constexpr (HAS_OUTPUT_NORM) {
    out_weight = load_row(output_norm_weight, column);
  }
  float eps_cache;
  asm volatile("mov.b32 %0, %1;" : "=f"(eps_cache) : "f"(rms_eps));

  cudaGridDependencySynchronize();
  // Like online v2's producer, release the next launch early; its PDL wait still sees all writes.
  cudaTriggerProgrammaticLaunchCompletion();

  // Warp 0 issues the CTA's 4 * N bulk copies, one per lane, in source order.
  if (tid < 32) {
    for (int copy = lane; copy < 4 * N; copy += 32) {
      const int n = copy >> 2;
      const int piece = copy & 3;
      slot(n).stage(source_row(n), piece,
                    slice_column(piece, first_group, first_in_group),
                    &exchange.loaded[n / GROUP]);
    }
  }
  // The delta is read once, so it goes to registers rather than shared memory.
  Row update;
  if constexpr (HAS_DELTA) {
    update = load_row(delta + static_cast<long long>(token) * H, column);
  }

  // Per-source sum of squares and score dot in online v2's order, a group's sources interleaved.
  float2 reduce_pair[N];
#pragma unroll
  for (int g = 0; g < NUM_GROUPS; g++) {
    const int n0 = g * GROUP;
    const int count = N - n0 < GROUP ? N - n0 : GROUP;
    mbarrier_wait_cta(&exchange.loaded[g]);
    if constexpr (HAS_DELTA) {
      if (n0 + count == N) {
        Row layer = slot(N - 1).read(tid);
#pragma unroll
        for (int p = 0; p < PAIRS; p++) {
          layer.pair[p] = __hadd2(layer.pair[p], update.pair[p]);
        }
        slot(N - 1).write(tid, layer);
        store_row(layer_row, column, layer);
      }
    }
    float2 sq_local[GROUP] = {};
    float2 dot_local[GROUP] = {};
#pragma unroll
    for (int si = 0; si < SLICES; si++) {
      uint4 words[GROUP];
#pragma unroll
      for (int k = 0; k < GROUP; k++) {
        if (k < count) {
          if (si < SLICES - 1) {
            words[k] = *reinterpret_cast<const uint4*>(slot(n0 + k).slice(si, tid));
          } else {
            uint2 half = *reinterpret_cast<const uint2*>(slot(n0 + k).slice(si, tid));
            words[k] = make_uint4(half.x, half.y, 0, 0);
          }
        }
      }
      const int pairs = si < SLICES - 1 ? 4 : 2;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        if (j < pairs) {
          const int p = si * 4 + j;
#pragma unroll
          for (int k = 0; k < GROUP; k++) {
            if (k < count) {
              const uint32_t word = reinterpret_cast<const uint32_t*>(&words[k])[j];
              float2 f = widen(word);
              sq_local[k] = float2_fma(f, f, sq_local[k]);
              dot_local[k] = float2_fma(f, make_float2(q[2 * p], q[2 * p + 1]),
                                        dot_local[k]);
            }
          }
        }
      }
    }
#pragma unroll
    for (int k = 0; k < GROUP; k++) {
      if (k < count) {
        reduce_pair[n0 + k] = make_float2(sq_local[k].x + sq_local[k].y,
                                          dot_local[k].x + dot_local[k].y);
      }
    }
  }
  float stat[2 * N];
#pragma unroll
  for (int n = 0; n < N; n++) {
    stat[2 * n] = reduce_pair[n].x;
    stat[2 * n + 1] = reduce_pair[n].y;
  }
  int stat_index;
  const float stat_sum = warp_scatter_sum(stat, lane, stat_index);
  if constexpr (CLUSTER > 1) {
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    // Lanes holding distinct values (the first 2N indices) push each to every CTA.
    if (stat_index < 2 * N && (lane & stat_lane_mask<2 * N>()) == 0) {
      float* slot_ptr = &exchange.stats[comp_wid][0].x + stat_index;
#pragma unroll
      for (int peer = 0; peer < CLUSTER; peer++) {
        push_float(slot_ptr, stat_sum, &exchange.stats_ready, peer);
      }
    }
    mbarrier_wait_cluster(&exchange.stats_ready);
  } else {
    if (stat_index < 2 * N) {
      (&exchange.stats[comp_wid][0].x)[stat_index] = stat_sum;
    }
    __syncthreads();
  }

  // Cross-warp totals for four sources per pass, with online v2's tree.
  float logit[N];
  const int stat_n = lane / WARPS;
  const int stat_w = lane % WARPS;
#pragma unroll
  for (int n0 = 0; n0 < N; n0 += 4) {
    float local_logit = 0.f;
    float2 totals = {};
    if (n0 + stat_n < N) {
      totals = exchange.stats[stat_w][n0 + stat_n];
    }
#pragma unroll
    for (int offset = WARPS / 2; offset > 0; offset >>= 1) {
      totals.x += __shfl_down_sync(0xffffffff, totals.x, offset, WARPS);
      totals.y += __shfl_down_sync(0xffffffff, totals.y, offset, WARPS);
    }
    if (n0 + stat_n < N && stat_w == 0) {
      float local_rsig = rsqrtf(totals.x / H + eps_cache);
      local_logit = totals.y * local_rsig;
    }
#pragma unroll
    for (int n = n0; n < N && n < n0 + 4; n++) {
      logit[n] = __shfl_sync(0xffffffff, local_logit, (n - n0) * WARPS);
    }
  }

  // Online v2's 3-source online softmax, step by step.
  float acc32[PAIRS * 2] = {};
  float m_running = -FLT_MAX;
  float s_running = 0.f;
#pragma unroll
  for (int ci = 0; ci < NUM_CHUNKS; ci++) {
    const int ns = ci * CHUNK;
    const int an = N - ns < CHUNK ? N - ns : CHUNK;
    float m_chunk = -FLT_MAX;
#pragma unroll
    for (int n = 0; n < CHUNK; n++) {
      if (n < an) m_chunk = fmaxf(m_chunk, logit[ns + n]);
    }
    float m_new = fmaxf(m_running, m_chunk);
    float corr = exp2f((m_running - m_new) * LOG2_E);
    float w_n[CHUNK] = {};
    float w_sum = 0.f;
#pragma unroll
    for (int n = 0; n < CHUNK; n++) {
      if (n < an) {
        w_n[n] = exp2f((logit[ns + n] - m_new) * LOG2_E);
        w_sum += w_n[n];
      }
    }
    // Online v2 first scales the zero accumulator; NaN would reach it through w_n anyway.
    if (ci > 0) {
      float2 corr2 = make_float2(corr, corr);
#pragma unroll
      for (int p = 0; p < PAIRS; p++) {
        float2 a = float2_mul(make_float2(acc32[2 * p], acc32[2 * p + 1]), corr2);
        acc32[2 * p] = a.x;
        acc32[2 * p + 1] = a.y;
      }
    }
#pragma unroll
    for (int n = 0; n < CHUNK; n++) {
      if (n < an) {
        const Row value = slot(ns + n).read(tid);
        float2 wn = make_float2(w_n[n], w_n[n]);
#pragma unroll
        for (int p = 0; p < PAIRS; p++) {
          float2 a = float2_fma(wn, widen(value.pair[p]),
                                make_float2(acc32[2 * p], acc32[2 * p + 1]));
          acc32[2 * p] = a.x;
          acc32[2 * p + 1] = a.y;
        }
      }
    }
    s_running = s_running * corr + w_sum;
    m_running = m_new;
  }

  bf16_t* out_ptr = output + static_cast<long long>(token) * H;
  Row result;
  if constexpr (HAS_OUTPUT_NORM) {
    float2 output_sq_pair = {};
#pragma unroll
    for (int p = 0; p < PAIRS; p++) {
      float2 old = make_float2(acc32[2 * p], acc32[2 * p + 1]);
      output_sq_pair = float2_fma(old, old, output_sq_pair);
    }
    float output_sq = output_sq_pair.x + output_sq_pair.y;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      output_sq += __shfl_xor_sync(0xffffffff, output_sq, offset);
    }
    if constexpr (CLUSTER > 1) {
      if (lane < CLUSTER) {
        push_float(&exchange.norm[comp_wid], output_sq, &exchange.norm_ready, lane);
      }
      mbarrier_wait_cluster(&exchange.norm_ready);
    } else {
      if (lane == 0) {
        exchange.norm[comp_wid] = output_sq;
      }
      __syncthreads();
    }
    float total_sq = lane < WARPS ? exchange.norm[lane] : 0.f;
#pragma unroll
    for (int offset = WARPS / 2; offset > 0; offset >>= 1) {
      total_sq += __shfl_down_sync(0xffffffff, total_sq, offset, WARPS);
    }
    if (lane == 0) {
      total_sq = rsqrtf(total_sq / H + output_norm_eps * s_running * s_running);
    }
    float output_rsigma = __shfl_sync(0xffffffff, total_sq, 0);
    float2 rsigma2 = make_float2(output_rsigma, output_rsigma);
#pragma unroll
    for (int p = 0; p < PAIRS; p++) {
      float2 scaled = float2_mul_ftz(make_float2(acc32[2 * p], acc32[2 * p + 1]), rsigma2);
      result.pair[p] =
          __float22bfloat162_rn(float2_mul_ftz(scaled, widen(out_weight.pair[p])));
    }
  } else {
    float inv_s = 1.f / s_running;
    float2 inv2 = make_float2(inv_s, inv_s);
#pragma unroll
    for (int p = 0; p < PAIRS; p++) {
      float2 mixed = float2_mul(make_float2(acc32[2 * p], acc32[2 * p + 1]), inv2);
      result.pair[p] = __float22bfloat162_rn(mixed);
    }
  }
  store_row(out_ptr, column, result);
#endif
}

// Makes ``dev`` the current device for its lifetime, then restores the previous one.
class DeviceScope {
 public:
  explicit DeviceScope(int dev) {
    status_ = cudaGetDevice(&previous_);
    if (status_ == cudaSuccess && previous_ != dev) {
      status_ = cudaSetDevice(dev);
      switched_ = status_ == cudaSuccess;
    }
  }
  ~DeviceScope() {
    if (switched_) cudaSetDevice(previous_);
  }
  DeviceScope(const DeviceScope&) = delete;
  DeviceScope& operator=(const DeviceScope&) = delete;
  cudaError_t status() const { return status_; }

 private:
  int previous_ = 0;
  bool switched_ = false;
  cudaError_t status_ = cudaSuccess;
};

template <int N, int CLUSTER, bool HAS_DELTA, bool HAS_OUTPUT_NORM>
struct Variant {
  static constexpr int THREADS = WARPS / CLUSTER * 32;
  static constexpr int SMEM_BYTES = N * Slot<THREADS>::BYTES;

  static auto kernel() {
    return attn_res_fwd_token_kernel<N, CLUSTER, HAS_DELTA, HAS_OUTPUT_NORM>;
  }

  // Opts the current device ``dev`` into SMEM_BYTES of dynamic shared memory, once per device.
  static cudaError_t allow_shared_memory(int dev) {
    static bool allowed[64] = {};
    if (dev >= 0 && dev < 64 && allowed[dev]) {
      return cudaSuccess;
    }
    const cudaError_t status = cudaFuncSetAttribute(
        kernel(), cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    if (status == cudaSuccess && dev >= 0 && dev < 64) {
      allowed[dev] = true;
    }
    return status;
  }

  static cudaLaunchConfig_t config(int T, cudaStream_t stream, cudaLaunchAttribute* attrs,
                                   bool enable_pdl) {
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(CLUSTER * T, 1, 1);
    config.blockDim = dim3(THREADS, 1, 1);
    config.dynamicSmemBytes = SMEM_BYTES;
    config.stream = stream;
    int count = 0;
    if (CLUSTER > 1) {
      attrs[count].id = cudaLaunchAttributeClusterDimension;
      attrs[count].val.clusterDim.x = CLUSTER;
      attrs[count].val.clusterDim.y = 1;
      attrs[count].val.clusterDim.z = 1;
      count++;
    }
    if (enable_pdl) {
      attrs[count].id = cudaLaunchAttributeProgrammaticStreamSerialization;
      attrs[count].val.programmaticStreamSerializationAllowed = 1;
      count++;
    }
    config.attrs = attrs;
    config.numAttrs = count;
    return config;
  }

  // Launches on the current device ``dev``.
  static cudaError_t launch(const bf16_t* block_residual, bf16_t* layer_residual,
                            const bf16_t* delta, const bf16_t* res_weight,
                            const bf16_t* rms_weight, const bf16_t* output_norm_weight,
                            bf16_t* output, int T, int block_stride_m, int block_stride_r,
                            float rms_eps, int dev, cudaStream_t stream, bool enable_pdl) {
    const cudaError_t status = allow_shared_memory(dev);
    if (status != cudaSuccess) {
      return status;
    }
    cudaLaunchAttribute attrs[2];
    cudaLaunchConfig_t config = Variant::config(T, stream, attrs, enable_pdl);
    return cudaLaunchKernelEx(&config, kernel(), block_residual, layer_residual, delta,
                              res_weight, rms_weight, output, block_stride_m,
                              block_stride_r, rms_eps, output_norm_weight, rms_eps);
  }

  // Rows (one per cluster) device ``dev`` keeps resident at once, cached per device.
  static cudaError_t resident_rows(int dev, int num_sm, int* rows) {
    static int cached[64] = {};
    if (dev >= 0 && dev < 64 && cached[dev] > 0) {
      *rows = cached[dev];
      return cudaSuccess;
    }
    DeviceScope scope(dev);
    cudaError_t status = scope.status();
    if (status == cudaSuccess) {
      status = allow_shared_memory(dev);
    }
    if (status != cudaSuccess) {
      return status;
    }
    if (CLUSTER > 1) {
      cudaLaunchAttribute attrs[2];
      cudaLaunchConfig_t config = Variant::config(1, nullptr, attrs, false);
      status = cudaOccupancyMaxActiveClusters(rows, kernel(), &config);
    } else {
      int blocks = 0;
      status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel(), THREADS,
                                                             SMEM_BYTES);
      *rows = blocks * num_sm;
    }
    if (status == cudaSuccess && dev >= 0 && dev < 64) {
      cached[dev] = *rows;
    }
    return status;
  }
};

// Calls ``fn(Variant<...>{})`` for the runtime options.
template <typename Fn>
static void with_variant(int N, int cluster, bool has_delta, bool has_output_norm,
                         Fn&& fn) {
  auto with_options = [&](auto nsrc, auto cluster_tok, auto delta_tok, auto norm_tok) {
    fn(Variant<decltype(nsrc)::value, decltype(cluster_tok)::value,
               decltype(delta_tok)::value, decltype(norm_tok)::value>{});
  };
  auto with_cluster = [&](auto nsrc, auto delta_tok, auto norm_tok) {
    switch (cluster) {
      case 1: with_options(nsrc, std::integral_constant<int, 1>{}, delta_tok, norm_tok); break;
      case 2: with_options(nsrc, std::integral_constant<int, 2>{}, delta_tok, norm_tok); break;
      case 4: with_options(nsrc, std::integral_constant<int, 4>{}, delta_tok, norm_tok); break;
    }
  };
  auto with_flags = [&](auto nsrc) {
    if (has_delta && has_output_norm) {
      with_cluster(nsrc, std::true_type{}, std::true_type{});
    } else if (has_delta) {
      with_cluster(nsrc, std::true_type{}, std::false_type{});
    } else if (has_output_norm) {
      with_cluster(nsrc, std::false_type{}, std::true_type{});
    } else {
      with_cluster(nsrc, std::false_type{}, std::false_type{});
    }
  };
  switch (N) {
    case 1: with_flags(std::integral_constant<int, 1>{}); break;
    case 2: with_flags(std::integral_constant<int, 2>{}); break;
    case 3: with_flags(std::integral_constant<int, 3>{}); break;
    case 4: with_flags(std::integral_constant<int, 4>{}); break;
    case 5: with_flags(std::integral_constant<int, 5>{}); break;
    case 6: with_flags(std::integral_constant<int, 6>{}); break;
    case 7: with_flags(std::integral_constant<int, 7>{}); break;
    case 8: with_flags(std::integral_constant<int, 8>{}); break;
    case 9: with_flags(std::integral_constant<int, 9>{}); break;
    case 10: with_flags(std::integral_constant<int, 10>{}); break;
    case 11: with_flags(std::integral_constant<int, 11>{}); break;
    case 12: with_flags(std::integral_constant<int, 12>{}); break;
  }
}

// Junction: the TP all-reduce producing the layer residual, then the token kernel's mix, in one launch.

constexpr int JUNCTION_RANKS = 8;
constexpr int JUNCTION_THREADS = WARPS * 32;  // one token per CTA, as CLUSTER = 1
constexpr int ROW_FRAGMENTS = H / 8;          // 16-byte fragments per row
constexpr int PUBLISH_DEPTH = 4;              // fragments each thread loads before storing
constexpr uint32_t LAMPORT_EMPTY = 0x80008000u;  // -0.0 in both halves

__device__ __forceinline__ bool has_negative_zero(uint32_t word) {
  return (word & 0xffffu) == 0x8000u || (word >> 16) == 0x8000u;
}

__device__ __forceinline__ uint32_t clear_negative_zero(uint32_t word) {
  if ((word & 0xffffu) == 0x8000u) word &= 0xffff0000u;
  if ((word >> 16) == 0x8000u) word &= 0x0000ffffu;
  return word;
}

__device__ __forceinline__ bool has_negative_zero(const uint4& v) {
  return has_negative_zero(v.x) | has_negative_zero(v.y) | has_negative_zero(v.z) |
         has_negative_zero(v.w);
}

__device__ __forceinline__ uint4 clear_negative_zero(const uint4& v) {
  return make_uint4(clear_negative_zero(v.x), clear_negative_zero(v.y),
                    clear_negative_zero(v.z), clear_negative_zero(v.w));
}

__device__ __forceinline__ uint4 load_volatile(const bf16_t* pointer) {
  uint4 v;
  asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(pointer));
  return v;
}

__device__ __forceinline__ uint2 load_volatile_half(const bf16_t* pointer) {
  uint2 v;
  asm volatile("ld.volatile.global.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(pointer));
  return v;
}

__device__ __forceinline__ void store_peer(long long address, const uint4& v) {
  asm volatile("st.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(address), "r"(v.x), "r"(v.y),
               "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ void store_multicast(long long address, const uint4& v) {
  asm volatile("multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1,%2,%3,%4};" ::"l"(address),
               "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

// This thread's columns of a multicast row once no half is -0.0; then re-armed.
__device__ __forceinline__ Row poll_row(bf16_t* row, const int (&column)[SLICES]) {
  uint4 words[SLICES - 1];
  uint2 tail;
  bool pending = true;
  while (pending) {
#pragma unroll
    for (int si = 0; si < SLICES - 1; si++) words[si] = load_volatile(row + column[si]);
    tail = load_volatile_half(row + column[SLICES - 1]);
    pending = has_negative_zero(words[0]) | has_negative_zero(words[1]) |
              has_negative_zero(words[2]) | has_negative_zero(tail.x) |
              has_negative_zero(tail.y);
  }
  Row value;
  const uint4 empty = make_uint4(LAMPORT_EMPTY, LAMPORT_EMPTY, LAMPORT_EMPTY, LAMPORT_EMPTY);
#pragma unroll
  for (int si = 0; si < SLICES - 1; si++) {
    *reinterpret_cast<uint4*>(&value.pair[si * 4]) = words[si];
    *reinterpret_cast<uint4*>(row + column[si]) = empty;
  }
  *reinterpret_cast<uint2*>(&value.pair[12]) = tail;
  *reinterpret_cast<uint2*>(row + column[SLICES - 1]) = make_uint2(LAMPORT_EMPTY, LAMPORT_EMPTY);
  return value;
}

// The CLUSTER = 1 token kernel's mix of a staged row; ``update`` is the residual's delta, or without HAS_DELTA the residual.
template <int N, bool HAS_DELTA>
__device__ __forceinline__ Row mix_staged_row(Exchange& exchange, char* staged, const Row& update,
                                              bf16_t* layer_row, const int (&column)[SLICES],
                                              const float (&q)[PAIRS * 2], const Row& out_weight,
                                              float eps_cache, float output_norm_eps) {
  constexpr int THREADS = JUNCTION_THREADS;
  constexpr int NUM_CHUNKS = (N + CHUNK - 1) / CHUNK;
  constexpr int NUM_GROUPS = (N + GROUP - 1) / GROUP;
  auto slot = [&](int n) { return Slot<THREADS>{staged + n * Slot<THREADS>::BYTES}; };
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int comp_wid = tid >> 5;
  if constexpr (!HAS_DELTA) {
    slot(N - 1).write(tid, update);
    store_row(layer_row, column, update);
  }

  float2 reduce_pair[N];
#pragma unroll
  for (int g = 0; g < NUM_GROUPS; g++) {
    const int n0 = g * GROUP;
    const int count = N - n0 < GROUP ? N - n0 : GROUP;
    mbarrier_wait_cta(&exchange.loaded[g]);
    if constexpr (HAS_DELTA) {
      if (n0 + count == N) {
        Row layer = slot(N - 1).read(tid);
#pragma unroll
        for (int p = 0; p < PAIRS; p++) {
          layer.pair[p] = __hadd2(layer.pair[p], update.pair[p]);
        }
        slot(N - 1).write(tid, layer);
        store_row(layer_row, column, layer);
      }
    }
    float2 sq_local[GROUP] = {};
    float2 dot_local[GROUP] = {};
#pragma unroll
    for (int si = 0; si < SLICES; si++) {
      uint4 words[GROUP];
#pragma unroll
      for (int k = 0; k < GROUP; k++) {
        if (k < count) {
          if (si < SLICES - 1) {
            words[k] = *reinterpret_cast<const uint4*>(slot(n0 + k).slice(si, tid));
          } else {
            uint2 half = *reinterpret_cast<const uint2*>(slot(n0 + k).slice(si, tid));
            words[k] = make_uint4(half.x, half.y, 0, 0);
          }
        }
      }
      const int pairs = si < SLICES - 1 ? 4 : 2;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        if (j < pairs) {
          const int p = si * 4 + j;
#pragma unroll
          for (int k = 0; k < GROUP; k++) {
            if (k < count) {
              const uint32_t word = reinterpret_cast<const uint32_t*>(&words[k])[j];
              float2 f = widen(word);
              sq_local[k] = float2_fma(f, f, sq_local[k]);
              dot_local[k] =
                  float2_fma(f, make_float2(q[2 * p], q[2 * p + 1]), dot_local[k]);
            }
          }
        }
      }
    }
#pragma unroll
    for (int k = 0; k < GROUP; k++) {
      if (k < count) {
        reduce_pair[n0 + k] =
            make_float2(sq_local[k].x + sq_local[k].y, dot_local[k].x + dot_local[k].y);
      }
    }
  }
  float stat[2 * N];
#pragma unroll
  for (int n = 0; n < N; n++) {
    stat[2 * n] = reduce_pair[n].x;
    stat[2 * n + 1] = reduce_pair[n].y;
  }
  int stat_index;
  const float stat_sum = warp_scatter_sum(stat, lane, stat_index);
  if (stat_index < 2 * N) {
    (&exchange.stats[comp_wid][0].x)[stat_index] = stat_sum;
  }
  __syncthreads();

  float logit[N];
  const int stat_n = lane / WARPS;
  const int stat_w = lane % WARPS;
#pragma unroll
  for (int n0 = 0; n0 < N; n0 += 4) {
    float local_logit = 0.f;
    float2 totals = {};
    if (n0 + stat_n < N) {
      totals = exchange.stats[stat_w][n0 + stat_n];
    }
#pragma unroll
    for (int offset = WARPS / 2; offset > 0; offset >>= 1) {
      totals.x += __shfl_down_sync(0xffffffff, totals.x, offset, WARPS);
      totals.y += __shfl_down_sync(0xffffffff, totals.y, offset, WARPS);
    }
    if (n0 + stat_n < N && stat_w == 0) {
      float local_rsig = rsqrtf(totals.x / H + eps_cache);
      local_logit = totals.y * local_rsig;
    }
#pragma unroll
    for (int n = n0; n < N && n < n0 + 4; n++) {
      logit[n] = __shfl_sync(0xffffffff, local_logit, (n - n0) * WARPS);
    }
  }

  float acc32[PAIRS * 2] = {};
  float m_running = -FLT_MAX;
  float s_running = 0.f;
#pragma unroll
  for (int ci = 0; ci < NUM_CHUNKS; ci++) {
    const int ns = ci * CHUNK;
    const int an = N - ns < CHUNK ? N - ns : CHUNK;
    float m_chunk = -FLT_MAX;
#pragma unroll
    for (int n = 0; n < CHUNK; n++) {
      if (n < an) m_chunk = fmaxf(m_chunk, logit[ns + n]);
    }
    float m_new = fmaxf(m_running, m_chunk);
    float corr = exp2f((m_running - m_new) * LOG2_E);
    float w_n[CHUNK] = {};
    float w_sum = 0.f;
#pragma unroll
    for (int n = 0; n < CHUNK; n++) {
      if (n < an) {
        w_n[n] = exp2f((logit[ns + n] - m_new) * LOG2_E);
        w_sum += w_n[n];
      }
    }
    if (ci > 0) {
      float2 corr2 = make_float2(corr, corr);
#pragma unroll
      for (int p = 0; p < PAIRS; p++) {
        float2 a = float2_mul(make_float2(acc32[2 * p], acc32[2 * p + 1]), corr2);
        acc32[2 * p] = a.x;
        acc32[2 * p + 1] = a.y;
      }
    }
#pragma unroll
    for (int n = 0; n < CHUNK; n++) {
      if (n < an) {
        const Row value = slot(ns + n).read(tid);
        float2 wn = make_float2(w_n[n], w_n[n]);
#pragma unroll
        for (int p = 0; p < PAIRS; p++) {
          float2 a = float2_fma(wn, widen(value.pair[p]),
                                make_float2(acc32[2 * p], acc32[2 * p + 1]));
          acc32[2 * p] = a.x;
          acc32[2 * p + 1] = a.y;
        }
      }
    }
    s_running = s_running * corr + w_sum;
    m_running = m_new;
  }

  float2 output_sq_pair = {};
#pragma unroll
  for (int p = 0; p < PAIRS; p++) {
    float2 old = make_float2(acc32[2 * p], acc32[2 * p + 1]);
    output_sq_pair = float2_fma(old, old, output_sq_pair);
  }
  float output_sq = output_sq_pair.x + output_sq_pair.y;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    output_sq += __shfl_xor_sync(0xffffffff, output_sq, offset);
  }
  if (lane == 0) {
    exchange.norm[comp_wid] = output_sq;
  }
  __syncthreads();
  float total_sq = lane < WARPS ? exchange.norm[lane] : 0.f;
#pragma unroll
  for (int offset = WARPS / 2; offset > 0; offset >>= 1) {
    total_sq += __shfl_down_sync(0xffffffff, total_sq, offset, WARPS);
  }
  if (lane == 0) {
    total_sq = rsqrtf(total_sq / H + output_norm_eps * s_running * s_running);
  }
  float output_rsigma = __shfl_sync(0xffffffff, total_sq, 0);
  float2 rsigma2 = make_float2(output_rsigma, output_rsigma);
  Row result;
#pragma unroll
  for (int p = 0; p < PAIRS; p++) {
    float2 scaled = float2_mul_ftz(make_float2(acc32[2 * p], acc32[2 * p + 1]), rsigma2);
    result.pair[p] = __float22bfloat162_rn(float2_mul_ftz(scaled, widen(out_weight.pair[p])));
  }
  return result;
}

// BT's owner-reduce all-reduce, then the CLUSTER = 1 token kernel's mix per row; the grid must be resident.
template <int R, int N, bool HAS_DELTA>
__global__ void __launch_bounds__(JUNCTION_THREADS) attn_res_junction_kernel(
    const bf16_t* __restrict__ partial, bf16_t* recv, const long long* __restrict__ recv_peers,
    bf16_t* gather, long long gather_multicast, int rank, int T, int recv_rows,
    const bf16_t* __restrict__ block_res, bf16_t* __restrict__ layer_res,
    const bf16_t* __restrict__ res_w, const bf16_t* __restrict__ rms_w,
    bf16_t* __restrict__ output, int block_stride_m, int block_stride_r, float rms_eps,
    const bf16_t* __restrict__ output_norm_weight, float output_norm_eps) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1100
  static_assert(N >= 1 && N <= 12);
  static_assert(R == 4 || R == 8);
  constexpr int THREADS = JUNCTION_THREADS;
  constexpr int NUM_GROUPS = (N + GROUP - 1) / GROUP;
  __shared__ Exchange exchange;
  extern __shared__ __align__(16) char staged[];
  auto slot = [&](int n) { return Slot<THREADS>{staged + n * Slot<THREADS>::BYTES}; };

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int comp_wid = tid >> 5;
  const int group = comp_wid >= 4 ? 1 : 0;
  const int thread_in_group = tid & (THREADS_PER_GROUP - 1);
  int column[SLICES];
#pragma unroll
  for (int si = 0; si < SLICES; si++) {
    column[si] = slice_column(si, group, thread_in_group);
  }

  // Weights are not produced upstream, so they load before the PDL wait.
  float q[PAIRS * 2];
  {
    const Row rms = load_row(rms_w, column);
    const Row res = load_row(res_w, column);
#pragma unroll
    for (int p = 0; p < PAIRS; p++) {
      float2 product = float2_mul_ftz(widen(rms.pair[p]), widen(res.pair[p]));
      q[2 * p] = product.x;
      q[2 * p + 1] = product.y;
    }
  }
  const Row out_weight = load_row(output_norm_weight, column);
  float eps_cache;
  asm volatile("mov.b32 %0, %1;" : "=f"(eps_cache) : "f"(rms_eps));

  // Without a delta the last source comes from the all-reduce, not a bulk copy.
  constexpr int STAGED = HAS_DELTA ? N : N - 1;
  auto arm = [&]() {
    if (tid == 0) {
#pragma unroll
      for (int g = 0; g < NUM_GROUPS; g++) {
        const int last = N - g * GROUP < GROUP ? N : (g + 1) * GROUP;
        const int rows = (last < STAGED ? last : STAGED) - g * GROUP;
        mbarrier_arm(&exchange.loaded[g], rows * Slot<THREADS>::BYTES);
      }
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
  };
  auto stage = [&](int token) {
    if (tid < 32) {
      for (int copy = lane; copy < 4 * STAGED; copy += 32) {
        const int n = copy >> 2;
        const int piece = copy & 3;
        const bf16_t* row = n < N - 1 ? block_res + static_cast<long long>(token) * block_stride_m +
                                            static_cast<long long>(n) * block_stride_r
                                      : layer_res + static_cast<long long>(token) * H;
        slot(n).stage(row, piece, slice_column(piece, 0, 0), &exchange.loaded[n / GROUP]);
      }
    }
  };

  arm();
  cudaGridDependencySynchronize();
  // Dependents launch only once every CTA here triggered, so all of this grid is resident first.
  cudaTriggerProgrammaticLaunchCompletion();
  if (blockIdx.x < T) stage(blockIdx.x);

  const int threads = gridDim.x * THREADS;
  const int thread = blockIdx.x * THREADS + tid;
  // Publish every partial fragment into its row owner's receive slot for this rank.
  const int fragments = T * ROW_FRAGMENTS;
  for (int base = thread; base < fragments; base += PUBLISH_DEPTH * threads) {
    uint4 value[PUBLISH_DEPTH];
#pragma unroll
    for (int k = 0; k < PUBLISH_DEPTH; k++) {
      const int i = base + k * threads;
      if (i < fragments) value[k] = reinterpret_cast<const uint4*>(partial)[i];
    }
#pragma unroll
    for (int k = 0; k < PUBLISH_DEPTH; k++) {
      const int i = base + k * threads;
      if (i < fragments) {
        const int token = i / ROW_FRAGMENTS;
        const int fragment = i - token * ROW_FRAGMENTS;
        const long long offset =
            static_cast<long long>(rank * recv_rows + token / R) * H + fragment * 8;
        store_peer(recv_peers[token % R] + offset * 2, clear_negative_zero(value[k]));
      }
    }
  }
  // Reduce every owned fragment and multicast the BF16 sum into every rank's gather row.
  const int owned = (T - rank + R - 1) / R * ROW_FRAGMENTS;
  const long long slot_stride = static_cast<long long>(recv_rows) * H;
  for (int i = thread; i < owned; i += threads) {
    const int local_token = i / ROW_FRAGMENTS;
    const int fragment = i - local_token * ROW_FRAGMENTS;
    bf16_t* mailbox = recv + static_cast<long long>(local_token) * H + fragment * 8;
    uint4 value[R];
    bool pending = true;
    while (pending) {
      pending = false;
#pragma unroll
      for (int r = 0; r < R; r++) {
        value[r] = load_volatile(mailbox + r * slot_stride);
        pending |= has_negative_zero(value[r]);
      }
    }
    float sum[8] = {};
#pragma unroll
    for (int r = 0; r < R; r++) {
      const uint32_t* words = reinterpret_cast<const uint32_t*>(&value[r]);
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const float2 x = widen(words[j]);
        sum[2 * j] = add_rn(sum[2 * j], x.x);
        sum[2 * j + 1] = add_rn(sum[2 * j + 1], x.y);
      }
    }
    uint4 reduced;
    uint32_t* words = reinterpret_cast<uint32_t*>(&reduced);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const __nv_bfloat162 pair = __floats2bfloat162_rn(sum[2 * j], sum[2 * j + 1]);
      words[j] = clear_negative_zero(*reinterpret_cast<const uint32_t*>(&pair));
    }
    const long long token = static_cast<long long>(local_token) * R + rank;
    store_multicast(gather_multicast + (token * H + fragment * 8) * 2, reduced);
#pragma unroll
    for (int r = 0; r < R; r++) {
      *reinterpret_cast<uint4*>(mailbox + r * slot_stride) =
          make_uint4(LAMPORT_EMPTY, LAMPORT_EMPTY, LAMPORT_EMPTY, LAMPORT_EMPTY);
    }
  }

  for (int token = blockIdx.x; token < T; token += gridDim.x) {
    if (token != static_cast<int>(blockIdx.x)) {
      __syncthreads();
      arm();
      stage(token);
    }
    bf16_t* layer_row = layer_res + static_cast<long long>(token) * H;
    const Row update = poll_row(gather + static_cast<long long>(token) * H, column);
    const Row result = mix_staged_row<N, HAS_DELTA>(exchange, staged, update, layer_row, column, q,
                                                    out_weight, eps_cache, output_norm_eps);
    store_row(output + static_cast<long long>(token) * H, column, result);
  }
#endif
}

template <int R, int N, bool HAS_DELTA>
struct Junction {
  static constexpr int SMEM_BYTES = N * Slot<JUNCTION_THREADS>::BYTES;

  static auto kernel() { return attn_res_junction_kernel<R, N, HAS_DELTA>; }

  // CTAs device ``dev`` keeps resident at once, cached per device.
  static cudaError_t resident_ctas(int dev, int* ctas) {
    static int cached[64] = {};
    if (dev >= 0 && dev < 64 && cached[dev] > 0) {
      *ctas = cached[dev];
      return cudaSuccess;
    }
    DeviceScope scope(dev);
    cudaError_t status = scope.status();
    if (status == cudaSuccess) {
      status = cudaFuncSetAttribute(kernel(), cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    SMEM_BYTES);
    }
    int blocks = 0;
    int num_sm = 0;
    if (status == cudaSuccess) {
      status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel(), JUNCTION_THREADS,
                                                             SMEM_BYTES);
    }
    if (status == cudaSuccess) {
      status = cudaDeviceGetAttribute(&num_sm, cudaDevAttrMultiProcessorCount, dev);
    }
    if (status != cudaSuccess) {
      return status;
    }
    *ctas = blocks * num_sm;
    if (dev >= 0 && dev < 64) {
      cached[dev] = *ctas;
    }
    return cudaSuccess;
  }

  // Launches on the current device ``dev``: one CTA per row, at most a resident grid.
  static cudaError_t launch(const JunctionArgs& a, int dev, cudaStream_t stream, bool enable_pdl) {
    int ctas = 0;
    cudaError_t status = resident_ctas(dev, &ctas);
    if (status != cudaSuccess) {
      return status;
    }
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(a.T < ctas ? a.T : ctas, 1, 1);
    config.blockDim = dim3(JUNCTION_THREADS, 1, 1);
    config.dynamicSmemBytes = SMEM_BYTES;
    config.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attrs;
    config.numAttrs = enable_pdl ? 1 : 0;
    return cudaLaunchKernelEx(&config, kernel(), a.partial, a.recv, a.recv_peers, a.gather,
                              a.gather_multicast, a.rank, a.T, a.recv_rows, a.block_residual,
                              a.layer_residual, a.res_weight, a.rms_weight, a.output,
                              a.block_stride_m, a.block_stride_r, a.rms_eps,
                              a.output_norm_weight, a.rms_eps);
  }
};

template <int N, bool HAS_DELTA>
using Junction4 = Junction<4, N, HAS_DELTA>;
template <int N, bool HAS_DELTA>
using Junction8 = Junction<8, N, HAS_DELTA>;

// Calls ``fn(Launcher<...>{})`` for the runtime options.
template <template <int, bool> class Launcher, typename Fn>
static void with_junction(int N, bool has_delta, Fn&& fn) {
  auto with_delta = [&](auto nsrc) {
    if (has_delta) {
      fn(Launcher<decltype(nsrc)::value, true>{});
    } else {
      fn(Launcher<decltype(nsrc)::value, false>{});
    }
  };
  switch (N) {
    case 1: with_delta(std::integral_constant<int, 1>{}); break;
    case 2: with_delta(std::integral_constant<int, 2>{}); break;
    case 3: with_delta(std::integral_constant<int, 3>{}); break;
    case 4: with_delta(std::integral_constant<int, 4>{}); break;
    case 5: with_delta(std::integral_constant<int, 5>{}); break;
    case 6: with_delta(std::integral_constant<int, 6>{}); break;
    case 7: with_delta(std::integral_constant<int, 7>{}); break;
    case 8: with_delta(std::integral_constant<int, 8>{}); break;
    case 9: with_delta(std::integral_constant<int, 9>{}); break;
    case 10: with_delta(std::integral_constant<int, 10>{}); break;
    case 11: with_delta(std::integral_constant<int, 11>{}); break;
    case 12: with_delta(std::integral_constant<int, 12>{}); break;
  }
}

// Row-owned junction: the multimem all-reduce's in-switch sum of a rank's own rows, their mix, and the mix multicast.

constexpr int COLUMN_BLOCK = H / JUNCTION_RANKS;  // residual columns each rank injects

__device__ __forceinline__ uint4 multimem_ld_reduce(long long address) {
  uint4 v;
  asm volatile(
      "multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {%0,%1,%2,%3}, [%4];"
      : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
      : "l"(address)
      : "memory");
  return v;
}

// An even lane's 4 last-slice columns and its odd neighbour's, as the 16-byte vector they form.
__device__ __forceinline__ uint4 pair_tail(const uint2& mine) {
  const uint32_t upper_x = __shfl_xor_sync(0xffffffff, mine.x, 1);
  const uint32_t upper_y = __shfl_xor_sync(0xffffffff, mine.y, 1);
  return make_uint4(mine.x, mine.y, upper_x, upper_y);
}

// The time, in %globaltimer nanoseconds, past which a row junction's waits trap.
__device__ __forceinline__ unsigned long long deadline_after(unsigned long long timeout_ns) {
  unsigned long long now;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
  return now + timeout_ns;
}

// Traps once %globaltimer passes ``deadline``, reading it every 256th failed poll: a read per poll slowed the barrier.
__device__ __forceinline__ void trap_past(unsigned long long deadline, unsigned& polls) {
  if ((++polls & 255) != 0) return;
  unsigned long long now;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
  if (now > deadline) asm volatile("trap;");
}

// The barriers of a launch that waits for no window, and of the row gather, wait without a bound.
constexpr unsigned long long NO_DEADLINE = ~0ull;

// Pairs this CTA with the same CTA of every rank, as the multimem all-reduce's barrier; RELEASE publishes its stores.
template <bool RELEASE>
__device__ __forceinline__ void rank_barrier(const long long* __restrict__ flag_peers, int rank,
                                             unsigned long long deadline) {
  if (threadIdx.x < JUNCTION_RANKS) {
    const long long first = static_cast<long long>(blockIdx.x) * JUNCTION_RANKS;
    const long long send = flag_peers[threadIdx.x] + (first + rank) * 4;
    const long long wait = flag_peers[rank] + (first + threadIdx.x) * 4;
    uint32_t old = 1;
    unsigned polls = 0;
    while (old != 0) {
      if constexpr (RELEASE) {
        asm volatile("atom.release.sys.global.cas.b32 %0, [%1], 0, 1;"
                     : "=r"(old)
                     : "l"(send)
                     : "memory");
      } else {
        asm volatile("atom.relaxed.sys.global.cas.b32 %0, [%1], 0, 1;"
                     : "=r"(old)
                     : "l"(send)
                     : "memory");
      }
      if (old != 0) trap_past(deadline, polls);
    }
    while (old != 1) {
      if constexpr (RELEASE) {
        asm volatile("atom.acquire.sys.global.cas.b32 %0, [%1], 1, 0;"
                     : "=r"(old)
                     : "l"(wait)
                     : "memory");
      } else {
        asm volatile("atom.relaxed.sys.global.cas.b32 %0, [%1], 1, 0;"
                     : "=r"(old)
                     : "l"(wait)
                     : "memory");
      }
      if (old != 1) trap_past(deadline, polls);
    }
  }
}

// Peers read these stores at their own addresses, aliases of the ones stored to: fence the alias proxy first.
__device__ __forceinline__ void release_to_ranks(const long long* __restrict__ flag_peers, int rank,
                                                 unsigned long long deadline) {
  asm volatile("fence.proxy.alias;" ::: "memory");
  __syncthreads();
  rank_barrier<true>(flag_peers, rank, deadline);
}

// Waits until every rank has signalled ``window`` of its partial with this round's ``round``; traps past ``deadline``.
__device__ __forceinline__ void wait_window(const unsigned long long* __restrict__ ready, int window,
                                            unsigned long long round, unsigned long long deadline) {
  if (threadIdx.x < JUNCTION_RANKS) {
    const long long slot =
        reinterpret_cast<long long>(ready) + (static_cast<long long>(window) * JUNCTION_RANKS + threadIdx.x) * 8;
    unsigned long long seen = 0;
    unsigned polls = 0;
    asm volatile("ld.acquire.sys.global.b64 %0, [%1];" : "=l"(seen) : "l"(slot) : "memory");
    while (seen != round) {
      trap_past(deadline, polls);
      __nanosleep(64);
      asm volatile("ld.acquire.sys.global.b64 %0, [%1];" : "=l"(seen) : "l"(slot) : "memory");
    }
  }
  __syncthreads();
}

// In-switch sums of a staged partial's rows [first_row, first_row + rows), their CLUSTER = 1 mix, multicast to every rank.
// With ``ready``, a row of window ``row / window_rows`` waits for every rank's signal of that window in this round.
template <int N, bool HAS_DELTA>
__global__ void __launch_bounds__(JUNCTION_THREADS) attn_res_rows_junction_kernel(
    long long partial_multicast, long long hidden_multicast,
    const long long* __restrict__ flag_peers, const long long* __restrict__ column_peers, int rank,
    int first_row, int rows, const bf16_t* __restrict__ block_res, bf16_t* __restrict__ layer_res,
    const bf16_t* __restrict__ res_w, const bf16_t* __restrict__ rms_w, int block_stride_m,
    int block_stride_r, float rms_eps, const bf16_t* __restrict__ output_norm_weight,
    float output_norm_eps, const unsigned long long* __restrict__ ready,
    const unsigned long long* __restrict__ round,
    int window_rows, int windows, unsigned long long timeout_ns) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1100
  static_assert(N >= 1 && N <= 12);
  constexpr int THREADS = JUNCTION_THREADS;
  constexpr int NUM_GROUPS = (N + GROUP - 1) / GROUP;
  __shared__ Exchange exchange;
  extern __shared__ __align__(16) char staged[];
  auto slot = [&](int n) { return Slot<THREADS>{staged + n * Slot<THREADS>::BYTES}; };

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int comp_wid = tid >> 5;
  const int group = comp_wid >= 4 ? 1 : 0;
  const int thread_in_group = tid & (THREADS_PER_GROUP - 1);
  int column[SLICES];
#pragma unroll
  for (int si = 0; si < SLICES; si++) {
    column[si] = slice_column(si, group, thread_in_group);
  }

  // Weights are not produced upstream, so they load before the PDL wait.
  float q[PAIRS * 2];
  {
    const Row rms = load_row(rms_w, column);
    const Row res = load_row(res_w, column);
#pragma unroll
    for (int p = 0; p < PAIRS; p++) {
      float2 product = float2_mul_ftz(widen(rms.pair[p]), widen(res.pair[p]));
      q[2 * p] = product.x;
      q[2 * p + 1] = product.y;
    }
  }
  const Row out_weight = load_row(output_norm_weight, column);
  float eps_cache;
  asm volatile("mov.b32 %0, %1;" : "=f"(eps_cache) : "f"(rms_eps));

  // Without a delta the last source is the reduced row itself, not a bulk copy.
  constexpr int STAGED = HAS_DELTA ? N : N - 1;
  auto arm = [&]() {
    if (tid == 0) {
#pragma unroll
      for (int g = 0; g < NUM_GROUPS; g++) {
        const int last = N - g * GROUP < GROUP ? N : (g + 1) * GROUP;
        const int count = (last < STAGED ? last : STAGED) - g * GROUP;
        mbarrier_arm(&exchange.loaded[g], count * Slot<THREADS>::BYTES);
      }
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
  };
  auto stage = [&](int row) {
    if (tid < 32) {
      for (int copy = lane; copy < 4 * STAGED; copy += 32) {
        const int n = copy >> 2;
        const int piece = copy & 3;
        const bf16_t* source = n < N - 1 ? block_res + static_cast<long long>(row) * block_stride_m +
                                               static_cast<long long>(n) * block_stride_r
                                         : layer_res + static_cast<long long>(row) * H;
        slot(n).stage(source, piece, slice_column(piece, 0, 0), &exchange.loaded[n / GROUP]);
      }
    }
  };

  const bool even_lane = (lane & 1) == 0;
  // One deadline bounds a windowed launch's barriers and window waits together.
  const unsigned long long deadline = ready != nullptr ? deadline_after(timeout_ns) : NO_DEADLINE;
  arm();
  cudaTriggerProgrammaticLaunchCompletion();
  // The local sources load while the ranks meet.
  if (static_cast<int>(blockIdx.x) < rows) stage(blockIdx.x);
  rank_barrier<false>(flag_peers, rank, deadline);
  __syncthreads();

  int waited = -1;
  // The round the producer stream opened before this launch's start; only its signals count.
  const unsigned long long current = ready != nullptr ? *round : 0;
  for (int row = blockIdx.x; row < rows; row += gridDim.x) {
    if (row != static_cast<int>(blockIdx.x)) {
      __syncthreads();
      arm();
      stage(row);
    }
    if (ready != nullptr) {
      for (; waited < row / window_rows; waited++) wait_window(ready, waited + 1, current, deadline);
    }
    const long long offset = static_cast<long long>(first_row + row) * H;
    Row update;
#pragma unroll
    for (int si = 0; si < SLICES - 1; si++) {
      *reinterpret_cast<uint4*>(&update.pair[si * 4]) =
          multimem_ld_reduce(partial_multicast + (offset + column[si]) * 2);
    }
    // Lane pairs load the last slice's 4-column pieces as one 16-byte vector, as the multimem all-reduce does.
    uint4 pair_sum = {};
    if (even_lane) pair_sum = multimem_ld_reduce(partial_multicast + (offset + column[SLICES - 1]) * 2);
    const uint32_t upper_x = __shfl_xor_sync(0xffffffff, pair_sum.z, 1);
    const uint32_t upper_y = __shfl_xor_sync(0xffffffff, pair_sum.w, 1);
    *reinterpret_cast<uint2*>(&update.pair[12]) =
        even_lane ? make_uint2(pair_sum.x, pair_sum.y) : make_uint2(upper_x, upper_y);
    const Row result =
        mix_staged_row<N, HAS_DELTA>(exchange, staged, update, layer_res + static_cast<long long>(row) * H,
                                     column, q, out_weight, eps_cache, output_norm_eps);
#pragma unroll
    for (int si = 0; si < SLICES - 1; si++) {
      store_multicast(hidden_multicast + (offset + column[si]) * 2,
                      *reinterpret_cast<const uint4*>(&result.pair[si * 4]));
    }
    const uint4 tail = pair_tail(*reinterpret_cast<const uint2*>(&result.pair[12]));
    if (even_lane) store_multicast(hidden_multicast + (offset + column[SLICES - 1]) * 2, tail);
    if (column_peers != nullptr) {
      const Row residual = HAS_DELTA ? slot(N - 1).read(tid) : update;
      const long long block_offset = static_cast<long long>(first_row + row) * COLUMN_BLOCK;
#pragma unroll
      for (int si = 0; si < SLICES; si++) {
        const int block = column[si] / COLUMN_BLOCK;
        const long long address =
            column_peers[block] + (block_offset + column[si] - block * COLUMN_BLOCK) * 2;
        if (si < SLICES - 1) {
          store_peer(address, *reinterpret_cast<const uint4*>(&residual.pair[si * 4]));
        } else {
          const uint4 tail = pair_tail(*reinterpret_cast<const uint2*>(&residual.pair[12]));
          if (even_lane) store_peer(address, tail);
        }
      }
    }
  }
  if (ready != nullptr) {
    for (; waited < windows - 1; waited++) wait_window(ready, waited + 1, current, deadline);
  }
  release_to_ranks(flag_peers, rank, deadline);
#endif
}

// Opens a round of windows: signals carry, and the junction launched after it accepts, only the new round.
__global__ void rows_windows_open_kernel(unsigned long long* __restrict__ round) {
  const unsigned long long next = *round + 1;
  // Round 0 is the slots' initial value, so a round that wraps skips it.
  *round = next == 0 ? 1 : next;
}

// Signals ``window`` of this rank's staged partial, stored by earlier kernels, ready to every rank's junction.
__global__ void rows_window_ready_kernel(const long long* __restrict__ ready_peers,
                                         const unsigned long long* __restrict__ round, int rank,
                                         int window) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1100
  if (threadIdx.x < JUNCTION_RANKS) {
    const unsigned long long current = *round;
    const long long slot =
        ready_peers[threadIdx.x] + (static_cast<long long>(window) * JUNCTION_RANKS + rank) * 8;
    asm volatile("fence.acq_rel.sys;" ::: "memory");
    asm volatile("st.relaxed.sys.global.b64 [%0], %1;" ::"l"(slot), "l"(current) : "memory");
  }
#endif
}

// Multicasts rows [first_row, first_row + rows) of a T-row tensor, this rank's, into every rank's copy.
__global__ void __launch_bounds__(JUNCTION_THREADS) rows_gather_kernel(
    const uint4* __restrict__ owned, long long gathered_multicast,
    const long long* __restrict__ flag_peers, int rank, int first_row, int rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1100
  cudaTriggerProgrammaticLaunchCompletion();
  rank_barrier<false>(flag_peers, rank, NO_DEADLINE);
  __syncthreads();
  const long long fragments = static_cast<long long>(rows) * ROW_FRAGMENTS;
  const long long first = static_cast<long long>(first_row) * ROW_FRAGMENTS;
  for (long long i = static_cast<long long>(blockIdx.x) * JUNCTION_THREADS + threadIdx.x;
       i < fragments; i += static_cast<long long>(gridDim.x) * JUNCTION_THREADS) {
    store_multicast(gathered_multicast + (first + i) * 16, owned[i]);
  }
  release_to_ranks(flag_peers, rank, NO_DEADLINE);
#endif
}

// Multicasts a row's slices of this thread into every rank's copy, its -0.0 halves cleared for the Lamport poll.
__device__ __forceinline__ void multicast_row(long long row_multicast, const int (&column)[SLICES],
                                              const Row& row, bool even_lane) {
#pragma unroll
  for (int si = 0; si < SLICES - 1; si++) {
    store_multicast(row_multicast + column[si] * 2,
                    clear_negative_zero(*reinterpret_cast<const uint4*>(&row.pair[si * 4])));
  }
  const uint4 tail = pair_tail(*reinterpret_cast<const uint2*>(&row.pair[12]));
  if (even_lane) store_multicast(row_multicast + column[SLICES - 1] * 2, clear_negative_zero(tail));
}

// The mailbox junction with row owners: only the owner of a consecutive share mixes its rows, and every rank collects them.
template <int R, int N, bool HAS_DELTA>
__global__ void __launch_bounds__(JUNCTION_THREADS) attn_res_junction_owned_kernel(
    const bf16_t* __restrict__ partial, bf16_t* recv, const long long* __restrict__ recv_peers,
    bf16_t* gather, long long gather_multicast, int rank, int T, int recv_rows,
    const bf16_t* __restrict__ block_res, bf16_t* __restrict__ layer_res,
    const bf16_t* __restrict__ res_w, const bf16_t* __restrict__ rms_w,
    bf16_t* __restrict__ output, int block_stride_m, int block_stride_r, float rms_eps,
    const bf16_t* __restrict__ output_norm_weight, float output_norm_eps, bf16_t* reduced,
    const long long* __restrict__ column_peers, bf16_t* column_rows, bf16_t* __restrict__ columns) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1100
  static_assert(N >= 1 && N <= 12);
  static_assert(R == 4 || R == 8);
  constexpr int THREADS = JUNCTION_THREADS;
  constexpr int NUM_GROUPS = (N + GROUP - 1) / GROUP;
  __shared__ Exchange exchange;
  extern __shared__ __align__(16) char staged[];
  auto slot = [&](int n) { return Slot<THREADS>{staged + n * Slot<THREADS>::BYTES}; };

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int comp_wid = tid >> 5;
  const int group = comp_wid >= 4 ? 1 : 0;
  const int thread_in_group = tid & (THREADS_PER_GROUP - 1);
  const bool even_lane = (lane & 1) == 0;
  int column[SLICES];
#pragma unroll
  for (int si = 0; si < SLICES; si++) {
    column[si] = slice_column(si, group, thread_in_group);
  }
  // Rank r owns its row_share of the rows, its residual rows at layer_res.
  const RowShare mine = row_share(T, R, rank);
  const int first_row = mine.first;
  const int owned = mine.count;

  float q[PAIRS * 2];
  {
    const Row rms = load_row(rms_w, column);
    const Row res = load_row(res_w, column);
#pragma unroll
    for (int p = 0; p < PAIRS; p++) {
      float2 product = float2_mul_ftz(widen(rms.pair[p]), widen(res.pair[p]));
      q[2 * p] = product.x;
      q[2 * p + 1] = product.y;
    }
  }
  const Row out_weight = load_row(output_norm_weight, column);
  float eps_cache;
  asm volatile("mov.b32 %0, %1;" : "=f"(eps_cache) : "f"(rms_eps));

  constexpr int STAGED = HAS_DELTA ? N : N - 1;
  auto arm = [&]() {
    if (tid == 0) {
#pragma unroll
      for (int g = 0; g < NUM_GROUPS; g++) {
        const int last = N - g * GROUP < GROUP ? N : (g + 1) * GROUP;
        const int rows = (last < STAGED ? last : STAGED) - g * GROUP;
        mbarrier_arm(&exchange.loaded[g], rows * Slot<THREADS>::BYTES);
      }
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
  };
  auto stage = [&](int local) {
    if (tid < 32) {
      const int token = first_row + local;
      for (int copy = lane; copy < 4 * STAGED; copy += 32) {
        const int n = copy >> 2;
        const int piece = copy & 3;
        const bf16_t* row = n < N - 1 ? block_res + static_cast<long long>(token) * block_stride_m +
                                            static_cast<long long>(n) * block_stride_r
                                      : layer_res + static_cast<long long>(local) * H;
        slot(n).stage(row, piece, slice_column(piece, 0, 0), &exchange.loaded[n / GROUP]);
      }
    }
  };

  arm();
  cudaGridDependencySynchronize();
  // Dependents launch only once every CTA here triggered, so all of this grid is resident first.
  cudaTriggerProgrammaticLaunchCompletion();
  if (static_cast<int>(blockIdx.x) < owned) stage(blockIdx.x);

  const int threads = gridDim.x * THREADS;
  const int thread = blockIdx.x * THREADS + tid;
  // Publish every partial fragment into its row owner's receive slot for this rank.
  const int fragments = T * ROW_FRAGMENTS;
  for (int base = thread; base < fragments; base += PUBLISH_DEPTH * threads) {
    uint4 value[PUBLISH_DEPTH];
#pragma unroll
    for (int k = 0; k < PUBLISH_DEPTH; k++) {
      const int i = base + k * threads;
      if (i < fragments) value[k] = reinterpret_cast<const uint4*>(partial)[i];
    }
#pragma unroll
    for (int k = 0; k < PUBLISH_DEPTH; k++) {
      const int i = base + k * threads;
      if (i < fragments) {
        const int token = i / ROW_FRAGMENTS;
        const int fragment = i - token * ROW_FRAGMENTS;
        const int owner = row_share_owner(token, T, R);
        const long long offset =
            static_cast<long long>(rank * recv_rows + token - row_share(T, R, owner).first) * H +
            fragment * 8;
        store_peer(recv_peers[owner] + offset * 2, clear_negative_zero(value[k]));
      }
    }
  }
  // Reduce every owned fragment in rank order into this rank's Lamport row of it.
  const long long slot_stride = static_cast<long long>(recv_rows) * H;
  for (int i = thread; i < owned * ROW_FRAGMENTS; i += threads) {
    const int local = i / ROW_FRAGMENTS;
    const int fragment = i - local * ROW_FRAGMENTS;
    bf16_t* mailbox = recv + static_cast<long long>(local) * H + fragment * 8;
    uint4 value[R];
    bool pending = true;
    while (pending) {
      pending = false;
#pragma unroll
      for (int r = 0; r < R; r++) {
        value[r] = load_volatile(mailbox + r * slot_stride);
        pending |= has_negative_zero(value[r]);
      }
    }
    float sum[8] = {};
#pragma unroll
    for (int r = 0; r < R; r++) {
      const uint32_t* words = reinterpret_cast<const uint32_t*>(&value[r]);
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const float2 x = widen(words[j]);
        sum[2 * j] = add_rn(sum[2 * j], x.x);
        sum[2 * j + 1] = add_rn(sum[2 * j + 1], x.y);
      }
    }
    uint4 total;
    uint32_t* words = reinterpret_cast<uint32_t*>(&total);
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const __nv_bfloat162 pair = __floats2bfloat162_rn(sum[2 * j], sum[2 * j + 1]);
      words[j] = clear_negative_zero(*reinterpret_cast<const uint32_t*>(&pair));
    }
    *reinterpret_cast<uint4*>(reduced + static_cast<long long>(local) * H + fragment * 8) = total;
#pragma unroll
    for (int r = 0; r < R; r++) {
      *reinterpret_cast<uint4*>(mailbox + r * slot_stride) =
          make_uint4(LAMPORT_EMPTY, LAMPORT_EMPTY, LAMPORT_EMPTY, LAMPORT_EMPTY);
    }
  }
  // The owner mixes and multicasts each of its rows.
  for (int local = blockIdx.x; local < owned; local += gridDim.x) {
    if (local != static_cast<int>(blockIdx.x)) {
      __syncthreads();
      arm();
      stage(local);
    }
    const Row update = poll_row(reduced + static_cast<long long>(local) * H, column);
    const Row result = mix_staged_row<N, HAS_DELTA>(exchange, staged, update,
                                                    layer_res + static_cast<long long>(local) * H,
                                                    column, q, out_weight, eps_cache, output_norm_eps);
    const long long row = first_row + local;
    if (column_peers != nullptr) {
      const Row residual = HAS_DELTA ? slot(N - 1).read(tid) : update;
#pragma unroll
      for (int si = 0; si < SLICES; si++) {
        const int block = column[si] / COLUMN_BLOCK;
        const long long address =
            column_peers[block] + (row * COLUMN_BLOCK + column[si] - block * COLUMN_BLOCK) * 2;
        if (si < SLICES - 1) {
          store_peer(address,
                     clear_negative_zero(*reinterpret_cast<const uint4*>(&residual.pair[si * 4])));
        } else {
          const uint2 tail = *reinterpret_cast<const uint2*>(&residual.pair[12]);
          asm volatile("st.global.v2.u32 [%0], {%1,%2};" ::"l"(address),
                       "r"(clear_negative_zero(tail.x)), "r"(clear_negative_zero(tail.y))
                       : "memory");
        }
      }
    }
    multicast_row(gather_multicast + row * H * 2, column, result, even_lane);
  }
  // Every rank collects every mixed row, and its column block of the residual.
  for (int token = blockIdx.x; token < T; token += gridDim.x) {
    if (column_peers != nullptr && tid < COLUMN_BLOCK / 8) {
      bf16_t* mailbox = column_rows + static_cast<long long>(token) * COLUMN_BLOCK + tid * 8;
      uint4 value = load_volatile(mailbox);
      while (has_negative_zero(value)) value = load_volatile(mailbox);
      *reinterpret_cast<uint4*>(mailbox) =
          make_uint4(LAMPORT_EMPTY, LAMPORT_EMPTY, LAMPORT_EMPTY, LAMPORT_EMPTY);
      *reinterpret_cast<uint4*>(columns + static_cast<long long>(token) * COLUMN_BLOCK + tid * 8) = value;
    }
    const Row mixed = poll_row(gather + static_cast<long long>(token) * H, column);
    store_row(output + static_cast<long long>(token) * H, column, mixed);
  }
#endif
}

// Every rank's consecutive owned rows of a T-row tensor, multicast by their owner and collected by every rank.
template <int R>
__global__ void __launch_bounds__(JUNCTION_THREADS) owned_rows_gather_kernel(
    const bf16_t* __restrict__ owned_rows, bf16_t* gather, long long gather_multicast, int rank,
    int T, bf16_t* __restrict__ output) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1100
  const int tid = threadIdx.x;
  const int comp_wid = tid >> 5;
  const int group = comp_wid >= 4 ? 1 : 0;
  const int thread_in_group = tid & (THREADS_PER_GROUP - 1);
  const bool even_lane = (tid & 1) == 0;
  int column[SLICES];
#pragma unroll
  for (int si = 0; si < SLICES; si++) {
    column[si] = slice_column(si, group, thread_in_group);
  }
  const RowShare mine = row_share(T, R, rank);
  const int first_row = mine.first;
  const int owned = mine.count;
  cudaGridDependencySynchronize();
  cudaTriggerProgrammaticLaunchCompletion();
  for (int local = blockIdx.x; local < owned; local += gridDim.x) {
    const Row row = load_row(owned_rows + static_cast<long long>(local) * H, column);
    multicast_row(gather_multicast + static_cast<long long>(first_row + local) * H * 2, column, row,
                  even_lane);
  }
  for (int token = blockIdx.x; token < T; token += gridDim.x) {
    const Row row = poll_row(gather + static_cast<long long>(token) * H, column);
    store_row(output + static_cast<long long>(token) * H, column, row);
  }
#endif
}

// The owner's residual rows prefix + projected + shared (FP32 left to right, rounded once, as add3), mixed and multicast; every rank collects every mixed row.
template <int R, int N>
__global__ void __launch_bounds__(JUNCTION_THREADS) attn_res_owned_mix_kernel(
    const bf16_t* prefix, const bf16_t* __restrict__ projected,
    const bf16_t* __restrict__ shared, bf16_t* gather, long long gather_multicast, int rank, int T,
    const bf16_t* __restrict__ block_res, bf16_t* layer_res, const bf16_t* __restrict__ res_w,
    const bf16_t* __restrict__ rms_w, bf16_t* __restrict__ output, int block_stride_m,
    int block_stride_r, float rms_eps, const bf16_t* __restrict__ output_norm_weight,
    float output_norm_eps) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1100
  static_assert(N >= 1 && N <= 12);
  static_assert(R == 4 || R == 8);
  constexpr int THREADS = JUNCTION_THREADS;
  constexpr int NUM_GROUPS = (N + GROUP - 1) / GROUP;
  // The residual is the sum this kernel forms, so only the snapshots are staged.
  constexpr int STAGED = N - 1;
  __shared__ Exchange exchange;
  extern __shared__ __align__(16) char staged[];
  auto slot = [&](int n) { return Slot<THREADS>{staged + n * Slot<THREADS>::BYTES}; };

  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int comp_wid = tid >> 5;
  const int group = comp_wid >= 4 ? 1 : 0;
  const int thread_in_group = tid & (THREADS_PER_GROUP - 1);
  const bool even_lane = (lane & 1) == 0;
  int column[SLICES];
#pragma unroll
  for (int si = 0; si < SLICES; si++) {
    column[si] = slice_column(si, group, thread_in_group);
  }
  const RowShare mine = row_share(T, R, rank);

  float q[PAIRS * 2];
  {
    const Row rms = load_row(rms_w, column);
    const Row res = load_row(res_w, column);
#pragma unroll
    for (int p = 0; p < PAIRS; p++) {
      float2 product = float2_mul_ftz(widen(rms.pair[p]), widen(res.pair[p]));
      q[2 * p] = product.x;
      q[2 * p + 1] = product.y;
    }
  }
  const Row out_weight = load_row(output_norm_weight, column);
  float eps_cache;
  asm volatile("mov.b32 %0, %1;" : "=f"(eps_cache) : "f"(rms_eps));

  auto arm = [&]() {
    if (tid == 0) {
#pragma unroll
      for (int g = 0; g < NUM_GROUPS; g++) {
        const int last = N - g * GROUP < GROUP ? N : (g + 1) * GROUP;
        const int rows = (last < STAGED ? last : STAGED) - g * GROUP;
        mbarrier_arm(&exchange.loaded[g], rows * Slot<THREADS>::BYTES);
      }
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
  };
  auto stage = [&](int local) {
    if (tid < 32) {
      const long long token = mine.first + local;
      for (int copy = lane; copy < 4 * STAGED; copy += 32) {
        const int n = copy >> 2;
        const int piece = copy & 3;
        const bf16_t* row = block_res + token * block_stride_m + static_cast<long long>(n) * block_stride_r;
        slot(n).stage(row, piece, slice_column(piece, 0, 0), &exchange.loaded[n / GROUP]);
      }
    }
  };

  arm();
  cudaGridDependencySynchronize();
  // Dependents launch only once every CTA here triggered, so all of this grid is resident first.
  cudaTriggerProgrammaticLaunchCompletion();
  if (static_cast<int>(blockIdx.x) < mine.count) stage(blockIdx.x);

  for (int local = blockIdx.x; local < mine.count; local += gridDim.x) {
    if (local != static_cast<int>(blockIdx.x)) {
      __syncthreads();
      arm();
      stage(local);
    }
    const long long offset = static_cast<long long>(local) * H;
    const Row a = load_row(prefix + offset, column);
    const Row b = load_row(projected + offset, column);
    const Row c = load_row(shared + offset, column);
    Row residual;
#pragma unroll
    for (int p = 0; p < PAIRS; p++) {
      const float2 x = widen(a.pair[p]);
      const float2 y = widen(b.pair[p]);
      const float2 z = widen(c.pair[p]);
      residual.pair[p] = __floats2bfloat162_rn(add_rn(add_rn(x.x, y.x), z.x), add_rn(add_rn(x.y, y.y), z.y));
    }
    const Row result = mix_staged_row<N, false>(exchange, staged, residual, layer_res + offset, column,
                                                q, out_weight, eps_cache, output_norm_eps);
    const long long row = mine.first + local;
    multicast_row(gather_multicast + row * H * 2, column, result, even_lane);
  }
  for (int token = blockIdx.x; token < T; token += gridDim.x) {
    const Row mixed = poll_row(gather + static_cast<long long>(token) * H, column);
    store_row(output + static_cast<long long>(token) * H, column, mixed);
  }
#endif
}

template <int R, int N, bool HAS_DELTA>
struct OwnedJunction {
  static constexpr int SMEM_BYTES = N * Slot<JUNCTION_THREADS>::BYTES;

  static auto kernel() { return attn_res_junction_owned_kernel<R, N, HAS_DELTA>; }

  // CTAs device ``dev`` keeps resident at once, cached per device.
  static cudaError_t resident_ctas(int dev, int* ctas) {
    static int cached[64] = {};
    if (dev >= 0 && dev < 64 && cached[dev] > 0) {
      *ctas = cached[dev];
      return cudaSuccess;
    }
    DeviceScope scope(dev);
    cudaError_t status = scope.status();
    if (status == cudaSuccess) {
      status = cudaFuncSetAttribute(kernel(), cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    SMEM_BYTES);
    }
    int blocks = 0;
    int num_sm = 0;
    if (status == cudaSuccess) {
      status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel(), JUNCTION_THREADS,
                                                             SMEM_BYTES);
    }
    if (status == cudaSuccess) {
      status = cudaDeviceGetAttribute(&num_sm, cudaDevAttrMultiProcessorCount, dev);
    }
    if (status != cudaSuccess) {
      return status;
    }
    *ctas = blocks * num_sm;
    if (dev >= 0 && dev < 64) {
      cached[dev] = *ctas;
    }
    return cudaSuccess;
  }

  // Launches on the current device ``dev``: one CTA per row collected, at most a resident grid.
  static cudaError_t launch(const JunctionArgs& a, bf16_t* reduced, const long long* column_peers,
                            bf16_t* column_rows, bf16_t* columns, int dev, cudaStream_t stream,
                            bool enable_pdl) {
    int ctas = 0;
    cudaError_t status = resident_ctas(dev, &ctas);
    if (status != cudaSuccess) {
      return status;
    }
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(a.T < ctas ? a.T : ctas, 1, 1);
    config.blockDim = dim3(JUNCTION_THREADS, 1, 1);
    config.dynamicSmemBytes = SMEM_BYTES;
    config.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attrs;
    config.numAttrs = enable_pdl ? 1 : 0;
    return cudaLaunchKernelEx(&config, kernel(), a.partial, a.recv, a.recv_peers, a.gather,
                              a.gather_multicast, a.rank, a.T, a.recv_rows, a.block_residual,
                              a.layer_residual, a.res_weight, a.rms_weight, a.output,
                              a.block_stride_m, a.block_stride_r, a.rms_eps,
                              a.output_norm_weight, a.rms_eps, reduced, column_peers, column_rows,
                              columns);
  }
};

template <int N, bool HAS_DELTA>
using OwnedJunction4 = OwnedJunction<4, N, HAS_DELTA>;
template <int N, bool HAS_DELTA>
using OwnedJunction8 = OwnedJunction<8, N, HAS_DELTA>;

template <int R, int N>
struct OwnedMix {
  static constexpr int SMEM_BYTES = N * Slot<JUNCTION_THREADS>::BYTES;

  static auto kernel() { return attn_res_owned_mix_kernel<R, N>; }

  // CTAs device ``dev`` keeps resident at once, cached per device.
  static cudaError_t resident_ctas(int dev, int* ctas) {
    static int cached[64] = {};
    if (dev >= 0 && dev < 64 && cached[dev] > 0) {
      *ctas = cached[dev];
      return cudaSuccess;
    }
    DeviceScope scope(dev);
    cudaError_t status = scope.status();
    if (status == cudaSuccess) {
      status = cudaFuncSetAttribute(kernel(), cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    SMEM_BYTES);
    }
    int blocks = 0;
    int num_sm = 0;
    if (status == cudaSuccess) {
      status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel(), JUNCTION_THREADS,
                                                             SMEM_BYTES);
    }
    if (status == cudaSuccess) {
      status = cudaDeviceGetAttribute(&num_sm, cudaDevAttrMultiProcessorCount, dev);
    }
    if (status != cudaSuccess) {
      return status;
    }
    *ctas = blocks * num_sm;
    if (dev >= 0 && dev < 64) {
      cached[dev] = *ctas;
    }
    return cudaSuccess;
  }

  // Launches on the current device ``dev``: one CTA per row collected, at most a resident grid.
  static cudaError_t launch(const OwnedMixArgs& a, int dev, cudaStream_t stream, bool enable_pdl) {
    int ctas = 0;
    cudaError_t status = resident_ctas(dev, &ctas);
    if (status != cudaSuccess) {
      return status;
    }
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(a.T < ctas ? a.T : ctas, 1, 1);
    config.blockDim = dim3(JUNCTION_THREADS, 1, 1);
    config.dynamicSmemBytes = SMEM_BYTES;
    config.stream = stream;
    cudaLaunchAttribute attrs[1];
    attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attrs[0].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attrs;
    config.numAttrs = enable_pdl ? 1 : 0;
    return cudaLaunchKernelEx(&config, kernel(), a.prefix, a.projected, a.shared, a.gather,
                              a.gather_multicast, a.rank, a.T, a.block_residual,
                              a.layer_residual, a.res_weight, a.rms_weight, a.output,
                              a.block_stride_m, a.block_stride_r, a.rms_eps,
                              a.output_norm_weight, a.rms_eps);
  }
};

// Calls ``fn(std::integral_constant<int, N>{})`` for the runtime source count.
template <typename Fn>
static void with_sources(int N, Fn&& fn) {
  switch (N) {
    case 1: fn(std::integral_constant<int, 1>{}); break;
    case 2: fn(std::integral_constant<int, 2>{}); break;
    case 3: fn(std::integral_constant<int, 3>{}); break;
    case 4: fn(std::integral_constant<int, 4>{}); break;
    case 5: fn(std::integral_constant<int, 5>{}); break;
    case 6: fn(std::integral_constant<int, 6>{}); break;
    case 7: fn(std::integral_constant<int, 7>{}); break;
    case 8: fn(std::integral_constant<int, 8>{}); break;
    case 9: fn(std::integral_constant<int, 9>{}); break;
    case 10: fn(std::integral_constant<int, 10>{}); break;
    case 11: fn(std::integral_constant<int, 11>{}); break;
    case 12: fn(std::integral_constant<int, 12>{}); break;
  }
}

template <int N, bool HAS_DELTA>
struct RowsJunction {
  static constexpr int SMEM_BYTES = N * Slot<JUNCTION_THREADS>::BYTES;

  static auto kernel() { return attn_res_rows_junction_kernel<N, HAS_DELTA>; }

  // Launches ``a.ctas`` CTAs on the current device ``dev``, after all earlier work on ``stream``.
  static cudaError_t launch(const RowsJunctionArgs& a, int dev, cudaStream_t stream) {
    static bool allowed[64] = {};
    if (!(dev >= 0 && dev < 64 && allowed[dev])) {
      const cudaError_t status =
          cudaFuncSetAttribute(kernel(), cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
      if (status != cudaSuccess) {
        return status;
      }
      if (dev >= 0 && dev < 64) allowed[dev] = true;
    }
    cudaLaunchConfig_t config{};
    config.gridDim = dim3(a.ctas, 1, 1);
    config.blockDim = dim3(JUNCTION_THREADS, 1, 1);
    config.dynamicSmemBytes = SMEM_BYTES;
    config.stream = stream;
    cudaLaunchAttribute pair;
    if (a.ready != nullptr) {
      // Waiting for windows, it takes whole TPCs, so the window GEMMs' CTA pairs keep the TPCs it leaves free.
      pair.id = cudaLaunchAttributeClusterDimension;
      pair.val.clusterDim.x = 2;
      pair.val.clusterDim.y = 1;
      pair.val.clusterDim.z = 1;
      config.attrs = &pair;
      config.numAttrs = 1;
    }
    return cudaLaunchKernelEx(&config, kernel(), a.partial_multicast, a.hidden_multicast,
                              a.flag_peers, a.column_peers, a.rank, a.first_row, a.rows,
                              a.block_residual, a.layer_residual, a.res_weight, a.rms_weight,
                              a.block_stride_m, a.block_stride_r, a.rms_eps,
                              a.output_norm_weight, a.rms_eps, a.ready, a.round,
                              a.window_rows, a.windows, a.timeout_ns);
  }
};

}  // namespace attn_res_token

cudaError_t attn_res_fwd_token_resident_rows(int N, int cluster, bool has_delta,
                                             bool has_output_norm, int dev, int num_sm,
                                             int* rows) {
  cudaError_t status = cudaErrorInvalidValue;
  attn_res_token::with_variant(N, cluster, has_delta, has_output_norm, [&](auto variant) {
    status = decltype(variant)::resident_rows(dev, num_sm, rows);
  });
  return status;
}

cudaError_t run_attn_res_fwd_token(const bf16_t* block_residual, bf16_t* layer_residual,
                                   const bf16_t* delta, const bf16_t* res_weight,
                                   const bf16_t* rms_weight,
                                   const bf16_t* output_norm_weight, bf16_t* output,
                                   int N, int T, int block_stride_m, int block_stride_r,
                                   float rms_eps, int cluster, int dev,
                                   cudaStream_t stream, bool enable_pdl) {
  cudaError_t status = cudaErrorInvalidValue;
  attn_res_token::with_variant(
      N, cluster, delta != nullptr, output_norm_weight != nullptr, [&](auto variant) {
        status = decltype(variant)::launch(block_residual, layer_residual, delta,
                                           res_weight, rms_weight, output_norm_weight,
                                           output, T, block_stride_m, block_stride_r,
                                           rms_eps, dev, stream, enable_pdl);
      });
  return status;
}

cudaError_t run_attn_res_junction(const JunctionArgs& args, int ranks, int N, bool has_delta,
                                  int dev, cudaStream_t stream, bool enable_pdl) {
  cudaError_t status = cudaErrorInvalidValue;
  auto launch = [&](auto variant) { status = decltype(variant)::launch(args, dev, stream, enable_pdl); };
  if (ranks == 4) {
    attn_res_token::with_junction<attn_res_token::Junction4>(N, has_delta, launch);
  } else if (ranks == 8) {
    attn_res_token::with_junction<attn_res_token::Junction8>(N, has_delta, launch);
  }
  return status;
}

cudaError_t run_attn_res_junction_owned(const JunctionArgs& args, int ranks, bf16_t* reduced,
                                        const long long* column_peers, bf16_t* column_rows,
                                        bf16_t* columns, int N, bool has_delta, int dev,
                                        cudaStream_t stream, bool enable_pdl) {
  cudaError_t status = cudaErrorInvalidValue;
  auto launch = [&](auto variant) {
    status = decltype(variant)::launch(args, reduced, column_peers, column_rows, columns, dev,
                                       stream, enable_pdl);
  };
  if (ranks == 4) {
    attn_res_token::with_junction<attn_res_token::OwnedJunction4>(N, has_delta, launch);
  } else if (ranks == 8) {
    attn_res_token::with_junction<attn_res_token::OwnedJunction8>(N, has_delta, launch);
  }
  return status;
}

cudaError_t run_attn_res_owned_mix(const OwnedMixArgs& args, int ranks, int N, int dev,
                                   cudaStream_t stream, bool enable_pdl) {
  cudaError_t status = cudaErrorInvalidValue;
  attn_res_token::with_sources(N, [&](auto nsrc) {
    constexpr int n = decltype(nsrc)::value;
    if (ranks == 4) {
      status = attn_res_token::OwnedMix<4, n>::launch(args, dev, stream, enable_pdl);
    } else if (ranks == 8) {
      status = attn_res_token::OwnedMix<8, n>::launch(args, dev, stream, enable_pdl);
    }
  });
  return status;
}

cudaError_t run_owned_rows_gather(const bf16_t* owned, bf16_t* gather, long long gather_multicast,
                                  int rank, int ranks, int T, bf16_t* output, int dev,
                                  cudaStream_t stream, bool enable_pdl) {
  if (ranks != 4 && ranks != 8) {
    return cudaErrorInvalidValue;
  }
  int ctas = 0;
  const cudaError_t status = attn_res_token::OwnedJunction<8, 1, true>::resident_ctas(dev, &ctas);
  if (status != cudaSuccess) {
    return status;
  }
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(T < ctas ? T : ctas, 1, 1);
  config.blockDim = dim3(attn_res_token::JUNCTION_THREADS, 1, 1);
  config.stream = stream;
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = 1;
  config.attrs = attrs;
  config.numAttrs = enable_pdl ? 1 : 0;
  return cudaLaunchKernelEx(&config,
                            ranks == 4 ? attn_res_token::owned_rows_gather_kernel<4>
                                       : attn_res_token::owned_rows_gather_kernel<8>,
                            owned, gather, gather_multicast, rank, T, output);
}

cudaError_t run_attn_res_rows_junction(const RowsJunctionArgs& args, int N, bool has_delta,
                                       int dev, cudaStream_t stream) {
  cudaError_t status = cudaErrorInvalidValue;
  attn_res_token::with_junction<attn_res_token::RowsJunction>(N, has_delta, [&](auto variant) {
    status = decltype(variant)::launch(args, dev, stream);
  });
  return status;
}

cudaError_t run_rows_windows_open(unsigned long long* round, cudaStream_t stream) {
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(1, 1, 1);
  config.blockDim = dim3(1, 1, 1);
  config.stream = stream;
  return cudaLaunchKernelEx(&config, attn_res_token::rows_windows_open_kernel, round);
}

cudaError_t run_rows_window_ready(const long long* ready_peers, const unsigned long long* round, int rank,
                                  int window, cudaStream_t stream) {
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(1, 1, 1);
  config.blockDim = dim3(32, 1, 1);
  config.stream = stream;
  return cudaLaunchKernelEx(&config, attn_res_token::rows_window_ready_kernel, ready_peers,
                            round, rank, window);
}

cudaError_t load_rows_junction_kernels() {
  cudaFuncAttributes attributes;
  cudaError_t status = cudaSuccess;
  for (int n = 1; n <= 12 && status == cudaSuccess; n++) {
    for (bool has_delta : {false, true}) {
      attn_res_token::with_junction<attn_res_token::RowsJunction>(n, has_delta, [&](auto variant) {
        if (status == cudaSuccess) {
          status = cudaFuncGetAttributes(&attributes, decltype(variant)::kernel());
        }
      });
    }
  }
  if (status == cudaSuccess) {
    status = cudaFuncGetAttributes(&attributes, attn_res_token::rows_window_ready_kernel);
  }
  if (status == cudaSuccess) {
    status = cudaFuncGetAttributes(&attributes, attn_res_token::rows_windows_open_kernel);
  }
  return status;
}

cudaError_t run_rows_gather(const bf16_t* owned, long long gathered_multicast,
                            const long long* flag_peers, int rank, int first_row, int rows,
                            int ctas, cudaStream_t stream) {
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(ctas, 1, 1);
  config.blockDim = dim3(attn_res_token::JUNCTION_THREADS, 1, 1);
  config.stream = stream;
  return cudaLaunchKernelEx(&config, attn_res_token::rows_gather_kernel,
                            reinterpret_cast<const uint4*>(owned), gathered_multicast, flag_peers,
                            rank, first_row, rows);
}
