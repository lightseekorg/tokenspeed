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
