// Copyright (c) 2026 LightSeek Foundation
// Copyright (c) 2025 DeepSeek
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

#pragma once
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>

#include <cute/arch/copy_sm100.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cute/arch/mma_sm100_umma.hpp>
#include <cute/atom/mma_traits_sm100.hpp>

namespace throwaway {
using desc = cute::TmaDescriptor;
using bf = nv_bfloat16;
using bf2 = nv_bfloat162;
using Barrier = cutlass::arch::ClusterTransactionBarrier;
using namespace cute::UMMA;
using u32 = unsigned;
constexpr auto hint = uint64_t(cute::TMA::CacheHintSm100::EVICT_NORMAL);
// K pages stream once. Retain the logits for the immediately following filter.
constexpr auto key_hint = uint64_t(cute::TMA::CacheHintSm100::EVICT_FIRST);
constexpr int Steps = 10;
struct alignas(512) Storage {
  unsigned char q[2][192 * 64];
  unsigned char k[Steps][256 * 64];
  u32 sq[2][256], sk[Steps][256];
  bf2 weight[2][6][16];
  Barrier kscale[Steps], kready[Steps], kempty[Steps];
  Barrier qempty[2], qscale[2], qready[2], full[2], empty[2];
  u32 base;
};
__device__ __forceinline__ uint64_t* bar(Barrier& b) { return reinterpret_cast<uint64_t*>(&b); }
__device__ __forceinline__ void after_sync() { asm volatile("tcgen05.fence::after_thread_sync;"); }
__device__ __forceinline__ void before_sync() {
  asm volatile("tcgen05.fence::before_thread_sync;");
}
__device__ __forceinline__ void signal(Barrier& b) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" ::"r"(
                   cute::cast_smem_ptr_to_uint(&b))
               : "memory");
}
__device__ __forceinline__ SmemDescriptor descriptor(const void* ptr, bool scale) {
  SmemDescriptor d{};
  d.version_ = 1;
  d.layout_type_ = static_cast<uint8_t>(scale ? LayoutType::SWIZZLE_NONE : LayoutType::SWIZZLE_64B);
  d.stride_byte_offset_ = scale ? 8 : 32;
  d.start_address_ = cute::cast_smem_ptr_to_uint(ptr) >> 4;
  return d;
}
template <bool Pad>
__device__ __forceinline__ void scales(u32* src, u32 dst) {
  u32 lane = threadIdx.x & 31;
#pragma unroll
  for (int half = 0; half < 2; half++) {
    u32* p = src + half * 128;
    uint4 v = make_uint4(p[lane], p[lane + 32], Pad && half ? 0 : p[lane + 64],
                         Pad && half ? 0 : p[lane + 96]);
    __syncwarp();
    reinterpret_cast<uint4*>(p)[lane] = v;
  }
  cutlass::arch::fence_view_async_shared();
  __syncwarp();
  if (cute::elect_one_sync()) {
#pragma unroll
    for (int half = 0; half < 2; half++)
      cute::SM100_UTCCP_4x32dp128bit_1cta::copy(descriptor(src + half * 128, true), dst + half * 4);
    before_sync();
  }
  __syncwarp();
}
__device__ __forceinline__ void multiply(const void* k, const void* q, int dst, int ska, int sqb) {
  auto a = descriptor(k, false), b = descriptor(q, false);
  auto op = cute::UMMA::make_instr_desc_block_scaled<cutlass::float_e2m1_t, cutlass::float_e2m1_t,
                                                     float, cutlass::float_ue8m0_t, 128, 192,
                                                     Major::K, Major::K>();
#pragma unroll
  for (int j = 0; j < 2; j++) {
    op.a_sf_id_ = 2 * j;
    op.b_sf_id_ = 2 * j;
    asm volatile(
        "{ .reg .pred keep; setp.ne.b32 keep, %4, 0; "
        "tcgen05.mma.cta_group::1.kind::mxf4.block_scale.block32 [%0], %1, %2, %3, [%5], [%6], "
        "keep; }" ::"r"(dst),
        "l"(uint64_t(a)), "l"(uint64_t(b)), "r"(u32(op)), "r"(j), "r"(ska), "r"(sqb));
    a.lo += 2;
    b.lo += 2;
  }
}
__device__ __forceinline__ bf2 relu(float x, float y) {
  u32 val;
  asm volatile("cvt.rn.relu.bf16x2.f32 %0, %1, %2;" : "=r"(val) : "f"(y), "f"(x));
  return *reinterpret_cast<bf2*>(&val);
}
__device__ __forceinline__ bf2 reduce(float* v, const bf2* w) {
  // Match the BF16 indexer's two interleaved FMA chains before folding lanes.
  bf2 a = __float2bfloat162_rn(0.f), b = a;
#pragma unroll
  for (int i = 0; i < 32; i += 4) {
    a = __hfma2(relu(v[i], v[i + 1]), w[i / 2], a);
    b = __hfma2(relu(v[i + 2], v[i + 3]), w[i / 2 + 1], b);
  }
  a = __hadd2_rn(a, b);
  return __hadd2_rn(__low2bfloat162(a), __high2bfloat162(a));
}
struct Span {
  int request, first, count, length;
};
__global__ __launch_bounds__(512, 1) void score(
    const int* table, const int* lengths, int stride, int n, const int2* schedule, bf* logits,
    const __grid_constant__ desc q, const __grid_constant__ desc sq, const __grid_constant__ desc k,
    const __grid_constant__ desc sk, const __grid_constant__ desc w) {
  extern __shared__ __align__(512) unsigned char buf[];
  Storage& sm = *reinterpret_cast<Storage*>(buf);
  int warp = cutlass::canonical_warp_idx_sync(), lane = threadIdx.x & 31;
  // Three consumer warpgroups each reduce two verify tokens. The final
  // warpgroup streams the pages, transposes scales and issues the MMA.
  if (warp == 12) {
    cute::prefetch_tma_descriptor(&q);
    cute::prefetch_tma_descriptor(&sq);
    cute::prefetch_tma_descriptor(&k);
    cute::prefetch_tma_descriptor(&sk);
    cute::prefetch_tma_descriptor(&w);
  }
  if (warp == 13 && cute::elect_one_sync()) {
#pragma unroll
    for (int j = 0; j < Steps; j++) {
      sm.kready[j].init(2);
      sm.kscale[j].init(1);
      sm.kempty[j].init(1);
    }
#pragma unroll
    for (int j = 0; j < 2; j++) {
      sm.qready[j].init(2);
      // Reuse Q after the MMA and all weight readers finish.
      sm.qempty[j].init(1 + 384);
      sm.qscale[j].init(1);
      sm.full[j].init(1);
      sm.empty[j].init(384);
    }
    cutlass::arch::fence_barrier_init();
  }
  if (warp == 14) cute::TMEM::Allocator1Sm().allocate(512, &sm.base);
  cudaGridDependencySynchronize();
  int2 begin = schedule[blockIdx.x], end = schedule[blockIdx.x + 1];
  int count = end.x - begin.x + (end.y != 0);
  __syncthreads();
  auto span = [&](int task) {
    int r = begin.x + task;
    int len = min(max(lengths[r], 0), n);
    int lo = task ? 0 : begin.y;
    int hi = r == end.x ? end.y : (len + 255) >> 8;
    return Span{r, lo, hi - lo, len};
  };
  int stage = 0, phase = 0, turn = 0;
  auto advance = [&]() {
    if (++stage == Steps) {
      stage = 0;
      phase ^= 1;
    }
  };
  if (warp >= 12) {
    cutlass::arch::warpgroup_reg_dealloc<56>();
    if (warp == 12 || warp == 13) {
      for (int task = 0; task < count; task++) {
        int j = task & 1;
        auto tile = span(task);
        if (warp == 12 && cute::elect_one_sync()) {
          if (task >= 2) sm.qempty[j].wait(((task >> 1) & 1) ^ 1);
          cute::SM90_TMA_LOAD_2D::copy(&sq, bar(sm.qscale[j]), hint, sm.sq[j], 0, tile.request * 6);
          sm.qscale[j].arrive_and_expect_tx(192 * 4);
          cute::SM90_TMA_LOAD_2D::copy(&q, bar(sm.qready[j]), hint, sm.q[j], 0, tile.request * 192);
          cute::SM90_TMA_LOAD_2D::copy(&w, bar(sm.qready[j]), hint, sm.weight[j], 0,
                                       tile.request * 6);
          sm.qready[j].arrive_and_expect_tx(192 * 66);
        }
        int held = 0;
        for (int t = 0; t < tile.count; t++) {
          if ((t & 7) == 0) {
            int col = (tile.first + t) * 4 + lane;
            held = col < (tile.length + 63) / 64 ? table[(size_t)tile.request * stride + col] : 0;
          }
          int ids[4];
#pragma unroll
          for (int h = 0; h < 4; h++) ids[h] = __shfl_sync(~0u, held, (t & 7) * 4 + h);
          if (cute::elect_one_sync()) {
            sm.kempty[stage].wait(phase ^ 1);
            if (warp == 12) {
              asm volatile(
                  "cp.async.bulk.tensor.2d.shared::cta.global.tile::gather4.mbarrier::complete_tx::"
                  "bytes.cta_group::1.L2::cache_hint [%0], [%1, {%2, %3, %4, %5, %6}], [%7], %8;" ::
                      "r"(cute::cast_smem_ptr_to_uint(sm.sk[stage])),
                  "l"(&sk), "r"(0), "r"(ids[0]), "r"(ids[1]), "r"(ids[2]), "r"(ids[3]),
                  "r"(cute::cast_smem_ptr_to_uint(&sm.kscale[stage])), "l"(key_hint)
                  : "memory");
              sm.kscale[stage].arrive_and_expect_tx(1024);
              cute::SM90_TMA_LOAD_3D::copy(&k, bar(sm.kready[stage]), key_hint, sm.k[stage], 0, 0,
                                           ids[0]);
            } else {
              sm.kready[stage].arrive_and_expect_tx(16384);
#pragma unroll
              for (int h = 1; h < 4; h++)
                cute::SM90_TMA_LOAD_3D::copy(&k, bar(sm.kready[stage]), key_hint,
                                             sm.k[stage] + h * 4096, 0, 0, ids[h]);
            }
          }
          __syncwarp();
          advance();
        }
      }
    } else if (warp == 14) {
      for (int task = 0; task < count; task++) {
        int j = task & 1;
        auto tile = span(task);
        sm.qscale[j].wait((task >> 1) & 1);
        after_sync();
        scales<true>(sm.sq[j], 384 + j * 8);
        if (cute::elect_one_sync()) sm.qready[j].arrive();
        for (int t = 0; t < tile.count; t++) {
          sm.kscale[stage].wait(phase);
          after_sync();
          scales<false>(sm.sk[stage], 400 + stage * 8);
          if (cute::elect_one_sync()) sm.kready[stage].arrive();
          advance();
        }
      }
    } else if (cute::elect_one_sync()) {
      for (int task = 0; task < count; task++) {
        int j = task & 1;
        auto tile = span(task);
        sm.qready[j].wait((task >> 1) & 1);
        for (int t = 0; t < tile.count; t++) {
          sm.kready[stage].wait(phase);
#pragma unroll
          for (int h = 0; h < 2; h++) {
            sm.empty[h].wait(turn ^ 1);
            after_sync();
            multiply(sm.k[stage] + h * 8192, sm.q[j], 192 * h, 400 + 8 * stage + 4 * h,
                     384 + 8 * j);
            signal(sm.full[h]);
          }
          signal(sm.kempty[stage]);
          turn ^= 1;
          advance();
        }
        if (task + 2 < count) signal(sm.qempty[j]);
      }
    }
  } else {
    cutlass::arch::warpgroup_reg_alloc<152>();
    int token = 2 * (warp / 4);
    for (int task = 0; task < count; task++) {
      int j = task & 1;
      auto tile = span(task);
      sm.qready[j].wait((task >> 1) & 1);
      bf2 weights[32];
#pragma unroll
      for (int i = 0; i < 32; i++) {
        u32 a;
        asm volatile("ld.shared.b32 %0,[%1];"
                     : "=r"(a)
                     : "r"(cute::cast_smem_ptr_to_uint(&sm.weight[j][token + i / 16][i % 16])));
        weights[i] = *reinterpret_cast<bf2*>(&a);
      }
      if (task + 2 < count) sm.qempty[j].arrive();
#pragma unroll 2
      for (int t = 0; t < tile.count * 2; t++) {
        int h = t & 1;
        sm.full[h].wait(turn);
        after_sync();
        u32 vals[64];
        [&]<size_t... I>(cute::index_sequence<I...>) {
          cute::SM100_TMEM_LOAD_32dp32b64x::copy(192 * h + token * 32, vals[I]...);
        }(cute::make_index_sequence<64>{});
        cutlass::arch::fence_view_async_tmem_load();
        before_sync();
        sm.empty[h].arrive();
        turn ^= h;
        auto col = tile.first * 256 + t * 128 + (threadIdx.x & 127);
#pragma unroll
        for (int i = 0; i < 2; i++) {
          auto v = reduce((float*)vals + i * 32, weights + i * 16);
          int row = tile.request * 6 + token + i;
          if (int(col) + 5 - token - i < tile.length)
            asm volatile("st.global.b16 [%0], %1;" ::"l"(logits + (size_t)row * n + col),
                         "r"(*reinterpret_cast<u32*>(&v))
                         : "memory");
        }
      }
    }
    cutlass::arch::NamedBarrier(384, 0).sync();
    if (!warp) cute::TMEM::Allocator1Sm().free(0, 512);
  }
}

}  // namespace throwaway
