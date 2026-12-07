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

#pragma once
#include <hggc_runtime.h>

#include <cstdint>

namespace qsa_score {
// Address both layouts in 16-bit words. Each TC02 fragment covers 16 BF16
// or 32 E4M3 channels; the AIU copy and ldmatrix consume the same 128-byte swizzle.
#ifdef QSA_INDEX_FP8
constexpr int kPacked = 2;
#define QSA_TC02_MMA "ppu.tc02.mma.sync.aligned.m16n16k32.row.col.f32.e4m3.e4m3.f32 "
#else
constexpr int kPacked = 1;
#define QSA_TC02_MMA "ppu.tc02.mma.sync.aligned.m16n16k16.row.col.f32.bf16.bf16.f32 "
#endif
constexpr int kWords = 128 / kPacked, kSteps = kWords / 16;

struct Inputs {
  const uint16_t *q, *key;
  const int32_t *pages, *requests, *lengths;
  int rows, columns, page_size, page_shift;
  int64_t query_row_stride, query_head_stride, key_slot_stride,
      table_row_stride, owner_stride, frontier_stride, key_slots;
};

template <int R>
__host__ __device__ int query_group_count(int rows, int width) {
  return width ? (rows / width + (rows % width != 0)) * (width / R + (width % R != 0))
               : rows;
}

// Like the CuTe DSL scorer, ragged groups start at a tile boundary or an
// ownership change. Inactive groups return before setting up the score pipeline.
template <int R>
__device__ __forceinline__ int query_group_start(Inputs& d, int width, int group) {
  if (width) {
    int groups = width / R + (width % R != 0), run = group / groups;
    int first = run * width;
    d.rows = first + min(width, d.rows - first);
    return first + (group % groups) * R;
  }
  int first = group;
  if (first >= d.rows) return d.rows;
  int owner = d.requests[int64_t(first) * d.owner_stride];
  if (first % R && d.requests[int64_t(first - 1) * d.owner_stride] == owner) return d.rows;
  int end = first + min(R - first % R, d.rows - first);
  int last = first + 1;
  while (last < end && d.requests[int64_t(last) * d.owner_stride] == owner) ++last;
  d.rows = last;
  return first;
}

// Each transfer starts on a 16- or 32-slot boundary. A multiple-of-32 page keeps
// the tile on one physical page even when the page size has no bit-shift encoding.
template <bool WholePowerOfTwo = false>
__device__ __forceinline__ int64_t physical_slot(const Inputs& d, int request, int column) {
  int logical_page, offset;
  if (WholePowerOfTwo || d.page_shift >= 0) {
    logical_page = column >> d.page_shift;
    offset = column & (d.page_size - 1);
  } else {
    logical_page = column / d.page_size;
    offset = column - logical_page * d.page_size;
  }
  const int page = d.pages[int64_t(request) * d.table_row_stride + logical_page];
  return int64_t(page) * d.page_size + offset;
}

// The FFI entry checks four-byte alignment and a contiguous head dimension.
__device__ __forceinline__ unsigned pair(const uint16_t* p) {
  return *reinterpret_cast<const unsigned*>(p);
}

// Each lane supplies two packed 32-bit fragments from each of two query rows to TC02.
__device__ __forceinline__ void load_query(const Inputs& d, int row0, int row1, uint4 (&q)[kSteps]) {
  const int lane = threadIdx.x % 32;
  const int64_t head_offset = int64_t(lane / 4 % 4) * d.query_head_stride + (lane % 4) * 2;
  auto address = [&](int row) {
    return row < d.rows ? d.q + int64_t(row) * d.query_row_stride + head_offset : nullptr;
  };
  const auto* a = address(row0);
  const auto* b = address(row1);
#pragma unroll
  for (int s = 0; s < kSteps; ++s) {
    const int k = s * 16;
    q[s] = make_uint4(a ? pair(a + k) : 0, b ? pair(b + k) : 0,
                      a ? pair(a + k + 8) : 0, b ? pair(b + k + 8) : 0);
  }
}
__device__ __forceinline__ void mma(float (&v)[8], uint4 a, uint4 b) {
  asm volatile(
      QSA_TC02_MMA
      "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, {%12,%13,%14,%15}, "
      "{%16,%17,%18,%19,%20,%21,%22,%23};"
      : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]),
        "=f"(v[7])
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "r"(b.z), "r"(b.w), "f"(v[0]),
        "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]), "f"(v[7]));
}
struct MixedOwnerQueryTile {
  static constexpr int Rows = 4;
  Inputs d;
  int row, owners[Rows], frontiers[Rows];
  uint4 q[kSteps];

  __device__ __forceinline__ void init(Inputs input, int first, int count, const int* row_ids) {
    d = input;
    row = first;
    d.rows = count;
    int source[Rows];
#pragma unroll
    for (int t = 0; t < Rows; ++t) {
      const int r = row + t;
      // A null row list reads consecutive queries, otherwise gather the failed rows.
      source[t] = r < count ? (row_ids ? row_ids[r] : r) : input.rows;
      owners[t] = r < count ? input.requests[int64_t(source[t]) * input.owner_stride] : -1;
      frontiers[t] = r < count
                         ? min(max(input.lengths[int64_t(source[t]) * input.frontier_stride], 0), input.columns)
                         : 0;
    }
    const int i = (threadIdx.x % 32) / 16;
    load_query(input, source[i], source[i + 2], q);
  }
};

__device__ __forceinline__ float reduce_heads(float v) {
  v = fmaxf(v, 0.f);
  // Match the existing four-head reduction tree, (h0+h2)+(h1+h3).
  constexpr int first = 8, second = 4;
  v += __shfl_xor_sync(0xffffffffU, v, first);
  return v + __shfl_xor_sync(0xffffffffU, v, second);
}

template <int Warps>
__device__ __forceinline__ void score_tile(const MixedOwnerQueryTile& st, int start,
                                           int count, float* scores, int64_t stride) {
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  constexpr int Rows = MixedOwnerQueryTile::Rows;
  auto const& d = st.d;
  for (int t = warp * 16; t < count; t += Warps * 16) {
    int col = start + t;
// Reuse one paged key across every query with the same request owner.
#pragma unroll
    for (int i = 0; i < Rows; ++i) {
      int owner = st.owners[i];
      bool duplicate = false;
#pragma unroll
      for (int j = 0; j < i; ++j) duplicate |= st.owners[j] == owner;
      if (owner < 0 || duplicate) continue;
      int max_frontier = st.frontiers[i];
#pragma unroll
      for (int j = i + 1; j < Rows; ++j)
        if (st.owners[j] == owner) max_frontier = max(max_frontier, st.frontiers[j]);
      int c0 = col + lane / 4, c1 = c0 + 8;
      auto keyaddr = [&](int c) {
        if (c >= max_frontier || c >= start + count) return (const uint16_t*)nullptr;
        int64_t slot = physical_slot(d, owner, c);
        return d.key + slot * d.key_slot_stride + (lane % 4) * 2;
      };
      auto b0 = keyaddr(c0), b1 = keyaddr(c1);
      float acc[8] = {};
#pragma unroll
      for (int s = 0; s < kSteps; ++s) {
        int k = 16 * s;
        auto b = make_uint4(b0 ? pair(b0 + k) : 0, b0 ? pair(b0 + k + 8) : 0,
                            b1 ? pair(b1 + k) : 0, b1 ? pair(b1 + k + 8) : 0);
        mma(acc, st.q[s], b);
      }
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        float score = reduce_heads(acc[j]);
        int qi = lane / 16 + 2 * ((j / 2) % 2);
        int off = t + 2 * (lane % 4) + (j / 4) * 8 + j % 2;
        if ((lane & 12) == 0 && off < count && st.row + qi < d.rows && st.owners[qi] == owner)
          scores[qi * stride + off] = start + off < st.frontiers[qi] ? score : -__builtin_inff();
      }
    }
  }
}

__device__ __forceinline__ unsigned smem_addr(const void* p) {
  unsigned out;
  asm volatile("{ .reg .u64 x; ppu.cvta.to.shared.u64 x,%1; ppu.cvt.u32.u64 %0,x; }"
               : "=r"(out)
               : "l"(p));
  return out;
}
template <int Height, bool WholePowerOfTwo = false>
__device__ __forceinline__ void read_page(uint16_t* dst, const uint16_t* src, int64_t stride, int k,
                                          int64_t available) {
  // padz must describe the tensor's physical tail, even when just one logical key is live.
  int rows = WholePowerOfTwo ? Height : int(max(int64_t(0), min(int64_t(Height), available)));
  auto pitch = stride * 2;
  asm volatile(
      "ppu.cp.async.aiu.bulk.tensor.shared.global.2d.tile.LLC::128B.padz.swzl.b16 "
      "[%0],[%1],{%2,%3,%4},{%5,%6,%7},{%8,%9},{%10,%11,%12},%13;" ::"r"(smem_addr(dst)),
      "l"(src), "r"(kWords), "r"(rows), "r"(1), "r"(64), "r"(Height), "r"(1), "l"(pitch),
      "l"(pitch * Height), "r"(k), "r"(0), "r"(0), "r"(0)
      : "memory");
}
// Stage one 128-byte plane for E4M3 or two for BF16.
template <int Height, bool WholePowerOfTwo>
__device__ __forceinline__ void stage_keys(const Inputs& d, int owner, int col, uint16_t* dst) {
  const int64_t slot = physical_slot<WholePowerOfTwo>(d, owner, col);
  const auto* key = d.key + slot * d.key_slot_stride;
#pragma unroll
  for (int half = 0; half < kWords / 64; ++half)
    read_page<Height, WholePowerOfTwo>(dst + half * Height * 64, key, d.key_slot_stride,
                                       half * 64, d.key_slots - slot);
}

template <bool Transposed>
__device__ __forceinline__ uint4 load_key(unsigned base, int k) {
  uint4 b;
  asm volatile("ppu.tc02.ldmatrix.swzl.sync.bulk.tensor.m8n8.x4.b16 {%0,%1,%2,%3},[%4],%5,%6,%7;"
               : "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w)
               : "l"(int64_t(base + 2 * k)), "r"(Transposed ? 1 : 64), "r"(Transposed ? 64 : 1), "r"(0)
               : "memory");
  return b;
}

template <int Rows, int Warps, int MWarps>
struct QueryTile {
  static_assert(Rows % (4 * MWarps) == 0 && Warps % MWarps == 0);
  static constexpr int MParts = Rows / (4 * MWarps), NWarps = Warps / MWarps;
  int first, max_frontier, request, frontiers[MParts * 4];

  uint4 q[MParts][kSteps];
  Inputs d;
  __device__ __forceinline__ void init(Inputs desc, int row) {
    d = desc;
    first = row;
    // TC02 M16 holds four 4-head queries. Each lane contributes packed query fragments.
    int lane = threadIdx.x % 32, mid = threadIdx.x / 32 / NWarps;
    request = d.requests[int64_t(row) * d.owner_stride];
    int lane_frontier = 0;
#pragma unroll
    for (int t = lane; t < Rows; t += 32) {
      if (t < d.rows - row)
        lane_frontier = max(lane_frontier, d.lengths[int64_t(row + t) * d.frontier_stride]);
    }
    max_frontier = min(d.columns, __reduce_max_sync(0xffffffff, lane_frontier));
#pragma unroll
    for (int mt = 0; mt < MParts; ++mt) {
      int base_row = row + (mt * MWarps + mid) * 4;
#pragma unroll
      for (int j = 0; j < 4; ++j)
        frontiers[4 * mt + j] =
            base_row + j < d.rows
                ? min(d.lengths[int64_t(base_row + j) * d.frontier_stride], d.columns)
                : 0;
      const int q0 = base_row + lane / 16;
      load_query(d, q0, q0 + 2, q[mt]);
    }
  }
};

template <bool WholePowerOfTwo, int Rows, int Warps, int MWarps>
__device__ __forceinline__ void fast_tile(const QueryTile<Rows, Warps, MWarps>& s, int start,
                                          int count, float* scores, int64_t stride,
                                          uint16_t* stage) {
  constexpr int N = Warps / MWarps, Ms = Rows / (MWarps * 4);
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32, mw = warp / N, nw = warp % N;
  auto staging = stage + nw * 16 * kWords;
  unsigned sm = smem_addr(staging) / 16;
  int cutoff = min(count, max(0, s.max_frontier - start));
  for (int t = 0; t < cutoff; t += 16 * N) {
    int off = t + nw * 16, col = start + off;
    if (mw == 0 && col < s.max_frontier && off < count)
      stage_keys<16, WholePowerOfTwo>(s.d, s.request, col, staging);
    asm volatile("ppu.cp.async.commit_group; ppu.cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    if (col < s.max_frontier && off < count) {
      float acc[Ms][8] = {};
#pragma unroll
      for (int k = 0; k < kSteps; ++k) {
        uint4 b = load_key<false>(sm + (k / 4) * (16 * 64 / 8), k % 4);
#pragma unroll
        for (int mt = 0; mt < Ms; ++mt) mma(acc[mt], s.q[mt][k], b);
      }
#pragma unroll
      for (int mt = 0; mt < Ms; ++mt) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          float score = reduce_heads(acc[mt][j]);
          int hi = lane / 16 + 2 * ((j / 2) % 2), qi = (mt * MWarps + mw) * 4 + hi;
          int so = off + (lane % 4) * 2 + (j / 4) * 8 + j % 2;
          if ((lane & 12) == 0 && s.first + qi < s.d.rows && so < count)
            scores[qi * stride + so] =
                (start + so < s.frontiers[mt * 4 + hi]) ? score : -__builtin_inff();
        }
      }
    }
    __syncthreads();
  }
}

// With keys on the left, adjacent lanes hold the four heads. Keep the
// same FP32 reduction tree as reduce_heads when combining their results.
__device__ __forceinline__ float reduce_transposed_heads(const float (&acc)[8], int odd, int g) {
  const float a = fmaxf(acc[4 * g], 0.f), b = fmaxf(acc[4 * g + 1], 0.f);
  const float c = fmaxf(acc[4 * g + 2], 0.f), e = fmaxf(acc[4 * g + 3], 0.f);
  float u = (odd ? c : a) + __shfl_xor_sync(0xffffffff, odd ? a : c, 1);
  float v = (odd ? e : b) + __shfl_xor_sync(0xffffffff, odd ? b : e, 1);
  return u + v;
}

// Keep the MMA loop local to each consumer: sharing the whole fragment
// changes HGCC's instruction scheduling in the pipelined prefill kernel.
template <int Height>
__device__ __forceinline__ float2 score_fragment(const uint4 (&q)[kSteps], unsigned addr) {
  int lane = threadIdx.x % 32;
  float scores[2];
  float acc[8] = {};
#pragma unroll
  for (int k = 0; k < kSteps; ++k) {
    uint4 b = load_key<true>(addr + (k / 4) * Height * 8, k % 4);
    auto z = q[k];
    mma(acc, b, make_uint4(z.x, z.z, z.y, z.w));
  }
#pragma unroll
  for (int g = 0; g < 2; ++g) {
    scores[g] = reduce_transposed_heads(acc, lane & 1, g);
  }
  return make_float2(scores[0], scores[1]);
}

template <int R, int MW, int Height, bool WholePowerOfTwo, bool DoubleBuffered, class Sink>
__device__ __forceinline__ void score_and_collect(const QueryTile<R, 8, MW>& s, int start,
                                                  int count, uint16_t* stage, Sink& sink) {
  constexpr int N = 8 / MW, G = Height / (16 * N);
  static_assert(R == MW * 4 && G >= 1);
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32, mw = warp / N, nw = warp % N,
      stop = min(start + count, s.max_frontier);
  auto sm = smem_addr(stage) / 16;

  constexpr int tile_elements = Height * kWords;
  if constexpr (DoubleBuffered) {
    if (start < stop && threadIdx.x < 32)
      stage_keys<Height, WholePowerOfTwo>(s.d, s.request, start, stage);
    asm volatile("ppu.cp.async.commit_group;" ::: "memory");
  }
  for (int col = start, phase = 0; col < stop; col += Height, phase ^= 1) {
    if constexpr (!DoubleBuffered) {
      if (threadIdx.x < 32) stage_keys<Height, WholePowerOfTwo>(s.d, s.request, col, stage);
      asm volatile("ppu.cp.async.commit_group;" ::: "memory");
    }
    asm volatile("ppu.cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    if constexpr (DoubleBuffered) {
      // The barrier above releases the previous tile before its buffer is reused.
      if (threadIdx.x < 32 && col + Height < stop)
        stage_keys<Height, WholePowerOfTwo>(s.d, s.request, col + Height,
                                            stage + (phase ^ 1) * tile_elements);
      asm volatile("ppu.cp.async.commit_group;" ::: "memory");
    }
    const unsigned current = sm + (DoubleBuffered ? phase * (tile_elements / 8) : 0);
#pragma unroll
    for (int jn = 0; jn < G; ++jn) {
      unsigned addr = current + (jn * N + nw) * 16 * 8;
      float acc[8] = {};
#pragma unroll
      for (int k = 0; k < kSteps; ++k) {
        uint4 b = load_key<true>(addr + (k / 4) * Height * 8, k % 4);
        auto z = s.q[0][k];
        mma(acc, b, make_uint4(z.x, z.z, z.y, z.w));
      }
#pragma unroll
      for (int g = 0; g < 2; ++g) {
        int l = lane & 1;
        float score = reduce_transposed_heads(acc, l, g);
        int hi = (lane & 2) / 2 + 2 * g, frontier_stride = mw * 4 + hi;
        int idx = col + (jn * N + nw) * 16 + lane / 4 + 8 * l;
        sink.consider(
            g, frontier_stride, idx, score,
            s.first + frontier_stride < s.d.rows && idx < s.frontiers[hi] && idx < start + count);
      }
    }
    if constexpr (!DoubleBuffered) __syncthreads();
  }
}
}  // namespace qsa_score
