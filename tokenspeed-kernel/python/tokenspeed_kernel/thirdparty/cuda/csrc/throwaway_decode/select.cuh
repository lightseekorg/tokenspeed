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

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace throwaway::selection {
namespace cg = cooperative_groups;
using bf2 = nv_bfloat162;
using u16 = unsigned short;
using u32 = unsigned;
constexpr int K = 2048;
constexpr int T = 1024;
template <int C>
constexpr int Capacity = C == 1 ? 12288 : 8192;

// A sign-aware radix key preserves the ordering of finite BF16 scores.
__device__ __forceinline__ int key(int val) { return val ^ ((val & 32768) ? 65535 : 32768); }
__device__ __forceinline__ int undo(int val) { return val ^ ((val & 32768) ? 32768 : 65535); }
__device__ __forceinline__ int slot(const int *table, int j) {
  return table[j >> 6] * 64 + (j & 63);
}
__device__ __forceinline__ int prefix(int val) {
#pragma unroll
  for (int i = 1; i < 32; i *= 2) {
    int a = __shfl_up_sync(~0u, val, i);
    if ((threadIdx.x & 31) >= i) val += a;
  }
  return val;
}
struct Scratch {
  int bins[1024];
  int sums[32];
  int cutoff, remaining;
};
// Scan descending bins across the cluster. Each CTA receives its own
// disjoint output interval in every bin, including the cutoff ties.
template <int C, int N>
__device__ __forceinline__ void scan_bins(Scratch &s, int rank, int *hist) {
  auto c = cg::this_cluster();
  if constexpr (C > 1)
    c.sync();
  else
    __syncthreads();
  int id = threadIdx.x;
  int b = N - 1 - id;
  int v = 0, before = 0;
  if (id < N) {
#pragma unroll
    for (int j = 0; j < C; j++) {
      int n;
      if constexpr (C > 1)
        n = *c.map_shared_rank(hist + b, j);
      else
        n = hist[b];
      v += n;
      if (j < blockIdx.x % C) before += n;
    }
  }
  if constexpr (C > 1) c.sync();
  if (id < N) {
    int full = __reduce_add_sync(~0u, v);
    if ((id & 31) == 0) s.sums[id / 32] = full;
  }
  __syncthreads();
  if (id < N) {
    int prev = prefix(id % 32 < N / 32 ? s.sums[id % 32] : 0);
    prev = __shfl_sync(~0u, prev, max(0, id / 32 - 1));
    if (id < 32) prev = 0;
    int base = prev + prefix(v) - v;
    if (base < rank && base + v >= rank) {
      s.cutoff = b;
      s.remaining = rank - base;
    }
    hist[b] = base + before;
  }
  __syncthreads();
}
// Use exact radix selection for short rows and failed samples. Only the
// boundary bin participates in the low-byte pass.
template <int C>
__device__ __forceinline__ void radix_select(Scratch &s, const u16 *row, int n, const int *pages,
                                             int *out) {
  int tid = threadIdx.x, part = blockIdx.x % C;
  int first = part * T + tid;
  int step = C * T;
  int *high = s.bins, *low = high + 256;
  if (tid < 512) s.bins[tid] = 0;
  __syncthreads();
  for (int j = first; j < n; j += step) atomicAdd(high + (key(row[j]) >> 8), 1);
  scan_bins<C, 256>(s, K, high);
  int hi = s.cutoff, remain = s.remaining;
  __syncthreads();
  for (int j = first; j < n; j += step) {
    int k = key(row[j]);
    if ((k >> 8) == hi) atomicAdd(low + (k & 255), 1);
  }
  scan_bins<C, 256>(s, remain, low);
  int cutoff = (hi << 8) | s.cutoff;
  for (int j = first; j < n; j += step) {
    int k = key(row[j]);
    if (k >= cutoff) {
      int b = k >> 8;
      int pos = b == hi ? K - remain + atomicAdd(low + (k & 255), 1) : atomicAdd(high + b, 1);
      if (pos < K) out[pos] = slot(pages, j);
    }
  }
}

template <int Pairs, int Group>
__device__ __forceinline__ int sample_cut(Scratch &s, const u16 *row, int n) {
  constexpr int count = T * Pairs * 2;
  constexpr int groups = T * Pairs / Group;
  int tid = threadIdx.x;
  u32 samples[Pairs];
  s.bins[tid] = 0;
  __syncthreads();
#pragma unroll
  for (int j = 0; j < Pairs; j++) {
    int group = (tid + j * T) / Group;
    unsigned hash = group * 2654435769u;
    int first = size_t(group) * (n / (2 * Group)) / groups;
    int delta = (size_t(hash >> 20) * max(1, n / count)) >> 12;
    int index = min(n / 2 - 1, (first + delta) * Group + tid % Group);
    u32 pair = reinterpret_cast<const u32 *>(row)[index];
    samples[j] = pair;
    atomicAdd(s.bins + (key(pair & 65535) >> 8), 1);
    atomicAdd(s.bins + (key(pair >> 16) >> 8), 1);
  }
  float mu = float(K * count) / n;
  float margin = mu >= 32 ? 4.5f : 5.75f;
  int target = min(count, max(1, int(mu + margin * sqrtf(mu))));
  scan_bins<1, 256>(s, target, s.bins);
  int hi = s.cutoff, remain = s.remaining;
  __syncthreads();
  s.bins[tid] = 0;
  __syncthreads();
#pragma unroll
  for (int j = 0; j < Pairs; j++) {
    int a = key(samples[j] & 65535), b = key(samples[j] >> 16);
    if ((a >> 8) == hi) atomicAdd(s.bins + (a & 255), 1);
    if ((b >> 8) == hi) atomicAdd(s.bins + (b & 255), 1);
  }
  scan_bins<1, 256>(s, remain, s.bins);
  return hi * 256 + s.cutoff;
}

template <int C>
__global__ __launch_bounds__(T, 2048 / T) void select_rows(const u16 *x, int stride,
                                                           const int *lengths, const int *table,
                                                           int ld, int *dst, int *lens) {
  int tid = threadIdx.x, part = blockIdx.x % C, r = blockIdx.x / C;
  // Six rows per request keep each pair within one page table. For short
  // requests, let the even cluster process both rows without peer barriers.
  int length = lengths[r / 6];
  bool paired = C == 2 && length <= 4 * K;
  if (paired) {
    if (r & 1) return;
    r += part;
    part = 0;
  }
  int n = max(0, min(stride, length) - 5 + r % 6);
  auto row = x + (size_t)r * stride;
  auto pages = table + (size_t)(r / 6) * ld;
  auto out = dst + (size_t)r * K;
  if (!part && !tid) lens[r] = min(n, K);
  if (n <= K) {
    if (!part)
      for (int j = tid; j < K; j += T) out[j] = j < n ? slot(pages, j) : -1;
    return;
  }
  __shared__ Scratch s;
  if (n <= 4 * K) {
    if (paired)
      radix_select<1>(s, row, n, pages, out);
    else
      radix_select<C>(s, row, n, pages, out);
    return;
  }
  constexpr int H = T;
  // Without peer buffers, expand the sample below 16 expected top-k hits.
  int low;
  if constexpr (C == 1) {
    low = n > K * 2 * T / 16 ? sample_cut<4, 2>(s, row, n) : sample_cut<1, 1>(s, row, n);
  } else if constexpr (C == 2) {
    low = n > K * 2 * T / 8 ? sample_cut<2, 2>(s, row, n) : sample_cut<1, 1>(s, row, n);
  } else {
    low = sample_cut<1, 1>(s, row, n);
  }
  int start = low;
  u32 bits = undo(low) * 65537u;
  auto th = *reinterpret_cast<bf2 *>(&bits);
  // Interleave independent queues so adjacent lanes need not serialize on one counter.
  constexpr int Stripes = 4;
  static_assert(T % Stripes == 0 && Capacity<C> % Stripes == 0);
  const int stripe = tid % Stripes;
  __shared__ int tally[Stripes];
  if (tid < Stripes) tally[tid] = 0;
  constexpr int CAP = Capacity<C>;
  constexpr int V = 8;
  extern __shared__ uint2 candidates[];
  __syncthreads();
  s.bins[tid] = 0;
  __syncthreads();
  int end = n & -V;
  using Vec = uint4;

  const int step = T * V * C, base = (part * T + tid) * V;
  // Keep both BF16 values in a surviving pair. Its column and the two
  // scores fit in one shared-memory write.
  auto append = [&](int col, u32 pair) {
    int off = atomicAdd(tally + stripe, 1) * Stripes + stripe;
    if (off < CAP) candidates[off] = make_uint2(col, pair);
  };
#pragma unroll 4
  for (int off = base; off < end; off += step) {
    Vec raw = *reinterpret_cast<const Vec *>(row + off);
    auto a = reinterpret_cast<bf2 *>(&raw);
    auto mx = a[0];
#pragma unroll
    for (int j = 1; j < V / 2; j++) mx = __hmax2(mx, a[j]);
    if (__hge2_mask(mx, th)) {
#pragma unroll
      for (int j = 0; j < V / 2; j++)
        if (__hge2_mask(a[j], th)) append(off + 2 * j, reinterpret_cast<u32 *>(&raw)[j]);
    }
  }
  // The absent half of a tail pair has radix key zero, below even -infinity.
  if (part == 0 && tid + end < n) {
    int v = row[tid + end];
    if (key(v) >= low) append(tid + end, v | 0xffff0000u);
  }
  __syncthreads();
  // Count consecutive BF16 keys above the sample threshold. The last bin
  // catches larger values and overflow from any CTA in the cluster.
  // Every stride of T stays in the same queue. Overflow in any queue retries the row.
  int limit = tally[stripe] * Stripes;
  bool overflow = tid < Stripes && limit > CAP;
  if (tid == 0) s.cutoff = -1;
  for (int j = tid; j < min(limit, CAP); j += T) {
    auto v = candidates[j].y;
    int b = key(v & 65535) - start, c = key(v >> 16) - start;
    if (b >= 0) atomicAdd(s.bins + min(H - 1, b), 1);
    if (c >= 0) atomicAdd(s.bins + min(H - 1, c), 1);
  }
  if (overflow) atomicAdd(s.bins + H - 1, K);
  scan_bins<C, H>(s, K, s.bins);
  int cut = s.cutoff;
  if (cut == H - 1) {
    // A wide score range can saturate the window. Relocate it using the
    // high byte of the candidates. Overflow forces the whole row to retry.
    __syncthreads();
    s.bins[tid] = 0;
    __syncthreads();
    for (int j = tid; j < min(limit, CAP); j += T) {
      auto v = candidates[j].y;
      int b = key(v & 65535), c = key(v >> 16);
      if (b >= low) atomicAdd(s.bins + (b >> 8), 1);
      if (c >= low) atomicAdd(s.bins + (c >> 8), 1);
    }
    if (overflow) atomicAdd(s.bins + 255, K);
    scan_bins<C, 256>(s, K, s.bins);
    start = s.cutoff == 255 ? 65536 : min(s.cutoff * 256, 65536 - H);
    __syncthreads();
    s.bins[tid] = 0;
    __syncthreads();
    if (!tid) s.cutoff = -1;
    for (int j = tid; j < min(limit, CAP); j += T) {
      auto v = candidates[j].y;
      int b = key(v & 65535) - start, c = key(v >> 16) - start;
      if (b >= 0) atomicAdd(s.bins + min(H - 1, b), 1);
      if (c >= 0) atomicAdd(s.bins + min(H - 1, c), 1);
    }
    scan_bins<C, H>(s, K, s.bins);
    cut = s.cutoff;
  }
  bool fail = cut < 0 || cut >= H - 1 || cut + start < low;

  if (fail) {
    __syncthreads();
    radix_select<C>(s, row, n, pages, out);
    return;
  }
  auto emit = [&](int off, int code) {
    int b = code - start;
    if (b >= cut) {
      int j = atomicAdd(s.bins + min(b, H - 1), 1);
      if (j < K) out[j] = slot(pages, off);
    }
  };

  for (int j = tid; j < limit; j += T) {
    auto v = candidates[j];
    emit(v.x, key(v.y & 65535));
    emit(v.x + 1, key(v.y >> 16));
  }
}

template <int C>
cudaError_t launch(const u16 *scores, int stride, const int *seq, const int *table, int pages,
                   int *out, int *lens, int rows, cudaStream_t stream) {
  constexpr int bytes = Capacity<C> * sizeof(uint2);
  auto result =
      cudaFuncSetAttribute(select_rows<C>, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  if (result != cudaSuccess) return result;
  cudaLaunchConfig_t cfg{};
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeClusterDimension;
  attr.val.clusterDim = {C, 1, 1};
  cfg.attrs = &attr;
  cfg.numAttrs = 1;
  cfg.stream = stream;
  cfg.gridDim = dim3(rows * C);
  cfg.blockDim = dim3(T);
  cfg.dynamicSmemBytes = bytes;
  return cudaLaunchKernelEx(&cfg, select_rows<C>, scores, stride, seq, table, pages, out, lens);
}
}  // namespace throwaway::selection
