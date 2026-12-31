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

namespace qsa_select {
constexpr int kTop = 512;
constexpr unsigned kFullWarp = 0xffffffffu;

// Large keys have higher priority. The QSA producer emits nonnegative FP32
// scores, but keeping the sign transformation also handles signed test inputs.
__device__ __forceinline__ unsigned ordered(float x) {
  unsigned bits = __float_as_uint(x);
  return bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
}

template <int Rows, int Threads>
struct Scratch {
  static constexpr int workers = Threads / Rows;
  static constexpr int warps = workers / 32;
  static_assert(Threads % Rows == 0 && workers % 32 == 0 &&
                (256 % workers == 0 || workers % 256 == 0));
  struct Row {
    int bins[256], warp_sum[warps], warp_ties[warps];
    unsigned low[warps], high[warps];
    int cutoff, bucket_count, quota, coarse_base;
  } row[Rows];
};

struct Dense {
  const float* scores;
  int start;
  __device__ float value(int i) const { return scores[i]; }
  __device__ int id(int i) const { return start + i; }
};

struct Compact {
  const float* scores;
  const int* ids;
  __device__ float value(int i) const { return scores[i]; }
  __device__ int id(int i) const { return ids[i]; }
};

__device__ __forceinline__ unsigned warp_max(unsigned x) {
#pragma unroll
  for (int i = 16; i; i /= 2) x = max(x, __shfl_xor_sync(kFullWarp, x, i));
  return x;
}
__device__ __forceinline__ unsigned warp_min(unsigned x) {
#pragma unroll
  for (int i = 16; i; i /= 2) x = min(x, __shfl_xor_sync(kFullWarp, x, i));
  return x;
}
__device__ __forceinline__ int coarse_bucket(unsigned key, int base) {
  return max(0, min(255, int(key >> 17) - base));
}

// A warp consumes its consecutive bins in descending order. Save the exact
// number of boundary ties still needed, even if the whole bin has one value.
template <int Workers, class Row>
__device__ __forceinline__ void choose_bin(Row& row, int tid, int remaining) {
  constexpr int bin_workers = Workers > 256 ? 256 : Workers;
  constexpr int each = 256 / bin_workers;
  const int lane = tid % 32, warp = tid / 32;
  int counts[each], subtotal = 0;
#pragma unroll
  for (int j = 0; j < each; ++j) {
    counts[j] = tid < bin_workers ? row.bins[255 - tid * each - j] : 0;
    subtotal += counts[j];
  }
  int prefix = subtotal;
#pragma unroll
  for (int i = 1; i < 32; i *= 2) {
    int v = __shfl_up_sync(kFullWarp, prefix, i);
    if (lane >= i) prefix += v;
  }
  if (lane == 31) row.warp_sum[warp] = prefix;
  __syncthreads();
  prefix -= subtotal;
#pragma unroll
  for (int w = 0; w < Workers / 32; ++w)
    if (w < warp) prefix += row.warp_sum[w];
#pragma unroll
  for (int j = 0; j < each; ++j) {
    if (prefix < remaining && remaining <= prefix + counts[j]) {
      row.cutoff = 255 - tid * each - j;
      row.bucket_count = counts[j];
      row.quota = remaining - prefix;
    }
    prefix += counts[j];
  }
  __syncthreads();
}

template <int Rows, int Threads, class Input>
__device__ void select(Scratch<Rows, Threads>& all, Input input, int length, float* values,
                       int* ids, bool valid_row) {
  constexpr int workers = Threads / Rows, warps = workers / 32;
  int tid = threadIdx.x % workers, warp = tid / 32, lane = tid % 32;
  auto& row = all.row[threadIdx.x / workers];
  const bool work = valid_row && length > kTop;
  if (valid_row && !work) {
    for (int i = tid; i < kTop; i += workers) {
      ids[i] = i < length ? input.id(i) : -1;
      if (values) values[i] = i < length ? input.value(i) : -__int_as_float(0x7f800000);
    }
  }
  if (!__syncthreads_or(work)) return;

  // A short local sample centers the coarse window near useful magnitudes.
  // The endpoint bins saturate monotonically. If the kth lies in either
  // endpoint, all its candidates still participate in the FP32 refinement.
  if (warp == 0) {
    unsigned anchor = warp_max(work ? ordered(input.value(lane)) : 0u);
    if (lane == 0) row.coarse_base = int(anchor >> 17) - 208;
  }
  for (int i = tid; i < 256; i += workers) row.bins[i] = 0;
  __syncthreads();
  int base = row.coarse_base;
  if (work)
    for (unsigned i = tid; i < static_cast<unsigned>(length); i += workers)
      atomicAdd(&row.bins[coarse_bucket(ordered(input.value(i)), base)], 1);
  __syncthreads();
  choose_bin<workers>(row, tid, work ? kTop : 0);
  int coarse = work ? row.cutoff : 0;
  int remaining = work ? row.quota : 0, bucket_count = work ? row.bucket_count : 0;
  bool active = work && remaining < bucket_count;
  // Recover the common prefix of the cutoff bin. The regular case refines
  // only the useful mantissa bits. Sparse outliers and all-equal bins remain exact.
  unsigned lo = ~0u, hi = 0u;
  if (active)
    for (unsigned i = tid; i < static_cast<unsigned>(length); i += workers) {
      unsigned u = ordered(input.value(i));
      if (coarse_bucket(u, base) == coarse) {
        lo = min(lo, u);
        hi = max(hi, u);
      }
    }
  lo = warp_min(lo);
  hi = warp_max(hi);
  if (lane == 0) {
    row.low[warp] = lo;
    row.high[warp] = hi;
  }
  __syncthreads();
#pragma unroll
  for (int i = 0; i < warps; ++i) {
    lo = min(lo, row.low[i]);
    hi = max(hi, row.high[i]);
  }
  unsigned prefix = 0, mask = 0;
  int shift = 0;
  if (active) {
    if (lo == hi) {
      prefix = lo;
      mask = ~0u;
      active = false;
    } else {
      int width = 32 - __clz(lo ^ hi);
      shift = max(0, width - 8);
      mask = width == 32 ? 0u : (~0u << width);
      prefix = lo & mask;
    }
  }
  while (__syncthreads_or(active)) {
    for (int i = tid; i < 256; i += workers) row.bins[i] = 0;
    __syncthreads();
    if (active)
      for (unsigned i = tid; i < static_cast<unsigned>(length); i += workers) {
        unsigned u = ordered(input.value(i));
        if ((u & mask) == prefix && coarse_bucket(u, base) == coarse)
          atomicAdd(&row.bins[(u >> shift) & 255], 1);
      }
    __syncthreads();
    choose_bin<workers>(row, tid, active ? remaining : 0);
    if (active) {
      prefix |= unsigned(row.cutoff) << shift;
      mask |= 255u << shift;
      remaining = row.quota;
      active = shift > 0 && remaining < row.bucket_count;
      shift = max(0, shift - 8);
    }
  }
  // Split the row into contiguous warp ranges. Ballot compaction makes all
  // writes unique and picks the earliest boundary IDs without per-item atomics.
  const auto warp_start = [=](int w) {
    return int((int64_t(length) * w / warps + 31) / 32 * 32);
  };
  const int begin = work ? warp_start(warp) : 0;
  const int end = work ? min(length, warp_start(warp + 1)) : 0;
  int above = 0, tied = 0;
  for (int b0 = begin; b0 < end; b0 += 32) {
    int i = b0 + lane;
    bool a = false, e = false;
    if (i < end) {
      unsigned u = ordered(input.value(i));
      int b = coarse_bucket(u, base);
      a = b > coarse || (b == coarse && (u & mask) > prefix);
      e = b == coarse && (u & mask) == prefix;
    }
    above += __popc(__ballot_sync(kFullWarp, a));
    tied += __popc(__ballot_sync(kFullWarp, e));
  }
  if (lane == 0) {
    row.warp_sum[warp] = above;
    row.warp_ties[warp] = tied;
  }
  // Trivial and padded rows still participate in the block-wide barriers.
  __syncthreads();
  int write_above = 0, write_equal = 0, total_above = 0;
#pragma unroll
  for (int w = 0; w < warps; ++w) {
    total_above += row.warp_sum[w];
    if (w < warp) {
      write_above += row.warp_sum[w];
      write_equal += row.warp_ties[w];
    }
  }
  write_equal += total_above;
  unsigned lower = (1u << lane) - 1;
  for (int b0 = begin; b0 < end; b0 += 32) {
    int i = b0 + lane;
    bool a = false, e = false;
    float value = 0;
    if (i < end) {
      value = input.value(i);
      unsigned u = ordered(value);
      int b = coarse_bucket(u, base);
      a = b > coarse || (b == coarse && (u & mask) > prefix);
      e = b == coarse && (u & mask) == prefix;
    }
    unsigned ab = __ballot_sync(kFullWarp, a), eq = __ballot_sync(kFullWarp, e);
    int dest = a ? write_above + __popc(ab & lower) : write_equal + __popc(eq & lower);
    if ((a || e) && dest < kTop) {
      ids[dest] = input.id(i);
      if (values) values[dest] = value;
    }
    write_above += __popc(ab);
    write_equal += __popc(eq);
  }
  __syncthreads();
}

}  // namespace qsa_select
