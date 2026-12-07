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

namespace qsa_order {
constexpr int kTop = 512;
constexpr int kThreads = 256;
constexpr int kWarp = 32;
constexpr unsigned kAllLanes = 0xffffffffu;

// Top-K has already selected unique, valid logical IDs. Each CTA records one
// row in a bitmap and enumerates its set bits in increasing logical order.
__global__ void sort_qsa_ids_bitmap(int* output, int words) {
  extern __shared__ unsigned bitmap[];
  __shared__ int warp_counts[kThreads / kWarp];
  const int tid = threadIdx.x, lane = tid % kWarp, warp = tid / kWarp;
  int* ids = output + int64_t(blockIdx.x) * kTop;
  for (int i = tid; i < words; i += kThreads) bitmap[i] = 0;
  __syncthreads();
  for (int i = tid; i < kTop; i += kThreads) {
    const int key = ids[i];
    if (key >= 0) atomicOr(&bitmap[key / 32], 1u << (key % 32));
  }
  __syncthreads();
  const int words_per_thread = (words + kThreads - 1) / kThreads;
  const int begin = tid * words_per_thread, end = min(begin + words_per_thread, words);
  int count = 0;
  for (int word = begin; word < end; ++word) count += __popc(bitmap[word]);
  int offset = count;
#pragma unroll
  for (int delta = 1; delta < kWarp; delta *= 2) {
    int previous = __shfl_up_sync(kAllLanes, offset, delta);
    if (lane >= delta) offset += previous;
  }
  if (lane == kWarp - 1) warp_counts[warp] = offset;
  __syncthreads();
  offset -= count;
  int total = 0;
#pragma unroll
  for (int w = 0; w < kThreads / kWarp; ++w) {
    if (w < warp) offset += warp_counts[w];
    total += warp_counts[w];
  }
  for (int word = begin; word < end; ++word) {
    unsigned bits = bitmap[word];
    while (bits) {
      ids[offset++] = 32 * word + __ffs(bits) - 1;
      bits &= bits - 1;
    }
  }
  for (int i = total + tid; i < kTop; i += kThreads) ids[i] = -1;
}

// Sort the 512 IDs in fixed space when the key table exceeds the bitmap budget.
// In the unsigned comparisons, -1 sorts after every valid key.
__global__ void sort_qsa_ids_bitonic(int* output) {
  __shared__ unsigned exchange[kTop];
  const int tid = threadIdx.x;
  int* ids = output + int64_t(blockIdx.x) * kTop;
  unsigned key = static_cast<unsigned>(ids[tid]);
#pragma unroll
  for (int size = 2; size <= kTop; size *= 2) {
#pragma unroll
    for (int distance = size / 2; distance; distance /= 2) {
      unsigned peer;
      if (distance >= kWarp) {
        exchange[tid] = key;
        __syncthreads();
        peer = exchange[tid ^ distance];
        __syncthreads();
      } else {
        peer = __shfl_xor_sync(kAllLanes, key, distance);
      }
      const bool ascending = (tid & size) == 0;
      const bool lower = (tid & distance) == 0;
      key = ascending == lower ? min(key, peer) : max(key, peer);
    }
  }
  ids[tid] = static_cast<int>(key);
}
inline void sort_ids(int* output, int rows, int columns, hggcStream_t stream) {
  constexpr int kBitmapBytes = 32 * 1024;
  const int words = (columns + 31) / 32;
  if (words <= kBitmapBytes / int(sizeof(unsigned))) {
    sort_qsa_ids_bitmap<<<rows, kThreads, words * sizeof(unsigned), stream>>>(output, words);
  } else {
    sort_qsa_ids_bitonic<<<rows, kTop, 0, stream>>>(output);
  }
}
}  // namespace qsa_order
