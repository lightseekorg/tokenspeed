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
#include "qsa_score.cuh"

namespace qsa_recover {
using qsa_score::Inputs;

// A failed sample estimate gets a second pivot. At most 512 strictly greater
// and 512 equal IDs are needed to certify the final output for a row.
struct Sink {
  float pivots[2];
  int kind[2];
  bool closed[2][2] = {{false, false}, {false, false}};
  int first, cap;
  int* stats;
  int* dst;
  __device__ __forceinline__ void consider(int g, int local, int c, float score, bool valid) {
    int lane = threadIdx.x % 32, row = first + local;
    unsigned group = (lane & 2) ? 0xccccccccu : 0x33333333u;
// Never branch across active lanes before a full-warp collective. kind only gates the votes.
#pragma unroll
    for (int eq = 0; eq < 2; ++eq) {
      bool pass =
          valid && kind[g] && !closed[g][eq] && (eq ? score == pivots[g] : score > pivots[g]);
      unsigned mask = __ballot_sync(0xffffffffu, pass) & group;
      int n = __popc(mask), base = 0;
      if (n && (lane & ~2) == 0) base = atomicAdd(stats + int64_t(row) * 2 + eq, n);
      base = __shfl_sync(0xffffffffu, base, lane & 2);
      int limit = eq ? 512 : 513;
      if (n && base + n >= limit) closed[g][eq] = true;
      if (pass) {
        int p = base + __popc(mask & ((1u << lane) - 1));
        if (p < 512) dst[int64_t(row) * cap + eq * 512 + p] = c;
      }
    }
  }
};

template <int R, int MW, int H>
__device__ __forceinline__ void scan_tile(Inputs d, const float* thresh, int cap, int* counts,
                                          const float* retained, int* ids, float* samples,
                                          int sample_pitch, int sample_span, int sample_width,
                                          int tile, int queries_per_request, int blockrow, int part,
                                          int* stats, int scratch_words) {
  int first = qsa_score::query_group_start<R>(d, queries_per_request, blockrow);
  if (first >= d.rows) return;
  int t = threadIdx.x, lane = t % 32, start = part * tile, n = min(tile, d.columns - start);
  struct Buffer {
    __align__(128) uint16_t stage[H * qsa_score::kWords];
    float pivots[R];
    int kind[R];
  };
  __shared__ Buffer b;
  if (t < R) {
    int r = first + t, c = r < d.rows ? counts[r] : 0;
    int frontier = r < d.rows ? min(d.columns, d.lengths[int64_t(r) * d.frontier_stride]) : 0;
    b.kind[t] = frontier > max(512, start) ? (c < 512 ? 1 : (c > cap ? 2 : 0)) : 0;
  }
  if (!__syncthreads_or(t < R && b.kind[t] != 0)) return;
  for (int l = t / 32; l < R; l += 8) {
    int r = first + l, kind = b.kind[l];
    float pivot = 0.f;
    if (kind == 2) {
      pivot = retained[int64_t(r) * cap + lane];
#pragma unroll
      for (int s = 16; s; s /= 2) pivot = fminf(pivot, __shfl_xor_sync(0xffffffff, pivot, s));
    } else if (kind == 1) {
      // The global queue and certificate counters can overwrite a prefix of the
      // consumed samples. Only read intact positions wholly inside the frontier.
      int64_t row_base = int64_t(r) * sample_pitch;
      int offset = int(max(int64_t(0), int64_t(scratch_words) - row_base)) + lane;
      if (offset < sample_pitch &&
          (offset / sample_width + 1) * sample_span <= d.lengths[int64_t(r) * d.frontier_stride]) {
        float x = samples[row_base + offset];
        if (x < thresh[r]) pivot = x;
      }
#pragma unroll
      for (int s = 16; s; s /= 2) pivot = fmaxf(pivot, __shfl_xor_sync(0xffffffff, pivot, s));
    }
    if (lane == 0) b.pivots[l] = pivot;
  }
  __syncthreads();
  qsa_score::QueryTile<R, 8, MW> state;
  state.init(d, first);
  int mw = t / 32 / (8 / MW), frontier_stride = mw * 4 + ((lane & 2) / 2);
  Sink sink{{b.pivots[frontier_stride], b.pivots[frontier_stride + 2]},
            {b.kind[frontier_stride], b.kind[frontier_stride + 2]},
            {{false, false}, {false, false}},
            first,
            cap,
            stats,
            ids};
  qsa_score::score_and_collect<R, MW, H, false, false>(state, start, n, b.stage, sink);
}

template <int H>
__global__ void scan_failed(Inputs d, const float* thresh, int cap, int* counts,
                            const float* retained, int* ids, float* samples, int sample_pitch,
                            int span, int width, int tile, int queries_per_request,
                            const int* queue, int slots, int* stats) {
  if (queue[0] <= slots) return;
  constexpr int rows_per_cta = 32;
  int rowgroups = qsa_score::query_group_count<rows_per_cta>(d.rows, queries_per_request);
  int parts = (d.columns + tile - 1) / tile, scratch_words = 1 + 3 * d.rows;
  for (int64_t task = blockIdx.x; task < int64_t(parts) * rowgroups; task += gridDim.x)
    scan_tile<rows_per_cta, 8, H>(d, thresh, cap, counts, retained, ids, samples, sample_pitch,
                                  span, width, tile, queries_per_request, task / parts,
                                  task % parts, stats, scratch_words);
}

}  // namespace qsa_recover
