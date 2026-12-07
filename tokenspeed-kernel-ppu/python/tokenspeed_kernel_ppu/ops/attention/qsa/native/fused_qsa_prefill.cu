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

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>

#include <type_traits>

#include "qsa_order.cuh"
#include "qsa_radix.cuh"
#include "qsa_recover.cuh"
#include "qsa_score.cuh"
using qsa_score::Inputs;
using tvm::ffi::TensorView;
namespace {

constexpr int kQueryRows = 32, kSamplePartsPerBlock = 8;
constexpr int kSampleSpan = 256, kSampleWidth = 16, kSampleRank = 64, kTile = 512;
// The sampled cutoff is a hint. Only a complete row count between 512
// and capacity proves that the retained FP32 candidates contain the top 512.
__device__ __forceinline__ int bucket(float x) {
  // 16 bins per power of two. Clamped endpoint bins refine exactly below.
  return max(0, min(255, int(__float_as_uint(x) >> 19) - (127 - 8) * 16));
}
__device__ __forceinline__ float threshold(int b) {
  return b == 0 ? 0.f : __uint_as_float(unsigned(b + (127 - 8) * 16) << 19);
}
__device__ __forceinline__ int sample_offset(int slice, int width, int part) {
  // Rotate the sampled interval within the slice, keeping key loads page-aligned.
  int slots = slice / width;
  // Seven is coprime to the 16 possible intervals. Perturb each sweep
  // across the row so a repeating pattern in the keys does not fix the sample.
  return ((part * 7 + part / 13) % slots) * width;
}
template <int R, int W, int MW, bool WholePowerOfTwo>
__global__ void sample_scores(Inputs d, int slice, int width, int parts, float* out,
                              int queries_per_request) {
  const int row = qsa_score::query_group_start<R>(d, queries_per_request, blockIdx.y);
  if (row >= d.rows) return;
  qsa_score::QueryTile<R, W, MW> s;
  s.init(d, row);
  __shared__ __align__(128) uint16_t stage[(W / MW) * 16 * qsa_score::kWords];
  // Reuse the register-resident queries across consecutive sample intervals.
  const int first = blockIdx.x * kSamplePartsPerBlock;
  const int end = min(parts, first + kSamplePartsPerBlock);
  for (int p = first; p < end; ++p) {
    const int start = p * slice + sample_offset(slice, width, p);
    if (start < d.columns)
      qsa_score::fast_tile<WholePowerOfTwo>(s, start, min(width, d.columns - start),
                                            out + int64_t(row) * parts * width + p * width,
                                            parts * width, stage);
  }
}
__global__ void sampled_kth(float* samples, const int* front, int64_t fs, int rows, int columns,
                            int slice, int width, int parts, int rank, float* thresh, int* count) {
  int row = blockIdx.x, t = threadIdx.x, n = max(0, min(front[int64_t(row) * fs], columns));
  __shared__ int bins[256], kth;
  if (t < 256) bins[t] = 0;
  if (!t) kth = 0;
  __syncthreads();
  for (int i = t; i < parts * width; i += blockDim.x) {
    int p = i / width, j = i % width, logical = p * slice + sample_offset(slice, width, p) + j;
    if (logical < n) atomicAdd(&bins[bucket(samples[int64_t(row) * parts * width + i])], 1);
  }
  __syncthreads();
  if (t < 32) {
    int sum = 0, bc[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      bc[j] = bins[255 - t * 8 - j];
      sum += bc[j];
    }
    int ps = sum;
#pragma unroll
    for (int z = 1; z < 32; z *= 2) {
      int v = __shfl_up_sync(0xffffffff, ps, z);
      if (t >= z) ps += v;
    }
    ps -= sum;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      if (ps < rank && rank <= ps + bc[j]) kth = 255 - t * 8 - j;
      ps += bc[j];
    }
  }
  __syncthreads();
  if (!t) {
    thresh[row] = threshold(kth);
    count[row] = 0;
    if (row == 0) reinterpret_cast<int*>(samples)[0] = 0;
  }
}
// Repair an underestimated or overflowing row by merging its exact top-512
// with each new 512-key tile. Ping-pong between slots 0..511 and 512..1023
// of the failed row's existing candidate buffer.
struct MergedTile {
  const float* previous_values;
  const int* previous_ids;
  const float* scores;
  int start;
  __device__ float value(int i) const { return i < 512 ? previous_values[i] : scores[i - 512]; }
  __device__ int id(int i) const { return i < 512 ? previous_ids[i] : start + i - 512; }
};
template <int R, int T>
__global__ void repair_rows(Inputs d, int* counts, int capacity, float* values, int* ids,
                            int* output, const int* queue, int slots) {
  if (queue[0] <= slots) return;
  const int first = blockIdx.x * R, local = threadIdx.x / (T / R), r = first + local,
            tid = threadIdx.x % (T / R);
  const bool live = r < d.rows;
  const int n = live ? max(0, min(d.columns, d.lengths[int64_t(r) * d.frontier_stride])) : 0;
  bool repair = n > 512 && (counts[r] < 512 || counts[r] > capacity);
  bool certified = false;
  if (repair) {
    const int* stats = queue + 1 + d.rows + int64_t(r) * 2;
    const int strict = stats[0];
    certified = strict <= 512 && stats[1] >= 512 - strict;
    if (certified) {
      for (int j = tid; j < 512; j += T / R)
        output[int64_t(r) * 512 + j] = ids[int64_t(r) * capacity + (j < strict ? j : 512 + j - strict)];
      repair = false;
    }
  }
  // All lanes read the original count before the row leader marks a certified pivot.
  __syncthreads();
  if (certified && tid == 0) counts[r] = -1;
  if (!__syncthreads_or(repair)) return;
  __shared__ float scores[R][512];
  __shared__ qsa_select::Scratch<R, T> scratch;
  static_assert(R == qsa_score::MixedOwnerQueryTile::Rows);
  qsa_score::MixedOwnerQueryTile state;
  state.init(d, first, d.rows, nullptr);
  int upto = 0;
#pragma unroll
  for (int j = 0; j < R; ++j)
    if (first + j < d.rows) {
      int len = state.frontiers[j], count = counts[first + j];
      if (len > 512 && (count >= 0 && (count < 512 || count > capacity))) upto = max(upto, len);
    }
  int64_t base = int64_t(live ? r : 0) * capacity;
  qsa_score::score_tile<T / 32>(state, 0, 512, &scores[0][0], 512);
  __syncthreads();
  if (repair)
    for (int j = tid; j < 512; j += T / R) {
      values[base + j] = scores[local][j];
      ids[base + j] = j;
    }
  __syncthreads();
  int read = 0, write = 512;
  for (int start = 512; start < upto; start += 512) {
    qsa_score::score_tile<T / 32>(state, start, min(512, d.columns - start), &scores[0][0], 512);
    __syncthreads();
    int width = max(0, min(512, n - start));
    qsa_select::select(scratch,
                       MergedTile{values + base + read, ids + base + read, scores[local], start},
                       512 + width, values + base + write, ids + base + write, repair);
    read = write;
    write = 512 - read;
  }
  if (repair)
    for (int j = tid; j < 512; j += T / R) output[int64_t(r) * 512 + j] = ids[base + read + j];
}
template <int R, int T>
__global__ void finish(const float* v, const int* i, const int* count, int cap, int rows,
                       const int* frontiers, int64_t fs, int columns, int* out, int* queue) {
  __shared__ qsa_select::Scratch<R, T> scratch;
  int first = blockIdx.x * R, r = first + threadIdx.x / (T / R), tid = threadIdx.x % (T / R);
  bool live = r < rows;
  int n = live ? max(0, min(columns, frontiers[int64_t(r) * fs])) : 0;
  int c = live ? count[r] : 0;
  if (live && tid == 0) {
    int* stats = queue + 1 + rows + 2 * r;
    stats[0] = 0;
    stats[1] = 0;
  }
  if (live && tid == 0 && n > 512 && (c < 512 || c > cap)) {
    int i = atomicAdd(queue, 1);
    queue[1 + i] = r;
  }
  if (live && n <= 512)
    for (int j = tid; j < 512; j += T / R) out[int64_t(r) * 512 + j] = j < n ? j : -1;
  int64_t offset = int64_t(live ? r : 0) * cap;
  qsa_select::select(scratch, qsa_select::Compact{v + offset, i + offset}, c, nullptr,
                     out + int64_t(live ? r : 0) * 512, live && n > 512 && c >= 512 && c <= cap);
}

// Reuse the consumed sample buffer for isolated bad rows. A fixed grid lets
// one failure use all CUs; the remaining well-estimated rows keep their output.
__global__ void score_failed(Inputs d, const int* queue, int slots, float* scores) {
  const int failed = queue[0];
  if (failed == 0 || failed > slots) return;
  constexpr int tile = 128;
  const int parts = (d.columns + tile - 1) / tile, groups = (failed + 3) / 4;
  for (int task = blockIdx.x; task < groups * parts; task += gridDim.x) {
    const int first = task / parts * 4, start = task % parts * tile;
    qsa_score::MixedOwnerQueryTile state;
    state.init(d, first, failed, queue + 1);
    if (start < max(max(state.frontiers[0], state.frontiers[1]),
                    max(state.frontiers[2], state.frontiers[3])))
      qsa_score::score_tile<8>(state, start, min(tile, d.columns - start),
                                  scores + int64_t(first) * d.columns + start, d.columns);
  }
}
__global__ void select_failed(Inputs d, const int* queue, int slots, const float* scores,
                              int* output) {
  if (queue[0] > slots || blockIdx.x >= queue[0]) return;
  const int rank = blockIdx.x, row = queue[1 + rank];
  const int length = max(0, min(d.columns, d.lengths[int64_t(row) * d.frontier_stride]));
  __shared__ qsa_select::Scratch<1, 1024> scratch;
  qsa_select::select(scratch, qsa_select::Dense{scores + int64_t(rank) * d.columns, 0}, length,
                     nullptr, output + int64_t(row) * 512, true);
}
template <int Keep>
struct CandidateCollector {
  int seen[2];
  float threshold[2];
  int first, cap;
  int *counts, *sq, *oi;
  float *sv, *ov;
  // In a TC02 result, lane bit 1 separates each 16-lane row group; g selects
  // the second pair of rows assigned to the warp. Compact each row separately.
  __device__ __forceinline__ void consider(int g, int row, int idx, float score, bool valid) {
    int lane = threadIdx.x % 32;
    bool accept = valid && score >= threshold[g];
    unsigned mask = __ballot_sync(0xffffffff, accept);
    if (!mask) return;
    unsigned half = mask & ((lane & 2) ? 0xccccccccu : 0x33333333u);
    int pos = seen[g] + __popc(half & ((1u << lane) - 1));
    int nt = __popc(half);
    if (accept && pos < Keep) {
      int addr = (int(threadIdx.x) / 32 * 4 + 2 * g + ((lane & 2) / 2)) * Keep + pos;
      sq[addr] = idx;
      sv[addr] = score;
    }
    int overflow = max(0, seen[g] + nt - max(seen[g], Keep));
    int base = 0;
    if (overflow && (lane & ~2) == 0) base = atomicAdd(counts + first + row, overflow);
    base = __shfl_sync(0xffffffff, base, lane & 2);
    if (accept && pos >= Keep) {
      int dest = base + pos - max(seen[g], Keep);
      if (dest < cap) {
        int64_t o = int64_t(first + row) * cap + dest;
        ov[o] = score;
        oi[o] = idx;
      }
    }
    seen[g] += nt;
  }
  __device__ __forceinline__ void flush(int mw, int rows) {
    int lane = threadIdx.x % 32;
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      int row = first + 4 * mw + 2 * g + ((lane & 2) / 2), ct = min(seen[g], Keep);
      int pos = 0;
      if (ct && (lane & ~2) == 0 && row < rows) pos = atomicAdd(counts + row, ct);
      pos = __shfl_sync(0xffffffff, pos, lane & 2);
      for (int i = (lane / 4) * 2 + lane % 2; i < min(ct, cap - pos); i += 16) {
        int64_t o = int64_t(row) * cap + pos + i;
        int local = (int(threadIdx.x) / 32 * 4 + 2 * g + ((lane & 2) / 2)) * Keep + i;
        ov[o] = sv[local];
        oi[o] = sq[local];
      }
    }
  }
};
template <int R, int MW, int H, int Keep, bool WholePowerOfTwo>
__global__ void collect(Inputs d, const float* thresholds, int cap, int* counts, float* v, int* ids,
                        int slice, int queries_per_request) {
  int first = qsa_score::query_group_start<R>(d, queries_per_request, blockIdx.y);
  if (first >= d.rows) return;
  int start = blockIdx.x * slice, n = min(slice, d.columns - start);
  qsa_score::QueryTile<R, 8, MW> st;
  st.init(d, first);
  if (start >= st.max_frontier) return;
  struct Buf {
    __align__(128) uint16_t stage[2 * H * qsa_score::kWords];
    int qs[32 * Keep];
    float vs[32 * Keep];
  };
  __shared__ Buf s;
  int lane = threadIdx.x % 32, mw = threadIdx.x / 32 / (8 / MW);
  int r0 = first + mw * 4 + ((lane & 2) / 2);
  CandidateCollector<Keep> sc{{0, 0},
                              {r0 < d.rows ? thresholds[r0] : __builtin_inff(),
                               r0 + 2 < d.rows ? thresholds[r0 + 2] : __builtin_inff()},
                              first,
                              cap,
                              counts,
                              s.qs,
                              ids,
                              s.vs,
                              v};
  qsa_score::score_and_collect<R, MW, H, WholePowerOfTwo, true>(st, start, n, s.stage, sc);
  sc.flush(mw, d.rows);
}

Inputs score_inputs(TensorView query, TensorView keys, TensorView page_table, TensorView owners,
                    TensorView frontiers, int page_size, int queries_per_request) {
  TVM_FFI_ICHECK(query.device().device_type == kDLCUDA);  // SAIL Torch DLPack device.
  TVM_FFI_ICHECK(query.ndim() == 3 && query.size(1) == 4 && query.size(2) == 128);
  TVM_FFI_ICHECK(keys.ndim() == 3 && keys.size(1) == 1 && keys.size(2) == 128);
  TVM_FFI_ICHECK(page_table.ndim() == 2 && owners.ndim() == 1 && frontiers.ndim() == 1);
  const int64_t rows = query.size(0);
  TVM_FFI_ICHECK(page_table.size(0) > 0 || rows == 0);
  TVM_FFI_ICHECK(owners.size(0) == rows && frontiers.size(0) == rows);
  TVM_FFI_ICHECK(page_size > 0 && page_size % 32 == 0 && queries_per_request >= 0 &&
                 queries_per_request <= max(int64_t(1), rows));
  TVM_FFI_ICHECK(query.dtype().code == (qsa_score::kPacked == 2 ? kDLFloat8_e4m3fn : kDLBfloat) &&
                 query.dtype().bits == 16 / qsa_score::kPacked &&
                 query.dtype().lanes == 1 && keys.dtype() == query.dtype());
  TVM_FFI_ICHECK(page_table.dtype().code == kDLInt && page_table.dtype().bits == 32 &&
                 page_table.dtype().lanes == 1 && owners.dtype() == page_table.dtype() &&
                 frontiers.dtype() == page_table.dtype());
  TVM_FFI_ICHECK(query.stride(2) == 1 && keys.stride(2) == 1 && page_table.stride(1) == 1 &&
                 query.stride(0) % (2 * qsa_score::kPacked) == 0 &&
                 query.stride(1) % (2 * qsa_score::kPacked) == 0 && keys.stride(0) % (8 * qsa_score::kPacked) == 0 &&
                 uintptr_t(query.data_ptr()) % 4 == 0 && uintptr_t(keys.data_ptr()) % 16 == 0);
  TVM_FFI_ICHECK(rows <= INT32_MAX - 512 && page_table.size(1) <= (INT32_MAX - 512) / page_size);
  for (const TensorView& tensor : {keys, page_table, owners, frontiers})
    TVM_FFI_ICHECK(tensor.device().device_type == query.device().device_type &&
                   tensor.device().device_id == query.device().device_id);
  return Inputs{static_cast<const uint16_t*>(query.data_ptr()),
                static_cast<const uint16_t*>(keys.data_ptr()),
                static_cast<const int32_t*>(page_table.data_ptr()),
                static_cast<const int32_t*>(owners.data_ptr()),
                static_cast<const int32_t*>(frontiers.data_ptr()),
                int(query.size(0)),
                int(page_table.size(1)) * page_size,
                page_size,
                (page_size & (page_size - 1)) == 0 ? __builtin_ctz(unsigned(page_size)) : -1,
                query.stride(0) / qsa_score::kPacked,
                query.stride(1) / qsa_score::kPacked,
                keys.stride(0) / qsa_score::kPacked,
                page_table.stride(0),
                owners.stride(0),
                frontiers.stride(0),
                keys.size(0)};
}

#ifdef QSA_INDEX_FP8
// A warp owns one 32-key panel and up to four queries. No inter-warp
// barrier or intermediate slot expansion is needed.
constexpr int kScoreWarps = 4, kScoreKeys = 32;
__global__ void score_blocks(Inputs d, int width, float* logits) {
  __shared__ __align__(128) uint16_t panels[kScoreWarps][kScoreKeys * qsa_score::kWords];
  int first = qsa_score::query_group_start<4>(d, width, blockIdx.x);
  qsa_score::QueryTile<4, kScoreWarps, 1> tile;
  tile.init(d, first);
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
  auto* panel = panels[warp];
  int row = first + (lane & 2) / 2;
  int step = gridDim.y * kScoreWarps * kScoreKeys;
  for (int64_t col = (blockIdx.y * kScoreWarps + warp) * kScoreKeys;
       col < tile.max_frontier; col += step) {
    qsa_score::stage_keys<kScoreKeys, false>(d, tile.request, col, panel);
    asm volatile("ppu.cp.async.commit_group; ppu.cp.async.wait_group 0;" ::: "memory");
#pragma unroll
    for (int j = 0; j < kScoreKeys / 16; ++j) {
      unsigned addr = qsa_score::smem_addr(panel) / 16 + j * 16 * 8;
      auto scores = qsa_score::score_fragment<kScoreKeys>(tile.q[0], addr);
      int idx = col + j * 16 + lane / 4 + 8 * (lane & 1);
      // The selector bounds each row by its own frontier.
      if (row < d.rows) logits[int64_t(row) * d.columns + idx] = scores.x;
      if (row + 2 < d.rows) logits[int64_t(row + 2) * d.columns + idx] = scores.y;
    }
  }
}

void block_scores(TensorView query, TensorView keys, TensorView table, TensorView owners,
                  TensorView lengths, int page_size, int width, int threads, TensorView logits) {
  auto d = score_inputs(query, keys, table, owners, lengths, page_size, width);
  TVM_FFI_ICHECK(width > 0 && d.rows > 0 && d.columns > 0 && d.rows % width == 0);
  TVM_FFI_ICHECK(logits.device().device_type == query.device().device_type &&
                 logits.device().device_id == query.device().device_id && logits.ndim() == 2 &&
                 logits.size(0) == d.rows && logits.size(1) == d.columns &&
                 logits.IsContiguous() && logits.dtype() == (DLDataType{kDLFloat, 32, 1}));
  int groups = qsa_score::query_group_count<4>(d.rows, width);
  int tiles = min(max(1, threads / (32 * kScoreWarps) / groups),
                  (d.columns + kScoreWarps * kScoreKeys - 1) / (kScoreWarps * kScoreKeys));
  auto stream = static_cast<hggcStream_t>(
      TVMFFIEnvGetStream(query.device().device_type, query.device().device_id));
  score_blocks<<<dim3(groups, tiles), kScoreWarps * 32, 0, stream>>>(
      d, width, static_cast<float*>(logits.data_ptr()));
  auto status = hggcGetLastError();
  TVM_FFI_ICHECK(status == hggcSuccess) << hggcGetErrorString(status);
}
#endif

}  // namespace

#ifdef QSA_INDEX_FP8
TVM_FFI_DLL_EXPORT_TYPED_FUNC(block_scores, block_scores);
#endif

void fused_prefill_topk(TensorView query, TensorView keys, TensorView page_table, TensorView owners,
                        TensorView frontiers, int page_size, int queries_per_request,
                        TensorView sampled_scores, TensorView thresholds,
                        TensorView candidate_counts, TensorView candidate_values,
                        TensorView candidate_ids, TensorView output) {
  auto inputs = score_inputs(query, keys, page_table, owners, frontiers, page_size, queries_per_request);
  const int64_t rows = query.size(0);
  for (const TensorView& tensor : {sampled_scores, thresholds, candidate_counts,
                                   candidate_values, candidate_ids, output})
    TVM_FFI_ICHECK(tensor.device().device_type == query.device().device_type &&
                   tensor.device().device_id == query.device().device_id);
  for (const TensorView& tensor : {sampled_scores, thresholds, candidate_values})
    TVM_FFI_ICHECK(tensor.dtype().code == kDLFloat && tensor.dtype().bits == 32 &&
                   tensor.dtype().lanes == 1);
  for (const TensorView& tensor : {candidate_counts, candidate_ids, output})
    TVM_FFI_ICHECK(tensor.dtype() == page_table.dtype());
  for (const TensorView& tensor : {sampled_scores, candidate_values, candidate_ids, output})
    TVM_FFI_ICHECK(tensor.ndim() == 2 && tensor.size(0) == rows && tensor.stride(1) == 1 &&
                   tensor.stride(0) == tensor.size(1));
  for (const TensorView& tensor : {thresholds, candidate_counts})
    TVM_FFI_ICHECK(tensor.ndim() == 1 && tensor.size(0) == rows && tensor.stride(0) == 1);
  TVM_FFI_ICHECK(output.size(1) == 512);
  TVM_FFI_ICHECK(candidate_values.size(1) <= INT32_MAX);
  int parts = (inputs.columns + kSampleSpan - 1) / kSampleSpan, capacity = candidate_values.size(1);
  TVM_FFI_ICHECK(capacity >= 1024 && sampled_scores.size(1) == parts * kSampleWidth &&
                 candidate_ids.size(1) == capacity);
  if (!inputs.rows) return;
  TVM_FFI_ICHECK(inputs.columns > 0);
  auto stream = static_cast<hggcStream_t>(
      TVMFFIEnvGetStream(query.device().device_type, query.device().device_id));
  auto sample_ptr = static_cast<float*>(sampled_scores.data_ptr()),
       threshold_ptr = static_cast<float*>(thresholds.data_ptr()),
       value_ptr = static_cast<float*>(candidate_values.data_ptr());
  auto count_ptr = static_cast<int*>(candidate_counts.data_ptr()),
       id_ptr = static_cast<int*>(candidate_ids.data_ptr()),
       output_ptr = static_cast<int*>(output.data_ptr());
  const int groups = qsa_score::query_group_count<kQueryRows>(inputs.rows, queries_per_request);
  const int sample_blocks = (parts + kSamplePartsPerBlock - 1) / kSamplePartsPerBlock;
  int* queue = reinterpret_cast<int*>(sample_ptr);
  int sample_pitch = parts * kSampleWidth, header = 1 + inputs.rows;
  int slots =
      int(min(int64_t(inputs.rows),
              max(int64_t(0), (int64_t(inputs.rows) * sample_pitch - header) / inputs.columns)));
  TVM_FFI_ICHECK(int64_t(inputs.rows) * sample_pitch >= header + 2 * inputs.rows);
  // All 32-row transfers fit an aligned physical pool. Preserve the fixed AIU
  // descriptor and shift/mask indexing for the common power-of-two layout.
  auto score_and_filter = [&](auto whole_power_of_two) {
    sample_scores<kQueryRows, 8, 8, decltype(whole_power_of_two)::value>
        <<<dim3(sample_blocks, groups), 256, 0, stream>>>(
            inputs, kSampleSpan, kSampleWidth, parts, sample_ptr, queries_per_request);
    sampled_kth<<<inputs.rows, 256, 0, stream>>>(
        sample_ptr, inputs.lengths, inputs.frontier_stride, inputs.rows, inputs.columns,
        kSampleSpan, kSampleWidth, parts, kSampleRank, threshold_ptr, count_ptr);
    auto collect_keys = [&](auto height) {
      collect<kQueryRows, 8, decltype(height)::value, 64, decltype(whole_power_of_two)::value>
          <<<dim3((inputs.columns + kTile - 1) / kTile, groups), 256, 0, stream>>>(
              inputs, threshold_ptr, capacity, count_ptr, value_ptr, id_ptr, kTile,
              queries_per_request);
    };
    // FP8 can stage 64 keys in the space used by 32 BF16 keys.
    // Keep each panel inside a physical page and the allocated key pool.
    if (qsa_score::kPacked == 2 && page_size % 64 == 0 && inputs.key_slots % 64 == 0)
      collect_keys(std::integral_constant<int, 64>{});
    else
      collect_keys(std::integral_constant<int, 32>{});
  };
  if (inputs.page_shift >= 0 && inputs.key_slots % 32 == 0)
    score_and_filter(std::true_type{});
  else
    score_and_filter(std::false_type{});
  finish<1, 256><<<inputs.rows, 256, 0, stream>>>(
      value_ptr, id_ptr, count_ptr, capacity, inputs.rows, inputs.lengths, inputs.frontier_stride,
      inputs.columns, output_ptr, queue);
  if (slots) {
    score_failed<<<144, 256, 0, stream>>>(inputs, queue, slots, sample_ptr + header);
    select_failed<<<slots, 1024, 0, stream>>>(inputs, queue, slots, sample_ptr + header,
                                              output_ptr);
  }
  int* stats = queue + header;
  qsa_recover::scan_failed<32><<<144, 256, 0, stream>>>(
      inputs, threshold_ptr, capacity, count_ptr, value_ptr, id_ptr, sample_ptr, sample_pitch,
      kSampleSpan, kSampleWidth, kTile, queries_per_request, queue, slots, stats);
  repair_rows<4, 256><<<(inputs.rows + 3) / 4, 256, 0, stream>>>(
      inputs, count_ptr, capacity, value_ptr, id_ptr, output_ptr, queue, slots);
  qsa_order::sort_ids(output_ptr, inputs.rows, inputs.columns, stream);
  auto status = hggcGetLastError();
  TVM_FFI_ICHECK(status == hggcSuccess) << hggcGetErrorString(status);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(fused_prefill_topk, fused_prefill_topk);
