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

#include <type_traits>

#include <hggc_fp16.h>
#include <hggc_runtime.h>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>

namespace {
constexpr int kBins = 256;
constexpr int kCandidates = 4096;
constexpr int kThreads = 1024;
constexpr int kTopK = 512;
constexpr int kWarp = 32;
constexpr unsigned kFullWarp = 0xffffffffu;

__device__ unsigned ordered_key(float value) {
  unsigned bits = __float_as_uint(value);
  // torch.topk ranks NaNs above finite values for either NaN sign.
  if ((bits & 0x7fffffffu) > 0x7f800000u) return ~0u;
  return bits ^ (bits >> 31 ? ~0u : 0x80000000u);
}

__device__ unsigned coarse_bin(float value) {
  unsigned bits = __half_as_ushort(__float2half_rn(value));
  const unsigned ordered = bits ^ (bits >> 15 ? 0xffffu : 0x8000u);
  return ordered < 0x03ffu ? kBins - 1 : ordered >> 8;
}

struct Histogram {
  int counts[kBins];
  int warp_totals[kBins / kWarp];
  int cutoff;
  int equal;
  int needed;

  __device__ void clear() {
    if (threadIdx.x < kBins) counts[threadIdx.x] = 0;
    __syncthreads();
  }

  // Publish the bucket containing the kth largest value and its remaining quota.
  __device__ void select(int k) {
    __syncthreads();
    int t = threadIdx.x;
    const int lane = t % kWarp;
    const int warp = t / kWarp;
    const int frequency = t < kBins ? counts[t] : 0;
    int suffix = frequency;
    if (t < kBins) {
      for (int offset = 1; offset < kWarp; offset *= 2) {
        int other = __shfl_down_sync(kFullWarp, suffix, offset);
        if (lane + offset < kWarp) suffix += other;
      }
      if (lane == 0) warp_totals[warp] = suffix;
    }
    __syncthreads();
    if (t < kBins) {
      int above = suffix - frequency;
      for (int w = warp + 1; w < kBins / kWarp; ++w) above += warp_totals[w];
      if (above < k && above + frequency >= k) {
        cutoff = t;
        equal = frequency;
        needed = k - above;
      }
    }
    __syncthreads();
  }
};

// The lower quartile of these sample maxima usually leaves between K and
// kCandidates values in a long row. Only the exact collected count decides
// whether the sample is usable. The full row histogram handles either miss.
__device__ int collect_sampled_candidates(const float* scores, int64_t col_stride, unsigned length,
                                          int* indices, unsigned* keys, int* collected) {
  constexpr int kWarps = kThreads / kWarp;
  static_assert(kWarps == kWarp);
  __shared__ unsigned maxima[kWarps];
  const int t = threadIdx.x, lane = t % kWarp, warp = t / kWarp;
  unsigned samples = min(128u, length / (2 * kTopK));
  unsigned maximum = 0;
  for (unsigned j = lane; j < samples; j += kWarp) {
    unsigned ordinal = j * kWarps + warp;
    unsigned i = (static_cast<uint64_t>(2 * ordinal + 1) * length) / (2 * samples * kWarps);
    maximum = max(maximum, ordered_key(scores[i * col_stride]));
  }
  for (int offset = kWarp / 2; offset > 0; offset /= 2)
    maximum = max(maximum, __shfl_down_sync(kFullWarp, maximum, offset));
  if (lane == 0) maxima[warp] = maximum;
  __syncthreads();
  if (warp == 0) {
    unsigned key = maxima[lane];
    for (int group = 2; group <= kWarp; group *= 2) {
      for (int distance = group / 2; distance > 0; distance /= 2) {
        unsigned peer = __shfl_xor_sync(kFullWarp, key, distance);
        bool take_max = ((lane & distance) != 0) != ((lane & group) != 0);
        key = take_max ? max(key, peer) : min(key, peer);
      }
    }
    unsigned lowest = __shfl_sync(kFullWarp, key, 0);
    if (lane == kWarps / 4) maxima[0] = key;
    if (lane == kWarps - 1) maxima[1] = lowest != key;
  }
  __syncthreads();
  unsigned threshold = maxima[0];
  if (maxima[1] == 0) {
    // A flat sample can hide outliers. Prove the entire valid row is flat.
    bool equal = true;
    for (unsigned i = t; i < length; i += blockDim.x)
      equal &= ordered_key(scores[i * col_stride]) == threshold;
    if (__syncthreads_and(equal)) {
      if (t < kTopK) indices[t] = t;
      return kTopK;
    }
    return 0;
  }
  for (unsigned base = 0; base < length; base += blockDim.x) {
    unsigned i = base + t;
    unsigned key = i < length ? ordered_key(scores[i * col_stride]) : 0;
    bool qualifies = i < length && key >= threshold;
    unsigned members = __ballot_sync(kFullWarp, qualifies);
    if (members) {
      int start = lane == 0 ? atomicAdd(collected, __popc(members)) : 0;
      start = __shfl_sync(kFullWarp, start, 0);
      int slot = start + __popc(members & ((1u << lane) - 1));
      if (qualifies && slot < kCandidates) {
        indices[slot] = i;
        keys[slot] = key;
      }
    }
  }
  __syncthreads();
  return *collected;
}

constexpr int kFineBins = 4096;
constexpr int kDirectRankLimit = 256;
constexpr int kVectorWidth = 4;
constexpr int kWaveColumns = kThreads * kVectorWidth;

// Keep six mantissa bits over [2^-16, 2^16) for each sign. Saturated
// bins and ties are refined with the original FP32 keys.
constexpr int kBinShift = 17;
constexpr int kBinsPerSign = kFineBins / 2;
constexpr int kFirstMagnitude = (0x3f800000u >> kBinShift) - kBinsPerSign / 2;

__device__ unsigned fine_bin(float value) {
  const int bits = __float_as_int(value);
  const int index = ((bits & 0x7fffffff) >> kBinShift) - kFirstMagnitude;
  const int bin = min(kBinsPerSign - 1, max(0, index));
  return isnan(value) ? kFineBins - 1 : kBinsPerSign + (bin ^ (bits >> 31));
}

struct FineHistogram {
  // Collection starts after all threads have read the histogram.
  union {
    int bins[kFineBins];
    struct {
      unsigned keys[kDirectRankLimit];
      int ids[kDirectRankLimit];
      // Above-cutoff entries plus at most kDirectRankLimit cutoff entries.
      // The vector list is also bounded by this since each vector has a hit.
      int active[kTopK + kDirectRankLimit];
    } boundary;
  };
  int warp_sums[kWarp];
  int cutoff;
  int equal;
  int needed;
  int active_written;
  int above_written;
  int equal_written;

  __device__ void select() {
    constexpr int bins_per_thread = kFineBins / kThreads;
    const int t = threadIdx.x, lane = t % kWarp, warp = t / kWarp;
    int frequencies[bins_per_thread], total = 0;
#pragma unroll
    for (int i = 0; i < bins_per_thread; ++i) {
      frequencies[i] = bins[kFineBins - 1 - t * bins_per_thread - i];
      total += frequencies[i];
    }
    int inclusive = total;
#pragma unroll
    for (int d = 1; d < kWarp; d *= 2) {
      const int other = __shfl_up_sync(kFullWarp, inclusive, d);
      if (lane >= d) inclusive += other;
    }
    if (lane == kWarp - 1) warp_sums[warp] = inclusive;
    __syncthreads();
    int prior = lane < warp ? warp_sums[lane] : 0;
#pragma unroll
    for (int d = kWarp / 2; d; d /= 2) prior += __shfl_xor_sync(kFullWarp, prior, d);
    int above = prior + inclusive - total;
#pragma unroll
    for (int i = 0; i < bins_per_thread; ++i) {
      if (above < kTopK && above + frequencies[i] >= kTopK) {
        cutoff = kFineBins - 1 - t * bins_per_thread - i;
        equal = frequencies[i];
        needed = kTopK - above;
      }
      above += frequencies[i];
    }
    __syncthreads();
  }
};

// A negative bin starts one FP32 ULP below the next magnitude prefix.
__device__ float fine_bin_lower(int bin) {
  const unsigned mag = bin >= kBinsPerSign ? bin - kBinsPerSign : kBinsPerSign - bin;
  const unsigned bits = (kFirstMagnitude + mag) << kBinShift;
  return __uint_as_float(bin >= kBinsPerSign ? bits : (bits - 1) | 0x80000000u);
}

// Return false when the existing exact selector can handle the boundary more
// efficiently. The probe only chooses the algorithm, never the selected IDs.
template <int VectorsPerThread>
__device__ bool select_vector_row(const float* scores, unsigned length, int* output) {
  const int t = threadIdx.x, lane = t % kWarp, warp = t / kWarp;
  const auto* vectors = reinterpret_cast<const float4*>(scores);
  const float4 probe = vectors[0];
  if (probe.x == probe.y && probe.x == probe.z && probe.x == probe.w &&
      probe.x == scores[length - 1]) return false;

  __shared__ FineHistogram histogram;
  for (int i = t; i < kFineBins; i += kThreads) histogram.bins[i] = 0;
  if (t == 0) histogram.active_written = histogram.above_written = histogram.equal_written = 0;
  __syncthreads();

  const unsigned vector_count = length / kVectorWidth, tail = vector_count * kVectorWidth + t;
  // The longer specialization retains one 12-bit maximum per vector.
  unsigned max_bins[(VectorsPerThread + 1) / 2] = {};
  float4 cached[VectorsPerThread];
  float tail_score = 0;
  // Issue loads two waves ahead of shared histogram updates.
  constexpr int kLookahead = 2;
#pragma unroll
  for (int j = 0; j < kLookahead; ++j) {
    const unsigned i = j * kThreads + t;
    if (i < vector_count) cached[j] = vectors[i];
  }
#pragma unroll
  for (int j = 0; j < VectorsPerThread; ++j) {
    const unsigned i = j * kThreads + t;
    if (i >= vector_count) break;
    if (j + kLookahead < VectorsPerThread && i + kLookahead * kThreads < vector_count)
      cached[j + kLookahead] = vectors[i + kLookahead * kThreads];
    const float values[] = {cached[j].x, cached[j].y, cached[j].z, cached[j].w};
    unsigned bins[kVectorWidth];
#pragma unroll
    for (int k = 0; k < kVectorWidth; ++k) {
      bins[k] = fine_bin(values[k]);
      atomicAdd(&histogram.bins[bins[k]], 1);
    }
    if constexpr (VectorsPerThread > 8) {
      const unsigned max_bin = max(max(bins[0], bins[1]), max(bins[2], bins[3]));
      max_bins[j / 2] |= max_bin << (16 * (j % 2));
    }
  }
  if (tail < length) {
    tail_score = scores[tail];
    atomicAdd(&histogram.bins[fine_bin(tail_score)], 1);
  }
  __syncthreads();
  histogram.select();
  const int cutoff = histogram.cutoff, count = histogram.equal, needed = histogram.needed;
  const bool take_all = count == needed;
  if (count > kDirectRankLimit && !take_all) return false;

  // Signed zeros and saturated bins require bin comparisons.
  const bool use_bounds = cutoff > 0 && cutoff < kFineBins - 1 &&
                          cutoff != kBinsPerSign - 1 && cutoff != kBinsPerSign;
  const float low = fine_bin_lower(cutoff), high = fine_bin_lower(cutoff + 1);
  auto qualifies = [&](float score) {
    return use_bounds ? !(score < low) : static_cast<int>(fine_bin(score)) >= cutoff;
  };
  auto emit = [&](float score, unsigned i) {
    if (take_all || (use_bounds ? !(score < high) : static_cast<int>(fine_bin(score)) > cutoff)) {
      output[atomicAdd(&histogram.above_written, 1)] = i;
    } else {
      const int pos = atomicAdd(&histogram.equal_written, 1);
      histogram.boundary.keys[pos] = ordered_key(score);
      histogram.boundary.ids[pos] = i;
    }
  };
  __syncthreads();
  if constexpr (VectorsPerThread <= 8) {
    // Four lanes of each cached vector give at most 32 score positions per
    // thread. Reserve the shared space once for all of its qualifying columns.
    unsigned hits = 0;
#pragma unroll
    for (int j = 0; j < VectorsPerThread; ++j) {
      if (j * kThreads + t >= vector_count) break;
      const float4 x = cached[j];
      const float values[] = {x.x, x.y, x.z, x.w};
#pragma unroll
      for (int k = 0; k < kVectorWidth; ++k)
        hits |= static_cast<unsigned>(qualifies(values[k])) << (j * kVectorWidth + k);
    }
    const bool tail_hit = tail < length && qualifies(tail_score);
    const int hit_count = __popc(hits) + static_cast<int>(tail_hit);
    int pos = hit_count ? atomicAdd(&histogram.active_written, hit_count) : 0;
    while (hits) {
      const unsigned bit = __ffs(hits) - 1;
      histogram.boundary.active[pos++] =
          (bit / kVectorWidth * kThreads + t) * kVectorWidth + bit % kVectorWidth;
      hits &= hits - 1;
    }
    if (tail_hit) histogram.boundary.active[pos] = tail;
    __syncthreads();
    if (t < histogram.active_written) {
      const unsigned i = histogram.boundary.active[t];
      if (take_all)
        output[t] = i;
      else
        emit(scores[i], i);
    }
  } else {
    // Reserve shared slots once per thread for all surviving vectors.
    unsigned mask = 0;
#pragma unroll
    for (int j = 0; j < VectorsPerThread; ++j) {
      const unsigned i = j * kThreads + t;
      const unsigned max_bin = (max_bins[j / 2] >> (16 * (j % 2))) & 0xfffu;
      const bool hit = i < vector_count && max_bin >= static_cast<unsigned>(cutoff);
      mask |= static_cast<unsigned>(hit) << j;
    }
    if (mask) {
      int pos = atomicAdd(&histogram.active_written, __popc(mask));
      while (mask) {
        const unsigned j = __ffs(mask) - 1;
        histogram.boundary.active[pos++] = j * kThreads + t;
        mask &= mask - 1;
      }
    }
    __syncthreads();
    if (t < histogram.active_written) {
      const unsigned i = histogram.boundary.active[t];
      const float4 x = __ldg(vectors + i);
      const float values[] = {x.x, x.y, x.z, x.w};
#pragma unroll
      for (int k = 0; k < kVectorWidth; ++k)
        if (qualifies(values[k])) emit(values[k], i * kVectorWidth + k);
    }
    if (tail < length && qualifies(tail_score)) emit(tail_score, tail);
  }
  if (take_all) return true;
  __syncthreads();

  // One warp ranks one candidate against the entire boundary bucket, with
  // original column ID as the tie breaker. All active lanes vote together.
  for (int i = warp; i < count; i += kWarp) {
    const unsigned target = histogram.boundary.keys[i];
    const int target_id = histogram.boundary.ids[i];
    int rank = 0;
    for (int j = lane; j < ((count + kWarp - 1) / kWarp) * kWarp; j += kWarp) {
      const bool valid = j < count;
      const unsigned key = valid ? histogram.boundary.keys[j] : 0;
      const int id = valid ? histogram.boundary.ids[j] : 0;
      rank += __popc(__ballot_sync(kFullWarp, valid && (key > target || (key == target && id < target_id))));
    }
    if (lane == 0 && rank < needed) output[kTopK - needed + rank] = target_id;
  }
  return true;
}

// One CTA owns the selection for a row, including exact refinement on overflow.
template <typename Length, int VectorsPerThread>
__global__ void fused_qsa_topk_kernel(const float* scores, int64_t row_stride,
                                      int64_t col_stride, const Length* lengths,
                                      int64_t length_stride, int cols, int* output) {
  int row = blockIdx.x;
  scores += row * row_stride;
  output += static_cast<int64_t>(row) * kTopK;
  int64_t frontier = lengths[row * length_stride];
  unsigned length = frontier <= 0 ? 0 : frontier >= cols ? cols : static_cast<unsigned>(frontier);
  int t = threadIdx.x;
  if (length <= kTopK) {
    if (t < kTopK) output[t] = t < length ? t : -1;
    return;
  }

  if (col_stride == 1 && (reinterpret_cast<uintptr_t>(scores) & 15u) == 0 &&
      length <= VectorsPerThread * kWaveColumns &&
      select_vector_row<VectorsPerThread>(scores, length, output)) return;
  __syncthreads();
  __shared__ Histogram hist;
  __shared__ int candidates[kCandidates];
  __shared__ unsigned candidate_keys[kCandidates];
  __shared__ int written, collected, ties;
  __shared__ unsigned minimum, maximum;
  if (t == 0) {
    written = collected = ties = 0;
    minimum = ~0u;
    maximum = 0;
  }
  __syncthreads();
  // Short rows are cheaper to histogram directly.
  int count = length >= 2 * kCandidates
                  ? collect_sampled_candidates(scores, col_stride, length, candidates,
                                               candidate_keys, &collected)
                  : 0;
  unsigned coarse = 0, local_min = ~0u, local_max = 0;
  int needed = kTopK;
  bool buffered = true;
  if (count == needed) {
    if (t < kTopK) output[t] = candidates[t];
    return;
  }
  if (count < needed || count > kCandidates) {
    // All lanes must finish reading the sampled count before resetting it.
    __syncthreads();
    if (t == 0) collected = 0;
    hist.clear();
    for (unsigned i = t; i < length; i += blockDim.x)
      atomicAdd(&hist.counts[coarse_bin(scores[i * col_stride])], 1);
    hist.select(kTopK);
    coarse = hist.cutoff;
    count = hist.equal;
    needed = hist.needed;
    const bool take_bucket = count == needed;
    buffered = count <= kCandidates;
    for (unsigned i = t; i < length; i += blockDim.x) {
      float value = scores[i * col_stride];
      unsigned bin = coarse_bin(value);
      if (bin > coarse || (take_bucket && bin == coarse)) {
        output[atomicAdd(&written, 1)] = i;
      } else if (bin == coarse) {
        if (buffered) {
          int slot = atomicAdd(&collected, 1);
          candidates[slot] = i;
          candidate_keys[slot] = ordered_key(value);
        } else {
          const unsigned key = ordered_key(value);
          local_min = min(local_min, key);
          local_max = max(local_max, key);
        }
      }
    }
    if (take_bucket) return;
  }

  // An overfull coarse bucket stays in the original score row. Rescan all its
  // members instead of truncating their IDs to the shared buffer capacity.
  if (!buffered) {
    atomicMin(&minimum, local_min);
    atomicMax(&maximum, local_max);
  }
  __syncthreads();
  int first_shift = 24;
  unsigned prefix = 0, mask = 0;
  if (!buffered) {
    if (minimum == maximum) {
      // Every cutoff candidate has the same FP32 key. Any needed IDs suffice.
      if (count == length) {
        if (t < kTopK) output[t] = t;
      } else {
        for (unsigned base = 0; base < length; base += blockDim.x) {
          unsigned i = base + t;
          if (i < length && coarse_bin(scores[i * col_stride]) == coarse) {
            int pos = atomicAdd(&ties, 1);
            if (pos < needed) output[kTopK - 1 - pos] = i;
          }
          __syncthreads();
          bool complete = ties >= needed;
          __syncthreads();
          if (complete) break;
        }
      }
      return;
    }
    first_shift -= 8 * (__clz(minimum ^ maximum) / 8);
    mask = first_shift == 24 ? 0 : ~0u << (first_shift + 8);
    prefix = minimum & mask;
  }
  unsigned scan_length = buffered ? count : length;
  bool take_prefix = false;
  for (int shift = first_shift; shift >= 0; shift -= 8) {
    hist.clear();
    for (unsigned j = t; j < scan_length; j += blockDim.x) {
      float value = buffered ? 0.0f : scores[j * col_stride];
      unsigned key = buffered ? candidate_keys[j] : ordered_key(value);
      if ((buffered || coarse_bin(value) == coarse) && (key & mask) == prefix)
        atomicAdd(&hist.counts[(key >> shift) & 255], 1);
    }
    hist.select(needed);
    prefix |= static_cast<unsigned>(hist.cutoff) << shift;
    mask |= 255u << shift;
    needed = hist.needed;
    take_prefix = hist.equal == needed;
    __syncthreads();  // All threads must consume the cutoff before the next pass.
    if (take_prefix) break;
  }
  for (unsigned j = t; j < scan_length; j += blockDim.x) {
    int i = buffered ? candidates[j] : j;
    float value = buffered ? 0.0f : scores[i * col_stride];
    if (!buffered && coarse_bin(value) != coarse) continue;
    unsigned key = (buffered ? candidate_keys[j] : ordered_key(value)) & mask;
    if (key > prefix || (take_prefix && key == prefix)) {
      output[atomicAdd(&written, 1)] = i;
    } else if (key == prefix) {
      int pos = atomicAdd(&ties, 1);
      if (pos < needed) output[kTopK - 1 - pos] = i;
    }
  }
}
}  // namespace

using tvm::ffi::TensorView;

void fused_qsa_topk(TensorView scores, TensorView lengths, TensorView output) {
  auto device = scores.device();
  auto stream = static_cast<hggcStream_t>(TVMFFIEnvGetStream(device.device_type, device.device_id));
  auto launch = [&](auto* frontiers, auto vectors_per_thread) {
    using Length = std::remove_cv_t<std::remove_pointer_t<decltype(frontiers)>>;
    fused_qsa_topk_kernel<Length, decltype(vectors_per_thread)::value>
        <<<scores.size(0), kThreads, 0, stream>>>(
            static_cast<const float*>(scores.data_ptr()), scores.stride(0), scores.stride(1),
            frontiers, lengths.stride(0), scores.size(1), static_cast<int*>(output.data_ptr()));
  };
  auto select_width = [&](auto* frontiers) {
    // The score tile width can include page padding beyond the row frontiers.
    if (scores.size(1) <= 8 * kWaveColumns)
      launch(frontiers, std::integral_constant<int, 8>{});
    else if (scores.size(1) <= 10 * kWaveColumns)
      launch(frontiers, std::integral_constant<int, 10>{});
    else
      launch(frontiers, std::integral_constant<int, 16>{});
  };
  if (lengths.dtype().bits == 64)
    select_width(static_cast<const int64_t*>(lengths.data_ptr()));
  else
    select_width(static_cast<const int32_t*>(lengths.data_ptr()));
  auto status = hggcGetLastError();
  TVM_FFI_ICHECK(status == hggcSuccess) << hggcGetErrorString(status);
}
TVM_FFI_DLL_EXPORT_TYPED_FUNC(fused_qsa_topk, fused_qsa_topk);
