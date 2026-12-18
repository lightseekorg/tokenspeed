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

// Fused TopK + TopP renorm. Picks one of three branches per row, but launches
// the same kernels every call so the host-side path is deterministic and
// CUDA-graph capturable. The two streams own disjoint rows, selected on device.

#include <cuda_runtime.h>
#include <cub/cub.cuh>
#include <cfloat>
#include <climits>
#include <cstdint>
#include <vector>

#include "air_top_p.cuh"
#include "air_topk_stable.cuh"
#include "fused_topk_topp.h"

namespace fused_topk_topp {

// PDL helper. B200 (sm_100) supports cudaLaunchAttributeProgrammaticStream
// Serialization — the next kernel can run its prologue (allocate resources,
// fetch args) in parallel with the previous kernel's epilogue. Saves a
// fraction of each launch's overhead. Used for every kernel in this pipeline
// when the runtime PDL toggle is enabled.
//
// A kernel launched this way may start before the preceding kernel's stores
// are visible, and a producer such as softmax signals launch completion while
// some of its threads are still storing. Every kernel launched here therefore
// calls cudaGridDependencySynchronize() before it touches global memory.
template <typename KernelFunc, typename... Args>
static inline void launchKernel(bool enable_pdl, KernelFunc kernel, dim3 grid, dim3 block,
                                size_t smem, cudaStream_t stream, Args... args) {
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config{};
    config.gridDim = grid;
    config.blockDim = block;
    config.dynamicSmemBytes = smem;
    config.stream = stream;
    config.attrs = enable_pdl ? attr : nullptr;
    config.numAttrs = enable_pdl ? 1 : 0;
    cudaLaunchKernelEx(&config, kernel, args...);
}

// In-place skip mode leaves greedy rows and rows that cut nothing as they are.
__device__ __forceinline__ bool isSkippedRow(int32_t k, float p, int32_t max_topk) {
    return k == 1 || (k > max_topk && p >= 1.0f);
}

// Normalization and writeback must own exactly the same rows.
__device__ __forceinline__ bool isTopPRow(int32_t k, float p, bool inPlaceSkip) {
    return k > K_TOPK_MAX && !(inPlaceSkip && p >= 1.0f);
}

struct alignas(16) Bounds {
    uint64_t safe;
    int k;
    int count;
};

__device__ __forceinline__ uint64_t rankKey(float x, int id) {
    return (uint64_t(nv::air_topk_stable::twiddle_in(x, false)) << 32) | unsigned(id);
}

// Disjoint stripes: even if the estimate misses every real winner, the
// kth nominee itself witnesses at least k distinct keys <= the safe bound.
__device__ void sampleBounds(const float* row, int len, int k, Bounds* bounds) {
    __shared__ uint64_t exchange[256];
    const int head = min(len, int(((16u - (reinterpret_cast<uintptr_t>(row) & 15u)) & 15u) >> 2));
    const auto* vec = reinterpret_cast<float4 const*>(row + head);
    const int n = (len - head) / 4;
    const int stripes = k > 64 ? 16 : 8;
    const int stride = max(256, n / stripes);
    uint64_t best = UINT64_MAX;
#pragma unroll
    for (int j = 0; j < stripes; ++j) {
        const int i = j * stride + threadIdx.x;
        if (i < n) {
            const float4 v = vec[i];
            const int id = head + 4 * i;
            const float vals[] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const uint64_t key = rankKey(vals[t], id + t);
                if (key < best) best = key;
            }
        }
    }
    const int tid = threadIdx.x;
#pragma unroll
    for (int width = 2; width <= 256; width *= 2) {
#pragma unroll
        for (int dist = width / 2; dist; dist /= 2) {
            uint64_t other;
            if (dist < 32) {
                other = __shfl_xor_sync(0xffffffff, best, dist);
            } else {
                exchange[tid] = best;
                __syncthreads();
                other = exchange[tid ^ dist];
                __syncthreads();
            }
            const bool low = bool(tid & width) == bool(tid & dist);
            if ((other < best) == low) best = other;
        }
    }
    if (threadIdx.x == k - 1) bounds->safe = best;
}

// Each tile belongs to one CTA. A key outside the tile's first
// K_TOPK_MAX cannot be in the row's top K, even on an all-equal row.
constexpr int Tile = 2048;
__host__ __device__ inline int capacity(int len) {
    return ((len - 1) / Tile + 1) * K_TOPK_MAX;
}

__device__ uint64_t cutoffKey(const uint64_t* keys, int count, int k) {
    if (count <= k) return UINT64_MAX;
    const int tid = threadIdx.x;
    using Scan = cub::BlockScan<int, 256>;
    __shared__ typename Scan::TempStorage tmp;
    __shared__ int hist[256], rank;
    __shared__ uint64_t prefix;
    __shared__ bool done;
    if (tid == 0) {
        prefix = 0;
        rank = k;
        done = false;
    }
    __syncthreads();
    uint64_t mask = 0;
    for (int shift = 56; shift >= 0 && !done; shift -= 8) {
        const uint64_t target = prefix;
        const int need = rank;
        hist[tid] = 0;
        __syncthreads();
        for (int i = tid; i < count; i += 256) {
            const uint64_t key = keys[i];
            if ((key & mask) == target) atomicAdd(hist + ((key >> shift) & 255), 1);
        }
        __syncthreads();
        const int hits = hist[tid];
        int before;
        Scan(tmp).ExclusiveSum(hits, before);
        if (before < need && before + hits >= need) {
            prefix = target | (uint64_t(tid) << shift);
            rank = need - before;
            done = before + hits == need;
        }
        mask |= uint64_t(255) << shift;
        __syncthreads();
    }
    return prefix | ~mask;
}

// Use vector stores only when this output tile is naturally aligned.
__device__ void clearTile(float* dst, int n) {
    if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0 && n % 4 == 0) {
        auto* vec = reinterpret_cast<float4*>(dst);
        for (int i = threadIdx.x; i < n / 4; i += 256)
            vec[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    } else {
        for (int i = threadIdx.x; i < n; i += 256) dst[i] = 0.f;
    }
}

// The tile buffer covers the worst case. Only overflowing tiles need
// local refinement. The append order is irrelevant: IDs break all ties.
__device__ void compactTile(const float* probs, Bounds* b, uint64_t* keys, int len, int base,
                            float* clear) {
    const int n = min(Tile, len - base);
    const uint64_t safe = b->safe;
    __shared__ uint64_t tileKeys[Tile];
    __shared__ int size;
    if (!threadIdx.x) size = 0;
    __syncthreads();
    auto collect = [=](float x, int id) {
        const uint64_t key = rankKey(x, base + id);
        if (key <= safe) tileKeys[atomicAdd(&size, 1)] = key;
    };
    const float* src = probs + size_t(blockIdx.y) * len + base;
    // Issue both independent loads before any divergent candidate stores.
    if (n == Tile && !(reinterpret_cast<uintptr_t>(src) & 15u)) {
        const auto* vec = reinterpret_cast<const float4*>(src);
        const float4 a = vec[threadIdx.x];
        const float4 b4 = vec[threadIdx.x + 256];
        if (clear) clearTile(clear + base, Tile);
        const int i = threadIdx.x * 4;
        collect(a.x, i);
        collect(a.y, i + 1);
        collect(a.z, i + 2);
        collect(a.w, i + 3);
        collect(b4.x, i + 1024);
        collect(b4.y, i + 1025);
        collect(b4.z, i + 1026);
        collect(b4.w, i + 1027);
    } else {
        nv::air_topk_stable::vectorized_process(threadIdx.x, blockDim.x, src, n, collect);
        if (clear) clearTile(clear + base, n);
    }
    __syncthreads();
    const int count = size;
    if (!count) return;
    const uint64_t cutoff = cutoffKey(tileKeys, count, K_TOPK_MAX);
    const int cap = capacity(len);
    keys += size_t(blockIdx.y) * cap;
    for (int i = threadIdx.x; i < count; i += 256) {
        const uint64_t key = tileKeys[i];
        if (key <= cutoff) keys[atomicAdd(&b->count, 1)] = key;
    }
}

__global__ void compactKeys(const float* probs, Bounds* bounds, uint64_t* keys, int len,
                            float* clear) {
    cudaGridDependencySynchronize();
    Bounds* b = bounds + blockIdx.y;
    if (clear) clear += size_t(blockIdx.y) * len;
    if (!b->k) return;
    for (int tile = blockIdx.x; tile < capacity(len) / K_TOPK_MAX; tile += gridDim.x) {
        compactTile(probs, b, keys, len, tile * Tile, clear);
        __syncthreads();  // Release tile storage only after all readers are done.
    }
}

// Refine only the compact list. The packed ID breaks ties.
__global__ void selectKeys(const Bounds* bounds, const uint64_t* keys, int len,
                           float* values, int* indices) {
    cudaGridDependencySynchronize();
    const int row = blockIdx.x;
    const Bounds b = bounds[row];
    if (!b.k) return;
    keys += size_t(row) * capacity(len);
    values += size_t(row) * K_TOPK_MAX;
    indices += size_t(row) * K_TOPK_MAX;
    auto write = [=](int i, uint64_t key) {
        values[i] = nv::air_topk_stable::twiddle_out<float>(unsigned(key >> 32), false);
        indices[i] = int(unsigned(key));
    };
    const int tid = threadIdx.x;
    const int count = b.count;
    __shared__ int written;
    __shared__ uint64_t cache[2048];
    if (!tid) written = 0;
    if (count <= 2048) {
        for (int i = tid; i < count; i += 256) cache[i] = keys[i];
        keys = cache;
    }
    __syncthreads();
    const uint64_t cutoff = cutoffKey(keys, count, b.k);
    for (int i = tid; i < count; i += 256) {
        const uint64_t key = keys[i];
        if (key <= cutoff) write(atomicAdd(&written, 1), key);
    }
}

// Initialize the bounds, candidate counters and top-p state together.
//
// Block layout: dim3(batch_size) × dim3(256). Each block handles one row.
template <typename T, int NUM_TOPP_BUCKETS>
__launch_bounds__(256) __global__ void unifiedInitKernel(
    Bounds* topk_counters,
    air_top_p::Counter<T>* topp_counters,
    air_top_p::HisT<T>* topp_histograms,
    air_top_p::IdxT* topp_count_histograms,
    int batch_size,
    int vocab_size,
    T const* __restrict__ probs,
    float const* __restrict__ top_p_arr,
    int32_t const* __restrict__ top_k_arr,
    int32_t max_topk,
    bool in_place_skip) {
    // Wait for both the per-row parameters and the sampled probabilities.
    cudaGridDependencySynchronize();
    int const b = blockIdx.x;
    if (b >= batch_size) return;
    int32_t const k = top_k_arr[b];
    float const p = top_p_arr[b];
    bool const skipped = in_place_skip && isSkippedRow(k, p, max_topk);
    bool const topp_active = (k > max_topk) && !skipped;

    const int row_k = min(vocab_size, max(1, k));
    auto* tkc = topk_counters + b;
    if (threadIdx.x == 0) {
        tkc->k = (topp_active || skipped) ? 0 : row_k;
        tkc->count = 0;
    }

    // Set topp counter fields (thread 0).
    if (threadIdx.x == 0) {
        auto* tpc = topp_counters + b;
        tpc->in = probs + static_cast<size_t>(b) * vocab_size;
        tpc->oriLen = vocab_size;
        // Apply uses threshold zero for P >= 1 and still renormalizes the row.
        // Skip only the unused top-p radix work; retain the top-k skip routing.
        tpc->len = (topp_active && p < 1.0f) ? vocab_size : 0;
        tpc->previousLen = vocab_size;
        tpc->p = topp_active ? p : 0.0f;
        tpc->sum = 0;
        tpc->kthValueBits = 0;
        tpc->finishedBlockCnt = 0;
        tpc->filterCnt = 0;
    }

    // A skipped row needs neither a bound nor a Top-P histogram.
    if (skipped) return;

    if (!topp_active) {
        sampleBounds(probs + static_cast<size_t>(b) * vocab_size, vocab_size, row_k, tkc);
        return;
    }

    // Zero topp histograms (per row).
    air_top_p::HisT<T>* tp_hist =
        topp_histograms + static_cast<size_t>(b) * NUM_TOPP_BUCKETS;
    air_top_p::IdxT* tp_cnt_hist =
        topp_count_histograms + static_cast<size_t>(b) * NUM_TOPP_BUCKETS;
    for (int i = threadIdx.x; i < NUM_TOPP_BUCKETS; i += blockDim.x) {
        tp_hist[i] = 0;
        tp_cnt_hist[i] = 0;
    }
}

static size_t airTopKWorkspaceBytes(int batchSize, int vocabSize) {
    return size_t(batchSize) * (sizeof(Bounds) + sizeof(uint64_t) * capacity(vocabSize));
}

// Workspace layout (all 256B-aligned):
//   [airTopkWS] [topKVals: bs*K_TOPK_MAX float] [topKIdx: bs*K_TOPK_MAX int32]
//   [airTopPWS] (includes its own counters + histograms + buf1 + buf2)
size_t getWorkspaceSize(SizeType32 batchSize, SizeType32 vocabSize) {
    std::vector<size_t> sizes = {
        airTopKWorkspaceBytes(batchSize, vocabSize),
        sizeof(float) * static_cast<size_t>(batchSize) * K_TOPK_MAX,
        sizeof(int32_t) * static_cast<size_t>(batchSize) * K_TOPK_MAX,
        air_top_p::getWorkspaceBytes<float>(batchSize, vocabSize),
    };
    return nv::calc_aligned_size(sizes);
}

// Only Top-K rows scatter into the output cleared during compaction.
template <int BLOCK_SIZE, int ITEMS_PER_THREAD, bool IN_PLACE>
__launch_bounds__(BLOCK_SIZE) __global__ void applyKernel(
    float const* __restrict__ top_k_vals, int32_t const* __restrict__ top_k_idx,
    int32_t const* __restrict__ top_ks, float const* __restrict__ top_ps,
    float* __restrict__ out_probs, int32_t vocab_size) {
    cudaGridDependencySynchronize();
    constexpr int MAX_K = BLOCK_SIZE * ITEMS_PER_THREAD;
    const int b = blockIdx.x;
    const int k_raw = top_ks[b];
    if (k_raw > MAX_K || (IN_PLACE && k_raw == 1)) return;
    const float p = top_ps[b];

    // Packed (val ↓, idx ↑) uint64 sort. Upper 32 bits = twiddle_in(val, false)
    // so ascending uint order == descending val order; lower 32 bits = idx so
    // ties on val break by smaller idx first. This makes the sort tie-break
    // deterministic (matches baseline `is_deterministic=True`), independent
    // of how the candidate writes were ordered.
    using BlockRadixSort = cub::BlockRadixSort<uint64_t, BLOCK_SIZE, ITEMS_PER_THREAD,
                                                cub::NullType, /*RADIX_BITS=*/6>;
    using BlockScan = cub::BlockScan<float, BLOCK_SIZE>;

    __shared__ union {
        typename BlockRadixSort::TempStorage sort;
        typename BlockScan::TempStorage scan;
    } temp_storage;

    // ── Mode 3.1 / 3.3: top-K (post-process for top-P) ──────────────────
    const int k = min(vocab_size, max(1, k_raw));

    __shared__ float s_vals[MAX_K];
    __shared__ int32_t s_idx[MAX_K];
    __shared__ float s_cumsum[MAX_K];
    __shared__ int s_cutoff_j;
    __shared__ float s_inv_factor;

    if constexpr (IN_PLACE) {
        // In place: clear the row (the sort's barriers order the scatter after it).
        float* row = out_probs + static_cast<size_t>(b) * vocab_size;
        const int head = min(
            static_cast<int>(((16u - (reinterpret_cast<uintptr_t>(row) & 15u)) & 15u) >> 2),
            vocab_size);
        const int vec_count = (vocab_size - head) >> 2;
        const int tail_start = head + vec_count * 4;
        if (static_cast<int>(threadIdx.x) < head) row[threadIdx.x] = 0.0f;
        float4* row_v = reinterpret_cast<float4*>(row + head);
        for (int i = threadIdx.x; i < vec_count; i += BLOCK_SIZE) {
            row_v[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        if (tail_start + static_cast<int>(threadIdx.x) < vocab_size) {
            row[tail_start + threadIdx.x] = 0.0f;
        }
    }

    // Build packed keys, sort ascending → descending val, ascending idx on ties.
    uint64_t t_keys[ITEMS_PER_THREAD];
    const size_t row_base = static_cast<size_t>(b) * MAX_K;
#pragma unroll
    for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
        const int pos = threadIdx.x * ITEMS_PER_THREAD + i;
        float val;
        int32_t idx;
        if (pos < k) {
            val = top_k_vals[row_base + pos];
            idx = top_k_idx[row_base + pos];
        } else {
            val = -FLT_MAX;
            idx = INT32_MAX;
        }
        uint32_t v_bits = nv::air_topk_stable::twiddle_in<float>(val, /*select_min=*/false);
        t_keys[i] = (static_cast<uint64_t>(v_bits) << 32) | static_cast<uint32_t>(idx);
    }

    BlockRadixSort(temp_storage.sort).Sort(t_keys);
    __syncthreads();

    // Unpack into thread-local t_vals (for the upcoming BlockScan) and
    // mirror to smem so the scatter step can read by sorted position.
    float t_vals[ITEMS_PER_THREAD];
#pragma unroll
    for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
        const uint64_t key = t_keys[i];
        const uint32_t v_bits = static_cast<uint32_t>(key >> 32);
        const int32_t idx = static_cast<int32_t>(static_cast<uint32_t>(key));
        const float val =
            nv::air_topk_stable::twiddle_out<float>(v_bits, /*select_min=*/false);
        t_vals[i] = val;
        const int pos = threadIdx.x * ITEMS_PER_THREAD + i;
        s_vals[pos] = val;
        s_idx[pos] = idx;
    }

    float t_scan[ITEMS_PER_THREAD];
#pragma unroll
    for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
        const int pos = threadIdx.x * ITEMS_PER_THREAD + i;
        t_scan[i] = (pos < k) ? t_vals[i] : 0.0f;
    }
    __syncthreads();
    BlockScan(temp_storage.scan).InclusiveSum(t_scan, t_scan);
    __syncthreads();

#pragma unroll
    for (int i = 0; i < ITEMS_PER_THREAD; ++i) {
        const int pos = threadIdx.x * ITEMS_PER_THREAD + i;
        s_cumsum[pos] = t_scan[i];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        const float sum_topk = s_cumsum[k - 1];
        const float threshold = p * sum_topk;
        int j = k - 1;
        // P >= 1 means no top-P truncation: keep the whole top-K prefix. Scanning the
        // FP32 prefix sums against the FP32 total would stop as soon as the running sum
        // reaches the total, dropping tail tokens whose probability is below the total's
        // ulp although they belong to the kept set.
        if (p < 1.0f) {
            for (int i = 0; i < k; ++i) {
                if (s_cumsum[i] >= threshold) {
                    j = i;
                    break;
                }
            }
        }
        s_cutoff_j = j;
        const float denom = s_cumsum[j];
        s_inv_factor = (denom > 1e-30f) ? 1.0f / denom : 0.0f;
    }
    __syncthreads();

    const int cutoff = s_cutoff_j;
    const float inv = s_inv_factor;
    float* out_row = out_probs + static_cast<size_t>(b) * vocab_size;
    for (int i = threadIdx.x; i <= cutoff; i += BLOCK_SIZE) {
        const int idx = s_idx[i];
        if (static_cast<unsigned>(idx) < static_cast<unsigned>(vocab_size)) {
            out_row[idx] = s_vals[i] * inv;
        }
    }
}

// Keep the original 128-thread FP32 reduction tree and per-thread order.
// A zero bit proves a whole warp of vectors is below the final threshold.
// Budget up to 64 registers/thread for the eight independent float4 loads.
__launch_bounds__(128, 8) __global__ void normalizeTopP(
    const float* __restrict__ probs, const int* ks, const float* ps,
    air_top_p::Counter<float>* __restrict__ topp_counters, int vocab_size, bool inPlaceSkip) {
    cudaGridDependencySynchronize();
    constexpr int BLOCK_SIZE = 128;
    constexpr int vectors = air_top_p::VECTORS_PER_WORD;
    constexpr int steps = vectors / BLOCK_SIZE;
    static_assert(steps == 8);
    using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;
    __shared__ BlockReduce::TempStorage storage;
    const int b = blockIdx.x;
    const float p = ps[b];
    if (!isTopPRow(ks[b], p, inPlaceSkip)) return;
    auto& counter = topp_counters[b];
    const float threshold =
        p >= 1.0f ? 0.0f : air_top_p::twiddleOut<float>(counter.kthValueBits, false);
    const auto* row = probs + size_t(b) * vocab_size;
    const int head = min(vocab_size, int(((-reinterpret_cast<uintptr_t>(row)) & 15u) / 4));
    const int n = (vocab_size - head) / 4;
    float sum = 0;
    auto add = [&](float x) {
        if (x >= threshold) sum += x;
    };
    auto add4 = [&](float4 x) {
        add(x.x);
        add(x.y);
        add(x.z);
        add(x.w);
    };
    if (threadIdx.x < head) add(row[threadIdx.x]);
    const auto* vec = reinterpret_cast<const float4*>(row + head);
    const int words = n / vectors;
    const int lane = threadIdx.x & 31;
    // Prefetch 32 words per warp. Its eight successive loads correspond
    // to every fourth bit of a word. Do not consult a mask for uncut
    // or unaligned rows, or for the incomplete word at the end.
    const unsigned warpBits = 0x11111111u << (threadIdx.x / 32);
    for (int outer = 0; outer < words; outer += 32) {
        const int word = outer + lane;
        const unsigned mask =
            head == 0 && p < 1.f && word < words ? counter.activeGroups[word] : ~0u;
        for (int w = outer; w < min(outer + 32, words); ++w) {
            const unsigned bits = __shfl_sync(0xffffffff, mask, w % 32);
            if (!(bits & warpBits)) continue;
            float4 values[steps];
#pragma unroll
            for (int j = 0; j < steps; ++j) {
                values[j] = vec[w * vectors + j * BLOCK_SIZE + threadIdx.x];
            }
#pragma unroll
            for (int j = 0; j < steps; ++j) add4(values[j]);
        }
    }
    for (int i = words * vectors + threadIdx.x; i < n; i += BLOCK_SIZE) add4(vec[i]);
    const size_t tail = size_t(head) + n * 4 + threadIdx.x;
    if (tail < vocab_size) add(row[tail]);
    float total = BlockReduce(storage).Sum(sum);
    if (threadIdx.x == 0) {
        counter.inv = total > 1e-30f ? 1.0f / total : 0.0f;
        counter.threshold = threshold;
    }
}

// Every output element has one writer. Cold groups need a store but no load.
template <bool Aligned, bool InPlace>
__global__ void writeTopP(const float* probs, float* out, int len, const int* ks,
                          const float* ps, const air_top_p::Counter<float>* counters) {
    cudaGridDependencySynchronize();
    const int row = blockIdx.y;
    if (!isTopPRow(ks[row], ps[row], InPlace)) return;
    const float threshold = counters[row].threshold, inv = counters[row].inv;
    auto* dst = out + size_t(row) * len;
    const auto* src = InPlace ? dst : probs + size_t(row) * len;
    auto scale = [&](float x) { return x >= threshold ? x * inv : 0.f; };
    const unsigned start = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned stride = blockDim.x * gridDim.x;
    if constexpr (Aligned) {
        auto* out4 = reinterpret_cast<float4*>(dst);
        for (unsigned i = start; i < len / 4; i += stride) {
            const unsigned word = i / air_top_p::VECTORS_PER_WORD;
            if (ps[row] < 1.f && word < len / air_top_p::VALUES_PER_WORD &&
                !(counters[row].activeGroups[word] & (1u << ((i / 32) % 32)))) {
                out4[i] = make_float4(0, 0, 0, 0);
                continue;
            }
            const float4 x = reinterpret_cast<const float4*>(src)[i];
            out4[i] = make_float4(scale(x.x), scale(x.y), scale(x.z), scale(x.w));
        }
    } else {
        for (size_t i = start; i < len; i += stride) dst[i] = scale(src[i]);
    }
}

void invokeFusedTopKTopP(float const* probs, SizeType32 const* topKs, float const* topPs,
                        float* outProbs, void* workspace, SizeType32 batchSize,
                        SizeType32 vocabSize, cudaStream_t mainStream,
                        cudaStream_t memsetStream, bool enable_pdl, bool inPlaceSkip) {
    // ── Workspace partitioning ──────────────────────────────────────────────
    size_t airTopkWS = airTopKWorkspaceBytes(batchSize, vocabSize);
    std::vector<size_t> sizes = {
        airTopkWS,
        sizeof(float) * static_cast<size_t>(batchSize) * K_TOPK_MAX,
        sizeof(int32_t) * static_cast<size_t>(batchSize) * K_TOPK_MAX,
        air_top_p::getWorkspaceBytes<float>(batchSize, vocabSize),
    };
    auto ptrs = nv::calc_aligned_pointers(workspace, sizes);
    void* topkWS = ptrs[0];
    float* topKVals = static_cast<float*>(ptrs[1]);
    int32_t* topKIdx = static_cast<int32_t*>(ptrs[2]);
    void* toppWS = ptrs[3];

    const cudaStream_t msStream = memsetStream ? memsetStream : mainStream;
    const bool sideStreamActive = memsetStream && memsetStream != mainStream;

    auto* bounds = static_cast<Bounds*>(topkWS);
    auto* candidates = reinterpret_cast<uint64_t*>(bounds + batchSize);
    air_top_p::Counter<float>* toppCounters = nullptr;
    air_top_p::HisT<float>* toppHistograms = nullptr;
    air_top_p::IdxT* toppCountHistograms = nullptr;
    float* toppBuf1 = nullptr;
    float* toppBuf2 = nullptr;
    air_top_p::resolveWorkspace<float>(batchSize, vocabSize, toppWS, toppCounters,
                                       toppHistograms, toppCountHistograms, toppBuf1, toppBuf2);

    launchKernel(enable_pdl,
                 unifiedInitKernel<float, air_top_p::NUM_BUCKETS>,
                 dim3(batchSize), dim3(256), 0, mainStream, bounds,
                 toppCounters, toppHistograms, toppCountHistograms, batchSize, vocabSize, probs,
                 topPs, topKs, K_TOPK_MAX, inPlaceSkip);

    // The side stream owns the entire Top-P-only row, including writeback.
    // Neither stream reads the other stream's rows after initialization.
    if (sideStreamActive) {
        cudaEvent_t initEvent;
        cudaEventCreateWithFlags(&initEvent, cudaEventDisableTiming);
        cudaEventRecord(initEvent, mainStream);
        cudaStreamWaitEvent(msStream, initEvent, 0);
        cudaEventDestroy(initEvent);
    }
    air_top_p::launchRadixOnly<float>(toppCounters, toppHistograms, toppCountHistograms,
                                      toppBuf1, toppBuf2, batchSize, vocabSize, msStream,
                                      enable_pdl);

    launchKernel(enable_pdl, normalizeTopP, dim3(batchSize), dim3(128), 0, msStream,
                 probs, topKs, topPs, toppCounters, vocabSize, inPlaceSkip);

    // Bound skipped CTA launches without serializing narrow batches.
    const int tiles = capacity(vocabSize) / K_TOPK_MAX;
    const int blocks = std::min(tiles, std::max((tiles + 7) / 8, 1 + 2047 / batchSize));
    const bool rowsAligned = (reinterpret_cast<uintptr_t>(probs) & 0xFu) == 0 &&
                             (reinterpret_cast<uintptr_t>(outProbs) & 0xFu) == 0 &&
                             (vocabSize % 4 == 0);
    auto writeFn = inPlaceSkip ? (rowsAligned ? writeTopP<true, true> : writeTopP<false, true>)
                               : (rowsAligned ? writeTopP<true, false> : writeTopP<false, false>);
    launchKernel(enable_pdl, writeFn, dim3(blocks, batchSize), dim3(256), 0, msStream,
                 probs, outProbs, vocabSize, topKs, topPs, toppCounters);

    launchKernel(enable_pdl, compactKeys, dim3(blocks, batchSize), dim3(256), 0, mainStream,
                 probs, bounds, candidates, vocabSize, inPlaceSkip ? nullptr : outProbs);
    launchKernel(enable_pdl, selectKeys, dim3(batchSize), dim3(256), 0, mainStream,
                 bounds, candidates, vocabSize, topKVals, topKIdx);

    auto applyFn = inPlaceSkip ? applyKernel<128, 1, true> : applyKernel<128, 1, false>;
    launchKernel(enable_pdl, applyFn, dim3(batchSize), dim3(128), 0, mainStream,
                 topKVals, topKIdx, topKs, topPs, outProbs, vocabSize);

    // Publish all rows to consumers on the main stream.
    if (sideStreamActive) {
        cudaEvent_t evt;
        cudaEventCreateWithFlags(&evt, cudaEventDisableTiming);
        cudaEventRecord(evt, msStream);
        cudaStreamWaitEvent(mainStream, evt, 0);
        cudaEventDestroy(evt);
    }
}

}  // namespace fused_topk_topp
