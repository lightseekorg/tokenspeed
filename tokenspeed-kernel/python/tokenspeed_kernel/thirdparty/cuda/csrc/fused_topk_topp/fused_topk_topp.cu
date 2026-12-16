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
// CUDA-graph capturable. Per-row dispatch happens inside the apply kernel via
// topKs[row].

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
    const bool active = b->k != 0;
    if (!active && !clear) return;
    for (int tile = blockIdx.x; tile < capacity(len) / K_TOPK_MAX; tile += gridDim.x) {
        if (!active) {
            clearTile(clear + tile * Tile, min(Tile, len - tile * Tile));
            continue;
        }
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
        tpc->totalSum = 0.0f;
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

// Per-row apply kernel — branches on top_k[row]:
//   K_eff <= MAX_K → mode 3.1 / 3.3: sort the K top values, find min(K, P)
//     cutoff, scatter renormalized values into outProbs[row].
//   K_eff >  MAX_K → mode 3.2: use the top-p threshold left in the
//     air_top_p counter, scan the row, renormalize, write outProbs[row].
//
// outProbs is pre-zeroed by the compaction grid — both
// branches write only the kept positions.
// ROWS_ALIGNED: the caller guarantees every row base of `probs`/`out_probs` is
// 16B-aligned (both bases 16B-aligned and vocab_size % 4 == 0), so the top-p
// V-scan can use float4 loads/stores with no peel. Decided host-side in
// invokeFusedTopKTopP; see the mode 3.2 branch.
// IN_PLACE: probs is unused (__restrict__ holds); cut rows write their zeros, skipped rows exit.
template <int BLOCK_SIZE, int ITEMS_PER_THREAD, bool ROWS_ALIGNED, bool IN_PLACE>
__launch_bounds__(BLOCK_SIZE) __global__ void applyKernel(
    float const* __restrict__ probs,
    float const* __restrict__ top_k_vals,
    int32_t const* __restrict__ top_k_idx,
    int32_t const* __restrict__ top_ks,
    float const* __restrict__ top_ps,
    air_top_p::Counter<float>* __restrict__ topp_counters,
    float* __restrict__ out_probs,
    int32_t vocab_size,
    int32_t max_k,
    bool enable_pdl) {
    // PDL: wait for preceding stream work before reading top-k outputs.
    if (enable_pdl) {
        cudaGridDependencySynchronize();
    }

    constexpr int MAX_K = BLOCK_SIZE * ITEMS_PER_THREAD;
    const int b = blockIdx.x;
    const int32_t k_raw = top_ks[b];
    const float p = top_ps[b];
    if constexpr (IN_PLACE) {
        if (isSkippedRow(k_raw, p, max_k)) return;
    }

    // Packed (val ↓, idx ↑) uint64 sort. Upper 32 bits = twiddle_in(val, false)
    // so ascending uint order == descending val order; lower 32 bits = idx so
    // ties on val break by smaller idx first. This makes the sort tie-break
    // deterministic (matches baseline `is_deterministic=True`), independent
    // of how air_topk_stable's strictly-greater branch happened to order tied
    // items via atomicAdd. The smem footprint matches what the dummy uint64
    // pad used to provide, so SM occupancy is unchanged (still 1 block/SM,
    // which mode 3.2's V-scan needs to keep HBM bandwidth).
    using BlockRadixSort = cub::BlockRadixSort<uint64_t, BLOCK_SIZE, ITEMS_PER_THREAD,
                                                cub::NullType, /*RADIX_BITS=*/6>;
    using BlockScan = cub::BlockScan<float, BLOCK_SIZE>;
    using BlockReduce = cub::BlockReduce<float, BLOCK_SIZE>;

    __shared__ union {
        typename BlockRadixSort::TempStorage sort;
        typename BlockScan::TempStorage scan;
        typename BlockReduce::TempStorage reduce;
    } temp_storage;

    if (k_raw <= max_k) {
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
        const size_t row_base = static_cast<size_t>(b) * max_k;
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
    } else {
        // ── Mode 3.2: top-P only (radix top-p threshold) ────────────────────
        // Vectorized V-scan with float4: each thread reads 16B per iteration,
        // 4x fewer transactions than scalar. A float4 access must be naturally
        // aligned, and a 16B-aligned row base is NOT guaranteed:
        //   1. `probs`/`out_probs` may be views whose data_ptr is only 4B-aligned
        //      (any slice or offset gather off a larger buffer), and
        //   2. vocab_size % 4 != 0 pushes every row b >= 1 off a 16B boundary
        //      even when the base allocation is 256B-aligned.
        // Either one used to fault with "misaligned address".
        //
        // Whether any row can be unaligned is a property of the launch (base
        // pointers + vocab_size), so the host picks the instantiation and
        // ROWS_ALIGNED is a compile-time constant here. Keeping it compile-time
        // matters: a runtime branch leaves the unaligned code in the aligned
        // path's register footprint and costs ~2.5% occupancy even on rows that
        // never execute it.
        // P >= 1 means no top-P truncation: every value survives (threshold 0 keeps all
        // non-negative probabilities and leaves exact zeros at zero). The radix threshold
        // is only meaningful for P < 1; at P = 1 its FP32 mass accounting can select a
        // value above the smallest probabilities and drop them from the support.
        const float threshold =
            (p >= 1.0f)
                ? 0.0f
                : air_top_p::twiddleOut<float>(topp_counters[b].kthValueBits, false);

        float const* in_row = (IN_PLACE ? out_probs : probs) + static_cast<size_t>(b) * vocab_size;
        float* out_row = out_probs + static_cast<size_t>(b) * vocab_size;

        if constexpr (ROWS_ALIGNED) {
            // Every row base is 16B-aligned and in phase: no peel, no tail.
            const int vec_count = vocab_size >> 2;
            float4 const* in_row_v = reinterpret_cast<float4 const*>(in_row);
            float4* out_row_v = reinterpret_cast<float4*>(out_row);

            float thread_sum = 0.0f;
            // Expose independent loads while keeping each thread's addition order.
#pragma unroll 8
            for (int i = threadIdx.x; i < vec_count; i += BLOCK_SIZE) {
                float4 v4 = in_row_v[i];
                if (v4.x >= threshold) thread_sum += v4.x;
                if (v4.y >= threshold) thread_sum += v4.y;
                if (v4.z >= threshold) thread_sum += v4.z;
                if (v4.w >= threshold) thread_sum += v4.w;
            }
            float row_sum = BlockReduce(temp_storage.reduce).Sum(thread_sum);

            __shared__ float s_inv;
            if (threadIdx.x == 0) {
                s_inv = (row_sum > 1e-30f) ? (1.0f / row_sum) : 0.0f;
            }
            __syncthreads();
            const float inv = s_inv;

            // Only write the float4 if at least one lane is non-zero -- keeps the
            // write traffic ~ kept positions x 4B in the common sharp-distribution
            // case (most float4s have all 4 lanes below threshold and stay at
            // the zeros written by the compaction grid).
            for (int i = threadIdx.x; i < vec_count; i += BLOCK_SIZE) {
                float4 v4 = in_row_v[i];
                float4 o4;
                o4.x = (v4.x >= threshold) ? v4.x * inv : 0.0f;
                o4.y = (v4.y >= threshold) ? v4.y * inv : 0.0f;
                o4.z = (v4.z >= threshold) ? v4.z * inv : 0.0f;
                o4.w = (v4.w >= threshold) ? v4.w * inv : 0.0f;
                if (IN_PLACE || o4.x != 0.0f || o4.y != 0.0f || o4.z != 0.0f || o4.w != 0.0f) {
                    out_row_v[i] = o4;
                }
            }
        } else {
            // Some row may be unaligned. Rather than drop the whole row to a
            // scalar loop (measured ~2x slower on this kernel -- the two V x 4B
            // read passes dominate it, and with one block per row the slowest row
            // gates the launch), peel it: a scalar prologue of 0-3 floats walks
            // `in_row` up to a 16B boundary, the bulk stays vectorized, and a
            // scalar tail finishes. Unaligned rows keep full read bandwidth.
            const uintptr_t in_addr = reinterpret_cast<uintptr_t>(in_row);
            const uintptr_t out_addr = reinterpret_cast<uintptr_t>(out_row);

            // A float tensor is always 4B-aligned; if that ever fails, the row
            // cannot be vectorized at all -- peel all of it.
            const bool elem_aligned = ((in_addr | out_addr) & 0x3u) == 0;
            const int head_want =
                elem_aligned ? static_cast<int>(((16u - (in_addr & 15u)) & 15u) >> 2)
                             : vocab_size;
            const int head_end = min(head_want, vocab_size);       // end of prologue
            const int vec_count = (vocab_size - head_end) >> 2;    // # of float4 lanes
            const int tail_start = head_end + vec_count * 4;       // start of tail

            // Stores can only ride along when `out_row` shares `in_row`'s 16B
            // phase; otherwise no single peel aligns both. Then keep the
            // vectorized loads and write kept lanes scalar (writes are sparse).
            const bool store_vec = elem_aligned && ((in_addr ^ out_addr) & 15u) == 0;

            float4 const* in_row_v =
                reinterpret_cast<float4 const*>(in_row + head_end);
            float4* out_row_v = reinterpret_cast<float4*>(out_row + head_end);

            float thread_sum = 0.0f;
            for (int i = threadIdx.x; i < head_end; i += BLOCK_SIZE) {
                float v = in_row[i];
                if (v >= threshold) thread_sum += v;
            }
            for (int i = threadIdx.x; i < vec_count; i += BLOCK_SIZE) {
                float4 v4 = in_row_v[i];
                if (v4.x >= threshold) thread_sum += v4.x;
                if (v4.y >= threshold) thread_sum += v4.y;
                if (v4.z >= threshold) thread_sum += v4.z;
                if (v4.w >= threshold) thread_sum += v4.w;
            }
            for (int i = tail_start + threadIdx.x; i < vocab_size; i += BLOCK_SIZE) {
                float v = in_row[i];
                if (v >= threshold) thread_sum += v;
            }
            float row_sum = BlockReduce(temp_storage.reduce).Sum(thread_sum);

            __shared__ float s_inv;
            if (threadIdx.x == 0) {
                s_inv = (row_sum > 1e-30f) ? (1.0f / row_sum) : 0.0f;
            }
            __syncthreads();
            const float inv = s_inv;

            for (int i = threadIdx.x; i < head_end; i += BLOCK_SIZE) {
                float v = in_row[i];
                if (IN_PLACE || v >= threshold) out_row[i] = (v >= threshold) ? v * inv : 0.0f;
            }
            for (int i = threadIdx.x; i < vec_count; i += BLOCK_SIZE) {
                float4 v4 = in_row_v[i];
                float4 o4;
                o4.x = (v4.x >= threshold) ? v4.x * inv : 0.0f;
                o4.y = (v4.y >= threshold) ? v4.y * inv : 0.0f;
                o4.z = (v4.z >= threshold) ? v4.z * inv : 0.0f;
                o4.w = (v4.w >= threshold) ? v4.w * inv : 0.0f;
                if (IN_PLACE || o4.x != 0.0f || o4.y != 0.0f || o4.z != 0.0f || o4.w != 0.0f) {
                    if (store_vec) {
                        out_row_v[i] = o4;
                    } else {
                        // Out of place only: in place, in_row == out_row (store_vec).
                        float* o = out_row + head_end + i * 4;
                        if (o4.x != 0.0f) o[0] = o4.x;
                        if (o4.y != 0.0f) o[1] = o4.y;
                        if (o4.z != 0.0f) o[2] = o4.z;
                        if (o4.w != 0.0f) o[3] = o4.w;
                    }
                }
            }
            for (int i = tail_start + threadIdx.x; i < vocab_size; i += BLOCK_SIZE) {
                float v = in_row[i];
                if (IN_PLACE || v >= threshold) out_row[i] = (v >= threshold) ? v * inv : 0.0f;
            }
        }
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

    // ── Stage 2 on side stream (parallel with stage 1 on main) ──────────────
    // Run the Top-P radix on the side stream so it overlaps with Top-K
    // compaction and selection. After both finish, the apply kernel runs on
    // the main stream after a stream-event sync. The side stream has to wait
    // for `unifiedInitKernel` to finish (it sets up the topp counters), so
    // we record an event on main here and gate the side stream on it.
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

    // Bound skipped CTA launches without serializing narrow batches.
    const int tiles = capacity(vocabSize) / K_TOPK_MAX;
    const int blocks = std::min(tiles, std::max((tiles + 7) / 8, 1 + 2047 / batchSize));
    launchKernel(enable_pdl, compactKeys, dim3(blocks, batchSize), dim3(256), 0, mainStream,
                 probs, bounds, candidates, vocabSize, inPlaceSkip ? nullptr : outProbs);
    launchKernel(enable_pdl, selectKeys, dim3(batchSize), dim3(256), 0, mainStream,
                 bounds, candidates, vocabSize, topKVals, topKIdx);

    // ── Sync side stream (topp radix) onto main before apply ────────────────
    if (sideStreamActive) {
        cudaEvent_t evt;
        cudaEventCreateWithFlags(&evt, cudaEventDisableTiming);
        cudaEventRecord(evt, msStream);
        cudaStreamWaitEvent(mainStream, evt, 0);
        cudaEventDestroy(evt);
    }

    // ── Stage 3: per-row apply. BLOCK=128, ITEMS=1 → MAX_K=128 sort window,
    //            and 128 threads handle V=160k via stride loops in the top-p
    //            branch (block reduce sized for 128).
    // Every row base is 16B-aligned iff both tensor bases are and vocab_size is a
    // multiple of 4 (row b starts at base + b*vocab_size floats). Otherwise some
    // row needs the peeled path — see the mode 3.2 branch in applyKernel. This is
    // a launch property, so pick the instantiation here and keep the aligned
    // kernel free of the peel code (and of its register cost).
    const bool rowsAligned = (reinterpret_cast<uintptr_t>(probs) & 0xFu) == 0 &&
                             (reinterpret_cast<uintptr_t>(outProbs) & 0xFu) == 0 &&
                             (vocabSize % 4 == 0);
    auto applyFn = inPlaceSkip
                       ? (rowsAligned ? applyKernel<128, 1, true, true>
                                      : applyKernel<128, 1, false, true>)
                       : (rowsAligned ? applyKernel<128, 1, true, false>
                                      : applyKernel<128, 1, false, false>);
    launchKernel(enable_pdl, applyFn, dim3(batchSize), dim3(128), 0, mainStream,
                 probs, topKVals, topKIdx, topKs, topPs, toppCounters, outProbs, vocabSize,
                 K_TOPK_MAX, enable_pdl);
}

}  // namespace fused_topk_topp
