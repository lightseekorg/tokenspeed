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

// Exercise the CTA join before completion publication in AirTopPRadixKernel
// and air_topk_stable::radix_kernel by delaying CTA 0's non-warp-0 global
// histogram write. GPU acquire-release ordering is verified via PTX-MCM and
// generated-code checks (current toolchains lower __threadfence() to
// MEMBAR.SC.GPU + CCTL.IVALL, which masks the relaxed-atomic race at runtime).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>
#include <cub/cub.cuh>
#include <cuda/atomic>
#include <cuda_runtime.h>

#include "nv_util.h"

__device__ uintptr_t delay_range_begin;
__device__ uintptr_t delay_range_end;
__device__ unsigned int target_row;
__device__ int delayed_cta0_once;
__device__ int delayed_cta1_once;
__device__ int delayed_cta0_done;
__device__ int delayed_cta1_done;

template <typename T, typename U>
__device__ T delayed_atomic_add(T* address, U value) {
    if (__isGlobal(address) && blockIdx.x == 0 && blockIdx.y == target_row &&
        threadIdx.x >= 32) {
        const auto addr = reinterpret_cast<uintptr_t>(address);
        if (addr >= delay_range_begin && addr < delay_range_end &&
            atomicCAS(&delayed_cta0_once, 0, 1) == 0) {
            const auto start = clock64();
            while (clock64() - start < 25000000ULL) {
                __nanosleep(1000);
            }
            atomicAdd(&delayed_cta0_done, 1);
        }
    } else if (__isShared(address) && blockIdx.x == 1 && blockIdx.y == target_row &&
               atomicCAS(&delayed_cta1_once, 0, 1) == 0) {
        // Hold CTA 1 briefly before its pre-flush barrier so that if CTA 0 skips
        // the CTA join and publishes early, CTA 1 reliably becomes the last CTA
        // and reads the global histogram before CTA 0's delayed warp writes it.
        const auto start = clock64();
        while (clock64() - start < 5000000ULL) {
            __nanosleep(1000);
        }
        atomicAdd(&delayed_cta1_done, 1);
    }
    return atomicAdd(address, static_cast<T>(value));
}

#define atomicAdd delayed_atomic_add
#include "air_top_p.cuh"
#include "air_topk_stable.cuh"
#include "fused_topk_topp.cu"
#undef atomicAdd

void check_cuda(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

template <typename T>
struct DeviceBuffer {
    T* data = nullptr;
    explicit DeviceBuffer(size_t count) { check_cuda(cudaMalloc(&data, sizeof(T) * count)); }
    ~DeviceBuffer() { cudaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};

float bits_to_float(uint32_t bits) {
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

void reset_delay_state(uintptr_t begin, uintptr_t end, unsigned int row, cudaStream_t stream) {
    const int zero = 0;
    check_cuda(cudaMemcpyToSymbolAsync(delay_range_begin, &begin, sizeof(begin), 0,
                                       cudaMemcpyHostToDevice, stream));
    check_cuda(cudaMemcpyToSymbolAsync(delay_range_end, &end, sizeof(end), 0,
                                       cudaMemcpyHostToDevice, stream));
    check_cuda(cudaMemcpyToSymbolAsync(target_row, &row, sizeof(row), 0,
                                       cudaMemcpyHostToDevice, stream));
    check_cuda(cudaMemcpyToSymbolAsync(delayed_cta0_once, &zero, sizeof(zero), 0,
                                       cudaMemcpyHostToDevice, stream));
    check_cuda(cudaMemcpyToSymbolAsync(delayed_cta1_once, &zero, sizeof(zero), 0,
                                       cudaMemcpyHostToDevice, stream));
    check_cuda(cudaMemcpyToSymbolAsync(delayed_cta0_done, &zero, sizeof(zero), 0,
                                       cudaMemcpyHostToDevice, stream));
    check_cuda(cudaMemcpyToSymbolAsync(delayed_cta1_done, &zero, sizeof(zero), 0,
                                       cudaMemcpyHostToDevice, stream));
}

int run_topp(bool graph_mode) {
    constexpr int batch = 16;
    constexpr int vocab = 131072;
    const size_t topk_size = fused_topk_topp::airTopKWorkspaceBytes(batch, vocab);
    DeviceBuffer<unsigned char> workspace(fused_topk_topp::getWorkspaceSize(batch, vocab));
    DeviceBuffer<float> probs(size_t(batch) * vocab);
    DeviceBuffer<float> ps(batch);
    DeviceBuffer<int> ks(batch);
    DeviceBuffer<float> output(size_t(batch) * vocab);

    auto parts = nv::calc_aligned_pointers(workspace.data, {
        topk_size,
        sizeof(float) * batch * fused_topk_topp::K_TOPK_MAX,
        sizeof(int) * batch * fused_topk_topp::K_TOPK_MAX,
        air_top_p::getWorkspaceBytes<float>(batch, vocab),
    });
    air_top_p::Counter<float>* topp_counters = nullptr;
    air_top_p::HisT<float>* topp_histograms = nullptr;
    int* topp_counts = nullptr;
    float *topp_buf1 = nullptr, *topp_buf2 = nullptr;
    air_top_p::resolveWorkspace<float>(batch, vocab, parts[3], topp_counters,
                                       topp_histograms, topp_counts, topp_buf1, topp_buf2);

    // Concentrate all top-mass tokens (pass-0 bucket 547, warp 1) in CTA 0 and
    // lower-mass tokens (pass-0 bucket 551, warp 1) in CTA 1. Missing CTA 0's
    // delayed warp-1 write lets an undelayed peer CTA become last block, miss
    // bucket 547 completely, and choose v_lo instead of v_hi.
    const float v_hi = bits_to_float(0x3b801007u);
    const float v_mid = bits_to_float(0x3b801003u);
    const float v_lo = bits_to_float(0x3b000000u);

    std::vector<float> row(vocab, 0.0f);
    std::fill(row.begin(), row.begin() + 128, v_hi);
    std::fill(row.begin() + 128, row.begin() + 192, v_mid);
    std::fill(row.begin() + 2048, row.begin() + 2176, v_lo);

    double kept_sum = 0.0;
    for (float x : row) {
        if (x >= v_hi) kept_sum += static_cast<double>(x);
    }

    std::vector<int> host_ks(batch, 1 << 30);
    std::vector<float> host_ps(batch, 1.0f);
    host_ps.back() = 0.45f;

    check_cuda(cudaMemset(probs.data, 0, size_t(batch) * vocab * sizeof(float)));
    check_cuda(cudaMemcpy(probs.data + size_t(batch - 1) * vocab, row.data(),
                          vocab * sizeof(float), cudaMemcpyHostToDevice));
    check_cuda(cudaMemcpy(ks.data, host_ks.data(), batch * sizeof(int), cudaMemcpyHostToDevice));
    check_cuda(cudaMemcpy(ps.data, host_ps.data(), batch * sizeof(float), cudaMemcpyHostToDevice));

    constexpr int max_bucket = 547;
    const auto hist_begin = reinterpret_cast<uintptr_t>(
        topp_histograms + size_t(batch - 1) * air_top_p::NUM_BUCKETS + max_bucket);
    const auto hist_end = reinterpret_cast<uintptr_t>(
        topp_histograms + size_t(batch - 1) * air_top_p::NUM_BUCKETS + max_bucket + 1);

    cudaStream_t stream, side;
    check_cuda(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    auto launch = [&] {
        fused_topk_topp::invokeFusedTopKTopP(probs.data, ks.data, ps.data, output.data,
                                             workspace.data, batch, vocab, stream, side,
                                             false, false);
        check_cuda(cudaGetLastError());
    };

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    if (graph_mode) {
        check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        launch();
        check_cuda(cudaStreamEndCapture(stream, &graph));
        check_cuda(cudaGraphInstantiate(&executable, graph, 0));
    }

    std::vector<float> result(vocab);
    for (int iter = 0; iter < 4; ++iter) {
        reset_delay_state(hist_begin, hist_end, batch - 1, stream);
        check_cuda(cudaMemsetAsync(output.data, 0xff, size_t(batch) * vocab * sizeof(float),
                                   stream));
        if (graph_mode) {
            check_cuda(cudaGraphLaunch(executable, stream));
        } else {
            launch();
        }
        check_cuda(cudaStreamSynchronize(stream));

        int cta0_done = 0, cta1_done = 0;
        check_cuda(cudaMemcpyFromSymbol(&cta0_done, delayed_cta0_done, sizeof(cta0_done)));
        check_cuda(cudaMemcpyFromSymbol(&cta1_done, delayed_cta1_done, sizeof(cta1_done)));
        if (cta0_done != 1 || cta1_done != 1) {
            std::fprintf(stderr, "topp iter=%d expected delays (1, 1), got (%d, %d)\n", iter,
                         cta0_done, cta1_done);
            return 1;
        }

        check_cuda(cudaMemcpy(result.data(), output.data + size_t(batch - 1) * vocab,
                              vocab * sizeof(float), cudaMemcpyDeviceToHost));
        for (int i = 0; i < vocab; ++i) {
            const bool keep = row[i] >= v_hi;
            const float expected = keep ? static_cast<float>(row[i] / kept_sum) : 0.0f;
            if (keep) {
                if (std::fabs(result[i] - expected) > 1e-6f) {
                    std::fprintf(stderr, "topp iter=%d mismatch at %d: got=%.8g expected=%.8g\n",
                                 iter, i, result[i], expected);
                    return 1;
                }
            } else if (result[i] != 0.0f) {
                std::fprintf(stderr, "topp iter=%d non-zero cut token at %d: got=%.8g\n", iter, i,
                             result[i]);
                return 1;
            }
        }
    }

    if (executable) check_cuda(cudaGraphExecDestroy(executable));
    if (graph) check_cuda(cudaGraphDestroy(graph));
    check_cuda(cudaStreamDestroy(stream));
    check_cuda(cudaStreamDestroy(side));
    return 0;
}

int run_topk_radix(bool graph_mode) {
    constexpr int batch = 16;
    constexpr int vocab = 131072;
    constexpr int k = 128;
    constexpr unsigned grid_dim = 8;

    size_t ws_bytes = 0;
    nv::standalone_stable_radix_topk_<float, int, 11, 512>(
        nullptr, ws_bytes, nullptr, nullptr, batch, vocab, k, nullptr, nullptr, false, true,
        grid_dim, 0);
    DeviceBuffer<unsigned char> workspace(ws_bytes);
    DeviceBuffer<float> probs(size_t(batch) * vocab);
    DeviceBuffer<float> out_vals(size_t(batch) * k);
    DeviceBuffer<int> out_idx(size_t(batch) * k);

    // Put all 128 winning maxima (pass-0 bucket 547, warp 1) in CTA 0 and one
    // extra tie in CTA 1. Missing CTA 0's delayed bucket-547 write leaves a
    // count of 1 (< k), causing the last CTA to pick the background bucket.
    const float max_val = 1.0f / 256.0f;
    const float bg_val = (1.0f - 129.0f / 256.0f) / (vocab - 129);
    std::vector<float> row(vocab, bg_val);
    std::fill(row.begin(), row.begin() + 128, max_val);
    row[2048] = max_val;

    check_cuda(cudaMemset(probs.data, 0, size_t(batch) * vocab * sizeof(float)));
    check_cuda(cudaMemcpy(probs.data + size_t(batch - 1) * vocab, row.data(),
                          vocab * sizeof(float), cudaMemcpyHostToDevice));

    constexpr int num_buckets = nv::air_topk_stable::calc_num_buckets<11>();
    constexpr int max_bucket = 547;
    auto parts = nv::calc_aligned_pointers(workspace.data, {
        sizeof(nv::air_topk_stable::Counter<float, int>) * batch,
        sizeof(int) * num_buckets * batch,
    });
    auto* histograms = static_cast<int*>(parts[1]);
    const auto hist_begin =
        reinterpret_cast<uintptr_t>(histograms + size_t(batch - 1) * num_buckets + max_bucket);
    const auto hist_end =
        reinterpret_cast<uintptr_t>(histograms + size_t(batch - 1) * num_buckets + max_bucket + 1);

    cudaStream_t stream;
    check_cuda(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    auto launch = [&] {
        nv::standalone_stable_radix_topk_<float, int, 11, 512>(
            workspace.data, ws_bytes, probs.data, nullptr, batch, vocab, k, out_vals.data,
            out_idx.data, false, /*fused_last_filter=*/true, grid_dim, stream);
        check_cuda(cudaGetLastError());
    };

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    if (graph_mode) {
        check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        launch();
        check_cuda(cudaStreamEndCapture(stream, &graph));
        check_cuda(cudaGraphInstantiate(&executable, graph, 0));
    }

    std::vector<float> vals(k);
    std::vector<int> idx(k);
    for (int iter = 0; iter < 4; ++iter) {
        reset_delay_state(hist_begin, hist_end, batch - 1, stream);
        check_cuda(cudaMemsetAsync(out_idx.data, 0xff, size_t(batch) * k * sizeof(int), stream));
        if (graph_mode) {
            check_cuda(cudaGraphLaunch(executable, stream));
        } else {
            launch();
        }
        check_cuda(cudaStreamSynchronize(stream));

        int cta0_done = 0, cta1_done = 0;
        check_cuda(cudaMemcpyFromSymbol(&cta0_done, delayed_cta0_done, sizeof(cta0_done)));
        check_cuda(cudaMemcpyFromSymbol(&cta1_done, delayed_cta1_done, sizeof(cta1_done)));
        if (cta0_done != 1 || cta1_done != 1) {
            std::fprintf(stderr, "topk_radix iter=%d expected delays (1, 1), got (%d, %d)\n", iter,
                         cta0_done, cta1_done);
            return 1;
        }

        check_cuda(cudaMemcpy(vals.data(), out_vals.data + size_t(batch - 1) * k,
                              k * sizeof(float), cudaMemcpyDeviceToHost));
        check_cuda(cudaMemcpy(idx.data(), out_idx.data + size_t(batch - 1) * k, k * sizeof(int),
                              cudaMemcpyDeviceToHost));
        std::sort(idx.begin(), idx.end());
        for (int i = 0; i < k; ++i) {
            if (idx[i] != i || vals[i] != max_val) {
                std::fprintf(stderr, "topk_radix iter=%d mismatch at %d: idx=%d expected=%d\n",
                             iter, i, idx[i], i);
                return 1;
            }
        }
    }

    if (executable) check_cuda(cudaGraphExecDestroy(executable));
    if (graph) check_cuda(cudaGraphDestroy(graph));
    check_cuda(cudaStreamDestroy(stream));
    return 0;
}

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || (status == cudaSuccess && count == 0)) return 77;
    try {
        check_cuda(status);
        const std::string target = argv[1];
        const bool graph_mode = std::string(argv[2]) == "graph";
        if (target == "topp") return run_topp(graph_mode);
        if (target == "topk_radix") return run_topk_radix(graph_mode);
        return 2;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 2;
    }
}
