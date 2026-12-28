/*
 * Copyright (c) 2026 LightSeek Foundation
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 * tvm_ffi binding for the Blackwell (sm_100a/sm_103a) Attention-Residual
 * forward kernels: NVIDIA online-v2 and the bit-identical token-parallel
 * kernel. Candidate order is ``block_residual[0..K-1]`` followed by
 * ``layer_residual`` (N = K + 1). ``delta`` is added into ``layer_residual``
 * in place before it is used as the final candidate. Caller allocates the
 * output.
 */
#include <algorithm>
#include <cstdint>
#include <limits>

#include "attn_res/attn_res.cuh"
#include "attn_res/attn_res_token.cuh"
#include "tvm_ffi_utils.h"


using tvm::ffi::Optional;
// SM count for the kernel's persistent-grid launch. Keep the host definition
// beside the TVM FFI binding.
int attn_res_fwd_grid_size(int dev) {
  static int cached_num_sm[64] = {};
  if (dev >= 0 && dev < 64 && cached_num_sm[dev] > 0) {
    return cached_num_sm[dev];
  }
  int n = 0;
  cudaError_t err = cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
  if (err != cudaSuccess || n <= 0) return 0;
  if (dev >= 0 && dev < 64) {
    cached_num_sm[dev] = n;
  }
  return n;
}

// Rows the kernels accept: the block-residual stride T * 7168 is an int32.
static constexpr int64_t kMaxTokens = std::numeric_limits<int>::max() / 7168;

// Token-kernel cluster width for T rows, or 0 to keep online v2 (orders measured on SM107).
static int attn_res_fwd_token_cluster(int T, int N, bool has_delta,
                                      bool has_output_norm, int dev, int num_sm) {
  if (num_sm <= 0) return 0;
  static constexpr int kSpread[3] = {4, 1, 2};  // up to 0.65 rows per SM, and 1.25-1.6
  static constexpr int kSingle[3] = {1, 2, 4};  // 0.65-1 rows per SM, and beyond 1.6
  static constexpr int kPair[3] = {2, 4, 1};    // 1-1.25 rows per SM
  const int64_t rows = T;
  const int64_t sms = num_sm;
  const int* order = 20 * rows <= 13 * sms ? kSpread
                     : rows <= sms         ? kSingle
                     : 4 * rows <= 5 * sms ? kPair
                     : 5 * rows <= 8 * sms ? kSpread
                                           : kSingle;
  // A grid needing a second wave loses to online v2's pipelined stream.
  for (int i = 0; i < 3; ++i) {
    int resident = 0;
    const cudaError_t status = attn_res_fwd_token_resident_rows(
        N, order[i], has_delta, has_output_norm, dev, num_sm, &resident);
    TVM_FFI_ICHECK(status == cudaSuccess)
        << "attn_res_fwd: occupancy query failed: " << cudaGetErrorString(status);
    if (T <= resident) {
      return order[i];
    }
  }
  return 0;
}

static const bf16_t* attn_res_delta_ptr(Optional<TensorView> delta,
                                          TensorView layer_residual) {
  if (!delta.has_value()) return nullptr;
  TensorView value = delta.value();
  TVM_FFI_ICHECK_EQ(value.ndim(), 3) << "attn_res_fwd: delta must be [T, B, H]";
  TVM_FFI_ICHECK_EQ(value.size(0), layer_residual.size(0))
      << "attn_res_fwd: delta T must match layer_residual";
  TVM_FFI_ICHECK_EQ(value.size(1), layer_residual.size(1))
      << "attn_res_fwd: delta B must match layer_residual";
  TVM_FFI_ICHECK_EQ(value.size(2), layer_residual.size(2))
      << "attn_res_fwd: delta H must match layer_residual";
  TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(value.dtype()), bfloat16_code)
      << "attn_res_fwd: delta must be bf16";
  CHECK_CONTIGUOUS(value);
  return reinterpret_cast<const bf16_t*>(value.data_ptr());
}

// layer_residual : bf16 [T, B, H]  (the current residual stream; updated in
//                  place when delta is given)
// block_residual : bf16 [K, T, B, H]  (K periodic snapshots; K >= num_blocks)
// res_weight     : bf16 [H]  (scorer projection weight)
// rms_weight     : bf16 [H]  (RMSNorm weight)
// output         : bf16 [T, B, H]
// token_cluster: 0 = online v2, 1/2/4 = token-kernel cluster width, -1 = attn_res_fwd_token_cluster.
static void attn_res_fwd_impl(TensorView layer_residual, TensorView block_residual,
                               TensorView res_weight, TensorView rms_weight,
                               const bf16_t* delta_ptr, const bf16_t* out_norm_ptr,
                               TensorView output, int num_blocks, double rms_eps,
                               bool enable_pdl, int token_cluster) {
  cudaSetDevice(layer_residual.device().device_id);

  TVM_FFI_ICHECK_EQ(layer_residual.ndim(), 3) << "attn_res_fwd: layer_residual must be [T, B, H]";
  TVM_FFI_ICHECK_EQ(block_residual.ndim(), 4) << "attn_res_fwd: block_residual must be [K, T, B, H]";

  const int64_t T64 = layer_residual.size(0);
  const int64_t B64 = layer_residual.size(1);
  const int64_t H64 = layer_residual.size(2);
  const int N = num_blocks + 1;

  TVM_FFI_ICHECK(num_blocks >= 0 && num_blocks <= block_residual.size(0))
      << "attn_res_fwd: num_blocks=" << num_blocks << " must be in [0, "
      << block_residual.size(0) << "]";

  TVM_FFI_ICHECK_EQ(B64, 1) << "attn_res_fwd: only B=1 supported, got " << B64;
  TVM_FFI_ICHECK(N >= 1 && N <= 12) << "attn_res_fwd: N=" << N << " must be in [1, 12]";
  TVM_FFI_ICHECK(T64 >= 1 && T64 <= kMaxTokens)
      << "attn_res_fwd: T=" << T64 << " must be in [1, " << kMaxTokens
      << "] so the block-residual stride fits in int32";
  TVM_FFI_ICHECK_EQ(H64, 7168) << "attn_res_fwd: H must be 7168";

  const int T = static_cast<int>(T64);
  const int B = static_cast<int>(B64);
  const int H = static_cast<int>(H64);

  TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(layer_residual.dtype()), bfloat16_code)
      << "attn_res_fwd: layer_residual must be bf16";
  TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(block_residual.dtype()), bfloat16_code)
      << "attn_res_fwd: block_residual must be bf16";
  TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(res_weight.dtype()), bfloat16_code)
      << "attn_res_fwd: res_weight must be bf16";
  TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(rms_weight.dtype()), bfloat16_code)
      << "attn_res_fwd: rms_weight must be bf16";
  TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(output.dtype()), bfloat16_code)
      << "attn_res_fwd: output must be bf16";
  TVM_FFI_ICHECK_EQ(res_weight.numel(), H) << "attn_res_fwd: res_weight must have H elements";
  TVM_FFI_ICHECK_EQ(rms_weight.numel(), H) << "attn_res_fwd: rms_weight must have H elements";

  // The kernel's TMA descriptors ignore strides, so inputs must be packed.
  CHECK_CONTIGUOUS(layer_residual);
  CHECK_CONTIGUOUS(block_residual);
  CHECK_CONTIGUOUS(res_weight);
  CHECK_CONTIGUOUS(rms_weight);

  const bf16_t* block_ptr =
      N > 1 ? reinterpret_cast<const bf16_t*>(block_residual.data_ptr()) : nullptr;

  const int dev = layer_residual.device().device_id;
  const int num_sm = attn_res_fwd_grid_size(dev);
  if (token_cluster < 0) {
    token_cluster = attn_res_fwd_token_cluster(T, N, delta_ptr != nullptr,
                                               out_norm_ptr != nullptr, dev, num_sm);
  }
  TVM_FFI_ICHECK(token_cluster == 0 || token_cluster == 1 || token_cluster == 2 ||
                 token_cluster == 4)
      << "attn_res_fwd: token_cluster=" << token_cluster << " must be 0, 1, 2 or 4";
  if (token_cluster > 0) {
    const cudaError_t status = run_attn_res_fwd_token(
        block_ptr, reinterpret_cast<bf16_t*>(layer_residual.data_ptr()), delta_ptr,
        reinterpret_cast<const bf16_t*>(res_weight.data_ptr()),
        reinterpret_cast<const bf16_t*>(rms_weight.data_ptr()), out_norm_ptr,
        reinterpret_cast<bf16_t*>(output.data_ptr()), N, T, H, T * B * H,
        static_cast<float>(rms_eps), token_cluster, dev,
        get_stream(layer_residual.device()), enable_pdl);
    TVM_FFI_ICHECK(status == cudaSuccess)
        << "attn_res_fwd: token kernel launch failed: " << cudaGetErrorString(status);
    return;
  }
  run_attn_res_fwd_online_v2(
      block_ptr, reinterpret_cast<bf16_t*>(layer_residual.data_ptr()), delta_ptr,
      reinterpret_cast<const bf16_t*>(res_weight.data_ptr()),
      reinterpret_cast<const bf16_t*>(rms_weight.data_ptr()), out_norm_ptr,
      reinterpret_cast<bf16_t*>(output.data_ptr()), N, T, H, T * B * H,
       static_cast<float>(rms_eps),
       num_sm,
       get_stream(layer_residual.device()), enable_pdl);
}

void attn_res_fwd(TensorView layer_residual, Optional<TensorView> delta,
                   TensorView block_residual, TensorView res_weight,
                   TensorView rms_weight, TensorView output, int64_t num_blocks,
                   double rms_eps, bool enable_pdl) {
  attn_res_fwd_impl(layer_residual, block_residual, res_weight, rms_weight,
                     attn_res_delta_ptr(delta, layer_residual), nullptr, output,
                     static_cast<int>(num_blocks), rms_eps, enable_pdl, -1);
}

// Variant with the following RMSNorm fused into the epilogue:
// output = rmsnorm(mix) * out_norm_weight (same eps as the candidate norms).
void attn_res_fwd_out_norm(TensorView layer_residual, Optional<TensorView> delta,
                            TensorView block_residual, TensorView res_weight,
                            TensorView rms_weight, TensorView out_norm_weight,
                            TensorView output, int64_t num_blocks, double rms_eps,
                            bool enable_pdl) {
  TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(out_norm_weight.dtype()), bfloat16_code)
      << "attn_res_fwd: out_norm_weight must be bf16";
  TVM_FFI_ICHECK_EQ(out_norm_weight.numel(), layer_residual.size(2))
      << "attn_res_fwd: out_norm_weight must have H elements";
  CHECK_CONTIGUOUS(out_norm_weight);
  attn_res_fwd_impl(layer_residual, block_residual, res_weight, rms_weight,
                    attn_res_delta_ptr(delta, layer_residual),
                     reinterpret_cast<const bf16_t*>(out_norm_weight.data_ptr()),
                     output, static_cast<int>(num_blocks), rms_eps, enable_pdl, -1);
}

// attn_res_fwd(_out_norm) on an explicit kernel, token_cluster as in attn_res_fwd_impl.
void attn_res_fwd_on(TensorView layer_residual, Optional<TensorView> delta,
                     TensorView block_residual, TensorView res_weight,
                     TensorView rms_weight, Optional<TensorView> out_norm_weight,
                     TensorView output, int64_t num_blocks, double rms_eps,
                     bool enable_pdl, int64_t token_cluster) {
  const bf16_t* out_norm_ptr = nullptr;
  if (out_norm_weight.has_value()) {
    TensorView weight = out_norm_weight.value();
    TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(weight.dtype()), bfloat16_code)
        << "attn_res_fwd: out_norm_weight must be bf16";
    TVM_FFI_ICHECK_EQ(weight.numel(), layer_residual.size(2))
        << "attn_res_fwd: out_norm_weight must have H elements";
    CHECK_CONTIGUOUS(weight);
    out_norm_ptr = reinterpret_cast<const bf16_t*>(weight.data_ptr());
  }
  TVM_FFI_ICHECK(token_cluster >= 0) << "attn_res_fwd_on: token_cluster must be >= 0";
  attn_res_fwd_impl(layer_residual, block_residual, res_weight, rms_weight,
                    attn_res_delta_ptr(delta, layer_residual), out_norm_ptr, output,
                    static_cast<int>(num_blocks), rms_eps, enable_pdl,
                    static_cast<int>(token_cluster));
}

// The token_cluster attn_res_fwd picks for these rows on ``device`` (0 = online v2).
int64_t attn_res_fwd_plan(int64_t tokens, int64_t num_blocks, bool has_delta,
                          bool has_out_norm, int64_t device) {
  TVM_FFI_ICHECK(tokens >= 1 && tokens <= kMaxTokens)
      << "attn_res_fwd_plan: tokens=" << tokens << " must be in [1, " << kMaxTokens << "]";
  TVM_FFI_ICHECK(num_blocks >= 0 && num_blocks <= 11)
      << "attn_res_fwd_plan: num_blocks=" << num_blocks << " must be in [0, 11]";
  int device_count = 0;
  TVM_FFI_ICHECK(cudaGetDeviceCount(&device_count) == cudaSuccess && device >= 0 &&
                 device < device_count)
      << "attn_res_fwd_plan: device=" << device << " is not a CUDA device";
  const int dev = static_cast<int>(device);
  return attn_res_fwd_token_cluster(static_cast<int>(tokens),
                                    static_cast<int>(num_blocks) + 1, has_delta,
                                    has_out_norm, dev, attn_res_fwd_grid_size(dev));
}

// attn_res_fwd_out_norm of ``partial``'s TP4 or TP8 BT sum in one launch; mailboxes as AttnResJunction holds them.
void attn_res_junction(TensorView partial, TensorView recv, TensorView recv_peers,
                       TensorView gather, int64_t gather_multicast, int64_t rank,
                       TensorView layer_residual, bool has_delta, TensorView block_residual,
                       TensorView res_weight, TensorView rms_weight, TensorView out_norm_weight,
                       TensorView output, int64_t num_blocks, double rms_eps, bool enable_pdl) {
  cudaSetDevice(partial.device().device_id);
  const int64_t T = partial.size(0);
  const int N = static_cast<int>(num_blocks) + 1;
  TVM_FFI_ICHECK(N >= 1 && N <= 12) << "attn_res_junction: N=" << N << " must be in [1, 12]";
  TVM_FFI_ICHECK_EQ(partial.ndim(), 2) << "attn_res_junction: partial must be [T, H]";
  TVM_FFI_ICHECK_EQ(partial.size(1), 7168) << "attn_res_junction: H must be 7168";
  TVM_FFI_ICHECK(T >= 1 && T <= gather.size(0)) << "attn_res_junction: T exceeds the mailbox";
  TVM_FFI_ICHECK_EQ(recv.ndim(), 3) << "attn_res_junction: recv must be [ranks, R, H]";
  const int64_t ranks = recv.size(0);
  TVM_FFI_ICHECK(ranks == 4 || ranks == 8) << "attn_res_junction: the junction reduces over 4 or 8 ranks";
  TVM_FFI_ICHECK(ranks * recv.size(1) >= T) << "attn_res_junction: T exceeds the receive slots";
  TVM_FFI_ICHECK_EQ(recv_peers.numel(), ranks) << "attn_res_junction: recv_peers must hold every rank";
  TVM_FFI_ICHECK(rank >= 0 && rank < ranks) << "attn_res_junction: rank must be in [0, ranks)";
  TVM_FFI_ICHECK_EQ(layer_residual.ndim(), 2) << "attn_res_junction: layer_residual must be [T, H]";
  TVM_FFI_ICHECK_EQ(layer_residual.size(0), T) << "attn_res_junction: layer_residual must have T rows";
  TVM_FFI_ICHECK_EQ(layer_residual.size(1), 7168) << "attn_res_junction: layer_residual H must be 7168";
  TVM_FFI_ICHECK_EQ(block_residual.ndim(), 3) << "attn_res_junction: block_residual must be [K, T, H]";
  TVM_FFI_ICHECK(num_blocks <= block_residual.size(0) && block_residual.size(1) == T)
      << "attn_res_junction: block_residual must hold num_blocks snapshots of T rows";
  TVM_FFI_ICHECK_EQ(block_residual.size(2), 7168) << "attn_res_junction: block_residual H must be 7168";
  TVM_FFI_ICHECK(T * 7168 <= std::numeric_limits<int>::max())
      << "attn_res_junction: the block-residual stride must fit in int32";
  for (TensorView tensor : {partial, recv, gather, layer_residual, block_residual, res_weight,
                            rms_weight, out_norm_weight, output}) {
    TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(tensor.dtype()), bfloat16_code)
        << "attn_res_junction: tensors must be bf16";
    CHECK_CONTIGUOUS(tensor);
  }
  TVM_FFI_ICHECK_EQ(output.numel(), T * 7168) << "attn_res_junction: output must be [T, H]";
  const JunctionArgs args{
      reinterpret_cast<const bf16_t*>(partial.data_ptr()),
      reinterpret_cast<bf16_t*>(recv.data_ptr()),
      reinterpret_cast<const long long*>(recv_peers.data_ptr()),
      reinterpret_cast<bf16_t*>(gather.data_ptr()),
      static_cast<long long>(gather_multicast),
      static_cast<int>(rank),
      static_cast<int>(T),
      static_cast<int>(recv.size(1)),
      N > 1 ? reinterpret_cast<const bf16_t*>(block_residual.data_ptr()) : nullptr,
      reinterpret_cast<bf16_t*>(layer_residual.data_ptr()),
      reinterpret_cast<const bf16_t*>(res_weight.data_ptr()),
      reinterpret_cast<const bf16_t*>(rms_weight.data_ptr()),
      reinterpret_cast<const bf16_t*>(out_norm_weight.data_ptr()),
      reinterpret_cast<bf16_t*>(output.data_ptr()),
      7168,
      static_cast<int>(T * 7168),
      static_cast<float>(rms_eps)};
  const int dev = partial.device().device_id;
  const cudaError_t status =
      run_attn_res_junction(args, static_cast<int>(ranks), N, has_delta, dev,
                            get_stream(partial.device()), enable_pdl);
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "attn_res_junction: launch failed: " << cudaGetErrorString(status);
}

// attn_res_fwd_out_norm of rank ``rank``'s rows of ``partial``'s multimem sum, multicast into every rank's ``hidden``.
void attn_res_rows_junction(TensorView partial, int64_t partial_multicast, TensorView hidden,
                            int64_t hidden_multicast, TensorView flag_peers, int64_t flag_ctas,
                            Optional<TensorView> column_peers, int64_t rank,
                            TensorView layer_residual, bool has_delta, TensorView block_residual,
                            TensorView res_weight, TensorView rms_weight,
                            TensorView out_norm_weight, int64_t num_blocks, double rms_eps,
                            Optional<TensorView> ready, int64_t window_rows, int64_t window_ctas,
                            int64_t timeout_ns) {
  cudaSetDevice(partial.device().device_id);
  const int64_t T = partial.size(0);
  const int N = static_cast<int>(num_blocks) + 1;
  TVM_FFI_ICHECK(N >= 1 && N <= 12) << "attn_res_rows_junction: N=" << N << " must be in [1, 12]";
  TVM_FFI_ICHECK_EQ(partial.ndim(), 2) << "attn_res_rows_junction: partial must be [T, H]";
  TVM_FFI_ICHECK_EQ(partial.size(1), 7168) << "attn_res_rows_junction: H must be 7168";
  TVM_FFI_ICHECK(T >= 1 && T <= kMaxTokens)
      << "attn_res_rows_junction: T=" << T << " must be in [1, " << kMaxTokens << "]";
  TVM_FFI_ICHECK(hidden.ndim() == 2 && hidden.size(0) >= T && hidden.size(1) == 7168)
      << "attn_res_rows_junction: hidden must hold [T, H]";
  TVM_FFI_ICHECK(rank >= 0 && rank < 8) << "attn_res_rows_junction: rank must be in [0, 8)";
  TVM_FFI_ICHECK_EQ(flag_peers.numel(), 8) << "attn_res_rows_junction: flag_peers must hold 8 ranks";
  TVM_FFI_ICHECK(flag_ctas >= 1) << "attn_res_rows_junction: the flags must pair a CTA";
  const long long* column_ptr = nullptr;
  if (column_peers.has_value()) {
    TensorView columns = column_peers.value();
    TVM_FFI_ICHECK_EQ(columns.numel(), 8)
        << "attn_res_rows_junction: column_peers must hold 8 ranks";
    column_ptr = reinterpret_cast<const long long*>(columns.data_ptr());
  }
  // Rank r owns rows [r * share, (r + 1) * share), clipped to T.
  const int64_t share = (T + 7) / 8;
  const int64_t first_row = std::min(rank * share, T);
  const int64_t rows = std::min(share, T - first_row);
  // CTAs on half the SMs (measured): more stall the multicast fabric, fewer leave many-source rows latency-bound.
  const int dev = partial.device().device_id;
  int64_t ctas = std::min<int64_t>({std::max(attn_res_fwd_grid_size(dev) / 2, 1), share, flag_ctas});
  const unsigned long long* ready_ptr = nullptr;
  const unsigned long long* round = nullptr;
  int64_t windows = 0;
  if (ready.has_value()) {
    // Deadlock freedom: a launch that waits for windows leaves their producers half the SMs, as whole TPCs.
    TVM_FFI_ICHECK(window_ctas >= 2 && window_ctas % 2 == 0 &&
                   2 * window_ctas <= attn_res_fwd_grid_size(dev))
        << "attn_res_rows_junction: window_ctas=" << window_ctas
        << " must be CTA pairs on at most half the SMs";
    ctas = std::min<int64_t>({window_ctas, share, flag_ctas}) / 2 * 2;
    TVM_FFI_ICHECK(window_rows >= 1 && ctas >= 2 && timeout_ns > 0)
        << "attn_res_rows_junction: windows need positive window_rows and timeout_ns, and a CTA pair";
    windows = (share + window_rows - 1) / window_rows;
    TensorView slots = ready.value();
    // Signals by window and rank, then this rank's round.
    TVM_FFI_ICHECK(encode_dlpack_dtype(slots.dtype()) == int64_code &&
                   slots.numel() >= windows * 8 + 1)
        << "attn_res_rows_junction: ready must hold int64 signals of " << windows << " windows";
    ready_ptr = reinterpret_cast<const unsigned long long*>(slots.data_ptr());
    round = ready_ptr + slots.numel() - 1;
  }
  TVM_FFI_ICHECK(layer_residual.ndim() == 2 && layer_residual.size(0) == rows &&
                 layer_residual.size(1) == 7168)
      << "attn_res_rows_junction: layer_residual must be this rank's " << rows << " rows";
  TVM_FFI_ICHECK_EQ(block_residual.ndim(), 3)
      << "attn_res_rows_junction: block_residual must be [K, T, H]";
  TVM_FFI_ICHECK(num_blocks <= block_residual.size(0) && block_residual.size(1) == T &&
                 block_residual.size(2) == 7168)
      << "attn_res_rows_junction: block_residual must hold num_blocks snapshots of T rows";
  for (TensorView tensor : {partial, hidden, layer_residual, block_residual, res_weight,
                            rms_weight, out_norm_weight}) {
    TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(tensor.dtype()), bfloat16_code)
        << "attn_res_rows_junction: tensors must be bf16";
    CHECK_CONTIGUOUS(tensor);
  }
  for (TensorView weight : {res_weight, rms_weight, out_norm_weight}) {
    TVM_FFI_ICHECK_EQ(weight.numel(), 7168) << "attn_res_rows_junction: weights must have H elements";
  }
  const RowsJunctionArgs args{
      static_cast<long long>(partial_multicast),
      static_cast<long long>(hidden_multicast),
      reinterpret_cast<const long long*>(flag_peers.data_ptr()),
      column_ptr,
      static_cast<int>(rank),
      static_cast<int>(first_row),
      static_cast<int>(rows),
      static_cast<int>(ctas),
      N > 1 ? reinterpret_cast<const bf16_t*>(block_residual.data_ptr()) + first_row * 7168
            : nullptr,
      reinterpret_cast<bf16_t*>(layer_residual.data_ptr()),
      reinterpret_cast<const bf16_t*>(res_weight.data_ptr()),
      reinterpret_cast<const bf16_t*>(rms_weight.data_ptr()),
      reinterpret_cast<const bf16_t*>(out_norm_weight.data_ptr()),
      7168,
      static_cast<int>(T * 7168),
      static_cast<float>(rms_eps),
      ready_ptr,
      round,
      static_cast<int>(window_rows),
      static_cast<int>(windows),
      static_cast<unsigned long long>(timeout_ns)};
  const cudaError_t status =
      run_attn_res_rows_junction(args, N, has_delta, dev, get_stream(partial.device()));
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "attn_res_rows_junction: launch failed: " << cudaGetErrorString(status);
}

// Checks ``ready`` holds the signal slots of ``windows`` windows and the round.
static void check_ready(TensorView ready, int64_t windows, const char* op) {
  TVM_FFI_ICHECK(encode_dlpack_dtype(ready.dtype()) == int64_code && windows * 8 + 1 <= ready.numel())
      << op << ": ready has no signals of window " << windows - 1;
}

// Opens a round of windows on this rank: the signals after it and the junction launched after it use the new round.
void attn_res_rows_windows_open(TensorView ready) {
  cudaSetDevice(ready.device().device_id);
  check_ready(ready, 1, "attn_res_rows_windows_open");
  const cudaError_t status = run_rows_windows_open(
      reinterpret_cast<unsigned long long*>(ready.data_ptr()) + ready.numel() - 1,
      get_stream(ready.device()));
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "attn_res_rows_windows_open: launch failed: " << cudaGetErrorString(status);
}

// Signals ``window`` of this rank's staged partial ready to every rank's row junction.
void attn_res_rows_window_ready(TensorView ready_peers, TensorView ready, int64_t rank, int64_t window) {
  cudaSetDevice(ready.device().device_id);
  TVM_FFI_ICHECK_EQ(ready_peers.numel(), 8) << "attn_res_rows_window_ready: ready_peers must hold 8 ranks";
  TVM_FFI_ICHECK(rank >= 0 && rank < 8) << "attn_res_rows_window_ready: rank must be in [0, 8)";
  TVM_FFI_ICHECK(window >= 0) << "attn_res_rows_window_ready: window must not be negative";
  check_ready(ready, window + 1, "attn_res_rows_window_ready");
  const cudaError_t status = run_rows_window_ready(
      reinterpret_cast<const long long*>(ready_peers.data_ptr()),
      reinterpret_cast<const unsigned long long*>(ready.data_ptr()) + ready.numel() - 1,
      static_cast<int>(rank), static_cast<int>(window), get_stream(ready.device()));
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "attn_res_rows_window_ready: launch failed: " << cudaGetErrorString(status);
}

// Loads every row-junction kernel on the current device now, not lazily at a first launch.
void attn_res_rows_load(int64_t device) {
  cudaSetDevice(static_cast<int>(device));
  const cudaError_t status = load_rows_junction_kernels();
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "attn_res_rows_load: loading failed: " << cudaGetErrorString(status);
}

// Every rank's owned rows of a T-row tensor, multicast into ``gathered`` with the row junction's flags.
void attn_res_rows_gather(TensorView owned, TensorView gathered, int64_t gathered_multicast,
                          int64_t rows_total, TensorView flag_peers, int64_t flag_ctas,
                          int64_t rank) {
  cudaSetDevice(owned.device().device_id);
  const int64_t T = rows_total;
  TVM_FFI_ICHECK(T >= 1 && gathered.ndim() == 2 && gathered.size(0) >= T &&
                 gathered.size(1) == 7168)
      << "attn_res_rows_gather: gathered must hold [T, H]";
  TVM_FFI_ICHECK(rank >= 0 && rank < 8) << "attn_res_rows_gather: rank must be in [0, 8)";
  TVM_FFI_ICHECK_EQ(flag_peers.numel(), 8) << "attn_res_rows_gather: flag_peers must hold 8 ranks";
  TVM_FFI_ICHECK(flag_ctas >= 1) << "attn_res_rows_gather: the flags must pair a CTA";
  const int64_t share = (T + 7) / 8;
  const int64_t first_row = std::min(rank * share, T);
  const int64_t rows = std::min(share, T - first_row);
  TVM_FFI_ICHECK(owned.ndim() == 2 && owned.size(0) == rows && owned.size(1) == 7168)
      << "attn_res_rows_gather: owned must be this rank's " << rows << " rows";
  for (TensorView tensor : {owned, gathered}) {
    TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(tensor.dtype()), bfloat16_code)
        << "attn_res_rows_gather: tensors must be bf16";
    CHECK_CONTIGUOUS(tensor);
  }
  const int dev = owned.device().device_id;
  const int64_t ctas =
      std::min<int64_t>({std::max(attn_res_fwd_grid_size(dev) / 2, 1), share, flag_ctas});
  const cudaError_t status = run_rows_gather(
      reinterpret_cast<const bf16_t*>(owned.data_ptr()), static_cast<long long>(gathered_multicast),
      reinterpret_cast<const long long*>(flag_peers.data_ptr()), static_cast<int>(rank),
      static_cast<int>(first_row), static_cast<int>(rows), static_cast<int>(ctas),
      get_stream(owned.device()));
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "attn_res_rows_gather: launch failed: " << cudaGetErrorString(status);
}

// ``attn_res_junction`` with row owners: ``layer_residual`` holds this rank's ``ceil(T / 8)``-row share.
void attn_res_junction_owned(TensorView partial, TensorView recv, TensorView recv_peers,
                             TensorView gather, int64_t gather_multicast, int64_t rank,
                             TensorView layer_residual, bool has_delta, TensorView block_residual,
                             TensorView res_weight, TensorView rms_weight,
                             TensorView out_norm_weight, TensorView output, int64_t num_blocks,
                             double rms_eps, TensorView reduced,
                             Optional<TensorView> column_peers, Optional<TensorView> column_rows,
                             Optional<TensorView> columns, bool enable_pdl) {
  cudaSetDevice(partial.device().device_id);
  const int64_t T = partial.size(0);
  const int N = static_cast<int>(num_blocks) + 1;
  TVM_FFI_ICHECK_EQ(recv.ndim(), 3) << "attn_res_junction_owned: recv must be [ranks, R, H]";
  const int64_t ranks = recv.size(0);
  TVM_FFI_ICHECK(ranks == 4 || ranks == 8) << "attn_res_junction_owned: the junction reduces over 4 or 8 ranks";
  TVM_FFI_ICHECK(rank >= 0 && rank < ranks) << "attn_res_junction_owned: rank must be in [0, ranks)";
  TVM_FFI_ICHECK(T >= 1 && T <= std::numeric_limits<int>::max()) << "attn_res_junction_owned: T must fit in int32";
  const int64_t share = (T + ranks - 1) / ranks;
  const int64_t owned = row_share(static_cast<int>(T), static_cast<int>(ranks), static_cast<int>(rank)).count;
  TVM_FFI_ICHECK(N >= 1 && N <= 12) << "attn_res_junction_owned: N=" << N << " must be in [1, 12]";
  TVM_FFI_ICHECK_EQ(partial.ndim(), 2) << "attn_res_junction_owned: partial must be [T, H]";
  TVM_FFI_ICHECK_EQ(partial.size(1), 7168) << "attn_res_junction_owned: H must be 7168";
  TVM_FFI_ICHECK(T <= gather.size(0)) << "attn_res_junction_owned: T exceeds the mailbox";
  TVM_FFI_ICHECK(recv.size(1) >= share) << "attn_res_junction_owned: a share exceeds the receive slots";
  TVM_FFI_ICHECK_EQ(recv_peers.numel(), ranks) << "attn_res_junction_owned: recv_peers must hold every rank";
  TVM_FFI_ICHECK_EQ(layer_residual.ndim(), 2) << "attn_res_junction_owned: layer_residual must be [rows, H]";
  TVM_FFI_ICHECK_EQ(layer_residual.size(0), owned)
      << "attn_res_junction_owned: layer_residual must hold this rank's rows";
  TVM_FFI_ICHECK_EQ(layer_residual.size(1), 7168) << "attn_res_junction_owned: layer_residual H must be 7168";
  TVM_FFI_ICHECK_EQ(block_residual.ndim(), 3) << "attn_res_junction_owned: block_residual must be [K, T, H]";
  TVM_FFI_ICHECK(num_blocks <= block_residual.size(0) && block_residual.size(1) == T)
      << "attn_res_junction_owned: block_residual must hold num_blocks snapshots of T rows";
  TVM_FFI_ICHECK_EQ(block_residual.size(2), 7168) << "attn_res_junction_owned: block_residual H must be 7168";
  TVM_FFI_ICHECK(T * 7168 <= std::numeric_limits<int>::max())
      << "attn_res_junction_owned: the block-residual stride must fit in int32";
  for (TensorView tensor : {partial, recv, gather, layer_residual, block_residual, res_weight,
                            rms_weight, out_norm_weight, output}) {
    TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(tensor.dtype()), bfloat16_code)
        << "attn_res_junction_owned: tensors must be bf16";
    CHECK_CONTIGUOUS(tensor);
  }
  TVM_FFI_ICHECK_EQ(output.numel(), T * 7168) << "attn_res_junction_owned: output must be [T, H]";
  TVM_FFI_ICHECK(reduced.ndim() == 2 && reduced.size(0) >= share && reduced.size(1) == 7168)
      << "attn_res_junction_owned: reduced must hold a share of [rows, H]";
  TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(reduced.dtype()), bfloat16_code)
      << "attn_res_junction_owned: reduced must be bf16";
  CHECK_CONTIGUOUS(reduced);
  const long long* peers = nullptr;
  bf16_t* collected = nullptr;
  bf16_t* lamport_columns = nullptr;
  if (columns.has_value()) {
    TVM_FFI_ICHECK_EQ(ranks, 8) << "attn_res_junction_owned: the column blocks split H over 8 ranks";
    TVM_FFI_ICHECK(column_peers.has_value() && column_rows.has_value())
        << "attn_res_junction_owned: columns need column_peers and column_rows";
    TensorView peer_table = column_peers.value();
    TensorView rows_in = column_rows.value();
    TVM_FFI_ICHECK_EQ(peer_table.numel(), ranks) << "attn_res_junction_owned: column_peers must hold every rank";
    TVM_FFI_ICHECK(rows_in.ndim() == 2 && rows_in.size(0) >= T && rows_in.size(1) == 7168 / 8)
        << "attn_res_junction_owned: column_rows must hold T rows of a column block";
    lamport_columns = reinterpret_cast<bf16_t*>(rows_in.data_ptr());
    TensorView out = columns.value();
    TVM_FFI_ICHECK(out.ndim() == 2 && out.size(0) >= T && out.size(1) == 7168 / 8)
        << "attn_res_junction_owned: columns must hold T rows of a column block";
    TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(out.dtype()), bfloat16_code)
        << "attn_res_junction_owned: columns must be bf16";
    CHECK_CONTIGUOUS(out);
    peers = reinterpret_cast<const long long*>(peer_table.data_ptr());
    collected = reinterpret_cast<bf16_t*>(out.data_ptr());
  }
  const JunctionArgs args{
      reinterpret_cast<const bf16_t*>(partial.data_ptr()),
      reinterpret_cast<bf16_t*>(recv.data_ptr()),
      reinterpret_cast<const long long*>(recv_peers.data_ptr()),
      reinterpret_cast<bf16_t*>(gather.data_ptr()),
      static_cast<long long>(gather_multicast),
      static_cast<int>(rank),
      static_cast<int>(T),
      static_cast<int>(recv.size(1)),
      N > 1 ? reinterpret_cast<const bf16_t*>(block_residual.data_ptr()) : nullptr,
      reinterpret_cast<bf16_t*>(layer_residual.data_ptr()),
      reinterpret_cast<const bf16_t*>(res_weight.data_ptr()),
      reinterpret_cast<const bf16_t*>(rms_weight.data_ptr()),
      reinterpret_cast<const bf16_t*>(out_norm_weight.data_ptr()),
      reinterpret_cast<bf16_t*>(output.data_ptr()),
      7168,
      static_cast<int>(T * 7168),
      static_cast<float>(rms_eps)};
  const int dev = partial.device().device_id;
  const cudaError_t status =
      run_attn_res_junction_owned(args, static_cast<int>(ranks), reinterpret_cast<bf16_t*>(reduced.data_ptr()), peers,
                                  lamport_columns, collected, N,
                                  has_delta, dev, get_stream(partial.device()), enable_pdl);
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "attn_res_junction_owned: launch failed: " << cudaGetErrorString(status);
}

// Every rank's row_share of a T-row tensor into ``output`` on every rank, through ``gather``.
void attn_res_owned_gather(TensorView owned, TensorView gather, int64_t gather_multicast,
                           int64_t rank, int64_t ranks, int64_t rows, TensorView output,
                           bool enable_pdl) {
  cudaSetDevice(owned.device().device_id);
  TVM_FFI_ICHECK(ranks == 4 || ranks == 8) << "attn_res_owned_gather: ranks must be 4 or 8";
  TVM_FFI_ICHECK(rows >= 1 && rows <= gather.size(0)) << "attn_res_owned_gather: rows exceed the buffer";
  TVM_FFI_ICHECK(rank >= 0 && rank < ranks) << "attn_res_owned_gather: rank must be in [0, ranks)";
  TVM_FFI_ICHECK_EQ(owned.ndim(), 2) << "attn_res_owned_gather: owned must be [rows, H]";
  TVM_FFI_ICHECK_EQ(owned.size(0), row_share(static_cast<int>(rows), static_cast<int>(ranks), static_cast<int>(rank)).count)
      << "attn_res_owned_gather: owned must hold this rank's rows";
  TVM_FFI_ICHECK_EQ(output.numel(), rows * 7168) << "attn_res_owned_gather: output must be [rows, H]";
  for (TensorView tensor : {owned, gather, output}) {
    TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(tensor.dtype()), bfloat16_code)
        << "attn_res_owned_gather: tensors must be bf16";
    CHECK_CONTIGUOUS(tensor);
  }
  TVM_FFI_ICHECK_EQ(gather.size(gather.ndim() - 1), 7168) << "attn_res_owned_gather: H must be 7168";
  const int dev = owned.device().device_id;
  const cudaError_t status = run_owned_rows_gather(
      reinterpret_cast<const bf16_t*>(owned.data_ptr()), reinterpret_cast<bf16_t*>(gather.data_ptr()),
      static_cast<long long>(gather_multicast), static_cast<int>(rank), static_cast<int>(ranks),
      static_cast<int>(rows), reinterpret_cast<bf16_t*>(output.data_ptr()), dev,
      get_stream(owned.device()), enable_pdl);
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "attn_res_owned_gather: launch failed: " << cudaGetErrorString(status);
}

// attn_res_fwd_out_norm of this rank's row_share prefix + projected + shared, every rank's mixed rows into ``output``.
void attn_res_owned_mix(TensorView prefix, TensorView projected, TensorView shared,
                        TensorView gather, int64_t gather_multicast, int64_t rank, int64_t ranks,
                        int64_t rows, TensorView layer_residual, TensorView block_residual,
                        TensorView res_weight, TensorView rms_weight, TensorView out_norm_weight,
                        TensorView output, int64_t num_blocks, double rms_eps, bool enable_pdl) {
  cudaSetDevice(prefix.device().device_id);
  const int N = static_cast<int>(num_blocks) + 1;
  TVM_FFI_ICHECK(ranks == 4 || ranks == 8) << "attn_res_owned_mix: ranks must be 4 or 8";
  TVM_FFI_ICHECK(rank >= 0 && rank < ranks) << "attn_res_owned_mix: rank must be in [0, ranks)";
  TVM_FFI_ICHECK(N >= 1 && N <= 12) << "attn_res_owned_mix: N=" << N << " must be in [1, 12]";
  TVM_FFI_ICHECK(rows >= 1 && rows <= gather.size(0)) << "attn_res_owned_mix: rows exceed the mailbox";
  TVM_FFI_ICHECK(rows * 7168 <= std::numeric_limits<int>::max())
      << "attn_res_owned_mix: the block-residual stride must fit in int32";
  const int64_t owned = row_share(static_cast<int>(rows), static_cast<int>(ranks), static_cast<int>(rank)).count;
  for (TensorView tensor : {prefix, projected, shared, layer_residual}) {
    TVM_FFI_ICHECK(tensor.ndim() == 2 && tensor.size(0) == owned && tensor.size(1) == 7168)
        << "attn_res_owned_mix: the addends and layer_residual must be this rank's rows of [rows, 7168]";
  }
  TVM_FFI_ICHECK_EQ(block_residual.ndim(), 3) << "attn_res_owned_mix: block_residual must be [K, T, H]";
  TVM_FFI_ICHECK(num_blocks <= block_residual.size(0) && block_residual.size(1) == rows)
      << "attn_res_owned_mix: block_residual must hold num_blocks snapshots of every row";
  TVM_FFI_ICHECK_EQ(block_residual.size(2), 7168) << "attn_res_owned_mix: block_residual H must be 7168";
  TVM_FFI_ICHECK_EQ(gather.size(gather.ndim() - 1), 7168) << "attn_res_owned_mix: gather H must be 7168";
  TVM_FFI_ICHECK_EQ(output.numel(), rows * 7168) << "attn_res_owned_mix: output must be [rows, H]";
  for (TensorView tensor : {prefix, projected, shared, gather, layer_residual, block_residual,
                            res_weight, rms_weight, out_norm_weight, output}) {
    TVM_FFI_ICHECK_EQ(encode_dlpack_dtype(tensor.dtype()), bfloat16_code)
        << "attn_res_owned_mix: tensors must be bf16";
    CHECK_CONTIGUOUS(tensor);
  }
  const OwnedMixArgs args{
      reinterpret_cast<const bf16_t*>(prefix.data_ptr()),
      reinterpret_cast<const bf16_t*>(projected.data_ptr()),
      reinterpret_cast<const bf16_t*>(shared.data_ptr()),
      reinterpret_cast<bf16_t*>(gather.data_ptr()),
      static_cast<long long>(gather_multicast),
      static_cast<int>(rank),
      static_cast<int>(rows),
      N > 1 ? reinterpret_cast<const bf16_t*>(block_residual.data_ptr()) : nullptr,
      reinterpret_cast<bf16_t*>(layer_residual.data_ptr()),
      reinterpret_cast<const bf16_t*>(res_weight.data_ptr()),
      reinterpret_cast<const bf16_t*>(rms_weight.data_ptr()),
      reinterpret_cast<const bf16_t*>(out_norm_weight.data_ptr()),
      reinterpret_cast<bf16_t*>(output.data_ptr()),
      7168,
      static_cast<int>(rows * 7168),
      static_cast<float>(rms_eps)};
  const int dev = prefix.device().device_id;
  const cudaError_t status = run_attn_res_owned_mix(args, static_cast<int>(ranks), N, dev,
                                                    get_stream(prefix.device()), enable_pdl);
  TVM_FFI_ICHECK(status == cudaSuccess)
      << "attn_res_owned_mix: launch failed: " << cudaGetErrorString(status);
}

TVM_FFI_DLL_EXPORT_TYPED_FUNC(attn_res_fwd, attn_res_fwd);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(attn_res_fwd_out_norm, attn_res_fwd_out_norm);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(attn_res_fwd_on, attn_res_fwd_on);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(attn_res_fwd_plan, attn_res_fwd_plan);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(attn_res_junction, attn_res_junction);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(attn_res_junction_owned, attn_res_junction_owned);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(attn_res_owned_gather, attn_res_owned_gather);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(attn_res_owned_mix, attn_res_owned_mix);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(attn_res_rows_junction, attn_res_rows_junction);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(attn_res_rows_windows_open, attn_res_rows_windows_open);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(attn_res_rows_window_ready, attn_res_rows_window_ready);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(attn_res_rows_load, attn_res_rows_load);
TVM_FFI_DLL_EXPORT_TYPED_FUNC(attn_res_rows_gather, attn_res_rows_gather);
