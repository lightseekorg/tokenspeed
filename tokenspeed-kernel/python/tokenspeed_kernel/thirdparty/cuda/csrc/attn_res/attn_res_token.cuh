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
 * Token-parallel AttnRes forward (attn_res_fwd_token.cu): one cluster of
 * ``cluster`` (1, 2 or 4) CTAs per token, bit-identical to online v2. The
 * junction variant runs the TP8 all-reduce of the layer residual first.
 */
#pragma once

#include "attn_res.cuh"

// Tokens the token kernel keeps resident at once on device ``dev``, into ``rows``.
cudaError_t attn_res_fwd_token_resident_rows(int N, int cluster, bool has_delta,
                                             bool has_output_norm, int dev, int num_sm,
                                             int* rows);

// Launches on ``dev``, which must be the current device.
cudaError_t run_attn_res_fwd_token(const bf16_t* block_residual, bf16_t* layer_residual,
                                   const bf16_t* delta, const bf16_t* res_weight,
                                   const bf16_t* rms_weight,
                                   const bf16_t* output_norm_weight, bf16_t* output,
                                   int N, int T, int block_stride_m, int block_stride_r,
                                   float rms_eps, int cluster, int dev,
                                   cudaStream_t stream, bool enable_pdl);

// One junction launch: this rank's ``partial`` [T, H] rows are all-reduced over 8 ranks
// through symmetric mailboxes, then mixed as attn_res_fwd with the output norm.
struct JunctionArgs {
  const bf16_t* partial;
  bf16_t* recv;                 // this rank's receive slots [8, recv_rows, H]
  const long long* recv_peers;  // every rank's ``recv`` address, by rank
  bf16_t* gather;               // this rank's reduced rows [>= T, H]
  long long gather_multicast;   // multicast address of every rank's ``gather``
  int rank;
  int T;
  int recv_rows;
  const bf16_t* block_residual;
  bf16_t* layer_residual;
  const bf16_t* res_weight;
  const bf16_t* rms_weight;
  const bf16_t* output_norm_weight;
  bf16_t* output;
  int block_stride_m;
  int block_stride_r;
  float rms_eps;
};

// CTAs of the junction kernel device ``dev`` keeps resident at once, into ``ctas``.
cudaError_t attn_res_junction_resident_ctas(int N, bool has_delta, int dev, int* ctas);

// Launches on ``dev``, which must be the current device; the reduced rows are a delta
// for ``layer_residual`` with ``has_delta``, else its new rows.
cudaError_t run_attn_res_junction(const JunctionArgs& args, int N, bool has_delta, int dev,
                                  cudaStream_t stream, bool enable_pdl);
