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
 * ``cluster`` (1, 2 or 4) CTAs per token, bit-identical to online v2.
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

// One junction launch: ``partial`` [T, H] summed over 8 ranks through mailboxes, then mixed with the norm.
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

// Launches on the current device ``dev``; the sum is a delta for ``layer_residual`` with ``has_delta``.
cudaError_t run_attn_res_junction(const JunctionArgs& args, int N, bool has_delta, int dev,
                                  cudaStream_t stream, bool enable_pdl);

// One row-owned junction launch: rank ``rank`` sums, mixes and multicasts rows [first_row, first_row + rows).
struct RowsJunctionArgs {
  long long partial_multicast;    // multicast address of the staged partial's row 0
  long long hidden_multicast;     // multicast address of every rank's mixed rows [>= T, H]
  const long long* flag_peers;    // every rank's barrier flags, by rank, a slot per rank per CTA
  int rank;
  int first_row;
  int rows;
  int ctas;  // the same on every rank, at most the device keeps resident
  const bf16_t* block_residual;  // snapshot 0's row ``first_row``
  bf16_t* layer_residual;        // this rank's residual rows [rows, H]
  const bf16_t* res_weight;
  const bf16_t* rms_weight;
  const bf16_t* output_norm_weight;
  int block_stride_m;
  int block_stride_r;
  float rms_eps;
};

// Launches on the current device ``dev`` without PDL, so peers store into this rank's buffers only after its earlier kernels.
cudaError_t run_attn_res_rows_junction(const RowsJunctionArgs& args, int N, bool has_delta,
                                       int dev, cudaStream_t stream);

// Multicasts this rank's ``rows`` rows at ``first_row`` into every rank's copy, with the row junction's barrier.
cudaError_t run_rows_gather(const bf16_t* owned, long long gathered_multicast,
                            const long long* flag_peers, int rank, int first_row, int rows,
                            int ctas, cudaStream_t stream);

// Stores this rank's residual rows at ``first_row`` as 896-column blocks into every rank's [>= T, H / 8] copy.
cudaError_t run_rows_scatter(const bf16_t* owned, const long long* column_peers,
                             const long long* flag_peers, int rank, int first_row, int rows,
                             int ctas, cudaStream_t stream);
