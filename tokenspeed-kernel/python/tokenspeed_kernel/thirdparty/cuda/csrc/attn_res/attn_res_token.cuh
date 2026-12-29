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

// Rank ``rank``'s consecutive rows of T over R ranks, the first T % R ranks one more (the runtime's scatter_count split).
struct RowShare {
  int first;
  int count;
};

__host__ __device__ inline RowShare row_share(int T, int R, int rank) {
  const int base = T / R;
  const int extra = T % R;
  return {rank * base + (rank < extra ? rank : extra), base + (rank < extra ? 1 : 0)};
}

// The rank whose row_share holds row ``token`` of T.
__host__ __device__ inline int row_share_owner(int token, int T, int R) {
  const int base = T / R;
  const int extra = T % R;
  const int cut = extra * (base + 1);
  return token < cut ? token / (base + 1) : extra + (token - cut) / base;
}

// One junction launch: ``partial`` [T, H] summed over 4 or 8 ranks through mailboxes, then mixed with the norm.
struct JunctionArgs {
  const bf16_t* partial;
  bf16_t* recv;                 // this rank's receive slots [ranks, recv_rows, H]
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
cudaError_t run_attn_res_junction(const JunctionArgs& args, int ranks, int N, bool has_delta,
                                  int dev, cudaStream_t stream, bool enable_pdl);

// ``run_attn_res_junction`` with the row_share owners; non-null ``columns`` (8 ranks) collect this rank's residual block.
cudaError_t run_attn_res_junction_owned(const JunctionArgs& args, int ranks, bf16_t* reduced,
                                        const long long* column_peers, bf16_t* column_rows,
                                        bf16_t* columns, int N, bool has_delta, int dev,
                                        cudaStream_t stream, bool enable_pdl);

// One owned mix launch: rank ``rank`` forms, mixes and multicasts its row_share of T rows; every rank collects them.
struct OwnedMixArgs {
  const bf16_t* prefix;          // this rank's rows [count, H] of the three addends
  const bf16_t* projected;
  const bf16_t* shared;
  bf16_t* gather;                // this rank's Lamport rows [>= T, H]
  long long gather_multicast;    // multicast address of every rank's ``gather``
  int rank;
  int T;
  const bf16_t* block_residual;  // snapshot 0's row 0, or null without snapshots
  bf16_t* layer_residual;        // this rank's residual rows [count, H]; may be ``prefix``
  const bf16_t* res_weight;
  const bf16_t* rms_weight;
  const bf16_t* output_norm_weight;
  bf16_t* output;                // every mixed row [T, H]
  int block_stride_m;
  int block_stride_r;
  float rms_eps;
};

// Launches on the current device ``dev`` over 4 or 8 ranks.
cudaError_t run_attn_res_owned_mix(const OwnedMixArgs& args, int ranks, int N, int dev,
                                   cudaStream_t stream, bool enable_pdl);

// Every rank's owned rows of a T-row tensor into ``output`` on every rank, through ``gather``'s Lamport rows.
cudaError_t run_owned_rows_gather(const bf16_t* owned, bf16_t* gather, long long gather_multicast,
                                  int rank, int ranks, int T, bf16_t* output, int dev,
                                  cudaStream_t stream, bool enable_pdl);

// One row-owned junction launch: rank ``rank`` sums, mixes and multicasts rows [first_row, first_row + rows).
struct RowsJunctionArgs {
  long long partial_multicast;    // multicast address of the staged partial's row 0
  long long hidden_multicast;     // multicast address of every rank's mixed rows [>= T, H]
  const long long* flag_peers;    // every rank's barrier flags, by rank, a slot per rank per CTA
  const long long* column_peers;  // every rank's residual column block [>= T, H / 8], or null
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
  const unsigned long long* ready;  // this rank's window signals [windows, ranks], or null for rows ready at launch
  const unsigned long long* round;  // the round of windows the producer stream opened before this launch
  int window_rows;               // rows of each window of a rank's share
  int windows;                   // windows of a rank's share
  unsigned long long timeout_ns;  // with ``ready``, bound of the launch's barriers and window waits together, past which it traps
};

// Launches on the current device ``dev`` without PDL, so peers store into this rank's buffers only after its earlier kernels.
cudaError_t run_attn_res_rows_junction(const RowsJunctionArgs& args, int N, bool has_delta,
                                       int dev, cudaStream_t stream);

// Opens a new round of windows on this rank.
cudaError_t run_rows_windows_open(unsigned long long* round, cudaStream_t stream);

// Signals ``window`` of this rank's staged partial ready to every rank's junction, stamped with this rank's round.
cudaError_t run_rows_window_ready(const long long* ready_peers, const unsigned long long* round, int rank,
                                  int window, cudaStream_t stream);

// Loads every row-junction kernel now, so that no launch beside a waiting junction loads a module lazily.
cudaError_t load_rows_junction_kernels();

// Multicasts this rank's ``rows`` rows at ``first_row`` into every rank's copy, with the row junction's barrier.
cudaError_t run_rows_gather(const bf16_t* owned, long long gathered_multicast,
                            const long long* flag_peers, int rank, int first_row, int rows,
                            int ctas, cudaStream_t stream);
