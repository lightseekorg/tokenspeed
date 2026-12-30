// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <vector>

#include "futuretensor/base/status.h"
#include "futuretensor/io/host_staging_buffer.h"
#include "futuretensor/io/io_types.h"
#include "futuretensor/loader/load_entry.h"
#include "futuretensor/loader/staging_copy_task.h"
#include "futuretensor/loader/staging_reservations.h"

namespace futuretensor {

// Only resume waiting fibers after the scheduler has finished updating its state.
class ReadScheduler {
 public:
  // Bound the scan for the tensor with the fewest outstanding chunks.
  static constexpr std::size_t kMaxSubmittingTensors = 8;
  // Staging smaller tensors avoids repeatedly pinning segments for size-ordered reads.
  static constexpr std::size_t kMinMappedTensorSize = 2 * HostStagingBuffer::kRegistrationSegmentSize;

  struct ChunkRead {
    int slot_id{0};
    ReadRequest request{};
  };

  struct Step {
    std::optional<ChunkRead> read{};
    // Mapped and empty tensors need no read.
    std::vector<StagingCopyTask> ready{};
    // A reservation can succeed without issuing a read.
    bool reserved{false};
  };

  // `entries` and `files` must outlive the scheduler.
  ReadScheduler(const std::vector<LoadEntry>& entries, const std::vector<SourceFile>& files,
                std::size_t staging_buffer_size, std::size_t chunk_size, std::size_t slot_count);
  ReadScheduler(const ReadScheduler&) = delete;
  ReadScheduler& operator=(const ReadScheduler&) = delete;

  // Finish reserving a batch before adding another. An empty batch ends claims.
  Status AddClaims(std::vector<std::int64_t> entry_indices);
  bool HasUnreservedClaim() const { return next_claim_index_ != claim_batch_.size(); }
  bool ClaimsExhausted() const { return claims_exhausted_; }
  // A step without a read can also mean all slots are busy.
  bool AllSubmitted() const { return claims_exhausted_ && reads_with_unsubmitted_chunks_.empty(); }

  Step Next(bool use_mappings);
  // The last completion returns a copy task only if all chunks succeeded.
  std::optional<StagingCopyTask> FinishRead(int slot_id, bool succeeded);
  void Release(std::size_t entry_index);

  bool HoldsTensors() const { return !reads_.empty(); }
  std::size_t FreeStagingBytes() const { return reservations_.FreeBytes(); }
  std::size_t ReservedBytes() const { return reservations_.ReservedBytes(); }
  std::size_t StagingEnd() const { return reservations_.StagingEnd(); }

 private:
  struct TensorRead {
    std::size_t staging_offset{0};
    std::size_t padded_size{0};
    std::size_t submitted_bytes{0};
    std::size_t pending_chunks{0};
    bool failed{false};
    bool from_mapping{false};

    ReadRequest TakeChunk(const LoadEntry& entry, std::size_t file_size, std::size_t chunk_size);
    bool FullySubmitted() const { return submitted_bytes == padded_size; }
    bool Staged() const { return !failed && pending_chunks == 0 && FullySubmitted(); }
  };
  using TensorReads = std::map<std::size_t, TensorRead>;
  using SubmittingReads = std::vector<TensorReads::iterator>;

  std::optional<TensorReads::iterator> TryReserveNextClaim(bool use_mappings);
  SubmittingReads::iterator SelectLeastLoadedTensor(bool use_mappings, Step& step);
  ChunkRead TakeNextChunk(SubmittingReads::iterator selected);
  StagingCopyTask CopyTaskOf(TensorReads::const_iterator read) const;

  const std::vector<LoadEntry>& entries_;
  const std::vector<SourceFile>& files_;
  const std::size_t chunk_size_;

  StagingReservations reservations_;

  std::vector<std::int64_t> claim_batch_;
  std::size_t next_claim_index_{0};
  bool claims_exhausted_{false};

  TensorReads reads_;
  SubmittingReads reads_with_unsubmitted_chunks_;
  std::vector<int> free_slots_;
  std::vector<TensorReads::iterator> slot_reads_;
};

}  // namespace futuretensor
