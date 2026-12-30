// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/loader/read_scheduler.h"

#include <algorithm>
#include <functional>
#include <iterator>
#include <ranges>
#include <utility>
#include <vector>

#include "futuretensor/base/alignment.h"
#include "futuretensor/base/assert.h"

namespace futuretensor {

ReadScheduler::ReadScheduler(const std::vector<LoadEntry>& entries, const std::vector<SourceFile>& files,
                             std::size_t staging_buffer_size, std::size_t chunk_size, std::size_t slot_count)
    : entries_{entries},
      files_{files},
      chunk_size_{chunk_size},
      reservations_{staging_buffer_size},
      slot_reads_(slot_count, reads_.end()) {
  reads_with_unsubmitted_chunks_.reserve(kMaxSubmittingTensors);
  free_slots_.reserve(slot_count);
  std::ranges::reverse_copy(std::views::iota(0, static_cast<int>(slot_count)), std::back_inserter(free_slots_));
}

Status ReadScheduler::AddClaims(std::vector<std::int64_t> entry_indices) {
  Assert(!HasUnreservedClaim(), "Previous claim batch still has unreserved entries");
  const auto invalid = std::ranges::find_if(entry_indices, [count = entries_.size()](std::int64_t index) {
    return index < 0 || std::cmp_greater_equal(index, count);
  });
  if (invalid != entry_indices.end()) {
    return Internal("Invalid entry_index={} in claimed batch, must be in [0, {})", *invalid, entries_.size());
  }
  claim_batch_ = std::move(entry_indices);
  next_claim_index_ = 0;
  claims_exhausted_ = claim_batch_.empty();
  return OkStatus();
}

ReadScheduler::Step ReadScheduler::Next(bool use_mappings) {
  Step step;
  if (free_slots_.empty()) {
    return step;
  }
  const auto selected = SelectLeastLoadedTensor(use_mappings, step);
  if (selected != reads_with_unsubmitted_chunks_.end()) {
    step.read = TakeNextChunk(selected);
  }
  return step;
}

std::optional<StagingCopyTask> ReadScheduler::FinishRead(int slot_id, bool succeeded) {
  const TensorReads::iterator read = slot_reads_[static_cast<std::size_t>(slot_id)];
  --read->second.pending_chunks;
  read->second.failed = read->second.failed || !succeeded;
  free_slots_.push_back(slot_id);
  return read->second.Staged() ? std::optional{CopyTaskOf(read)} : std::nullopt;
}

void ReadScheduler::Release(std::size_t entry_index) {
  const auto read = reads_.find(entry_index);
  Assert(read != reads_.end(), "Release of unknown staged tensor");
  const TensorRead& tensor = read->second;
  reservations_.Release(tensor.staging_offset, tensor.padded_size, tensor.from_mapping);
  reads_.erase(read);
}

std::optional<ReadScheduler::TensorReads::iterator> ReadScheduler::TryReserveNextClaim(bool use_mappings) {
  const auto entry_index = static_cast<std::size_t>(claim_batch_[next_claim_index_]);
  const std::size_t padded_size = entries_[entry_index].PaddedReadSize();
  const bool from_mapping = use_mappings && entries_[entry_index].size >= kMinMappedTensorSize;
  const auto staging_offset = reservations_.Reserve(padded_size, from_mapping);
  if (!staging_offset) {
    return std::nullopt;
  }
  ++next_claim_index_;
  return reads_
      .emplace(entry_index, TensorRead{.staging_offset = *staging_offset,
                                       .padded_size = padded_size,
                                       .submitted_bytes = from_mapping ? padded_size : 0,
                                       .from_mapping = from_mapping})
      .first;
}

ReadScheduler::SubmittingReads::iterator ReadScheduler::SelectLeastLoadedTensor(bool use_mappings, Step& step) {
  SubmittingReads& submitting = reads_with_unsubmitted_chunks_;
  auto least_loaded = std::ranges::min_element(submitting, std::ranges::less{},
                                               [](const auto& read) { return read->second.pending_chunks; });
  const auto new_tensor_would_be_least_loaded = [&] {
    return least_loaded == submitting.end() || (*least_loaded)->second.pending_chunks > 0;
  };
  while (new_tensor_would_be_least_loaded() && submitting.size() < kMaxSubmittingTensors && HasUnreservedClaim()) {
    const std::optional<TensorReads::iterator> reserved = TryReserveNextClaim(use_mappings);
    if (!reserved) {
      break;
    }
    step.reserved = true;
    if ((*reserved)->second.FullySubmitted()) {
      step.ready.push_back(CopyTaskOf(*reserved));
    } else {
      least_loaded = submitting.insert(submitting.end(), *reserved);
    }
  }
  return least_loaded;
}

ReadRequest ReadScheduler::TensorRead::TakeChunk(const LoadEntry& entry, std::size_t file_size,
                                                 std::size_t chunk_size) {
  const std::size_t file_offset = RoundDown(entry.file_offset, PageSize()) + submitted_bytes;
  const std::size_t aligned_size = std::min(chunk_size, padded_size - submitted_bytes);
  const ReadRequest request{
      .aligned_size = aligned_size,
      .readable_size = std::min(aligned_size, file_size - file_offset),
      .file_index = entry.file_index,
      .file_offset = file_offset,
      .staging_offset = staging_offset + submitted_bytes,
  };
  submitted_bytes += aligned_size;
  ++pending_chunks;
  return request;
}

ReadScheduler::ChunkRead ReadScheduler::TakeNextChunk(SubmittingReads::iterator selected) {
  const TensorReads::iterator reading = *selected;
  TensorRead& read = reading->second;
  const LoadEntry& entry = entries_[reading->first];
  const int slot_id = free_slots_.back();
  free_slots_.pop_back();
  slot_reads_[static_cast<std::size_t>(slot_id)] = reading;
  const ReadRequest request = read.TakeChunk(entry, files_[entry.file_index].size, chunk_size_);
  if (read.FullySubmitted()) {
    reads_with_unsubmitted_chunks_.erase(selected);
  }
  return ChunkRead{.slot_id = slot_id, .request = request};
}

StagingCopyTask ReadScheduler::CopyTaskOf(TensorReads::const_iterator read) const {
  return StagingCopyTask{
      .entry_index = read->first,
      .tensor_staging_offset = read->second.staging_offset + entries_[read->first].file_offset % PageSize(),
      .from_mapping = read->second.from_mapping,
  };
}

}  // namespace futuretensor
