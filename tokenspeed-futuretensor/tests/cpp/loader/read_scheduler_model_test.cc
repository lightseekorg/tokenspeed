// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <optional>
#include <utility>
#include <vector>

#include "base/test_macros.h"
#include "futuretensor/base/alignment.h"
#include "futuretensor/io/io_types.h"
#include "futuretensor/loader/load_entry.h"
#include "futuretensor/loader/read_scheduler.h"
#include "futuretensor/loader/staging_copy_task.h"
#include "model/model_random.h"

namespace futuretensor::test {

namespace {

// A walk that stops making progress fails instead of hanging.
constexpr std::size_t kMaxWalkSteps = 200000;

// Bytes of one allocator that reservations own, kept apart from the scheduler's own bookkeeping.
class ShadowRanges {
 public:
  explicit ShadowRanges(std::size_t capacity) : capacity_{capacity} {}

  // False when the range leaves the buffer or overlaps one that is still owned.
  bool Claim(std::size_t begin, std::size_t size, std::size_t owner) {
    if (size == 0 || begin > capacity_ || size > capacity_ - begin) {
      return false;
    }
    const auto after = ranges_.lower_bound(begin);
    if (after != ranges_.end() && after->first < begin + size) {
      return false;
    }
    if (after != ranges_.begin() && std::prev(after)->second.end > begin) {
      return false;
    }
    ranges_.emplace(begin, Range{.end = begin + size, .owner = owner});
    used_bytes_ += size;
    return true;
  }

  std::optional<std::size_t> OwnerAt(std::size_t offset) const {
    const auto after = ranges_.upper_bound(offset);
    if (after == ranges_.begin()) {
      return std::nullopt;
    }
    const Range& range = std::prev(after)->second;
    return offset < range.end ? std::optional{range.owner} : std::nullopt;
  }

  bool Release(std::size_t begin, std::size_t owner) {
    const auto range = ranges_.find(begin);
    if (range == ranges_.end() || range->second.owner != owner) {
      return false;
    }
    used_bytes_ -= range->second.end - begin;
    ranges_.erase(range);
    return true;
  }

  std::size_t UsedBytes() const { return used_bytes_; }

 private:
  struct Range {
    std::size_t end;
    std::size_t owner;
  };

  std::size_t capacity_;
  std::size_t used_bytes_{0};
  std::map<std::size_t, Range> ranges_;
};

struct Workload {
  std::vector<LoadEntry> entries{};
  std::vector<SourceFile> files{};
  std::size_t chunk_size{0};
  std::size_t staging_size{0};
  std::size_t slot_count{0};
};

Workload MakeWorkload(ModelRandom& random) {
  const std::size_t page = PageSize();
  const std::size_t mapped = ReadScheduler::kMinMappedTensorSize;
  Workload workload;
  // A tensor of mappable size is read in chunks when mappings are off. Large chunks keep that walk short.
  const std::size_t large_count = random.Chance(1, 3) ? 1 + random.Below(3) : 0;
  workload.chunk_size = large_count != 0 ? 256 * page : page * (1 + random.Below(3));
  workload.slot_count = random.Pick(std::vector<std::size_t>{1, 2, 3, 4, 9, 12});
  const std::size_t chunk = workload.chunk_size;
  const std::vector<std::size_t> small_sizes{0,         1,     page - 1,  page,      page + 1,
                                             chunk - 1, chunk, chunk + 1, 2 * chunk, 3 * chunk + page / 2};
  const std::vector<std::size_t> large_sizes{mapped - 1, mapped, mapped + 1, mapped + page + 3};
  // The next tensor can share the last page of the previous one, or start anywhere in a later page.
  const std::vector<std::size_t> gaps{0, 1, page - 1, page, page + 7};

  const std::size_t file_count = 1 + random.Below(3);
  std::vector<std::size_t> file_ends(file_count, 0);
  const std::size_t entry_count = 8 + random.Below(25);
  std::size_t largest_staging_size = page;
  for (std::size_t i = 0; i < entry_count; ++i) {
    const std::size_t file_index = random.Below(file_count);
    const std::size_t file_offset = file_ends[file_index] + random.Pick(gaps);
    const std::size_t size = random.Pick(i < large_count ? large_sizes : small_sizes);
    LoadEntry entry{.file_index = file_index, .file_offset = file_offset, .size = size, .target_ranks = {0}};
    largest_staging_size = std::max(largest_staging_size, entry.StagingSize());
    file_ends[file_index] = file_offset + size;
    workload.entries.push_back(std::move(entry));
  }
  // A file ends with its last tensor, so the last page of that tensor usually reaches past the end of the file.
  for (const std::size_t file_end : file_ends) {
    workload.files.push_back(SourceFile{.filename = "file", .size = file_end});
  }
  // Tight staging makes reservations wait for releases. Roomy staging lets many tensors submit at once.
  workload.staging_size =
      random.Chance(1, 2) ? largest_staging_size + page * random.Below(4) : 4 * largest_staging_size + 16 * page;
  return workload;
}

enum class Phase : std::uint8_t {
  kUnclaimed,
  // Claimed in a batch, waiting for staging room.
  kUnreserved,
  // Holds a reservation while chunks are submitted or in flight.
  kReserving,
  // Its copy task was returned.
  kStaged,
  // Every chunk completed and at least one failed, so no copy task follows.
  kFailed,
  kReleased,
};

struct ModelRead {
  Phase phase{Phase::kUnclaimed};
  std::size_t staging_offset{0};
  std::size_t submitted_bytes{0};
  std::size_t pending_chunks{0};
  bool failed{false};
  bool from_mapping{false};
  bool copy_task_seen{false};
  std::vector<bool> page_submitted{};
};

// Drives one scheduler with random operations and checks every result against the reference model.
class SchedulerWalk {
 public:
  explicit SchedulerWalk(std::uint64_t seed)
      : seed_{seed},
        random_{seed},
        workload_{MakeWorkload(random_)},
        scheduler_{workload_.entries, workload_.files, workload_.staging_size, workload_.chunk_size,
                   workload_.slot_count},
        staging_{workload_.staging_size},
        mapped_{workload_.staging_size},
        reads_(workload_.entries.size()),
        mapping_mode_{random_.Below(3)},
        failure_percent_{random_.Pick(std::vector<std::size_t>{0, 0, 5, 25})} {
    for (std::size_t entry_index = 0; entry_index < workload_.entries.size(); ++entry_index) {
      unclaimed_.push_back(entry_index);
    }
    random_.Shuffle(unclaimed_);
  }

  void Run() {
    std::size_t step = 0;
    for (; released_count_ != workload_.entries.size() || !claims_exhausted_; ++step) {
      CATCH_CAPTURE(seed_, step);
      CATCH_REQUIRE(step < kMaxWalkSteps);
      const std::size_t choice = random_.Below(10);
      if (choice < 2 && !claims_exhausted_ && next_claim_ == batch_.size()) {
        AddClaims();
      } else if (choice < 5 && !in_flight_.empty()) {
        FinishRead();
      } else if (choice < 7 && !releasable_.empty()) {
        Release();
      } else {
        Next();
      }
      CheckObservableState();
    }
    CATCH_CAPTURE(seed_, step);
    CATCH_CHECK(scheduler_.AllSubmitted());
    CATCH_CHECK_FALSE(scheduler_.HoldsTensors());
    CATCH_CHECK(scheduler_.ReservedBytes() == 0);
    CATCH_CHECK(scheduler_.FreeStagingBytes() == workload_.staging_size);
    CATCH_CHECK(staging_.UsedBytes() + mapped_.UsedBytes() == 0);
  }

 private:
  // Storage stops using mappings for good once pinning one fails. Some walks also flip freely.
  bool PickUseMappings() {
    if (mapping_mode_ == 0) {
      return false;
    }
    if (mapping_mode_ == 2) {
      return random_.Chance(1, 2);
    }
    mapping_pin_failed_ = mapping_pin_failed_ || random_.Chance(1, 40);
    return !mapping_pin_failed_;
  }

  void AddClaims() {
    std::vector<std::int64_t> claims;
    const std::size_t claim_count = std::min(unclaimed_.size(), 1 + random_.Below(6));
    batch_.clear();
    for (std::size_t i = 0; i < claim_count; ++i) {
      const std::size_t entry_index = unclaimed_.back();
      unclaimed_.pop_back();
      reads_[entry_index].phase = Phase::kUnreserved;
      batch_.push_back(entry_index);
      claims.push_back(static_cast<std::int64_t>(entry_index));
    }
    CATCH_REQUIRE(scheduler_.AddClaims(std::move(claims)).ok());
    next_claim_ = 0;
    claims_exhausted_ = batch_.empty();
  }

  // The fewest reads in flight among tensors that still have chunks to submit.
  std::optional<std::size_t> LeastPendingChunks() const {
    std::optional<std::size_t> least;
    for (std::size_t entry_index = 0; entry_index < reads_.size(); ++entry_index) {
      const ModelRead& read = reads_[entry_index];
      if (read.phase == Phase::kReserving && read.submitted_bytes < workload_.entries[entry_index].PaddedReadSize()) {
        least = std::min(least.value_or(read.pending_chunks), read.pending_chunks);
      }
    }
    return least;
  }

  // The scheduler reserves claims in batch order, so a new reservation is always the next claim.
  std::size_t ReserveNextClaim(std::size_t staging_offset, bool from_mapping) {
    CATCH_REQUIRE(next_claim_ < batch_.size());
    const std::size_t entry_index = batch_[next_claim_++];
    const LoadEntry& entry = workload_.entries[entry_index];
    ModelRead& read = reads_[entry_index];
    CATCH_REQUIRE(read.phase == Phase::kUnreserved);
    CATCH_REQUIRE(staging_offset % PageSize() == 0);
    // Fails when the scheduler hands out bytes that another tensor still owns.
    CATCH_REQUIRE((from_mapping ? mapped_ : staging_).Claim(staging_offset, entry.StagingSize(), entry_index));
    const std::size_t padded_size = entry.PaddedReadSize();
    read.phase = Phase::kReserving;
    read.staging_offset = staging_offset;
    read.from_mapping = from_mapping;
    read.submitted_bytes = from_mapping ? padded_size : 0;
    read.page_submitted.assign(from_mapping ? 0 : padded_size / PageSize(), false);
    ++held_count_;
    if (!from_mapping) {
      reserved_bytes_ += padded_size;
      if (padded_size != 0) {
        staging_end_ = std::max(staging_end_, staging_offset + padded_size);
      }
    }
    return entry_index;
  }

  void Next() {
    const std::size_t page = PageSize();
    const bool use_mappings = PickUseMappings();
    const bool every_slot_busy = in_flight_.size() == workload_.slot_count;
    const bool held_nothing = held_count_ == 0;
    const bool had_unreserved_claim = next_claim_ != batch_.size();
    const ReadScheduler::Step step = scheduler_.Next(use_mappings);
    if (every_slot_busy) {
      CATCH_REQUIRE_FALSE(step.read.has_value());
      CATCH_REQUIRE(step.ready.empty());
      CATCH_REQUIRE_FALSE(step.reserved);
      return;
    }

    std::size_t reserved_count = 0;
    for (const StagingCopyTask& task : step.ready) {
      CATCH_REQUIRE(next_claim_ < batch_.size());
      const std::size_t entry_index = batch_[next_claim_];
      const LoadEntry& entry = workload_.entries[entry_index];
      const bool from_mapping = use_mappings && entry.size >= ReadScheduler::kMinMappedTensorSize;
      // Only empty and mapped tensors are ready without a read.
      CATCH_REQUIRE((entry.size == 0 || from_mapping));
      CATCH_REQUIRE(task.entry_index == entry_index);
      CATCH_REQUIRE(task.from_mapping == from_mapping);
      CATCH_REQUIRE(task.tensor_staging_offset >= entry.file_offset % page);
      ReserveNextClaim(task.tensor_staging_offset - entry.file_offset % page, from_mapping);
      MarkCopyTaskSeen(entry_index);
      ++reserved_count;
    }

    if (step.read) {
      const ReadRequest& request = step.read->request;
      const int slot_id = step.read->slot_id;
      CATCH_REQUIRE(slot_id >= 0);
      CATCH_REQUIRE(std::cmp_less(slot_id, workload_.slot_count));
      CATCH_REQUIRE_FALSE(in_flight_.contains(slot_id));

      std::optional<std::size_t> owner = staging_.OwnerAt(request.staging_offset);
      if (!owner) {
        // A tensor starts submitting only when every tensor already submitting has a read in flight.
        CATCH_REQUIRE(submitting_count_ < ReadScheduler::kMaxSubmittingTensors);
        CATCH_REQUIRE(LeastPendingChunks().value_or(1) > 0);
        owner = ReserveNextClaim(request.staging_offset, false);
        const LoadEntry& reserved = workload_.entries[*owner];
        CATCH_REQUIRE(reserved.size != 0);
        CATCH_REQUIRE_FALSE((use_mappings && reserved.size >= ReadScheduler::kMinMappedTensorSize));
        ++submitting_count_;
        ++reserved_count;
      }
      const LoadEntry& entry = workload_.entries[*owner];
      ModelRead& read = reads_[*owner];
      const std::size_t padded_size = entry.PaddedReadSize();
      CATCH_REQUIRE(read.phase == Phase::kReserving);
      CATCH_REQUIRE_FALSE(read.from_mapping);
      CATCH_REQUIRE(read.submitted_bytes < padded_size);
      // The tensor with the fewest reads in flight gets the free slot.
      CATCH_REQUIRE(read.pending_chunks == LeastPendingChunks().value_or(read.pending_chunks + 1));

      // The chunk is whole pages inside the tensor's reservation and reads the matching pages of its file.
      const std::size_t offset_in_tensor = request.staging_offset - read.staging_offset;
      CATCH_REQUIRE(offset_in_tensor % page == 0);
      CATCH_REQUIRE(offset_in_tensor < padded_size);
      CATCH_REQUIRE(request.aligned_size != 0);
      CATCH_REQUIRE(request.aligned_size % page == 0);
      CATCH_REQUIRE(request.aligned_size <= workload_.chunk_size);
      CATCH_REQUIRE(request.aligned_size <= padded_size - offset_in_tensor);
      // Only the chunk that ends the tensor is shorter than the chunk size.
      CATCH_REQUIRE(
          (request.aligned_size == workload_.chunk_size || offset_in_tensor + request.aligned_size == padded_size));
      const std::size_t file_size = workload_.files[entry.file_index].size;
      CATCH_REQUIRE(request.file_index == entry.file_index);
      CATCH_REQUIRE(request.file_offset == RoundDown(entry.file_offset, page) + offset_in_tensor);
      CATCH_REQUIRE(request.file_offset < file_size);
      CATCH_REQUIRE(request.readable_size == std::min(request.aligned_size, file_size - request.file_offset));
      CATCH_REQUIRE(request.bytes_completed == 0);

      std::size_t resubmitted_pages = 0;
      const std::size_t first_page = offset_in_tensor / page;
      for (std::size_t i = first_page; i < first_page + request.aligned_size / page; ++i) {
        resubmitted_pages += read.page_submitted[i] ? 1 : 0;
        read.page_submitted[i] = true;
      }
      CATCH_REQUIRE(resubmitted_pages == 0);
      // No page repeats and none leaves the padded range, so submitting all the bytes submits every page once.
      read.submitted_bytes += request.aligned_size;
      ++read.pending_chunks;
      if (read.submitted_bytes == padded_size) {
        --submitting_count_;
      }
      in_flight_.emplace(slot_id, *owner);
    } else {
      // A free slot always takes a chunk from a tensor that has one left.
      CATCH_REQUIRE(submitting_count_ == 0);
      if (held_nothing && had_unreserved_claim) {
        // The staging buffer fits the largest tensor, so an empty one cannot refuse a reservation.
        CATCH_REQUIRE(reserved_count != 0);
      }
    }
    CATCH_REQUIRE(step.reserved == (reserved_count != 0));
  }

  void MarkCopyTaskSeen(std::size_t entry_index) {
    ModelRead& read = reads_[entry_index];
    CATCH_REQUIRE_FALSE(read.copy_task_seen);
    read.copy_task_seen = true;
    read.phase = Phase::kStaged;
    releasable_.push_back(entry_index);
  }

  void FinishRead() {
    const auto finished = std::next(in_flight_.begin(), static_cast<std::ptrdiff_t>(random_.Below(in_flight_.size())));
    const int slot_id = finished->first;
    const std::size_t entry_index = finished->second;
    in_flight_.erase(finished);
    const bool succeeded = !random_.Chance(failure_percent_, 100);
    const LoadEntry& entry = workload_.entries[entry_index];
    ModelRead& read = reads_[entry_index];
    --read.pending_chunks;
    read.failed = read.failed || !succeeded;
    const bool settled = read.pending_chunks == 0 && read.submitted_bytes == entry.PaddedReadSize();

    const std::optional<StagingCopyTask> task = scheduler_.FinishRead(slot_id, succeeded);
    CATCH_REQUIRE(task.has_value() == (settled && !read.failed));
    if (task) {
      CATCH_REQUIRE(task->entry_index == entry_index);
      CATCH_REQUIRE(task->tensor_staging_offset == read.staging_offset + entry.file_offset % PageSize());
      CATCH_REQUIRE_FALSE(task->from_mapping);
      MarkCopyTaskSeen(entry_index);
    } else if (settled) {
      // The walk releases a failed tensor too, so that later tensors still find staging room.
      read.phase = Phase::kFailed;
      releasable_.push_back(entry_index);
    }
  }

  void Release() {
    std::swap(releasable_[random_.Below(releasable_.size())], releasable_.back());
    const std::size_t entry_index = releasable_.back();
    releasable_.pop_back();
    ModelRead& read = reads_[entry_index];
    scheduler_.Release(entry_index);
    CATCH_REQUIRE((read.from_mapping ? mapped_ : staging_).Release(read.staging_offset, entry_index));
    if (!read.from_mapping) {
      reserved_bytes_ -= workload_.entries[entry_index].PaddedReadSize();
    }
    read.phase = Phase::kReleased;
    --held_count_;
    ++released_count_;
  }

  void CheckObservableState() const {
    CATCH_REQUIRE(scheduler_.HasUnreservedClaim() == (next_claim_ != batch_.size()));
    CATCH_REQUIRE(scheduler_.ClaimsExhausted() == claims_exhausted_);
    CATCH_REQUIRE(scheduler_.AllSubmitted() == (claims_exhausted_ && submitting_count_ == 0));
    CATCH_REQUIRE(scheduler_.HoldsTensors() == (held_count_ != 0));
    CATCH_REQUIRE(scheduler_.ReservedBytes() == reserved_bytes_);
    CATCH_REQUIRE(scheduler_.StagingEnd() == staging_end_);
    CATCH_REQUIRE(scheduler_.FreeStagingBytes() ==
                  workload_.staging_size - std::max(staging_.UsedBytes(), mapped_.UsedBytes()));
    CATCH_REQUIRE(submitting_count_ <= ReadScheduler::kMaxSubmittingTensors);
    CATCH_REQUIRE(in_flight_.size() <= workload_.slot_count);
  }

  const std::uint64_t seed_;
  ModelRandom random_;
  const Workload workload_;
  ReadScheduler scheduler_;

  ShadowRanges staging_;
  ShadowRanges mapped_;
  std::vector<ModelRead> reads_;
  // Entries nobody has claimed, in the order the walk claims them from the back.
  std::vector<std::size_t> unclaimed_;
  std::vector<std::size_t> batch_;
  std::size_t next_claim_{0};
  bool claims_exhausted_{false};
  // Slot id -> entry index of the chunk it reads.
  std::map<int, std::size_t> in_flight_;
  // Staged or failed tensors that still hold their reservation.
  std::vector<std::size_t> releasable_;
  // Tensors with a reservation and chunks left to submit.
  std::size_t submitting_count_{0};
  std::size_t held_count_{0};
  std::size_t released_count_{0};
  std::size_t reserved_bytes_{0};
  std::size_t staging_end_{0};

  // 0 never maps, 1 maps until a pin fails, 2 picks per step.
  const std::size_t mapping_mode_;
  bool mapping_pin_failed_{false};
  const std::size_t failure_percent_;
};

}  // namespace

CATCH_TEST_CASE("ReadSchedulerModelTest.RandomOperationsMatchTheReferenceModel") {
  for (const std::uint64_t seed : ModelTestSeeds(24)) {
    SchedulerWalk walk{seed};
    walk.Run();
  }
}

}  // namespace futuretensor::test
