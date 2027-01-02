// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/loader/read_scheduler.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <optional>
#include <ranges>
#include <vector>

#include "base/test_macros.h"
#include "futuretensor/base/alignment.h"

namespace futuretensor::test {

namespace {

std::vector<SourceFile> OneFile(std::size_t size) {
  std::vector<SourceFile> files;
  files.push_back(SourceFile{.filename = "file", .size = size});
  return files;
}

}  // namespace

CATCH_TEST_CASE("ReadSchedulerTest.EveryPageIsReadOnceWithinSlotsAndStaging") {
  const std::size_t page = PageSize();
  std::vector<LoadEntry> entries;
  std::vector<std::int64_t> batch;
  std::size_t end = 100;
  for (std::size_t i = 0; i < 30; ++i) {
    const std::size_t size = (i % 7) * page + 10;
    batch.push_back(static_cast<std::int64_t>(entries.size()));
    entries.push_back(LoadEntry{.file_offset = end, .size = size, .target_ranks = {0}});
    end += size;
  }
  const std::vector<SourceFile> files = OneFile(end);
  const std::size_t staging_size = 10 * page;
  ReadScheduler scheduler{entries, files, staging_size, 2 * page, 3};
  CATCH_REQUIRE(scheduler.AddClaims(batch).ok());

  std::deque<ReadScheduler::ChunkRead> in_flight;
  std::map<std::size_t, std::size_t> bytes_read;
  std::size_t staged_count = 0;
  for (;;) {
    ReadScheduler::Step step = scheduler.Next(false);
    if (step.read) {
      const ReadRequest& request = step.read->request;
      CATCH_CHECK(request.staging_offset + request.aligned_size <= staging_size);
      CATCH_CHECK(request.file_offset + request.readable_size <= end);
      in_flight.push_back(*step.read);
      CATCH_CHECK(in_flight.size() <= 3);
      continue;
    }
    if (in_flight.empty()) {
      break;
    }
    const ReadScheduler::ChunkRead read = in_flight.front();
    in_flight.pop_front();
    bytes_read[read.request.file_offset] += read.request.readable_size;
    if (const std::optional<StagingCopyTask> staged = scheduler.FinishRead(read.slot_id, true)) {
      const LoadEntry& entry = entries[staged->entry_index];
      CATCH_CHECK(staged->tensor_staging_offset % page == entry.file_offset % page);
      ++staged_count;
      scheduler.Release(staged->entry_index);
    }
  }

  CATCH_CHECK(staged_count == entries.size());
  CATCH_CHECK_FALSE(scheduler.HasUnreservedClaim());
  CATCH_CHECK_FALSE(scheduler.HoldsTensors());
  CATCH_CHECK(scheduler.ReservedBytes() == 0);
  CATCH_CHECK(scheduler.FreeStagingBytes() == staging_size);
  std::size_t expected_bytes = 0;
  for (const LoadEntry& entry : entries) {
    const std::size_t begin = RoundDown(entry.file_offset, page);
    expected_bytes += std::min(begin + entry.PaddedReadSize(), end) - begin;
  }
  const std::size_t total_bytes = std::ranges::fold_left(bytes_read | std::views::values, std::size_t{0}, std::plus{});
  CATCH_CHECK(total_bytes == expected_bytes);
}

CATCH_TEST_CASE("ReadSchedulerTest.StagesEachTensorOnlyAfterAllItsReadsSucceed") {
  const bool fail_first_page = GENERATE(false, true);
  const std::size_t page = PageSize();
  const std::vector<LoadEntry> entries{{.size = 2 * page, .target_ranks = {0}},
                                       {.file_offset = 2 * page, .size = 2 * page, .target_ranks = {0}}};
  const std::vector<SourceFile> files = OneFile(4 * page);
  std::array<std::size_t, 4> order{0, 1, 2, 3};
  do {
    CATCH_CAPTURE(fail_first_page, order);
    ReadScheduler scheduler{entries, files, 4 * page, page, order.size()};
    CATCH_REQUIRE(scheduler.AddClaims({0, 1}).ok());
    std::array<std::optional<int>, 4> slots;
    for (std::size_t i = 0; i < slots.size(); ++i) {
      const auto read = scheduler.Next(false).read;
      CATCH_REQUIRE(read);
      slots.at(read->request.file_offset / page) = read->slot_id;
    }

    std::array<int, 2> successful_pages{};
    for (const std::size_t chunk : order) {
      CATCH_CAPTURE(chunk);
      CATCH_REQUIRE(slots[chunk]);
      const std::size_t entry = chunk / 2;
      const bool success = !fail_first_page || chunk != 0;
      if (success) {
        ++successful_pages[entry];
      }
      const auto ready = scheduler.FinishRead(*slots[chunk], success);
      CATCH_REQUIRE(ready.has_value() == (successful_pages[entry] == 2));
      if (ready) {
        CATCH_CHECK(ready->entry_index == entry);
      }
    }
  } while (std::ranges::next_permutation(order).found);
}

CATCH_TEST_CASE("ReadSchedulerTest.ChunksWithoutASlotAreLeftToSubmitAfterTheLastClaim") {
  const std::size_t page = PageSize();
  const std::vector<LoadEntry> entries{{.size = 2 * page, .target_ranks = {0}}};
  const std::vector<SourceFile> files = OneFile(2 * page);
  ReadScheduler scheduler{entries, files, 2 * page, page, 1};
  CATCH_REQUIRE(scheduler.AddClaims({0}).ok());
  const ReadScheduler::Step first = scheduler.Next(false);
  CATCH_REQUIRE(first.read);
  CATCH_REQUIRE(scheduler.AddClaims({}).ok());
  CATCH_CHECK_FALSE(scheduler.Next(false).read);
  CATCH_CHECK_FALSE(scheduler.AllSubmitted());
  CATCH_CHECK_FALSE(scheduler.FinishRead(first.read->slot_id, true));
  const auto second = scheduler.Next(false).read;
  CATCH_REQUIRE(second);
  CATCH_CHECK(scheduler.AllSubmitted());
  const auto ready = scheduler.FinishRead(second->slot_id, true);
  CATCH_REQUIRE(ready);
  CATCH_CHECK(ready->entry_index == 0);
}

CATCH_TEST_CASE("ReadSchedulerTest.EmptyAndMappedTensorsAreReadyWithoutARead") {
  const std::size_t large = ReadScheduler::kMinMappedTensorSize;
  const std::vector<LoadEntry> entries{{.size = 0, .target_ranks = {0}}, {.size = large, .target_ranks = {0}}};
  const std::vector<SourceFile> files = OneFile(large);
  ReadScheduler scheduler{entries, files, 2 * large, PageSize(), 1};
  CATCH_REQUIRE(scheduler.AddClaims({0, 1}).ok());
  const ReadScheduler::Step step = scheduler.Next(true);
  CATCH_CHECK_FALSE(step.read);
  CATCH_CHECK(step.reserved);
  CATCH_REQUIRE(step.ready.size() == 2);
  CATCH_CHECK_FALSE(step.ready[0].from_mapping);
  CATCH_CHECK(step.ready[1].from_mapping);
  CATCH_CHECK(scheduler.StagingEnd() == 0);
}

CATCH_TEST_CASE("ReadSchedulerTest.MappedAndStagedReservationsReleaseIndependently") {
  const std::size_t large = ReadScheduler::kMinMappedTensorSize;
  const std::size_t page = PageSize();
  const std::vector<LoadEntry> entries{{.size = large, .target_ranks = {0}},
                                       {.file_offset = large, .size = page, .target_ranks = {0}}};
  const std::vector<SourceFile> files = OneFile(large + page);
  ReadScheduler scheduler{entries, files, large, page, 1};
  CATCH_REQUIRE(scheduler.AddClaims({0}).ok());
  CATCH_REQUIRE(scheduler.Next(true).ready.size() == 1);
  CATCH_CHECK(scheduler.FreeStagingBytes() == 0);

  CATCH_REQUIRE(scheduler.AddClaims({1}).ok());
  const auto read = scheduler.Next(true).read;
  CATCH_REQUIRE(read);
  CATCH_CHECK(scheduler.ReservedBytes() == page);
  scheduler.Release(0);
  CATCH_CHECK(scheduler.FreeStagingBytes() == large - page);
  CATCH_CHECK(scheduler.ReservedBytes() == page);
  CATCH_REQUIRE(scheduler.FinishRead(read->slot_id, true));
  scheduler.Release(1);
  CATCH_CHECK(scheduler.FreeStagingBytes() == large);
  CATCH_CHECK(scheduler.ReservedBytes() == 0);
  CATCH_CHECK(scheduler.StagingEnd() == page);
}

CATCH_TEST_CASE("ReadSchedulerTest.ABatchWithAnUnknownTensorIsRejected") {
  const std::vector<LoadEntry> entries(1);
  const std::vector<SourceFile> files = OneFile(0);
  ReadScheduler scheduler{entries, files, PageSize(), PageSize(), 1};
  CATCH_CHECK_FALSE(scheduler.AddClaims({1}).ok());
  CATCH_CHECK_FALSE(scheduler.AddClaims({-1}).ok());
}

}  // namespace futuretensor::test
