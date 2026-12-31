// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/loader/read_assigner.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <map>
#include <random>
#include <set>
#include <utility>
#include <vector>

#include "base/test_macros.h"
#include "futuretensor/base/alignment.h"

namespace futuretensor::test {

namespace {

constexpr std::size_t kNoLimit = INT64_MAX;

// FUTURETENSOR_TEST_SEED replays one random trace. FUTURETENSOR_TEST_ITERATIONS sets how many seeds run.
std::uint32_t FromEnvironment(const char* name, std::uint32_t fallback) {
  const char* value = std::getenv(name);
  return value == nullptr ? fallback : static_cast<std::uint32_t>(std::strtoul(value, nullptr, 10));
}

LoadEntry Entry(std::size_t file_index, std::size_t pages, std::vector<int> targets) {
  return LoadEntry{
      .file_index = file_index, .file_offset = 0, .size = pages * PageSize(), .target_ranks = std::move(targets)};
}

std::vector<std::int64_t> Claim(ReadAssigner& assigner, int rank, std::size_t free_bytes) {
  auto batch = assigner.ClaimBatch(rank, static_cast<std::int64_t>(free_bytes), kNoLimit);
  CATCH_REQUIRE(batch.ok());
  return *std::move(batch);
}

std::vector<std::int64_t> ClaimAll(ReadAssigner& assigner, int rank) {
  std::vector<std::int64_t> all;
  for (;;) {
    const std::vector<std::int64_t> batch = Claim(assigner, rank, kNoLimit);
    if (batch.empty()) {
      return all;
    }
    all.insert(all.end(), batch.begin(), batch.end());
  }
}

}  // namespace

CATCH_TEST_CASE("ReadAssignerTest.RejectedClaimsLeaveTheNextBatchIntact") {
  const std::vector entries{Entry(0, 1, {0})};
  ReadAssigner assigner{entries, 1};
  CATCH_CHECK(assigner.ClaimBatch(1, 0, 4096).status().code() == StatusCode::kInternal);
  CATCH_CHECK(assigner.ClaimBatch(0, -1, 4096).status().code() == StatusCode::kInternal);
  CATCH_CHECK(assigner.ClaimBatch(0, 4097, 4096).status().code() == StatusCode::kInternal);
  const auto batch = assigner.ClaimBatch(0, 4096, 4096);
  CATCH_REQUIRE(batch.ok());
  CATCH_CHECK(*batch == std::vector<std::int64_t>{0});
}

CATCH_TEST_CASE("ReadAssignerTest.EverySelectedTensorIsReadOnceByOneOfItsTargets") {
  const auto [first_rank, free_pages] = GENERATE(std::pair{0, 2U}, std::pair{1, 0U}, std::pair{2, 9U});
  const std::size_t budget = free_pages * PageSize();
  CATCH_CAPTURE(first_rank, free_pages);
  std::vector<LoadEntry> entries;
  std::array<int, 3> remaining{};
  for (std::size_t i = 0; i < 40; ++i) {
    std::vector<int> targets;
    for (int rank = 0; rank < 3; ++rank) {
      if (((i + 1) >> rank) & 1U) {
        targets.push_back(rank);
        ++remaining.at(rank);
      }
    }
    entries.push_back(Entry(i % 4, 1 + i % 5, targets));
    // Alternate aligned entries with payloads that spill onto one more page.
    entries.back().file_offset = i % 2;
  }
  entries.push_back(Entry(0, 3, {}));
  ReadAssigner assigner{entries, 3};
  std::set<std::int64_t> claimed;
  for (bool progressed = true; progressed;) {
    progressed = false;
    for (int turn = 0; turn < 3; ++turn) {
      const int rank = (first_rank + turn) % 3;
      const auto batch = Claim(assigner, rank, budget);
      CATCH_CAPTURE(rank, batch);
      CATCH_REQUIRE(batch.empty() == (remaining.at(rank) == 0));
      std::size_t bytes = 0;
      for (const std::int64_t entry_index : batch) {
        CATCH_REQUIRE(static_cast<std::size_t>(entry_index) < entries.size());
        const auto& entry = entries[static_cast<std::size_t>(entry_index)];
        CATCH_CHECK(entry.IsTargetedAt(rank));
        CATCH_REQUIRE(claimed.insert(entry_index).second);
        for (const int target : entry.target_ranks) {
          --remaining.at(target);
        }
        bytes += entry.size + (entry.file_offset == 0 ? 0 : PageSize());
        progressed = true;
      }
      if (batch.size() > 1) {
        CATCH_CHECK(bytes <= budget);
      }
    }
  }
  const auto selected =
      std::ranges::count_if(entries, [](const LoadEntry& entry) { return !entry.target_ranks.empty(); });
  CATCH_CHECK(std::ssize(claimed) == selected);
  CATCH_CHECK_FALSE(claimed.contains(40));
}

CATCH_TEST_CASE("ReadAssignerTest.PreassignmentBalancesBytesAcrossTargets") {
  const std::vector<LoadEntry> entries(8, Entry(0, 4, {0, 1}));
  ReadAssigner assigner{entries, 2};
  CATCH_CHECK((Claim(assigner, 0, kNoLimit).size() + Claim(assigner, 0, kNoLimit).size()) == 8u);

  ReadAssigner split{entries, 2};
  std::map<int, std::size_t> first_batch_size_by_rank;
  first_batch_size_by_rank[0] = Claim(split, 0, 4 * 4 * PageSize()).size();
  first_batch_size_by_rank[1] = Claim(split, 1, 4 * 4 * PageSize()).size();
  CATCH_CHECK(first_batch_size_by_rank[0] == 4u);
  CATCH_CHECK(first_batch_size_by_rank[1] == 4u);
  CATCH_CHECK(Claim(split, 0, kNoLimit).empty());
  CATCH_CHECK(Claim(split, 1, kNoLimit).empty());
}

CATCH_TEST_CASE("ReadAssignerTest.TargetCountPlanWinsWhenItLowersTheMaximumLoad") {
  const std::vector<LoadEntry> entries{
      Entry(0, 6, {0, 1}),
      Entry(0, 5, {0}),
      Entry(0, 1, {1}),
  };
  ReadAssigner assigner{entries, 2};
  const std::vector<std::int64_t> rank_one_batch = Claim(assigner, 1, 7 * PageSize());
  CATCH_CHECK(rank_one_batch == (std::vector<std::int64_t>{0, 2}));
  CATCH_CHECK(Claim(assigner, 0, kNoLimit) == (std::vector<std::int64_t>{1}));
}

CATCH_TEST_CASE("ReadAssignerTest.FirstTensorIsGrantedEvenWithoutBudget") {
  const std::vector<LoadEntry> entries{Entry(0, 4, {0}), Entry(0, 2, {0}), Entry(0, 2, {0})};
  ReadAssigner assigner{entries, 1};
  CATCH_CHECK(Claim(assigner, 0, 0) == (std::vector<std::int64_t>{0}));
  CATCH_CHECK(Claim(assigner, 0, 2 * PageSize()) == (std::vector<std::int64_t>{1}));
  CATCH_CHECK(Claim(assigner, 0, 3 * PageSize()) == (std::vector<std::int64_t>{2}));
  CATCH_CHECK(Claim(assigner, 0, kNoLimit).empty());
}

CATCH_TEST_CASE("ReadAssignerTest.AnEmptyTensorCostsOneStagingPage") {
  std::vector<LoadEntry> entries(3, LoadEntry{.target_ranks = {0}});
  ReadAssigner assigner{entries, 1};
  CATCH_CHECK(Claim(assigner, 0, 2 * PageSize()).size() == 2u);
  CATCH_CHECK(Claim(assigner, 0, 2 * PageSize()).size() == 1u);
}

CATCH_TEST_CASE("ReadAssignerTest.AnIdleRankStealsOnlyWhatItIsATargetOf") {
  const std::vector<LoadEntry> entries{
      Entry(0, 8, {0}),
      Entry(0, 4, {0, 1}),
      Entry(0, 4, {0, 1}),
  };
  ReadAssigner assigner{entries, 2};
  CATCH_CHECK(Claim(assigner, 1, 4 * PageSize()) == (std::vector<std::int64_t>{1}));
  CATCH_CHECK(ClaimAll(assigner, 0) == (std::vector<std::int64_t>{0, 2}));
  CATCH_CHECK(Claim(assigner, 1, kNoLimit).empty());
}

CATCH_TEST_CASE("ReadAssignerTest.InterleavingSpreadsFilesEvenlyThroughASizeBucket") {
  std::vector<LoadEntry> entries(6, Entry(0, 4, {0}));
  entries.insert(entries.end(), 2, Entry(1, 4, {0}));
  ReadAssigner assigner{entries, 1};
  std::vector<std::size_t> files;
  for (const std::int64_t entry_index : ClaimAll(assigner, 0)) {
    files.push_back(entries[static_cast<std::size_t>(entry_index)].file_index);
  }
  CATCH_CHECK(files == (std::vector<std::size_t>{0, 0, 1, 0, 0, 0, 1, 0}));
}

CATCH_TEST_CASE("ReadAssignerTest.RedistributionRotatesAFilesTensorsOverTheRanks") {
  std::vector<LoadEntry> entries;
  for (std::size_t file = 0; file < 2; ++file) {
    entries.insert(entries.end(), 4, Entry(file, 4, {0, 1}));
  }
  ReadAssigner assigner{entries, 2};
  for (int rank = 0; rank < 2; ++rank) {
    std::map<std::size_t, int> entry_count_by_file;
    for (const std::int64_t entry_index : Claim(assigner, rank, 16 * PageSize())) {
      ++entry_count_by_file[entries[static_cast<std::size_t>(entry_index)].file_index];
    }
    CATCH_CHECK(entry_count_by_file[0] == 2);
    CATCH_CHECK(entry_count_by_file[1] == 2);
  }
}

CATCH_TEST_CASE("ReadAssignerTest.SmallTensorsOfOneFileWaitForLargeTensorsOfAnother") {
  const std::vector<LoadEntry> entries{Entry(0, 1, {0}), Entry(0, 1, {0}), Entry(1, 8, {0}), Entry(1, 8, {0})};
  ReadAssigner assigner{entries, 1};
  CATCH_CHECK(ClaimAll(assigner, 0) == (std::vector<std::int64_t>{2, 3, 0, 1}));
}

CATCH_TEST_CASE("ReadAssignerTest.RanksThatAskFirstDoNotReadMoreThanTheOthers") {
  constexpr std::size_t kMib = std::size_t{1} << 20U;
  const std::vector<LoadEntry> entries(256, Entry(0, 64 * kMib / PageSize(), {0, 1, 2, 3}));
  ReadAssigner assigner{entries, 4};
  std::array<std::size_t, 4> read_entries{};
  for (bool progressed = true; progressed;) {
    progressed = false;
    for (int rank = 0; rank < 4; ++rank) {
      const std::size_t claimed = Claim(assigner, rank, kNoLimit).size();
      read_entries.at(rank) += claimed;
      progressed = progressed || claimed != 0;
    }
  }
  // The smallest claim is two entries, so the last ones cannot come out exactly even.
  CATCH_CAPTURE(read_entries);
  CATCH_CHECK(std::ranges::max(read_entries) <= 64 + 2);
}

CATCH_TEST_CASE("ReadAssignerTest.RandomClaimOrdersReadEveryTensorOnceAndStopOnlyForTheBudget") {
  const std::uint32_t first_seed = FromEnvironment("FUTURETENSOR_TEST_SEED", 1);
  const std::uint32_t iterations = FromEnvironment("FUTURETENSOR_TEST_ITERATIONS", 32);
  for (std::uint32_t seed = first_seed; seed != first_seed + iterations; ++seed) {
    std::minstd_rand rng{seed};
    const int world_size = 1 + static_cast<int>(rng() % 16);
    std::vector<LoadEntry> entries(rng() % 96);
    std::size_t unclaimed_entries = 0;
    for (LoadEntry& entry : entries) {
      // Some tensors go to every rank, the others to a random subset that may be empty.
      const bool everyone = rng() % 3 == 0;
      std::vector<int> targets;
      for (int rank = 0; rank < world_size; ++rank) {
        if (everyone || rng() % 4 == 0) {
          targets.push_back(rank);
        }
      }
      unclaimed_entries += targets.empty() ? 0 : 1;
      // Empty tensors and payloads that spill onto one more page are included.
      entry = Entry(rng() % 3, rng() % 6, std::move(targets));
      entry.file_offset = rng() % 2;
    }
    ReadAssigner assigner{entries, static_cast<std::size_t>(world_size)};
    std::vector<bool> claimed(entries.size());
    for (int step = 0; unclaimed_entries != 0; ++step) {
      const int rank = static_cast<int>(rng() % static_cast<unsigned>(world_size));
      // These tensors are far below the claim limit's floor, so free staging alone bounds a batch.
      const std::size_t free_bytes = rng() % 4 == 0 ? kNoLimit : (rng() % 12) * PageSize();
      const std::vector<std::int64_t> batch = Claim(assigner, rank, free_bytes);
      CATCH_CAPTURE(seed, step, world_size, rank, free_bytes, batch);
      std::size_t batch_bytes = 0;
      for (const std::int64_t entry_index : batch) {
        CATCH_REQUIRE(static_cast<std::size_t>(entry_index) < entries.size());
        const LoadEntry& entry = entries[static_cast<std::size_t>(entry_index)];
        CATCH_REQUIRE(entry.IsTargetedAt(rank));
        CATCH_REQUIRE_FALSE(claimed[static_cast<std::size_t>(entry_index)]);
        claimed[static_cast<std::size_t>(entry_index)] = true;
        batch_bytes += entry.StagingSize();
        --unclaimed_entries;
      }
      std::size_t left_entries = 0;
      std::size_t largest_left_bytes = 0;
      for (std::size_t i = 0; i < entries.size(); ++i) {
        if (!claimed[i] && entries[i].IsTargetedAt(rank)) {
          ++left_entries;
          largest_left_bytes = std::max(largest_left_bytes, entries[i].StagingSize());
        }
      }
      if (batch.empty()) {
        CATCH_REQUIRE(left_entries == 0);
      }
      if (batch.size() > 1) {
        CATCH_REQUIRE(batch_bytes <= free_bytes);
      }
      // A batch stops short of the rank's tensors only when the next one does not fit.
      if (left_entries != 0) {
        CATCH_REQUIRE(batch_bytes + largest_left_bytes > free_bytes);
      }
    }
    for (int rank = 0; rank < world_size; ++rank) {
      CATCH_CAPTURE(seed, rank);
      CATCH_REQUIRE(Claim(assigner, rank, kNoLimit).empty());
    }
  }
}

CATCH_TEST_CASE("ReadAssignerTest.ABatchIsTheLongestRunOfTheBacklogWithinTheClaimLimit") {
  constexpr std::size_t kMiB = std::size_t{1} << 20U;
  struct Backlog {
    std::vector<std::size_t> entry_indices{};
    std::size_t next{0};
    std::size_t remaining_bytes{0};
  };
  const std::uint32_t first_seed = FromEnvironment("FUTURETENSOR_TEST_SEED", 1);
  const std::uint32_t iterations = FromEnvironment("FUTURETENSOR_TEST_ITERATIONS", 16);
  for (std::uint32_t seed = first_seed; seed != first_seed + iterations; ++seed) {
    std::minstd_rand rng{seed};
    const int world_size = 1 + static_cast<int>(rng() % 16);
    // With one target per tensor and one file, a rank is preassigned exactly its own tensors, nobody can steal
    // them, and it reads them largest first. A backlog of gigabytes puts an eighth of it above the 128 MiB floor.
    std::vector<LoadEntry> entries(static_cast<std::size_t>(world_size) * (8 + rng() % 48));
    std::vector<Backlog> backlogs(static_cast<std::size_t>(world_size));
    for (std::size_t i = 0; i < entries.size(); ++i) {
      const std::size_t size = rng() % 16 == 0 ? 0 : 1 + rng() % (96 * kMiB);
      const int rank = static_cast<int>(rng() % static_cast<unsigned>(world_size));
      entries[i] =
          LoadEntry{.file_offset = rng() % 2 == 0 ? 0 : rng() % PageSize(), .size = size, .target_ranks = {rank}};
      backlogs[static_cast<std::size_t>(rank)].entry_indices.push_back(i);
      backlogs[static_cast<std::size_t>(rank)].remaining_bytes += size;
    }
    for (Backlog& backlog : backlogs) {
      std::ranges::stable_sort(backlog.entry_indices, std::ranges::greater{},
                               [&entries](std::size_t entry_index) { return entries[entry_index].size; });
    }
    ReadAssigner assigner{entries, static_cast<std::size_t>(world_size)};
    std::size_t unclaimed_entries = entries.size();
    for (int step = 0; unclaimed_entries != 0; ++step) {
      const int rank = static_cast<int>(rng() % static_cast<unsigned>(world_size));
      Backlog& backlog = backlogs[static_cast<std::size_t>(rank)];
      // No free staging, no bound, exactly the next few tensors of the backlog, or any amount.
      std::size_t free_bytes = 0;
      switch (rng() % 4) {
        case 0:
          break;
        case 1:
          free_bytes = kNoLimit;
          break;
        case 2: {
          const std::size_t end = std::min(backlog.next + 1 + rng() % 4, backlog.entry_indices.size());
          for (std::size_t i = backlog.next; i < end; ++i) {
            free_bytes += entries[backlog.entry_indices[i]].StagingSize();
          }
          break;
        }
        default:
          free_bytes = rng() % (512 * kMiB);
          break;
      }
      const std::size_t claim_limit_bytes = std::min(free_bytes, std::max(backlog.remaining_bytes / 8, 128 * kMiB));
      CATCH_CAPTURE(seed, step, world_size, rank, free_bytes, backlog.remaining_bytes, claim_limit_bytes);
      // The first tensor is granted whatever the limit.
      std::vector<std::int64_t> expected;
      std::size_t batch_bytes = 0;
      while (backlog.next < backlog.entry_indices.size()) {
        const std::size_t entry_index = backlog.entry_indices[backlog.next];
        batch_bytes += entries[entry_index].StagingSize();
        if (!expected.empty() && batch_bytes > claim_limit_bytes) {
          break;
        }
        expected.push_back(static_cast<std::int64_t>(entry_index));
        backlog.remaining_bytes -= entries[entry_index].size;
        ++backlog.next;
      }
      CATCH_REQUIRE(Claim(assigner, rank, free_bytes) == expected);
      unclaimed_entries -= expected.size();
    }
  }
}

}  // namespace futuretensor::test
