// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/loader/read_order.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <utility>
#include <vector>

#include "base/test_macros.h"
#include "futuretensor/base/alignment.h"
#include "futuretensor/loader/load_entry.h"
#include "futuretensor/loader/read_assigner.h"
#include "model/model_random.h"

namespace futuretensor::test {

namespace {

constexpr std::size_t kMaxWorldSize = 16;
constexpr std::size_t kMiB = std::size_t{1} << 20U;
// The limits ReadAssigner documents for one claimed batch.
constexpr std::size_t kClaimLimitDivisor = 8;
constexpr std::size_t kMinClaimLimitBytes = 128 * kMiB;

struct Workload {
  std::size_t world_size{0};
  std::vector<LoadEntry> entries{};
};

// A few sizes and target sets repeat, so that many entries are interchangeable between ranks.
Workload MakeWorkload(ModelRandom& random) {
  const std::size_t page = PageSize();
  Workload workload{.world_size = 1 + random.Below(kMaxWorldSize)};
  // The first set stays empty: no rank selected such an entry.
  std::vector<std::vector<int>> target_sets(1);
  const std::size_t target_set_count = 1 + random.Below(5);
  for (std::size_t i = 0; i < target_set_count; ++i) {
    std::vector<int> targets;
    for (std::size_t rank = 0; rank < workload.world_size; ++rank) {
      if (random.Chance(1, 2)) {
        targets.push_back(static_cast<int>(rank));
      }
    }
    if (targets.empty()) {
      targets.push_back(static_cast<int>(random.Below(workload.world_size)));
    }
    target_sets.push_back(std::move(targets));
  }
  const std::vector<std::size_t> sizes{0,        1,         page,          page + 1,   3 * page,  kMiB,
                                       kMiB + 1, 16 * kMiB, 48 * kMiB + 5, 100 * kMiB, 300 * kMiB};
  const std::size_t file_count = 1 + random.Below(5);
  const std::size_t entry_count = 1 + random.Below(64);
  for (std::size_t i = 0; i < entry_count; ++i) {
    const std::vector<int>& targets = random.Chance(1, 8) ? target_sets.front() : random.Pick(target_sets);
    workload.entries.push_back(LoadEntry{.file_index = random.Below(file_count),
                                         .file_offset = random.Below(3) * (page / 2),
                                         .size = random.Pick(sizes),
                                         .target_ranks = targets});
  }
  return workload;
}

std::vector<std::size_t> SizeOrderOracle(const std::vector<LoadEntry>& entries) {
  std::vector<std::size_t> order;
  for (std::size_t entry_index = 0; entry_index < entries.size(); ++entry_index) {
    if (!entries[entry_index].target_ranks.empty()) {
      order.push_back(entry_index);
    }
  }
  // Largest first, and plan order among equal sizes.
  std::sort(order.begin(), order.end(), [&entries](std::size_t left, std::size_t right) {
    return entries[left].size != entries[right].size ? entries[left].size > entries[right].size : left < right;
  });
  return order;
}

struct GreedyPass {
  std::vector<int> ranks{};
  std::size_t largest_rank_bytes{0};
};

// Give each entry, in `order`, to its target with the fewest bytes so far. The lowest such rank wins a tie.
GreedyPass AssignGreedily(const std::vector<LoadEntry>& entries, const std::vector<std::size_t>& order,
                          std::size_t world_size) {
  GreedyPass pass{.ranks = std::vector<int>(entries.size(), -1)};
  std::vector<std::size_t> rank_bytes(world_size, 0);
  for (const std::size_t entry_index : order) {
    const LoadEntry& entry = entries[entry_index];
    auto best = static_cast<std::size_t>(entry.target_ranks.front());
    for (const int rank : entry.target_ranks) {
      if (rank_bytes[static_cast<std::size_t>(rank)] < rank_bytes[best]) {
        best = static_cast<std::size_t>(rank);
      }
    }
    rank_bytes[best] += entry.size;
    pass.ranks[entry_index] = static_cast<int>(best);
    pass.largest_rank_bytes = std::max(pass.largest_rank_bytes, rank_bytes[best]);
  }
  return pass;
}

// The pass in size order, unless taking entries with fewer targets first lowers the largest rank's bytes.
std::vector<int> BalanceBytesOracle(const std::vector<LoadEntry>& entries, const std::vector<std::size_t>& size_order,
                                    std::size_t world_size) {
  std::vector<std::size_t> target_count_order = size_order;
  std::stable_sort(target_count_order.begin(), target_count_order.end(),
                   [&entries](std::size_t left, std::size_t right) {
                     return entries[left].target_ranks.size() < entries[right].target_ranks.size();
                   });
  GreedyPass by_size = AssignGreedily(entries, size_order, world_size);
  GreedyPass by_target_count = AssignGreedily(entries, target_count_order, world_size);
  return by_target_count.largest_rank_bytes < by_size.largest_rank_bytes ? by_target_count.ranks : by_size.ranks;
}

int SizeBucket(const LoadEntry& entry) { return std::bit_width(entry.size); }

// Check one call against the order that spreads every file evenly over its size bucket.
void CheckInterleaving(const std::vector<LoadEntry>& entries, const std::vector<std::size_t>& input) {
  std::vector<std::size_t> output = input;
  ReadOrder{entries}.InterleaveFiles(output);
  CATCH_REQUIRE(output.size() == input.size());
  std::size_t begin = 0;
  while (begin < input.size()) {
    std::size_t end = begin + 1;
    while (end < input.size() && SizeBucket(entries[input[end]]) == SizeBucket(entries[input[begin]])) {
      ++end;
    }
    CATCH_CAPTURE(begin, end);
    // The same entries stay in the bucket's positions, and those of one file stay in their order.
    std::map<std::size_t, std::vector<std::size_t>> input_by_file;
    std::map<std::size_t, std::vector<std::size_t>> output_by_file;
    for (std::size_t i = begin; i < end; ++i) {
      input_by_file[entries[input[i]].file_index].push_back(input[i]);
      output_by_file[entries[output[i]].file_index].push_back(output[i]);
    }
    CATCH_REQUIRE(input_by_file == output_by_file);

    // Entry `i` of a file's `n` sits at (i + 0.5) / n of the bucket, and the lower file index wins a tie.
    struct Placement {
      std::size_t file_index;
      std::size_t position;
      std::size_t file_entry_count;
      std::size_t entry_index;
    };
    std::vector<Placement> placements;
    for (const auto& [file_index, file_entries] : input_by_file) {
      for (std::size_t i = 0; i < file_entries.size(); ++i) {
        placements.push_back(Placement{file_index, i, file_entries.size(), file_entries[i]});
      }
    }
    std::sort(placements.begin(), placements.end(), [](const Placement& left, const Placement& right) {
      const std::size_t left_key = (2 * left.position + 1) * right.file_entry_count;
      const std::size_t right_key = (2 * right.position + 1) * left.file_entry_count;
      return left_key != right_key ? left_key < right_key : left.file_index < right.file_index;
    });
    std::vector<std::size_t> expected;
    for (const Placement& placement : placements) {
      expected.push_back(placement.entry_index);
    }
    CATCH_REQUIRE(std::ranges::equal(std::span{output}.subspan(begin, end - begin), expected));
    begin = end;
  }
}

}  // namespace

CATCH_TEST_CASE("ReadOrderTest.SizeOrderAndPreassignmentMatchTheGreedyOracle") {
  for (const std::uint64_t seed : ModelTestSeeds(200)) {
    CATCH_CAPTURE(seed);
    ModelRandom random{seed};
    const Workload workload = MakeWorkload(random);
    const std::vector<LoadEntry>& entries = workload.entries;
    const ReadOrder order{entries};

    const std::vector<std::size_t> size_order = order.BySize();
    CATCH_REQUIRE(size_order == SizeOrderOracle(entries));

    const std::vector<int> preassigned = order.Preassign(size_order, workload.world_size);
    const std::vector<int> balanced = BalanceBytesOracle(entries, size_order, workload.world_size);
    CATCH_REQUIRE(preassigned.size() == entries.size());

    // Entries of one size and target set may trade ranks to spread files. Each rank keeps its number of them.
    using SizeAndTargets = std::pair<std::size_t, std::vector<int>>;
    std::map<SizeAndTargets, std::vector<std::size_t>> interchangeable;
    for (std::size_t entry_index = 0; entry_index < entries.size(); ++entry_index) {
      const LoadEntry& entry = entries[entry_index];
      if (entry.target_ranks.size() > 1) {
        interchangeable[{entry.size, entry.target_ranks}].push_back(entry_index);
      } else {
        CATCH_CAPTURE(entry_index);
        CATCH_REQUIRE(preassigned[entry_index] == balanced[entry_index]);
      }
    }
    for (const auto& [size_and_targets, entry_indices] : interchangeable) {
      CATCH_CAPTURE(size_and_targets.first, size_and_targets.second);
      std::map<int, std::size_t> preassigned_count_by_rank;
      std::map<int, std::size_t> balanced_count_by_rank;
      for (const std::size_t entry_index : entry_indices) {
        ++preassigned_count_by_rank[preassigned[entry_index]];
        ++balanced_count_by_rank[balanced[entry_index]];
      }
      CATCH_REQUIRE(preassigned_count_by_rank == balanced_count_by_rank);
    }
  }
}

CATCH_TEST_CASE("ReadOrderTest.InterleavingKeepsSizeBucketsAndTheOrderWithinEachFile") {
  for (const std::uint64_t seed : ModelTestSeeds(200)) {
    CATCH_CAPTURE(seed);
    ModelRandom random{seed};
    const Workload workload = MakeWorkload(random);
    const std::vector<std::size_t> size_order = ReadOrder{workload.entries}.BySize();
    CheckInterleaving(workload.entries, size_order);

    // One rank's share of the size order.
    std::vector<std::size_t> share;
    for (const std::size_t entry_index : size_order) {
      if (random.Chance(1, 2)) {
        share.push_back(entry_index);
      }
    }
    CheckInterleaving(workload.entries, share);

    // Without the size order, a bucket is any run of neighbors that share it.
    std::vector<std::size_t> shuffled = size_order;
    random.Shuffle(shuffled);
    CheckInterleaving(workload.entries, shuffled);
  }
}

CATCH_TEST_CASE("ReadAssignerModelTest.RandomClaimsGrantEachTargetedEntryToOneOfItsTargets") {
  for (const std::uint64_t seed : ModelTestSeeds(200)) {
    ModelRandom random{seed};
    const Workload workload = MakeWorkload(random);
    const std::vector<LoadEntry>& entries = workload.entries;
    const ReadOrder order{entries};
    const std::vector<int> preassigned = order.Preassign(order.BySize(), workload.world_size);
    ReadAssigner assigner{entries, workload.world_size};

    const std::size_t staging_buffer_size = random.Pick(std::vector<std::size_t>{64 * kMiB, 512 * kMiB, 4096 * kMiB});
    const std::vector<std::size_t> free_bytes_choices{
        0, 1, PageSize(), 2 * PageSize(), 12 * PageSize(), 20 * kMiB, staging_buffer_size / 2, staging_buffer_size};
    std::vector<bool> claimed(entries.size(), false);
    std::size_t unclaimed_count = 0;
    for (const LoadEntry& entry : entries) {
      unclaimed_count += entry.target_ranks.empty() ? 0 : 1;
    }
    // A rank that has nothing left to claim leaves the rotation.
    std::vector<int> active_ranks;
    for (std::size_t rank = 0; rank < workload.world_size; ++rank) {
      active_ranks.push_back(static_cast<int>(rank));
    }

    for (std::size_t step = 0; !active_ranks.empty(); ++step) {
      CATCH_CAPTURE(seed, step);
      const std::size_t rank_position = random.Below(active_ranks.size());
      const int rank = active_ranks[rank_position];
      const std::size_t free_bytes = random.Pick(free_bytes_choices);

      // What the set model allows this claim to take.
      std::size_t remaining_preassigned_bytes = 0;
      std::size_t claimable_count = 0;
      for (std::size_t entry_index = 0; entry_index < entries.size(); ++entry_index) {
        if (claimed[entry_index]) {
          continue;
        }
        if (preassigned[entry_index] == rank) {
          remaining_preassigned_bytes += entries[entry_index].size;
        }
        claimable_count += entries[entry_index].IsTargetedAt(rank) ? 1 : 0;
      }
      const std::size_t limit_bytes =
          std::min(free_bytes, std::max(remaining_preassigned_bytes / kClaimLimitDivisor, kMinClaimLimitBytes));

      const auto batch = assigner.ClaimBatch(rank, static_cast<std::int64_t>(free_bytes), staging_buffer_size);
      CATCH_REQUIRE(batch.ok());
      // An empty batch tells the rank that no entry is left for it.
      CATCH_REQUIRE(batch->empty() == (claimable_count == 0));
      if (batch->empty()) {
        active_ranks.erase(active_ranks.begin() + static_cast<std::ptrdiff_t>(rank_position));
        continue;
      }

      std::size_t batch_staging_bytes = 0;
      for (const std::int64_t claim : *batch) {
        CATCH_REQUIRE(claim >= 0);
        const auto entry_index = static_cast<std::size_t>(claim);
        CATCH_CAPTURE(entry_index);
        CATCH_REQUIRE(entry_index < entries.size());
        CATCH_REQUIRE(entries[entry_index].IsTargetedAt(rank));
        const bool claimed_before = claimed[entry_index];
        CATCH_REQUIRE_FALSE(claimed_before);
        if (preassigned[entry_index] != rank) {
          // A rank takes another rank's entry only once its own share is gone.
          bool own_share_is_claimed = true;
          for (std::size_t other = 0; other < entries.size(); ++other) {
            own_share_is_claimed = own_share_is_claimed && (claimed[other] || preassigned[other] != rank);
          }
          CATCH_REQUIRE(own_share_is_claimed);
        }
        claimed[entry_index] = true;
        --unclaimed_count;
        batch_staging_bytes += entries[entry_index].StagingSize();
      }
      // The first entry is granted even when it does not fit. Every later one fits the claim limit.
      if (batch->size() > 1) {
        CATCH_REQUIRE(batch_staging_bytes <= limit_bytes);
      }
      if (batch_staging_bytes < limit_bytes) {
        // The batch stopped with room left, so the rank's entries ran out or one of them needs more room.
        const std::size_t room = limit_bytes - batch_staging_bytes;
        bool every_remaining_entry_fits = true;
        bool any_entry_remains = false;
        for (std::size_t entry_index = 0; entry_index < entries.size(); ++entry_index) {
          if (!claimed[entry_index] && entries[entry_index].IsTargetedAt(rank)) {
            any_entry_remains = true;
            every_remaining_entry_fits = every_remaining_entry_fits && entries[entry_index].StagingSize() <= room;
          }
        }
        CATCH_REQUIRE_FALSE((any_entry_remains && every_remaining_entry_fits));
      }
    }

    CATCH_CAPTURE(seed);
    CATCH_CHECK(unclaimed_count == 0);
    for (std::size_t entry_index = 0; entry_index < entries.size(); ++entry_index) {
      CATCH_CAPTURE(entry_index);
      const bool was_claimed = claimed[entry_index];
      CATCH_CHECK(was_claimed == !entries[entry_index].target_ranks.empty());
    }
  }
}

}  // namespace futuretensor::test
