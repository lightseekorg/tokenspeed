// Copyright (c) 2026 LightSeek Foundation
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <unordered_set>
#include <vector>

#include "cache/coordinator/cache_coordinator.h"
#include "cache/coordinator/cleaning_branch.h"
#include "cache/core/block_pool.h"
#include "cache/prefix/prefix_hasher.h"
#include "cache/tier/cleaning_ticket_builder.h"
#include "cache/tier/disk.h"
#include "cache_test_access.h"
#include "integration_test_helper.h"

namespace tokenspeed::test {
namespace {

constexpr std::int32_t kGrain = 4;

DiskConfig DefaultDiskConfig() {
    return DiskConfig{.max_operations = 4,
                      .max_blocks_per_operation = 64,
                      .max_host_blocks = 64,
                      .max_write_host_blocks = 64,
                      .max_queued_cleanings = 64,
                      .min_prefetch_tokens = 1,
                      .wait_timeout_us = 1000,
                      .ready_timeout_us = 1000};
}

std::vector<std::int32_t> Packing(std::span<const CacheGroupSpec> specs) {
    std::vector<std::int32_t> packing;
    packing.reserve(specs.size());
    for (const auto& spec : specs) {
        packing.push_back(spec.cache_blocks_per_lcm_block);
    }
    return packing;
}

std::vector<CacheGroupSpec> FullOnly() {
    return {{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kGrain}};
}

std::vector<CacheGroupSpec> FullAndState() {
    return {{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kGrain},
            {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0}};
}

struct TestPrompt {
    TestPrompt(std::int32_t pages, std::int32_t seed) : tokens(static_cast<std::size_t>(pages * kGrain)) {
        std::iota(tokens.begin(), tokens.end(), seed * 1000 + 1);
        std::vector<std::span<const std::int32_t>> spans;
        spans.reserve(static_cast<std::size_t>(pages));
        for (std::int32_t page = 0; page < pages; ++page) {
            spans.emplace_back(tokens.data() + page * kGrain, kGrain);
        }
        hashes = ComputePrefixHashes(spans, "");
    }

    std::vector<std::int32_t> tokens;
    std::vector<std::string> hashes;
};

class CleaningFixture {
public:
    CleaningFixture(std::vector<CacheGroupSpec> specs, std::int32_t disk_parents, std::int32_t host_parents = 64)
        : device{64, Packing(specs)},
          host{host_parents, Packing(specs)},
          disk{disk_parents, Packing(specs)},
          coordinator{MakeCoordinator(specs, kGrain, device, /*enable_l3_storage=*/false, &host, &disk,
                                      /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                      /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0)} {}

    std::vector<CacheKey> PublishHostOnly(const TestPrompt& prompt) {
        std::vector<BlockTable> tables(coordinator.NumGroups());
        EXPECT_TRUE(AdmitForTest(coordinator, tables, static_cast<std::int32_t>(prompt.tokens.size())));
        coordinator.CacheCompletedBlocks(
            tables,
            RequestProgress{.completed_pages = CompletedPages{.tokens = prompt.tokens,
                                                              .prefix_hashes = prompt.hashes,
                                                              .publish_state = true,
                                                              .boundary_kind = CacheBoundaryKind::kEndpoint,
                                                              .stream_completed_to_host = false},
                            .num_computed_tokens = static_cast<std::int32_t>(prompt.tokens.size())},
            CacheCoordinatorTestAccess::NextAccessEpoch(coordinator));
        coordinator.Free(tables);
        std::vector<CacheKey> keys;
        for (std::uint32_t g = 0; g < static_cast<std::uint32_t>(coordinator.NumGroups()); ++g) {
            for (CacheKey& key : coordinator.Store().KeysForGroup(prompt.hashes, g)) {
                if (coordinator.Store().LocationOf(device, g, key)) {
                    keys.push_back(std::move(key));
                }
            }
        }
        for (const CacheKey& key : keys) {
            CacheBlockRef block = coordinator.Host().AcquireHostBlock(key.group_id, 0);
            EXPECT_TRUE(block);
            coordinator.Host().CacheHostBlock(block, key, std::nullopt);
        }
        EXPECT_TRUE(coordinator.ClearDeviceCache());
        return keys;
    }

    void CopyToDisk(std::span<const CacheKey> keys) {
        for (const CacheKey& key : keys) {
            const std::array<std::uint32_t, 1> group{key.group_id};
            const std::array<std::int32_t, 1> bucket{0};
            auto batch = coordinator.Disk().AcquireDiskBlocks(group, bucket);
            ASSERT_EQ(batch.allocated, 1u);
            const auto source = coordinator.Store().Groups()[key.group_id].Index().Inspect(host, key);
            ASSERT_TRUE(source);
            coordinator.Disk().CacheDiskBlock(batch.blocks[0], key, source->metadata);
        }
    }

    BlockPool device;
    BlockPool host;
    BlockPool disk;
    CacheCoordinator coordinator;
};

PlannedCleaningBranch MakeLinearBranch(std::span<const CacheKey> keys) {
    PlannedCleaningBranch branch{};
    for (std::size_t i = 0; i < keys.size(); ++i) {
        const auto boundary_tokens = static_cast<std::int32_t>(i + 1) * kGrain;
        branch.rows.push_back(PlannedCleaningBranch::Row{.boundary_tokens = boundary_tokens, .key = keys[i]});
    }
    if (!keys.empty()) {
        branch.tip_hash = keys.back().content_hash;
        branch.tip_boundary_tokens = static_cast<std::int32_t>(keys.size()) * kGrain;
    }
    return branch;
}

TEST(CleaningTicketBuilderTest, DeduplicatesIntraBranchAndSharedPrefixKeys) {
    CleaningFixture fix(FullOnly(), /*disk_parents=*/16);
    const std::vector<CacheKey> keys_a = fix.PublishHostOnly(TestPrompt(2, 1));
    const std::vector<CacheKey> keys_b = fix.PublishHostOnly(TestPrompt(2, 2));
    ASSERT_EQ(keys_a.size(), 2u);
    ASSERT_EQ(keys_b.size(), 2u);

    const DiskConfig config = DefaultDiskConfig();
    const std::unordered_set<CacheKey, CacheKeyHash> in_flight_writes;
    const std::unordered_set<std::int32_t> clean_parents;
    CleaningTicketBuilder builder{fix.coordinator, config, /*credits=*/8, in_flight_writes, clean_parents};

    // Branch 1 repeats keys_a[0] inside its own row list.
    PlannedCleaningBranch b1{};
    b1.tip_hash = keys_a[1].content_hash;
    b1.tip_boundary_tokens = 2 * kGrain;
    b1.rows.push_back({.boundary_tokens = kGrain, .key = keys_a[0]});
    b1.rows.push_back({.boundary_tokens = kGrain, .key = keys_a[0]});
    b1.rows.push_back({.boundary_tokens = 2 * kGrain, .key = keys_a[1]});
    const CleaningFeedStatus s1 = builder.FeedBranch(b1);
    EXPECT_TRUE(s1.keep_scanning);
    EXPECT_TRUE(s1.placed);
    EXPECT_TRUE(builder.IsChosen(keys_a[0]));
    EXPECT_TRUE(builder.IsChosen(keys_a[1]));

    // Branch 2 shares keys_a[0] with Branch 1 and adds keys_b[0].
    PlannedCleaningBranch b2{};
    b2.tip_hash = keys_b[0].content_hash;
    b2.tip_boundary_tokens = 2 * kGrain;
    b2.rows.push_back({.boundary_tokens = kGrain, .key = keys_a[0]});
    b2.rows.push_back({.boundary_tokens = 2 * kGrain, .key = keys_b[0]});
    const CleaningFeedStatus s2 = builder.FeedBranch(b2);
    EXPECT_TRUE(s2.keep_scanning);
    EXPECT_TRUE(s2.placed);

    // Branch 3 has only already-chosen keys: keeps scanning without placing rows.
    PlannedCleaningBranch b3{};
    b3.rows.push_back({.boundary_tokens = kGrain, .key = keys_a[0]});
    const CleaningFeedStatus s3 = builder.FeedBranch(b3);
    EXPECT_TRUE(s3.keep_scanning);
    EXPECT_FALSE(s3.placed);

    CleaningTicketBuilder::Result built = builder.Finish();
    ASSERT_TRUE(built.ticket.has_value());
    EXPECT_EQ(built.dropped_cleanings, 0u);
    EXPECT_EQ(built.ticket->keys.size(), 3u);
    ASSERT_EQ(built.ticket->branches.size(), 2u);
    EXPECT_EQ(built.ticket->branches[0].first_row, 0u);
    EXPECT_EQ(built.ticket->branches[0].past_end_row, 2u);
    EXPECT_TRUE(built.ticket->branches[0].required_published_deps.empty());
    EXPECT_EQ(built.ticket->branches[1].first_row, 2u);
    EXPECT_EQ(built.ticket->branches[1].past_end_row, 3u);
    ASSERT_EQ(built.ticket->branches[1].required_published_deps.size(), 1u);
    EXPECT_EQ(built.ticket->branches[1].required_published_deps[0], keys_a[0]);
}

TEST(CleaningTicketBuilderTest, TruncatesAtCreditBoundAndTrimsPostTruncationDeps) {
    CleaningFixture fix(FullOnly(), /*disk_parents=*/16);
    const std::vector<CacheKey> keys = fix.PublishHostOnly(TestPrompt(4, 3));
    const std::vector<CacheKey> dep_keys = fix.PublishHostOnly(TestPrompt(2, 4));
    ASSERT_EQ(keys.size(), 4u);
    ASSERT_EQ(dep_keys.size(), 2u);
    fix.CopyToDisk(dep_keys);

    const DiskConfig config = DefaultDiskConfig();
    const std::unordered_set<CacheKey, CacheKeyHash> in_flight_writes;
    const std::unordered_set<std::int32_t> clean_parents;
    CleaningTicketBuilder builder{fix.coordinator, config, /*credits=*/2, in_flight_writes, clean_parents};

    PlannedCleaningBranch branch = MakeLinearBranch(keys);
    // Attach one Disk prerequisite within the kept prefix (boundary 4) and one
    // past the credit-truncated prefix (boundary 16).
    branch.disk_deps.push_back({.boundary_tokens = kGrain, .key = dep_keys[0]});
    branch.disk_deps.push_back({.boundary_tokens = 4 * kGrain, .key = dep_keys[1]});

    // Credit truncation places the prefix and stops scanning immediately.
    const CleaningFeedStatus status = builder.FeedBranch(branch);
    EXPECT_FALSE(status.keep_scanning);
    EXPECT_TRUE(status.placed);

    // Feeding another branch after credits are exhausted places nothing.
    const CleaningFeedStatus extra = builder.FeedBranch(branch);
    EXPECT_FALSE(extra.keep_scanning);
    EXPECT_FALSE(extra.placed);

    CleaningTicketBuilder::Result built = builder.Finish();
    ASSERT_TRUE(built.ticket.has_value());
    EXPECT_EQ(built.dropped_cleanings, 0u);
    ASSERT_EQ(built.ticket->keys.size(), 2u);
    EXPECT_EQ(built.ticket->keys[0], keys[0]);
    EXPECT_EQ(built.ticket->keys[1], keys[1]);
    ASSERT_EQ(built.ticket->branches.size(), 1u);
    ASSERT_EQ(built.ticket->branches[0].required_published_deps.size(), 1u);
    EXPECT_EQ(built.ticket->branches[0].required_published_deps[0], dep_keys[0]);
    EXPECT_EQ(built.ticket->branches[0].disk_dependencies.size(), 1u);
    EXPECT_EQ(fix.coordinator.Disk().NumPinnedDiskCachedBlocks(), 1);
}

TEST(CleaningTicketBuilderTest, RetriesFailedPlacementsUpToBudgetAndClearsRecoveredKeys) {
    CleaningFixture fix(FullOnly(), /*disk_parents=*/2);
    const std::vector<CacheKey> disk_fill = fix.PublishHostOnly(TestPrompt(2, 5));
    const std::vector<CacheKey> dirty_keys = fix.PublishHostOnly(TestPrompt(4, 6));
    fix.CopyToDisk(disk_fill);
    // Pin all Disk entries so placement fails for every candidate.
    std::vector<CacheBlockRef> pins;
    for (const CacheKey& key : disk_fill) {
        CacheBlockRef pin = fix.coordinator.Disk().AcquireDiskCachedBlock(key);
        ASSERT_TRUE(pin);
        pins.push_back(std::move(pin));
    }

    const DiskConfig config = DefaultDiskConfig();
    const std::unordered_set<CacheKey, CacheKeyHash> in_flight_writes;
    const std::unordered_set<std::int32_t> clean_parents;
    {
        CleaningTicketBuilder builder{fix.coordinator, config, /*credits=*/2, in_flight_writes, clean_parents};
        for (std::size_t attempt = 0; attempt < CleaningTicketBuilder::kMaxPlacementAttempts; ++attempt) {
            PlannedCleaningBranch branch{};
            branch.rows.push_back({.boundary_tokens = kGrain, .key = dirty_keys[attempt]});
            const CleaningFeedStatus status = builder.FeedBranch(branch);
            EXPECT_FALSE(status.placed);
            EXPECT_EQ(status.keep_scanning, attempt + 1 < CleaningTicketBuilder::kMaxPlacementAttempts);
        }
        CleaningTicketBuilder::Result built = builder.Finish();
        EXPECT_FALSE(built.ticket.has_value());
        // 4 unique failed keys capped by credits (2).
        EXPECT_EQ(built.dropped_cleanings, 2u);
    }

    // Release Disk pins and verify that a key skipped by an earlier failed
    // branch (missing Disk dep) is cleared from dropped_cleanings once a later
    // branch places it.
    pins.clear();
    {
        CleaningTicketBuilder builder{fix.coordinator, config, /*credits=*/4, in_flight_writes, clean_parents};
        PlannedCleaningBranch missing_dep{};
        missing_dep.rows.push_back({.boundary_tokens = kGrain, .key = dirty_keys[0]});
        missing_dep.disk_deps.push_back({.boundary_tokens = kGrain, .key = dirty_keys[3]});  // Not on Disk.
        const CleaningFeedStatus failed = builder.FeedBranch(missing_dep);
        EXPECT_TRUE(failed.keep_scanning);
        EXPECT_FALSE(failed.placed);

        PlannedCleaningBranch valid{};
        valid.rows.push_back({.boundary_tokens = kGrain, .key = dirty_keys[0]});
        const CleaningFeedStatus ok = builder.FeedBranch(valid);
        EXPECT_TRUE(ok.keep_scanning);
        EXPECT_TRUE(ok.placed);

        CleaningTicketBuilder::Result built = builder.Finish();
        ASSERT_TRUE(built.ticket.has_value());
        EXPECT_EQ(built.dropped_cleanings, 0u);
        ASSERT_EQ(built.ticket->keys.size(), 1u);
        EXPECT_EQ(built.ticket->keys[0], dirty_keys[0]);
    }
}

TEST(CleaningTicketBuilderTest, ReserveDeclineCapRespectsCleanParentsAndStopsAfterPlacement) {
    {
        CleaningFixture fix(FullOnly(), /*disk_parents=*/1);
        const std::vector<CacheKey> clean_keys = fix.PublishHostOnly(TestPrompt(1, 7));
        const std::vector<CacheKey> dirty_keys = fix.PublishHostOnly(TestPrompt(1, 8));
        fix.CopyToDisk(clean_keys);

        const auto host_loc = fix.coordinator.Store().LocationOf(fix.host, clean_keys[0].group_id, clean_keys[0]);
        ASSERT_TRUE(host_loc.has_value());
        const std::unordered_set<std::int32_t> clean_parents{host_loc->lcm_block_id};

        const DiskConfig config = DefaultDiskConfig();
        const std::unordered_set<CacheKey, CacheKeyHash> in_flight_writes;
        CleaningTicketBuilder builder{fix.coordinator, config, /*credits=*/4, in_flight_writes, clean_parents};
        const PlannedCleaningBranch branch = MakeLinearBranch(dirty_keys);

        for (std::size_t decline = 0; decline < CleaningTicketBuilder::kMaxReserveDeclines; ++decline) {
            const CleaningFeedStatus status = builder.FeedBranch(branch);
            EXPECT_FALSE(status.placed);
            EXPECT_EQ(status.keep_scanning, decline + 1 < CleaningTicketBuilder::kMaxReserveDeclines);
        }

        CleaningTicketBuilder::Result built = builder.Finish();
        EXPECT_FALSE(built.ticket.has_value());
        EXPECT_EQ(built.dropped_cleanings, 0u);
        EXPECT_TRUE(fix.coordinator.Disk().ContainsDiskCachedBlock(clean_keys[0]));
    }

    // Once a branch is placed, the very next reserve decline stops scanning immediately.
    {
        CleaningFixture fix(FullOnly(), /*disk_parents=*/2);
        const std::vector<CacheKey> clean_keys = fix.PublishHostOnly(TestPrompt(1, 14));
        const std::vector<CacheKey> dirty_a = fix.PublishHostOnly(TestPrompt(1, 15));
        const std::vector<CacheKey> dirty_b = fix.PublishHostOnly(TestPrompt(1, 16));
        fix.CopyToDisk(clean_keys);

        const auto host_loc = fix.coordinator.Store().LocationOf(fix.host, clean_keys[0].group_id, clean_keys[0]);
        ASSERT_TRUE(host_loc.has_value());
        const std::unordered_set<std::int32_t> clean_parents{host_loc->lcm_block_id};

        const DiskConfig config = DefaultDiskConfig();
        const std::unordered_set<CacheKey, CacheKeyHash> in_flight_writes;
        CleaningTicketBuilder builder{fix.coordinator, config, /*credits=*/4, in_flight_writes, clean_parents};

        const CleaningFeedStatus first = builder.FeedBranch(MakeLinearBranch(dirty_a));
        EXPECT_TRUE(first.placed);
        EXPECT_TRUE(first.keep_scanning);

        const CleaningFeedStatus second = builder.FeedBranch(MakeLinearBranch(dirty_b));
        EXPECT_FALSE(second.placed);
        EXPECT_FALSE(second.keep_scanning);

        CleaningTicketBuilder::Result built = builder.Finish();
        ASSERT_TRUE(built.ticket.has_value());
        EXPECT_EQ(built.dropped_cleanings, 0u);
        ASSERT_EQ(built.ticket->keys.size(), 1u);
        EXPECT_EQ(built.ticket->keys[0], dirty_a[0]);
        EXPECT_TRUE(fix.coordinator.Disk().ContainsDiskCachedBlock(clean_keys[0]));
    }
}

TEST(CleaningTicketBuilderTest, PinsDiskPrerequisitesAndReleasesAllResourcesOnDiscard) {
    CleaningFixture fix(FullOnly(), /*disk_parents=*/8);
    const std::vector<CacheKey> keys = fix.PublishHostOnly(TestPrompt(2, 9));
    ASSERT_EQ(keys.size(), 2u);
    fix.CopyToDisk(std::span{keys}.first(1));
    const std::int32_t free_disk_before = fix.disk.NumEmptyLcmBlocks();

    const DiskConfig config = DefaultDiskConfig();
    const std::unordered_set<CacheKey, CacheKeyHash> in_flight_writes;
    const std::unordered_set<std::int32_t> clean_parents;
    {
        CleaningTicketBuilder builder{fix.coordinator, config, /*credits=*/4, in_flight_writes, clean_parents};
        PlannedCleaningBranch branch{};
        branch.tip_hash = keys[1].content_hash;
        branch.tip_boundary_tokens = 2 * kGrain;
        branch.rows.push_back({.boundary_tokens = 2 * kGrain, .key = keys[1]});
        branch.disk_deps.push_back({.boundary_tokens = kGrain, .key = keys[0]});
        const CleaningFeedStatus status = builder.FeedBranch(branch);
        EXPECT_TRUE(status.keep_scanning);
        EXPECT_TRUE(status.placed);
        EXPECT_EQ(fix.coordinator.Disk().NumPinnedDiskCachedBlocks(), 1);
        EXPECT_EQ(fix.coordinator.Host().NumPinnedHostCachedBlocks(), 1);
        // Discard without calling Finish(): RAII releases all held blocks.
    }
    EXPECT_EQ(fix.coordinator.Disk().NumPinnedDiskCachedBlocks(), 0);
    EXPECT_EQ(fix.coordinator.Host().NumPinnedHostCachedBlocks(), 0);
    EXPECT_EQ(fix.disk.NumEmptyLcmBlocks(), free_disk_before);
}

TEST(CleaningTicketBuilderTest, FacadeRoutesGdsCandidatesWithGatesAndExclusions) {
    CleaningFixture fix(FullAndState(), /*disk_parents=*/16);
    fix.coordinator.ConfigureEviction(
        PrefixCacheEvictionConfig::Gds(PrefillCost{1, 0}, std::vector<double>(fix.coordinator.NumGroups(), 0.01)));
    const std::vector<CacheKey> short_keys = fix.PublishHostOnly(TestPrompt(1, 10));
    const std::vector<CacheKey> in_flight_keys = fix.PublishHostOnly(TestPrompt(3, 11));
    const std::vector<CacheKey> eligible_keys = fix.PublishHostOnly(TestPrompt(3, 12));

    const DiskConfig config = DefaultDiskConfig();
    const std::unordered_set<CacheKey, CacheKeyHash> in_flight_writes{in_flight_keys.begin(), in_flight_keys.end()};
    const std::unordered_set<std::int32_t> clean_parents;
    CleaningTicketBuilder builder{fix.coordinator, config, /*credits=*/8, in_flight_writes, clean_parents};
    const CleaningCandidateQuery query{
        .min_clean_tokens = 3 * kGrain,
        .require_reuse_for_cleaning = false,
        .max_blocks_hint = 8,
        .max_branches_hint = CleaningTicketBuilder::kMaxPlacementAttempts,
        .repair_scan_resume_epoch = std::nullopt,
    };
    const CleaningScanResult scan = fix.coordinator.VisitHostCleaningBranches(query, builder);
    EXPECT_FALSE(scan.next_repair_scan_resume_epoch.has_value());

    CleaningTicketBuilder::Result built = builder.Finish();
    ASSERT_TRUE(built.ticket.has_value());
    EXPECT_EQ(built.dropped_cleanings, 0u);
    ASSERT_EQ(built.ticket->keys.size(), eligible_keys.size());
    for (const CacheKey& key : eligible_keys) {
        EXPECT_NE(std::ranges::find(built.ticket->keys, key), built.ticket->keys.end());
    }
    for (const CacheKey& key : short_keys) {
        EXPECT_EQ(std::ranges::find(built.ticket->keys, key), built.ticket->keys.end());
    }
    for (const CacheKey& key : in_flight_keys) {
        EXPECT_EQ(std::ranges::find(built.ticket->keys, key), built.ticket->keys.end());
    }
}

TEST(CleaningTicketBuilderTest, FacadeRoutesLruRepairAndResetsResumeCursorAfterFullScan) {
    CleaningFixture fix(FullOnly(), /*disk_parents=*/16);
    const std::vector<CacheKey> keys = fix.PublishHostOnly(TestPrompt(3, 13));
    ASSERT_EQ(keys.size(), 3u);
    // Publish only the tip on Disk so the facade must repair its dirty ancestors
    // beneath the qualifying Disk tip even though ancestors are below min_clean_tokens.
    fix.CopyToDisk(std::span{keys}.last(1));

    const DiskConfig config = DefaultDiskConfig();
    const std::unordered_set<CacheKey, CacheKeyHash> in_flight_writes;
    const std::unordered_set<std::int32_t> clean_parents;

    // First verify that with all keys excluded, a full fallback scan resets an
    // existing resume cursor back to nullopt when the budget is not exhausted.
    {
        const std::unordered_set<CacheKey, CacheKeyHash> all_in_flight{keys.begin(), keys.end()};
        CleaningTicketBuilder builder{fix.coordinator, config, /*credits=*/8, all_in_flight, clean_parents};
        const CleaningCandidateQuery query{
            .min_clean_tokens = 3 * kGrain,
            .require_reuse_for_cleaning = false,
            .max_blocks_hint = 8,
            .max_branches_hint = CleaningTicketBuilder::kMaxPlacementAttempts,
            .repair_scan_resume_epoch = 1,
        };
        const CleaningScanResult scan = fix.coordinator.VisitHostCleaningBranches(query, builder);
        EXPECT_FALSE(scan.next_repair_scan_resume_epoch.has_value());
        EXPECT_FALSE(builder.Finish().ticket.has_value());
    }

    // Now run without exclusions: the LRU facade repairs keys[0] and keys[1]
    // and pins the Disk tip keys[2] as a required dependency.
    {
        CleaningTicketBuilder builder{fix.coordinator, config, /*credits=*/8, in_flight_writes, clean_parents};
        const CleaningCandidateQuery query{
            .min_clean_tokens = 3 * kGrain,
            .require_reuse_for_cleaning = false,
            .max_blocks_hint = 8,
            .max_branches_hint = CleaningTicketBuilder::kMaxPlacementAttempts,
            .repair_scan_resume_epoch = std::nullopt,
        };
        fix.coordinator.VisitHostCleaningBranches(query, builder);
        CleaningTicketBuilder::Result built = builder.Finish();
        ASSERT_TRUE(built.ticket.has_value());
        ASSERT_EQ(built.ticket->keys.size(), 2u);
        EXPECT_EQ(built.ticket->keys[0], keys[0]);
        EXPECT_EQ(built.ticket->keys[1], keys[1]);
        ASSERT_EQ(built.ticket->branches.size(), 1u);
        EXPECT_EQ(built.ticket->branches[0].disk_dependencies.size(), 1u);
        ASSERT_EQ(built.ticket->branches[0].required_published_deps.size(), 1u);
        EXPECT_EQ(built.ticket->branches[0].required_published_deps[0], keys[2]);
    }
}

TEST(CleaningTicketBuilderTest, FacadeRoutesHybridLruCheckpointsAndRepairsDiskState) {
    CleaningFixture fix(FullAndState(), /*disk_parents=*/16);
    const std::vector<CacheKey> keys_a = fix.PublishHostOnly(TestPrompt(2, 17));
    const std::vector<CacheKey> keys_b = fix.PublishHostOnly(TestPrompt(2, 18));
    ASSERT_EQ(keys_a.size(), 3u);  // 2 Full KV pages + 1 State checkpoint
    ASSERT_EQ(keys_b.size(), 3u);

    const DiskConfig config = DefaultDiskConfig();
    const std::unordered_set<std::int32_t> clean_parents;

    // Primary hybrid ranking selects the older checkpoint (A) first and orders
    // KV history rows strictly ahead of the State checkpoint row.
    {
        const std::unordered_set<CacheKey, CacheKeyHash> in_flight_writes;
        CleaningTicketBuilder builder{fix.coordinator, config, /*credits=*/3, in_flight_writes, clean_parents};
        const CleaningCandidateQuery query{
            .min_clean_tokens = 2 * kGrain,
            .require_reuse_for_cleaning = false,
            .max_blocks_hint = 3,
            .max_branches_hint = CleaningTicketBuilder::kMaxPlacementAttempts,
            .repair_scan_resume_epoch = std::nullopt,
        };
        fix.coordinator.VisitHostCleaningBranches(query, builder);
        CleaningTicketBuilder::Result built = builder.Finish();
        ASSERT_TRUE(built.ticket.has_value());
        ASSERT_EQ(built.ticket->keys.size(), 3u);
        EXPECT_FALSE(fix.coordinator.GroupIsState(built.ticket->keys[0].group_id));
        EXPECT_FALSE(fix.coordinator.GroupIsState(built.ticket->keys[1].group_id));
        EXPECT_TRUE(fix.coordinator.GroupIsState(built.ticket->keys[2].group_id));
        for (const CacheKey& key : keys_a) {
            EXPECT_NE(std::ranges::find(built.ticket->keys, key), built.ticket->keys.end());
        }
    }

    // With B's State already published on Disk and A excluded, the hybrid LRU
    // facade repairs B's dirty KV history rows and pins B's Disk State dep.
    const auto state_it =
        std::ranges::find_if(keys_b, [&](const CacheKey& key) { return fix.coordinator.GroupIsState(key.group_id); });
    ASSERT_NE(state_it, keys_b.end());
    const CacheKey& state_b = *state_it;
    fix.CopyToDisk(std::span{&state_b, 1});
    {
        const std::unordered_set<CacheKey, CacheKeyHash> in_flight_writes{keys_a.begin(), keys_a.end()};
        CleaningTicketBuilder builder{fix.coordinator, config, /*credits=*/8, in_flight_writes, clean_parents};
        const CleaningCandidateQuery query{
            .min_clean_tokens = 2 * kGrain,
            .require_reuse_for_cleaning = false,
            .max_blocks_hint = 8,
            .max_branches_hint = CleaningTicketBuilder::kMaxPlacementAttempts,
            .repair_scan_resume_epoch = std::nullopt,
        };
        fix.coordinator.VisitHostCleaningBranches(query, builder);
        CleaningTicketBuilder::Result built = builder.Finish();
        ASSERT_TRUE(built.ticket.has_value());
        ASSERT_EQ(built.ticket->keys.size(), 2u);
        for (const CacheKey& key : built.ticket->keys) {
            EXPECT_FALSE(fix.coordinator.GroupIsState(key.group_id));
        }
        ASSERT_EQ(built.ticket->branches.size(), 1u);
        EXPECT_EQ(built.ticket->branches[0].disk_dependencies.size(), 1u);
        ASSERT_EQ(built.ticket->branches[0].required_published_deps.size(), 1u);
        EXPECT_EQ(built.ticket->branches[0].required_published_deps[0], state_b);
    }
}

}  // namespace
}  // namespace tokenspeed::test
