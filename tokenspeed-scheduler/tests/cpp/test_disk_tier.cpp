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

// The Disk tier below Host (docs/rfcs/0006-disk-tier.md) on the coordinator:
// cleaning writes dirty Host entries to Disk, a prefetch reads a prompt's
// Disk-only prefix back into Host, and Disk entries count in the boundary
// tree like the other tiers'.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory_resource>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "cache/coordinator/cache_coordinator.h"
#include "cache/coordinator/gds_tiered.h"
#include "cache/coordinator/tier_eviction_planner.h"
#include "cache/core/block_pool.h"
#include "cache/prefix/prefix_hasher.h"
#include "cache/tier/disk_manager.h"
#include "cache/tier/peer_exports.h"
#include "cache/tier/peer_host_landings.h"
#include "cache_event_test_sink.h"
#include "cache_test_access.h"
#include "integration_test_helper.h"

namespace tokenspeed::test {
namespace {

constexpr std::int32_t kGrain = 4;

DiskConfig Limits() {
    return DiskConfig{.max_operations = 4,
                      .max_blocks_per_operation = 64,
                      .max_host_blocks = 64,
                      .max_write_host_blocks = 64,
                      .max_queued_cleanings = 64,
                      .min_prefetch_tokens = 1,
                      .wait_timeout_us = 1000,
                      .ready_timeout_us = 1000};
}

TEST(DiskConfigTest, BoundsRowsPerOperation) {
    auto limits = Limits();
    limits.max_blocks_per_operation = 1 << 20;
    EXPECT_NO_THROW(limits.Validate());
    for (const auto rows : {0, (1 << 20) + 1}) {
        limits.max_blocks_per_operation = rows;
        EXPECT_THROW(limits.Validate(), std::invalid_argument);
    }
}

std::vector<std::int32_t> Packing(std::span<const CacheGroupSpec> specs) {
    std::vector<std::int32_t> packing;
    for (const auto& spec : specs) packing.push_back(spec.cache_blocks_per_lcm_block);
    return packing;
}

std::vector<CacheGroupSpec> FullOnly() {
    return {{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kGrain}};
}

std::vector<CacheGroupSpec> FullAndState() {
    return {{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kGrain},
            {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0}};
}

// A prompt of `pages` full pages, distinct per `seed`.
struct Prompt {
    Prompt(std::int32_t pages, std::int32_t seed) : tokens(static_cast<std::size_t>(pages * kGrain)) {
        std::iota(tokens.begin(), tokens.end(), seed * 1000 + 1);
        std::vector<std::span<const std::int32_t>> spans;
        for (std::int32_t page = 0; page < pages; ++page) {
            spans.emplace_back(tokens.data() + page * kGrain, kGrain);
        }
        hashes = ComputePrefixHashes(spans, "");
    }

    PromptPrefix Prefix() const {
        return PromptPrefix{
            .prefix_hashes = hashes, .tokens = tokens, .max_tokens = static_cast<std::int32_t>(tokens.size())};
    }

    std::vector<std::int32_t> tokens;
    std::vector<std::string> hashes;
};

class DiskTierCache {
public:
    DiskTierCache(std::vector<CacheGroupSpec> specs, std::int32_t disk_parents, DiskConfig limits = Limits(),
                  std::int32_t host_parents = 64)
        : device{64, Packing(specs)},
          host{host_parents, Packing(specs)},
          disk{disk_parents, Packing(specs)},
          coordinator{MakeCoordinator(specs, kGrain, device, /*enable_l3_storage=*/false, &host, &disk,
                                      /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                      /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0)},
          disks{coordinator, limits} {}

    std::vector<BlockTable> OnDevice(const Prompt& prompt) {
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
        return tables;
    }

    // Publishes the prompt on the Device -- a checkpoint at its end with State
    // groups -- copies every entry to a fresh Host block, as a write-back would,
    // and empties the Device: the prompt then lives in dirty Host entries.
    std::vector<CacheKey> OnHostOnly(const Prompt& prompt) {
        auto tables = OnDevice(prompt);
        coordinator.Free(tables);
        std::vector<CacheKey> keys = DeviceKeys(prompt);
        for (const CacheKey& key : keys) {
            CacheBlockRef block = coordinator.Host().AcquireHostBlock(key.group_id, 0);
            EXPECT_TRUE(block);
            coordinator.Host().CacheHostBlock(block, key, std::nullopt);
        }
        EXPECT_TRUE(coordinator.ClearDeviceCache());
        return keys;
    }

    // A write-back's Host placement of `rows` Full blocks as one segment.
    HostCache::HostAllocationBatch PlaceSegment(std::size_t rows) {
        const std::vector<std::uint32_t> groups(rows, 0);
        const std::vector<std::int32_t> buckets(rows, 0);
        const std::array segments{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = rows}};
        return coordinator.Host().AcquireHostSegments(groups, buckets, segments);
    }

    bool OnHost(const CacheKey& key) const { return coordinator.Host().ContainsHostCachedBlock(key); }

    // The prompt's keys the Device indexes, Full pages first.
    std::vector<CacheKey> DeviceKeys(const Prompt& prompt) const {
        std::vector<CacheKey> keys;
        for (std::uint32_t group = 0; group < static_cast<std::uint32_t>(coordinator.NumGroups()); ++group) {
            for (CacheKey& key : coordinator.Store().KeysForGroup(prompt.hashes, group)) {
                if (coordinator.Store().LocationOf(device, group, key)) keys.push_back(std::move(key));
            }
        }
        return keys;
    }

    void EvictFromHost(std::span<const CacheKey> keys) {
        for (const CacheKey& key : keys) {
            const auto location = coordinator.Store().LocationOf(host, key.group_id, key);
            ASSERT_TRUE(location);
            ASSERT_TRUE(coordinator.Evictor().EvictHostCachedBlock(key.group_id, *location,
                                                                   &CacheEvictor::HostEvictionStats::lru));
        }
    }

    // Starts one cleaning write and returns it.
    DiskOperation Clean(std::span<const CacheKey> keys) {
        disks.QueueCleaning(keys);
        disks.StartCleaning();
        const std::vector<DiskOperation> commands = disks.TakeCommands();
        EXPECT_EQ(commands.size(), 1u);
        return commands.empty() ? DiskOperation{} : commands.front();
    }

    std::int32_t HostHitTokens(const Prompt& prompt) const {
        const PrefixProbe probe = coordinator.Prober().ProbePromptPrefix(prompt.Prefix());
        return std::max(probe.device.num_common_tokens, probe.host.num_common_tokens);
    }

    BlockPool device;
    BlockPool host;
    BlockPool disk;
    CacheCoordinator coordinator;
    DiskTransferManager disks;
};

void CopyToDisk(DiskTierCache& cache, std::span<const CacheKey> keys) {
    for (const auto& key : keys) {
        const std::array group{key.group_id};
        const std::array<std::int32_t, 1> bucket{0};
        auto batch = cache.coordinator.Disk().AcquireDiskBlocks(group, bucket);
        ASSERT_EQ(batch.allocated, 1u);
        const auto source = cache.coordinator.Store().Groups()[key.group_id].Index().Inspect(cache.host, key);
        ASSERT_TRUE(source);
        cache.coordinator.Disk().CacheDiskBlock(batch.blocks[0], key, source->metadata);
    }
}

TEST(DiskTierTest, CleaningWritesDirtyHostEntriesAndPublishesThemOnDisk) {
    DiskTierCache cache(FullOnly(), /*disk_parents=*/16);
    const Prompt prompt(4, 1);
    const std::vector<CacheKey> keys = cache.OnHostOnly(prompt);
    ASSERT_EQ(keys.size(), 4u);

    const DiskOperation write = cache.Clean(keys);
    EXPECT_EQ(write.kind, DiskOpKind::kWrite);
    ASSERT_EQ(write.group_ids.size(), 4u);
    EXPECT_TRUE(std::ranges::all_of(write.host_blocks, [](std::int32_t block) { return block > 0; }));
    EXPECT_TRUE(std::ranges::all_of(write.disk_blocks, [](std::int32_t block) { return block > 0; }));
    // Nothing is on the Disk before every owner reports the write.
    EXPECT_FALSE(std::ranges::any_of(
        keys, [&](const CacheKey& key) { return cache.coordinator.Disk().ContainsDiskCachedBlock(key); }));
    EXPECT_EQ(cache.coordinator.Host().NumPinnedHostCachedBlocks(), 4) << "the write holds its Host sources";

    cache.disks.Complete(cache::DiskDone{.op_id = write.op_id, .success = true});
    EXPECT_TRUE(std::ranges::all_of(keys, [&](const CacheKey& key) {
        return cache.coordinator.Disk().ContainsDiskCachedBlock(key) &&
               cache.coordinator.Host().ContainsHostCachedBlock(key);
    })) << "the Host entries stay, now clean";
    EXPECT_EQ(cache.coordinator.Host().NumPinnedHostCachedBlocks(), 0);
    EXPECT_FALSE(cache.disks.HasPending());
    EXPECT_EQ(cache.disks.WrittenBlocks(), 4u);
    EXPECT_TRUE(CacheCoordinatorTestAccess::BoundaryTreeMismatches(cache.coordinator).empty());

    // A clean entry is not written again.
    cache.disks.QueueCleaning(keys);
    cache.disks.StartCleaning();
    EXPECT_TRUE(cache.disks.TakeCommands().empty());
}

TEST(DiskTierTest, CleaningAPageWritesTheDirtyPagesAboveItFirst) {
    DiskTierCache cache(FullOnly(), /*disk_parents=*/16);
    const Prompt prompt(4, 1);
    const std::vector<CacheKey> keys = cache.OnHostOnly(prompt);
    const DiskOperation write = cache.Clean(std::span{keys}.last(1));
    ASSERT_EQ(write.group_ids.size(), 4u);
    cache.disks.Complete(cache::DiskDone{.op_id = write.op_id, .success = true});
    for (const CacheKey& key : keys) {
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
    }
}

TEST(DiskTierTest, AFailedWritePublishesNothing) {
    DiskTierCache cache(FullOnly(), /*disk_parents=*/16);
    const Prompt prompt(2, 1);
    const std::vector<CacheKey> keys = cache.OnHostOnly(prompt);
    const DiskOperation write = cache.Clean(keys);
    cache.disks.Complete(cache::DiskDone{.op_id = write.op_id, .success = false});
    EXPECT_EQ(cache.coordinator.Disk().NumDiskCachedBlocks(), 0);
    EXPECT_EQ(cache.disk.NumOccupiedSlots(), 0) << "the unpublished Disk blocks go back";
    EXPECT_EQ(cache.disks.FailedWrites(), 1u);
}

TEST(DiskTierTest, APrefetchReadsACleanedPrefixTheHostDroppedBackIntoHost) {
    DiskTierCache cache(FullOnly(), /*disk_parents=*/16);
    const Prompt prompt(4, 1);
    const std::vector<CacheKey> keys = cache.OnHostOnly(prompt);
    const DiskOperation write = cache.Clean(keys);
    cache.disks.Complete(cache::DiskDone{.op_id = write.op_id, .success = true});
    cache.EvictFromHost(keys);
    ASSERT_EQ(cache.HostHitTokens(prompt), 0);

    StorageLease read = cache.disks.StartRead(prompt.Prefix());
    ASSERT_TRUE(read);
    const std::vector<DiskOperation> commands = cache.disks.TakeCommands();
    ASSERT_EQ(commands.size(), 1u);
    EXPECT_EQ(commands[0].kind, DiskOpKind::kRead);
    EXPECT_EQ(commands[0].disk_blocks, write.disk_blocks) << "the read's sources are the cleaned blocks";
    EXPECT_EQ(cache.HostHitTokens(prompt), 0) << "nothing is published before the read completes";
    EXPECT_FALSE(cache.disks.Completed(read.OperationId()));

    cache.disks.Complete(cache::DiskDone{.op_id = read.OperationId(), .success = true});
    EXPECT_TRUE(cache.disks.Completed(read.OperationId()));
    EXPECT_EQ(cache.HostHitTokens(prompt), 16);
    EXPECT_EQ(cache.coordinator.Host().NumPinnedHostCachedBlocks(), 4) << "the lease holds them for its request";
    read.reset();
    EXPECT_EQ(cache.coordinator.Host().NumPinnedHostCachedBlocks(), 0);
    EXPECT_FALSE(cache.disks.HasPending());
    EXPECT_TRUE(CacheCoordinatorTestAccess::BoundaryTreeMismatches(cache.coordinator).empty());
}

TEST(DiskTierTest, APrefetchReadsOnlyWhatTheHostLacks) {
    DiskTierCache cache(FullOnly(), /*disk_parents=*/16);
    const Prompt prompt(4, 1);
    const std::vector<CacheKey> keys = cache.OnHostOnly(prompt);
    const DiskOperation write = cache.Clean(keys);
    cache.disks.Complete(cache::DiskDone{.op_id = write.op_id, .success = true});
    cache.EvictFromHost(std::span{keys}.last(2));
    ASSERT_EQ(cache.HostHitTokens(prompt), 8);

    StorageLease read = cache.disks.StartRead(prompt.Prefix());
    ASSERT_TRUE(read);
    const std::vector<DiskOperation> commands = cache.disks.TakeCommands();
    ASSERT_EQ(commands.size(), 1u);
    EXPECT_EQ(commands[0].group_ids.size(), 2u);
    cache.disks.Complete(cache::DiskDone{.op_id = read.OperationId(), .success = true});
    EXPECT_EQ(cache.HostHitTokens(prompt), 16);
}

TEST(DiskTierTest, AFailedReadDropsOnlyConfirmedUnreadableRows) {
    DiskTierCache cache(FullOnly(), /*disk_parents=*/16);
    const Prompt prompt(3, 1);
    const std::vector<CacheKey> keys = cache.OnHostOnly(prompt);
    CopyToDisk(cache, keys);
    cache.EvictFromHost(keys);

    // A cancelled operation or a caller error has no confirmed failed rows.
    {
        StorageLease read = cache.disks.StartRead(prompt.Prefix());
        ASSERT_TRUE(read);
        ASSERT_EQ(cache.disks.TakeCommands().size(), 1u);
        cache.disks.Complete(cache::DiskDone{.op_id = read.OperationId(), .success = false});
        EXPECT_EQ(cache.coordinator.Disk().NumDiskCachedBlocks(), 3);
        EXPECT_EQ(cache.HostHitTokens(prompt), 0);
    }

    StorageLease read = cache.disks.StartRead(prompt.Prefix());
    ASSERT_TRUE(read);
    auto commands = cache.disks.TakeCommands();
    ASSERT_EQ(commands.size(), 1u);
    ASSERT_EQ(commands.front().disk_blocks.size(), 3u);
    cache.disks.Complete(cache::DiskDone{.op_id = read.OperationId(), .success = false, .failed_rows = {1}});
    EXPECT_EQ(cache.HostHitTokens(prompt), 0) << "a failed read publishes no Host rows";
    EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[0]));
    EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[1]));
    EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[2]));
    EXPECT_EQ(cache.coordinator.Evictor().DiskEvictions().read_failure.blocks, 1u);
    EXPECT_EQ(cache.disks.NumHeldHostBlocks(), 0u);
}

TEST(DiskTierTest, DisablingDiskKeepsIssuedReadAndCleaningBlocksUntilCompletion) {
    DiskTierCache cache(FullOnly(), /*disk_parents=*/16);
    const Prompt prompt(3, 1);
    const auto keys = cache.OnHostOnly(prompt);
    CopyToDisk(cache, keys);
    cache.EvictFromHost(keys);
    StorageLease read = cache.disks.StartRead(prompt.Prefix());
    ASSERT_TRUE(read);
    ASSERT_EQ(cache.disks.TakeCommands().size(), 1u);
    const Prompt other(2, 2);
    const auto other_keys = cache.OnHostOnly(other);
    const auto write = cache.Clean(other_keys);
    const auto held = cache.disks.NumHeldHostBlocks();
    const auto free_disk = cache.coordinator.Disk().NumFreeLcmBlocks();
    ASSERT_EQ(held, keys.size() + other_keys.size());

    cache.disks.Disable();
    cache.disks.Disable();
    EXPECT_EQ(cache.coordinator.Disk().NumDiskCachedBlocks(), 0);
    EXPECT_EQ(cache.coordinator.Disk().NumFreeLcmBlocks(), free_disk);
    EXPECT_EQ(cache.disks.NumHeldHostBlocks(), held);
    EXPECT_FALSE(cache.disks.StartRead(prompt.Prefix()));
    cache.disks.QueueCleaning(other_keys);
    cache.disks.StartCleaning();
    EXPECT_TRUE(cache.disks.TakeCommands().empty());

    cache.disks.Complete(cache::DiskDone{.op_id = write.op_id, .success = true});
    EXPECT_EQ(cache.coordinator.Disk().NumDiskCachedBlocks(), 0) << "late writes cannot republish Disk";
    EXPECT_EQ(cache.disks.DroppedCleanings(), other_keys.size());
    EXPECT_EQ(cache.disks.NumHeldHostBlocks(), keys.size());
    cache.disks.Complete(cache::DiskDone{.op_id = read.OperationId(), .success = true});
    EXPECT_EQ(cache.disks.NumHeldHostBlocks(), 0u);
    EXPECT_EQ(cache.coordinator.Disk().NumFreeLcmBlocks(), 16);
    EXPECT_EQ(cache.HostHitTokens(prompt), 0);
    EXPECT_EQ(cache.HostHitTokens(other), 8) << "Host remains available";
}

TEST(DiskTierTest, ARequestThatGivesUpBeforeTheReadIsIssuedWithdrawsIt) {
    DiskTierCache cache(FullOnly(), /*disk_parents=*/16);
    const Prompt prompt(2, 1);
    const std::vector<CacheKey> keys = cache.OnHostOnly(prompt);
    const DiskOperation write = cache.Clean(keys);
    cache.disks.Complete(cache::DiskDone{.op_id = write.op_id, .success = true});
    cache.EvictFromHost(keys);

    StorageLease read = cache.disks.StartRead(prompt.Prefix());
    ASSERT_TRUE(read);
    read.reset();
    EXPECT_TRUE(cache.disks.TakeCommands().empty());
    EXPECT_FALSE(cache.disks.HasPending());
    EXPECT_EQ(cache.coordinator.Disk().NumPinnedDiskCachedBlocks(), 0);
}

TEST(DiskTierTest, ARequestThatGivesUpWhileTheReadRunsKeepsItsBlocksUntilItRetires) {
    DiskTierCache cache(FullOnly(), /*disk_parents=*/16);
    const Prompt prompt(2, 1);
    const std::vector<CacheKey> keys = cache.OnHostOnly(prompt);
    const DiskOperation write = cache.Clean(keys);
    cache.disks.Complete(cache::DiskDone{.op_id = write.op_id, .success = true});
    cache.EvictFromHost(keys);

    StorageLease read = cache.disks.StartRead(prompt.Prefix());
    ASSERT_TRUE(read);
    const std::uint64_t id = read.OperationId();
    ASSERT_EQ(cache.disks.TakeCommands().size(), 1u);
    read.reset();
    // The device may still write the destinations.
    EXPECT_TRUE(cache.disks.HasPending());
    EXPECT_EQ(cache.disks.NumHeldHostBlocks(), 2u);
    cache.disks.Complete(cache::DiskDone{.op_id = id, .success = true});
    EXPECT_FALSE(cache.disks.HasPending());
    EXPECT_EQ(cache.HostHitTokens(prompt), 0) << "a read its request gave up publishes nothing";
}

TEST(DiskTierTest, ADiskPlacementEvictsTheLeastRecentlyUsedEntries) {
    DiskTierCache cache(FullOnly(), /*disk_parents=*/4);
    const Prompt first(4, 1);
    const Prompt second(4, 2);
    const std::vector<CacheKey> first_keys = cache.OnHostOnly(first);
    const DiskOperation first_write = cache.Clean(first_keys);
    cache.disks.Complete(cache::DiskDone{.op_id = first_write.op_id, .success = true});
    // Hold Host references on `first` so it remains Host-resident without
    // counting toward the clean Host reserve; cleaning `second` then gains
    // clean parents by evicting the oldest Disk entries (`first`).
    std::vector<CacheBlockRef> first_host_pins;
    first_host_pins.reserve(first_keys.size());
    for (const CacheKey& key : first_keys) {
        first_host_pins.push_back(cache.coordinator.Store().AcquireHostCachedBlock(key));
        ASSERT_TRUE(first_host_pins.back());
    }
    const std::vector<CacheKey> second_keys = cache.OnHostOnly(second);
    const DiskOperation second_write = cache.Clean(second_keys);
    ASSERT_EQ(second_write.group_ids.size(), 4u);
    cache.disks.Complete(cache::DiskDone{.op_id = second_write.op_id, .success = true});
    EXPECT_EQ(cache.coordinator.Evictor().DiskEvictions().lru.blocks, 4u);
    EXPECT_EQ(cache.coordinator.Evictor().DiskEvictions().lru.host_resident, 4u)
        << "the first prompt's Host entries are dirty again";
    for (const CacheKey& key : second_keys) {
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
    }
    EXPECT_TRUE(CacheCoordinatorTestAccess::BoundaryTreeMismatches(cache.coordinator).empty());
}

TEST(DiskTierTest, AnEntryAReadHoldsIsNotEvictedForCleaning) {
    DiskTierCache cache(FullOnly(), /*disk_parents=*/2);
    const Prompt first(2, 1);
    const Prompt second(2, 2);
    const std::vector<CacheKey> first_keys = cache.OnHostOnly(first);
    const DiskOperation first_write = cache.Clean(first_keys);
    cache.disks.Complete(cache::DiskDone{.op_id = first_write.op_id, .success = true});
    cache.EvictFromHost(first_keys);
    StorageLease read = cache.disks.StartRead(first.Prefix());
    ASSERT_TRUE(read);
    ASSERT_EQ(cache.disks.TakeCommands().size(), 1u);

    const std::vector<CacheKey> second_keys = cache.OnHostOnly(second);
    cache.disks.QueueCleaning(second_keys);
    cache.disks.StartCleaning();
    EXPECT_TRUE(cache.disks.TakeCommands().empty()) << "no Disk block is free of the read";
    EXPECT_EQ(cache.disks.DroppedCleanings(), 2u);
    cache.disks.Complete(cache::DiskDone{.op_id = read.OperationId(), .success = true});
    EXPECT_EQ(cache.HostHitTokens(first), 8);
}

TEST(DiskTierTest, APageOnTheDiskKeepsTheHostPagesUnderItResumable) {
    DiskTierCache cache(FullOnly(), /*disk_parents=*/16);
    const Prompt prompt(4, 1);
    const std::vector<CacheKey> keys = cache.OnHostOnly(prompt);
    CopyToDisk(cache, std::span{keys}.first(1));
    // The Host drops the clean root page: on the Disk alone, it is no gap.
    cache.EvictFromHost(std::span{keys}.first(1));
    cache.coordinator.CollectDeadEntries();
    for (const CacheKey& key : std::span{keys}.subspan(1)) {
        EXPECT_TRUE(cache.coordinator.Host().ContainsHostCachedBlock(key));
    }
    // A prefetch brings the root page back; the prompt then resumes in full.
    StorageLease read = cache.disks.StartRead(prompt.Prefix());
    ASSERT_TRUE(read);
    const std::vector<DiskOperation> commands = cache.disks.TakeCommands();
    ASSERT_EQ(commands.size(), 1u);
    EXPECT_EQ(commands[0].group_ids.size(), 1u);
    cache.disks.Complete(cache::DiskDone{.op_id = read.OperationId(), .success = true});
    EXPECT_EQ(cache.HostHitTokens(prompt), 16);
}

TEST(DiskTierTest, APageNoTierHoldsStillLeavesTheHostPagesUnderItDead) {
    DiskTierCache cache(FullOnly(), /*disk_parents=*/16);
    const Prompt prompt(3, 1);
    const std::vector<CacheKey> keys = cache.OnHostOnly(prompt);
    cache.EvictFromHost(std::span{keys}.first(1));
    cache.coordinator.CollectDeadEntries();
    EXPECT_EQ(cache.coordinator.Host().NumHostCachedBlocks(), 0);
}

TEST(DiskTierTest, AStateCheckpointIsCleanedWithItsHistoryAndPrefetchedWithIt) {
    DiskTierCache cache(FullAndState(), /*disk_parents=*/16);
    const Prompt prompt(3, 1);
    const std::vector<CacheKey> keys = cache.OnHostOnly(prompt);
    ASSERT_EQ(keys.size(), 4u) << "three pages and the checkpoint at the prompt end";
    ASSERT_EQ(cache.HostHitTokens(prompt), 12);

    // Cleaning the checkpoint takes the pages under it along.
    const CacheKey& checkpoint = keys.back();
    ASSERT_EQ(checkpoint.group_id, 1u);
    const DiskOperation write = cache.Clean(std::span{&checkpoint, 1});
    EXPECT_EQ(write.group_ids.size(), 4u);
    cache.disks.Complete(cache::DiskDone{.op_id = write.op_id, .success = true});
    cache.EvictFromHost(keys);
    ASSERT_EQ(cache.HostHitTokens(prompt), 0);

    StorageLease read = cache.disks.StartRead(prompt.Prefix());
    ASSERT_TRUE(read);
    const std::vector<DiskOperation> commands = cache.disks.TakeCommands();
    ASSERT_EQ(commands.size(), 1u);
    EXPECT_EQ(commands[0].group_ids.size(), 4u);
    cache.disks.Complete(cache::DiskDone{.op_id = read.OperationId(), .success = true});
    EXPECT_EQ(cache.HostHitTokens(prompt), 12) << "the checkpoint resumes the prompt end";
    EXPECT_TRUE(CacheCoordinatorTestAccess::BoundaryTreeMismatches(cache.coordinator).empty());
}

// A Host placement drops clean entries -- the Disk holds them too -- before
// dirty ones, whatever their age (docs/rfcs/0006-disk-tier.md, Invariant 3).
TEST(DiskTierTest, AWriteBackPlacementDropsANewerCleanPageBeforeAnOlderDirtyOne) {
    DiskTierCache cache(FullOnly(), /*disk_parents=*/16, Limits(), /*host_parents=*/4);
    const std::vector<CacheKey> dirty = cache.OnHostOnly(Prompt(2, 1));
    const std::vector<CacheKey> clean = cache.OnHostOnly(Prompt(2, 2));
    CopyToDisk(cache, clean);
    ASSERT_EQ(cache.coordinator.Host().NumFreeLcmBlocks(), 0);

    const HostCache::HostAllocationBatch batch = cache.PlaceSegment(1);
    EXPECT_EQ(batch.stats.allocated, 1u);
    EXPECT_FALSE(cache.OnHost(clean[1])) << "the clean leaf leaves, though it is the newest";
    EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(clean[1]));
    EXPECT_TRUE(cache.OnHost(clean[0]));
    EXPECT_TRUE(std::ranges::all_of(dirty, [&](const CacheKey& key) { return cache.OnHost(key); }))
        << "no dirty entry is lost while a clean one can make room";
    EXPECT_EQ(cache.coordinator.Evictor().HostEvictions().clean.blocks, 1u);
    EXPECT_EQ(cache.coordinator.Evictor().HostEvictions().lru.blocks, 0u);
    EXPECT_TRUE(CacheCoordinatorTestAccess::BoundaryTreeMismatches(cache.coordinator).empty());
}

TEST(DiskTierTest, AWriteBackPlacementDropsACleanCheckpointWithItsHistoryBeforeADirtyOne) {
    DiskTierCache cache(FullAndState(), /*disk_parents=*/16, Limits(), /*host_parents=*/8);
    const std::vector<CacheKey> dirty = cache.OnHostOnly(Prompt(3, 1));
    const std::vector<CacheKey> clean = cache.OnHostOnly(Prompt(3, 2));
    ASSERT_EQ(clean.size(), 4u) << "three pages and the checkpoint at the prompt end";
    CopyToDisk(cache, clean);
    ASSERT_EQ(cache.coordinator.Host().NumFreeLcmBlocks(), 0);

    EXPECT_EQ(cache.PlaceSegment(1).stats.allocated, 1u);
    EXPECT_TRUE(std::ranges::none_of(clean, [&](const CacheKey& key) { return cache.OnHost(key); }));
    EXPECT_TRUE(std::ranges::all_of(dirty, [&](const CacheKey& key) { return cache.OnHost(key); }));
    EXPECT_EQ(cache.coordinator.Evictor().HostEvictions().clean.blocks, 4u);
    EXPECT_TRUE(CacheCoordinatorTestAccess::BoundaryTreeMismatches(cache.coordinator).empty());
}

// A checkpoint whose State the Disk holds still ranks as dirty when the
// victim it becomes would take a Host page the Disk lacks.
TEST(DiskTierTest, ACleanCheckpointAboveADirtyPageRanksAsDirty) {
    DiskTierCache cache(FullAndState(), /*disk_parents=*/16, Limits(), /*host_parents=*/8);
    const std::vector<CacheKey> older = cache.OnHostOnly(Prompt(3, 1));
    const std::vector<CacheKey> newer = cache.OnHostOnly(Prompt(3, 2));
    CopyToDisk(cache, newer);
    // The newer prompt's root page is dirty again; its checkpoint is not.
    ASSERT_TRUE(cache.coordinator.Disk().DropUnreadableEntry(newer[0]));
    ASSERT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(newer.back()));

    EXPECT_EQ(cache.PlaceSegment(1).stats.allocated, 1u);
    EXPECT_TRUE(std::ranges::all_of(newer, [&](const CacheKey& key) { return cache.OnHost(key); }))
        << "taking the newer checkpoint would take its dirty root page along";
    EXPECT_TRUE(std::ranges::none_of(older, [&](const CacheKey& key) { return cache.OnHost(key); }))
        << "the older checkpoint leaves first, by recency";
    EXPECT_EQ(cache.coordinator.Evictor().HostEvictions().clean.blocks, 0u);
    EXPECT_EQ(cache.coordinator.Evictor().HostEvictions().lru.blocks, 4u);
    EXPECT_TRUE(CacheCoordinatorTestAccess::BoundaryTreeMismatches(cache.coordinator).empty());
}

// A holder lists, for a peer, each page from the fastest tier holding it;
// its Disk pages are pushed (docs/rfcs/0006-disk-tier.md, Peer sharing).
TEST(DiskTierTest, APeerListingNamesEachPageFromTheFastestTierHoldingIt) {
    DiskTierCache cache(FullOnly(), /*disk_parents=*/16);
    const Prompt prompt(4, 1);
    const std::vector<CacheKey> keys = cache.OnHostOnly(prompt);
    const DiskOperation write = cache.Clean(keys);
    cache.disks.Complete(cache::DiskDone{.op_id = write.op_id, .success = true});
    cache.EvictFromHost(std::span{keys}.last(2));

    const cache::PeerLookup lookup{.lease = {.reader = "reader", .id = 1},
                                   .prefix_hashes = prompt.hashes,
                                   .tokens = prompt.tokens,
                                   .max_tokens = static_cast<std::int32_t>(prompt.tokens.size())};
    const PeerAnswer answer = PeerExports::AnswerLookup(cache.coordinator, lookup, /*include_disk=*/true);
    EXPECT_EQ(answer.num_tokens, 16) << "the Disk extends the Host's two pages";
    ASSERT_EQ(answer.pages.size(), 4u);
    for (std::int32_t slot = 0; slot < 4; ++slot) {
        EXPECT_EQ(answer.pages[static_cast<std::size_t>(slot)].slot, slot);
        EXPECT_EQ(answer.pages[static_cast<std::size_t>(slot)].tier, slot < 2 ? CacheTier::kHost : CacheTier::kDisk);
    }
    EXPECT_EQ(answer.pages[2].block_id, write.disk_blocks[2]) << "a Disk page names its Disk block";
    ASSERT_GT(answer.pages[2].slot_gen, 0u);
    EXPECT_NE(answer.pages[2].slot_gen, answer.pages[3].slot_gen);
    EXPECT_TRUE(PeerExports::Matches(cache.coordinator, lookup, answer.num_tokens, answer.pages));
    auto stale = answer.pages;
    --stale[2].slot_gen;
    EXPECT_FALSE(PeerExports::Matches(cache.coordinator, lookup, answer.num_tokens, stale));

    // The hard pin holds the Disk blocks too, until the release.
    PeerExports exports{PeerConfig{.name = "holder",
                                   .incarnation = 1,
                                   .max_leases = 4,
                                   .soft_pin_us = 100,
                                   .hard_pin_us = 1000,
                                   .lookup_timeout_us = 100,
                                   .min_fetch_tokens = 1,
                                   .landing_tier = PeerLandingTier::kDevice,
                                   .max_host_landing_bytes = 0,
                                   .host_ready_timeout_us = 0}};
    exports.Lookup(cache.coordinator, lookup, /*now_us=*/0);
    exports.Pin(cache.coordinator,
                cache::PeerPin{.lease = lookup.lease, .num_tokens = answer.num_tokens, .pages = answer.pages},
                /*now_us=*/1, nullptr);
    EXPECT_TRUE(exports.Held(lookup.lease));
    EXPECT_EQ(cache.coordinator.Disk().NumPinnedDiskCachedBlocks(), 2);
    exports.Release(cache.coordinator, cache::PeerRelease{.lease = lookup.lease, .demote = false}, /*now_us=*/2);
    EXPECT_EQ(cache.coordinator.Disk().NumPinnedDiskCachedBlocks(), 0);
}

TEST(DiskTierTest, APeerListingWithoutADiskGainIsTheDeviceAndHostOne) {
    DiskTierCache cache(FullAndState(), /*disk_parents=*/16);
    const Prompt prompt(3, 1);
    cache.OnHostOnly(prompt);
    const cache::PeerLookup lookup{.lease = {.reader = "reader", .id = 1},
                                   .prefix_hashes = prompt.hashes,
                                   .tokens = prompt.tokens,
                                   .max_tokens = static_cast<std::int32_t>(prompt.tokens.size())};
    const PeerAnswer answer = PeerExports::AnswerLookup(cache.coordinator, lookup, /*include_disk=*/true);
    EXPECT_EQ(answer.num_tokens, 12);
    EXPECT_TRUE(std::ranges::none_of(answer.pages, [](const PeerPage& page) { return page.tier == CacheTier::kDisk; }));
}

TEST(DiskTierTest, AClearDropsTheDiskTierWithTheOthers) {
    DiskTierCache cache(FullAndState(), /*disk_parents=*/16);
    const Prompt prompt(2, 1);
    const std::vector<CacheKey> keys = cache.OnHostOnly(prompt);
    const DiskOperation write = cache.Clean(keys);
    cache.disks.Complete(cache::DiskDone{.op_id = write.op_id, .success = true});
    ASSERT_GT(cache.coordinator.Disk().NumDiskCachedBlocks(), 0);
    ASSERT_TRUE(cache.coordinator.CacheIsClearable(/*include_host=*/true));
    ASSERT_TRUE(cache.coordinator.ClearCache());
    EXPECT_EQ(cache.coordinator.Disk().NumDiskCachedBlocks(), 0);
    EXPECT_EQ(cache.coordinator.Store().Boundaries().Size(), 0u);
}

TEST(DiskTierTest, AHeldDiskEntryRefusesAClear) {
    DiskTierCache cache(FullOnly(), /*disk_parents=*/16);
    const Prompt prompt(2, 1);
    const std::vector<CacheKey> keys = cache.OnHostOnly(prompt);
    const DiskOperation write = cache.Clean(keys);
    cache.disks.Complete(cache::DiskDone{.op_id = write.op_id, .success = true});
    cache.EvictFromHost(keys);
    StorageLease read = cache.disks.StartRead(prompt.Prefix());
    ASSERT_TRUE(read);
    EXPECT_FALSE(cache.coordinator.CacheIsClearable(/*include_host=*/true));
    EXPECT_FALSE(cache.coordinator.ClearCache());
}

TEST(DiskTierTest, RetainingStorageClearDropsOnlyUnpinnedDiskEntries) {
    DiskTierCache cache(FullOnly(), /*disk_parents=*/16);
    const Prompt prompt(2, 1);
    const std::vector<CacheKey> keys = cache.OnHostOnly(prompt);
    ASSERT_FALSE(keys.empty());
    CopyToDisk(cache, keys);
    cache.EvictFromHost(keys);
    ASSERT_GT(cache.coordinator.Disk().NumDiskCachedBlocks(), 0);

    {
        const CacheBlockRef pin = cache.coordinator.Disk().AcquireDiskCachedBlock(keys.front());
        ASSERT_TRUE(pin);
        EXPECT_FALSE(cache.coordinator.CacheIsClearableAfterStorageDrain({}, {}));
        EXPECT_FALSE(cache.coordinator.CacheIsClearableRetainingStorage({}));
    }
    EXPECT_TRUE(cache.coordinator.CacheIsClearableAfterStorageDrain({}, {}));
    {
        const auto unindexed = cache.disk.AcquireBlocks(/*group_id=*/0, /*num=*/1);
        ASSERT_EQ(unindexed.size(), 1u);
        EXPECT_FALSE(cache.coordinator.CacheIsClearableRetainingStorage({}));
    }
    ASSERT_TRUE(cache.coordinator.CacheIsClearableRetainingStorage({}));
    cache.coordinator.ClearCacheRetainingStorage();
    EXPECT_EQ(cache.coordinator.Disk().NumDiskCachedBlocks(), 0);
    EXPECT_EQ(cache.disk.NumOccupiedSlots(), 0);
    EXPECT_EQ(cache.coordinator.Store().Boundaries().Size(), 0u);
}

// The scheduler's side: a waiting prompt prefetches its Disk-only prefix
// before admission, and write-backs queue the Host entries they bring for
// cleaning.
class DiskTierSchedulerTest : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig config = SchedulerTestSuite::MakeConfig();
        config.prefix_granularity = 4;
        // Eight usable Device blocks: pressure's 23-token prompt evicts the
        // second of seed's two cached pages, which the write-back brings to
        // Host; the first stays on the Device.
        config.device_allocator.total_pages = 9;
        config.host_allocator.total_pages = 65;
        config.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
        config.disk_allocator.total_pages = 33;
        config.disk_config = DiskConfig{.max_operations = 4,
                                        .max_blocks_per_operation = 64,
                                        .max_host_blocks = 64,
                                        .max_write_host_blocks = 64,
                                        .max_queued_cleanings = 64,
                                        .min_prefetch_tokens = 1,
                                        .wait_timeout_us = 1000,
                                        .ready_timeout_us = 1000};
        config.cache_groups.front().block_granularity = 4;
        config.cache_groups.front().total_pages = 9;
        SetTestSnapshotPool(config);
        return config;
    }

    // The clock and permissions the control plane agrees on each round.
    void Tick(std::int64_t now_us) {
        ExecutionEvent event;
        event.With(cache::StorageTick{
            .now_us = now_us, .allow_forward = true, .allow_storage = true, .pressure = StoragePressure{0, 0, 0}});
        scheduler_->Advance(std::move(event));
    }

    // Whether the plan runs no forward row.
    static bool Idle(const ExecutionPlan& plan) {
        const ForwardBatch* batch = FindForwardBatch(plan);
        return batch == nullptr || batch->request_ids.empty();
    }

    static std::vector<DiskOperation> DiskOps(const ExecutionPlan& plan) {
        std::vector<DiskOperation> ops;
        for (const CacheOperation& op : ExtractCacheOpsOfKind<DiskOperation>(plan)) {
            ops.push_back(std::get<DiskOperation>(op));
        }
        return ops;
    }

    void AckDisk(const DiskOperation& op, bool success, std::vector<std::size_t> failed_rows = {}) {
        ExecutionEvent event;
        event.With(cache::DiskDone{.op_id = op.op_id, .success = success, .failed_rows = std::move(failed_rows)});
        scheduler_->Advance(std::move(event));
    }

    // seed's second page ends on Host: pressure evicts it from the Device.
    void SeedOnHost() {
        Submit(RequestSpec{.request_id = "seed", .admission_id = 11, .tokens = MakeTokens(8), .max_new_tokens = 1});
        ASSERT_NE(FindForwardBatch(PlanOnce()), nullptr);
        SendForwardDone("seed", {900});
        SendFinish("seed");
        Submit(RequestSpec{
            .request_id = "pressure", .admission_id = 22, .tokens = MakeTokens(23, 101), .max_new_tokens = 1});
        const ExecutionPlan pressure = PlanOnce();
        ASSERT_FALSE(ExtractCacheOpsOfKind<WriteBackBatch>(pressure).empty());
        SendForwardDone("pressure", {900});
        SendFinish("pressure");
        AckWriteBacks(pressure);
    }

    // The Host drops seed's page, as a placement under pressure would drop a
    // clean entry.
    void DropSeedFromHost() {
        CacheCoordinator& coordinator = SchedulerTestAccess::Coordinator(*scheduler_);
        const std::vector<std::int32_t> tokens = MakeTokens(8);
        std::vector<std::span<const std::int32_t>> pages{std::span{tokens}.first(4), std::span{tokens}.last(4)};
        std::int32_t dropped = 0;
        for (const CacheKey& key : coordinator.Store().KeysForGroup(ComputePrefixHashes(pages, ""), 0)) {
            const auto location = coordinator.Store().LocationOf(*coordinator.Store().HostPool(), 0, key);
            if (location) {
                ASSERT_TRUE(coordinator.Disk().ContainsDiskCachedBlock(key)) << "only a clean entry is dropped";
                ASSERT_TRUE(
                    coordinator.Evictor().EvictHostCachedBlock(0, *location, &CacheEvictor::HostEvictionStats::lru));
                ++dropped;
            }
        }
        ASSERT_EQ(dropped, 1);
    }
};

TEST_F(DiskTierSchedulerTest, AWriteBackIsCleanedToDiskInTheNextPlan) {
    Tick(1);
    SeedOnHost();
    EXPECT_EQ(scheduler_->GetDiskStats().queued_cleanings, 0u);
    const std::vector<DiskOperation> writes = DiskOps(PlanOnce());
    ASSERT_EQ(writes.size(), 1u);
    EXPECT_EQ(writes[0].kind, DiskOpKind::kWrite);
    EXPECT_EQ(writes[0].group_ids.size(), 1u);
    EXPECT_TRUE(scheduler_->StoragePending()) << "a Disk write in flight counts as pending storage";
    AckDisk(writes[0], /*success=*/true);
    EXPECT_EQ(scheduler_->GetDiskStats().disk_blocks, 1u);
    EXPECT_FALSE(scheduler_->StoragePending());
}

TEST_F(DiskTierSchedulerTest, APageOnlyTheDiskHoldsIsPrefetchedThenAdmittedAsAHostHit) {
    Tick(1);
    SeedOnHost();
    const std::vector<DiskOperation> writes = DiskOps(PlanOnce());
    ASSERT_EQ(writes.size(), 1u);
    AckDisk(writes[0], /*success=*/true);
    DropSeedFromHost();

    Submit(RequestSpec{.request_id = "hit", .tokens = MakeTokens(9), .max_new_tokens = 1});
    const ExecutionPlan prefetch = PlanOnce();
    EXPECT_TRUE(Idle(prefetch)) << "the prompt waits for its prefetch, holding no pages";
    const std::vector<DiskOperation> reads = DiskOps(prefetch);
    ASSERT_EQ(reads.size(), 1u);
    EXPECT_EQ(reads[0].kind, DiskOpKind::kRead);
    EXPECT_EQ(reads[0].group_ids.size(), 1u) << "the Device holds the first page";
    EXPECT_EQ(scheduler_->GetDiskStats().waiting_requests, 1u);
    EXPECT_TRUE(Idle(PlanOnce())) << "still reading";

    AckDisk(reads[0], /*success=*/true);
    const ExecutionPlan admitted = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(admitted);
    ASSERT_NE(batch, nullptr);
    ASSERT_EQ(batch->request_ids, std::vector<std::string>{"hit"});
    EXPECT_EQ(batch->extend_prefix_lens, std::vector<std::int32_t>{8})
        << "the Device page and the prefetched page resume the prompt";
    EXPECT_FALSE(ExtractCacheOpsOfKind<LoadBackBatch>(admitted).empty());
    EXPECT_EQ(scheduler_->GetDiskStats().ready_requests, 0u) << "the admission took the Ready hold";
}

TEST_F(DiskTierSchedulerTest, APrefetchPastItsDeadlineAdmitsFromTheLocalHit) {
    Tick(1);
    SeedOnHost();
    const std::vector<DiskOperation> writes = DiskOps(PlanOnce());
    ASSERT_EQ(writes.size(), 1u);
    AckDisk(writes[0], /*success=*/true);
    DropSeedFromHost();

    Submit(RequestSpec{.request_id = "hit", .tokens = MakeTokens(9), .max_new_tokens = 1});
    const std::vector<DiskOperation> reads = DiskOps(PlanOnce());
    ASSERT_EQ(reads.size(), 1u);
    Tick(5000);
    const ExecutionPlan admitted = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(admitted);
    ASSERT_NE(batch, nullptr);
    EXPECT_EQ(batch->extend_prefix_lens, std::vector<std::int32_t>{4}) << "the Device page alone";
    EXPECT_EQ(scheduler_->GetDiskStats().wait_timeouts, 1u);
    EXPECT_TRUE(scheduler_->StoragePending()) << "the read keeps its blocks until it retires";
    AckDisk(reads[0], /*success=*/true);
    EXPECT_FALSE(scheduler_->StoragePending());
}

TEST_F(DiskTierSchedulerTest, DiskPrefetchAcquiresNoSlotUntilItsHostLoadHasAnAdmission) {
    auto sink = std::make_shared<RecordingCacheEventSink>();
    scheduler_->SetCacheEventSink(sink);
    Tick(1);
    SeedOnHost();
    const auto writes = DiskOps(PlanOnce());
    ASSERT_EQ(writes.size(), 1u);
    AckDisk(writes.front(), /*success=*/true);
    DropSeedFromHost();
    const auto prior_ownership = sink->slots.size();
    ASSERT_TRUE(sink->prefix_loads.empty());

    Submit(RequestSpec{.request_id = "hit", .admission_id = 33, .tokens = MakeTokens(9), .max_new_tokens = 1});
    const auto prefetch = PlanOnce();
    ASSERT_TRUE(Idle(prefetch));
    const auto reads = DiskOps(prefetch);
    ASSERT_EQ(reads.size(), 1u);
    EXPECT_EQ(reads.front().kind, DiskOpKind::kRead);
    EXPECT_EQ(scheduler_->AllocatedRequestSlots(), 0);
    EXPECT_EQ(sink->slots.size(), prior_ownership);
    EXPECT_TRUE(sink->prefix_loads.empty()) << "Disk-to-Host is not a Device prefix load";

    AckDisk(reads.front(), /*success=*/true);
    EXPECT_EQ(sink->slots.size(), prior_ownership) << "Disk retirement alone assigns no request slot";
    const auto admitted = PlanOnce();
    const auto loads = ExtractCacheOpsOfKind<LoadBackBatch>(admitted);
    ASSERT_EQ(loads.size(), 1u);
    const auto& load = std::get<LoadBackBatch>(loads.front());
    ASSERT_EQ(load.op_ids.size(), 1u);
    ASSERT_EQ(sink->prefix_loads.size(), 1u);
    const auto scheduled = sink->prefix_loads.front();
    ASSERT_NE(FindForwardBatch(admitted), nullptr);
    EXPECT_EQ(FindForwardBatch(admitted)->extend_prefix_lens, std::vector<std::int32_t>{8});
    EXPECT_EQ(load.src_pages.front(), reads.front().host_blocks);
    EXPECT_EQ(scheduled.op_id, load.op_ids.front());
    EXPECT_EQ(scheduled.telemetry, load.telemetry.front());
    EXPECT_EQ(scheduled.telemetry.admission_id, 33u);
    EXPECT_EQ(scheduled.telemetry.request_pool_index, sink->slots.back().slot);
    EXPECT_EQ(scheduled.telemetry.slot_generation, sink->slots.back().generation);

    // A late Host-to-Device completion still belongs to this admission,
    // even after the external request id is reused by another owner.
    SendAbortEvent("hit");
    DrainForwardResults("hit");
    PlanOnce();
    Submit(RequestSpec{.request_id = "hit", .admission_id = 44, .tokens = MakeTokens(2, 500), .max_new_tokens = 1});
    ASSERT_NE(FindForwardBatch(PlanOnce()), nullptr);
    EXPECT_EQ(sink->slots.back().admission_id, 44u);
    EXPECT_EQ(load.telemetry.front().admission_id, 33u);
    SendLoadBackDone(scheduled.op_id);
    EXPECT_EQ(scheduler_->AllocatedRequestSlots(), 1);
    EXPECT_TRUE(sink->restores.empty());
}

// Routers credit Disk hits too: a cleaned boundary is out on the Disk stream.
class DiskTierKvEventsTest : public DiskTierSchedulerTest {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig config = DiskTierSchedulerTest::MakeConfig();
        config.enable_kv_cache_events = true;
        return config;
    }
};

class DiskTierStateRouteTest : public DiskTierKvEventsTest, public ::testing::WithParamInterface<int> {
protected:
    SchedulerConfig MakeConfig() override {
        auto config = DiskTierKvEventsTest::MakeConfig();
        for (int group = 0; group < GetParam(); ++group) {
            config.cache_groups.push_back(
                {.group_id = "state" + std::to_string(group), .total_pages = 9, .attn_kind = AttnKind::kState});
        }
        return config;
    }
};

TEST_P(DiskTierStateRouteTest, DeviceHistoryRecoversWithStateOnLowerTiers) {
    auto& coordinator = SchedulerTestAccess::Coordinator(*scheduler_);
    auto& store = coordinator.Store();
    const Prompt prompt(1, 111);
    Request request(RequestSpec{.request_id = "state", .tokens = prompt.tokens}, kGrain, /*awaits_bootstrap=*/false);
    SchedulerTestAccess::RegisterKvEventPages(*scheduler_, request, prompt.hashes, 0);
    const auto event_hash = request.KvEventBlockHashes(1).front();
    std::vector<BlockTable> tables(coordinator.NumGroups());
    ASSERT_TRUE(AdmitForTest(coordinator, tables, kGrain));
    coordinator.CacheCompletedBlocks(
        tables,
        RequestProgress{.completed_pages = CompletedPages{.tokens = prompt.tokens,
                                                          .prefix_hashes = prompt.hashes,
                                                          .publish_state = true,
                                                          .boundary_kind = CacheBoundaryKind::kEndpoint},
                        .num_computed_tokens = kGrain},
        CacheCoordinatorTestAccess::NextAccessEpoch(coordinator));
    coordinator.Free(tables);
    ASSERT_EQ(scheduler_->DrainKvEvents().size(), 1u);

    const CacheKey history{.content_hash = ContentHash{prompt.hashes.front()}};
    const CacheKey state{.group_id = static_cast<std::uint32_t>(GetParam()), .content_hash = history.content_hash};
    for (const auto& key : {history, state}) {
        auto block = coordinator.Host().AcquireHostBlock(key.group_id, 0);
        ASSERT_TRUE(block);
        coordinator.Host().CacheHostBlock(block, key, std::nullopt);
    }
    const auto state_location = store.LocationOf(store.DevicePool(), state.group_id, state);
    ASSERT_TRUE(state_location);
    ASSERT_TRUE(coordinator.Evictor().EvictCachedBlockAlone(state.group_id, *state_location,
                                                            &CacheEvictor::DeviceEvictionStats::admission,
                                                            /*write_back_segment=*/nullptr));
    const auto host_events = scheduler_->DrainKvEvents();
    ASSERT_EQ(host_events.size(), 1u);
    const auto& host_stored = std::get<KvBlockStoredEvent>(host_events.front());
    EXPECT_EQ(host_stored.medium, KvEventMedium::kHost);
    EXPECT_EQ(host_stored.block_hashes, std::vector{event_hash});
    const auto host_probe = coordinator.Prober().ProbePromptPrefix(prompt.Prefix());
    EXPECT_EQ(host_probe.host.num_common_tokens, kGrain);

    const std::array group{state.group_id};
    const std::array bucket{0};
    auto allocation = coordinator.Disk().AcquireDiskBlocks(group, bucket);
    ASSERT_EQ(allocation.allocated, 1u);
    const auto source = store.Groups()[state.group_id].Index().Inspect(*store.HostPool(), state);
    ASSERT_TRUE(source);
    coordinator.Disk().CacheDiskBlock(allocation.blocks.front(), state, source->metadata);
    const auto host_location = store.LocationOf(*store.HostPool(), state.group_id, state);
    ASSERT_TRUE(host_location);
    ASSERT_TRUE(coordinator.Evictor().EvictHostCachedBlock(state.group_id, *host_location,
                                                           &CacheEvictor::HostEvictionStats::lru));
    const auto disk_events = scheduler_->DrainKvEvents();
    ASSERT_EQ(disk_events.size(), 3u);
    EXPECT_TRUE(std::ranges::any_of(disk_events, [&](const auto& event) {
        const auto* stored = std::get_if<KvBlockStoredEvent>(&event);
        return stored && stored->medium == KvEventMedium::kDisk && stored->block_hashes == std::vector{event_hash};
    }));
    EXPECT_TRUE(store.LocationOf(store.DevicePool(), 0, history));
    if (GetParam() == 2) {
        EXPECT_TRUE(
            store.LocationOf(store.DevicePool(), 1, CacheKey{.group_id = 1, .content_hash = history.content_hash}));
    }
}

INSTANTIATE_TEST_SUITE_P(Hybrid, DiskTierStateRouteTest, ::testing::Values(1, 2));

class DiskTierDeepKvEventsTest : public DiskTierKvEventsTest, public ::testing::WithParamInterface<AttnKind> {
protected:
    static constexpr std::int32_t kPages = 1024;
    static constexpr std::int32_t kPageTokens = 128;

    SchedulerConfig MakeConfig() override {
        auto config = DiskTierKvEventsTest::MakeConfig();
        config.prefix_granularity = kPageTokens;
        config.host_allocator.total_pages = kPages + 3;
        config.cache_groups.front().block_granularity = kPageTokens;
        const bool state = GetParam() == AttnKind::kState;
        if (state) config.disk_allocator.total_pages = kPages + 1;
        config.cache_groups.push_back({.group_id = "auxiliary",
                                       .block_granularity = state ? 0 : kPageTokens,
                                       .total_pages = config.device_allocator.total_pages,
                                       .attn_kind = GetParam(),
                                       .sliding_window_tokens = state ? std::nullopt : std::optional{kPageTokens},
                                       .sink_tokens = state ? 0 : kPageTokens});
        return config;
    }
};

TEST_P(DiskTierDeepKvEventsTest, DisableDiskWithdrawsADeepHybridRoute) {
    auto& coordinator = SchedulerTestAccess::Coordinator(*scheduler_);
    auto& store = coordinator.Store();
    const auto tokens = MakeAlignedTokens(kPages, kPageTokens);
    std::vector<std::span<const std::int32_t>> pages;
    for (std::int32_t i = 0; i < kPages; ++i) {
        pages.push_back(std::span{tokens}.subspan(i * kPageTokens, kPageTokens));
    }
    const auto hashes = ComputePrefixHashes(pages, "");
    Request request(RequestSpec{.request_id = "deep", .tokens = tokens}, kPageTokens, /*awaits_bootstrap=*/false);
    SchedulerTestAccess::RegisterKvEventPages(*scheduler_, request, hashes, 0);
    const auto block_hashes = request.KvEventBlockHashes(hashes.size());
    auto publication = store.Boundaries().LinkPublication(CompletedPages{.tokens = tokens, .prefix_hashes = hashes});

    const auto add_host = [&](const CacheKey& key) {
        auto block = coordinator.Host().AcquireHostBlock(key.group_id, 0);
        ASSERT_TRUE(block);
        coordinator.Host().CacheHostBlock(block, key, std::nullopt);
    };
    for (const auto& key : store.KeysForGroup(hashes, 0)) add_host(key);
    const CacheKey root{.group_id = 1, .content_hash = ContentHash{hashes.front()}};
    const CacheKey tip{.group_id = 1, .content_hash = ContentHash{hashes.back()}};
    add_host(root);
    add_host(tip);

    const auto expect_stores = [&](const std::vector<KvCacheEvent>& events, KvEventMedium medium) {
        ASSERT_EQ(events.size(), block_hashes.size());
        for (std::size_t i = 0; i < events.size(); ++i) {
            const auto* stored = std::get_if<KvBlockStoredEvent>(&events[i]);
            ASSERT_NE(stored, nullptr);
            EXPECT_EQ(stored->medium, medium);
            EXPECT_EQ(stored->block_hashes, std::vector{block_hashes[i]});
            EXPECT_EQ(stored->parent_block_hash, i == 0 ? std::nullopt : std::optional{block_hashes[i - 1]});
        }
    };
    expect_stores(scheduler_->DrainKvEvents(), KvEventMedium::kHost);

    const auto evict_to_disk = [&](const CacheKey& key) {
        const std::array group{key.group_id};
        const std::array bucket{0};
        auto disk = coordinator.Disk().AcquireDiskBlocks(group, bucket);
        ASSERT_EQ(disk.allocated, 1u);
        const auto source = store.Groups()[key.group_id].Index().Inspect(*store.HostPool(), key);
        ASSERT_TRUE(source);
        coordinator.Disk().CacheDiskBlock(disk.blocks[0], key, source->metadata);
        const auto location = store.LocationOf(*store.HostPool(), key.group_id, key);
        ASSERT_TRUE(location);
        ASSERT_TRUE(
            coordinator.Evictor().EvictHostCachedBlock(key.group_id, *location, &CacheEvictor::HostEvictionStats::lru));
    };
    evict_to_disk(root);
    if (GetParam() == AttnKind::kState) {
        EXPECT_TRUE(scheduler_->DrainKvEvents().empty()) << "the Host checkpoint at the tip sustains the whole route";
        evict_to_disk(tip);
    }
    auto events = scheduler_->DrainKvEvents();
    std::vector<KvCacheEvent> disk_stores;
    std::vector<std::uint64_t> host_removals;
    for (auto& event : events) {
        if (const auto* removed = std::get_if<KvBlockRemovedEvent>(&event)) {
            EXPECT_EQ(removed->medium, KvEventMedium::kHost);
            host_removals.insert(host_removals.end(), removed->block_hashes.begin(), removed->block_hashes.end());
        } else {
            disk_stores.push_back(std::move(event));
        }
    }
    const std::vector<std::uint64_t> reversed_hashes(block_hashes.rbegin(), block_hashes.rend());
    EXPECT_EQ(host_removals, reversed_hashes);
    expect_stores(disk_stores, KvEventMedium::kDisk);

    if (GetParam() == AttnKind::kState) {
        // Every page now owns a Disk checkpoint. Disabling Disk must discard
        // the aggregate counts without walking the ancestry once per row.
        for (const auto& hash : std::span{hashes}.subspan(1, hashes.size() - 2)) {
            const std::array group{1u};
            const std::array bucket{0};
            auto disk = coordinator.Disk().AcquireDiskBlocks(group, bucket);
            ASSERT_EQ(disk.allocated, 1u);
            coordinator.Disk().CacheDiskBlock(disk.blocks.front(),
                                              CacheKey{.group_id = 1, .content_hash = ContentHash{hash}}, {});
        }
        ASSERT_EQ(store.Boundaries().Find(root.content_hash)->checkpoint_boundaries_in_subtree[BoundaryTree::kDisk],
                  kPages);
    }
    scheduler_->DisableDisk();
    EXPECT_EQ(store.Boundaries().Find(root.content_hash)->checkpoint_boundaries_in_subtree[BoundaryTree::kDisk], 0);
    const auto start = std::chrono::steady_clock::now();
    events = scheduler_->DrainKvEvents();
    const auto elapsed = std::chrono::steady_clock::now() - start;
    const auto latency_ms = std::chrono::duration<double, std::milli>(elapsed).count();
    RecordProperty("drain_latency_ms", std::to_string(latency_ms));
    EXPECT_LT(latency_ms, 5000.0);
    std::vector<std::uint64_t> disk_removals;
    for (const auto& event : events) {
        const auto* removed = std::get_if<KvBlockRemovedEvent>(&event);
        ASSERT_NE(removed, nullptr);
        EXPECT_EQ(removed->medium, KvEventMedium::kDisk);
        disk_removals.insert(disk_removals.end(), removed->block_hashes.begin(), removed->block_hashes.end());
    }
    EXPECT_EQ(disk_removals, reversed_hashes);
    EXPECT_TRUE(scheduler_->DrainKvEvents().empty());
}

INSTANTIATE_TEST_SUITE_P(Hybrid, DiskTierDeepKvEventsTest,
                         ::testing::Values(AttnKind::kSlidingWindow, AttnKind::kState),
                         [](const auto& info) { return info.param == AttnKind::kState ? "FullState" : "FullSwa"; });

class DiskTierWideKvEventsTest : public DiskTierKvEventsTest {
protected:
    static constexpr std::int32_t kBranches = 4096;

    SchedulerConfig MakeConfig() override {
        auto config = DiskTierKvEventsTest::MakeConfig();
        config.host_allocator.total_pages = 2 * kBranches + 2;
        config.disk_allocator.total_pages = kBranches + 1;
        config.host_group_packing = {1, 1};
        config.cache_groups.push_back({.group_id = "state", .total_pages = 9, .attn_kind = AttnKind::kState});
        return config;
    }
};

TEST_F(DiskTierWideKvEventsTest, RootStateMutationKeepsLeafRoutes) {
    auto& coordinator = SchedulerTestAccess::Coordinator(*scheduler_);
    auto& store = coordinator.Store();
    CacheKey root_state{.group_id = 1};
    std::uint64_t root_event_hash = 0;
    const auto add_host = [&](const CacheKey& key) {
        auto block = coordinator.Host().AcquireHostBlock(key.group_id, 0);
        ASSERT_TRUE(block);
        coordinator.Host().CacheHostBlock(block, key, std::nullopt);
    };
    for (std::int32_t i = 0; i < kBranches; ++i) {
        auto tokens = MakeTokens(2 * kGrain, (i + 1) * 2 * kGrain);
        std::iota(tokens.begin(), tokens.begin() + kGrain, 1);
        const std::array pages{std::span<const std::int32_t>{tokens}.first(kGrain),
                               std::span<const std::int32_t>{tokens}.last(kGrain)};
        const auto hashes = ComputePrefixHashes(pages, "");
        Request request(RequestSpec{.request_id = "branch", .tokens = tokens}, kGrain, /*awaits_bootstrap=*/false);
        SchedulerTestAccess::RegisterKvEventPages(*scheduler_, request, hashes, 0);
        auto publication = store.Boundaries().LinkPublication(
            CompletedPages{.tokens = tokens, .prefix_hashes = hashes, .first_new_prefix_page = i == 0 ? 0 : 1});
        if (i == 0) {
            root_event_hash = request.KvEventBlockHashes(hashes.size()).front();
            root_state.content_hash = ContentHash{hashes.front()};
            add_host(CacheKey{.content_hash = root_state.content_hash});
            add_host(root_state);
        }
        const ContentHash leaf{hashes.back()};
        add_host(CacheKey{.content_hash = leaf});
        const std::array group{1u};
        const std::array bucket{0};
        auto allocation = coordinator.Disk().AcquireDiskBlocks(group, bucket);
        ASSERT_EQ(allocation.allocated, 1u);
        coordinator.Disk().CacheDiskBlock(allocation.blocks.front(), CacheKey{.group_id = 1, .content_hash = leaf}, {});
    }
    const auto initial = scheduler_->DrainKvEvents();
    ASSERT_EQ(initial.size(), kBranches + 1u);

    std::chrono::steady_clock::duration drain_time{};
    const auto drain = [&] {
        const auto start = std::chrono::steady_clock::now();
        auto events = scheduler_->DrainKvEvents();
        drain_time += std::chrono::steady_clock::now() - start;
        return events;
    };
    // Repeat the mutation so a full subtree scan exceeds the drain budget.
    for (int cycle = 0; cycle < 32; ++cycle) {
        const auto location = store.LocationOf(*store.HostPool(), root_state.group_id, root_state);
        ASSERT_TRUE(location);
        ASSERT_TRUE(coordinator.Evictor().EvictHostCachedBlock(root_state.group_id, *location,
                                                               &CacheEvictor::HostEvictionStats::lru));
        const auto removals = drain();
        // The root remains visible on Disk through the leaves.
        ASSERT_EQ(removals.size(), 2u);
        const auto& removed = std::get<KvBlockRemovedEvent>(removals[0]);
        const auto& stored = std::get<KvBlockStoredEvent>(removals[1]);
        EXPECT_EQ(removed.medium, KvEventMedium::kHost);
        EXPECT_EQ(removed.block_hashes, std::vector{root_event_hash});
        EXPECT_EQ(stored.medium, KvEventMedium::kDisk);
        EXPECT_EQ(stored.block_hashes, std::vector{root_event_hash});

        add_host(root_state);
        const auto stores = drain();
        ASSERT_EQ(stores.size(), 2u);
        const auto& disk_removed = std::get<KvBlockRemovedEvent>(stores[0]);
        const auto& host_stored = std::get<KvBlockStoredEvent>(stores[1]);
        EXPECT_EQ(disk_removed.medium, KvEventMedium::kDisk);
        EXPECT_EQ(disk_removed.block_hashes, std::vector{root_event_hash});
        EXPECT_EQ(host_stored.medium, KvEventMedium::kHost);
        EXPECT_EQ(host_stored.block_hashes, std::vector{root_event_hash});
    }
    const auto latency_ms = std::chrono::duration<double, std::milli>(drain_time).count();
    RecordProperty("drain_latency_ms", std::to_string(latency_ms));
    EXPECT_LT(latency_ms, 2000.0);
    EXPECT_TRUE(scheduler_->DrainKvEvents().empty());
}

TEST_F(DiskTierWideKvEventsTest, IndividualLeafWithdrawalsKeepSharedPrefixVisible) {
    auto& coordinator = SchedulerTestAccess::Coordinator(*scheduler_);
    auto& store = coordinator.Store();
    std::vector<CacheKey> leaves;
    std::vector<std::uint64_t> leaf_event_hashes;
    std::uint64_t root_event_hash = 0;
    const auto add_host = [&](const CacheKey& key) {
        auto block = coordinator.Host().AcquireHostBlock(key.group_id, 0);
        ASSERT_TRUE(block);
        coordinator.Host().CacheHostBlock(block, key, std::nullopt);
    };
    for (std::int32_t i = 0; i < kBranches; ++i) {
        auto tokens = MakeTokens(2 * kGrain, (i + 1) * 2 * kGrain);
        for (std::int32_t j = 0; j < kGrain; ++j) tokens[j] = j + 1;
        const std::array pages{std::span<const std::int32_t>{tokens}.first(kGrain),
                               std::span<const std::int32_t>{tokens}.last(kGrain)};
        const auto hashes = ComputePrefixHashes(pages, "");
        Request request(RequestSpec{.request_id = "branch", .tokens = tokens}, kGrain, /*awaits_bootstrap=*/false);
        SchedulerTestAccess::RegisterKvEventPages(*scheduler_, request, hashes, 0);
        const auto event_hashes = request.KvEventBlockHashes(hashes.size());
        auto publication = store.Boundaries().LinkPublication(
            CompletedPages{.tokens = tokens, .prefix_hashes = hashes, .first_new_prefix_page = i == 0 ? 0 : 1});
        if (i == 0) {
            root_event_hash = event_hashes.front();
            add_host(CacheKey{.content_hash = ContentHash{hashes.front()}});
        }
        const ContentHash leaf{hashes.back()};
        add_host(CacheKey{.content_hash = leaf});
        add_host(CacheKey{.group_id = 1, .content_hash = leaf});
        leaves.push_back(CacheKey{.content_hash = leaf});
        leaf_event_hashes.push_back(event_hashes.back());
    }
    auto events = scheduler_->DrainKvEvents();
    ASSERT_EQ(events.size(), kBranches + 1u);
    EXPECT_EQ(std::get<KvBlockStoredEvent>(events.front()).block_hashes, std::vector{root_event_hash});

    std::chrono::steady_clock::duration drain_time{};
    constexpr std::size_t kDrains = 512;
    for (std::size_t i = 0; i < kDrains; ++i) {
        auto key = leaves[i];
        for (const std::uint32_t group : {0u, 1u}) {
            // Half of the changes also unlink the leaf from the route tree.
            if (group == 0 && i % 2 == 0) continue;
            key.group_id = group;
            const auto location = store.LocationOf(*store.HostPool(), group, key);
            ASSERT_TRUE(location);
            ASSERT_TRUE(
                coordinator.Evictor().EvictHostCachedBlock(group, *location, &CacheEvictor::HostEvictionStats::lru));
        }
        const auto start = std::chrono::steady_clock::now();
        events = scheduler_->DrainKvEvents();
        drain_time += std::chrono::steady_clock::now() - start;
        ASSERT_EQ(events.size(), 1u);
        const auto* removed = std::get_if<KvBlockRemovedEvent>(&events.front());
        ASSERT_NE(removed, nullptr);
        EXPECT_EQ(removed->medium, KvEventMedium::kHost);
        EXPECT_EQ(removed->block_hashes, std::vector{leaf_event_hashes[i]});
    }
    const auto latency_ms = std::chrono::duration<double, std::milli>(drain_time).count();
    RecordProperty("drain_latency_ms", std::to_string(latency_ms));
    EXPECT_LT(latency_ms, 5000.0);
    EXPECT_TRUE(scheduler_->DrainKvEvents().empty());
}

class SplitDiskHistoryKvEventsTest : public DiskTierKvEventsTest {
protected:
    SchedulerConfig MakeConfig() override {
        auto config = DiskTierKvEventsTest::MakeConfig();
        config.cache_groups.front().block_granularity = kGrain / 2;
        config.cache_groups.front().total_pages = 1 + 2 * (config.device_allocator.total_pages - 1);
        config.host_group_packing = {2};
        return config;
    }
};

TEST_F(SplitDiskHistoryKvEventsTest, SplitHistoryPublishesBoundaryAndDescendant) {
    auto& coordinator = SchedulerTestAccess::Coordinator(*scheduler_);
    auto& store = coordinator.Store();
    const Prompt prompt(2, 110);
    Request request(RequestSpec{.request_id = "split", .tokens = prompt.tokens}, kGrain, /*awaits_bootstrap=*/false);
    SchedulerTestAccess::RegisterKvEventPages(*scheduler_, request, prompt.hashes, 0);
    const auto hashes = request.KvEventBlockHashes(prompt.hashes.size());
    auto publication =
        store.Boundaries().LinkPublication(CompletedPages{.tokens = prompt.tokens, .prefix_hashes = prompt.hashes});
    const auto keys = store.KeysForGroup(prompt.hashes, 0);
    ASSERT_EQ(keys.size(), 4u);
    for (const auto& key : keys) {
        if (key.page_offset == 0) {
            auto block = coordinator.Host().AcquireHostBlock(0, 0);
            ASSERT_TRUE(block);
            coordinator.Host().CacheHostBlock(block, key, std::nullopt);
        } else {
            const std::array group{0u};
            const std::array bucket{0};
            auto allocation = coordinator.Disk().AcquireDiskBlocks(group, bucket);
            ASSERT_EQ(allocation.allocated, 1u);
            coordinator.Disk().CacheDiskBlock(allocation.blocks.front(), key, {});
        }
    }
    const auto events = scheduler_->DrainKvEvents();
    ASSERT_EQ(events.size(), 2u);
    for (std::size_t i = 0; i < events.size(); ++i) {
        const auto* stored = std::get_if<KvBlockStoredEvent>(&events[i]);
        ASSERT_NE(stored, nullptr);
        EXPECT_EQ(stored->medium, KvEventMedium::kDisk);
        EXPECT_EQ(stored->block_hashes, std::vector{hashes[i]});
        EXPECT_EQ(stored->parent_block_hash, i == 0 ? std::nullopt : std::optional{hashes[i - 1]});
        EXPECT_TRUE(coordinator.BoundaryEventStatusFor(CacheKey{.content_hash = ContentHash{prompt.hashes[i]}}, 0)
                        .disk_publishable);
    }
    EXPECT_TRUE(coordinator.Disk().DropUnreadableEntry(keys[1]));
    const auto removals = scheduler_->DrainKvEvents();
    ASSERT_EQ(removals.size(), 2u);
    for (std::size_t i = 0; i < removals.size(); ++i) {
        const auto* removed = std::get_if<KvBlockRemovedEvent>(&removals[i]);
        ASSERT_NE(removed, nullptr);
        EXPECT_EQ(removed->medium, KvEventMedium::kDisk);
        EXPECT_EQ(removed->block_hashes, std::vector{hashes[1 - i]});
    }
}

TEST_F(DiskTierKvEventsTest, ACleanedBoundaryIsOutOnTheDiskStream) {
    Tick(1);
    SeedOnHost();
    scheduler_->DrainKvEvents();
    const std::vector<DiskOperation> writes = DiskOps(PlanOnce());
    ASSERT_EQ(writes.size(), 1u);
    AckDisk(writes[0], /*success=*/true);
    const std::vector<KvCacheEvent> events = scheduler_->DrainKvEvents();
    EXPECT_TRUE(std::ranges::any_of(events, [](const KvCacheEvent& event) {
        const auto* stored = std::get_if<KvBlockStoredEvent>(&event);
        return stored != nullptr && stored->medium == KvEventMedium::kDisk;
    })) << "the cleaned page is out on the Disk stream";
}

TEST_F(DiskTierKvEventsTest, DisableDiskRevokesDiskEventsAndWaitingPromptAdmitsFromDevice) {
    Tick(1);
    SeedOnHost();
    (void)scheduler_->DrainKvEvents();
    const auto writes = DiskOps(PlanOnce());
    ASSERT_EQ(writes.size(), 1u);
    AckDisk(writes[0], /*success=*/true);
    std::vector<std::uint64_t> stored_hashes;
    for (const auto& event : scheduler_->DrainKvEvents()) {
        const auto* stored = std::get_if<KvBlockStoredEvent>(&event);
        if (stored && stored->medium == KvEventMedium::kDisk) stored_hashes = stored->block_hashes;
    }
    ASSERT_FALSE(stored_hashes.empty());
    DropSeedFromHost();
    Submit(RequestSpec{.request_id = "hit", .tokens = MakeTokens(9), .max_new_tokens = 1});
    const auto reads = DiskOps(PlanOnce());
    ASSERT_EQ(reads.size(), 1u);
    ASSERT_EQ(scheduler_->GetDiskStats().held_host_blocks, 1u);

    scheduler_->DisableDisk();
    scheduler_->DisableDisk();
    std::vector<std::uint64_t> removed_hashes;
    for (const auto& event : scheduler_->DrainKvEvents()) {
        const auto* removed = std::get_if<KvBlockRemovedEvent>(&event);
        if (removed && removed->medium == KvEventMedium::kDisk) removed_hashes = removed->block_hashes;
    }
    EXPECT_EQ(removed_hashes, stored_hashes);

    const ExecutionPlan admitted = PlanOnce();
    EXPECT_TRUE(DiskOps(admitted).empty());
    const ForwardBatch* batch = FindForwardBatch(admitted);
    ASSERT_NE(batch, nullptr);
    EXPECT_EQ(batch->extend_prefix_lens, std::vector<std::int32_t>{4});
    EXPECT_EQ(scheduler_->GetDiskStats().held_host_blocks, 1u);
    AckDisk(reads[0], /*success=*/true);
    EXPECT_EQ(scheduler_->GetDiskStats().held_host_blocks, 0u);
    EXPECT_FALSE(scheduler_->StoragePending());
}

TEST_F(DiskTierSchedulerTest, ACacheClearDrainsTheDiskOperationsInFlight) {
    Tick(1);
    SeedOnHost();
    const std::vector<DiskOperation> writes = DiskOps(PlanOnce());
    ASSERT_EQ(writes.size(), 1u);
    EXPECT_FALSE(scheduler_->CanClearCache()) << "the write is in flight";
    EXPECT_TRUE(scheduler_->CanPrepareStorageClear()) << "the drain discounts the write's Host sources";
    EXPECT_FALSE(scheduler_->CanClearCacheRetainingStorage()) << "a write finishing later would publish old contents";
    scheduler_->CancelStorageForClear();
    EXPECT_TRUE(scheduler_->StorageCurrentPending()) << "cancelling leaves the issued write to retire";
    AckDisk(writes[0], /*success=*/true);
    EXPECT_FALSE(scheduler_->StorageCurrentPending());
    ASSERT_TRUE(scheduler_->ClearCache());
    EXPECT_EQ(scheduler_->GetDiskStats().disk_blocks, 0u);
}

TEST_F(DiskTierSchedulerTest, ACacheClearDrainsAnIssuedDiskRead) {
    Tick(1);
    SeedOnHost();
    const auto writes = DiskOps(PlanOnce());
    ASSERT_EQ(writes.size(), 1u);
    AckDisk(writes.front(), /*success=*/true);
    DropSeedFromHost();
    Submit(RequestSpec{.request_id = "hit", .tokens = MakeTokens(9), .max_new_tokens = 1});
    const auto reads = DiskOps(PlanOnce());
    ASSERT_EQ(reads.size(), 1u);
    ASSERT_EQ(reads.front().kind, DiskOpKind::kRead);
    EXPECT_FALSE(scheduler_->CanClearCache());
    EXPECT_TRUE(scheduler_->CanPrepareStorageClear());
    scheduler_->CancelStorageForClear();
    EXPECT_EQ(scheduler_->GetDiskStats().waiting_requests, 0u);
    EXPECT_TRUE(scheduler_->StorageCurrentPending());
    AckDisk(reads.front(), /*success=*/true);
    EXPECT_FALSE(scheduler_->StorageCurrentPending());
    EXPECT_TRUE(scheduler_->ClearCache());
    EXPECT_EQ(scheduler_->GetDiskStats().disk_blocks, 0u);
}

TEST_F(DiskTierSchedulerTest, AnExternalDiskPinRefusesCacheClearPreparation) {
    Tick(1);
    SeedOnHost();
    const auto writes = DiskOps(PlanOnce());
    ASSERT_EQ(writes.size(), 1u);
    AckDisk(writes.front(), /*success=*/true);
    DropSeedFromHost();
    auto& coordinator = SchedulerTestAccess::Coordinator(*scheduler_);
    const Prompt prompt(2, 0);
    auto pin = coordinator.Disk().AcquireDiskCachedBlock(
        CacheKey{.group_id = 0, .content_hash = ContentHash{prompt.hashes.back()}});
    ASSERT_TRUE(pin);
    EXPECT_FALSE(scheduler_->CanPrepareStorageClear());
    pin = {};
    EXPECT_TRUE(scheduler_->CanPrepareStorageClear());
}

TEST_F(DiskTierSchedulerTest, QuarantinedDiskOperationsHoldBlocksWithoutPendingProgress) {
    Tick(1);
    SeedOnHost();
    const auto writes = DiskOps(PlanOnce());
    ASSERT_EQ(writes.size(), 1u);
    const auto held = scheduler_->GetDiskStats().held_host_blocks;
    ASSERT_GT(held, 0u);
    scheduler_->DisableDisk();
    EXPECT_TRUE(scheduler_->StorageProgressPending());
    scheduler_->QuarantineDiskOperation(writes[0].op_id);
    EXPECT_FALSE(scheduler_->StorageProgressPending());
    EXPECT_FALSE(scheduler_->StorageCurrentPending());
    EXPECT_TRUE(scheduler_->StoragePending());
    EXPECT_FALSE(scheduler_->CanPrepareStorageClear());
    EXPECT_TRUE(scheduler_->StorageNonStorageClearable());
    EXPECT_FALSE(scheduler_->CanClearCacheRetainingStorage());
    EXPECT_FALSE(scheduler_->ClearCache());
    EXPECT_EQ(scheduler_->GetDiskStats().held_host_blocks, held);
}

TEST(DiskTierConfigTest, ADiskTierNeedsHostWriteBackAndItsLimits) {
    SchedulerConfig config{};
    config.prefix_granularity = 4;
    config.device_allocator.total_pages = 9;
    config.host_allocator.total_pages = 9;
    config.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
    config.max_scheduled_tokens = 64;
    config.max_batch_size = 4;
    config.max_resident_requests = 4;
    config.cache_groups.push_back(
        CacheGroupConfig{.group_id = "full", .block_granularity = 4, .total_pages = 9, .attn_kind = AttnKind::kFull});
    config.host_group_packing = {1};
    SetTestSnapshotPool(config);
    config.disk_allocator.total_pages = 9;
    EXPECT_THROW(config.Validate(), std::invalid_argument) << "no disk_config";
    config.disk_config = DiskConfig{.max_operations = 1,
                                    .max_blocks_per_operation = 1,
                                    .max_host_blocks = 1,
                                    .max_write_host_blocks = 1,
                                    .max_queued_cleanings = 1,
                                    .min_prefetch_tokens = 1,
                                    .wait_timeout_us = 1,
                                    .ready_timeout_us = 1};
    EXPECT_THROW(config.Validate(), std::invalid_argument) << "write-through Host";
    config.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
    EXPECT_NO_THROW(config.Validate());
    // Credits count blocks: up to the eight usable parents times the packing.
    config.host_group_packing = {3};
    config.disk_config->max_host_blocks = 24;
    EXPECT_NO_THROW(config.Validate());
    config.disk_config->max_host_blocks = 25;
    EXPECT_THROW(config.Validate(), std::invalid_argument) << "more credits than Host blocks";
    config.disk_config->max_host_blocks = 1;
    config.disk_allocator.total_pages = 1;
    EXPECT_THROW(config.Validate(), std::invalid_argument) << "disk_config without a Disk tier";
}

TEST(DiskTierTest, CleaningAdmissionAndReadSlotReservation) {
    // 1. Cleaning reserves foreground read slots (`max_write_ops = max(1, 4/4) = 1`).
    DiskConfig limits = Limits();
    limits.max_operations = 4;
    limits.max_blocks_per_operation = 1;
    DiskTierCache c1(FullOnly(), 16, limits);
    c1.disks.QueueCleaning(c1.OnHostOnly(Prompt(2, 1)));
    c1.disks.QueueCleaning(c1.OnHostOnly(Prompt(2, 2)));
    c1.disks.StartCleaning();
    ASSERT_EQ(c1.disks.TakeCommands().size(), 1u);
    c1.disks.StartCleaning();
    EXPECT_TRUE(c1.disks.TakeCommands().empty());
    EXPECT_TRUE(c1.disks.HasReadCredits());

    // 2. min_clean_tokens and require_reuse_for_cleaning skip unready branches
    // from residency until they become eligible.
    DiskConfig gated = Limits();
    gated.min_clean_tokens = 12;
    DiskTierCache c2(FullOnly(), 16, gated);
    const auto short_keys = c2.OnHostOnly(Prompt(2, 1));  // 8 < 12
    c2.disks.StartCleaning();
    EXPECT_TRUE(c2.disks.TakeCommands().empty());
    EXPECT_EQ(c2.disks.DroppedCleanings(), 0u);
    const auto long_keys = c2.OnHostOnly(Prompt(4, 2));  // 16 >= 12
    const auto long_write = c2.Clean(std::span{long_keys}.last(1));
    EXPECT_EQ(long_write.group_ids.size(), 4u);
    c2.disks.Complete(cache::DiskDone{.op_id = long_write.op_id, .success = true});
    for (const auto& key : long_keys) EXPECT_TRUE(c2.coordinator.Disk().ContainsDiskCachedBlock(key));
    for (const auto& key : short_keys) EXPECT_FALSE(c2.coordinator.Disk().ContainsDiskCachedBlock(key));

    DiskConfig reuse = Limits();
    reuse.require_reuse_for_cleaning = true;
    DiskTierCache c3(FullOnly(), 16, reuse);
    const auto cold = c3.OnHostOnly(Prompt(2, 1));
    c3.disks.StartCleaning();
    // Not reused yet: nothing is written, and nothing is lost either.
    EXPECT_TRUE(c3.disks.TakeCommands().empty());
    EXPECT_EQ(c3.disks.DroppedCleanings(), 0u);
    // A later admission acquires the Host entries: the next plan rediscovers and cleans them.
    {
        auto& index = c3.coordinator.Store().Groups()[0].Index();
        const auto probe = FullAttnMatcher{}.Probe(index, c3.host, cold, 0, 2, /*extra_hits=*/nullptr);
        const PrefixMatch reused =
            index.AcquireMatched(c3.host, cold, 0, probe, CacheCoordinatorTestAccess::NextAccessEpoch(c3.coordinator),
                                 /*session=*/nullptr);
        EXPECT_EQ(reused.blocks.size(), 2u);
    }
    c3.disks.StartCleaning();
    const auto writes = c3.disks.TakeCommands();
    ASSERT_EQ(writes.size(), 1u);
    EXPECT_EQ(writes[0].group_ids.size(), 2u);
    EXPECT_EQ(c3.disks.DroppedCleanings(), 0u);

    // An entry the Host drops while unreused is never written.
    DiskTierCache c4(FullOnly(), 16, reuse);
    const auto gone = c4.OnHostOnly(Prompt(2, 3));
    c4.disks.StartCleaning();
    EXPECT_TRUE(c4.disks.TakeCommands().empty());
    c4.EvictFromHost(std::span{gone}.last(1));
    c4.EvictFromHost(std::span{gone}.first(1));
    c4.disks.StartCleaning();
    EXPECT_TRUE(c4.disks.TakeCommands().empty());
    EXPECT_EQ(c4.coordinator.Disk().NumDiskCachedBlocks(), 0);
}

TEST(DiskTierTest, PartialHostCreditExhaustionRetryableAndInt32BlockBound) {
    DiskConfig limits = Limits();
    limits.max_operations = 4;
    limits.max_blocks_per_operation = 8;
    limits.max_host_blocks = 5;
    limits.max_write_host_blocks = 5;
    DiskTierCache cache(FullAndState(), 16, limits);
    const Prompt p1(3, 1), p2(3, 2);
    const auto k1 = cache.OnHostOnly(p1), k2 = cache.OnHostOnly(p2);
    CopyToDisk(cache, k1);
    CopyToDisk(cache, k2);
    cache.EvictFromHost(k1);
    cache.EvictFromHost(k2);
    const auto r1 = cache.disks.TryStartRead(p1.Prefix(), /*local_tokens=*/0);
    ASSERT_TRUE(r1.lease);
    const auto r2 = cache.disks.TryStartRead(p2.Prefix(), /*local_tokens=*/0);
    EXPECT_FALSE(r2.lease);
    EXPECT_TRUE(r2.retryable);

    SchedulerConfig cfg{};
    cfg.prefix_granularity = 4;
    cfg.device_allocator.total_pages = 9;
    cfg.host_allocator.total_pages = 9;
    cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
    cfg.max_scheduled_tokens = 64;
    cfg.max_batch_size = 4;
    cfg.max_resident_requests = 4;
    cfg.cache_groups.push_back(
        CacheGroupConfig{.group_id = "full", .block_granularity = 4, .total_pages = 9, .attn_kind = AttnKind::kFull});
    cfg.host_group_packing = {4};
    SetTestSnapshotPool(cfg);
    cfg.disk_allocator.total_pages = (std::numeric_limits<std::int32_t>::max() / 4) + 2;
    cfg.disk_config = Limits();
    EXPECT_THROW(cfg.Validate(), std::invalid_argument);
}

TEST_F(DiskTierKvEventsTest, FailedReadDropsDiskEntryAndUnblocksWithoutPermanentLockout) {
    Tick(1);
    SeedOnHost();
    scheduler_->DrainKvEvents();
    const auto writes = DiskOps(PlanOnce());
    ASSERT_EQ(writes.size(), 1u);
    AckDisk(writes[0], /*success=*/true);
    ASSERT_FALSE(scheduler_->DrainKvEvents().empty());
    DropSeedFromHost();

    Submit(RequestSpec{.request_id = "hit", .tokens = MakeTokens(9), .max_new_tokens = 1});
    const ExecutionPlan prefetch = PlanOnce();
    ASSERT_TRUE(Idle(prefetch));
    const auto reads = DiskOps(prefetch);
    ASSERT_EQ(reads.size(), 1u);

    // Failed Disk read drops the unreadable Disk entry and lets the request admit locally.
    AckDisk(reads[0], /*success=*/false, {0});
    EXPECT_EQ(scheduler_->GetDiskStats().disk_blocks, 0u);
    EXPECT_EQ(scheduler_->GetDiskStats().failed_reads, 1u);
    const ExecutionPlan admitted = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(admitted);
    ASSERT_NE(batch, nullptr);
    EXPECT_EQ(batch->extend_prefix_lens, std::vector<std::int32_t>{4});
}

TEST_F(DiskTierKvEventsTest, SaturatedDiskCreditsDeferRetryUntilInFlightOperationFinishes) {
    Tick(1);
    SeedOnHost();
    const auto writes = DiskOps(PlanOnce());
    ASSERT_EQ(writes.size(), 1u);
    AckDisk(writes[0], /*success=*/true);
    DropSeedFromHost();

    // First request consumes the sole Disk read operation slot (`max_operations = 1`?
    // Fill remaining slots or saturate read credits by submitting multiple hits).
    const std::vector<std::int32_t> tokens = MakeTokens(9);
    for (int i = 0; i < 4; ++i) {
        Submit(RequestSpec{.request_id = "r" + std::to_string(i), .tokens = tokens, .max_new_tokens = 1});
    }
    // Plan with forward disallowed so waiting requests stay queued while read credits saturate.
    const ExecutionPlan first = scheduler_->NextExecutionPlan({.allow_prefill = false});
    const auto first_reads = DiskOps(first);
    ASSERT_FALSE(first_reads.empty());
    // While in-flight operations occupy all credits, another round emits no duplicate reads
    // and leaves waiting requests ready to retry once credits free up.
    const ExecutionPlan second = scheduler_->NextExecutionPlan({.allow_prefill = false});
    EXPECT_TRUE(DiskOps(second).empty());
    for (const auto& op : first_reads) {
        AckDisk(op, /*success=*/true);
    }
    const ExecutionPlan admitted = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(admitted);
    ASSERT_NE(batch, nullptr);
    EXPECT_FALSE(batch->request_ids.empty());
}

TEST(DiskTierTest, DeviceOnlyAuxiliaryRowsCannotCompleteAHostSuffix) {
    for (const auto kind : {AttnKind::kState, AttnKind::kSlidingWindow}) {
        SCOPED_TRACE(static_cast<int>(kind));
        auto specs = FullAndState();
        if (kind == AttnKind::kSlidingWindow) {
            specs.back() = {.attn_kind = kind,
                            .sliding_window = kGrain,
                            .cache_blocks_per_lcm_block = 1,
                            .block_granularity = kGrain};
        }
        DiskTierCache cache(specs, 16);
        const Prompt prompt(2, 109);
        cache.OnHostOnly(prompt);
        auto tables = cache.OnDevice(prompt);
        cache.coordinator.Free(tables);
        const CacheKey tip{.content_hash = ContentHash{prompt.hashes.back()}};
        EXPECT_TRUE(cache.coordinator.GetBoundaryEventStatus(tip, 0, /*disk_enabled=*/true).host_publishable);

        const CacheKey device_root{.content_hash = ContentHash{prompt.hashes.front()}};
        const auto root_location = cache.coordinator.Store().LocationOf(cache.device, 0, device_root);
        ASSERT_TRUE(root_location);
        ASSERT_TRUE(cache.coordinator.Evictor().EvictCachedBlockAlone(
            0, *root_location, &CacheEvictor::DeviceEvictionStats::admission, /*write_back_segment=*/nullptr));
        auto auxiliary = tip;
        auxiliary.group_id = 1;
        cache.EvictFromHost(std::span{&auxiliary, 1});
        ASSERT_TRUE(cache.coordinator.Store().Groups()[1].Index().Contains(cache.device, auxiliary));
        const bool recovers = kind == AttnKind::kState;
        EXPECT_EQ(cache.coordinator.GetBoundaryEventStatus(tip, 0, /*disk_enabled=*/true).host_publishable, recovers);
        EXPECT_EQ(cache.HostHitTokens(prompt) == static_cast<std::int32_t>(prompt.tokens.size()), recovers);
    }
}

TEST(DiskTierTest, HybridStateDiskOnlyResidencyAndHotDescendantVisibility) {
    DiskTierCache cache(FullAndState(), 16);
    std::vector<ContentHash> observed;
    cache.coordinator.SetCacheMutationSink([&](const CacheKey& key, CacheMutation m) {
        if (m == CacheMutation::kLowerTierResidency) observed.push_back(key.content_hash);
    });

    const Prompt turn1(2, 41), turn2(4, 41);
    cache.disks.Complete(cache::DiskDone{.op_id = cache.Clean(cache.OnHostOnly(turn1)).op_id, .success = true});
    cache.disks.Complete(cache::DiskDone{.op_id = cache.Clean(cache.OnHostOnly(turn2)).op_id, .success = true});

    // Evicting P1 State while descendant P3 State stays on Host keeps RAM visibility.
    const ContentHash p1{turn1.hashes[1]}, p3{turn2.hashes[3]};
    cache.EvictFromHost(std::vector<CacheKey>{CacheKey{.group_id = 1, .content_hash = p1}});
    for (const auto& h : turn2.hashes) {
        EXPECT_TRUE(cache.coordinator
                        .GetBoundaryEventStatus(CacheKey{.content_hash = ContentHash{h}}, 0,
                                                /*disk_enabled=*/true)
                        .host_publishable);
    }

    // Evicting P3 State too makes all pages Disk-only and notifies every ancestor with kLowerTierResidency.
    observed.clear();
    cache.EvictFromHost(std::vector<CacheKey>{CacheKey{.group_id = 1, .content_hash = p3}});
    for (const auto& h : turn2.hashes) {
        const ContentHash ch{h};
        EXPECT_NE(std::ranges::find(observed, ch), observed.end());
        const auto st =
            cache.coordinator.GetBoundaryEventStatus(CacheKey{.content_hash = ch}, 0, /*disk_enabled=*/true);
        EXPECT_FALSE(st.host_publishable);
        EXPECT_TRUE(st.disk_publishable);
    }

    // Prefetching P3 State back to Host restores host_publishable and notifies P1.
    observed.clear();
    StorageLease read = cache.disks.StartRead(turn2.Prefix());
    ASSERT_TRUE(read);
    ASSERT_EQ(cache.disks.TakeCommands().size(), 1u);
    cache.disks.Complete(cache::DiskDone{.op_id = read.OperationId(), .success = true});
    EXPECT_NE(std::ranges::find(observed, p1), observed.end());
    for (const auto& h : turn2.hashes) {
        EXPECT_TRUE(cache.coordinator
                        .GetBoundaryEventStatus(CacheKey{.content_hash = ContentHash{h}}, 0,
                                                /*disk_enabled=*/true)
                        .host_publishable);
    }
    EXPECT_TRUE(CacheCoordinatorTestAccess::BoundaryTreeMismatches(cache.coordinator).empty());
}

TEST(DiskTierTest, HybridPeerListAndPinKeepsDeviceStateWhenKvIsOnDisk) {
    DiskTierCache cache(FullAndState(), 16);
    const Prompt prompt(2, 77);
    const std::vector<CacheKey> keys = cache.OnHostOnly(prompt);
    cache.disks.Complete(cache::DiskDone{.op_id = cache.Clean(keys).op_id, .success = true});
    // Evict every group from Host so the KV prefix lives exclusively on Disk.
    cache.EvictFromHost(keys);
    // Re-publish only the State checkpoint on Device at the same boundary:
    // ListWithDisk has split_tokens == 0 (KV pages live on Disk) while the
    // State checkpoint resides on Device.
    std::vector<BlockTable> tables(2);
    ASSERT_TRUE(AdmitForTest(cache.coordinator, tables, static_cast<std::int32_t>(prompt.tokens.size())));
    CacheCompletedBlocksForTest(cache.coordinator, tables, prompt.hashes,
                                CacheCoordinatorTestAccess::NextAccessEpoch(cache.coordinator),
                                /*first_new_prefix_page=*/0, static_cast<std::int32_t>(prompt.tokens.size()),
                                CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                /*publish_state=*/true);
    cache.coordinator.Free(tables);
    // Drop Device KV blocks (group 0) while retaining the Device State block (group 1).
    for (const auto& h : prompt.hashes) {
        const CacheKey key{.group_id = 0, .content_hash = ContentHash{h}};
        const auto location = cache.coordinator.Store().LocationOf(cache.device, 0, key);
        ASSERT_TRUE(location);
        ASSERT_TRUE(cache.coordinator.Evictor().EvictCachedBlockAlone(
            0, *location, &CacheEvictor::DeviceEvictionStats::admission, /*write_back_segment=*/nullptr));
    }

    const cache::PeerLookup lookup{.lease = {.reader = "tp8-reader", .id = 1},
                                   .prefix_hashes = prompt.hashes,
                                   .tokens = prompt.tokens,
                                   .max_tokens = static_cast<std::int32_t>(prompt.tokens.size())};
    const PeerAnswer answer = PeerExports::AnswerLookup(cache.coordinator, lookup, /*include_disk=*/true);
    ASSERT_EQ(answer.num_tokens, static_cast<std::int32_t>(prompt.tokens.size()));
    ASSERT_EQ(answer.pages.size(), 3u);
    auto find_page = [&](std::uint32_t group, std::int32_t slot) {
        const auto it = std::ranges::find_if(answer.pages,
                                             [&](const PeerPage& p) { return p.group_id == group && p.slot == slot; });
        EXPECT_NE(it, answer.pages.end());
        return it != answer.pages.end() ? *it : PeerPage{};
    };
    EXPECT_EQ(find_page(0u, 0).tier, CacheTier::kDisk);
    EXPECT_EQ(find_page(0u, 1).tier, CacheTier::kDisk);
    EXPECT_EQ(find_page(1u, kPeerStateSlot).tier, CacheTier::kDevice);

    PeerConfig peer_cfg{.name = "holder",
                        .incarnation = 1,
                        .max_leases = 4,
                        .soft_pin_us = 1000,
                        .hard_pin_us = 10000,
                        .lookup_timeout_us = 1000,
                        .min_fetch_tokens = kGrain,
                        .landing_tier = PeerLandingTier::kDevice,
                        .max_host_landing_bytes = 0,
                        .host_ready_timeout_us = 0,
                        .versioned_shards = true};
    PeerExports exports{peer_cfg};
    exports.Lookup(cache.coordinator, lookup, /*now_us=*/0);
    exports.Pin(cache.coordinator,
                cache::PeerPin{.lease = answer.lease, .num_tokens = answer.num_tokens, .pages = answer.pages},
                /*now_us=*/0, nullptr);
    EXPECT_TRUE(exports.Held(answer.lease));
    EXPECT_EQ(exports.NumPinnedBlocks(), 3u);
    EXPECT_FALSE(cache.coordinator.ClearCache()) << "Disk + Device pins hold blocks";

    exports.Release(cache.coordinator, cache::PeerRelease{.lease = answer.lease}, /*now_us=*/0);
    EXPECT_EQ(exports.NumPinnedBlocks(), 0u);
    EXPECT_EQ(exports.NumLeases(), 0u);
    EXPECT_TRUE(cache.coordinator.ClearCache());
}

TEST(DiskTierTest, HybridPeerListWithoutDiskKeepsDeviceStateWhenKvIsOnHost) {
    // Regression test for P2-1: when Device KV is evicted (split_tokens == 0)
    // while Host KV and a Device State checkpoint are both present, both
    // `AnswerLookupWithoutDisk` (`ListPrefix`) and `ExportPrefix` must report
    // the Device State checkpoint (`kDevice`) alongside Host KV (`kHost`).
    DiskTierCache cache(FullAndState(), 16);
    const Prompt prompt(2, 83);
    std::vector<BlockTable> tables(2);
    ASSERT_TRUE(AdmitForTest(cache.coordinator, tables, static_cast<std::int32_t>(prompt.tokens.size())));
    CacheCompletedBlocksForTest(cache.coordinator, tables, prompt.hashes,
                                CacheCoordinatorTestAccess::NextAccessEpoch(cache.coordinator),
                                /*first_new_prefix_page=*/0, static_cast<std::int32_t>(prompt.tokens.size()),
                                CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                /*publish_state=*/true);
    cache.coordinator.Free(tables);
    // Copy KV pages to Host and evict KV from Device while retaining Device State.
    for (const auto& h : prompt.hashes) {
        const CacheKey key{.group_id = 0, .content_hash = ContentHash{h}};
        CacheBlockRef host_blk = cache.coordinator.Host().AcquireHostBlock(0, 0);
        ASSERT_TRUE(host_blk);
        cache.coordinator.Host().CacheHostBlock(host_blk, key, std::nullopt);
        const auto dev_loc = cache.coordinator.Store().LocationOf(cache.device, 0, key);
        ASSERT_TRUE(dev_loc);
        ASSERT_TRUE(cache.coordinator.Evictor().EvictCachedBlockAlone(
            0, *dev_loc, &CacheEvictor::DeviceEvictionStats::admission, /*write_back_segment=*/nullptr));
    }

    const cache::PeerLookup lookup{.lease = {.reader = "no-disk-reader", .id = 1},
                                   .prefix_hashes = prompt.hashes,
                                   .tokens = prompt.tokens,
                                   .max_tokens = static_cast<std::int32_t>(prompt.tokens.size())};
    const PeerAnswer answer = PeerExports::AnswerLookup(cache.coordinator, lookup, /*include_disk=*/false);
    ASSERT_EQ(answer.num_tokens, static_cast<std::int32_t>(prompt.tokens.size()));
    ASSERT_EQ(answer.pages.size(), 3u);
    auto find_page = [&](std::uint32_t group, std::int32_t slot) {
        const auto it = std::ranges::find_if(answer.pages,
                                             [&](const PeerPage& p) { return p.group_id == group && p.slot == slot; });
        EXPECT_NE(it, answer.pages.end());
        return it != answer.pages.end() ? *it : PeerPage{};
    };
    EXPECT_EQ(find_page(0u, 0).tier, CacheTier::kHost);
    EXPECT_EQ(find_page(0u, 1).tier, CacheTier::kHost);
    EXPECT_EQ(find_page(1u, kPeerStateSlot).tier, CacheTier::kDevice);

    const auto exported = cache.coordinator.ExportPrefix(cache.coordinator.Prober().ProbePromptPrefix(prompt.Prefix()));
    EXPECT_EQ(exported.num_tokens, answer.num_tokens);
    ASSERT_EQ(exported.blocks.size(), 3u);
    EXPECT_EQ(exported.blocks[2].tier, CacheTier::kDevice);
}

TEST(DiskTierTest, ShardedDiskPrefetchPreservesDiskBlockOwnerBucket) {
    // Reproduces KVP8 (shard_count = 8) local SSD prefetch where Disk blocks
    // reside in arbitrary owner buckets `(j + 3) % 8 != logical_block % 8`.
    std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 8, .block_granularity = kGrain, .shard_count = 8},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0, .shard_count = 1},
    };
    DiskConfig limits = Limits();
    limits.max_host_blocks = 64 * 8;
    limits.max_write_host_blocks = 64 * 8;
    DiskTierCache cache(specs, /*disk_parents=*/16, limits);
    const Prompt prompt(/*pages=*/5, /*seed=*/91);

    // Publish on Device first to register boundary tree nodes, then place each
    // Host KV block in bucket `(j + 3) % 8` so none matches `logical_block % 8`.
    std::vector<BlockTable> tables(2);
    ASSERT_TRUE(AdmitForTest(cache.coordinator, tables, static_cast<std::int32_t>(prompt.tokens.size())));
    CacheCompletedBlocksForTest(cache.coordinator, tables, prompt.hashes,
                                CacheCoordinatorTestAccess::NextAccessEpoch(cache.coordinator),
                                /*first_new_prefix_page=*/0, static_cast<std::int32_t>(prompt.tokens.size()),
                                CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                /*publish_state=*/true);
    cache.coordinator.Free(tables);
    std::vector<CacheKey> keys = cache.DeviceKeys(prompt);
    ASSERT_EQ(keys.size(), 6u);  // 5 KV pages + 1 State checkpoint
    std::int32_t kv_idx = 0;
    for (const CacheKey& key : keys) {
        const std::int32_t bucket = key.group_id == 0 ? ((kv_idx++ + 3) % 8) : 0;
        CacheBlockRef block = cache.coordinator.Host().AcquireHostBlock(key.group_id, bucket);
        ASSERT_TRUE(block);
        cache.coordinator.Host().CacheHostBlock(block, key, std::nullopt);
    }
    ASSERT_TRUE(cache.coordinator.ClearDeviceCache());

    // Clean Host -> Disk (Disk preserves each Host block's owner bucket).
    const DiskOperation write = cache.Clean(keys);
    ASSERT_EQ(write.group_ids.size(), 6u);
    cache.disks.Complete(cache::DiskDone{.op_id = write.op_id, .success = true});
    cache.EvictFromHost(keys);

    // Prefetch Disk -> Host: every row must pair equal-owner Host and Disk blocks.
    StorageLease read = cache.disks.StartRead(prompt.Prefix());
    ASSERT_TRUE(read);
    const auto ops = cache.disks.TakeCommands();
    ASSERT_EQ(ops.size(), 1u);
    const DiskOperation& op = ops[0];
    ASSERT_EQ(op.group_ids.size(), 6u);
    for (std::size_t row = 0; row < op.group_ids.size(); ++row) {
        if (op.group_ids[row] == 0u) {
            EXPECT_EQ((op.host_blocks[row] - 1) % 8, (op.disk_blocks[row] - 1) % 8)
                << "row " << row << " paired Host and Disk blocks from different KVP8 owners";
        }
    }
    cache.disks.Complete(cache::DiskDone{.op_id = op.op_id, .success = true});
    for (const CacheKey& key : keys) {
        EXPECT_TRUE(cache.OnHost(key));
    }
}

TEST(DiskTierTest, ShardedDiskPrefetchMixedTiersPreservesOwners) {
    // Pages 0..1 stay on Host, pages 2..4 live only on Disk with shifted KVP8
    // owner buckets `(j + 5) % 8`; Disk prefetch must skip pages already on Host
    // and allocate Host destinations in each Disk block's own bucket.
    std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 8, .block_granularity = kGrain, .shard_count = 8},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0, .shard_count = 1},
    };
    DiskConfig limits = Limits();
    limits.max_host_blocks = 64 * 8;
    limits.max_write_host_blocks = 64 * 8;
    DiskTierCache cache(specs, /*disk_parents=*/16, limits);
    const Prompt prompt(/*pages=*/5, /*seed=*/97);
    std::vector<BlockTable> tables(2);
    ASSERT_TRUE(AdmitForTest(cache.coordinator, tables, static_cast<std::int32_t>(prompt.tokens.size())));
    CacheCompletedBlocksForTest(cache.coordinator, tables, prompt.hashes,
                                CacheCoordinatorTestAccess::NextAccessEpoch(cache.coordinator),
                                /*first_new_prefix_page=*/0, static_cast<std::int32_t>(prompt.tokens.size()),
                                CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                /*publish_state=*/true);
    cache.coordinator.Free(tables);
    std::vector<CacheKey> keys = cache.DeviceKeys(prompt);
    ASSERT_EQ(keys.size(), 6u);
    std::int32_t kv_idx = 0;
    for (const CacheKey& key : keys) {
        const std::int32_t bucket = key.group_id == 0 ? ((kv_idx++ + 5) % 8) : 0;
        CacheBlockRef block = cache.coordinator.Host().AcquireHostBlock(key.group_id, bucket);
        ASSERT_TRUE(block);
        cache.coordinator.Host().CacheHostBlock(block, key, std::nullopt);
    }
    ASSERT_TRUE(cache.coordinator.ClearDeviceCache());
    const DiskOperation write = cache.Clean(keys);
    cache.disks.Complete(cache::DiskDone{.op_id = write.op_id, .success = true});
    // Evict only pages 2..4 + State from Host; keep pages 0..1 on Host.
    std::vector<CacheKey> tail_keys(keys.begin() + 2, keys.end());
    cache.EvictFromHost(tail_keys);

    StorageLease read = cache.disks.StartRead(prompt.Prefix());
    ASSERT_TRUE(read);
    const auto ops = cache.disks.TakeCommands();
    ASSERT_EQ(ops.size(), 1u);
    const DiskOperation& op = ops[0];
    ASSERT_EQ(op.group_ids.size(), 4u);  // only the 3 Disk KV tail pages + State
    for (std::size_t row = 0; row < op.group_ids.size(); ++row) {
        if (op.group_ids[row] == 0u) {
            EXPECT_EQ((op.host_blocks[row] - 1) % 8, (op.disk_blocks[row] - 1) % 8);
        }
    }
    cache.disks.Complete(cache::DiskDone{.op_id = op.op_id, .success = true});
    for (const CacheKey& key : keys) {
        EXPECT_TRUE(cache.OnHost(key));
    }
}

TEST(DiskTierTest, DiskNodeEntriesIncludesDiskOnlyStateCheckpoint) {
    // Regression test for Fix #3: CacheStore::NodeEntries(disk_pool, node) must
    // check `BoundaryTree::kDisk` (not `kDevice`) so Disk-only State checkpoints
    // are enumerated even when neither Device nor Host holds a checkpoint.
    DiskTierCache cache(FullAndState(), 16);
    const Prompt prompt(2, 101);
    const std::vector<CacheKey> keys = cache.OnHostOnly(prompt);
    cache.disks.Complete(cache::DiskDone{.op_id = cache.Clean(keys).op_id, .success = true});
    cache.EvictFromHost(keys);

    const BoundaryTree::Node* tip = cache.coordinator.Store().Boundaries().Find(ContentHash{prompt.hashes.back()});
    ASSERT_NE(tip, nullptr);
    ASSERT_FALSE(tip->HasCheckpoint(BoundaryTree::kDevice));
    ASSERT_FALSE(tip->HasCheckpoint(BoundaryTree::kHost));
    ASSERT_TRUE(tip->HasCheckpoint(BoundaryTree::kDisk));

    const auto entries = cache.coordinator.Store().NodeEntries(*cache.coordinator.Store().DiskPool(), *tip);
    const bool found_state =
        std::ranges::any_of(entries, [](const CacheStore::NodeEntry& e) { return e.group_id == 1; });
    const bool found_full =
        std::ranges::any_of(entries, [](const CacheStore::NodeEntry& e) { return e.group_id == 0; });
    EXPECT_TRUE(found_state);
    EXPECT_TRUE(found_full);
}

// Feed the actual residency mutations through the same routing view as the
// scheduler. These one-boundary cases isolate the exact medium transition.
void ExpectDiskBoundaryWithdrawal(DiskTierCache& cache, const Prompt& prompt, const auto& invalidate) {
    const CacheKey boundary{.content_hash = ContentHash{prompt.hashes.back()}};
    const auto hash = HashKvBlock(prompt.tokens, std::nullopt);
    const auto descriptor = std::make_shared<const KvEventDescriptor>(
        KvEventDescriptor{.block_hash = hash, .token_ids = prompt.tokens, .block_size = kGrain});
    KvEventPrefixView view;
    const auto project = [&] {
        const auto status = cache.coordinator.GetBoundaryEventStatus(boundary, 0, !cache.disks.Disabled());
        const std::array media{status.device_publishable, status.host_publishable, status.disk_publishable};
        const KvEventMutation mutation{.block_hash = hash,
                                       .stored = std::ranges::any_of(media, std::identity{}) ? descriptor : nullptr,
                                       .resident = media};
        return view.ApplyMutations(std::span{&mutation, 1}).ToEvents();
    };
    const auto stored = project();
    ASSERT_EQ(stored.size(), 1u);
    ASSERT_TRUE(std::holds_alternative<KvBlockStoredEvent>(stored[0]));
    EXPECT_EQ(std::get<KvBlockStoredEvent>(stored[0]).medium, KvEventMedium::kDisk);

    bool notified = false;
    cache.coordinator.SetCacheMutationSink([&](const CacheKey& key, CacheMutation mutation) {
        notified |= key.content_hash == boundary.content_hash && mutation == CacheMutation::kLowerTierResidency;
    });
    invalidate();
    ASSERT_TRUE(notified);
    const auto removed = project();
    ASSERT_EQ(removed.size(), 1u);
    ASSERT_TRUE(std::holds_alternative<KvBlockRemovedEvent>(removed[0]));
    const auto& event = std::get<KvBlockRemovedEvent>(removed[0]);
    EXPECT_EQ(event.medium, KvEventMedium::kDisk);
    EXPECT_EQ(event.block_hashes, (std::vector<std::uint64_t>{hash}));
    EXPECT_TRUE(project().empty());
    cache.coordinator.SetCacheMutationSink(nullptr);
}

TEST(DiskTierTest, SwaDiskOnlyBoundaryReportsDiskPublishable) {
    std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kGrain},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 8,
         .sink_tokens = 2,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = kGrain},
    };
    for (const bool disable : {false, true}) {
        DiskTierCache cache(specs, 16);
        const Prompt prompt(1, 103);
        const auto keys = cache.OnHostOnly(prompt);
        ASSERT_EQ(keys.size(), 2u);
        CopyToDisk(cache, keys);
        cache.EvictFromHost(std::span{keys}.subspan(1));
        ExpectDiskBoundaryWithdrawal(cache, prompt, [&] {
            if (disable) {
                cache.disks.Disable();
            } else {
                StorageLease read = cache.disks.StartRead(prompt.Prefix());
                ASSERT_TRUE(read);
                const auto commands = cache.disks.TakeCommands();
                ASSERT_EQ(commands.size(), 1u);
                ASSERT_EQ(commands[0].group_ids, (std::vector<std::uint32_t>{1}));
                cache.disks.Complete(
                    cache::DiskDone{.op_id = read.OperationId(), .success = false, .failed_rows = {0}});
                EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[0]));
            }
        });
        EXPECT_TRUE(cache.OnHost(keys[0]));
        EXPECT_EQ(cache.HostHitTokens(prompt), 0);
    }
}

TEST(DiskTierTest, LosingOneOfMultipleStateGroupsWithdrawsDiskBoundary) {
    auto specs = FullAndState();
    specs.push_back(specs.back());
    for (bool disk_history : {false, true}) {
        DiskTierCache cache(specs, 16);
        const Prompt prompt(1, 109);
        const auto keys = cache.OnHostOnly(prompt);
        ASSERT_EQ(keys.size(), 3u);
        CopyToDisk(cache, keys);
        if (disk_history) cache.EvictFromHost(std::span{keys}.first(1));
        cache.EvictFromHost(std::span{keys}.subspan(1, 1));  // State siblings leave Host together.
        ExpectDiskBoundaryWithdrawal(cache, prompt,
                                     [&] { EXPECT_TRUE(cache.coordinator.Disk().DropUnreadableEntry(keys[1])); });
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[0]));
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[2]));
        EXPECT_EQ(cache.HostHitTokens(prompt), 0);
    }
}

TEST(DiskTierTest, SwaPartialHostEvictionAtMultiBlockBoundaryReportsDiskPublishable) {
    // Models DFLASH where one prefix boundary spans multiple non-replayable SWA
    // blocks (`prefix_granularity = kGrain = 4`, `block_granularity = 2` -> 2
    // SWA blocks per boundary). Evicting just ONE of those SWA blocks from Host
    // while leaving the sibling SWA block and Full History on Host must still
    // downgrade the boundary from Host to Disk publishable and notify the
    // mutation sink.
    std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kGrain},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 8,
         .sink_tokens = 2,
         .cache_blocks_per_lcm_block = 2,
         .block_granularity = 2},
    };
    DiskConfig limits = Limits();
    limits.max_host_blocks = 64 * 2;
    limits.max_write_host_blocks = 64 * 2;
    DiskTierCache cache(specs, 24, limits);
    const Prompt prompt(3, 107);
    const std::vector<CacheKey> keys = cache.OnHostOnly(prompt);
    cache.disks.Complete(cache::DiskDone{.op_id = cache.Clean(keys).op_id, .success = true});

    const ContentHash tip_hash{prompt.hashes.back()};
    // Before eviction, all SWA blocks at the tip are in Host RAM -> Host publishable.
    const auto before =
        cache.coordinator.GetBoundaryEventStatus(CacheKey{.content_hash = tip_hash}, 0, /*disk_enabled=*/true);
    EXPECT_FALSE(before.device_publishable);
    EXPECT_TRUE(before.host_publishable);
    EXPECT_TRUE(before.disk_publishable);

    std::vector<CacheKey> tip_swa_keys;
    for (const CacheKey& key : keys) {
        if (key.group_id == 1 && key.content_hash == tip_hash) {
            tip_swa_keys.push_back(key);
        }
    }
    ASSERT_EQ(tip_swa_keys.size(), 2u);

    bool notified_tip = false;
    cache.coordinator.SetCacheMutationSink([&](const CacheKey& key, CacheMutation mutation) {
        if (mutation == CacheMutation::kLowerTierResidency && key.content_hash == tip_hash) {
            notified_tip = true;
        }
    });

    // Evict only ONE of the two required SWA blocks at the tip boundary from Host.
    cache.EvictFromHost(std::vector<CacheKey>{tip_swa_keys.front()});

    EXPECT_TRUE(notified_tip);
    const auto after =
        cache.coordinator.GetBoundaryEventStatus(CacheKey{.content_hash = tip_hash}, 0, /*disk_enabled=*/true);
    EXPECT_FALSE(after.device_publishable);
    EXPECT_FALSE(after.host_publishable);
    EXPECT_TRUE(after.disk_publishable);
}

TEST(DiskTierTest, SwaDiskOnlyBoundaryWithStateChecksDescendantWindow) {
    // A descendant RAM checkpoint cannot extend a RAM route through a
    // required SWA window that still needs Disk.
    std::vector<CacheGroupSpec> specs = FullAndState();
    specs.push_back({.attn_kind = AttnKind::kSlidingWindow,
                     .sliding_window = 8,
                     .sink_tokens = 2,
                     .cache_blocks_per_lcm_block = 1,
                     .block_granularity = kGrain});
    DiskTierCache cache(specs, 24);
    const Prompt prompt(3, 105);
    const std::vector<CacheKey> keys = cache.OnHostOnly(prompt);
    cache.disks.Complete(cache::DiskDone{.op_id = cache.Clean(keys).op_id, .success = true});

    // Evict SWA (group 2) at the middle boundary (page 1) and tip (page 2) from Host.
    std::vector<CacheKey> swa_keys;
    for (const CacheKey& key : keys) {
        if (key.group_id == 2 &&
            (key.content_hash == ContentHash{prompt.hashes[1]} || key.content_hash == ContentHash{prompt.hashes[2]})) {
            swa_keys.push_back(key);
        }
    }
    ASSERT_EQ(swa_keys.size(), 2u);
    cache.EvictFromHost(swa_keys);

    // At the tip (page 2), no deeper child holds a RAM checkpoint -> Disk publishable.
    const auto tip_status = cache.coordinator.GetBoundaryEventStatus(
        CacheKey{.content_hash = ContentHash{prompt.hashes[2]}}, 0, /*disk_enabled=*/true);
    EXPECT_FALSE(tip_status.device_publishable);
    EXPECT_FALSE(tip_status.host_publishable);
    EXPECT_TRUE(tip_status.disk_publishable);

    // The middle boundary is a structural ancestor of the Disk route.
    const auto mid_status = cache.coordinator.GetBoundaryEventStatus(
        CacheKey{.content_hash = ContentHash{prompt.hashes[1]}}, 0, /*disk_enabled=*/true);
    EXPECT_FALSE(mid_status.device_publishable);
    EXPECT_FALSE(mid_status.host_publishable);
    EXPECT_TRUE(mid_status.disk_publishable);
}

DiskConfig GdsDiskLimits() {
    auto limits = Limits();
    limits.max_host_blocks = 64;
    limits.max_write_host_blocks = 64;
    return limits;
}

void ConfigureDiskGds(DiskTierCache& cache) {
    cache.coordinator.ConfigureEviction(
        PrefixCacheEvictionConfig::Gds(PrefillCost{1, 0}, std::vector<double>(cache.coordinator.NumGroups(), 0.01)));
}

TEST(DiskTierTest, IncrementalBoundaryRoutesAgreeWithRebuild) {
    auto specs = FullAndState();
    specs.push_back({.attn_kind = AttnKind::kSlidingWindow,
                     .sliding_window = 6,
                     .sink_tokens = 2,
                     .cache_blocks_per_lcm_block = 2,
                     .block_granularity = 2});
    DiskTierCache cache(specs, 32);
    auto& coordinator = cache.coordinator;
    auto& tree = CacheCoordinatorTestAccess::Store(coordinator).Boundaries();
    coordinator.RefreshBoundaryRoutes(true);

    Prompt prompt(6, 7);
    prompt.tokens.resize(23);
    prompt.hashes.resize(5);
    const TailPublication tail{
        .tail_tokens = 3, .hash = HashPrefixPage(std::span{prompt.tokens}.last(3), ContentHash{prompt.hashes.back()})};
    std::vector<CacheKey> keys;
    for (const auto& hash : prompt.hashes) keys.push_back({.group_id = 0, .content_hash = ContentHash{hash}});
    keys.push_back({.group_id = 0, .content_hash = tail.hash});
    keys.push_back({.group_id = 1, .content_hash = tail.hash});
    keys.push_back({.group_id = 2, .content_hash = ContentHash{prompt.hashes.front()}});
    keys.push_back({.group_id = 2, .content_hash = ContentHash{prompt.hashes.back()}, .page_offset = 1});
    keys.push_back({.group_id = 2, .content_hash = tail.hash});
    keys.push_back({.group_id = 2, .content_hash = tail.hash, .page_offset = 1});
    for (const auto& key : keys) {
        auto block = coordinator.Host().AcquireHostBlock(key.group_id, 0);
        ASSERT_TRUE(block);
        coordinator.Host().CacheHostBlock(block, key, std::nullopt);
    }
    const auto snapshot = [&] {
        std::vector<std::array<std::size_t, 10>> routes;
        const auto capture = [&](const CacheKey& key, std::int32_t tail_tokens) {
            const auto* node = tree.Find(key.content_hash);
            EXPECT_NE(node, nullptr);
            if (!node) return;
            const auto& route = node->routes;
            const auto status = coordinator.BoundaryEventStatusFor(key, tail_tokens);
            routes.push_back({route.ram_route, route.disk_route, route.endpoint_ram, route.endpoint_disk,
                              status.device_publishable, status.host_publishable, status.disk_publishable,
                              status.retains_descriptor, route.ram_children, route.disk_children});
        };
        for (const auto& key : std::span{keys}.first(prompt.hashes.size())) capture(key, 0);
        capture(keys[prompt.hashes.size()], tail.tail_tokens);
        return routes;
    };
    const auto compare = [&] {
        coordinator.RefreshBoundaryRoutes(true);
        const auto incremental = snapshot();
        coordinator.RefreshBoundaryRoutes(false);
        coordinator.RefreshBoundaryRoutes(true);
        EXPECT_EQ(incremental, snapshot());
    };
    // Host entries can register before the publication links the roots.
    const auto* tip = tree.Find(tail.hash);
    ASSERT_NE(tip, nullptr);
    EXPECT_EQ(tip->parent, nullptr);
    compare();
    EXPECT_FALSE(tip->routes.endpoint_ram);
    auto publication = tree.LinkPublication(
        CompletedPages{.tokens = prompt.tokens, .prefix_hashes = prompt.hashes, .tail = tail, .publish_state = true});
    compare();
    EXPECT_EQ(tip->parent, tree.Find(ContentHash{prompt.hashes.back()}));
    EXPECT_TRUE(tip->routes.endpoint_ram);

    std::vector<BlockTable> tables(specs.size());
    ASSERT_TRUE(AdmitForTest(coordinator, tables, 23));
    coordinator.CacheCompletedBlocks(
        tables,
        {.completed_pages =
             CompletedPages{
                 .tokens = prompt.tokens, .prefix_hashes = prompt.hashes, .tail = tail, .publish_state = true},
         .num_computed_tokens = 23},
        CacheCoordinatorTestAccess::NextAccessEpoch(coordinator));
    coordinator.Free(tables);
    compare();
    EXPECT_TRUE(coordinator.BoundaryEventStatusFor(keys[5], 3).device_publishable);

    CopyToDisk(cache, keys);
    ASSERT_TRUE(coordinator.ClearDeviceCache());
    // Lose the RAM route by removing only the State checkpoint.
    cache.EvictFromHost(std::span{keys}.subspan(6, 1));
    compare();
    EXPECT_FALSE(tip->routes.endpoint_ram);
    EXPECT_TRUE(tip->routes.endpoint_disk);
    EXPECT_TRUE(coordinator.BoundaryEventStatusFor(keys[5], 3).disk_publishable);

    // Remove a Full-history page on both lower tiers, leaving the endpoints indexed.
    cache.EvictFromHost(std::span{keys}.subspan(2, 1));
    ASSERT_TRUE(coordinator.Disk().DropUnreadableEntry(keys[2]));
    compare();
    EXPECT_FALSE(tip->routes.endpoint_disk);
}

TEST(DiskTierTest, MovingARoutedRootUpdatesItsNewParent) {
    DiskTierCache cache(FullAndState(), 16);
    const Prompt child(1, 8);
    const auto child_keys = cache.OnHostOnly(child);
    auto& coordinator = cache.coordinator;
    coordinator.RefreshBoundaryRoutes(true);
    auto& tree = CacheCoordinatorTestAccess::Store(coordinator).Boundaries();
    auto* child_node = tree.Find(child_keys.front().content_hash);
    ASSERT_NE(child_node, nullptr);
    ASSERT_TRUE(child_node->routes.ram_route);

    Prompt parent(1, 9);
    const CacheKey parent_key{.group_id = 0, .content_hash = ContentHash{parent.hashes.front()}};
    auto block = coordinator.Host().AcquireHostBlock(0, 0);
    ASSERT_TRUE(block);
    coordinator.Host().CacheHostBlock(block, parent_key, std::nullopt);
    auto hold = tree.LinkPublication(CompletedPages{.tokens = parent.tokens, .prefix_hashes = parent.hashes});
    coordinator.RefreshBoundaryRoutes(true);
    const auto* parent_node = tree.Find(parent_key.content_hash);
    ASSERT_NE(parent_node, nullptr);
    EXPECT_FALSE(parent_node->routes.ram_route);

    // Link an existing routed root below a parent whose own State is absent.
    parent.tokens.insert(parent.tokens.end(), child.tokens.begin(), child.tokens.end());
    parent.hashes.push_back(child.hashes.front());
    auto linked = tree.LinkPublication(
        CompletedPages{.tokens = parent.tokens, .prefix_hashes = parent.hashes, .first_new_prefix_page = 1});
    coordinator.RefreshBoundaryRoutes(true);
    EXPECT_EQ(child_node->parent, parent_node);
    EXPECT_TRUE(child_node->routes.ram_route);
    EXPECT_TRUE(parent_node->routes.ram_route);
    EXPECT_EQ(parent_node->routes.ram_children, 1u);
    EXPECT_FALSE(parent_node->routes.endpoint_ram);
    coordinator.RefreshBoundaryRoutes(false);
    coordinator.RefreshBoundaryRoutes(true);
    EXPECT_TRUE(parent_node->routes.ram_route);
    EXPECT_EQ(parent_node->routes.ram_children, 1u);
}

TEST(DiskTierTest, BoundaryRoutesAndKvEventsScaleWithNewDecodePages) {
    constexpr std::int32_t kPages = 2048;
    constexpr std::int32_t kPageTokens = 64;
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
    const std::vector<std::int32_t> packing{1};
    BlockPool device(kPages + 1, packing), host(2, packing), disk(2, packing);
    auto coordinator = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host, &disk,
                                       /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                       /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
    auto& tree = CacheCoordinatorTestAccess::Store(coordinator).Boundaries();
    std::vector<std::int32_t> tokens(kPages * kPageTokens, 7);
    std::vector<std::span<const std::int32_t>> pages;
    for (std::int32_t i = 0; i < kPages; ++i) pages.push_back(std::span{tokens}.subspan(i * kPageTokens, kPageTokens));
    const auto hashes = ComputePrefixHashes(pages, "");
    coordinator.RefreshBoundaryRoutes(true);
    KvEventPrefixView view;
    std::optional<std::uint64_t> parent_hash;
    auto elapsed = std::chrono::steady_clock::duration::zero();
    std::size_t total_route_visits = 0;
    std::size_t total_ancestor_steps = 0;
    std::size_t total_kv_visits = 0;
    for (std::int32_t i = 0; i < kPages; ++i) {
        auto publication = tree.LinkPublication(CompletedPages{.tokens = std::span{tokens}.first((i + 1) * kPageTokens),
                                                               .prefix_hashes = std::span{hashes}.first(i + 1),
                                                               .first_new_prefix_page = i});
        const CacheKey key{.group_id = 0, .content_hash = ContentHash{hashes[i]}};
        const std::array<std::int32_t, 1> bucket{0};
        auto blocks = device.AcquireBlocksInBuckets(0, bucket);
        ASSERT_EQ(blocks.size(), 1u);
        coordinator.CacheDeviceBlock(blocks.front(), key, i, CacheBoundaryKind::kChunk,
                                     CacheCoordinatorTestAccess::NextAccessEpoch(coordinator));
        const auto hash = HashKvBlock(pages[i], parent_hash);
        auto descriptor =
            std::make_shared<const KvEventDescriptor>(KvEventDescriptor{.block_hash = hash,
                                                                        .parent_block_hash = parent_hash,
                                                                        .token_ids = {pages[i].begin(), pages[i].end()},
                                                                        .block_size = kPageTokens});

        CacheCoordinatorTestAccess::BoundaryRouteRefreshStats route_stats;
        KvEventPrefixViewTestAccess::ApplyStats kv_stats;
        const auto start = std::chrono::steady_clock::now();
        const auto changed =
            CacheCoordinatorTestAccess::RefreshBoundaryRoutesWithStats(coordinator, /*disk_enabled=*/true, route_stats);
        const auto status = coordinator.BoundaryEventStatusFor(key, 0);
        const KvEventMutation mutation{
            .block_hash = hash,
            .stored = std::move(descriptor),
            .resident = {status.device_publishable, status.host_publishable, status.disk_publishable}};
        const auto batch =
            KvEventPrefixViewTestAccess::ApplyMutationsWithStats(view, std::span{&mutation, 1}, kv_stats);
        elapsed += std::chrono::steady_clock::now() - start;
        ASSERT_EQ(changed.size(), 1u);
        ASSERT_EQ(changed.front(), key.content_hash);
        ASSERT_TRUE(status.device_publishable);
        ASSERT_EQ(batch.Size(), 1u);
        // Appending one decode page must visit only the new boundary and check
        // at most its immediate parent (O(1) per page, never O(depth)).
        ASSERT_LE(route_stats.visited_nodes, 2u);
        ASSERT_LE(route_stats.ancestor_steps, 1u);
        ASSERT_EQ(kv_stats.visited_nodes, 1u);
        total_route_visits += route_stats.visited_nodes;
        total_ancestor_steps += route_stats.ancestor_steps;
        total_kv_visits += kv_stats.visited_nodes;
        parent_hash = hash;
    }
    EXPECT_LE(total_route_visits, static_cast<std::size_t>(2 * kPages));
    EXPECT_LE(total_ancestor_steps, static_cast<std::size_t>(kPages));
    EXPECT_EQ(total_kv_visits, static_cast<std::size_t>(kPages));
    const auto elapsed_ms = std::chrono::duration<double, std::milli>(elapsed).count();
    RecordProperty("incremental_route_and_kv_event_ms", std::to_string(elapsed_ms));
}

TEST(DiskTierTest, BatchPrefillBoundaryRoutesScaleLinearlyWithPublishedPages) {
    constexpr std::int32_t kPageTokens = 64;
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
    const std::vector<std::int32_t> packing{1};
    for (const std::int32_t pages_count : {512, 2048}) {
        SCOPED_TRACE(pages_count);
        constexpr std::int32_t kExtension = 256;
        const std::int32_t total_pages = pages_count + kExtension;
        BlockPool device(total_pages + 1, packing), host(2, packing), disk(2, packing);
        auto coordinator = MakeCoordinator(specs, kPageTokens, device, /*enable_l3_storage=*/false, &host, &disk,
                                           /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                           /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
        auto& tree = CacheCoordinatorTestAccess::Store(coordinator).Boundaries();
        std::vector<std::int32_t> tokens(total_pages * kPageTokens, 11);
        std::vector<std::span<const std::int32_t>> pages;
        pages.reserve(total_pages);
        for (std::int32_t i = 0; i < total_pages; ++i) {
            pages.push_back(std::span{tokens}.subspan(i * kPageTokens, kPageTokens));
        }
        const auto hashes = ComputePrefixHashes(pages, "");
        coordinator.RefreshBoundaryRoutes(/*disk_enabled=*/true);

        // Publish the whole prefill batch before refreshing routes once.
        {
            auto publication =
                tree.LinkPublication(CompletedPages{.tokens = std::span{tokens}.first(pages_count * kPageTokens),
                                                    .prefix_hashes = std::span{hashes}.first(pages_count)});
            const std::array<std::int32_t, 1> bucket{0};
            for (std::int32_t i = 0; i < pages_count; ++i) {
                auto blocks = device.AcquireBlocksInBuckets(0, bucket);
                ASSERT_EQ(blocks.size(), 1u);
                coordinator.CacheDeviceBlock(
                    blocks.front(), CacheKey{.group_id = 0, .content_hash = ContentHash{hashes[i]}}, i,
                    CacheBoundaryKind::kChunk, CacheCoordinatorTestAccess::NextAccessEpoch(coordinator));
            }
        }
        CacheCoordinatorTestAccess::BoundaryRouteRefreshStats batch_stats;
        const auto batch_changed =
            CacheCoordinatorTestAccess::RefreshBoundaryRoutesWithStats(coordinator, /*disk_enabled=*/true, batch_stats);
        EXPECT_EQ(batch_changed.size(), static_cast<std::size_t>(pages_count));
        EXPECT_EQ(batch_stats.visited_nodes, static_cast<std::size_t>(pages_count));
        // Deduplicating while climbing uninitialized ancestors keeps work O(N)
        // instead of O(N^2) (at most N - 1 steps for an N-page chain).
        EXPECT_LT(batch_stats.ancestor_steps, static_cast<std::size_t>(pages_count));

        // Extending the already-initialized chain in a second batch must also
        // stay linear in the newly published suffix.
        {
            auto publication = tree.LinkPublication(
                CompletedPages{.tokens = tokens, .prefix_hashes = hashes, .first_new_prefix_page = pages_count});
            const std::array<std::int32_t, 1> bucket{0};
            for (std::int32_t i = pages_count; i < total_pages; ++i) {
                auto blocks = device.AcquireBlocksInBuckets(0, bucket);
                ASSERT_EQ(blocks.size(), 1u);
                coordinator.CacheDeviceBlock(
                    blocks.front(), CacheKey{.group_id = 0, .content_hash = ContentHash{hashes[i]}}, i,
                    CacheBoundaryKind::kChunk, CacheCoordinatorTestAccess::NextAccessEpoch(coordinator));
            }
        }
        CacheCoordinatorTestAccess::BoundaryRouteRefreshStats ext_stats;
        const auto ext_changed =
            CacheCoordinatorTestAccess::RefreshBoundaryRoutesWithStats(coordinator, /*disk_enabled=*/true, ext_stats);
        EXPECT_EQ(ext_changed.size(), static_cast<std::size_t>(kExtension));
        EXPECT_EQ(ext_stats.visited_nodes, static_cast<std::size_t>(kExtension + 1));
        EXPECT_LE(ext_stats.ancestor_steps, static_cast<std::size_t>(kExtension));
    }
}

using BoundaryRouteSnapshot = std::vector<std::pair<ContentHash, std::array<std::size_t, 12>>>;

BoundaryRouteSnapshot CaptureForestRoutes(const CacheCoordinator& coordinator) {
    BoundaryRouteSnapshot out;
    const auto& tree = coordinator.Store().Boundaries();
    std::vector<const BoundaryTree::Node*> stack;
    for (const auto* root = tree.FirstRoot(); root; root = root->next_sibling) stack.push_back(root);
    while (!stack.empty()) {
        const auto* node = stack.back();
        stack.pop_back();
        const auto& r = node->routes;
        const auto s = coordinator.BoundaryEventStatusFor(CacheKey{.content_hash = node->hash}, node->tail_tokens);
        out.emplace_back(node->hash,
                         std::array<std::size_t, 12>{r.ram_route, r.disk_route, r.endpoint_ram, r.endpoint_disk,
                                                     r.full_chain, r.history_on_host_or_disk, r.ram_children,
                                                     r.disk_children, s.device_publishable, s.host_publishable,
                                                     s.disk_publishable, s.retains_descriptor});
        for (const auto* child = node->first_child; child; child = child->next_sibling) stack.push_back(child);
    }
    return out;
}

std::vector<CacheGroupSpec> BoundaryRouteSpecs(bool hybrid, std::int32_t grain, std::int32_t full_blocks,
                                               std::int32_t swa_window, std::int32_t sink) {
    std::vector<CacheGroupSpec> specs{{.attn_kind = AttnKind::kFull,
                                       .cache_blocks_per_lcm_block = full_blocks,
                                       .block_granularity = grain / full_blocks}};
    if (hybrid) {
        specs.push_back({.attn_kind = AttnKind::kSlidingWindow,
                         .sliding_window = swa_window,
                         .sink_tokens = sink,
                         .cache_blocks_per_lcm_block = 2,
                         .block_granularity = grain / 2});
        specs.push_back({.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0});
    }
    return specs;
}

struct BoundaryRouteEnv {
    std::vector<CacheGroupSpec> specs;
    BlockPool device;
    BlockPool host;
    BlockPool disk;
    CacheCoordinator coordinator;

    BoundaryRouteEnv(std::vector<CacheGroupSpec> group_specs, std::int32_t grain, std::int32_t dev_pages,
                     std::int32_t host_disk_pages)
        : specs(std::move(group_specs)),
          device(dev_pages, Packing(specs)),
          host(host_disk_pages, Packing(specs)),
          disk(host_disk_pages, Packing(specs)),
          coordinator(MakeCoordinator(specs, grain, device, /*enable_l3_storage=*/false, &host, &disk,
                                      /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                      /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0)) {}

    CacheStore& Store() { return CacheCoordinatorTestAccess::Store(coordinator); }
    BoundaryTree& Tree() { return Store().Boundaries(); }

    void CacheDevice(const CacheKey& key, std::int32_t block_idx, CacheBoundaryKind kind) {
        const std::array<std::int32_t, 1> bucket{0};
        auto blks = device.AcquireBlocksInBuckets(key.group_id, bucket);
        ASSERT_EQ(blks.size(), 1u);
        coordinator.CacheDeviceBlock(blks.front(), key, block_idx, kind,
                                     CacheCoordinatorTestAccess::NextAccessEpoch(coordinator));
    }
    void CacheHost(const CacheKey& key) {
        auto blk = coordinator.Host().AcquireHostBlock(key.group_id, 0);
        ASSERT_TRUE(blk);
        coordinator.Host().CacheHostBlock(blk, key, std::nullopt);
    }
    void CacheDisk(const CacheKey& key) {
        const std::array group{key.group_id};
        const std::array<std::int32_t, 1> bucket{0};
        auto batch = coordinator.Disk().AcquireDiskBlocks(group, bucket);
        ASSERT_EQ(batch.allocated, 1u);
        coordinator.Disk().CacheDiskBlock(batch.blocks[0], key, PrefixCacheIndex::CachedBlockMetadata{});
    }
    void CacheBoundaryHost(const std::string& hash) {
        Store().ForEachBoundaryKey(CacheKey{.content_hash = ContentHash{hash}}, /*tail_tokens=*/0,
                                   [&](std::size_t, const CacheKey& key) { CacheHost(key); });
    }
    void CacheBoundaryDisk(const std::string& hash) {
        Store().ForEachBoundaryKey(CacheKey{.content_hash = ContentHash{hash}}, /*tail_tokens=*/0,
                                   [&](std::size_t, const CacheKey& key) { CacheDisk(key); });
    }
    auto RefreshWithStats(CacheCoordinatorTestAccess::BoundaryRouteRefreshStats& stats) {
        return CacheCoordinatorTestAccess::RefreshBoundaryRoutesWithStats(coordinator, /*disk_enabled=*/true, stats);
    }
    void ExpectMatchesRebuild() {
        const auto incremental = CaptureForestRoutes(coordinator);
        coordinator.RefreshBoundaryRoutes(/*disk_enabled=*/false);
        coordinator.RefreshBoundaryRoutes(/*disk_enabled=*/true);
        EXPECT_EQ(incremental, CaptureForestRoutes(coordinator));
    }
};

TEST(DiskTierTest, BatchedHostToDiskCleaningPrunesUnchangedDescendantChain) {
    constexpr std::int32_t kPages = 2048;
    constexpr std::int32_t kBatchPages = 64;
    constexpr std::int32_t kPageTokens = 64;
    for (const bool hybrid : {false, true}) {
        SCOPED_TRACE(hybrid);
        BoundaryRouteEnv env(BoundaryRouteSpecs(hybrid, kPageTokens, 1, 3 * kPageTokens, kPageTokens), kPageTokens, 8,
                             kPages * 4 + 8);
        std::vector<std::int32_t> tokens(kPages * kPageTokens);
        std::iota(tokens.begin(), tokens.end(), 17);
        std::vector<std::span<const std::int32_t>> page_spans;
        page_spans.reserve(kPages);
        for (std::int32_t i = 0; i < kPages; ++i)
            page_spans.push_back(std::span{tokens}.subspan(i * kPageTokens, kPageTokens));
        const auto hashes = ComputePrefixHashes(page_spans, "");
        {
            auto pub = env.Tree().LinkPublication(CompletedPages{.tokens = tokens, .prefix_hashes = hashes});
            for (const auto& h : hashes) env.CacheBoundaryHost(h);
        }
        env.coordinator.RefreshBoundaryRoutes(/*disk_enabled=*/true);

        // Clean 2,048 Host-resident pages to Disk in 32 parent-first 64-page batches.
        // Because Host already satisfies CoversTier(..., kDisk), each batch must prune
        // untouched descendants and visit O(batch_size) nodes instead of O(remaining_chain).
        for (std::int32_t start = 0; start < kPages; start += kBatchPages) {
            for (std::int32_t page = start; page < start + kBatchPages; ++page) env.CacheBoundaryDisk(hashes[page]);
            CacheCoordinatorTestAccess::BoundaryRouteRefreshStats stats;
            const auto changed = env.RefreshWithStats(stats);
            EXPECT_EQ(stats.visited_nodes, static_cast<std::size_t>(kBatchPages)) << "batch start=" << start;
            EXPECT_EQ(stats.ancestor_steps, 0u) << "batch start=" << start;
            EXPECT_EQ(stats.examined_child_links, 0u) << "batch start=" << start;
            EXPECT_EQ(changed.size(), static_cast<std::size_t>(kBatchPages)) << "batch start=" << start;
        }
        env.ExpectMatchesRebuild();
        for (int idle = 0; idle < 2; ++idle) {
            CacheCoordinatorTestAccess::BoundaryRouteRefreshStats idle_stats;
            EXPECT_TRUE(env.RefreshWithStats(idle_stats).empty());
            EXPECT_EQ(idle_stats.visited_nodes, 0u);
            EXPECT_EQ(idle_stats.ancestor_steps, 0u);
        }
    }
}

TEST(DiskTierTest, HighFanoutSharedPrefixPrunesUntouchedLeafBranches) {
    constexpr std::int32_t kSharedPages = 4;
    constexpr std::int32_t kBranches = 1024;
    for (const bool hybrid : {false, true}) {
        SCOPED_TRACE(hybrid);
        BoundaryRouteEnv env(BoundaryRouteSpecs(hybrid, kGrain, 2, 2 * kGrain, kGrain / 2), kGrain, 64,
                             (kSharedPages + kBranches) * 4 + 32);
        Prompt shared(kSharedPages, 1);
        {
            auto pub =
                env.Tree().LinkPublication(CompletedPages{.tokens = shared.tokens, .prefix_hashes = shared.hashes});
            for (const auto& h : shared.hashes) env.CacheBoundaryHost(h);
        }
        for (std::int32_t b = 0; b < kBranches; ++b) {
            auto tokens = shared.tokens;
            for (std::int32_t t = 0; t < kGrain; ++t) tokens.push_back(100000 + b * kGrain + t);
            auto hashes = shared.hashes;
            hashes.push_back(
                HashPrefixPage(std::span{tokens}.last(kGrain), ContentHash{shared.hashes.back()}).ToString());
            auto pub = env.Tree().LinkPublication(
                CompletedPages{.tokens = tokens, .prefix_hashes = hashes, .first_new_prefix_page = kSharedPages});
            env.CacheBoundaryHost(hashes.back());
        }
        env.coordinator.RefreshBoundaryRoutes(/*disk_enabled=*/true);

        // 1. Host -> Disk cleaning of the 4 shared root pages visits only those 4 pages, pruning all 1,024 leaves
        //    without walking their immediate child links.
        for (const auto& h : shared.hashes) env.CacheBoundaryDisk(h);
        {
            CacheCoordinatorTestAccess::BoundaryRouteRefreshStats stats;
            const auto changed = env.RefreshWithStats(stats);
            EXPECT_EQ(stats.visited_nodes, static_cast<std::size_t>(kSharedPages));
            EXPECT_EQ(stats.examined_child_links, 0u);
            EXPECT_EQ(changed.size(), static_cast<std::size_t>(kSharedPages));
            env.ExpectMatchesRebuild();
        }

        // 2. Device load & eviction at shared page 1 while page 0 is Host-only: page 2 absorbs last_missing[kDevice]
        //    and SWA's 2-page lookback stops before page 5 leaves, so none of the 1,024 leaf branches are visited.
        for (const std::uint32_t group : (hybrid ? std::vector<std::uint32_t>{0, 1} : std::vector<std::uint32_t>{0})) {
            for (std::int32_t off = 0; off < 2; ++off) {
                env.CacheDevice(
                    CacheKey{.group_id = group, .content_hash = ContentHash{shared.hashes[1]}, .page_offset = off},
                    2 + off, CacheBoundaryKind::kChunk);
            }
        }
        for (const bool clear : {false, true}) {
            if (clear) {
                ASSERT_TRUE(env.coordinator.ClearDeviceCache());
            }
            CacheCoordinatorTestAccess::BoundaryRouteRefreshStats stats;
            env.RefreshWithStats(stats);
            EXPECT_LE(stats.visited_nodes, 3u);
            EXPECT_LE(stats.examined_child_links, 3u);
            env.ExpectMatchesRebuild();
        }

        // 3. Partial Device load on shared page 3: Full-only prunes immediately (1 node, 0 child links), while hybrid
        //    SWA refreshes the 1,024 leaves whose sliding window overlaps page 3.
        env.CacheDevice(
            CacheKey{.group_id = hybrid ? 1u : 0u, .content_hash = ContentHash{shared.hashes[3]}, .page_offset = 0}, 6,
            CacheBoundaryKind::kChunk);
        CacheCoordinatorTestAccess::BoundaryRouteRefreshStats stats;
        env.RefreshWithStats(stats);
        EXPECT_EQ(stats.visited_nodes, hybrid ? static_cast<std::size_t>(1 + kBranches) : 1u);
        EXPECT_EQ(stats.examined_child_links, hybrid ? static_cast<std::size_t>(kBranches) : 0u);
        env.ExpectMatchesRebuild();
    }
}

TEST(DiskTierTest, RandomHybridTreeMutationsMatchFullBoundaryRouteRebuild) {
    BoundaryRouteEnv env(BoundaryRouteSpecs(/*hybrid=*/true, kGrain, 2, 10, 2), kGrain, 256, 256);
    auto& store = env.Store();
    env.coordinator.RefreshBoundaryRoutes(/*disk_enabled=*/true);

    std::vector<BoundaryTree::Hold> anchors;
    std::vector<CacheKey> all_keys;
    Prompt trunk(6, 42);
    for (std::int32_t b = 0; b < 6; ++b) {
        const std::int32_t prefix_pages = 1 + (b % 5);
        std::vector<std::int32_t> tokens(trunk.tokens.begin(), trunk.tokens.begin() + prefix_pages * kGrain);
        for (std::int32_t extra = 0; extra < 2 * kGrain; ++extra) tokens.push_back(50000 + b * 100 + extra);
        std::vector<std::span<const std::int32_t>> spans;
        for (std::int32_t p = 0; p < static_cast<std::int32_t>(tokens.size()) / kGrain; ++p) {
            spans.emplace_back(tokens.data() + p * kGrain, kGrain);
        }
        auto hashes = ComputePrefixHashes(spans, "");
        std::optional<TailPublication> tail;
        if (b % 2 == 1) {
            const std::int32_t tail_toks = 1 + (b % (kGrain - 1));
            for (std::int32_t t = 0; t < tail_toks; ++t) tokens.push_back(90000 + b * 10 + t);
            tail =
                TailPublication{.tail_tokens = tail_toks,
                                .hash = HashPrefixPage(std::span{tokens}.last(tail_toks), ContentHash{hashes.back()})};
        }
        anchors.push_back(env.Tree().LinkPublication(
            CompletedPages{.tokens = tokens, .prefix_hashes = hashes, .tail = tail, .publish_state = true}));
        for (const auto& h : hashes) {
            store.ForEachBoundaryKey(CacheKey{.content_hash = ContentHash{h}}, 0,
                                     [&](std::size_t, const CacheKey& key) { all_keys.push_back(key); });
        }
        if (tail) {
            store.ForEachBoundaryKey(CacheKey{.content_hash = tail->hash}, tail->tail_tokens,
                                     [&](std::size_t, const CacheKey& key) { all_keys.push_back(key); });
        }
    }
    std::sort(all_keys.begin(), all_keys.end(), [](const CacheKey& a, const CacheKey& b) {
        return std::forward_as_tuple(a.content_hash.ToString(), a.group_id, a.page_offset) <
               std::forward_as_tuple(b.content_hash.ToString(), b.group_id, b.page_offset);
    });
    all_keys.erase(std::unique(all_keys.begin(), all_keys.end()), all_keys.end());

    std::mt19937 rng(0x5EED2026u);
    for (int round = 0; round < 250; ++round) {
        const int mutations = 1 + static_cast<int>(rng() % 6);
        for (int m = 0; m < mutations; ++m) {
            const auto& key = all_keys[rng() % all_keys.size()];
            const int tier_pick = static_cast<int>(rng() % 3);
            if (tier_pick == 0) {
                if (const auto loc = store.LocationOf(env.device, key.group_id, key)) {
                    (void)env.coordinator.Evictor().EvictCachedBlockAlone(
                        key.group_id, *loc, &CacheEvictor::DeviceEvictionStats::admission, nullptr);
                } else {
                    env.CacheDevice(key, 0, CacheBoundaryKind::kEndpoint);
                }
            } else if (tier_pick == 1) {
                if (const auto loc = store.LocationOf(env.host, key.group_id, key)) {
                    env.coordinator.Evictor().FlushHostEntry(key.group_id, *loc);
                } else {
                    env.CacheHost(key);
                }
            } else {
                if (env.coordinator.Disk().ContainsDiskCachedBlock(key)) {
                    ASSERT_TRUE(env.coordinator.Disk().DropUnreadableEntry(key));
                } else {
                    env.CacheDisk(key);
                }
            }
        }
        SCOPED_TRACE(round);
        env.coordinator.RefreshBoundaryRoutes(/*disk_enabled=*/true);
        env.ExpectMatchesRebuild();
    }
}

std::vector<CacheBlockRef> HoldFreeHost(DiskTierCache& cache) {
    std::vector<CacheBlockRef> held;
    const std::array<std::int32_t, 1> bucket{0};
    for (;;) {
        auto blocks = cache.host.AcquireBlocksInBuckets(0, bucket);
        if (blocks.empty()) return held;
        held.push_back(std::move(blocks.front()));
    }
}

TEST(DiskGdsTest, CleaningGatesTheTipAndPreservesColdAncestorDependencies) {
    for (bool disk_tip : {false, true}) {
        SCOPED_TRACE(disk_tip);
        auto limits = GdsDiskLimits();
        limits.min_clean_tokens = 12;
        limits.require_reuse_for_cleaning = true;
        DiskTierCache cache(FullAndState(), 32, limits);
        ConfigureDiskGds(cache);
        const auto short_keys = cache.OnHostOnly(Prompt(2, 1));
        const auto long_keys = cache.OnHostOnly(Prompt(4, 2));
        cache.disks.StartCleaning();
        EXPECT_TRUE(cache.disks.TakeCommands().empty());
        // Reuse both tips: the short branch stays gated by length. Cold
        // ancestors still belong to the eligible long branch's Disk closure.
        for (const auto& key : {short_keys[1], long_keys[3]}) {
            const std::array tip{key};
            auto& index = cache.coordinator.Store().Groups()[0].Index();
            const auto probe = FullAttnMatcher{}.Probe(index, cache.host, tip, 0, 1, /*extra_hits=*/nullptr);
            const auto reused = index.AcquireMatched(cache.host, tip, 0, probe,
                                                     CacheCoordinatorTestAccess::NextAccessEpoch(cache.coordinator),
                                                     /*session=*/nullptr);
            ASSERT_EQ(reused.blocks.size(), 1u);
        }
        const std::array tip{long_keys[3]};
        if (disk_tip) {
            CopyToDisk(cache, tip);
            cache.EvictFromHost(tip);
        }
        cache.disks.StartCleaning();
        const auto writes = cache.disks.TakeCommands();
        ASSERT_EQ(writes.size(), 1u);
        EXPECT_EQ(writes[0].group_ids.size(), long_keys.size() - (disk_tip ? 1u : 0u));
        cache.disks.Complete(cache::DiskDone{writes[0].op_id, true});
        for (const auto& key : long_keys) EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
        for (const auto& key : short_keys) EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
    }
}

TEST(DiskGdsTest, CleaningLeavesReadCreditsAndPartialHostCreditsRemainRetryable) {
    auto limits = GdsDiskLimits();
    limits.max_host_blocks = 5;
    limits.max_write_host_blocks = 5;
    limits.max_blocks_per_operation = 8;
    DiskTierCache cache(FullAndState(), 32, limits, /*host_parents=*/12);
    ConfigureDiskGds(cache);
    const Prompt first(3, 1), second(3, 2);
    const auto first_keys = cache.OnHostOnly(first);
    const auto second_keys = cache.OnHostOnly(second);
    CopyToDisk(cache, first_keys);
    CopyToDisk(cache, second_keys);
    cache.EvictFromHost(first_keys);
    cache.EvictFromHost(second_keys);
    const auto first_read = cache.disks.TryStartRead(first.Prefix(), /*local_tokens=*/0);
    ASSERT_TRUE(first_read.lease);
    const auto second_read = cache.disks.TryStartRead(second.Prefix(), /*local_tokens=*/0);
    EXPECT_FALSE(second_read.lease);
    EXPECT_TRUE(second_read.retryable);
    cache.disks.TakeCommands();
    cache.disks.Complete(cache::DiskDone{first_read.lease.OperationId(), true});

    auto write_limits = GdsDiskLimits();
    write_limits.max_blocks_per_operation = 1;
    DiskTierCache writing(FullAndState(), 32, write_limits);
    ConfigureDiskGds(writing);
    writing.OnHostOnly(Prompt(2, 3));
    writing.OnHostOnly(Prompt(2, 4));
    writing.disks.StartCleaning();
    ASSERT_EQ(writing.disks.TakeCommands().size(), 1u);
    writing.disks.StartCleaning();
    EXPECT_TRUE(writing.disks.TakeCommands().empty());
    EXPECT_TRUE(writing.disks.HasReadCredits());
}

TEST(DiskGdsTest, DiskAncestorProtectsHostStateAndReadArrivalDoesNotCountAsReuse) {
    DiskTierCache cache(FullAndState(), 32, GdsDiskLimits());
    ConfigureDiskGds(cache);
    const Prompt a(4, 1), b(1, 2);
    const auto a_keys = cache.OnHostOnly(a);
    const auto b_keys = cache.OnHostOnly(b);
    {
        const auto used = cache.coordinator.ExportListing(
            cache.coordinator.Prober().ListPrefix(cache.coordinator.Prober().ProbePromptPrefix(b.Prefix())));
        ASSERT_GT(used.num_tokens, 0);
    }
    CopyToDisk(cache, std::span{a_keys}.first(1));
    cache.EvictFromHost(std::span{a_keys}.first(1));
    const ContentHash hash{a.hashes.back()};
    auto& store = cache.coordinator.Store();
    const auto route = store.RecoveryDependencies().At(hash);
    EXPECT_FALSE(route.ready);
    EXPECT_TRUE(route.disk_recoverable);
    EXPECT_NEAR(route.disk_read_cost, 0.01, 1e-12);
    EXPECT_EQ(store.GdsStats().broken_units, 0u);
    auto held = HoldFreeHost(cache);
    auto destination = cache.coordinator.Host().AcquireHostBlock(1, 0);
    ASSERT_TRUE(destination);
    EXPECT_TRUE(cache.coordinator.Host().ContainsHostCachedBlock(a_keys.back()));
    EXPECT_FALSE(cache.coordinator.Host().ContainsHostCachedBlock(b_keys.back()));
    EXPECT_GT(store.GdsStats().host_watermark, 0);
    auto before = store.Checkpoints().RecoveryPoints();
    auto read = cache.disks.StartRead(a.Prefix());
    ASSERT_TRUE(read);
    auto commands = cache.disks.TakeCommands();
    ASSERT_EQ(commands.size(), 1u);
    EXPECT_EQ(commands[0].group_ids.size(), 1u);
    cache.disks.Complete(cache::DiskDone{read.OperationId(), true});
    EXPECT_TRUE(store.RecoveryDependencies().At(hash).ready);
    EXPECT_EQ(cache.HostHitTokens(a), 16);
    const auto after = store.Checkpoints().RecoveryPoints();
    ASSERT_EQ(before.size(), after.size());
    EXPECT_DOUBLE_EQ(before.front().stamp, after.front().stamp);
    EXPECT_DOUBLE_EQ(before.front().host_stamp, after.front().host_stamp);
}

TEST(DiskGdsTest, RejectedHostSegmentRestoresCoverageBeforeLaterSingleRows) {
    DiskTierCache cache(FullAndState(), 32, GdsDiskLimits());
    ConfigureDiskGds(cache);
    const Prompt prompt(1, 1);
    const auto keys = cache.OnHostOnly(prompt);
    ASSERT_EQ(keys.size(), 2u);
    CopyToDisk(cache, std::span{keys}.first(1));
    auto held = HoldFreeHost(cache);
    const std::array<std::uint32_t, 5> groups{1, 1, 1, 1, 1};
    const std::array<std::int32_t, 5> buckets{0, 0, 0, 0, 0};
    const std::array<std::size_t, 4> ends{2, 3, 4, 5};
    const auto& store = cache.coordinator.Store();
    // Only the clean KV page can leave. The two-row segment tries that
    // removal but cannot fit; one following row can use it, and no more can.
    auto selected = PlanTieredHostAllocation(store, groups, buckets, ends, false, false);
    EXPECT_EQ(selected.accepted, (std::vector<bool>{false, false, true, false, false}));
    ASSERT_EQ(selected.plan->host_removals.size(), 1u);
    EXPECT_EQ(selected.plan->host_removals.front().key, keys.front());
    EXPECT_EQ(selected.plan->stats.host_clean_copies_released, 1u);
    EXPECT_EQ(selected.plan->stats.host_copy_rejections, 4u);
    EXPECT_TRUE(selected.plan->losses.empty());
    EXPECT_TRUE(selected.plan->fresh_rejections.empty());
    EXPECT_DOUBLE_EQ(selected.plan->stats.host_watermark, 0);
    for (const auto& key : keys) EXPECT_TRUE(cache.OnHost(key));

    std::pmr::monotonic_buffer_resource arena;
    auto victims = TieredVictims(selected.plan, &arena);
    CacheCoordinatorTestAccess::CommitVictims(cache.coordinator, victims);
    EXPECT_FALSE(cache.OnHost(keys.front()));
    EXPECT_TRUE(cache.OnHost(keys.back()));
    EXPECT_EQ(cache.host.NumEmptyLcmBlocks(), 1);
    EXPECT_TRUE(store.RecoveryDependencies().At(ContentHash{prompt.hashes.back()}).disk_recoverable);
    EXPECT_EQ(store.GdsStats().logical_evictions, 0u);
    EXPECT_DOUBLE_EQ(store.GdsStats().host_watermark, 0);
}

TEST(DiskGdsTest, OptionalRowsReclaimDeviceDuplicatesThenDiskCopiesWithoutLogicalLoss) {
    DiskTierCache cache(FullAndState(), 32, GdsDiskLimits());
    ConfigureDiskGds(cache);
    const Prompt old(1, 1), active(1, 2);
    const auto old_keys = cache.OnHostOnly(old);
    CopyToDisk(cache, std::span{old_keys}.first(1));
    auto tables = cache.OnDevice(active);
    const CacheKey duplicate{.group_id = 1, .content_hash = ContentHash{active.hashes.back()}};
    {
        auto block = cache.host.AcquireBlock(1);
        ASSERT_TRUE(block);
        cache.coordinator.Host().CacheHostBlock(block, duplicate, std::nullopt);
    }
    auto held = HoldFreeHost(cache);
    const std::array<std::uint32_t, 3> groups{1, 1, 1};
    const std::array<std::int32_t, 3> buckets{};
    auto placed = cache.coordinator.Host().AcquireHostCopies(groups, buckets);
    ASSERT_EQ(placed.blocks.size(), groups.size());
    EXPECT_TRUE(placed.blocks[0]);
    EXPECT_TRUE(placed.blocks[1]);
    EXPECT_FALSE(placed.blocks[2]);
    EXPECT_FALSE(cache.OnHost(duplicate));
    EXPECT_FALSE(cache.OnHost(old_keys.front()));
    EXPECT_TRUE(cache.OnHost(old_keys.back()));
    const auto& store = cache.coordinator.Store();
    const auto& route = store.RecoveryDependencies().At(ContentHash{old.hashes.back()});
    EXPECT_TRUE(route.disk_recoverable);
    EXPECT_GT(route.disk_read_cost, 0);
    EXPECT_TRUE(store.RecoveryDependencies().At(duplicate.content_hash).device_ready);
    EXPECT_EQ(store.GdsStats().host_clean_copies_released, 1u);
    EXPECT_EQ(store.GdsStats().host_copy_rejections, 1u);
    EXPECT_EQ(store.GdsStats().logical_evictions, 0u);
    EXPECT_EQ(store.GdsStats().logical_rejections, 0u);
    EXPECT_DOUBLE_EQ(store.GdsStats().host_watermark, 0);
    cache.coordinator.Free(tables);
}

TEST(DiskGdsTest, CleanStatePrecedesDirtyLossUnderBothPolicies) {
    for (bool gds : {false, true}) {
        SCOPED_TRACE(gds);
        DiskTierCache cache(FullAndState(), 32, GdsDiskLimits());
        if (gds) ConfigureDiskGds(cache);
        const auto a = cache.OnHostOnly(Prompt(4, 1));
        const auto b = cache.OnHostOnly(Prompt(1, 2));
        CopyToDisk(cache, std::span{a}.last(1));
        auto held = HoldFreeHost(cache);
        auto block = cache.coordinator.Host().AcquireHostBlock(1, 0);
        ASSERT_TRUE(block);
        EXPECT_FALSE(cache.coordinator.Host().ContainsHostCachedBlock(a.back()));
        EXPECT_TRUE(cache.coordinator.Host().ContainsHostCachedBlock(b.back()));
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(a.back()));
        const auto stats = cache.coordinator.Store().GdsStats();
        EXPECT_DOUBLE_EQ(stats.host_watermark, 0);
        EXPECT_EQ(stats.logical_evictions, 0u);
        EXPECT_EQ(stats.logical_rejections, 0u);
        if (gds) {
            EXPECT_EQ(stats.host_clean_copies_released, 1u);
        }
    }
}

TEST(DiskGdsTest, BlockPlacementReclaimsDeadEntriesBeforeCleanCopies) {
    for (bool whole : {false, true}) {
        for (bool gap : {false, true}) {
            SCOPED_TRACE(::testing::Message() << whole << ":" << gap);
            DiskTierCache cache(FullAndState(), 32, GdsDiskLimits());
            ConfigureDiskGds(cache);
            const auto clean = cache.OnHostOnly(Prompt(1, 1));
            CopyToDisk(cache, clean);
            const auto dead = cache.OnHostOnly(Prompt(2, 2));
            cache.EvictFromHost(gap ? std::span{dead}.first(1) : std::span{dead}.last(1));
            const auto dead_before =
                std::ranges::count_if(dead, [&](const CacheKey& key) { return cache.OnHost(key); });
            auto held = HoldFreeHost(cache);
            const std::array<std::uint32_t, 1> groups{0};
            const std::array<std::int32_t, 1> buckets{0};
            auto placed = whole ? cache.coordinator.Host().AcquireHostLanding(groups, buckets)
                                : cache.coordinator.Host().AcquireHostBlocks(groups, buckets);
            ASSERT_EQ(placed.stats.allocated, 1u);
            for (const auto& key : clean) EXPECT_TRUE(cache.OnHost(key));
            EXPECT_LT(std::ranges::count_if(dead, [&](const CacheKey& key) { return cache.OnHost(key); }), dead_before);
            EXPECT_EQ(cache.coordinator.Store().GdsStats().host_watermark, 0);
        }
    }
}

TEST(DiskGdsTest, BlockPlacementReclaimsDeviceCopiesBeforeCleanCopies) {
    for (bool whole : {false, true}) {
        SCOPED_TRACE(whole);
        DiskTierCache cache(FullAndState(), 32, GdsDiskLimits());
        ConfigureDiskGds(cache);
        const auto clean = cache.OnHostOnly(Prompt(1, 1));
        CopyToDisk(cache, clean);
        const Prompt duplicate_prompt(1, 2);
        const auto duplicate = cache.OnHostOnly(duplicate_prompt);
        auto device_tables = cache.OnDevice(duplicate_prompt);
        auto held = HoldFreeHost(cache);
        const std::array<std::uint32_t, 2> groups{0, 1};
        const std::array<std::int32_t, 2> buckets{0, 0};
        auto placed = whole ? cache.coordinator.Host().AcquireHostLanding(groups, buckets)
                            : cache.coordinator.Host().AcquireHostBlocks(groups, buckets);
        ASSERT_EQ(placed.stats.allocated, 2u);
        for (const auto& key : clean) EXPECT_TRUE(cache.OnHost(key));
        for (const auto& key : duplicate) EXPECT_FALSE(cache.OnHost(key));
        EXPECT_EQ(cache.coordinator.Prober().ProbePromptPrefix(duplicate_prompt.Prefix()).device.num_common_tokens, 4);
        EXPECT_EQ(cache.coordinator.Store().GdsStats().host_watermark, 0);
        cache.coordinator.Free(device_tables);
    }
}

TEST(DiskGdsTest, BlockPlacementKeepsHostDescendantsOfADiskAncestorLive) {
    for (bool gds : {false, true}) {
        SCOPED_TRACE(gds);
        DiskTierCache cache(FullAndState(), 32, GdsDiskLimits());
        if (gds) ConfigureDiskGds(cache);
        const auto clean = cache.OnHostOnly(Prompt(1, 1));
        CopyToDisk(cache, clean);
        const auto disk_backed = cache.OnHostOnly(Prompt(2, 2));
        CopyToDisk(cache, std::span{disk_backed}.first(1));
        cache.EvictFromHost(std::span{disk_backed}.first(1));
        auto held = HoldFreeHost(cache);
        auto block = cache.coordinator.Host().AcquireHostBlock(1, 0);
        ASSERT_TRUE(block);
        for (const auto& key : std::span{disk_backed}.subspan(1)) EXPECT_TRUE(cache.OnHost(key));
        EXPECT_LT(std::ranges::count_if(clean, [&](const CacheKey& key) { return cache.OnHost(key); }), clean.size());
        EXPECT_EQ(cache.coordinator.Store().GdsStats().host_watermark, 0);
    }
}

TEST(DiskGdsTest, AFailedWholeLandingLeavesHostContentAndPolicyUnchanged) {
    for (bool gds : {false, true}) {
        SCOPED_TRACE(gds);
        DiskTierCache cache(FullAndState(), 32, GdsDiskLimits());
        if (gds) ConfigureDiskGds(cache);
        const auto keys = cache.OnHostOnly(Prompt(1, 1));
        auto held = HoldFreeHost(cache);
        const auto before = cache.coordinator.Store().GdsStats();
        const std::array<std::uint32_t, 3> groups{1, 1, 1};
        const std::array<std::int32_t, 3> buckets{0, 0, 0};
        auto landing = cache.coordinator.Host().AcquireHostLanding(groups, buckets);
        EXPECT_EQ(landing.stats.allocated, 0u);
        for (const auto& key : keys) EXPECT_TRUE(cache.coordinator.Host().ContainsHostCachedBlock(key));
        const auto after = cache.coordinator.Store().GdsStats();
        EXPECT_EQ(after.committed_plans, before.committed_plans);
        EXPECT_EQ(after.logical_evictions, before.logical_evictions);
        EXPECT_DOUBLE_EQ(after.host_watermark, before.host_watermark);
    }
}

TEST(DiskGdsTest, DiskRemovalInvalidatesRoutesEvenWhileAnIoOwnerKeepsTheBytes) {
    DiskTierCache cache(FullAndState(), 32, GdsDiskLimits());
    ConfigureDiskGds(cache);
    const Prompt prompt(3, 1);
    const auto keys = cache.OnHostOnly(prompt);
    CopyToDisk(cache, std::span{keys}.first(1));
    cache.EvictFromHost(std::span{keys}.first(1));
    auto source = cache.coordinator.Disk().AcquireDiskCachedBlock(keys[0]);
    const auto free_before = cache.disk.NumEmptyLcmBlocks();
    ASSERT_TRUE(cache.coordinator.Disk().DropUnreadableEntry(keys[0]));
    EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[0]));
    EXPECT_EQ(cache.disk.NumEmptyLcmBlocks(), free_before);
    EXPECT_FALSE(cache.coordinator.Store().RecoveryDependencies().At(ContentHash{prompt.hashes.back()}).Available());
    EXPECT_EQ(cache.coordinator.Store().GdsStats().disk_route_losses, 1u);
    EXPECT_DOUBLE_EQ(cache.coordinator.Store().GdsStats().host_watermark, 0);
    source.reset();
    EXPECT_EQ(cache.disk.NumEmptyLcmBlocks(), free_before + 1);
}

TEST(DiskGdsTest, CleaningUsesCurrentHostScoresInsteadOfAckOrder) {
    auto limits = GdsDiskLimits();
    limits.max_blocks_per_operation = 1;
    DiskTierCache cache(FullAndState(), 32, limits);
    ConfigureDiskGds(cache);
    const auto older = cache.OnHostOnly(Prompt(4, 1));
    const auto cheaper = cache.OnHostOnly(Prompt(1, 2));
    cache.disks.QueueCleaning(older);
    cache.disks.QueueCleaning(cheaper);
    cache.disks.StartCleaning();
    const auto commands = cache.disks.TakeCommands();
    ASSERT_EQ(commands.size(), 1u);
    ASSERT_EQ(commands[0].host_blocks.size(), 1u);
    auto source =
        cache.coordinator.Store().Groups()[cheaper.front().group_id].Index().Find(cache.host, cheaper.front());
    EXPECT_EQ(commands[0].host_blocks[0], cache.coordinator.Allocator(0).ResolveCacheBlockId(*source));
    EXPECT_EQ(commands[0].group_ids[0], 0u) << "history before its State";
    EXPECT_DOUBLE_EQ(cache.coordinator.Store().GdsStats().host_watermark, 0);
    cache.disks.Complete(cache::DiskDone{commands[0].op_id, true});
}

TEST(DiskGdsTest, CleaningUsesTheDirtyIndexWithoutAccumulatingAckNotifications) {
    auto limits = GdsDiskLimits();
    limits.max_queued_cleanings = 1;
    DiskTierCache cache(FullAndState(), 32, limits);
    ConfigureDiskGds(cache);
    const auto keys = cache.OnHostOnly(Prompt(1, 1));
    for (int repeat = 0; repeat < 3; ++repeat) cache.disks.QueueCleaning(keys);
    EXPECT_EQ(cache.disks.NumQueuedCleanings(), 0u);
    EXPECT_EQ(cache.disks.DroppedCleanings(), 0u);
    cache.disks.StartCleaning();
    const auto commands = cache.disks.TakeCommands();
    ASSERT_EQ(commands.size(), 1u);
    EXPECT_EQ(commands.front().group_ids.size(), keys.size());
    cache.disks.Complete(cache::DiskDone{commands.front().op_id, true});
    for (const auto& key : keys) EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
    EXPECT_EQ(cache.disks.DroppedCleanings(), 0u);
}

TEST(DiskGdsTest, DiskLossMakesHostDirtyWithoutAnotherWriteBackAck) {
    DiskTierCache cache(FullAndState(), 32, GdsDiskLimits());
    ConfigureDiskGds(cache);
    const auto keys = cache.OnHostOnly(Prompt(1, 1));
    CopyToDisk(cache, keys);
    for (const auto& key : keys) ASSERT_TRUE(cache.coordinator.Disk().DropUnreadableEntry(key));
    EXPECT_EQ(cache.disks.NumQueuedCleanings(), 0u);
    cache.disks.StartCleaning();
    auto commands = cache.disks.TakeCommands();
    ASSERT_EQ(commands.size(), 1u);
    EXPECT_EQ(commands[0].group_ids.size(), keys.size());
    cache.disks.Complete(cache::DiskDone{commands[0].op_id, true});
    for (const auto& key : keys) EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
}

TEST(DiskGdsTest, CreditRejectionDoesNotEvictHostForAnUnstartedRead) {
    auto limits = GdsDiskLimits();
    limits.max_operations = 1;
    DiskTierCache cache(FullAndState(), 32, limits);
    ConfigureDiskGds(cache);
    const Prompt disk_prompt(1, 1);
    const auto disk_keys = cache.OnHostOnly(disk_prompt);
    CopyToDisk(cache, disk_keys);
    cache.EvictFromHost(disk_keys);
    const auto host_keys = cache.OnHostOnly(Prompt(1, 2));
    cache.disks.StartCleaning();
    auto commands = cache.disks.TakeCommands();
    ASSERT_EQ(commands.size(), 1u);
    auto held = HoldFreeHost(cache);
    const auto before = cache.coordinator.Store().GdsStats();
    EXPECT_FALSE(cache.disks.StartRead(disk_prompt.Prefix()));
    for (const auto& key : host_keys) EXPECT_TRUE(cache.coordinator.Host().ContainsHostCachedBlock(key));
    EXPECT_EQ(cache.coordinator.Store().GdsStats().committed_plans, before.committed_plans);
    EXPECT_DOUBLE_EQ(cache.coordinator.Store().GdsStats().host_watermark, before.host_watermark);
    cache.disks.Complete(cache::DiskDone{commands[0].op_id, true});
}

TEST(DiskGdsTest, HandoffStopsQueuedCleaningAndSuppressesAnIssuedWritesPublication) {
    for (bool issued : {false, true}) {
        SCOPED_TRACE(issued);
        DiskTierCache cache(FullAndState(), 32, GdsDiskLimits());
        ConfigureDiskGds(cache);
        const auto keys = cache.OnHostOnly(Prompt(2, 1));
        cache.disks.StartCleaning();
        std::vector<DiskOperation> commands;
        if (issued) commands = cache.disks.TakeCommands();
        ASSERT_EQ(cache.disks.NumOperations(), 1u);
        const auto epoch = CacheCoordinatorTestAccess::NextAccessEpoch(cache.coordinator);
        EXPECT_GT(cache.coordinator.DemoteExportedChain(keys, epoch), 0);
        if (issued) {
            ASSERT_EQ(commands.size(), 1u);
            EXPECT_GT(cache.coordinator.Host().NumPinnedHostCachedBlocks(), 0);
            cache.disks.Complete(cache::DiskDone{commands[0].op_id, true});
        } else {
            EXPECT_TRUE(cache.disks.TakeCommands().empty());
        }
        for (const auto& key : keys) EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
        EXPECT_EQ(cache.coordinator.Host().NumPinnedHostCachedBlocks(), 0);
        EXPECT_EQ(cache.disks.NumOperations(), 0u);
    }
}

TEST(DiskGdsTest, NewUseCancelsHandoffBeforeCleaningAckAtTheSameWatermark) {
    DiskTierCache cache(FullAndState(), 32, GdsDiskLimits());
    ConfigureDiskGds(cache);
    const Prompt prompt(2, 1);
    const auto keys = cache.OnHostOnly(prompt);
    cache.disks.StartCleaning();
    auto commands = cache.disks.TakeCommands();
    ASSERT_EQ(commands.size(), 1u);
    const auto epoch = CacheCoordinatorTestAccess::NextAccessEpoch(cache.coordinator);
    ASSERT_GT(cache.coordinator.DemoteExportedChain(keys, epoch), 0);
    auto exported = cache.coordinator.ExportListing(
        cache.coordinator.Prober().ListPrefix(cache.coordinator.Prober().ProbePromptPrefix(prompt.Prefix())));
    EXPECT_GT(exported.num_tokens, 0);
    cache.disks.Complete(cache::DiskDone{commands[0].op_id, true});
    for (const auto& key : keys) EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
    EXPECT_DOUBLE_EQ(cache.coordinator.Store().GdsStats().host_watermark, 0);
}

TEST(DiskGdsTest, CleaningWaitsForPublishedPrerequisitesAndKeepsThemDuringPlacement) {
    auto limits = GdsDiskLimits();
    limits.max_blocks_per_operation = 1;
    DiskTierCache cache(FullAndState(), 1, limits);
    ConfigureDiskGds(cache);
    const auto keys = cache.OnHostOnly(Prompt(1, 1));
    cache.disks.StartCleaning();
    cache.disks.StartCleaning();
    auto commands = cache.disks.TakeCommands();
    ASSERT_EQ(commands.size(), 1u) << "an in-flight ancestor is not a Disk prerequisite";
    EXPECT_EQ(commands[0].group_ids, std::vector<std::uint32_t>{0});
    cache.disks.Complete(cache::DiskDone{commands[0].op_id, false});
    cache.disks.StartCleaning();
    commands = cache.disks.TakeCommands();
    ASSERT_EQ(commands.size(), 1u);
    EXPECT_EQ(commands[0].group_ids, std::vector<std::uint32_t>{0});
    cache.disks.Complete(cache::DiskDone{commands[0].op_id, true});
    cache.disks.StartCleaning();
    EXPECT_TRUE(cache.disks.TakeCommands().empty()) << "one Disk parent cannot hold the whole closure";
    EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys.front()));
    EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys.back()));
    EXPECT_EQ(cache.coordinator.Host().NumPinnedHostCachedBlocks(), 0);
}

TEST(DiskGdsTest, StorageClearPreparationDiscountsCleaningDependencies) {
    DiskTierCache cache(FullAndState(), 16, GdsDiskLimits());
    ConfigureDiskGds(cache);
    const auto keys = cache.OnHostOnly(Prompt(1, 1));
    ASSERT_EQ(keys.size(), 2u);
    CopyToDisk(cache, std::span{keys}.first(1));
    cache.disks.StartCleaning();
    const auto commands = cache.disks.TakeCommands();
    ASSERT_EQ(commands.size(), 1u);
    ASSERT_EQ(commands.front().group_ids, std::vector<std::uint32_t>{1});
    ASSERT_EQ(cache.coordinator.Disk().NumPinnedDiskCachedBlocks(), 1u);
    const auto host_refs = cache.disks.HeldHostBlockRefs();
    EXPECT_FALSE(cache.coordinator.CacheIsClearableAfterStorageDrain(host_refs, {}));
    EXPECT_TRUE(cache.coordinator.CacheIsClearableAfterStorageDrain(host_refs, cache.disks.HeldDiskBlockRefs()));
    cache.disks.Complete(cache::DiskDone{commands.front().op_id, true});
}

TEST(DiskGdsTest, CleaningVisitorStopsBeforeLaterCandidateExpansion) {
    DiskTierCache cache(FullAndState(), 32, GdsDiskLimits());
    // A merged HLD interval must not price KV blocks as the much larger State block.
    cache.coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Gds(PrefillCost{1, 0}, {0.01, 10}));
    cache.OnHostOnly(Prompt(4, 1));
    cache.OnHostOnly(Prompt(4, 2));
    std::vector<ContentHash> candidates;
    VisitGdsHostCleaningCandidates(cache.coordinator.Store(), [&](const HostCleaningCandidate& candidate) {
        candidates.push_back(candidate.hash);
        return true;
    });
    ASSERT_EQ(candidates.size(), 2u);
    std::vector<ContentHash> visited;
    VisitGdsHostCleaningCandidates(cache.coordinator.Store(), [&](const HostCleaningCandidate& candidate) {
        visited.push_back(candidate.hash);
        return false;
    });
    EXPECT_EQ(visited, std::vector<ContentHash>{candidates.front()});
}

TEST(DiskGdsTest, AnOlderMemoryAncestorCanBeCheaperThanTheNearestDiskAncestor) {
    DiskTierCache cache(FullAndState(), 32, GdsDiskLimits());
    cache.coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Gds(PrefillCost{1, 0}, {0.01, 10}));
    cache.OnHostOnly(Prompt(1, 1));
    const auto middle = cache.OnHostOnly(Prompt(2, 1));
    const Prompt deep(4, 1);
    cache.OnHostOnly(deep);
    CopyToDisk(cache, std::span{middle}.last(1));
    cache.EvictFromHost(std::span{middle}.last(1));
    std::vector<HostCleaningCandidate> candidates;
    VisitGdsHostCleaningCandidates(cache.coordinator.Store(), [&](HostCleaningCandidate candidate) {
        candidates.push_back(std::move(candidate));
        return true;
    });
    const auto found =
        std::ranges::find_if(candidates, [&](const auto& c) { return c.hash == ContentHash{deep.hashes.back()}; });
    ASSERT_NE(found, candidates.end());
    // Resume at 4 costs 12; resume at 8 costs 10 + 8. The deep point
    // exclusively retains two KV slots and its State slot.
    EXPECT_DOUBLE_EQ(found->score, 12.0 / 3);
}

TEST(DiskGdsTest, ALateFailedReadDoesNotInvalidateANewCopyOfTheSameKey) {
    DiskTierCache cache(FullAndState(), 32, GdsDiskLimits());
    ConfigureDiskGds(cache);
    const auto keys = cache.OnHostOnly(Prompt(1, 1));
    CopyToDisk(cache, keys);
    auto old_source = cache.coordinator.Disk().AcquireDiskCachedBlock(keys.front());
    ASSERT_TRUE(cache.coordinator.Disk().DropUnreadableEntry(keys.front(), old_source));
    CopyToDisk(cache, std::span{keys}.first(1));
    EXPECT_FALSE(cache.coordinator.Disk().DropUnreadableEntry(keys.front(), old_source));
    EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys.front()));
    EXPECT_NE(cache.coordinator.Disk().AcquireDiskCachedBlock(keys.front()), old_source);
}

TEST(DiskGdsTest, DiskOnlyTailRestoresFullHistoryStateAndTheRequiredWindow) {
    auto specs = FullAndState();
    specs.push_back({.attn_kind = AttnKind::kSlidingWindow,
                     .sliding_window = 4,
                     .cache_blocks_per_lcm_block = 2,
                     .block_granularity = 2});
    DiskTierCache cache(specs, 32, GdsDiskLimits());
    ConfigureDiskGds(cache);
    Prompt prompt(3, 1);
    prompt.tokens.resize(11);
    prompt.hashes.resize(2);
    auto prefix = prompt.Prefix();
    prefix.tail = TailPublication{
        .tail_tokens = 3, .hash = HashPrefixPage(std::span{prompt.tokens}.last(3), ContentHash{prompt.hashes.back()})};
    std::vector<BlockTable> tables(specs.size());
    ASSERT_TRUE(AdmitForTest(cache.coordinator, tables, 11));
    cache.coordinator.CacheCompletedBlocks(
        tables,
        {.completed_pages =
             CompletedPages{
                 .tokens = prompt.tokens, .prefix_hashes = prompt.hashes, .tail = prefix.tail, .publish_state = true},
         .num_computed_tokens = 11},
        CacheCoordinatorTestAccess::NextAccessEpoch(cache.coordinator));
    cache.coordinator.Free(tables);
    const auto required = cache.coordinator.Storage().SharedPrefixKeys(prefix, 64);
    ASSERT_EQ(required.max_tokens, 11);
    for (const auto& key : required.keys) {
        auto block = cache.coordinator.Host().AcquireHostBlock(key.group_id, 0);
        ASSERT_TRUE(block);
        cache.coordinator.Host().CacheHostBlock(block, key, std::nullopt);
    }
    cache.coordinator.Host().CacheHostTail(ContentHash{prompt.hashes.back()}, *prefix.tail);
    ASSERT_TRUE(cache.coordinator.ClearDeviceCache());
    CopyToDisk(cache, required.keys);
    cache.EvictFromHost(required.keys);
    const auto route = cache.coordinator.Store().RecoveryDependencies().At(prefix.tail->hash);
    EXPECT_TRUE(route.disk_recoverable);
    EXPECT_FALSE(route.ready);
    EXPECT_NEAR(route.disk_read_cost, required.keys.size() * 0.01, 1e-12);
    auto lease = cache.disks.StartRead(prefix);
    ASSERT_TRUE(lease);
    const auto commands = cache.disks.TakeCommands();
    ASSERT_EQ(commands.size(), 1u);
    EXPECT_EQ(commands[0].group_ids.size(), required.keys.size());
    cache.disks.Complete(cache::DiskDone{lease.OperationId(), true});
    EXPECT_EQ(cache.coordinator.Prober().ProbePromptPrefix(prefix).host.num_common_tokens, 11);
    EXPECT_TRUE(cache.coordinator.Store().RecoveryDependencies().At(prefix.tail->hash).ready);
}

TEST(DiskGdsTest, CleanPlacementPricesSharedReadsBeforeUniqueReads) {
    DiskTierCache cache(FullAndState(), 32, GdsDiskLimits());
    ConfigureDiskGds(cache);
    const auto shallow = cache.OnHostOnly(Prompt(1, 1));
    const auto deep = cache.OnHostOnly(Prompt(3, 1));
    // The oldest KV belongs to both points. The deep State has one
    // consumer, with the same block cost and physical relief.
    CopyToDisk(cache, std::span{shallow}.first(1));
    CopyToDisk(cache, std::span{deep}.last(1));
    auto held = HoldFreeHost(cache);
    auto destination = cache.coordinator.Host().AcquireHostBlock(1, 0);
    ASSERT_TRUE(destination);
    EXPECT_TRUE(cache.coordinator.Host().ContainsHostCachedBlock(shallow.front()));
    EXPECT_FALSE(cache.coordinator.Host().ContainsHostCachedBlock(deep.back()));
    EXPECT_TRUE(cache.coordinator.Host().ContainsHostCachedBlock(shallow.back()));
    EXPECT_DOUBLE_EQ(cache.coordinator.Store().GdsStats().host_watermark, 0);
    EXPECT_EQ(cache.coordinator.Store().GdsStats().logical_evictions, 0u);
}

TEST(DiskGdsTest, PartialOnDiskBoundaryCleansRemainingDirtySwaAndStateKeys) {
    // Verify that under GDS, when Full History at a boundary is already on Disk
    // while State and SWA(sink>0) keys at the same boundary are still dirty on
    // Host, GDS cleaning still discovers and flushes the remaining dirty keys.
    std::vector<CacheGroupSpec> specs = FullAndState();
    specs.push_back({.attn_kind = AttnKind::kSlidingWindow,
                     .sliding_window = 8,
                     .sink_tokens = 2,
                     .cache_blocks_per_lcm_block = 1,
                     .block_granularity = kGrain});
    DiskTierCache cache(specs, 32, GdsDiskLimits());
    ConfigureDiskGds(cache);
    const Prompt prompt(3, 111);
    const auto keys = cache.OnHostOnly(prompt);

    std::vector<CacheKey> full_only;
    std::vector<CacheKey> dirty_expected;
    for (const auto& key : keys) {
        if (key.group_id == 0) {
            full_only.push_back(key);
        } else {
            dirty_expected.push_back(key);
        }
    }
    ASSERT_FALSE(full_only.empty());
    ASSERT_FALSE(dirty_expected.empty());
    CopyToDisk(cache, full_only);

    // Every boundary node already has `OnDisk() == true` via group 0, yet GDS
    // cleaning must still flush the dirty State (group 1) and SWA (group 2) keys.
    cache.disks.StartCleaning();
    const auto commands = cache.disks.TakeCommands();
    ASSERT_FALSE(commands.empty());
    for (const auto& cmd : commands) {
        cache.disks.Complete(cache::DiskDone{.op_id = cmd.op_id, .success = true});
    }
    for (const auto& key : dirty_expected) {
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(key))
            << "GDS cleaning missed dirty group " << key.group_id;
    }
}

TEST(DiskTierTest, LruCleaningSkipsWritesAboveWatermarkAndCleansWhenBelow) {
    // 16 Host parents, target clean reserve = 4 parents (25%).
    DiskConfig limits = Limits();
    limits.max_host_blocks = 8;
    limits.max_write_host_blocks = 4;
    limits.max_blocks_per_operation = 4;
    DiskTierCache cache(FullOnly(), /*disk_parents=*/32, limits, /*host_parents=*/16);

    // Fill 12 dirty Host blocks -> 4 free parents >= target 4 -> zero writes.
    const auto p1 = cache.OnHostOnly(Prompt(4, 1));
    const auto p2 = cache.OnHostOnly(Prompt(4, 2));
    const auto p3 = cache.OnHostOnly(Prompt(4, 3));
    cache.disks.StartCleaning();
    EXPECT_TRUE(cache.disks.TakeCommands().empty()) << "free capacity meets clean reserve target";

    // One more dirty block drops free capacity to 3 < 4 -> wakes cleaning for oldest prompt p1.
    const auto p4 = cache.OnHostOnly(Prompt(1, 4));
    cache.disks.StartCleaning();
    const auto writes = cache.disks.TakeCommands();
    ASSERT_EQ(writes.size(), 1u);
    ASSERT_EQ(writes[0].group_ids.size(), 4u);
    cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
    for (const auto& key : p1) EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
    for (const auto& key : p2) EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
    for (const auto& key : p3) EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
    for (const auto& key : p4) EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));

    // Safe capacity is now 3 free + 4 clean = 7 >= 4 -> cleaning stays idle again.
    cache.disks.StartCleaning();
    EXPECT_TRUE(cache.disks.TakeCommands().empty());

    // Consuming the 3 free blocks leaves 0 free + 4 clean = 4 >= 4 (still idle).
    const auto p5 = cache.OnHostOnly(Prompt(3, 5));
    ASSERT_EQ(cache.coordinator.Host().NumFreeLcmBlocks(), 0);
    cache.disks.StartCleaning();
    EXPECT_TRUE(cache.disks.TakeCommands().empty());

    // A write-back placement of 1 more block drops 1 clean copy of p1, leaving
    // 0 free + 3 clean = 3 < 4 -> cleaning wakes up for the next oldest prompt p2.
    const auto placed = cache.PlaceSegment(1);
    ASSERT_EQ(placed.stats.allocated, 1u);
    cache.disks.StartCleaning();
    const auto next_writes = cache.disks.TakeCommands();
    ASSERT_EQ(next_writes.size(), 1u);
    cache.disks.Complete(cache::DiskDone{.op_id = next_writes[0].op_id, .success = true});
    for (const auto& key : p2) EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
    for (const auto& key : p5) EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
}

TEST(DiskTierTest, LruCleaningSelectsLeastRecentlyUsedNotAckOrder) {
    DiskConfig limits = Limits();
    limits.max_host_blocks = 8;
    limits.max_write_host_blocks = 4;
    limits.max_blocks_per_operation = 4;
    DiskTierCache cache(FullOnly(), /*disk_parents=*/32, limits, /*host_parents=*/16);

    const auto hot = cache.OnHostOnly(Prompt(4, 1));   // oldest by arrival
    const auto cold = cache.OnHostOnly(Prompt(4, 2));  // second by arrival
    const auto mid = cache.OnHostOnly(Prompt(5, 3));   // pushes free to 3 < 4
    // Refresh `hot` on Host so `cold` becomes the LRU-oldest dirty branch.
    cache.coordinator.Host().TouchHostKeys(hot);
    // Queueing `hot` before `cold` must not override LRU order or enqueue notifications.
    cache.disks.QueueCleaning(hot);
    cache.disks.QueueCleaning(cold);
    EXPECT_EQ(cache.disks.NumQueuedCleanings(), 0u);

    cache.disks.StartCleaning();
    const auto writes = cache.disks.TakeCommands();
    ASSERT_EQ(writes.size(), 1u);
    ASSERT_EQ(writes[0].group_ids.size(), 4u);
    cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
    for (const auto& key : cold) EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
    for (const auto& key : hot) EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
    for (const auto& key : mid) EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
}

TEST(DiskTierTest, CleanReserveTargetDividesWriteCreditsByDensestHostPacking) {
    // Hybrid packed layout (e.g., packing=8 Full + packing=1 State):
    // 16 Host parents * packing 8 = 128 densest-group blocks.
    // 12.5% write credit share = 16 blocks = 2.0 parent-equivalents.
    // Without dividing by max_packing, min(16, 16) would collapse target to 100% of Host.
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 8, .block_granularity = kGrain},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0}};
    for (bool gds : {false, true}) {
        SCOPED_TRACE(gds);
        DiskConfig limits = Limits();
        limits.max_host_blocks = 32;
        limits.max_write_host_blocks = 16;
        limits.max_blocks_per_operation = 64;
        DiskTierCache cache(specs, /*disk_parents=*/32, limits, /*host_parents=*/16);
        if (gds) ConfigureDiskGds(cache);

        // Occupy 10 parents (e.g., 10 distinct 1-page prompts -> 10 State parents + 2 Full parents = 12 parents;
        // 4 free parents >= target 2.0): must NOT clean yet.
        for (int s = 1; s <= 10; ++s) {
            cache.OnHostOnly(Prompt(1, s));
        }
        ASSERT_GT(cache.host.NumEmptyLcmBlocks(), 2);
        cache.disks.StartCleaning();
        EXPECT_TRUE(cache.disks.TakeCommands().empty()) << "packed model must stay above 2.0-parent reserve";

        // Add more prompts until free parents drop below 2.0 -> cleaning wakes up.
        for (int s = 11; s <= 13; ++s) {
            cache.OnHostOnly(Prompt(1, s));
        }
        ASSERT_LT(cache.host.NumEmptyLcmBlocks(), 2);
        cache.disks.StartCleaning();
        const auto writes = cache.disks.TakeCommands();
        ASSERT_EQ(writes.size(), 1u);
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        EXPECT_GT(cache.coordinator.Disk().NumDiskCachedBlocks(), 0);
    }
}

TEST(DiskTierTest, LruCleaningRediscoversHostEntriesAfterDiskEvictionWithoutNewAck) {
    DiskTierCache cache(FullAndState(), /*disk_parents=*/16);
    const auto keys = cache.OnHostOnly(Prompt(2, 1));
    CopyToDisk(cache, keys);
    for (const auto& key : keys) ASSERT_TRUE(cache.coordinator.Disk().DropUnreadableEntry(key));
    EXPECT_EQ(cache.disks.NumQueuedCleanings(), 0u);

    cache.disks.StartCleaning();
    const auto writes = cache.disks.TakeCommands();
    ASSERT_EQ(writes.size(), 1u);
    EXPECT_EQ(writes[0].group_ids.size(), keys.size());
    cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
    for (const auto& key : keys) EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
}

TEST(DiskTierTest, LruCleaningGatesTipAndPreservesColdAncestors) {
    for (bool disk_tip : {false, true}) {
        SCOPED_TRACE(disk_tip);
        DiskConfig limits = Limits();
        limits.min_clean_tokens = 12;
        limits.require_reuse_for_cleaning = true;
        DiskTierCache cache(FullAndState(), /*disk_parents=*/32, limits);
        const auto short_keys = cache.OnHostOnly(Prompt(2, 1));
        const auto long_keys = cache.OnHostOnly(Prompt(4, 2));
        cache.disks.StartCleaning();
        EXPECT_TRUE(cache.disks.TakeCommands().empty());

        // Reusing ONLY KV (group 0) or copying ONLY KV to Disk at a hybrid tip
        // must NOT bypass `require_reuse_for_cleaning` for an un-reused State.
        {
            const std::array kv_tip{long_keys[3]};
            auto& kv_index = cache.coordinator.Store().Groups()[0].Index();
            const auto probe = FullAttnMatcher{}.Probe(kv_index, cache.host, kv_tip, 0, 1, /*extra_hits=*/nullptr);
            const auto reused = kv_index.AcquireMatched(cache.host, kv_tip, 0, probe,
                                                        CacheCoordinatorTestAccess::NextAccessEpoch(cache.coordinator),
                                                        /*session=*/nullptr);
            ASSERT_EQ(reused.blocks.size(), 1u);
            if (disk_tip) {
                CopyToDisk(cache, kv_tip);
            }
            cache.disks.StartCleaning();
            EXPECT_TRUE(cache.disks.TakeCommands().empty())
                << "KV reuse or KV-only Disk residency must not bypass reuse gating for un-reused State";
            if (disk_tip) {
                ASSERT_TRUE(cache.coordinator.Disk().DropUnreadableEntry(long_keys[3]));
            }
        }

        // Now reuse the State checkpoints of both short and long tips.
        for (const auto& state_key : {short_keys.back(), long_keys.back()}) {
            const std::array tip{state_key};
            auto& state_index = cache.coordinator.Store().Groups()[1].Index();
            const GroupPrefixProbe probe{.hits = {1}};
            const auto reused = state_index.AcquireMatched(
                cache.host, tip, 0, probe, CacheCoordinatorTestAccess::NextAccessEpoch(cache.coordinator),
                /*session=*/nullptr);
            ASSERT_EQ(reused.blocks.size(), 1u);
        }
        // When `disk_tip` is true, move the ENTIRE tip boundary (KV3 + State3)
        // onto Disk and evict both from Host so only cold ancestors remain on
        // Host: the Disk-only tip must still trigger ancestor repair.
        const auto full_tip = std::span{long_keys}.last(2);
        if (disk_tip) {
            CopyToDisk(cache, full_tip);
            cache.EvictFromHost(full_tip);
        }
        cache.disks.StartCleaning();
        const auto writes = cache.disks.TakeCommands();
        ASSERT_EQ(writes.size(), 1u);
        EXPECT_EQ(writes[0].group_ids.size(), long_keys.size() - (disk_tip ? 2u : 0u));
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        for (const auto& key : long_keys) EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
        for (const auto& key : short_keys) EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
    }
}

TEST(DiskTierTest, LruCleaningWaitsForInFlightAncestorsAndPinsDiskPrerequisites) {
    DiskConfig limits = Limits();
    limits.max_blocks_per_operation = 1;
    limits.max_operations = 8;  // allows 2 concurrent write ops if not blocked by prerequisite
    DiskTierCache cache(FullAndState(), /*disk_parents=*/1, limits);
    const auto keys = cache.OnHostOnly(Prompt(1, 1));

    // KV (group 0) must be written before State (group 1).
    cache.disks.StartCleaning();
    // While KV is in flight, a second StartCleaning must NOT issue State prematurely.
    cache.disks.StartCleaning();
    auto commands = cache.disks.TakeCommands();
    ASSERT_EQ(commands.size(), 1u) << "an in-flight KV ancestor blocks its State checkpoint";
    EXPECT_EQ(commands[0].group_ids, std::vector<std::uint32_t>{0});

    // Failed write retries KV on next pass.
    cache.disks.Complete(cache::DiskDone{.op_id = commands[0].op_id, .success = false});
    cache.disks.StartCleaning();
    commands = cache.disks.TakeCommands();
    ASSERT_EQ(commands.size(), 1u);
    EXPECT_EQ(commands[0].group_ids, std::vector<std::uint32_t>{0});
    cache.disks.Complete(cache::DiskDone{.op_id = commands[0].op_id, .success = true});

    // Now KV occupies the sole Disk parent; trying to write State must pin KV
    // as a Disk dependency so Disk placement cannot evict KV to fit State.
    cache.disks.StartCleaning();
    EXPECT_TRUE(cache.disks.TakeCommands().empty()) << "one Disk parent cannot hold both KV and State";
    EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys.front()));
    EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys.back()));
    EXPECT_EQ(cache.coordinator.Host().NumPinnedHostCachedBlocks(), 0);
}

TEST(DiskTierTest, LruCleaningSkipsDemotedChainsAndSuppressesIssuedPublication) {
    // Demoting BEFORE StartCleaning must skip the chain without starting any write.
    {
        DiskTierCache cache(FullAndState(), /*disk_parents=*/32, Limits());
        const auto keys = cache.OnHostOnly(Prompt(2, 1));
        const auto epoch = CacheCoordinatorTestAccess::NextAccessEpoch(cache.coordinator);
        EXPECT_GT(cache.coordinator.DemoteExportedChain(keys, epoch), 0);
        cache.disks.StartCleaning();
        EXPECT_TRUE(cache.disks.TakeCommands().empty());
        EXPECT_EQ(cache.disks.NumOperations(), 0u);
        for (const auto& key : keys) EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
    }
    // Demoting AFTER StartCleaning cancels unissued writes and suppresses
    // Disk publication on ACK for already-issued writes.
    for (bool issued : {false, true}) {
        SCOPED_TRACE(issued);
        DiskTierCache cache(FullAndState(), /*disk_parents=*/32, Limits());
        const auto keys = cache.OnHostOnly(Prompt(2, 1));
        cache.disks.StartCleaning();
        std::vector<DiskOperation> commands;
        if (issued) commands = cache.disks.TakeCommands();
        ASSERT_EQ(cache.disks.NumOperations(), 1u);
        const auto epoch = CacheCoordinatorTestAccess::NextAccessEpoch(cache.coordinator);
        EXPECT_GT(cache.coordinator.DemoteExportedChain(keys, epoch), 0);
        if (issued) {
            ASSERT_EQ(commands.size(), 1u);
            cache.disks.Complete(cache::DiskDone{.op_id = commands[0].op_id, .success = true});
        } else {
            EXPECT_TRUE(cache.disks.TakeCommands().empty());
        }
        for (const auto& key : keys) EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
        EXPECT_EQ(cache.coordinator.Host().NumPinnedHostCachedBlocks(), 0);
        EXPECT_EQ(cache.disks.NumOperations(), 0u);
    }
}

TEST(DiskTierTest, LruPartialOnDiskBoundaryCleansRemainingDirtySwaAndStateKeys) {
    std::vector<CacheGroupSpec> specs = FullAndState();
    specs.push_back({.attn_kind = AttnKind::kSlidingWindow,
                     .sliding_window = 8,
                     .sink_tokens = 2,
                     .cache_blocks_per_lcm_block = 1,
                     .block_granularity = kGrain});
    DiskTierCache cache(specs, /*disk_parents=*/32, Limits());
    const Prompt prompt(3, 111);
    const auto keys = cache.OnHostOnly(prompt);

    std::vector<CacheKey> full_only;
    std::vector<CacheKey> dirty_expected;
    for (const auto& key : keys) {
        if (key.group_id == 0) {
            full_only.push_back(key);
        } else {
            dirty_expected.push_back(key);
        }
    }
    ASSERT_FALSE(full_only.empty());
    ASSERT_FALSE(dirty_expected.empty());
    CopyToDisk(cache, full_only);

    cache.disks.StartCleaning();
    const auto commands = cache.disks.TakeCommands();
    ASSERT_FALSE(commands.empty());
    for (const auto& cmd : commands) {
        cache.disks.Complete(cache::DiskDone{.op_id = cmd.op_id, .success = true});
    }
    for (const auto& key : dirty_expected) {
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(key))
            << "LRU cleaning missed dirty group " << key.group_id;
    }
}

TEST_F(DiskTierSchedulerTest, LruWatermarkHoldsBackWritesUntilHostReachesReserveThreshold) {
    // Reconfigure with 8 usable Host parents and clean reserve target = 2 parents.
    SchedulerConfig config = MakeConfig();
    config.host_allocator.total_pages = 9;
    config.host_group_packing = {1};
    config.disk_config->max_host_blocks = 4;
    config.disk_config->max_write_host_blocks = 2;
    scheduler_ = std::make_unique<Scheduler>(config);
    Tick(1);

    // First eviction puts 1 dirty page on Host (7 free >= 2): zero Disk writes.
    SeedOnHost();
    EXPECT_TRUE(DiskOps(PlanOnce()).empty());
    EXPECT_EQ(scheduler_->GetDiskStats().disk_blocks, 0u);

    // Push more distinct prompts until Host free drops below target 2.
    bool saw_write = false;
    for (int i = 0; i < 6 && !saw_write; ++i) {
        const std::string rid = "fill-" + std::to_string(i);
        Submit(RequestSpec{.request_id = rid, .tokens = MakeTokens(23, 500 + i * 100), .max_new_tokens = 1});
        const ExecutionPlan plan = PlanOnce();
        SendForwardDone(rid, {900});
        SendFinish(rid);
        AckWriteBacks(plan);
        for (const auto& op : DiskOps(plan)) {
            if (op.kind == DiskOpKind::kWrite) {
                saw_write = true;
                AckDisk(op, /*success=*/true);
            }
        }
        for (const auto& op : DiskOps(PlanOnce())) {
            if (op.kind == DiskOpKind::kWrite) {
                saw_write = true;
                AckDisk(op, /*success=*/true);
            }
        }
    }
    EXPECT_TRUE(saw_write) << "crossing the Host clean reserve threshold must trigger LRU Disk cleaning";
    EXPECT_GT(scheduler_->GetDiskStats().disk_blocks, 0u);
}

TEST(DiskTierTest, LruCleanReserveMatchesSegmentEvictionUnderTruncationAndSharedPrefix) {
    // 1. Truncated Full+State branch: writing [A0..A3] leaves SA dirty.
    //    `planHostSegments` cannot cleanly evict A0..A3 while SA is dirty, so
    //    the clean-reserve watermark MUST NOT count A0..A3 and must finish SA.
    {
        DiskConfig limits = Limits();
        limits.max_host_blocks = 8;
        limits.max_write_host_blocks = 4;
        limits.max_blocks_per_operation = 4;
        DiskTierCache cache(FullAndState(), /*disk_parents=*/32, limits, /*host_parents=*/16);

        const auto a = cache.OnHostOnly(Prompt(4, 1));  // 5 blocks (4 KV + 1 State)
        const auto b = cache.OnHostOnly(Prompt(4, 2));  // 5 blocks
        const auto c = cache.OnHostOnly(Prompt(3, 3));  // 4 blocks -> 2 empty < target 4
        ASSERT_EQ(cache.host.NumEmptyLcmBlocks(), 2);

        cache.disks.StartCleaning();
        auto w1 = cache.disks.TakeCommands();
        ASSERT_EQ(w1.size(), 1u);
        ASSERT_EQ(w1[0].group_ids.size(), 4u);
        cache.disks.Complete(cache::DiskDone{.op_id = w1[0].op_id, .success = true});
        EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(a.back()));

        // A's 4 KV blocks are on Disk, but A's State is still dirty: clean
        // parents must still be 0, so the next StartCleaning finishes SA.
        cache.disks.StartCleaning();
        auto w2 = cache.disks.TakeCommands();
        ASSERT_EQ(w2.size(), 1u) << "interior clean KV under dirty State must not satisfy LRU watermark";
        cache.disks.Complete(cache::DiskDone{.op_id = w2[0].op_id, .success = true});
        for (const auto& key : a) EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
        EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(b.back()));
        (void)c;

        // Fill remaining 2 empty parents, then trigger real segment eviction:
        // Host must evict clean A with 0 dirty LRU evictions.
        cache.OnHostOnly(Prompt(1, 4));
        ASSERT_EQ(cache.host.NumEmptyLcmBlocks(), 0);
        const auto placed = cache.PlaceSegment(1);
        ASSERT_EQ(placed.stats.allocated, 1u);
        EXPECT_GT(cache.coordinator.Evictor().HostEvictions().clean.blocks, 0u);
        EXPECT_EQ(cache.coordinator.Evictor().HostEvictions().lru.blocks, 0u);
    }

    // 2. Shared prefix (Full-only): P0..P3 clean under dirty leaf B4 after
    //    clean leaf A4 is evicted must count 0 clean parents so B4 gets cleaned.
    {
        DiskConfig limits = Limits();
        limits.max_host_blocks = 8;
        limits.max_write_host_blocks = 4;
        limits.max_blocks_per_operation = 8;
        DiskTierCache cache(FullOnly(), /*disk_parents=*/32, limits, /*host_parents=*/8);

        Prompt a_prompt(5, 10);
        Prompt b_prompt = a_prompt;
        for (std::size_t i = 4 * kGrain; i < b_prompt.tokens.size(); ++i) {
            b_prompt.tokens[i] += 500;
        }
        {
            std::vector<std::span<const std::int32_t>> spans;
            for (std::int32_t p = 0; p < 5; ++p) spans.emplace_back(b_prompt.tokens.data() + p * kGrain, kGrain);
            b_prompt.hashes = ComputePrefixHashes(spans, "");
        }
        const auto a_keys = cache.OnHostOnly(a_prompt);  // P0..P3, A4 (5 blocks)
        // Put B4 on Host under shared P0..P3.
        auto b_tables = cache.OnDevice(b_prompt);
        cache.coordinator.Free(b_tables);
        const CacheKey b4_key = cache.DeviceKeys(b_prompt).back();
        {
            CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(b4_key.group_id, 0);
            ASSERT_TRUE(blk);
            cache.coordinator.Host().CacheHostBlock(blk, b4_key, std::nullopt);
            ASSERT_TRUE(cache.coordinator.ClearDeviceCache());
        }
        // Clean P0..P3 and A4 to Disk, then drop clean leaf A4 from Host.
        CopyToDisk(cache, a_keys);
        cache.EvictFromHost(std::span{a_keys}.last(1));
        // Add 2 more dirty pages so empty == 1 < target 4 while P0..P3 remain
        // clean on Disk above dirty leaf B4.
        cache.OnHostOnly(Prompt(2, 20));
        ASSERT_EQ(cache.host.NumEmptyLcmBlocks(), 1);

        cache.disks.StartCleaning();
        const auto writes = cache.disks.TakeCommands();
        ASSERT_EQ(writes.size(), 1u) << "shared clean prefix under dirty leaf B4 must not starve LRU cleaning";
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(b4_key));
    }

    // 3. Exclusive dirty ancestor above clean terminal checkpoint (Full+State):
    //    evicting the terminal checkpoint climbs upward to sweep its exclusive
    //    history pages, so dropping Disk's copy of page 0 must make CleanReserve
    //    report meets_target == false and trigger cleaning repair before Host
    //    allocation falls back to dirty LRU eviction.
    {
        DiskConfig limits = Limits();
        limits.max_host_blocks = 4;
        limits.max_write_host_blocks = 1;
        limits.max_blocks_per_operation = 4;
        DiskTierCache cache(FullAndState(), /*disk_parents=*/16, limits, /*host_parents=*/3);

        Prompt prompt(2, 30);
        const auto keys = cache.OnHostOnly(prompt);  // KV0, KV1, State1 across 3 Host parents
        ASSERT_EQ(cache.host.NumEmptyLcmBlocks(), 0);
        CopyToDisk(cache, keys);
        ASSERT_TRUE(cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/1).meets_target);

        // Invalidate Disk's copy of ancestor KV0 while KV1 and State1 remain on Disk.
        ASSERT_TRUE(cache.coordinator.Disk().DropUnreadableEntry(keys[0]));
        EXPECT_FALSE(cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/1).meets_target);

        cache.disks.StartCleaning();
        const auto writes = cache.disks.TakeCommands();
        ASSERT_EQ(writes.size(), 1u) << "dirty exclusive ancestor above terminal checkpoint must trigger repair";
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[0]));
        EXPECT_TRUE(cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/1).meets_target);

        const auto placed = cache.PlaceSegment(1);
        ASSERT_EQ(placed.stats.allocated, 1u);
        EXPECT_GT(cache.coordinator.Evictor().HostEvictions().clean.blocks, 0u);
        EXPECT_EQ(cache.coordinator.Evictor().HostEvictions().lru.blocks, 0u);
    }
}

TEST(DiskTierTest, CleanReserveRejectsGroupBoundHolesFractionalTargetAndCountsWholeParents) {
    // 2 Host parents, Full packing=8, State packing=1.
    // Put 2 Disk-backed KV rows in the Full parent (6 group-bound holes!) and
    // 1 dirty State checkpoint in the State parent (0 empty parents).
    // Both write_credits=8 (target=1) and fractional write_credits=1 (target=1
    // via ceiling) must wake cleaning under LRU and prevent dirty eviction on
    // subsequent State segment placement.
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 8, .block_granularity = kGrain},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0}};
    for (std::int32_t write_credits : {8, 1}) {
        SCOPED_TRACE(write_credits);
        DiskConfig limits = Limits();
        limits.max_host_blocks = std::max(8, write_credits);
        limits.max_write_host_blocks = write_credits;
        limits.max_blocks_per_operation = 8;
        DiskTierCache cache(specs, /*disk_parents=*/16, limits, /*host_parents=*/2);

        const auto keys = cache.OnHostOnly(Prompt(2, 1));  // 2 Full KV in 1 parent + 1 State in 1 parent
        ASSERT_EQ(cache.host.NumEmptyLcmBlocks(), 0);
        CopyToDisk(cache, std::span{keys}.first(2));  // KV clean, State dirty!

        cache.disks.StartCleaning();
        const auto writes = cache.disks.TakeCommands();
        ASSERT_EQ(writes.size(), 1u) << "group-bound Full holes and un-evictable KV must not hide dirty State";
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys.back()));

        // Now State segment placement evicts cleanly without dirty loss.
        const std::array<std::uint32_t, 1> g{1};
        const std::array<std::int32_t, 1> b{0};
        const std::array segs{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 1}};
        auto batch = cache.coordinator.Host().AcquireHostSegments(g, b, segs);
        ASSERT_EQ(batch.stats.allocated, 1u);
        EXPECT_GT(cache.coordinator.Evictor().HostEvictions().clean.blocks, 0u);
        EXPECT_EQ(cache.coordinator.Evictor().HostEvictions().lru.blocks, 0u);
    }

    // Non-power-of-two packing (3) and near-INT32_MAX write credits (no overflow),
    // plus zero-input validation.
    {
        const std::vector<CacheGroupSpec> pack3{
            {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 3, .block_granularity = kGrain}};
        DiskConfig limits = Limits();
        limits.max_host_blocks = std::numeric_limits<std::int32_t>::max();
        limits.max_write_host_blocks = std::numeric_limits<std::int32_t>::max();
        limits.max_blocks_per_operation = 8;
        DiskTierCache cache(pack3, /*disk_parents=*/16, limits, /*host_parents=*/4);
        const auto keys = cache.OnHostOnly(Prompt(2, 1));
        cache.disks.StartCleaning();
        const auto writes = cache.disks.TakeCommands();
        ASSERT_EQ(writes.size(), 1u);
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        for (const auto& key : keys) EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));

        DiskConfig bad = Limits();
        bad.max_write_host_blocks = 0;
        EXPECT_THROW(bad.Validate(), std::invalid_argument);
    }
}

TEST(DiskTierTest, LruNeverPublishesStateWithMissingPendingOrInvalidatedPrerequisites) {
    // 1. Missing KV row on boundary 0 (2 KV blocks per page): boundary 0 has
    //    only offset 0 on Disk while offset 1 is absent from Device/Host/Disk.
    //    LRU must NEVER publish boundary 1's State onto Disk.
    {
        const std::vector<CacheGroupSpec> specs{
            {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2},
            {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0}};
        DiskTierCache cache(specs, /*disk_parents=*/16, Limits());
        const auto keys = cache.OnHostOnly(Prompt(2, 1));  // 4 Full (2 per page) + 1 State
        ASSERT_EQ(keys.size(), 5u);
        CopyToDisk(cache, std::span{keys}.first(1));    // page 0, offset 0 only
        cache.EvictFromHost(std::span{keys}.first(2));  // drop both page 0 rows from Host

        cache.disks.StartCleaning();
        EXPECT_TRUE(cache.disks.TakeCommands().empty()) << "must not publish State when page 0 offset 1 is missing";
        EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys.back()));
    }

    // 2. Pending WriteBack on ancestor P0: P0 has PendingHostStores() > 0 while
    //    P1 + State1 are on Host. Cleaning waits until P0 lands on Host.
    {
        DiskTierCache cache(FullAndState(), /*disk_parents=*/16, Limits());
        const auto keys = cache.OnHostOnly(Prompt(2, 1));  // P0, P1, State1
        cache.EvictFromHost(std::span{keys}.first(1));
        BoundaryTree::Node* p0_node = cache.coordinator.Store().Boundaries().Find(keys[0].content_hash);
        ASSERT_NE(p0_node, nullptr);
        {
            CacheEvictor::PendingHostStore pending(cache.coordinator.Evictor(), *p0_node, keys[0],
                                                   /*checkpoint=*/false, /*reserved=*/false);
            ASSERT_GT(p0_node->PendingHostStores(), 0);
            cache.disks.StartCleaning();
            EXPECT_TRUE(cache.disks.TakeCommands().empty()) << "must wait for pending ancestor WriteBack";
        }
        // Now land P0 on Host and verify cleaning writes P0, P1, State1 cleanly.
        CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(keys[0].group_id, 0);
        ASSERT_TRUE(blk);
        cache.coordinator.Host().CacheHostBlock(blk, keys[0], std::nullopt);
        cache.disks.StartCleaning();
        const auto writes = cache.disks.TakeCommands();
        ASSERT_EQ(writes.size(), 1u);
        EXPECT_EQ(writes[0].group_ids.size(), 3u);
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        for (const auto& key : keys) EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
    }

    // 3. Failed Disk read invalidates a Disk prerequisite mid-write: Complete()
    //    must suppress publishing dependent State/suffix rows.
    {
        DiskTierCache cache(FullAndState(), /*disk_parents=*/16, Limits());
        const auto keys = cache.OnHostOnly(Prompt(2, 1));  // P0, P1, State1
        CopyToDisk(cache, std::span{keys}.first(1));       // P0 on Disk
        cache.disks.StartCleaning();
        const auto writes = cache.disks.TakeCommands();
        ASSERT_EQ(writes.size(), 1u);
        ASSERT_EQ(writes[0].group_ids.size(), 2u);  // P1, State1

        // Simulate a failed Disk read dropping P0 from Disk index before write ACK.
        ASSERT_TRUE(cache.coordinator.Disk().DropUnreadableEntry(keys[0]));
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[1]));
        EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[2]))
            << "State must not be published after its Disk prerequisite was invalidated mid-write";
    }
}

TEST(DiskTierTest, LruDiskOnlyTipRepairsLostFullOnlyAncestorUnderMinCleanTokens) {
    DiskConfig limits = Limits();
    limits.min_clean_tokens = 8;
    limits.max_blocks_per_operation = 1;
    DiskTierCache cache(FullOnly(), /*disk_parents=*/16, limits);
    const auto keys = cache.OnHostOnly(Prompt(2, 1));  // P0 (4 tok), P1 (8 tok)

    // Clean P0 then P1 one row per op.
    for (int i = 0; i < 2; ++i) {
        cache.disks.StartCleaning();
        const auto w = cache.disks.TakeCommands();
        ASSERT_EQ(w.size(), 1u);
        cache.disks.Complete(cache::DiskDone{.op_id = w[0].op_id, .success = true});
    }
    ASSERT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[0]));
    ASSERT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[1]));

    // Make P1 Disk-only, then lose P0 from Disk while P0 remains on Host.
    cache.EvictFromHost(std::span{keys}.last(1));
    ASSERT_TRUE(cache.coordinator.Disk().DropUnreadableEntry(keys[0]));

    cache.disks.StartCleaning();
    const auto repair = cache.disks.TakeCommands();
    ASSERT_EQ(repair.size(), 1u) << "Disk-only tip P1 (8 tok) must trigger repair of lost ancestor P0 (4 tok)";
    cache.disks.Complete(cache::DiskDone{.op_id = repair[0].op_id, .success = true});
    EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[0]));
}

TEST(DiskTierTest, LruHybridCleaningMatchesHostSegmentStateEpochOrder) {
    DiskConfig limits = Limits();
    limits.max_host_blocks = 8;
    limits.max_write_host_blocks = 2;
    limits.max_blocks_per_operation = 2;
    DiskTierCache cache(FullAndState(), /*disk_parents=*/32, limits, /*host_parents=*/6);

    // Branch A: KV at epoch 1, State refreshed later -> newer State than B.
    const auto branch_a = cache.OnHostOnly(Prompt(1, 1));  // KV_A, State_A
    const auto branch_b = cache.OnHostOnly(Prompt(1, 2));  // KV_B, State_B (middle epoch)
    const auto branch_c = cache.OnHostOnly(Prompt(1, 3));  // pushes empty to 0 < 2
    // Refresh ONLY State_A so KV_A is older than KV_B, while State_B is older
    // than State_A: `planHostSegments` evicts B before A, so cleaning must too.
    cache.coordinator.Host().TouchHostKeys(std::span{branch_a}.last(1));

    cache.disks.StartCleaning();
    const auto writes = cache.disks.TakeCommands();
    ASSERT_EQ(writes.size(), 1u);
    cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
    for (const auto& key : branch_b) EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
    for (const auto& key : branch_a) EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
    (void)branch_c;
}

TEST(DiskTierTest, LruTinyDiskSaturationPreventsPingPongAndResumesAfterEviction) {
    DiskConfig limits = Limits();
    limits.max_host_blocks = 8;
    limits.max_write_host_blocks = 4;  // target = 4 > disk_parents = 2
    limits.max_blocks_per_operation = 2;
    DiskTierCache cache(FullOnly(), /*disk_parents=*/2, limits, /*host_parents=*/6);
    const auto p1 = cache.OnHostOnly(Prompt(2, 1));
    const auto p2 = cache.OnHostOnly(Prompt(2, 2));
    const auto p3 = cache.OnHostOnly(Prompt(2, 3));  // Host full: 0 empty < target 4

    for (int tick = 0; tick < 10; ++tick) {
        cache.disks.StartCleaning();
        const auto cmds = cache.disks.TakeCommands();
        for (const auto& cmd : cmds) {
            cache.disks.Complete(cache::DiskDone{.op_id = cmd.op_id, .success = true});
        }
    }
    EXPECT_EQ(cache.disks.WrittenBlocks(), 2u) << "saturated tiny Disk must stop after Round 1 without ping-pong";

    cache.EvictFromHost(p1);
    cache.disks.StartCleaning();
    const auto resumed = cache.disks.TakeCommands();
    ASSERT_EQ(resumed.size(), 1u);
    cache.disks.Complete(cache::DiskDone{.op_id = resumed[0].op_id, .success = true});
    for (const auto& key : p2) EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
    (void)p3;
}

TEST(DiskTierTest, IncrementalPlacementPreventsMultiBranchSelfPinDeadlock) {
    // 2-parent Disk holds {KV1, KV2}. Host holds dirty {State1 (needs KV1),
    // State2 (needs KV2)} with credits >= 2. Batch-wide pre-pinning would pin
    // both KV1 and KV2 simultaneously and deadlock (kept == 0) or invert LRU
    // order; incremental per-branch placement must place B0 (State1) cleanly
    // under both LRU and GDS.
    for (bool gds : {false, true}) {
        SCOPED_TRACE(gds);
        DiskConfig limits = gds ? GdsDiskLimits() : Limits();
        limits.max_host_blocks = 8;
        limits.max_write_host_blocks = 8;
        limits.max_blocks_per_operation = 8;
        DiskTierCache cache(FullAndState(), /*disk_parents=*/2, limits, /*host_parents=*/8);
        if (gds) ConfigureDiskGds(cache);

        const auto b1 = cache.OnHostOnly(Prompt(1, 1));  // KV1, State1 (older / lower score)
        const auto b2 = cache.OnHostOnly(Prompt(1, 2));  // KV2, State2 (newer / higher score)
        const std::array<CacheKey, 2> disk_seed{b1[0], b2[0]};
        CopyToDisk(cache, disk_seed);  // Disk full with KV1 + KV2
        if (gds) {
            // Under GDS, FundHost can drop Disk-backed KV1/KV2 individually
            // (saturating the 2-parent Disk with clean Host parents); drop
            // KV1/KV2 from Host so Disk holds Disk-only prerequisites while
            // Host holds dirty State1/State2.
            cache.EvictFromHost(disk_seed);
        }

        cache.disks.StartCleaning();
        const auto writes = cache.disks.TakeCommands();
        ASSERT_EQ(writes.size(), 1u) << "incremental placement must not self-deadlock on multi-branch disk_deps";
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        // B1 (older) must be preserved and completed with State1, evicting KV2.
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(b1[0]));
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(b1[1]));
        EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(b2[0]));
    }
}

TEST(DiskTierTest, LruEnforcesDeviceSplitRevalidatesDeviceDepsAndSupportsSplitState) {
    // 1. Device-only P1 past split == 0 (P0 on Disk only, not Device): must NOT
    //    publish P2 + State2 onto Disk without P1.
    {
        DiskTierCache cache(FullAndState(), /*disk_parents=*/16, Limits());
        const Prompt p(3, 1);
        auto tables = cache.OnDevice(p);
        cache.coordinator.Free(tables);
        const auto keys = cache.DeviceKeys(p);  // P0, P1, P2, State2
        // Put P0, P2, State2 on Host; clean P0 to Disk and drop P0 from Host.
        for (const auto& key : {keys[0], keys[2], keys[3]}) {
            CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(key.group_id, 0);
            ASSERT_TRUE(blk);
            cache.coordinator.Host().CacheHostBlock(blk, key, std::nullopt);
        }
        CopyToDisk(cache, std::span{keys}.first(1));
        cache.EvictFromHost(std::span{keys}.first(1));
        // Keep ONLY P1 on Device (drop P0, P2, State2 from Device -> split == 0).
        for (const auto& key : {keys[0], keys[2], keys[3]}) {
            const auto loc = cache.coordinator.Store().LocationOf(cache.device, key.group_id, key);
            ASSERT_TRUE(loc);
            ASSERT_TRUE(
                cache.coordinator.Evictor()
                    .EvictCachedBlockAlone(key.group_id, *loc, &CacheEvictor::DeviceEvictionStats::admission, nullptr)
                    .has_value());
        }

        cache.disks.StartCleaning();
        EXPECT_TRUE(cache.disks.TakeCommands().empty())
            << "Device-only P1 past split=0 must not permit publishing P2+State2";
        EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[3]));
    }

    // 2. Valid Device prefix P0 (split == 4) with Host P1+State1: evicting P0
    //    from Device before ACK must suppress publishing P1+State1; keeping P0
    //    on Device across ACK publishes P1+State1 and allows Disk prefetch.
    for (bool evict_device_before_ack : {true, false}) {
        SCOPED_TRACE(evict_device_before_ack);
        DiskTierCache cache(FullAndState(), /*disk_parents=*/16, Limits());
        const Prompt p(2, 2);
        auto tables = cache.OnDevice(p);
        cache.coordinator.Free(tables);
        const auto keys = cache.DeviceKeys(p);  // P0, P1, State1
        for (const auto& key : {keys[1], keys[2]}) {
            CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(key.group_id, 0);
            ASSERT_TRUE(blk);
            cache.coordinator.Host().CacheHostBlock(blk, key, std::nullopt);
        }
        // Keep ONLY P0 on Device.
        for (const auto& key : {keys[1], keys[2]}) {
            const auto loc = cache.coordinator.Store().LocationOf(cache.device, key.group_id, key);
            ASSERT_TRUE(loc);
            ASSERT_TRUE(
                cache.coordinator.Evictor()
                    .EvictCachedBlockAlone(key.group_id, *loc, &CacheEvictor::DeviceEvictionStats::admission, nullptr)
                    .has_value());
        }

        cache.disks.StartCleaning();
        const auto writes = cache.disks.TakeCommands();
        ASSERT_EQ(writes.size(), 1u);
        ASSERT_EQ(writes[0].group_ids.size(), 2u);  // P1, State1

        if (evict_device_before_ack) {
            ASSERT_TRUE(cache.coordinator.ClearDeviceCache());
        }
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        if (evict_device_before_ack) {
            EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[1]));
            EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[2]))
                << "evicting Device prerequisite before ACK must suppress publication";
        } else {
            EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[1]));
            EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[2]));
            cache.EvictFromHost(std::span{keys}.subspan(1));
            StorageLease read = cache.disks.StartRead(p.Prefix());
            ASSERT_TRUE(read) << "published checkpoint with live Device prefix must be recoverable via Disk prefetch";
            const auto rcmds = cache.disks.TakeCommands();
            ASSERT_EQ(rcmds.size(), 1u);
            cache.disks.Complete(cache::DiskDone{.op_id = rcmds[0].op_id, .success = true});
            EXPECT_EQ(cache.HostHitTokens(p), 8);
        }
    }

    // 3. Split State across Device and Host (1 Full + 2 State groups;
    //    Full KV + State_A on Host, State_B on Device).
    {
        const std::vector<CacheGroupSpec> two_state{
            {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kGrain},
            {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
            {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0}};
        DiskTierCache cache(two_state, /*disk_parents=*/16, Limits());
        const Prompt p(1, 3);
        auto tables = cache.OnDevice(p);
        cache.coordinator.Free(tables);
        const auto keys = cache.DeviceKeys(p);  // Full, State_A, State_B
        ASSERT_EQ(keys.size(), 3u);
        // Move Full and State_A to Host; keep State_B on Device only.
        for (const auto& key : {keys[0], keys[1]}) {
            CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(key.group_id, 0);
            ASSERT_TRUE(blk);
            cache.coordinator.Host().CacheHostBlock(blk, key, std::nullopt);
            const auto loc = cache.coordinator.Store().LocationOf(cache.device, key.group_id, key);
            ASSERT_TRUE(loc);
            ASSERT_TRUE(
                cache.coordinator.Evictor()
                    .EvictCachedBlockAlone(key.group_id, *loc, &CacheEvictor::DeviceEvictionStats::admission, nullptr)
                    .has_value());
        }

        cache.disks.StartCleaning();
        const auto writes = cache.disks.TakeCommands();
        ASSERT_EQ(writes.size(), 1u) << "split Device/Host State checkpoint must be cleaned";
        ASSERT_EQ(writes[0].group_ids.size(), 2u);
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[0]));
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[1]));
        EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[2]));

        // Evict Host copies and verify Disk prefetch recovers using State_B on Device.
        cache.EvictFromHost(std::span{keys}.first(2));
        StorageLease read = cache.disks.StartRead(p.Prefix());
        ASSERT_TRUE(read);
        const auto rcmds = cache.disks.TakeCommands();
        ASSERT_EQ(rcmds.size(), 1u);
        cache.disks.Complete(cache::DiskDone{.op_id = rcmds[0].op_id, .success = true});
        EXPECT_EQ(cache.HostHitTokens(p), 4);
    }
}

TEST(DiskTierTest, AcquireDiskBlocksPrefixEvictsZeroDiskEntriesWhenRowZeroFails) {
    // 1 Disk parent with Full packing=2, State
    // packing=1 holding Full_A (older) and Full_X (newer, live with Device
    // checkpoint). Branch A's State_A pins Full_A and cannot fit row 0 -> MUST
    // evict zero Disk entries so Full_X stays intact when Branch B then places
    // Full_B by evicting older Full_A.
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = kGrain},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0}};
    DiskConfig limits = Limits();
    limits.max_host_blocks = 8;
    limits.max_write_host_blocks = 8;  // target = ceil(8/2) = 4 == host_parents
    limits.max_blocks_per_operation = 2;
    DiskTierCache cache(specs, /*disk_parents=*/1, limits, /*host_parents=*/4);

    const auto a_keys = cache.OnHostOnly(Prompt(1, 1));  // Full_A, State_A (older)
    const auto x_keys = cache.OnHostOnly(Prompt(1, 2));  // Full_X, State_X (newer)
    const std::array<CacheKey, 2> disk_seed{a_keys[0], x_keys[0]};
    CopyToDisk(cache, disk_seed);                     // 1 Disk parent full: {Full_A (older), Full_X (newer)}
    cache.EvictFromHost(std::span{a_keys}.first(1));  // Full_A is Disk-only (still pinned by State_A)
    cache.EvictFromHost(x_keys);                      // X is Disk-only (not dirty)
    // Add independent dirty Branch B (Full_B, State_B) newer than A.
    const auto b_keys = cache.OnHostOnly(Prompt(1, 3));

    // Branch A tries [State_A] (pins Full_A -> cannot free whole parent for State -> fails row 0).
    // AcquireDiskBlocksPrefix must evict 0 Disk blocks; then Branch B tries [Full_B, State_B],
    // keeps prefix [Full_B], and evicts OLDER Full_A while preserving NEWER Full_X!
    cache.disks.StartCleaning();
    const auto writes = cache.disks.TakeCommands();
    ASSERT_EQ(writes.size(), 1u);
    ASSERT_EQ(writes[0].group_ids, std::vector<std::uint32_t>{0});
    cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
    EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(b_keys[0]));
    EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(x_keys[0]))
        << "failed row 0 must not evict newer Full_X";
    EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(a_keys[0]))
        << "Branch B must evict older Full_A instead of newer Full_X";
}

TEST(DiskTierTest, PersistentDiskWriteErrorsBackOffAndResumeOnStateChange) {
    DiskConfig limits = Limits();
    limits.max_host_blocks = 4;
    limits.max_write_host_blocks = 4;
    limits.max_blocks_per_operation = 4;
    DiskTierCache cache(FullOnly(), /*disk_parents=*/4, limits, /*host_parents=*/4);

    const auto p1 = cache.OnHostOnly(Prompt(1, 1));
    // First 3 consecutive write failures trigger an 8-tick exponential cooldown.
    for (int attempt = 0; attempt < 3; ++attempt) {
        cache.disks.StartCleaning();
        const auto cmds = cache.disks.TakeCommands();
        ASSERT_EQ(cmds.size(), 1u) << "attempt " << attempt;
        cache.disks.Complete(cache::DiskDone{.op_id = cmds[0].op_id, .success = false});
    }
    EXPECT_EQ(cache.disks.FailedWrites(), 3u);

    // During the 8-tick cooldown, unrelated Device churn (allocating/freeing
    // Device prompts and advancing admission count) must NOT reopen writes.
    for (int tick = 0; tick < 8; ++tick) {
        auto dev_tables = cache.OnDevice(Prompt(1, 100 + tick));
        cache.coordinator.Free(dev_tables);
        ASSERT_TRUE(cache.coordinator.ClearDeviceCache());
        cache.disks.StartCleaning();
        EXPECT_TRUE(cache.disks.TakeCommands().empty()) << "cooldown tick " << tick << " must ignore Device churn";
    }

    // Tick 9 emits a single timed probe even on a completely unchanged cache.
    // Failing the 4th probe doubles the cooldown to 16 ticks.
    cache.disks.StartCleaning();
    const auto probe4 = cache.disks.TakeCommands();
    ASSERT_EQ(probe4.size(), 1u) << "timed probe must fire after initial 8-tick cooldown";
    cache.disks.Complete(cache::DiskDone{.op_id = probe4[0].op_id, .success = false});
    EXPECT_EQ(cache.disks.FailedWrites(), 4u);

    for (int tick = 0; tick < 16; ++tick) {
        cache.disks.StartCleaning();
        EXPECT_TRUE(cache.disks.TakeCommands().empty()) << "doubled cooldown tick " << tick;
    }

    // After the 16-tick cooldown expires on the unchanged idle cache, the next
    // probe succeeds and immediately clears the backoff for subsequent writes.
    cache.disks.StartCleaning();
    const auto probe5 = cache.disks.TakeCommands();
    ASSERT_EQ(probe5.size(), 1u) << "timed probe must detect drive recovery on unchanged idle cache";
    cache.disks.Complete(cache::DiskDone{.op_id = probe5[0].op_id, .success = true});
    EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(p1[0]));

    const auto p2 = cache.OnHostOnly(Prompt(1, 2));
    cache.disks.StartCleaning();
    const auto resumed = cache.disks.TakeCommands();
    ASSERT_EQ(resumed.size(), 1u) << "successful probe must clear write backoff immediately";
    cache.disks.Complete(cache::DiskDone{.op_id = resumed[0].op_id, .success = true});
    EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(p2[0]));
}

TEST(DiskTierTest, RepairWritePinsDiskCheckpointStateAndTipDuringPlacement) {
    // 1. Full+State Disk-only checkpoint repair on a full 3-parent Disk (LRU and GDS):
    //    Disk holds {P1.KV (ep 1), P1.State (ep 1, kEstablished), Z (ep 2)}.
    //    Host holds dirty P0.KV (ep 1). Repairing P0.KV under P1 must pin BOTH
    //    P1.KV and P1.State so AcquireDiskBlocksPrefix evicts Z, never P1.State.
    for (bool gds : {false, true}) {
        SCOPED_TRACE(gds);
        DiskConfig limits = gds ? GdsDiskLimits() : Limits();
        limits.max_host_blocks = 4;
        limits.max_write_host_blocks = 4;
        limits.max_blocks_per_operation = 4;
        DiskTierCache cache(FullAndState(), /*disk_parents=*/3, limits, /*host_parents=*/4);
        if (gds) ConfigureDiskGds(cache);

        const auto chain = cache.OnHostOnly(Prompt(2, 1));  // P0.KV, P1.KV, P1.State
        const std::array<CacheKey, 2> tip_keys{chain[1], chain[2]};
        CopyToDisk(cache, tip_keys);
        cache.EvictFromHost(tip_keys);  // P1.KV and P1.State are Disk-only

        const auto z = cache.OnHostOnly(Prompt(1, 2));  // Z.KV, Z.State (newer epoch)
        CopyToDisk(cache, std::span<const CacheKey>(&z[0], 1));
        cache.EvictFromHost(z);

        cache.disks.StartCleaning();
        const auto writes = cache.disks.TakeCommands();
        ASSERT_EQ(writes.size(), 1u);
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(chain[0]));
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(chain[1]));
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(chain[2]))
            << "repair must pin Disk checkpoint State so Disk LRU never evicts it";
        EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(z[0]));
    }

    // 2. Full+State Disk-only checkpoint repair on a 2-parent Disk holding ONLY
    //    {P1.KV, P1.State}: placement must fail with 0 Disk evictions, preserving P1.
    {
        DiskConfig limits = Limits();
        limits.max_host_blocks = 4;
        limits.max_write_host_blocks = 4;
        limits.max_blocks_per_operation = 4;
        DiskTierCache cache(FullAndState(), /*disk_parents=*/2, limits, /*host_parents=*/4);

        const auto chain = cache.OnHostOnly(Prompt(2, 1));  // P0.KV, P1.KV, P1.State
        const std::array<CacheKey, 2> tip_keys{chain[1], chain[2]};
        CopyToDisk(cache, tip_keys);
        cache.EvictFromHost(tip_keys);

        cache.disks.StartCleaning();
        EXPECT_TRUE(cache.disks.TakeCommands().empty());
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(chain[1]));
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(chain[2]))
            << "failed repair must not destroy the Disk checkpoint being repaired";
    }

    // 3. KV-only min_clean_tokens repair (LRU): 2-parent Disk holds
    //    {P1 (8 tok, ep 1, Disk-only), Z (ep 2)}. Host holds dirty P0 (4 tok).
    //    Repairing P0 under P1 must pin P1 and evict Z instead of P1.
    {
        DiskConfig limits = Limits();
        limits.min_clean_tokens = 2 * kGrain;
        limits.max_host_blocks = 4;
        limits.max_write_host_blocks = 4;
        limits.max_blocks_per_operation = 4;
        DiskTierCache cache(FullOnly(), /*disk_parents=*/2, limits, /*host_parents=*/4);

        const auto chain = cache.OnHostOnly(Prompt(2, 1));  // P0 (4 tok), P1 (8 tok)
        CopyToDisk(cache, std::span<const CacheKey>(&chain[1], 1));
        cache.EvictFromHost(std::span<const CacheKey>(&chain[1], 1));

        const auto z = cache.OnHostOnly(Prompt(1, 2));
        CopyToDisk(cache, z);
        cache.EvictFromHost(z);

        cache.disks.StartCleaning();
        const auto writes = cache.disks.TakeCommands();
        ASSERT_EQ(writes.size(), 1u);
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(chain[0]));
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(chain[1]))
            << "KV-only repair must pin Disk tip P1 so Disk LRU evicts Z instead";
        EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(z[0]));
    }
}

TEST(DiskTierTest, KvOnlyCleaningPrioritizesNextHostLeafVictimBeforeInteriorPage) {
    // Host holds dirty chain A0 (ep 1) -> A1 (ep 3) and independent dirty leaf B (ep 2),
    // with 1 write credit. planHostSegments evicts leaf B before A1/A0, so KV-only
    // cleaning must write B first rather than spending its only credit on interior A0.
    DiskConfig limits = Limits();
    limits.max_host_blocks = 3;
    limits.max_write_host_blocks = 3;
    limits.max_blocks_per_operation = 1;
    DiskTierCache cache(FullOnly(), /*disk_parents=*/4, limits, /*host_parents=*/3);

    const Prompt pa0(1, 1);
    const auto a0 = cache.OnHostOnly(pa0);  // epoch 1
    const Prompt pb(1, 2);
    const auto b = cache.OnHostOnly(pb);  // epoch 2
    // Extend A0 -> A1 at epoch 3 (without touching A0 on Host).
    const Prompt pa1(2, 1);
    auto t1 = cache.OnDevice(pa1);
    cache.coordinator.Free(t1);
    const auto a_all = cache.DeviceKeys(pa1);
    ASSERT_EQ(a_all.size(), 2u);
    {
        CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(a_all[1].group_id, 0);
        ASSERT_TRUE(blk);
        cache.coordinator.Host().CacheHostBlock(blk, a_all[1], std::nullopt);
    }
    ASSERT_TRUE(cache.coordinator.ClearDeviceCache());

    cache.disks.StartCleaning();
    const auto writes = cache.disks.TakeCommands();
    ASSERT_EQ(writes.size(), 1u);
    cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
    EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(b[0]))
        << "independent older Host leaf B must be cleaned before interior page A0 under newer leaf A1";
    EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(a0[0]));
}

TEST(DiskTierTest, LruRejectsBrokenDeviceSplitEvenWhenEvictedPageRemainsOnDisk) {
    // 3-page chain A -> B -> C: A on Device+Disk, B on Device-only, C on Host
    // (dirty). Original split is after B (A and B recorded in device_deps).
    // Evicting Device A while leaving Disk A breaks the contiguous Device
    // prefix and strands Device-only B. Must be rejected BOTH before
    // TakeCommands() and before Complete().
    for (bool evict_before_take : {true, false}) {
        SCOPED_TRACE(evict_before_take);
        DiskTierCache cache(FullOnly(), /*disk_parents=*/16, Limits());
        const Prompt p(3, 1);
        auto t = cache.OnDevice(p);
        cache.coordinator.Free(t);
        const auto keys = cache.DeviceKeys(p);  // [A, B, C]
        ASSERT_EQ(keys.size(), 3u);

        // Put A on Disk (and evict A from Host), keep A & B on Device, put C on Host only.
        {
            CacheBlockRef ha = cache.coordinator.Host().AcquireHostBlock(keys[0].group_id, 0);
            ASSERT_TRUE(ha);
            cache.coordinator.Host().CacheHostBlock(ha, keys[0], std::nullopt);
            ha.reset();
            CopyToDisk(cache, std::span<const CacheKey>(&keys[0], 1));
            cache.EvictFromHost(std::span<const CacheKey>(&keys[0], 1));
        }
        {
            CacheBlockRef hc = cache.coordinator.Host().AcquireHostBlock(keys[2].group_id, 0);
            ASSERT_TRUE(hc);
            cache.coordinator.Host().CacheHostBlock(hc, keys[2], std::nullopt);
        }
        const auto dev_c = cache.coordinator.Store().LocationOf(cache.device, keys[2].group_id, keys[2]);
        ASSERT_TRUE(dev_c);
        ASSERT_TRUE(cache.coordinator.Evictor().EvictCachedBlock(
            keys[2].group_id, *dev_c, &CacheEvictor::DeviceEvictionStats::admission, nullptr));

        cache.disks.StartCleaning();
        const auto evict_device_a = [&] {
            const auto dev_a = cache.coordinator.Store().LocationOf(cache.device, keys[0].group_id, keys[0]);
            ASSERT_TRUE(dev_a);
            ASSERT_TRUE(cache.coordinator.Evictor().EvictCachedBlock(
                keys[0].group_id, *dev_a, &CacheEvictor::DeviceEvictionStats::admission, nullptr));
            ASSERT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[0]));
        };
        if (evict_before_take) {
            evict_device_a();
            EXPECT_TRUE(cache.disks.TakeCommands().empty())
                << "losing Device A (even with Disk A present) must cancel queued write before issue";
        } else {
            const auto writes = cache.disks.TakeCommands();
            ASSERT_EQ(writes.size(), 1u);
            evict_device_a();
            cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
            EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[2]))
                << "losing Device A before ACK must suppress publishing C";
        }
        EXPECT_EQ(cache.coordinator.Host().NumPinnedHostCachedBlocks(), 0);
        EXPECT_EQ(cache.coordinator.Disk().NumPinnedDiskCachedBlocks(), 0);
    }
}

TEST(DiskTierTest, TailCapEvictionCancelsQueuedAndSuppressesInFlightTailCleaning) {
    // Exercise tail-cap eviction at three lifecycle points:
    // 0: queued tail write evicted from TailTable before TakeCommands()
    // 1: in-flight tail write evicted from TailTable before Complete()
    // 2: in-flight repair of ancestor P0 beneath a Disk tail evicted before Complete()
    for (int mode = 0; mode < 3; ++mode) {
        SCOPED_TRACE(mode);
        DiskConfig limits = Limits();
        if (mode == 2) limits.min_clean_tokens = kGrain + 1;
        DiskTierCache cache(FullAndState(), /*disk_parents=*/32, limits, /*host_parents=*/64);

        const Prompt base(1, 5);
        const auto base_keys = cache.OnHostOnly(base);  // [P0.KV, P0.State]
        if (mode != 2) {
            CopyToDisk(cache, std::span<const CacheKey>(&base_keys[0], 1));
        }

        auto publish_tail = [&](std::int32_t extra, bool put_on_host, bool put_on_disk) {
            std::vector<std::int32_t> tokens = base.tokens;
            tokens.push_back(7000 + extra);
            const std::span<const std::int32_t> tail_span(tokens.data() + kGrain, 1);
            const ContentHash tail_hash = HashPrefixPage(tail_span, ContentHash{base.hashes.back()});
            const TailPublication tail_pub{.tail_tokens = 1, .hash = tail_hash};
            std::vector<BlockTable> tables(cache.coordinator.NumGroups());
            EXPECT_TRUE(AdmitForTest(cache.coordinator, tables, static_cast<std::int32_t>(tokens.size())));
            cache.coordinator.CacheCompletedBlocks(
                tables,
                RequestProgress{.completed_pages = CompletedPages{.tokens = tokens,
                                                                  .prefix_hashes = base.hashes,
                                                                  .tail = tail_pub,
                                                                  .publish_state = true,
                                                                  .boundary_kind = CacheBoundaryKind::kEndpoint,
                                                                  .stream_completed_to_host = false},
                                .num_computed_tokens = static_cast<std::int32_t>(tokens.size())},
                CacheCoordinatorTestAccess::NextAccessEpoch(cache.coordinator));
            cache.coordinator.Free(tables);
            const CacheKey kv{.group_id = 0, .content_hash = tail_hash, .page_offset = 0};
            const CacheKey st{.group_id = 1, .content_hash = tail_hash, .page_offset = 0};
            if (put_on_host || put_on_disk) {
                for (const CacheKey& k : {kv, st}) {
                    CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(k.group_id, 0);
                    EXPECT_TRUE(blk);
                    cache.coordinator.Host().CacheHostBlock(blk, k, std::nullopt);
                }
                if (put_on_disk) {
                    const std::array<CacheKey, 2> tkeys{kv, st};
                    CopyToDisk(cache, tkeys);
                    if (!put_on_host) cache.EvictFromHost(tkeys);
                }
            }
            cache.coordinator.Host().CacheHostTail(ContentHash{base.hashes.back()}, tail_pub);
            EXPECT_TRUE(cache.coordinator.ClearDeviceCache());
            return std::array<CacheKey, 2>{kv, st};
        };

        // Publish target tail 1 (on Host for modes 0/1; Disk-only for repair mode 2).
        const auto target_tail = publish_tail(1, /*put_on_host=*/mode != 2, /*put_on_disk=*/mode == 2);
        if (mode != 2) {
            cache.EvictFromHost(std::span<const CacheKey>(&base_keys[1], 1));
        } else {
            // Keep only P0.KV dirty on Host so cleaning repairs P0.KV under Disk tail 1.
            cache.EvictFromHost(std::span<const CacheKey>(&base_keys[1], 1));
        }

        cache.disks.StartCleaning();
        auto overflow_tail_cap = [&] {
            for (std::int32_t extra = 2; extra <= TailTable::kMaxTailsPerPrior + 1; ++extra) {
                publish_tail(extra, /*put_on_host=*/true, /*put_on_disk=*/false);
            }
            ASSERT_FALSE(cache.coordinator.Store().Boundaries().Tails().Contains(target_tail[0].content_hash));
        };

        if (mode == 0) {
            overflow_tail_cap();
            EXPECT_TRUE(cache.disks.TakeCommands().empty())
                << "tail-cap eviction before TakeCommands must cancel queued tail write";
            EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(target_tail[0]));
            EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(target_tail[1]));
        } else {
            const auto writes = cache.disks.TakeCommands();
            ASSERT_EQ(writes.size(), 1u);
            overflow_tail_cap();
            cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
            if (mode == 1) {
                EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(target_tail[0]));
                EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(target_tail[1]));
            } else {
                EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(base_keys[0]))
                    << "tail-cap eviction during ancestor repair must suppress publishing P0";
            }
        }
        EXPECT_EQ(cache.coordinator.Host().NumPinnedHostCachedBlocks(), 0);
        EXPECT_EQ(cache.coordinator.Disk().NumPinnedDiskCachedBlocks(), 0);
    }
}

TEST(DiskTierTest, PeerHostLandingFullOnlyIsVisibleToKvEventsAndLruCleaning) {
    DiskTierCache cache(FullOnly(), /*disk_parents=*/16);
    PeerConfig peer_cfg;
    peer_cfg.landing_tier = PeerLandingTier::kHost;
    peer_cfg.max_host_landing_bytes = 1 << 20;
    peer_cfg.host_block_bytes = {4096};
    peer_cfg.host_rank_count = 1;
    PeerHostLandings landings(cache.coordinator, peer_cfg);

    const Prompt prompt(2, 701);
    const PromptPrefix first_page{
        .prefix_hashes = std::span{prompt.hashes}.first(1),
        .tokens = std::span{prompt.tokens}.first(kGrain),
        .max_tokens = kGrain,
    };
    auto started = landings.Start(first_page, "peer-land-0", PeerLeaseId{"reader", 1}, "holder", /*local_tokens=*/0);
    ASSERT_TRUE(started.has_value());
    const auto landed = landings.Finish("peer-land-0", kGrain);
    ASSERT_EQ(landed, kGrain);
    // Release the Ready hold (as admission does) before LRU cleaning inspects it.
    started.reset();

    const CacheKey root_key{.group_id = 0, .content_hash = ContentHash{prompt.hashes[0]}};
    const auto* root_node = cache.coordinator.Store().Boundaries().Find(root_key.content_hash);
    ASSERT_NE(root_node, nullptr);
    EXPECT_EQ(root_node->boundary_tokens, kGrain);
    cache.coordinator.RefreshBoundaryRoutes(/*disk_enabled=*/true);
    const auto status0 = cache.coordinator.BoundaryEventStatusFor(root_key, 0);
    EXPECT_TRUE(status0.host_publishable);

    // Subsequent page-1 publication with first_new_prefix_page = 1 must keep the
    // root boundary valid and allow LRU cleaning of both landed and new pages.
    const CacheKey page1_key{.group_id = 0, .content_hash = ContentHash{prompt.hashes[1]}};
    {
        auto pub = cache.coordinator.Store().Boundaries().LinkPublication(
            CompletedPages{.tokens = prompt.tokens, .prefix_hashes = prompt.hashes, .first_new_prefix_page = 1});
        CacheBlockRef host_block1 = cache.coordinator.Host().AcquireHostBlock(0, 0);
        ASSERT_TRUE(host_block1);
        cache.coordinator.Host().CacheHostBlock(host_block1, page1_key, std::nullopt);
    }

    cache.coordinator.RefreshBoundaryRoutes(/*disk_enabled=*/true);
    EXPECT_TRUE(cache.coordinator.BoundaryEventStatusFor(page1_key, 0).host_publishable);

    const DiskOperation write = cache.Clean(std::array<CacheKey, 2>{root_key, page1_key});
    EXPECT_EQ(write.kind, DiskOpKind::kWrite);
    EXPECT_EQ(write.disk_blocks.size(), 2u);
    cache.disks.Complete(cache::DiskDone{.op_id = write.op_id, .success = true});
    EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(root_key));
    EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(page1_key));
}

TEST(DiskTierTest, LargeSinkTokensDoesNotOverflowInLruCleaning) {
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = kGrain,
         .sink_tokens = std::numeric_limits<std::int32_t>::max(),
         .block_granularity = kGrain},
    };
    DiskTierCache cache(specs, /*disk_parents=*/16);
    const Prompt prompt(2, 709);
    const std::vector<CacheKey> keys = cache.OnHostOnly(prompt);
    ASSERT_EQ(keys.size(), 2u);

    const DiskOperation write = cache.Clean(keys);
    EXPECT_EQ(write.kind, DiskOpKind::kWrite);
    EXPECT_EQ(write.disk_blocks.size(), 2u);
    cache.disks.Complete(cache::DiskDone{.op_id = write.op_id, .success = true});
    for (const CacheKey& key : keys) {
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
    }
}

TEST(DiskTierTest, CleaningBacksOffUnderUnadmittedChurnAndWakesOnQualifyingEvents) {
    // 1. Full Host filled with < min_clean_tokens dirty entries + non-full Disk:
    //    StartCleaning() backs off exponentially across continuous short-prompt
    //    churn (both LRU and GDS) and wakes immediately when a >= min_clean_tokens
    //    branch lands on Host.
    for (bool gds : {false, true}) {
        SCOPED_TRACE(gds);
        DiskConfig limits = gds ? GdsDiskLimits() : Limits();
        limits.min_clean_tokens = 4 * kGrain;
        limits.max_host_blocks = 16;
        limits.max_write_host_blocks = 8;
        limits.max_blocks_per_operation = 16;
        DiskTierCache cache(FullAndState(), /*disk_parents=*/64, limits, /*host_parents=*/24);
        if (gds) ConfigureDiskGds(cache);

        // Seed an existing Disk-only >= min_clean_tokens checkpoint so Disk is
        // non-empty (and hybrid repair sees repairable Disk State entries).
        const auto seed = cache.OnHostOnly(Prompt(4, 1));
        CopyToDisk(cache, seed);
        cache.EvictFromHost(seed);

        // Fill all remaining Host parents with < min_clean_tokens dirty prompts.
        std::deque<std::vector<CacheKey>> short_prompts;
        std::int32_t short_seed = 100;
        while (cache.host.NumEmptyLcmBlocks() > 0) {
            short_prompts.push_back(cache.OnHostOnly(Prompt(2, short_seed++)));
        }
        ASSERT_EQ(cache.host.NumEmptyLcmBlocks(), 0);
        ASSERT_GT(cache.disk.NumEmptyLcmBlocks(), 0);

        // First empty scan enters backoff (8 ticks); 100 ticks of continuous
        // short-prompt churn must skip >= 95 scans (exponential: 8+16+32+64).
        cache.disks.StartCleaning();
        EXPECT_TRUE(cache.disks.TakeCommands().empty());
        EXPECT_EQ(cache.disks.IdleScanSkips(), 0u);

        constexpr std::uint64_t kChurnTicks = 100;
        for (std::uint64_t tick = 0; tick < kChurnTicks; ++tick) {
            if (tick % 3 == 0) {
                // Evict the oldest short prompt whole (matching segment
                // eviction) and replace it with a fresh < min_clean_tokens prompt.
                cache.EvictFromHost(short_prompts.front());
                short_prompts.pop_front();
                short_prompts.push_back(cache.OnHostOnly(Prompt(2, short_seed++)));
            }
            cache.disks.StartCleaning();
            EXPECT_TRUE(cache.disks.TakeCommands().empty());
        }
        EXPECT_GE(cache.disks.IdleScanSkips(), 95u)
            << "short-prompt Host churn must not defeat empty-scan exponential backoff";

        // Now a qualifying >= min_clean_tokens branch arrives: the very next
        // StartCleaning() must wake immediately without waiting for backoff.
        cache.EvictFromHost(short_prompts.front());
        short_prompts.pop_front();
        cache.EvictFromHost(short_prompts.front());
        short_prompts.pop_front();
        const auto long_keys = cache.OnHostOnly(Prompt(4, 999));
        // Keep Host below clean-reserve target (0 empty parents).
        while (cache.host.NumEmptyLcmBlocks() > 0) {
            short_prompts.push_back(cache.OnHostOnly(Prompt(1, short_seed++)));
        }
        const std::uint64_t skips_before = cache.disks.IdleScanSkips();
        cache.disks.StartCleaning();
        EXPECT_EQ(cache.disks.IdleScanSkips(), skips_before);
        const auto writes = cache.disks.TakeCommands();
        ASSERT_EQ(writes.size(), 1u) << "qualifying >= min_clean_tokens branch must wake cleaning immediately";
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        for (const auto& key : long_keys) {
            EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
        }
    }

    // 2. require_reuse_for_cleaning: continuous un-reused Host churn stays
    //    backed off; reusing a qualifying branch wakes cleaning immediately.
    {
        DiskConfig limits = Limits();
        limits.min_clean_tokens = 2 * kGrain;
        limits.require_reuse_for_cleaning = true;
        limits.max_host_blocks = 16;
        limits.max_write_host_blocks = 8;
        limits.max_blocks_per_operation = 16;
        DiskTierCache cache(FullAndState(), /*disk_parents=*/64, limits, /*host_parents=*/19);

        const auto target_branch = cache.OnHostOnly(Prompt(3, 1));
        std::deque<std::vector<CacheKey>> cold_prompts;
        std::int32_t cold_seed = 200;
        while (cache.host.NumEmptyLcmBlocks() > 0) {
            cold_prompts.push_back(cache.OnHostOnly(Prompt(2, cold_seed++)));
        }

        cache.disks.StartCleaning();
        EXPECT_TRUE(cache.disks.TakeCommands().empty());
        for (int tick = 0; tick < 25; ++tick) {
            if (tick % 4 == 0) {
                cache.EvictFromHost(cold_prompts.front());
                cold_prompts.pop_front();
                cold_prompts.push_back(cache.OnHostOnly(Prompt(2, cold_seed++)));
            }
            cache.disks.StartCleaning();
            EXPECT_TRUE(cache.disks.TakeCommands().empty());
        }
        EXPECT_GE(cache.disks.IdleScanSkips(), 22u) << "un-reused Host inserts must stay backed off";

        // Reuse target_branch's State checkpoint on Host -> wakes immediately.
        {
            const std::array tip{target_branch.back()};
            auto& state_index = cache.coordinator.Store().Groups()[1].Index();
            const GroupPrefixProbe probe{.hits = {1}};
            const auto reused = state_index.AcquireMatched(
                cache.host, tip, 0, probe, CacheCoordinatorTestAccess::NextAccessEpoch(cache.coordinator),
                /*session=*/nullptr);
            ASSERT_EQ(reused.blocks.size(), 1u);
        }
        const std::uint64_t skips_before = cache.disks.IdleScanSkips();
        cache.disks.StartCleaning();
        EXPECT_EQ(cache.disks.IdleScanSkips(), skips_before);
        const auto writes = cache.disks.TakeCommands();
        ASSERT_EQ(writes.size(), 1u) << "reusing a qualifying Host branch must wake cleaning immediately";
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        for (const auto& key : target_branch) {
            EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
        }
    }

    // 3. Disk removal under backoff wakes cleaning immediately to repair a
    //    lost ancestor beneath a Disk-only >= min_clean_tokens checkpoint.
    {
        DiskConfig limits = Limits();
        limits.min_clean_tokens = 3 * kGrain;
        limits.max_host_blocks = 16;
        limits.max_write_host_blocks = 8;
        limits.max_blocks_per_operation = 16;
        DiskTierCache cache(FullAndState(), /*disk_parents=*/64, limits, /*host_parents=*/15);

        const auto chain = cache.OnHostOnly(Prompt(3, 77));  // P0, P1, P2, State2
        CopyToDisk(cache, chain);
        // Evict P1, P2, State2 from Host; keep P0 on Host+Disk.
        cache.EvictFromHost(std::span{chain}.subspan(1));
        std::int32_t short_seed = 400;
        while (cache.host.NumEmptyLcmBlocks() > 0) {
            cache.OnHostOnly(Prompt(1, short_seed++));
        }

        cache.disks.StartCleaning();
        EXPECT_TRUE(cache.disks.TakeCommands().empty());
        cache.disks.StartCleaning();
        EXPECT_TRUE(cache.disks.TakeCommands().empty());
        EXPECT_EQ(cache.disks.IdleScanSkips(), 1u);

        // Drop ancestor P0 from Disk -> must wake immediately and repair P0.
        ASSERT_TRUE(cache.coordinator.Disk().DropUnreadableEntry(chain[0]));
        const std::uint64_t skips_before = cache.disks.IdleScanSkips();
        cache.disks.StartCleaning();
        EXPECT_EQ(cache.disks.IdleScanSkips(), skips_before);
        const auto repair = cache.disks.TakeCommands();
        ASSERT_EQ(repair.size(), 1u) << "Disk removal must wake backed-off cleaning immediately for repair";
        cache.disks.Complete(cache::DiskDone{.op_id = repair[0].op_id, .success = true});
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(chain[0]));
    }

    // 4. Undemoting a qualifying Host branch wakes cleaning immediately.
    {
        DiskConfig limits = Limits();
        limits.min_clean_tokens = 2 * kGrain;
        DiskTierCache cache(FullAndState(), /*disk_parents=*/32, limits, /*host_parents=*/16);

        const auto keys = cache.OnHostOnly(Prompt(2, 88));
        const auto epoch = CacheCoordinatorTestAccess::NextAccessEpoch(cache.coordinator);
        ASSERT_GT(cache.coordinator.DemoteExportedChain(keys, epoch), 0);

        cache.disks.StartCleaning();
        EXPECT_TRUE(cache.disks.TakeCommands().empty());
        cache.disks.StartCleaning();
        EXPECT_TRUE(cache.disks.TakeCommands().empty());
        EXPECT_EQ(cache.disks.IdleScanSkips(), 1u);

        cache.coordinator.Host().TouchHostKeys(keys);
        const std::uint64_t skips_before = cache.disks.IdleScanSkips();
        cache.disks.StartCleaning();
        EXPECT_EQ(cache.disks.IdleScanSkips(), skips_before);
        const auto writes = cache.disks.TakeCommands();
        ASSERT_EQ(writes.size(), 1u) << "undemoting a qualifying Host branch must wake cleaning immediately";
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        for (const auto& key : keys) {
            EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
        }
    }

    // 5. require_reuse_for_cleaning=true + dirty repair ancestor at
    //    boundary_tokens >= min_clean_tokens landing on Host under an existing
    //    Disk tip/checkpoint wakes repair immediately (even without Host reuse).
    //    Tests both FullOnly() (is_primary_group == true, directly exercising
    //    the independent NoteRepairHostInsert check) and FullAndState().
    for (bool full_only : {true, false}) {
        SCOPED_TRACE(full_only);
        DiskConfig limits = Limits();
        limits.min_clean_tokens = 2 * kGrain;
        limits.require_reuse_for_cleaning = true;
        DiskTierCache cache(full_only ? FullOnly() : FullAndState(), /*disk_parents=*/32, limits, /*host_parents=*/16);

        const auto chain = cache.OnHostOnly(Prompt(3, 91));  // FullOnly: P0, P1, P2; FullAndState: P0, P1, P2, State2
        // Put everything except P1 on Disk; leave P1 missing from Host and Disk
        // so StartCleaning() finds nothing and enters backoff.
        std::vector<CacheKey> disk_keys;
        for (std::size_t i = 0; i < chain.size(); ++i) {
            if (i != 1) disk_keys.push_back(chain[i]);
        }
        CopyToDisk(cache, disk_keys);
        cache.EvictFromHost(chain);
        // Keep an un-reused short prompt on Host so Host is below target.
        cache.OnHostOnly(Prompt(1, 92));

        cache.disks.StartCleaning();
        EXPECT_TRUE(cache.disks.TakeCommands().empty());
        cache.disks.StartCleaning();
        EXPECT_TRUE(cache.disks.TakeCommands().empty());
        EXPECT_EQ(cache.disks.IdleScanSkips(), 1u);

        // Now dirty ancestor P1 (boundary_tokens == 8 >= min_clean_tokens) lands
        // on Host beneath the Disk tip/checkpoint (with was_acquired == false).
        // NoteRepairHostInsert() must wake cleaning immediately to repair P1.
        {
            CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(chain[1].group_id, 0);
            ASSERT_TRUE(blk);
            cache.coordinator.Host().CacheHostBlock(blk, chain[1], std::nullopt);
        }
        const std::uint64_t skips_before = cache.disks.IdleScanSkips();
        cache.disks.StartCleaning();
        EXPECT_EQ(cache.disks.IdleScanSkips(), skips_before);
        const auto repair = cache.disks.TakeCommands();
        ASSERT_EQ(repair.size(), 1u)
            << "dirty repair ancestor >= min_clean_tokens must wake cleaning immediately under require_reuse";
        cache.disks.Complete(cache::DiskDone{.op_id = repair[0].op_id, .success = true});
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(chain[1]));
    }

    // 6. Pending Host store settlement wakes cleaning immediately even when an
    //    unrelated interleaved PendingHostStore keeps pending_host_keys > 0,
    //    while sustained un-cleanable pending-store churn still trips the
    //    wakeup-storm circuit breaker.
    {
        DiskConfig limits = Limits();
        limits.min_clean_tokens = 2 * kGrain;
        limits.require_reuse_for_cleaning = true;
        DiskTierCache cache(FullAndState(), /*disk_parents=*/32, limits, /*host_parents=*/16);

        const auto branch_a = cache.OnHostOnly(Prompt(2, 93));  // P0, P1, State1
        const auto branch_b = cache.OnHostOnly(Prompt(2, 94));
        // Reuse branch_a's State1 so only P0's PendingHostStore blocks branch_a.
        {
            const std::array tip{branch_a.back()};
            auto& state_index = cache.coordinator.Store().Groups()[1].Index();
            const GroupPrefixProbe probe{.hits = {1}};
            const auto reused = state_index.AcquireMatched(
                cache.host, tip, 0, probe, CacheCoordinatorTestAccess::NextAccessEpoch(cache.coordinator),
                /*session=*/nullptr);
            ASSERT_EQ(reused.blocks.size(), 1u);
        }
        BoundaryTree::Node* a0_node = cache.coordinator.Store().Boundaries().Find(branch_a[0].content_hash);
        BoundaryTree::Node* b0_node = cache.coordinator.Store().Boundaries().Find(branch_b[0].content_hash);
        ASSERT_NE(a0_node, nullptr);
        ASSERT_NE(b0_node, nullptr);

        // Hold both A0 and B0 pending -> StartCleaning() enters backoff.
        std::optional<CacheEvictor::PendingHostStore> pending_a(std::in_place, cache.coordinator.Evictor(), *a0_node,
                                                                branch_a[0], /*checkpoint=*/false, /*reserved=*/false);
        CacheEvictor::PendingHostStore pending_b(cache.coordinator.Evictor(), *b0_node, branch_b[0],
                                                 /*checkpoint=*/false, /*reserved=*/false);
        cache.disks.StartCleaning();
        EXPECT_TRUE(cache.disks.TakeCommands().empty());
        cache.disks.StartCleaning();
        EXPECT_TRUE(cache.disks.TakeCommands().empty());
        EXPECT_EQ(cache.disks.IdleScanSkips(), 1u);

        // Settle A0 while B0 remains pending (pending_host_keys: 2 -> 1 > 0):
        // monotonic pending_host_key_settlements must wake cleaning immediately.
        pending_a.reset();
        ASSERT_EQ(cache.coordinator.Store().PendingHostKeys().size(), 1u);
        const std::uint64_t skips_before = cache.disks.IdleScanSkips();
        cache.disks.StartCleaning();
        EXPECT_EQ(cache.disks.IdleScanSkips(), skips_before);
        const auto writes = cache.disks.TakeCommands();
        ASSERT_EQ(writes.size(), 1u) << "settling a blocking pending Host store must wake cleaning even while "
                                        "unrelated pending stores remain active";
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        for (const auto& key : branch_a) {
            EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
        }

        // Sustained un-cleanable pending-store churn (branch_b is un-reused)
        // must still trip the wakeup-storm breaker and stay backed off.
        const std::uint64_t skips_before_churn = cache.disks.IdleScanSkips();
        for (int tick = 0; tick < 60; ++tick) {
            {
                CacheEvictor::PendingHostStore churn(cache.coordinator.Evictor(), *b0_node, branch_b[1],
                                                     /*checkpoint=*/false, /*reserved=*/false);
            }
            cache.disks.StartCleaning();
            EXPECT_TRUE(cache.disks.TakeCommands().empty());
        }
        EXPECT_GE(cache.disks.IdleScanSkips() - skips_before_churn, 45u)
            << "sustained un-cleanable pending-store churn must still back off via wakeup-storm breaker";
    }
}

TEST(DiskTierTest, LruCleaningLargePoolShortPromptsDoesNotSpin) {
    // Reproduce the 7P2D hybrid soak topology at unit-test scale:
    // Full (packing=8) + State (packing=1), min_clean_tokens = 4 pages,
    // thousands of dirty < min_clean_tokens Host entries (0 empty Host parents)
    // alongside 500 Disk-only checkpoints sharing a common system-prompt prefix.
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 8, .block_granularity = kGrain},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    DiskConfig limits = Limits();
    limits.min_clean_tokens = 4 * kGrain;
    limits.max_host_blocks = 256;
    limits.max_write_host_blocks = 128;
    limits.max_blocks_per_operation = 64;
    constexpr std::int32_t kHostParents = 3072;
    constexpr std::int32_t kDiskParents = 16384;
    DiskTierCache cache(specs, kDiskParents, limits, kHostParents);

    const Prompt sys_prompt(2, 1);
    auto make_extended = [&](std::int32_t extra_pages, std::int32_t seed) {
        Prompt p(2 + extra_pages, 1);
        for (std::int32_t page = 2; page < 2 + extra_pages; ++page) {
            for (std::int32_t t = 0; t < kGrain; ++t) {
                p.tokens[(static_cast<std::size_t>(page) * kGrain) + t] = seed * 100000 + page * 100 + t;
            }
        }
        std::vector<std::span<const std::int32_t>> spans;
        for (std::int32_t page = 0; page < 2 + extra_pages; ++page) {
            spans.emplace_back(p.tokens.data() + page * kGrain, kGrain);
        }
        p.hashes = ComputePrefixHashes(spans, "");
        return p;
    };

    const ContentHash sys_hash0{sys_prompt.hashes[0]};
    const ContentHash sys_hash1{sys_prompt.hashes[1]};

    // Seed 500 Disk-only >= min_clean_tokens checkpoints sharing the 2-page prefix
    // (omitting page 2 from Disk so repair searches traverse the shared subtree
    // without resolving, reproducing worst-case repair scan work).
    for (std::int32_t i = 0; i < 500; ++i) {
        const Prompt long_p = make_extended(2, 100 + i);
        const auto keys = cache.OnHostOnly(long_p);
        std::vector<CacheKey> to_disk;
        for (const auto& k : keys) {
            if (k.content_hash != sys_hash0 && k.content_hash != sys_hash1 &&
                k.content_hash != ContentHash{long_p.hashes[2]} &&
                !cache.coordinator.Disk().ContainsDiskCachedBlock(k)) {
                to_disk.push_back(k);
            }
        }
        CopyToDisk(cache, to_disk);
        std::vector<CacheKey> to_evict;
        for (const auto& k : keys) {
            if (k.content_hash != sys_hash0 && k.content_hash != sys_hash1) {
                to_evict.push_back(k);
            }
        }
        cache.EvictFromHost(to_evict);
    }

    // Fill all remaining Host parents with dirty < min_clean_tokens prompts.
    std::int32_t next_short_seed = 50000;
    while (cache.host.NumEmptyLcmBlocks() > 0) {
        const Prompt short_p(2, next_short_seed++);
        cache.OnHostOnly(short_p);
    }
    ASSERT_EQ(cache.host.NumEmptyLcmBlocks(), 0);
    ASSERT_GT(cache.disk.NumEmptyLcmBlocks(), 0);
    const auto reserve = cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/16);
    ASSERT_FALSE(reserve.meets_target);
    ASSERT_FALSE(reserve.disk_saturated);

    const auto t0 = std::chrono::steady_clock::now();
    cache.disks.StartCleaning();
    const auto t1 = std::chrono::steady_clock::now();
    EXPECT_TRUE(cache.disks.TakeCommands().empty());

    // Simulate 200 scheduler ticks with continuous < min_clean_tokens Host churn.
    constexpr int kTicks = 200;
    double cleaning_total_ms = 0.0;
    for (int tick = 0; tick < kTicks; ++tick) {
        if (tick % 5 == 0) {
            const Prompt short_p(2, next_short_seed++);
            cache.OnHostOnly(short_p);
        }
        const auto s0 = std::chrono::steady_clock::now();
        cache.disks.StartCleaning();
        const auto s1 = std::chrono::steady_clock::now();
        cleaning_total_ms += std::chrono::duration<double, std::milli>(s1 - s0).count();
        EXPECT_TRUE(cache.disks.TakeCommands().empty());
    }
    const double first_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    RecordProperty("first_scan_ms", std::to_string(first_ms));
    RecordProperty("ticks_200_cleaning_ms", std::to_string(cleaning_total_ms));
    RecordProperty("idle_scan_skips", std::to_string(cache.disks.IdleScanSkips()));
    EXPECT_GE(cache.disks.IdleScanSkips(), 190u);
    EXPECT_LT(cleaning_total_ms, 500.0);

    // Once a qualifying >= min_clean_tokens branch lands on Host, cleaning must
    // still wake immediately and publish it to Disk.
    const auto qualifying = cache.OnHostOnly(Prompt(4, 999999));
    cache.disks.StartCleaning();
    const auto writes = cache.disks.TakeCommands();
    ASSERT_EQ(writes.size(), 1u);
    cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
    for (const auto& key : qualifying) {
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
    }
}

TEST(DiskTierTest, LruCleaningHybridZeroMinTokensWithDemotedCheckpointsAndKvChurn) {
    // 1. Packed Hybrid pool (Full packing=8, State packing=1) with
    //    min_clean_tokens=0 and demoted State checkpoints (simulating
    //    --kvstore-release-checkpoint-cache): demoted State parents count as
    //    cleanly evictable reserve (matching planHostSegments' VictimClass::kDemoted)
    //    without polluting `counted_disk_clean_parents`.
    const std::vector<CacheGroupSpec> packed_hybrid{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 8, .block_granularity = kGrain},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    {
        DiskConfig limits = Limits();
        limits.min_clean_tokens = 0;
        limits.max_host_blocks = 64;
        limits.max_write_host_blocks = 32;  // target = ceil(32 / 8) = 4 parents
        limits.max_blocks_per_operation = 32;
        DiskTierCache cache(packed_hybrid, /*disk_parents=*/64, limits, /*host_parents=*/15);
        cache.coordinator.SetCheckpointDemotion(true);

        // Fill Host completely (0 empty parents): 12 live branches + 4 demoted
        // State checkpoints (occupying 4 whole State parents).
        std::vector<std::vector<CacheKey>> branches;
        for (std::int32_t s = 1; s <= 12; ++s) {
            branches.push_back(cache.OnHostOnly(Prompt(2, s)));
        }
        // Checkpoints 1..4 are demoted; with packing=1 each demoted State
        // occupies 1 whole Host parent -> 4 cleanable parents >= target 4.
        for (int i = 0; i < 4; ++i) {
            const std::array state_only{branches[i].back()};
            ASSERT_EQ(
                cache.coordinator.DemoteEntries(state_only, CacheCoordinator::DemotionCause::kSupersededCheckpoint), 1);
        }
        while (cache.host.NumEmptyLcmBlocks() > 0) {
            branches.push_back(cache.OnHostOnly(Prompt(1, 100 + static_cast<std::int32_t>(branches.size()))));
        }
        ASSERT_EQ(cache.host.NumEmptyLcmBlocks(), 0);

        const auto reserve_met = cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/4);
        EXPECT_TRUE(reserve_met.meets_target) << "4 demoted whole State parents must satisfy target=4 clean reserve";
        cache.disks.StartCleaning();
        EXPECT_TRUE(cache.disks.TakeCommands().empty());

        // Evict one demoted State parent and refill with a live dirty branch so
        // only 3 demoted State parents remain (< target 4): CleanReserveStatus
        // must report meets_target=false with empty counted_disk_clean_parents,
        // and StartCleaning() must wake and clean the oldest live dirty branch.
        cache.EvictFromHost(std::span{branches[0]}.last(1));
        cache.OnHostOnly(Prompt(1, 999));
        ASSERT_EQ(cache.host.NumEmptyLcmBlocks(), 0);
        const auto reserve_below = cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/4);
        EXPECT_FALSE(reserve_below.meets_target);
        EXPECT_TRUE(reserve_below.counted_disk_clean_parents.empty())
            << "non-Disk demoted parents must not be recorded as Disk-backed reserve parents";

        cache.disks.StartCleaning();
        const auto writes = cache.disks.TakeCommands();
        ASSERT_EQ(writes.size(), 1u);
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        EXPECT_GT(cache.coordinator.Disk().NumDiskCachedBlocks(), 0);
    }

    // 2. Hybrid with min_clean_tokens=0, non-State KV churn AND continuous
    //    pinned-State churn: non-State KV inserts must NOT wake backed-off
    //    cleaning, and repeated empty wakeups from pinned State inserts must
    //    trip the wakeup-storm breaker and stay exponentially backed off.
    {
        DiskConfig limits = Limits();
        limits.min_clean_tokens = 0;
        limits.max_host_blocks = 64;
        limits.max_write_host_blocks = 64;  // target = 8 parents
        limits.max_blocks_per_operation = 32;
        DiskTierCache cache(packed_hybrid, /*disk_parents=*/64, limits, /*host_parents=*/24);

        // Seed 1 Disk-only checkpoint so hybrid repair sees repairable Disk State.
        const auto disk_seed = cache.OnHostOnly(Prompt(2, 1));
        CopyToDisk(cache, disk_seed);
        cache.EvictFromHost(disk_seed);

        // Fill Host with demoted branches (fewer than target=8 State parents
        // by holding 1 live pinned State + KV blocks so meets_target == false).
        std::vector<CacheBlockRef> pins;
        std::vector<std::vector<CacheKey>> live_pinned;
        for (std::int32_t s = 10; s < 26; ++s) {
            const auto keys = cache.OnHostOnly(Prompt(2, s));
            // Pin the State checkpoint so StartCleaning() cannot clean it.
            CacheBlockRef pin = cache.coordinator.Store().Groups()[1].Index().Find(cache.host, keys.back());
            ASSERT_TRUE(pin);
            pins.push_back(std::move(pin));
            live_pinned.push_back(keys);
        }
        std::int32_t kv_seed = 500;
        while (cache.host.NumEmptyLcmBlocks() > 0) {
            const Prompt p(2, kv_seed++);
            auto tables = cache.OnDevice(p);
            cache.coordinator.Free(tables);
            const auto keys = cache.DeviceKeys(p);
            // Insert ONLY non-State KV blocks onto Host.
            for (const auto& k : keys) {
                if (k.group_id == 0) {
                    CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(0, 0);
                    ASSERT_TRUE(blk);
                    cache.coordinator.Host().CacheHostBlock(blk, k, std::nullopt);
                }
            }
            ASSERT_TRUE(cache.coordinator.ClearDeviceCache());
        }
        ASSERT_EQ(cache.host.NumEmptyLcmBlocks(), 0);
        ASSERT_FALSE(cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/8).meets_target);

        // First scan finds 0 cleanable branches and enters backoff.
        cache.disks.StartCleaning();
        EXPECT_TRUE(cache.disks.TakeCommands().empty());
        EXPECT_EQ(cache.disks.IdleScanSkips(), 0u);

        // 100 ticks of continuous non-State KV inserts (min_clean_tokens=0!):
        // MUST NOT trigger spurious wakeups on a Hybrid model.
        for (int tick = 0; tick < 100; ++tick) {
            if (tick % 2 == 0) {
                const Prompt p(1, kv_seed++);
                auto tables = cache.OnDevice(p);
                cache.coordinator.Free(tables);
                const auto kv_key = cache.DeviceKeys(p).front();
                CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(0, 0);
                ASSERT_TRUE(blk);
                cache.coordinator.Host().CacheHostBlock(blk, kv_key, std::nullopt);
                ASSERT_TRUE(cache.coordinator.ClearDeviceCache());
            }
            cache.disks.StartCleaning();
            EXPECT_TRUE(cache.disks.TakeCommands().empty());
        }
        EXPECT_GE(cache.disks.IdleScanSkips(), 95u)
            << "non-State KV inserts must not defeat Hybrid idle-scan backoff even when min_clean_tokens=0";

        // Now simulate a wakeup storm: fresh State checkpoints land every 2
        // ticks while immediately pinned (un-cleanable). After 3 empty wakeups,
        // the wakeup-storm breaker must enforce exponential backoff.
        const std::uint64_t skips_before_storm = cache.disks.IdleScanSkips();
        for (int tick = 0; tick < 100; ++tick) {
            if (tick % 2 == 0) {
                // Release & evict oldest pinned State to make room, then insert
                // a new pinned State checkpoint.
                pins.front().reset();
                cache.EvictFromHost(std::span{live_pinned.front()}.last(1));
                pins.erase(pins.begin());
                live_pinned.erase(live_pinned.begin());

                const auto keys = cache.OnHostOnly(Prompt(1, kv_seed++));
                CacheBlockRef pin = cache.coordinator.Store().Groups()[1].Index().Find(cache.host, keys.back());
                ASSERT_TRUE(pin);
                pins.push_back(std::move(pin));
                live_pinned.push_back(keys);
            }
            cache.disks.StartCleaning();
            EXPECT_TRUE(cache.disks.TakeCommands().empty());
        }
        EXPECT_GE(cache.disks.IdleScanSkips() - skips_before_storm, 85u)
            << "wakeup-storm breaker must enforce exponential backoff after repeated empty wakeups";
    }
}

TEST(DiskTierTest, LruCleaningRepairFallbackDoesNotStarveBehindOlderEntries) {
    // Place > 4,096 (case 0: 5,000) and > 16,384 (case 1: 18,000, exceeding
    // kMaxRepairFallbackRawSteps) older non-repairable Host KV entries ahead
    // of a newer dirty ancestor beneath a Disk-only checkpoint.
    // Case 0 must repair on the first scan; Case 1 must reach and repair the
    // ancestor via the rotating epoch cursor instead of starving indefinitely.
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 32, .block_granularity = kGrain},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    for (const int older_prompts : {250, 900}) {  // 250*20 = 5,000; 900*20 = 18,000 KV blocks
        SCOPED_TRACE(older_prompts);
        DiskConfig limits = Limits();
        limits.min_clean_tokens = 2 * kGrain;
        limits.require_reuse_for_cleaning = true;
        limits.max_host_blocks = 256;
        limits.max_write_host_blocks = 256;  // target = ceil(256/32) = 8 parents
        limits.max_blocks_per_operation = 64;
        const std::int32_t kv_parents_needed = (older_prompts * 20 + 31) / 32;
        const std::int32_t host_parents = kv_parents_needed + older_prompts + 16;
        DiskTierCache cache(specs, /*disk_parents=*/64, limits, host_parents);

        // Insert `older_prompts` un-reused 20-page prompts (strictly older
        // epochs than the repairable ancestor below).
        for (int i = 0; i < older_prompts; ++i) {
            cache.OnHostOnly(Prompt(20, 1000 + i));
        }

        // Insert a newer 2-page chain whose tip (P1, State1) is Disk-only and
        // whose ancestor P0 sits on Host behind all `older_prompts * 20` blocks.
        const auto repair_chain = cache.OnHostOnly(Prompt(2, 900000));  // P0, P1, State1
        const std::array<CacheKey, 2> tip_keys{repair_chain[1], repair_chain[2]};
        CopyToDisk(cache, tip_keys);
        cache.EvictFromHost(tip_keys);

        // Fill remaining Host parents so empty_parents < target.
        std::int32_t filler_seed = 800000;
        while (cache.host.NumEmptyLcmBlocks() > 0) {
            cache.OnHostOnly(Prompt(1, filler_seed++));
        }
        ASSERT_FALSE(cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/8).meets_target);

        bool repaired = false;
        const int max_ticks = older_prompts * 20 < 16384 ? 1 : 20;
        for (int tick = 0; tick < max_ticks && !repaired; ++tick) {
            cache.disks.StartCleaning();
            const auto writes = cache.disks.TakeCommands();
            if (!writes.empty()) {
                ASSERT_EQ(writes.size(), 1u);
                cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
                repaired = cache.coordinator.Disk().ContainsDiskCachedBlock(repair_chain[0]);
            }
        }
        EXPECT_TRUE(repaired) << "repairable dirty ancestor behind " << (older_prompts * 20)
                              << " older Host entries must not starve";
    }

    // Mid-epoch budget cutoff regression: place 16,380 older blocks across
    // completed epochs, followed by a single straddling epoch of 10 pages
    // sharing one access epoch where pages 1..9 are already on Disk (plus
    // Disk-only State) and page 0 (sorted LAST within the epoch by
    // CacheEvictionCandidates) is dirty on Host at raw position 16,390 >
    // kMaxRepairFallbackRawSteps (16,384). Resuming from `last_completed_epoch`
    // must re-enter the straddling epoch and repair page 0 instead of skipping it.
    {
        DiskConfig limits = Limits();
        limits.min_clean_tokens = 2 * kGrain;
        limits.require_reuse_for_cleaning = true;
        limits.max_host_blocks = 256;
        limits.max_write_host_blocks = 256;
        limits.max_blocks_per_operation = 64;
        constexpr int kOlderPrompts = 819;  // 819 * 20 = 16,380 KV blocks
        const std::int32_t kv_parents_needed = (kOlderPrompts * 20 + 31) / 32;
        const std::int32_t host_parents = kv_parents_needed + kOlderPrompts + 16;
        DiskTierCache cache(specs, /*disk_parents=*/64, limits, host_parents);

        for (int i = 0; i < kOlderPrompts; ++i) {
            cache.OnHostOnly(Prompt(20, 20000 + i));
        }

        // Publish a 10-page chain where all 10 KV pages share one access epoch
        // `straddle_epoch` on Host (logical_block_index = 0..9, so
        // CacheEvictionCandidates yields higher-index clean pages 9..6 first at
        // raw steps 16,381..16,384 and cuts off mid-epoch before dirty page 0).
        const Prompt straddle_prompt(10, 950000);
        auto tables = cache.OnDevice(straddle_prompt);
        cache.coordinator.Free(tables);
        const auto keys = cache.DeviceKeys(straddle_prompt);  // 10 KV + 1 State
        ASSERT_EQ(keys.size(), 11u);
        const std::uint64_t straddle_epoch = CacheCoordinatorTestAccess::NextAccessEpoch(cache.coordinator);
        for (std::size_t i = 0; i < 10; ++i) {
            CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(keys[i].group_id, 0);
            ASSERT_TRUE(blk);
            PrefixCacheIndex::CachedBlockMetadata meta{};
            meta.eviction.last_access_epoch = straddle_epoch;
            meta.eviction.logical_block_index = static_cast<std::int32_t>(i);
            meta.eviction.boundary_kind = CacheBoundaryKind::kChunk;
            meta.max_access_epoch = straddle_epoch;
            cache.coordinator.Host().CacheHostBlock(blk, keys[i], meta);
        }
        {
            CacheBlockRef sblk = cache.coordinator.Host().AcquireHostBlock(keys[10].group_id, 0);
            ASSERT_TRUE(sblk);
            cache.coordinator.Host().CacheHostBlock(sblk, keys[10], std::nullopt);
        }
        ASSERT_TRUE(cache.coordinator.ClearDeviceCache());
        // Copy pages 1..9 and State to Disk; evict State from Host (Disk-only
        // checkpoint) while leaving pages 0..9 on Host (only page 0 is dirty).
        CopyToDisk(cache, std::span{keys}.subspan(1));
        cache.EvictFromHost(std::span{keys}.last(1));

        std::int32_t filler_seed = 960000;
        while (cache.host.NumEmptyLcmBlocks() > 0) {
            cache.OnHostOnly(Prompt(1, filler_seed++));
        }
        ASSERT_FALSE(cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/8).meets_target);

        // Tick 1 hits kMaxRepairFallbackRawSteps mid-straddle_epoch before
        // reaching page 0.
        cache.disks.StartCleaning();
        EXPECT_TRUE(cache.disks.TakeCommands().empty())
            << "tick 1 should hit raw step budget mid-epoch before reaching page 0";

        // Subsequent probes must resume from last_completed_epoch (re-entering
        // straddle_epoch) and repair page 0 without skipping it.
        bool repaired = false;
        for (int tick = 0; tick < 20 && !repaired; ++tick) {
            cache.disks.StartCleaning();
            const auto writes = cache.disks.TakeCommands();
            if (!writes.empty()) {
                ASSERT_EQ(writes.size(), 1u);
                cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
                repaired = cache.coordinator.Disk().ContainsDiskCachedBlock(keys[0]);
            }
        }
        EXPECT_TRUE(repaired) << "dirty ancestor in tail of straddling epoch must not be skipped on resume";
    }
}

TEST(DiskTierTest, AcquireHostLandingLargeDiskCleanPoolBenchmark) {
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 16, .block_granularity = kGrain},
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 16, .block_granularity = kGrain},
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 16, .block_granularity = kGrain},
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 16, .block_granularity = kGrain},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    // 250 older dirty 10-page prompts (10,000 Full KV + 250 State) +
    // 1,100 newer Disk-clean 12-page prompts (52,800 Full KV + 1,100 State).
    constexpr int kDirtyPrompts = 250;
    constexpr int kCleanPrompts = 1100;
    const std::int32_t host_parents =
        4 * ((kDirtyPrompts * 10 + kCleanPrompts * 12 + 15) / 16) + kDirtyPrompts + kCleanPrompts + 4;
    const std::int32_t disk_parents = 4 * ((kCleanPrompts * 12 + 15) / 16) + kCleanPrompts + 16;
    DiskConfig limits = Limits();
    limits.max_host_blocks = 256;
    limits.max_write_host_blocks = 256;
    limits.max_blocks_per_operation = 64;
    DiskTierCache cache(specs, disk_parents, limits, host_parents);

    for (int i = 0; i < kDirtyPrompts; ++i) {
        cache.OnHostOnly(Prompt(10, 10000 + i));
    }
    for (int i = 0; i < kCleanPrompts; ++i) {
        const auto keys = cache.OnHostOnly(Prompt(12, 20000 + i));
        CopyToDisk(cache, keys);
    }
    std::int32_t filler = 30000;
    while (cache.host.NumEmptyLcmBlocks() > 0) {
        cache.OnHostOnly(Prompt(1, filler++));
    }
    ASSERT_EQ(cache.host.NumEmptyLcmBlocks(), 0);

    // Prepare 64-block landing demand (16 blocks per Full KV group).
    std::vector<std::uint32_t> groups;
    std::vector<std::int32_t> buckets;
    groups.reserve(64);
    buckets.reserve(64);
    for (int i = 0; i < 64; ++i) {
        groups.push_back(static_cast<std::uint32_t>(i % 4));
        buckets.push_back(0);
    }
    auto demand = EmptyBlockDemands(cache.coordinator.Store());
    for (std::size_t i = 0; i < groups.size(); ++i) ++demand[groups[i]].blocks_by_bucket[buckets[i]];

    constexpr int kIters = 20;
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        TierEvictionPlanner planner{cache.coordinator.Store(), cache.coordinator.History(), cache.host,
                                    CacheTier::kHost};
        ASSERT_TRUE(planner.FitWhole(demand));
        planner.Minimize(demand);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double avg_plan_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / kIters;

    const auto t2 = std::chrono::steady_clock::now();
    auto landed = cache.coordinator.Host().AcquireHostLanding(groups, buckets);
    const auto t3 = std::chrono::steady_clock::now();
    const double landing_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    EXPECT_EQ(landed.stats.allocated, 64u);
    std::fprintf(stderr,
                 "[BENCH] AcquireHostLanding (53.9K Disk-clean + 10.2K older dirty): "
                 "FitWhole+Minimize avg=%.3f ms, AcquireHostLanding=%.3f ms\n",
                 avg_plan_ms, landing_ms);
    EXPECT_LT(avg_plan_ms, 5.0) << "clean-first parent-fit FitWhole must stay demand-bounded (<5ms CI bound)";
}

TEST(DiskTierTest, AcquireHostLandingWithDeadAndDuplicateNodesSkipsFullPoolScan) {
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 16, .block_granularity = kGrain},
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 16, .block_granularity = kGrain},
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 16, .block_granularity = kGrain},
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 16, .block_granularity = kGrain},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    constexpr int kDirtyPrompts = 250;
    constexpr int kCleanPrompts = 1100;
    const std::int32_t host_parents =
        4 * ((kDirtyPrompts * 10 + kCleanPrompts * 12 + 15) / 16) + kDirtyPrompts + kCleanPrompts + 32;
    const std::int32_t disk_parents = 4 * ((kCleanPrompts * 12 + 15) / 16) + kCleanPrompts + 32;
    DiskConfig limits = Limits();
    limits.max_host_blocks = 256;
    limits.max_write_host_blocks = 256;
    limits.max_blocks_per_operation = 64;
    DiskTierCache cache(specs, disk_parents, limits, host_parents);

    std::vector<CacheKey> oldest_dirty_keys;
    for (int i = 0; i < kDirtyPrompts; ++i) {
        const auto keys = cache.OnHostOnly(Prompt(10, 70000 + i));
        if (i == 0) oldest_dirty_keys = keys;
    }
    for (int i = 0; i < kCleanPrompts; ++i) {
        const auto keys = cache.OnHostOnly(Prompt(12, 80000 + i));
        CopyToDisk(cache, keys);
    }
    // Create dead/gap nodes (HasDeadOrGapNodes() == true) and Device+Host KV
    // duplicates (HasHostKvDuplicateCandidate() == true) so the old 4-stage
    // HostCopyCursor would have triggered full-tree DFS + full-pool scans.
    const auto dead_prompt_keys = cache.OnHostOnly(Prompt(4, 90000));
    cache.EvictFromHost(std::span{dead_prompt_keys}.last(1));
    ASSERT_TRUE(cache.coordinator.Store().Boundaries().HasDeadOrGapNodes());

    const Prompt dup_prompt(4, 90001);
    auto dup_tables = cache.OnDevice(dup_prompt);
    cache.coordinator.Free(dup_tables);
    const auto dup_keys = cache.DeviceKeys(dup_prompt);
    for (const CacheKey& k : dup_keys) {
        CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(k.group_id, 0);
        ASSERT_TRUE(blk);
        cache.coordinator.Host().CacheHostBlock(blk, k, std::nullopt);
    }
    ASSERT_TRUE(cache.coordinator.Store().Boundaries().HasHostKvDuplicateCandidate());

    // Fill remaining empty Host parents without clearing Device (preserving dup_prompt on Device).
    std::int32_t filler = 95000;
    while (cache.host.NumEmptyLcmBlocks() > 0) {
        const Prompt p(1, filler++);
        for (std::uint32_t g = 0; g < 4; ++g) {
            CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(g, 0);
            ASSERT_TRUE(blk);
            cache.coordinator.Host().CacheHostBlock(
                blk, CacheKey{.group_id = g, .content_hash = ContentHash{p.hashes[0]}}, std::nullopt);
        }
    }
    ASSERT_EQ(cache.host.NumEmptyLcmBlocks(), 0);
    ASSERT_TRUE(cache.coordinator.Store().Boundaries().HasDeadOrGapNodes());
    ASSERT_TRUE(cache.coordinator.Store().Boundaries().HasHostKvDuplicateCandidate());

    std::vector<std::uint32_t> groups;
    std::vector<std::int32_t> buckets;
    groups.reserve(64);
    buckets.reserve(64);
    for (int i = 0; i < 64; ++i) {
        groups.push_back(static_cast<std::uint32_t>(i % 4));
        buckets.push_back(0);
    }
    auto demand = EmptyBlockDemands(cache.coordinator.Store());
    for (std::size_t i = 0; i < groups.size(); ++i) ++demand[groups[i]].blocks_by_bucket[buckets[i]];

    constexpr int kIters = 20;
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        TierEvictionPlanner planner{cache.coordinator.Store(), cache.coordinator.History(), cache.host,
                                    CacheTier::kHost};
        ASSERT_TRUE(planner.FitWhole(demand));
        planner.Minimize(demand);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double avg_plan_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / kIters;

    const auto t2 = std::chrono::steady_clock::now();
    auto landed = cache.coordinator.Host().AcquireHostLanding(groups, buckets);
    const auto t3 = std::chrono::steady_clock::now();
    const double landing_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    EXPECT_EQ(landed.stats.allocated, 64u);
    for (const CacheKey& k : oldest_dirty_keys) {
        EXPECT_TRUE(cache.OnHost(k))
            << "older dirty entries must survive when newer Disk-clean parents satisfy landing";
    }
    std::fprintf(stderr,
                 "[BENCH] AcquireHostLanding (dead+dup active, 53.9K clean + 10.2K dirty): "
                 "FitWhole+Minimize avg=%.3f ms, AcquireHostLanding=%.3f ms\n",
                 avg_plan_ms, landing_ms);
    EXPECT_LT(avg_plan_ms, 5.0) << "clean-first parent-fit must skip full-pool dead/duplicate scans";
}

TEST(DiskTierTest, CleanReserveStatusDeepHybridChainsBenchmark) {
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 32, .block_granularity = kGrain},
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 32, .block_granularity = kGrain},
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 32, .block_granularity = kGrain},
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 32, .block_granularity = kGrain},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    // 500 distinct deep 64-page branches = 32,000 BoundaryTree nodes,
    // 128,000 Full KV blocks + 500 State blocks.
    constexpr int kBranches = 500;
    constexpr int kPagesPerBranch = 64;
    const std::int32_t kv_parents_per_group = (kBranches * kPagesPerBranch + 31) / 32;
    const std::int32_t host_parents = 4 * kv_parents_per_group + kBranches + 8;
    const std::int32_t disk_parents = 4 * kv_parents_per_group + kBranches + 16;
    DiskConfig limits = Limits();
    limits.max_host_blocks = 512;
    limits.max_write_host_blocks = 512;
    limits.max_blocks_per_operation = 64;
    DiskTierCache cache(specs, disk_parents, limits, host_parents);
    cache.coordinator.SetCheckpointDemotion(true);

    for (int i = 0; i < kBranches; ++i) {
        const auto keys = cache.OnHostOnly(Prompt(kPagesPerBranch, 50000 + i));
        if (i < kBranches / 2) {
            CopyToDisk(cache, keys);
        } else if (i < (kBranches * 3) / 4) {
            // Demote State checkpoint without Disk copy.
            const CacheKey& skey = keys.back();
            cache.coordinator.Store().Groups()[skey.group_id].Index().Demote(cache.host, skey, /*epoch=*/0, 0);
        }
    }
    std::int32_t filler = 60000;
    while (cache.host.NumEmptyLcmBlocks() > 0) {
        cache.OnHostOnly(Prompt(1, filler++));
    }
    ASSERT_EQ(cache.host.NumEmptyLcmBlocks(), 0);

    const std::int32_t target_parents = host_parents / 2;
    constexpr int kIters = 10;
    bool meets = false;
    // Warm the reusable arena once before timing steady-state per-tick cost.
    ASSERT_TRUE(cache.coordinator.Host().CleanReserveStatus(target_parents).meets_target);
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        const auto report = cache.coordinator.Host().CleanReserveStatus(target_parents);
        meets = report.meets_target;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double avg_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / kIters;
    EXPECT_TRUE(meets);
    std::fprintf(stderr,
                 "[BENCH] CleanReserveStatus (500 x 64-page branches, 32K nodes, 128.5K Host blocks, target=%d): "
                 "avg=%.3f ms\n",
                 target_parents, avg_ms);
}

TEST(DiskTierTest, HostCopyCursorMatchesEagerReferenceAcrossAllStages) {
    // Verify streaming HostCopyCursor produces 100% identical victim ordering
    // to the eager full-pool scan across all 4 stages:
    //   1. Dead Host entries
    //   2. Device-covered multi-State duplicates
    //   3. Device-covered Host KV duplicates
    //   4. Disk-clean copies (including multi-State differing sibling epochs,
    //      partial-Disk multi-State rejection, and pinned-sibling exclusion)
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = kGrain},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    DiskConfig limits = Limits();
    limits.max_host_blocks = 32;
    limits.max_write_host_blocks = 32;
    limits.max_blocks_per_operation = 16;
    DiskTierCache cache(specs, /*disk_parents=*/32, limits, /*host_parents=*/64);

    // Older dirty prompt (must NOT appear in Disk-clean stage).
    cache.OnHostOnly(Prompt(2, 100));

    // Dead Host KV entry (evicting one State cascades to both State siblings,
    // leaving KV with no checkpoint in its subtree).
    const auto dead_keys = cache.OnHostOnly(Prompt(1, 101));
    ASSERT_EQ(dead_keys.size(), 3u);
    cache.EvictFromHost(std::span{dead_keys}.subspan(1, 1));

    // Device + Host duplicate prompt (State in Stage 2, Full KV in Stage 3).
    const Prompt dev_dup(2, 102);
    auto dev_tables = cache.OnDevice(dev_dup);
    cache.coordinator.Free(dev_tables);
    const auto dev_dup_keys = cache.DeviceKeys(dev_dup);
    for (const CacheKey& k : dev_dup_keys) {
        CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(k.group_id, 0);
        ASSERT_TRUE(blk);
        cache.coordinator.Host().CacheHostBlock(blk, k, std::nullopt);
    }

    // Multi-State Disk-clean prompt with differing sibling epochs:
    // State group 1 at older epoch, State group 2 touched to a strictly newer epoch.
    const auto multi_ep_keys = cache.OnHostOnly(Prompt(1, 103));
    ASSERT_EQ(multi_ep_keys.size(), 3u);
    CopyToDisk(cache, multi_ep_keys);
    cache.coordinator.Host().TouchHostKeys(std::span{multi_ep_keys}.subspan(2, 1));

    // Multi-State prompt where only State group 1 is on Disk and State group 2
    // is unpinned Host-only -> neither State sibling may be emitted as Disk-clean.
    const auto partial_disk_keys = cache.OnHostOnly(Prompt(1, 104));
    CopyToDisk(cache, std::span{partial_disk_keys}.first(2));

    // Multi-State prompt where State group 1 is on Disk and State group 2 is
    // PINNED on Host (not on Disk) -> State group 1 IS emitted alone.
    const auto pinned_sib_keys = cache.OnHostOnly(Prompt(1, 105));
    CopyToDisk(cache, std::span{pinned_sib_keys}.first(2));
    CacheBlockRef sib_pin = cache.coordinator.Store().Groups()[2].Index().Find(cache.host, pinned_sib_keys[2]);
    ASSERT_TRUE(sib_pin);

    // Additional Disk-clean prompt at a newer epoch.
    const auto clean_newer = cache.OnHostOnly(Prompt(2, 106));
    CopyToDisk(cache, clean_newer);

    // Independent eager reference matching original HostCopiesBeforeDirty.
    const CacheStore& store = cache.coordinator.Store();
    const BlockPool& host = *store.HostPool();
    const BlockPool& disk = *store.DiskPool();
    const auto eager_older = [](const HostCopyVictim& a, const HostCopyVictim& b) {
        return std::tuple{a.epoch, a.members.front().first, a.members.front().second.lcm_block_id,
                          a.members.front().second.slot_index} < std::tuple{b.epoch, b.members.front().first,
                                                                            b.members.front().second.lcm_block_id,
                                                                            b.members.front().second.slot_index};
    };
    const auto eager_disk_clean = [&]() {
        struct RankedDiskClean {
            HostCopyVictim victim;
            CacheEvictionCandidates::Candidate key;
        };
        std::vector<RankedDiskClean> ranked;
        std::unordered_set<CacheBlockLocation, CacheBlockLocationHash> seen;
        for (const auto& group : store.Groups()) {
            group.Index().ForEachEntry(host, [&](const CacheKey& key, const auto& entry) {
                if (entry.pinned || seen.contains(entry.location) || !group.Index().Contains(disk, key)) return;
                HostCopyVictim copy{entry.metadata.eviction.last_access_epoch, {{group.Id(), entry.location}}};
                PrefixCacheIndex::EvictionMetadata trigger_meta = entry.metadata.eviction;
                bool clean = true;
                if (store.GroupIsState(group.Id())) {
                    store.ForEachBoundaryKey(key, 0, [&](std::size_t g, const CacheKey& sibling) {
                        if (g == group.Id() || !store.GroupIsState(g)) return;
                        const auto other = store.Groups()[g].Index().Inspect(host, sibling);
                        if (!other || other->pinned) return;
                        if (!store.Groups()[g].Index().Contains(disk, sibling)) clean = false;
                        copy.members.emplace_back(static_cast<std::uint32_t>(g), other->location);
                        copy.epoch = std::max(copy.epoch, other->metadata.eviction.last_access_epoch);
                    });
                }
                if (!clean) return;
                for (const auto& [g, loc] : copy.members) seen.insert(loc);
                trigger_meta.last_access_epoch = copy.epoch;
                const CacheEvictionCandidates::Candidate cand = CacheEvictionCandidates::MakeCandidate(
                    store.Groups()[copy.members.front().first],
                    PrefixCacheIndex::EvictionCandidate{.location = copy.members.front().second,
                                                        .metadata = trigger_meta});
                ranked.push_back({std::move(copy), cand});
            });
        }
        std::ranges::sort(ranked, [](const RankedDiskClean& lhs, const RankedDiskClean& rhs) {
            return CacheEvictionCandidates::Before(lhs.key, rhs.key);
        });
        std::vector<HostCopyVictim> out;
        out.reserve(ranked.size());
        for (auto& item : ranked) out.push_back(std::move(item.victim));
        return out;
    };
    const auto eager_all = [&]() {
        struct Boundary {
            const BoundaryTree::Node* node;
            bool gap;
        };
        std::vector<Boundary> pending;
        for (auto* root = store.Boundaries().FirstRoot(); root != nullptr; root = root->next_sibling) {
            pending.push_back({root, false});
        }
        std::unordered_set<const BoundaryTree::Node*> dead;
        while (!pending.empty()) {
            const auto [node, ancestor_gap] = pending.back();
            pending.pop_back();
            const bool gap =
                ancestor_gap || (node->PendingHostStores() == 0 &&
                                 ((store.HasPrefixClosedGroups() && !node->HasClosedEntries()) ||
                                  (node->tail_tokens > 0 && !store.Boundaries().Tails().Contains(node->hash))));
            if (node->PendingHostStores() == 0 &&
                (gap || (store.NumStateGroups() > 0 && !node->HasCheckpointBoundaryInSubtree()))) {
                dead.insert(node);
            }
            for (auto* child = node->first_child; child != nullptr; child = child->next_sibling) {
                pending.push_back({child, gap});
            }
        }
        std::vector<HostCopyVictim> result;
        std::vector<HostCopyVictim> device_states;
        std::unordered_set<CacheBlockLocation, CacheBlockLocationHash> seen;
        for (const auto& group : store.Groups()) {
            group.Index().ForEachEntry(host, [&](const CacheKey& key, const auto& entry) {
                if (entry.pinned || seen.contains(entry.location) || key.namespace_id != kDefaultCacheNamespaceId)
                    return;
                const auto* node = store.Boundaries().Find(key.content_hash);
                const bool is_dead = node != nullptr && dead.contains(node);
                if (!is_dead && (!store.GroupIsState(group.Id()) || !group.Index().Contains(store.DevicePool(), key)))
                    return;
                HostCopyVictim copy{entry.metadata.eviction.last_access_epoch, {{group.Id(), entry.location}}};
                bool covered = true;
                if (store.GroupIsState(group.Id())) {
                    store.ForEachBoundaryKey(key, 0, [&](std::size_t g, const CacheKey& sibling) {
                        if (g == group.Id() || !store.GroupIsState(g)) return;
                        const auto other = store.Groups()[g].Index().Inspect(host, sibling);
                        if (!other || other->pinned) return;
                        covered =
                            covered && (is_dead || store.Groups()[g].Index().Contains(store.DevicePool(), sibling));
                        copy.members.emplace_back(static_cast<std::uint32_t>(g), other->location);
                        copy.epoch = std::max(copy.epoch, other->metadata.eviction.last_access_epoch);
                    });
                }
                if (!covered) return;
                for (const auto& [g, loc] : copy.members) seen.insert(loc);
                (is_dead ? result : device_states).push_back(std::move(copy));
            });
        }
        std::ranges::sort(result, eager_older);
        std::ranges::sort(device_states, eager_older);
        for (auto& copy : device_states) result.push_back(std::move(copy));
        VisitHostKvDuplicateCandidates(store, [&](const HostKvDuplicateCandidate& copy) {
            if (seen.insert(copy.location).second) result.push_back({0, {{copy.group_id, copy.location}}});
            return true;
        });
        for (auto& copy : eager_disk_clean()) {
            std::erase_if(copy.members, [&](const auto& member) { return seen.contains(member.second); });
            if (!copy.members.empty()) result.push_back(std::move(copy));
        }
        return result;
    };

    const auto got_all = HostCopiesBeforeDirty(store);
    const auto exp_all = eager_all();
    ASSERT_EQ(got_all.size(), exp_all.size());
    for (std::size_t i = 0; i < exp_all.size(); ++i) {
        EXPECT_EQ(got_all[i].epoch, exp_all[i].epoch) << "victim index " << i;
        EXPECT_EQ(got_all[i].members, exp_all[i].members) << "victim index " << i;
    }

    const auto got_disk = DiskCleanHostCopies(store);
    const auto exp_disk = eager_disk_clean();
    ASSERT_EQ(got_disk.size(), exp_disk.size());
    for (std::size_t i = 0; i < exp_disk.size(); ++i) {
        EXPECT_EQ(got_disk[i].epoch, exp_disk[i].epoch) << "disk-clean index " << i;
        EXPECT_EQ(got_disk[i].members, exp_disk[i].members) << "disk-clean index " << i;
    }
}

TEST(DiskTierTest, CleanReserveStatusTracksHostPinsAndDiskInvalidationInO1) {
    DiskConfig limits = Limits();
    limits.max_host_blocks = 8;
    limits.max_write_host_blocks = 8;
    limits.max_blocks_per_operation = 8;
    DiskTierCache cache(FullAndState(), /*disk_parents=*/16, limits, /*host_parents=*/3);

    // 2-page prompt fills all 3 Host parents (2 Full KV + 1 State) and is copied to Disk.
    const auto keys = cache.OnHostOnly(Prompt(2, 700));
    ASSERT_EQ(keys.size(), 3u);  // P0.KV, P1.KV, P1.State
    CopyToDisk(cache, keys);
    ASSERT_EQ(cache.host.NumEmptyLcmBlocks(), 0);
    EXPECT_TRUE(cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/3).meets_target);

    // Pinning ancestor P0.KV via Find() makes P0's parent dirty (stopping climb
    // below P0 so P1.KV and P1.State remain independently clean: 2/3 parents).
    {
        CacheBlockRef pin = cache.coordinator.Store().Groups()[0].Index().Find(cache.host, keys[0]);
        ASSERT_TRUE(pin);
        EXPECT_FALSE(cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/3).meets_target);
        EXPECT_TRUE(cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/2).meets_target);
    }
    // Dropping `pin` decrements the bound pinned counters in finishRelease and restores clean reserve immediately.
    EXPECT_TRUE(cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/3).meets_target);

    // Pinning leaf P1.KV via AcquireCleaningSource() blocks P0's subtree as
    // well as P1.KV and P1.State (0/3 clean parents).
    {
        auto src = cache.coordinator.Store().Groups()[0].Index().AcquireCleaningSource(cache.host, keys[1]);
        ASSERT_TRUE(src);
        EXPECT_FALSE(cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/1).meets_target);
    }
    EXPECT_TRUE(cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/3).meets_target);

    // Bulk Disk invalidation clears disk_common_by_parent and DiskHostPairs().
    cache.coordinator.Disk().InvalidateAll();
    EXPECT_FALSE(cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/1).meets_target);
}

}  // namespace
}  // namespace tokenspeed::test
