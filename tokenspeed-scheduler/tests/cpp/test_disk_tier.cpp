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
#include <cstddef>
#include <cstdint>
#include <memory_resource>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "cache/coordinator/cache_coordinator.h"
#include "cache/coordinator/gds_tiered.h"
#include "cache/core/block_pool.h"
#include "cache/prefix/prefix_hasher.h"
#include "cache/tier/disk_manager.h"
#include "cache/tier/peer_exports.h"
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

TEST(DiskTierTest, AFailedReadDropsTheDiskEntriesItRead) {
    DiskTierCache cache(FullOnly(), /*disk_parents=*/16);
    const Prompt prompt(2, 1);
    const std::vector<CacheKey> keys = cache.OnHostOnly(prompt);
    const DiskOperation write = cache.Clean(keys);
    cache.disks.Complete(cache::DiskDone{.op_id = write.op_id, .success = true});
    cache.EvictFromHost(keys);

    StorageLease read = cache.disks.StartRead(prompt.Prefix());
    ASSERT_TRUE(read);
    cache.disks.TakeCommands();
    cache.disks.Complete(cache::DiskDone{.op_id = read.OperationId(), .success = false});
    EXPECT_EQ(cache.HostHitTokens(prompt), 0);
    EXPECT_EQ(cache.coordinator.Disk().NumDiskCachedBlocks(), 0);
    EXPECT_EQ(cache.coordinator.Evictor().DiskEvictions().read_failure.blocks, 2u);
    EXPECT_EQ(cache.coordinator.Host().NumPinnedHostCachedBlocks(), 0) << "a failed read holds nothing";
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
    const CacheKey checkpoint = keys.back();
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
    EXPECT_TRUE(PeerExports::Matches(cache.coordinator, lookup, answer.num_tokens, answer.pages));

    // The hard pin holds the Disk blocks too, until the release.
    PeerExports exports{PeerConfig{.name = "holder",
                                   .incarnation = 1,
                                   .max_leases = 4,
                                   .soft_pin_us = 100,
                                   .hard_pin_us = 1000,
                                   .lookup_timeout_us = 100,
                                   .min_fetch_tokens = 1,
                                   .landing_tier = PeerLandingTier::kDevice,
                                   .max_host_landing_blocks = 0,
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

    void AckDisk(const DiskOperation& op, bool success) {
        ExecutionEvent event;
        event.With(cache::DiskDone{.op_id = op.op_id, .success = success});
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
    AckDisk(reads[0], /*success=*/false);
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
        EXPECT_TRUE(
            cache.coordinator.GetBoundaryEventStatus(CacheKey{.content_hash = ContentHash{h}}, 0).host_publishable);
    }

    // Evicting P3 State too makes all pages Disk-only and notifies every ancestor with kLowerTierResidency.
    observed.clear();
    cache.EvictFromHost(std::vector<CacheKey>{CacheKey{.group_id = 1, .content_hash = p3}});
    for (const auto& h : turn2.hashes) {
        const ContentHash ch{h};
        EXPECT_NE(std::ranges::find(observed, ch), observed.end());
        const auto st = cache.coordinator.GetBoundaryEventStatus(CacheKey{.content_hash = ch}, 0);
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
        EXPECT_TRUE(
            cache.coordinator.GetBoundaryEventStatus(CacheKey{.content_hash = ContentHash{h}}, 0).host_publishable);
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
                        .max_host_landing_blocks = 0,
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

TEST(DiskTierTest, SwaDiskOnlyBoundaryReportsDiskPublishable) {
    // Regression test for Fix #4a: when a non-replayable SWA group (e.g. DFLASH
    // draft) has been evicted from Host/Device to Disk while Full History stays
    // in Host RAM, GetBoundaryEventStatus must downgrade the boundary from
    // Host/Device to Disk publishable.
    std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kGrain},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 8,
         .sink_tokens = 2,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = kGrain},
    };
    DiskTierCache cache(specs, 16);
    const Prompt prompt(4, 103);
    const std::vector<CacheKey> keys = cache.OnHostOnly(prompt);
    cache.disks.Complete(cache::DiskDone{.op_id = cache.Clean(keys).op_id, .success = true});

    // Evict only SWA (group 1) from Host while keeping Full History (group 0) on Host.
    std::vector<CacheKey> swa_keys;
    for (const CacheKey& key : keys) {
        if (key.group_id == 1) swa_keys.push_back(key);
    }
    ASSERT_FALSE(swa_keys.empty());
    cache.EvictFromHost(swa_keys);

    const auto status =
        cache.coordinator.GetBoundaryEventStatus(CacheKey{.content_hash = ContentHash{prompt.hashes.back()}}, 0);
    EXPECT_FALSE(status.device_publishable);
    EXPECT_FALSE(status.host_publishable);
    EXPECT_TRUE(status.disk_publishable);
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
    const auto before = cache.coordinator.GetBoundaryEventStatus(CacheKey{.content_hash = tip_hash}, 0);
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
    const auto after = cache.coordinator.GetBoundaryEventStatus(CacheKey{.content_hash = tip_hash}, 0);
    EXPECT_FALSE(after.device_publishable);
    EXPECT_FALSE(after.host_publishable);
    EXPECT_TRUE(after.disk_publishable);
}

TEST(DiskTierTest, SwaDiskOnlyBoundaryWithStateRespectsHotterRamSubtree) {
    // Covers the `NumStateGroups() > 0` branch of `swa_disk_only` in
    // `CacheCoordinator::GetBoundaryEventStatus`: when SWA is Disk-only while
    // Full History and State remain in Host RAM, the boundary downgrades to
    // Disk publishable if no deeper child holds a RAM checkpoint, and stays
    // Host publishable when a deeper descendant holds a hotter RAM checkpoint.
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
    const auto tip_status =
        cache.coordinator.GetBoundaryEventStatus(CacheKey{.content_hash = ContentHash{prompt.hashes[2]}}, 0);
    EXPECT_FALSE(tip_status.device_publishable);
    EXPECT_FALSE(tip_status.host_publishable);
    EXPECT_TRUE(tip_status.disk_publishable);

    // At the middle boundary (page 1), page 2 still holds a State checkpoint in Host RAM,
    // so `HasRamCheckpointInProperSubtree()` is true and page 1 stays Host publishable.
    const auto mid_status =
        cache.coordinator.GetBoundaryEventStatus(CacheKey{.content_hash = ContentHash{prompt.hashes[1]}}, 0);
    EXPECT_FALSE(mid_status.device_publishable);
    EXPECT_TRUE(mid_status.host_publishable);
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
        if (gds) EXPECT_EQ(stats.host_clean_copies_released, 1u);
    }
}

TEST(DiskGdsTest, BlockPlacementReclaimsDeadEntriesBeforeCleanCopies) {
    for (bool gds : {false, true}) {
        for (bool whole : {false, true}) {
            for (bool gap : {false, true}) {
                SCOPED_TRACE(::testing::Message() << gds << ":" << whole << ":" << gap);
                DiskTierCache cache(FullAndState(), 32, GdsDiskLimits());
                if (gds) ConfigureDiskGds(cache);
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
                EXPECT_LT(std::ranges::count_if(dead, [&](const CacheKey& key) { return cache.OnHost(key); }),
                          dead_before);
                EXPECT_EQ(cache.coordinator.Store().GdsStats().host_watermark, 0);
            }
        }
    }
}

TEST(DiskGdsTest, BlockPlacementReclaimsDeviceCopiesBeforeCleanCopies) {
    for (bool gds : {false, true}) {
        for (bool whole : {false, true}) {
            SCOPED_TRACE(::testing::Message() << gds << ":" << whole);
            DiskTierCache cache(FullAndState(), 32, GdsDiskLimits());
            if (gds) ConfigureDiskGds(cache);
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
            EXPECT_EQ(cache.coordinator.Prober().ProbePromptPrefix(duplicate_prompt.Prefix()).device.num_common_tokens,
                      4);
            EXPECT_EQ(cache.coordinator.Store().GdsStats().host_watermark, 0);
            cache.coordinator.Free(device_tables);
        }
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

TEST(DiskGdsTest, CleaningVisitorStopsBeforeLaterCandidateExpansion) {
    DiskTierCache cache(FullAndState(), 32, GdsDiskLimits());
    // A merged HLD interval must not price KV blocks as the much larger State block.
    cache.coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Gds(PrefillCost{1, 0}, {0.01, 10}));
    cache.OnHostOnly(Prompt(4, 1));
    cache.OnHostOnly(Prompt(4, 2));
    std::vector<ContentHash> candidates;
    VisitGdsHostCleaningCandidates(cache.coordinator.Store(), [&](HostCleaningCandidate candidate) {
        candidates.push_back(candidate.hash);
        return true;
    });
    ASSERT_EQ(candidates.size(), 2u);
    std::vector<ContentHash> visited;
    VisitGdsHostCleaningCandidates(cache.coordinator.Store(), [&](HostCleaningCandidate candidate) {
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
}

TEST(DiskTierTest, LruCleanReserveDoesNotOvercountInteriorKvUnderDirtyCheckpointAfterAging) {
    DiskConfig limits = Limits();
    limits.max_host_blocks = 8;
    limits.max_write_host_blocks = 3;
    limits.max_blocks_per_operation = 8;
    DiskTierCache cache(FullAndState(), /*disk_parents=*/32, limits, /*host_parents=*/6);

    // Multi-turn chain: Turn 1 (P0..P2 + S2) clean on Disk; Turn 2 (P3 + S3)
    // dirty on Host. Evicting clean S2 leaves clean KV P0..P2 anchored under
    // dirty S3; those 3 KV parents cannot be cleanly evicted by planHostSegments.
    Prompt turn2(4, 30);
    Prompt turn1 = turn2;
    turn1.tokens.resize(3 * kGrain);
    turn1.hashes.resize(3);
    const auto t1_keys = cache.OnHostOnly(turn1);  // P0, P1, P2, S2 (4 blocks)
    auto t2_tables = cache.OnDevice(turn2);
    cache.coordinator.Free(t2_tables);
    const auto t2_keys = cache.DeviceKeys(turn2);
    for (const auto& key : {t2_keys[3], t2_keys[4]}) {
        CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(key.group_id, 0);
        ASSERT_TRUE(blk);
        cache.coordinator.Host().CacheHostBlock(blk, key, std::nullopt);
    }
    ASSERT_TRUE(cache.coordinator.ClearDeviceCache());
    CopyToDisk(cache, t1_keys);
    // Drop S2 alone (just as planHostSegments does when aged S2 is evicted).
    cache.EvictFromHost(std::span{t1_keys}.last(1));
    ASSERT_EQ(cache.host.NumEmptyLcmBlocks(), 1);  // 1 empty < target 3; P0..P2 clean under dirty S3

    cache.disks.StartCleaning();
    const auto writes = cache.disks.TakeCommands();
    ASSERT_EQ(writes.size(), 1u) << "clean KV P0..P2 under dirty S3 must not satisfy clean reserve";
    cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
    EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(t2_keys[3]));
    EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(t2_keys[4]));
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

TEST(DiskTierTest, LruDiskDependenciesPinOnlyRequiredRowsAndFallbackToPlaceableBranch) {
    // 1. 3-parent Disk filled with {KV1, State1, KV2}; Host holds {KV1, KV2, State2}
    //    (State1 Disk-only). State2 needs ONLY {KV1, KV2}, NOT earlier State1:
    //    cleaner must evict State1 and publish State2 cleanly.
    {
        DiskTierCache cache(FullAndState(), /*disk_parents=*/3, Limits());
        Prompt p2(2, 1);
        Prompt p1 = p2;
        p1.tokens.resize(kGrain);
        p1.hashes.resize(1);

        const auto p1_keys = cache.OnHostOnly(p1);  // KV1, State1
        auto p2_tables = cache.OnDevice(p2);
        cache.coordinator.Free(p2_tables);
        const auto p2_keys = cache.DeviceKeys(p2);  // KV1, KV2, State2
        for (const auto& key : {p2_keys[1], p2_keys[2]}) {
            CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(key.group_id, 0);
            ASSERT_TRUE(blk);
            cache.coordinator.Host().CacheHostBlock(blk, key, std::nullopt);
        }
        ASSERT_TRUE(cache.coordinator.ClearDeviceCache());

        const std::array<CacheKey, 3> disk_seed{p1_keys[0], p1_keys[1], p2_keys[1]};
        CopyToDisk(cache, disk_seed);                     // Disk full: KV1, State1, KV2
        cache.EvictFromHost(std::span{p1_keys}.last(1));  // State1 is Disk-only

        cache.disks.StartCleaning();
        const auto writes = cache.disks.TakeCommands();
        ASSERT_EQ(writes.size(), 1u) << "unrelated ancestor State1 must not be pinned during State2 placement";
        EXPECT_EQ(writes[0].group_ids, std::vector<std::uint32_t>{1});
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(p1_keys[1]));
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(p2_keys[0]));
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(p2_keys[1]));
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(p2_keys[2]));
    }

    // 2. Fallback to another placeable branch when the oldest candidate's
    //    closure cannot fit even its first row: 1-parent Disk holds Disk-only
    //    KV1, Host holds oldest dirty State1 (needs KV1 -> cannot fit 2 blocks
    //    in 1 parent) plus independent dirty Branch 2 (KV2 -> 1 block fits by
    //    evicting Disk-only KV1).
    {
        DiskConfig limits = Limits();
        limits.max_blocks_per_operation = 1;
        DiskTierCache cache(FullAndState(), /*disk_parents=*/1, limits);
        const auto b1 = cache.OnHostOnly(Prompt(1, 1));  // KV1, State1 (older)
        const auto b2 = cache.OnHostOnly(Prompt(1, 2));  // KV2, State2 (newer)
        CopyToDisk(cache, std::span{b1}.first(1));       // Disk holds KV1 (full)
        cache.EvictFromHost(std::span{b1}.first(1));     // KV1 is Disk-only (still pinned by State1)

        cache.disks.StartCleaning();
        const auto writes = cache.disks.TakeCommands();
        ASSERT_EQ(writes.size(), 1u) << "unplaceable first candidate must fall back to a placeable branch";
        EXPECT_EQ(writes[0].group_ids, std::vector<std::uint32_t>{0});
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(b2[0]));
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

TEST(DiskTierTest, LruDemotedSupersededSwaAncestorDoesNotBlockDescendantCleaning) {
    std::vector<CacheGroupSpec> specs = FullAndState();
    specs.push_back({.attn_kind = AttnKind::kSlidingWindow,
                     .sliding_window = 4,
                     .sink_tokens = 0,
                     .cache_blocks_per_lcm_block = 1,
                     .block_granularity = kGrain});
    DiskTierCache cache(specs, /*disk_parents=*/32, Limits());
    cache.coordinator.SetCheckpointDemotion(true);

    Prompt turn2(4, 77);  // 16 tokens: P0..P3; SWA window(16) needs ONLY P3
    Prompt turn1 = turn2;
    turn1.tokens.resize(2 * kGrain);
    turn1.hashes.resize(2);

    const auto t1_keys = cache.OnHostOnly(turn1);
    auto t2_tables = cache.OnDevice(turn2);
    cache.coordinator.Free(t2_tables);
    const auto t2_keys = cache.DeviceKeys(turn2);
    for (const auto& key : t2_keys) {
        if (!cache.OnHost(key)) {
            CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(key.group_id, 0);
            ASSERT_TRUE(blk);
            cache.coordinator.Host().CacheHostBlock(blk, key, std::nullopt);
        }
    }
    ASSERT_TRUE(cache.coordinator.ClearDeviceCache());

    // Demote Turn 1's superseded State + out-of-window SWA (just like
    // `demote_superseded_state_checkpoints`).
    const std::array<std::int32_t, 1> kept{16};
    const auto superseded = cache.coordinator.BoundaryCheckpointKeys(turn1.hashes, kept);
    ASSERT_GE(superseded.size(), 2u);
    ASSERT_GT(cache.coordinator.DemoteEntries(superseded, CacheCoordinator::DemotionCause::kSupersededCheckpoint), 0);

    cache.disks.StartCleaning();
    const auto writes = cache.disks.TakeCommands();
    ASSERT_EQ(writes.size(), 1u) << "demoted out-of-window SWA on ancestor must not block Turn 2 cleaning";
    cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
    // Turn 2's required Full KV (P0..P3), SWA (P3), and State (P3) all land on Disk;
    // Turn 1's demoted State and out-of-window SWA stay off Disk.
    for (const auto& key : t2_keys) {
        if (key.group_id == 0 || key.content_hash == ContentHash{turn2.hashes.back()}) {
            EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
        }
    }
    for (const auto& key : superseded) {
        EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
    }
    (void)t1_keys;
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

TEST(DiskTierTest, LruCleaningIdleSkipPreventsDroppedInflationAndTinyDiskPingPong) {
    // 1. Pinned Disk (`kept == 0`): repeated StartCleaning ticks must NOT
    //    inflate `DroppedCleanings()` until state changes (read completes).
    {
        DiskTierCache cache(FullOnly(), /*disk_parents=*/2);
        const Prompt first(2, 1);
        const Prompt second(2, 2);
        const auto first_keys = cache.OnHostOnly(first);
        const DiskOperation w1 = cache.Clean(first_keys);
        cache.disks.Complete(cache::DiskDone{.op_id = w1.op_id, .success = true});
        cache.EvictFromHost(first_keys);
        StorageLease read = cache.disks.StartRead(first.Prefix());
        ASSERT_TRUE(read);
        ASSERT_EQ(cache.disks.TakeCommands().size(), 1u);

        const auto second_keys = cache.OnHostOnly(second);
        for (int tick = 0; tick < 20; ++tick) {
            cache.disks.StartCleaning();
            EXPECT_TRUE(cache.disks.TakeCommands().empty());
        }
        EXPECT_EQ(cache.disks.DroppedCleanings(), 2u) << "idle skip must prevent per-tick dropped_cleanings inflation";

        // Completing the read unpins `first` on Disk while `read`'s Ready hold
        // keeps `first` pinned on Host (not cleanly evictable), waking cleaning
        // immediately so `second` replaces `first` on Disk.
        cache.disks.Complete(cache::DiskDone{.op_id = read.OperationId(), .success = true});
        cache.disks.StartCleaning();
        const auto w2 = cache.disks.TakeCommands();
        ASSERT_EQ(w2.size(), 1u);
        cache.disks.Complete(cache::DiskDone{.op_id = w2[0].op_id, .success = true});
        for (const auto& key : second_keys) EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
        read.reset();
    }

    // 2. Tiny Disk (`disk_parents < target`): once Disk saturates with
    //    Host-resident clean copies, idle Host ticks must NOT ping-pong
    //    evicting/re-writing Host entries; a Host mutation immediately resumes.
    {
        DiskConfig limits = Limits();
        limits.max_host_blocks = 8;
        limits.max_write_host_blocks = 4;  // target = 4 > disk_parents = 2
        limits.max_blocks_per_operation = 2;
        DiskTierCache cache(FullOnly(), /*disk_parents=*/2, limits, /*host_parents=*/6);
        const auto p1 = cache.OnHostOnly(Prompt(2, 1));
        const auto p2 = cache.OnHostOnly(Prompt(2, 2));
        const auto p3 = cache.OnHostOnly(Prompt(2, 3));  // Host full: 0 empty < target 4

        // Round 1 fills Disk with p1 (2 clean Host parents saturating the
        // 2-parent Disk); subsequent idle ticks must emit zero extra writes.
        for (int tick = 0; tick < 10; ++tick) {
            cache.disks.StartCleaning();
            const auto cmds = cache.disks.TakeCommands();
            for (const auto& cmd : cmds) {
                cache.disks.Complete(cache::DiskDone{.op_id = cmd.op_id, .success = true});
            }
        }
        EXPECT_EQ(cache.disks.WrittenBlocks(), 2u) << "saturated tiny Disk must stop after Round 1 without ping-pong";

        // Dropping clean p1 from Host leaves p1 Disk-only (empty = 2, clean = 0
        // < target 4) -> cleaning immediately resumes for p2.
        cache.EvictFromHost(p1);
        cache.disks.StartCleaning();
        const auto resumed = cache.disks.TakeCommands();
        ASSERT_EQ(resumed.size(), 1u);
        cache.disks.Complete(cache::DiskDone{.op_id = resumed[0].op_id, .success = true});
        for (const auto& key : p2) EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
        (void)p3;
    }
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

TEST(DiskTierTest, NormalDiskEvictingHostResidentDoesNotStallBelowWatermarkOrMidBranch) {
    // 1. 4 Host parents, 2 Disk parents, target 2, 1 row/op.
    //    Host holds independent roots A, B, C, D. Disk holds A and B; A and B
    //    are pinned on Host only (0 clean reserve). Cleaning C evicts A (raising
    //    reserve 0 -> 1); next tick must still clean D (replacing B, reserve -> 2).
    {
        DiskConfig limits = Limits();
        limits.max_host_blocks = 4;
        limits.max_write_host_blocks = 2;
        limits.max_blocks_per_operation = 1;
        DiskTierCache cache(FullOnly(), /*disk_parents=*/2, limits, /*host_parents=*/4);

        const auto a = cache.OnHostOnly(Prompt(1, 1));
        const auto b = cache.OnHostOnly(Prompt(1, 2));
        const auto c = cache.OnHostOnly(Prompt(1, 3));
        const auto d = cache.OnHostOnly(Prompt(1, 4));
        const std::array<CacheKey, 2> disk_seed{a[0], b[0]};
        CopyToDisk(cache, disk_seed);
        CacheBlockRef pin_a = cache.coordinator.Store().AcquireHostCachedBlock(a[0]);
        CacheBlockRef pin_b = cache.coordinator.Store().AcquireHostCachedBlock(b[0]);
        ASSERT_TRUE(pin_a && pin_b);

        // Op 1: cleans C by evicting Host-resident A.
        cache.disks.StartCleaning();
        const auto w1 = cache.disks.TakeCommands();
        ASSERT_EQ(w1.size(), 1u);
        cache.disks.Complete(cache::DiskDone{.op_id = w1[0].op_id, .success = true});
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(c[0]));
        EXPECT_GT(cache.coordinator.Evictor().DiskEvictions().lru.host_resident, 0u);

        // Op 2: must NOT stall after evicting Host-resident A; cleans D.
        cache.disks.StartCleaning();
        const auto w2 = cache.disks.TakeCommands();
        ASSERT_EQ(w2.size(), 1u) << "evicting Host-resident A must not stall cleaning D below watermark";
        cache.disks.Complete(cache::DiskDone{.op_id = w2[0].op_id, .success = true});
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(d[0]));
    }

    // 2. Mid-branch continuation on normal-sized Disk when Op 1 evicts a stale
    //    Host-resident Disk copy while Disk still has Disk-only capacity.
    {
        DiskConfig limits = Limits();
        limits.max_host_blocks = 8;
        limits.max_write_host_blocks = 4;
        limits.max_blocks_per_operation = 2;
        DiskTierCache cache(FullAndState(), /*disk_parents=*/8, limits, /*host_parents=*/10);

        const auto hot = cache.OnHostOnly(Prompt(1, 1));  // 2 blocks: KV, State (oldest on Disk, kept on Host)
        CopyToDisk(cache, hot);
        // Fill remaining 6 Disk parents with Disk-only entries.
        for (int i = 0; i < 3; ++i) {
            const auto cold = cache.OnHostOnly(Prompt(1, 10 + i));
            CopyToDisk(cache, cold);
            cache.EvictFromHost(cold);
        }
        // Touch `hot` on Host so `branch` is older on Host; fill Host so empty < target.
        const auto branch = cache.OnHostOnly(Prompt(4, 20));  // 5 blocks: P0..P3, S3
        const auto filler = cache.OnHostOnly(Prompt(2, 30));  // 3 blocks -> Host 10/10 full (0 empty)
        cache.coordinator.Host().TouchHostKeys(hot);

        // Complete all 3 ops needed to finish `branch` (2 + 2 + 1 blocks).
        for (int op = 0; op < 3; ++op) {
            cache.disks.StartCleaning();
            const auto cmds = cache.disks.TakeCommands();
            ASSERT_EQ(cmds.size(), 1u) << "mid-branch op " << op << " stalled after host_resident Disk eviction";
            cache.disks.Complete(cache::DiskDone{.op_id = cmds[0].op_id, .success = true});
        }
        for (const auto& key : branch) {
            EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
        }
        (void)filler;
    }
}

TEST(DiskTierTest, LruCleanReserveMatchesPlanHostSegmentsAcrossAllHybridTopologies) {
    // Topology 1: Dirty shared root P, older clean child A (KV_A, State_A = 2
    // parents, epoch 1), newer clean branch B (2 KV + State_B = 3 parents,
    // epoch 2), target = 3. Only A (2 parents) can be cleanly evicted because
    // after A leaves, B climbs into dirty P and fails kClean.
    {
        DiskConfig limits = Limits();
        limits.max_host_blocks = 6;
        limits.max_write_host_blocks = 3;
        limits.max_blocks_per_operation = 6;
        DiskTierCache cache(FullAndState(), /*disk_parents=*/16, limits, /*host_parents=*/6);

        Prompt branch_b(3, 1);  // P0, B1, B2, SB
        Prompt branch_a(2, 1);
        for (std::size_t i = kGrain; i < branch_a.tokens.size(); ++i) branch_a.tokens[i] += 700;
        {
            std::vector<std::span<const std::int32_t>> spans;
            for (std::int32_t p = 0; p < 2; ++p) spans.emplace_back(branch_a.tokens.data() + p * kGrain, kGrain);
            branch_a.hashes = ComputePrefixHashes(spans, "");
        }
        // Put A on Host first (older epoch), then B's suffix (newer epoch).
        const auto a_keys = cache.OnHostOnly(branch_a);  // P0, A1, SA (3 blocks)
        auto b_tables = cache.OnDevice(branch_b);
        cache.coordinator.Free(b_tables);
        const auto b_keys = cache.DeviceKeys(branch_b);  // P0, B1, B2, SB (4 blocks)
        for (const auto& key : {b_keys[1], b_keys[2], b_keys[3]}) {
            CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(key.group_id, 0);
            ASSERT_TRUE(blk);
            cache.coordinator.Host().CacheHostBlock(blk, key, std::nullopt);
        }
        ASSERT_TRUE(cache.coordinator.ClearDeviceCache());
        ASSERT_EQ(cache.host.NumEmptyLcmBlocks(), 0);  // 6 occupied: P0, A1, SA, B1, B2, SB

        // Clean A1, SA, B1, B2, SB to Disk, leaving ONLY shared root P0 dirty.
        const std::array<CacheKey, 5> clean_keys{a_keys[1], a_keys[2], b_keys[1], b_keys[2], b_keys[3]};
        CopyToDisk(cache, clean_keys);

        cache.disks.StartCleaning();
        const auto writes = cache.disks.TakeCommands();
        ASSERT_EQ(writes.size(), 1u) << "reserve must not count newer branch B under dirty shared parent P0";
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(a_keys[0]));

        // Real 3-parent placement must now succeed with 0 dirty LRU evictions.
        const auto placed = cache.PlaceSegment(3);
        ASSERT_EQ(placed.stats.allocated, 3u);
        EXPECT_EQ(cache.coordinator.Evictor().HostEvictions().lru.blocks, 0u);
    }

    // Topology 2: Interior checkpoint N1 (P0 dirty KV, S0 clean State, epoch 1)
    // -> N2 (P1, P2, S2 clean on Disk, epoch 2), target = 2. Once S0 leaves,
    // N2 climbs into dirty P0 and is rejected as kClean, so only 1 parent (S0)
    // is cleanly evictable and cleaning must repair dirty P0.
    {
        DiskConfig limits = Limits();
        limits.max_host_blocks = 6;
        limits.max_write_host_blocks = 2;
        limits.max_blocks_per_operation = 6;
        DiskTierCache cache(FullAndState(), /*disk_parents=*/16, limits, /*host_parents=*/5);

        Prompt n2(3, 5);
        Prompt n1 = n2;
        n1.tokens.resize(kGrain);
        n1.hashes.resize(1);
        const auto n1_keys = cache.OnHostOnly(n1);  // P0, S0 (2 blocks, epoch 1)
        auto n2_tables = cache.OnDevice(n2);
        cache.coordinator.Free(n2_tables);
        const auto n2_keys = cache.DeviceKeys(n2);  // P0, P1, P2, S2
        for (const auto& key : {n2_keys[1], n2_keys[2], n2_keys[3]}) {
            CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(key.group_id, 0);
            ASSERT_TRUE(blk);
            cache.coordinator.Host().CacheHostBlock(blk, key, std::nullopt);
        }
        ASSERT_TRUE(cache.coordinator.ClearDeviceCache());
        ASSERT_EQ(cache.host.NumEmptyLcmBlocks(), 0);
        // Clean S0, P1, P2, S2; leave P0 dirty.
        const std::array<CacheKey, 4> clean_keys{n1_keys[1], n2_keys[1], n2_keys[2], n2_keys[3]};
        CopyToDisk(cache, clean_keys);

        cache.disks.StartCleaning();
        const auto writes = cache.disks.TakeCommands();
        ASSERT_EQ(writes.size(), 1u) << "clean S0 at interior N1 must not shield dirty P0 from N2 climbing";
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(n1_keys[0]));

        const auto placed = cache.PlaceSegment(2);
        ASSERT_EQ(placed.stats.allocated, 2u);
        EXPECT_EQ(cache.coordinator.Evictor().HostEvictions().lru.blocks, 0u);
    }

    // Topology 3: Clean OnHost() ancestor A separated by non-Host B (Device-only)
    // from dirty Host checkpoint C. A has checkpoint_boundaries_in_subtree[kHost] > 0
    // and cannot be cleanly evicted by planHostSegments.
    {
        DiskConfig limits = Limits();
        limits.max_host_blocks = 4;
        limits.max_write_host_blocks = 1;
        limits.max_blocks_per_operation = 4;
        DiskTierCache cache(FullAndState(), /*disk_parents=*/16, limits, /*host_parents=*/3);

        Prompt p3(3, 9);  // A=P0, B=P1, C=P2+S2
        auto tables = cache.OnDevice(p3);
        cache.coordinator.Free(tables);
        const auto keys = cache.DeviceKeys(p3);  // P0, P1, P2, S2
        // Put A (P0) and C (P2, S2) on Host; leave B (P1) on Device only!
        for (const auto& key : {keys[0], keys[2], keys[3]}) {
            CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(key.group_id, 0);
            ASSERT_TRUE(blk);
            cache.coordinator.Host().CacheHostBlock(blk, key, std::nullopt);
        }
        // Keep only P1 on Device (drop P0, P2, S2 from Device so A is clean
        // on Disk+Host, B is Device-only, C is dirty Host-only).
        for (const auto& key : {keys[0], keys[2], keys[3]}) {
            const auto loc = cache.coordinator.Store().LocationOf(cache.device, key.group_id, key);
            ASSERT_TRUE(loc);
            ASSERT_TRUE(
                cache.coordinator.Evictor()
                    .EvictCachedBlockAlone(key.group_id, *loc, &CacheEvictor::DeviceEvictionStats::admission, nullptr)
                    .has_value());
        }
        CopyToDisk(cache, std::span{keys}.first(1));  // A clean on Disk; B on Device; C dirty on Host
        ASSERT_EQ(cache.host.NumEmptyLcmBlocks(), 0);

        // Even though A is a Host leaf on Disk, B is non-Host and C is a dirty
        // Host checkpoint under A, so A is NOT cleanly evictable (clean == 0 < 1).
        // Meanwhile split == 0 (P0 not on Device), so C cannot publish while B
        // is Device-only past split; clean reserve must still report 0 clean
        // parents.
        const auto report = cache.coordinator.Host().CleanReserveStatus(1);
        EXPECT_FALSE(report.meets_target) << "clean ancestor above non-Host gap and dirty checkpoint is not evictable";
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

TEST(DiskTierTest, FifthPlaceableCandidatePlacesOnNextTickWithoutPrematureIdleSkip) {
    // 10-parent Host pool, shared Disk-only root P on 1-parent Disk, 4 older
    // child checkpoints under P (each pins P and cannot fit in 1-parent Disk),
    // and a 5th newer independent branch B. With kMaxPlacementAttempts == 4,
    // Tick 1 rejects the first 4 candidates without installing idle_fingerprint_,
    // and Tick 2 places B by evicting Disk-only P.
    DiskConfig limits = Limits();
    limits.max_host_blocks = 8;
    limits.max_write_host_blocks = 8;
    limits.max_blocks_per_operation = 1;
    DiskTierCache cache(FullAndState(), /*disk_parents=*/1, limits, /*host_parents=*/10);

    Prompt root(1, 1);
    const auto root_keys = cache.OnHostOnly(root);  // P0, S0
    CopyToDisk(cache, std::span{root_keys}.first(1));
    cache.EvictFromHost(root_keys);  // P0 is Disk-only (still pinned by its 4 Host children)

    // Add 4 older child checkpoints under P0 (each adds 1 KV + 1 State = 8 parents).
    for (int i = 0; i < 4; ++i) {
        Prompt child(2, 1);
        for (std::size_t t = kGrain; t < child.tokens.size(); ++t) child.tokens[t] += 100 * (i + 1);
        std::vector<std::span<const std::int32_t>> spans;
        for (std::int32_t p = 0; p < 2; ++p) spans.emplace_back(child.tokens.data() + p * kGrain, kGrain);
        child.hashes = ComputePrefixHashes(spans, "");
        auto tables = cache.OnDevice(child);
        cache.coordinator.Free(tables);
        const auto ckeys = cache.DeviceKeys(child);  // P0, Ci, Si
        for (const auto& key : {ckeys[1], ckeys[2]}) {
            CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(key.group_id, 0);
            ASSERT_TRUE(blk);
            cache.coordinator.Host().CacheHostBlock(blk, key, std::nullopt);
        }
        ASSERT_TRUE(cache.coordinator.ClearDeviceCache());
    }
    // 5th newer independent branch B (2 parents: KV_B, State_B -> Host 11/11 full).
    const auto b_keys = cache.OnHostOnly(Prompt(1, 99));
    ASSERT_EQ(cache.host.NumEmptyLcmBlocks(), 0);

    // Tick 1 tries the 4 older children (all fail pinning P0) and stops at budget.
    cache.disks.StartCleaning();
    EXPECT_TRUE(cache.disks.TakeCommands().empty());

    // Tick 2 skips the 4 cached unplaceable tips and places B's first KV row.
    cache.disks.StartCleaning();
    const auto w2 = cache.disks.TakeCommands();
    ASSERT_EQ(w2.size(), 1u) << "5th placeable candidate must be reached on the next tick";
    cache.disks.Complete(cache::DiskDone{.op_id = w2[0].op_id, .success = true});
    EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(b_keys[0]));
}

TEST(DiskTierTest, LruBrokenShallowDiskTipFallsBackToHealthyDeeperDiskTip) {
    // Full KV with 2 blocks/page + 1 State group.
    // Root P0 (2 blocks) is dirty on Host only. Shallow 8-tok Disk checkpoint A
    // has State + 1 Full block (missing its 2nd Full block -> unresolvable).
    // Sibling 12-tok Disk checkpoint B is complete except for P0. Cleaner must
    // skip broken A and repair P0 for B.
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0}};
    DiskConfig limits = Limits();
    limits.max_host_blocks = 16;
    limits.max_write_host_blocks = 16;  // target = ceil(16/2) = 8 == host_parents
    DiskTierCache cache(specs, /*disk_parents=*/32, limits, /*host_parents=*/8);

    Prompt branch_a(2, 1);  // 8 tok: P0 (2 blks), A1 (2 blks), SA
    Prompt branch_b(3, 1);  // 12 tok: P0 (2 blks), B1 (2 blks), B2 (2 blks), SB
    for (std::size_t i = kGrain; i < branch_b.tokens.size(); ++i) branch_b.tokens[i] += 500;
    {
        std::vector<std::span<const std::int32_t>> spans;
        for (std::int32_t p = 0; p < 3; ++p) spans.emplace_back(branch_b.tokens.data() + p * kGrain, kGrain);
        branch_b.hashes = ComputePrefixHashes(spans, "");
    }

    const auto a_keys = cache.OnHostOnly(branch_a);  // [P0_0, P0_1, A1_0, A1_1, SA]
    ASSERT_EQ(a_keys.size(), 5u);
    auto b_tables = cache.OnDevice(branch_b);
    cache.coordinator.Free(b_tables);
    const auto b_keys = cache.DeviceKeys(branch_b);  // [P0_0, P0_1, B1_0, B1_1, B2_0, B2_1, SB]
    ASSERT_EQ(b_keys.size(), 7u);
    for (std::size_t i = 2; i < b_keys.size(); ++i) {
        CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(b_keys[i].group_id, 0);
        ASSERT_TRUE(blk);
        cache.coordinator.Host().CacheHostBlock(blk, b_keys[i], std::nullopt);
    }
    ASSERT_TRUE(cache.coordinator.ClearDeviceCache());

    // Put A's suffix (only A1_0 + SA, missing A1_1!) and B's complete suffix on Disk.
    const std::array<CacheKey, 7> disk_seed{a_keys[2], a_keys[4], b_keys[2], b_keys[3],
                                            b_keys[4], b_keys[5], b_keys[6]};
    CopyToDisk(cache, disk_seed);
    // Evict everything except dirty P0 from Host.
    cache.EvictFromHost(std::span{a_keys}.subspan(2));
    cache.EvictFromHost(std::span{b_keys}.subspan(2));

    cache.disks.StartCleaning();
    const auto writes = cache.disks.TakeCommands();
    ASSERT_EQ(writes.size(), 1u) << "broken shallow Disk tip A must not starve ancestor repair for healthy B";
    cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
    EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(a_keys[0]));
    EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(a_keys[1]));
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

TEST(DiskTierTest, PinTransitionsPendingReleaseMergeSessionAndDeadTail) {
    // 1. kPending set by releaseFromPeer() followed by local
    //    finishRelease() (2|kPending -> 1|kPending) must bump MutationVersion
    //    and wake cleaning out of idle_fingerprint_.
    {
        DiskTierCache cache(FullAndState(), /*disk_parents=*/16, Limits());
        const auto keys = cache.OnHostOnly(Prompt(1, 1));  // KV, State
        std::vector<CacheBlockRef> peer_pins{cache.coordinator.Store().AcquireHostCachedBlock(keys[1])};
        CacheBlockRef local_pin = cache.coordinator.Store().AcquireHostCachedBlock(keys[1]);
        ASSERT_TRUE(peer_pins[0] && local_pin);
        PeerPinRelease release(peer_pins);
        ASSERT_TRUE(release.Release());  // strong_count_: 3 -> 2 | kPending

        // Scan while local_pin still pins State -> records idle_fingerprint_.
        cache.disks.StartCleaning();
        EXPECT_TRUE(cache.disks.TakeCommands().empty());

        const std::uint64_t ver_before = cache.host.MutationVersion();
        local_pin.reset();  // finishRelease: 2 | kPending -> 1 | kPending
        EXPECT_GT(cache.host.MutationVersion(), ver_before)
            << "finishRelease with kPending set must bump Host MutationVersion";

        cache.disks.StartCleaning();
        const auto writes = cache.disks.TakeCommands();
        ASSERT_EQ(writes.size(), 1u) << "unpinning with kPending must wake cleaning";
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        release.Close();
        peer_pins.clear();
    }

    // 2. Direct peer unpin (2 -> 1 | kPending) without Close() must
    //    bump PeerUnpinVersion and wake cleaning immediately.
    {
        DiskTierCache cache(FullAndState(), /*disk_parents=*/16, Limits());
        const auto keys = cache.OnHostOnly(Prompt(1, 2));
        std::vector<CacheBlockRef> peer_pins{cache.coordinator.Store().AcquireHostCachedBlock(keys[1])};
        PeerPinRelease release(peer_pins);

        cache.disks.StartCleaning();
        EXPECT_TRUE(cache.disks.TakeCommands().empty());

        const std::uint64_t peer_ver_before = cache.host.PeerUnpinVersion();
        ASSERT_TRUE(release.Release());  // 2 -> 1 | kPending (no Close yet)
        EXPECT_GT(cache.host.PeerUnpinVersion(), peer_ver_before);

        cache.disks.StartCleaning();
        const auto writes = cache.disks.TakeCommands();
        ASSERT_EQ(writes.size(), 1u) << "releaseFromPeer must wake cleaning before PeerPinRelease::Close";
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        release.Close();
        peer_pins.clear();
    }

    // 3. GDS: Releasing a Device State pin must bump DevicePool
    //    MutationVersion and wake GDS cleaning out of idle_fingerprint_.
    {
        DiskTierCache cache(FullAndState(), /*disk_parents=*/16, GdsDiskLimits());
        ConfigureDiskGds(cache);
        const Prompt p(1, 3);
        auto tables = cache.OnDevice(p);
        cache.coordinator.Free(tables);
        const auto keys = cache.DeviceKeys(p);  // KV, State
        // Put KV on Host (dirty) while State stays on Device (pinned via Find).
        {
            CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(keys[0].group_id, 0);
            ASSERT_TRUE(blk);
            cache.coordinator.Host().CacheHostBlock(blk, keys[0], std::nullopt);
            const auto loc = cache.coordinator.Store().LocationOf(cache.device, keys[0].group_id, keys[0]);
            ASSERT_TRUE(loc);
            ASSERT_TRUE(cache.coordinator.Evictor()
                            .EvictCachedBlockAlone(keys[0].group_id, *loc,
                                                   &CacheEvictor::DeviceEvictionStats::admission, nullptr)
                            .has_value());
        }
        CacheBlockRef dev_state_pin = cache.coordinator.Store().Groups()[1].Index().Find(cache.device, keys[1]);
        ASSERT_TRUE(dev_state_pin);

        // Scan while Device State is pinned -> held_[u] = true -> records idle_fingerprint_.
        cache.disks.StartCleaning();
        EXPECT_TRUE(cache.disks.TakeCommands().empty());

        const std::uint64_t dev_ver_before = cache.device.MutationVersion();
        dev_state_pin.reset();
        EXPECT_GT(cache.device.MutationVersion(), dev_ver_before);

        cache.disks.StartCleaning();
        const auto writes = cache.disks.TakeCommands();
        ASSERT_EQ(writes.size(), 1u) << "releasing Device State pin must wake GDS cleaning";
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[0]));
    }

    // 4. PrefixCacheIndex::mergeSession clearing a demoted
    // 4. Same-epoch TouchExisting (mergeSession) clearing a demoted session
    //    must bump index MutationVersion without mutating Host pool version:
    //    hold the ancestor ref across both cleaning passes so `cache.host`
    //    MutationVersion is completely unchanged, and verify unpinned dirty
    //    descendant P1 wakes solely via index MutationVersion.
    {
        DiskTierCache cache(FullOnly(), /*disk_parents=*/16, Limits());
        const Prompt p(2, 4);
        auto tables = cache.OnDevice(p);
        cache.coordinator.Free(tables);
        const auto keys = cache.DeviceKeys(p);  // P0 (ancestor), P1 (descendant)
        ASSERT_EQ(keys.size(), 2u);
        auto& index = cache.coordinator.Store().Groups()[0].Index();
        const std::uint64_t orig_epoch = CacheCoordinatorTestAccess::NextAccessEpoch(cache.coordinator);

        auto session = std::make_shared<SessionCacheTag>();
        CacheBlockRef anc_ref = cache.coordinator.Host().AcquireHostBlock(keys[0].group_id, 0);
        CacheBlockRef desc_ref = cache.coordinator.Host().AcquireHostBlock(keys[1].group_id, 0);
        ASSERT_TRUE(anc_ref && desc_ref);
        index.Register(cache.host, anc_ref, keys[0], orig_epoch, 0, CacheBoundaryKind::kEndpoint, nullptr, session);
        index.Register(cache.host, desc_ref, keys[1], orig_epoch, 1, CacheBoundaryKind::kEndpoint, nullptr,
                       SessionCacheOwner{});
        ASSERT_TRUE(cache.coordinator.ClearDeviceCache());
        session->demoted = true;
        ASSERT_EQ(index.DemoteSessions(cache.host, {session.get()}), 0u);  // anc_ref pinned -> keeps orig_epoch > 0
        desc_ref.reset();  // P1 is unpinned dirty; anc_ref stays held across both passes

        cache.disks.StartCleaning();
        EXPECT_TRUE(cache.disks.TakeCommands().empty())
            << "demoted ancestor session must block descendant P1 and latch idle_fingerprint_";

        const std::uint64_t host_pool_ver_before = cache.host.MutationVersion();
        const std::uint64_t idx_ver_before = index.MutationVersion(cache.host);
        {
            const std::array<CacheKey, 1> karr{keys[0]};
            const std::array<CacheBlockRef, 1> barr{anc_ref};
            index.TouchExisting(cache.host, karr, barr, orig_epoch, SessionCacheOwner{});
        }
        EXPECT_EQ(cache.host.MutationVersion(), host_pool_ver_before)
            << "holding anc_ref across both passes must leave Host pool MutationVersion unchanged";
        EXPECT_GT(index.MutationVersion(cache.host), idx_ver_before)
            << "mergeSession clearing a demoted session must bump index MutationVersion";

        cache.disks.StartCleaning();
        const auto writes = cache.disks.TakeCommands();
        ASSERT_EQ(writes.size(), 1u) << "clearing demoted ancestor session must wake cleaning for descendant P1";
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[0]));
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[1]));
        anc_ref.reset();
    }

    // 5. Dead tail (published via LinkPublication, then evicted from TailTable
    //    by the per-prior cap while its Host blocks remain indexed) must hit
    //    resolve_branch's dead-tail filter and be skipped by LRU cleaning.
    {
        DiskTierCache cache(FullAndState(), /*disk_parents=*/32, Limits(), /*host_parents=*/64);
        // Publish a full page P0 so all tails share prior P0.
        Prompt base(1, 5);
        const auto base_keys = cache.OnHostOnly(base);
        CopyToDisk(cache, base_keys);

        // Publish TailTable::kMaxTailsPerPrior + 1 distinct 5-token tails under
        // P0 via CacheCompletedBlocks (so BoundaryTree::LinkPublication sets
        // boundary_tokens = kGrain + 1 and tail_tokens = 1), pinning tail 1's
        // Host blocks so its TailTable hint is evicted while its Host entries
        // stay indexed.
        std::vector<CacheKey> dead_tail_keys;
        std::vector<CacheBlockRef> dead_tail_pins;
        std::vector<CacheKey> live_tail_keys;
        for (std::int32_t extra = 1; extra <= TailTable::kMaxTailsPerPrior + 1; ++extra) {
            std::vector<std::int32_t> tokens = base.tokens;
            tokens.push_back(9000 + extra);  // 5 tokens -> tail_tokens = 1
            const std::span<const std::int32_t> tail_span(tokens.data() + kGrain, 1);
            const ContentHash tail_hash = HashPrefixPage(tail_span, ContentHash{base.hashes.back()});
            const TailPublication tail_pub{.tail_tokens = 1, .hash = tail_hash};
            std::vector<BlockTable> tables(cache.coordinator.NumGroups());
            ASSERT_TRUE(AdmitForTest(cache.coordinator, tables, static_cast<std::int32_t>(tokens.size())));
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

            const CacheKey kv_key{.group_id = 0, .content_hash = tail_hash, .page_offset = 0};
            const CacheKey st_key{.group_id = 1, .content_hash = tail_hash, .page_offset = 0};
            for (const CacheKey& k : {kv_key, st_key}) {
                CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(k.group_id, 0);
                ASSERT_TRUE(blk);
                cache.coordinator.Host().CacheHostBlock(blk, k, std::nullopt);
                if (extra == 1) {
                    dead_tail_keys.push_back(k);
                    dead_tail_pins.push_back(blk);
                } else {
                    live_tail_keys.push_back(k);
                }
            }
            cache.coordinator.Host().CacheHostTail(ContentHash{base.hashes.back()}, tail_pub);
            ASSERT_TRUE(cache.coordinator.ClearDeviceCache());
        }
        dead_tail_pins.clear();
        CopyToDisk(cache, live_tail_keys);

        ASSERT_EQ(dead_tail_keys.size(), 2u);
        const auto* dead_node = cache.coordinator.Store().Boundaries().Find(dead_tail_keys[0].content_hash);
        ASSERT_NE(dead_node, nullptr);
        ASSERT_EQ(dead_node->boundary_tokens, kGrain + 1) << "tail node must be linked by LinkPublication";
        ASSERT_EQ(dead_node->tail_tokens, 1);
        ASSERT_FALSE(cache.coordinator.Store().Boundaries().Tails().Contains(dead_node->hash));
        for (const auto& k : dead_tail_keys) {
            ASSERT_TRUE(cache.OnHost(k));
        }

        cache.disks.StartCleaning();
        EXPECT_TRUE(cache.disks.TakeCommands().empty()) << "dead tail whose hint left TailTable must not be cleaned";
        for (const auto& k : dead_tail_keys) {
            EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(k));
        }
    }
}

TEST(DiskTierTest, PackedPoolDiskSaturationPreventsPingPongAndAllowsDeviceDuplicateReplacement) {
    // 1. Packed pool (packing = 4, 1 Disk parent = 4 slots, target = 2):
    //    H1 (4/4) clean on Disk, H2 (4/4) dirty (epoch 2), H3 (1/4) dirty (epoch 3).
    //    Even with H3 unpinned, 1/4 + 4/4 > 1 Disk parent, so max achievable
    //    whole clean parents is still 1 -> Disk must report saturated (0 ping-pong).
    {
        std::vector<CacheGroupSpec> specs{
            {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = kGrain}};
        DiskConfig limits = Limits();
        limits.max_host_blocks = 12;
        limits.max_write_host_blocks = 8;
        limits.max_blocks_per_operation = 12;
        DiskTierCache cache(specs, /*disk_parents=*/1, limits, /*host_parents=*/3);

        const auto a = cache.OnHostOnly(Prompt(4, 1));  // fills H1 (4/4)
        const auto b = cache.OnHostOnly(Prompt(4, 2));  // fills H2 (4/4)
        const auto c = cache.OnHostOnly(Prompt(1, 3));  // partial H3 (1/4)
        CopyToDisk(cache, a);                           // Disk 4/4 full with H1

        const auto report = cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/2);
        EXPECT_FALSE(report.meets_target);
        EXPECT_TRUE(report.disk_saturated);
        cache.disks.StartCleaning();
        EXPECT_TRUE(cache.disks.TakeCommands().empty()) << "must not ping-pong 4/4 parents A <-> B";
        (void)b;
        (void)c;
    }

    // 2. Packed pool (packing = 2, 1 Disk parent = 2 slots, target = 2):
    //    H1 (2/2) clean on Disk, H2 (2/2) dirty, H3 (1/2) pinned dirty.
    //    Pinned H3 cannot count as cleanable; Disk must report saturated.
    {
        std::vector<CacheGroupSpec> specs{
            {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = kGrain}};
        DiskConfig limits = Limits();
        limits.max_host_blocks = 6;
        limits.max_write_host_blocks = 4;
        limits.max_blocks_per_operation = 6;
        DiskTierCache cache(specs, /*disk_parents=*/1, limits, /*host_parents=*/3);

        const auto a = cache.OnHostOnly(Prompt(2, 1));  // H1 (2/2)
        const auto b = cache.OnHostOnly(Prompt(2, 2));  // H2 (2/2)
        const auto c = cache.OnHostOnly(Prompt(1, 3));  // H3 (1/2)
        CopyToDisk(cache, a);
        CacheBlockRef pin_c = cache.coordinator.Store().AcquireHostCachedBlock(c[0]);
        ASSERT_TRUE(pin_c);

        cache.disks.StartCleaning();
        EXPECT_TRUE(cache.disks.TakeCommands().empty()) << "pinned sparse parent must not cause A <-> B ping-pong";
        (void)b;
    }

    // 3. False-positive saturation case: 2 Host parents, 1 Disk parent, target = 2.
    //    A lives on Host + Device + Disk (reclaimable via Device); B is dirty on Host.
    //    Disk must NOT report saturated: replacing Disk A with B lets Host reclaim
    //    A via Device and B via Disk, then stops cleanly.
    {
        DiskConfig limits = Limits();
        limits.max_host_blocks = 2;
        limits.max_write_host_blocks = 2;
        limits.max_blocks_per_operation = 2;
        DiskTierCache cache(FullOnly(), /*disk_parents=*/1, limits, /*host_parents=*/2);

        const auto b = cache.OnHostOnly(Prompt(1, 2));  // dirty on Host only
        const Prompt pa(1, 1);
        auto tables_a = cache.OnDevice(pa);
        cache.coordinator.Free(tables_a);
        const auto a = cache.DeviceKeys(pa);
        {
            CacheBlockRef h = cache.coordinator.Host().AcquireHostBlock(a[0].group_id, 0);
            ASSERT_TRUE(h);
            cache.coordinator.Host().CacheHostBlock(h, a[0], std::nullopt);
        }
        CopyToDisk(cache, a);  // A is on Host + Device + Disk

        const auto r1 = cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/2);
        EXPECT_FALSE(r1.meets_target);
        EXPECT_FALSE(r1.disk_saturated) << "Device-covered Disk copy A must remain an evictable Disk victim";

        cache.disks.StartCleaning();
        const auto writes = cache.disks.TakeCommands();
        ASSERT_EQ(writes.size(), 1u);
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(b[0]));
        EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(a[0]));

        // After B replaces A on Disk, Disk holds only Disk-dependent clean parent B -> saturated.
        cache.disks.StartCleaning();
        EXPECT_TRUE(cache.disks.TakeCommands().empty());
    }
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

TEST(DiskTierTest, CleanReserveCountsDiskCleanCheckpointAfterDeviceKvDuplicatePass) {
    // Full+State (packing = 1), 2-parent Host pool (full):
    // Checkpoint C has KV on Host + Device (NOT Disk) and State on Host + Disk
    // (NOT Device). planHostSegments removes the Device KV duplicate first via
    // VisitHostKvDuplicateCandidates and then reclaims clean State on its own;
    // CleanReserveStatus must count that 1 clean State parent.
    DiskConfig limits = Limits();
    limits.max_host_blocks = 2;
    limits.max_write_host_blocks = 1;
    limits.max_blocks_per_operation = 2;
    DiskTierCache cache(FullAndState(), /*disk_parents=*/4, limits, /*host_parents=*/2);

    const Prompt p(1, 1);
    auto tables = cache.OnDevice(p);
    cache.coordinator.Free(tables);
    const auto keys = cache.DeviceKeys(p);  // [KV, State]
    ASSERT_EQ(keys.size(), 2u);
    // Copy both KV and State to Host, then evict State from Device so Device
    // holds only KV while Disk holds only State.
    for (const auto& k : keys) {
        CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(k.group_id, 0);
        ASSERT_TRUE(blk);
        cache.coordinator.Host().CacheHostBlock(blk, k, std::nullopt);
    }
    const auto dev_st_loc = cache.coordinator.Store().LocationOf(cache.device, keys[1].group_id, keys[1]);
    ASSERT_TRUE(dev_st_loc);
    ASSERT_TRUE(cache.coordinator.Evictor().EvictCachedBlock(keys[1].group_id, *dev_st_loc,
                                                             &CacheEvictor::DeviceEvictionStats::admission, nullptr));
    CopyToDisk(cache, std::span<const CacheKey>(&keys[1], 1));

    EXPECT_TRUE(cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/1).meets_target)
        << "VisitHostKvDuplicateCandidates removes KV duplicate before expanding clean State";
}

TEST(DiskTierTest, DeviceSuppliedPrefixDuplicateOnDiskIsNotPinnedDuringPlacement) {
    // Full-only chain A -> B, 1 Disk parent, 2 Host parents:
    // A lives on Device AND on the sole Disk parent; B is dirty on Host only.
    // The recovery split is right after A (Device supplies A), so B's cleaning
    // must NOT pin Disk A and must replace Disk A with B while tracking A in
    // device_deps.
    DiskConfig limits = Limits();
    limits.max_host_blocks = 2;
    limits.max_write_host_blocks = 2;
    limits.max_blocks_per_operation = 2;
    DiskTierCache cache(FullOnly(), /*disk_parents=*/1, limits, /*host_parents=*/2);

    const Prompt chain(2, 1);  // A (page 0), B (page 1)
    auto tables = cache.OnDevice(chain);
    cache.coordinator.Free(tables);
    const auto keys = cache.DeviceKeys(chain);
    ASSERT_EQ(keys.size(), 2u);
    // Copy A to Disk, evict B from Device, put B on Host only.
    {
        CacheBlockRef h = cache.coordinator.Host().AcquireHostBlock(keys[0].group_id, 0);
        ASSERT_TRUE(h);
        cache.coordinator.Host().CacheHostBlock(h, keys[0], std::nullopt);
        h.reset();
        CopyToDisk(cache, std::span<const CacheKey>(&keys[0], 1));
        cache.EvictFromHost(std::span<const CacheKey>(&keys[0], 1));
    }
    {
        CacheBlockRef hb = cache.coordinator.Host().AcquireHostBlock(keys[1].group_id, 0);
        ASSERT_TRUE(hb);
        cache.coordinator.Host().CacheHostBlock(hb, keys[1], std::nullopt);
    }
    const auto dev_b_loc = cache.coordinator.Store().LocationOf(cache.device, keys[1].group_id, keys[1]);
    ASSERT_TRUE(dev_b_loc);
    ASSERT_TRUE(cache.coordinator.Evictor().EvictCachedBlock(keys[1].group_id, *dev_b_loc,
                                                             &CacheEvictor::DeviceEvictionStats::admission, nullptr));

    cache.disks.StartCleaning();
    const auto writes = cache.disks.TakeCommands();
    ASSERT_EQ(writes.size(), 1u) << "Device-supplied duplicate Disk A must not block placing B";
    cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
    EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[1]));
    EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[0]));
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

TEST(DiskTierTest, FullAndSwaInteriorDirtyPageFallsBackToDiskTipRepair) {
    // Full KV (group 0, grain 4) + SWA (group 1, grain 4, window 4, sink 0),
    // NumStateGroups() == 0, default min_clean_tokens = 0.
    // Prompt P0 -> P1 publishes {P0.Full, P1.Full, P1.SWA} (P0.SWA outside window).
    // With P1.Full and P1.SWA on Disk (Disk-only) and dirty P0.Full on Host,
    // resolve_branch(P0) fails (no P0.SWA) and must fall back to repairing
    // P0.Full under Disk tip P1.
    std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kGrain},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = kGrain,
         .sink_tokens = 0,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = kGrain},
    };
    DiskConfig limits = Limits();
    limits.max_host_blocks = 8;
    limits.max_write_host_blocks = 8;
    limits.max_blocks_per_operation = 8;
    DiskTierCache cache(specs, /*disk_parents=*/8, limits, /*host_parents=*/4);

    const auto keys = cache.OnHostOnly(Prompt(2, 1));
    std::optional<CacheKey> p0_full;
    std::vector<CacheKey> p1_keys;
    for (const auto& k : keys) {
        const auto* n = cache.coordinator.Store().Boundaries().Find(k.content_hash);
        ASSERT_NE(n, nullptr);
        if (n->boundary_tokens == kGrain && k.group_id == 0) {
            p0_full = k;
        } else if (n->boundary_tokens == 2 * kGrain) {
            p1_keys.push_back(k);
        } else {
            // Evict any P0.SWA if published so P0 alone is not a standalone boundary.
            cache.EvictFromHost(std::span<const CacheKey>(&k, 1));
        }
    }
    ASSERT_TRUE(p0_full.has_value());
    ASSERT_EQ(p1_keys.size(), 2u);
    CopyToDisk(cache, p1_keys);
    cache.EvictFromHost(p1_keys);

    cache.disks.StartCleaning();
    const auto writes = cache.disks.TakeCommands();
    ASSERT_EQ(writes.size(), 1u) << "dirty P0.Full lacking P0.SWA must fall back to Disk tip P1 repair";
    cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
    EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(*p0_full));
}

TEST(DiskTierTest, SwaMultiBlockPerPageRepairDeduplicatesByPageOffset) {
    // 4-token page, 2-token SWA blocks (per_page = 2), 7-token window, no sink,
    // min_clean_tokens = 8. Root A (4 tok) has dirty SWA[0] (aged out for B) and
    // dirty SWA[1] (required by Disk tip B at 8 tok). Enumerating SWA[0] first
    // must NOT suppress repairing SWA[1] under B.
    std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 7,
         .sink_tokens = 0,
         .cache_blocks_per_lcm_block = 2,
         .block_granularity = 2},
    };
    DiskConfig limits = Limits();
    limits.min_clean_tokens = 2 * kGrain;
    limits.max_host_blocks = 8;
    limits.max_write_host_blocks = 8;
    limits.max_blocks_per_operation = 8;
    DiskTierCache cache(specs, /*disk_parents=*/8, limits, /*host_parents=*/4);

    // Publish root A (4 tok -> A[0], A[1]) on Host, then extend to B (8 tok -> B[0], B[1])
    // and place B[0], B[1] on Disk (Disk-only).
    const Prompt pa(1, 1);
    const auto a_keys = cache.OnHostOnly(pa);
    ASSERT_EQ(a_keys.size(), 2u);

    const Prompt pb(2, 1);
    auto b_tables = cache.OnDevice(pb);
    cache.coordinator.Free(b_tables);
    const auto b_all = cache.DeviceKeys(pb);
    std::vector<CacheKey> b_tip_keys;
    for (const auto& k : b_all) {
        if (k.content_hash == ContentHash{pb.hashes[1]}) {
            CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(k.group_id, 0);
            ASSERT_TRUE(blk);
            cache.coordinator.Host().CacheHostBlock(blk, k, std::nullopt);
            b_tip_keys.push_back(k);
        }
    }
    ASSERT_TRUE(cache.coordinator.ClearDeviceCache());
    ASSERT_EQ(b_tip_keys.size(), 2u);
    CopyToDisk(cache, b_tip_keys);
    cache.EvictFromHost(b_tip_keys);

    cache.disks.StartCleaning();
    const auto writes = cache.disks.TakeCommands();
    ASSERT_EQ(writes.size(), 1u) << "aged-out SWA offset 0 must not suppress repairing required offset 1";
    cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
    EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(a_keys[0]));
    EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(a_keys[1]));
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

TEST(DiskTierTest, FailedEarlierBranchStillAccountsDroppedCleaningsWhenLaterBranchSucceeds) {
    // 1. Fail-first ordering: Branch A (A0 Disk-only -> A1 dirty) tries first,
    //    pins sole Disk parent A0, and fails row-0 placement (`!placed`);
    //    Branch B (1-page B0) then evicts A0 and places full -> delta == 1.
    {
        DiskConfig limits = Limits();
        limits.max_host_blocks = 4;
        limits.max_write_host_blocks = 4;
        limits.max_blocks_per_operation = 4;
        DiskTierCache cache(FullOnly(), /*disk_parents=*/1, limits, /*host_parents=*/4);

        const auto a = cache.OnHostOnly(Prompt(2, 1));  // A0, A1 (older -> fails first)
        const auto b = cache.OnHostOnly(Prompt(1, 2));  // B0 (newer -> succeeds)
        CopyToDisk(cache, std::span<const CacheKey>(&a[0], 1));
        cache.EvictFromHost(std::span<const CacheKey>(&a[0], 1));  // A0 is Disk-only

        const std::uint64_t dropped_before = cache.disks.DroppedCleanings();
        cache.disks.StartCleaning();
        const auto writes = cache.disks.TakeCommands();
        ASSERT_EQ(writes.size(), 1u);
        EXPECT_EQ(cache.disks.DroppedCleanings() - dropped_before, 1u);
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(b[0]));
    }

    // 2. Succeed-then-fail ordering: Branch B (1-page B0, older) places full
    //    into the sole Disk parent (`placed == true`, pinning the Disk parent
    //    as its write destination); Branch A (1-page A0, newer) then hits
    //    row-0 placement failure while `placed == true` -> exact same delta == 1.
    {
        DiskConfig limits = Limits();
        limits.max_host_blocks = 4;
        limits.max_write_host_blocks = 4;
        limits.max_blocks_per_operation = 4;
        DiskTierCache cache(FullOnly(), /*disk_parents=*/1, limits, /*host_parents=*/4);

        const auto b = cache.OnHostOnly(Prompt(1, 1));  // B0 (older -> succeeds full)
        const auto a = cache.OnHostOnly(Prompt(1, 2));  // A0 (newer -> fails after B placed)

        const std::uint64_t dropped_before = cache.disks.DroppedCleanings();
        cache.disks.StartCleaning();
        const auto writes = cache.disks.TakeCommands();
        ASSERT_EQ(writes.size(), 1u);
        EXPECT_EQ(cache.disks.DroppedCleanings() - dropped_before, 1u)
            << "DroppedCleanings must account for failed branch even after an earlier branch succeeded";
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(b[0]));
        EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(a[0]));
    }
}

TEST(DiskTierTest, PeerReleaseFromRefCountThreeBumpsPeerUnpinAndGdsSubsetBranchPlaces) {
    // 1. CacheBlockRef::releaseFromPeer() transitioning 3 -> 2|kPending (while
    //    another temporary ref is held) must still bump PeerUnpinVersion().
    {
        DiskTierCache cache(FullOnly(), /*disk_parents=*/4, Limits(), /*host_parents=*/4);
        const auto keys = cache.OnHostOnly(Prompt(1, 1));
        CacheBlockRef peer_ref = cache.coordinator.Store().AcquireHostCachedBlock(keys[0]);
        CacheBlockRef temp_ref = cache.coordinator.Store().AcquireHostCachedBlock(keys[0]);
        ASSERT_TRUE(peer_ref && temp_ref);  // strong_count == 3 (index + peer + temp)

        const std::uint64_t ver_before = cache.host.PeerUnpinVersion();
        std::vector<CacheBlockRef> pins;
        pins.push_back(std::move(peer_ref));
        PeerPinRelease peer_release(pins);
        ASSERT_TRUE(peer_release.Release());
        EXPECT_GT(cache.host.PeerUnpinVersion(), ver_before)
            << "peer release from strong_count == 3 must bump PeerUnpinVersion";
        temp_ref.reset();
        peer_release.Close();
    }

    // 2. GDS subset branch after unplaceable earlier branch still places:
    //    Full (packing=1) + State (packing=2), 2 Disk LCM parents:
    //    - P0 (2 pages, 8 tok): P0_0.KV, P0_1.KV (dirty on Host), P0.State (clean on Host & Disk).
    //    - A1 (3 pages, 12 tok): A1.KV (Disk-only, parent 0), A1.State (clean on Host & Disk).
    //    - Disk parent 0 (Full): holds A1.KV (1/1 full).
    //    - Disk parent 1 (State): holds P0.State and A1.State (2/2 full).
    //    In GDS ranking, A1 has lower score (benefit 4 / size 0.5 = 8) than P0
    //    (benefit 8 / size 0.5 = 16). Branch A1 needs dirty {P0_0.KV, P0_1.KV}
    //    and pins Disk deps {A1.KV (parent 0), A1.State (parent 1)} -> 0 evictable
    //    parents, fails placement. Branch P0 needs the exact same dirty keys
    //    (zero new keys beyond A1) but pins only {P0.State (parent 1)}, so it must
    //    NOT be skipped and must evict A1.KV from parent 0 to place P0_0.KV.
    {
        std::vector<CacheGroupSpec> specs{
            {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kGrain},
            {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 2, .block_granularity = 0},
        };
        DiskConfig limits = GdsDiskLimits();
        limits.max_host_blocks = 8;
        limits.max_write_host_blocks = 8;
        limits.max_blocks_per_operation = 8;
        DiskTierCache cache(specs, /*disk_parents=*/2, limits, /*host_parents=*/8);
        ConfigureDiskGds(cache);

        // Publish P0 (P0_0.KV, P0_1.KV, P0.State) on Host, then extend to A1 (A1.KV, A1.State).
        const auto p0_keys = cache.OnHostOnly(Prompt(2, 1));  // [P0_0.KV, P0_1.KV, P0.State]
        ASSERT_EQ(p0_keys.size(), 3u);
        const Prompt pa(3, 1);
        auto t = cache.OnDevice(pa);
        cache.coordinator.Free(t);
        const auto a_all = cache.DeviceKeys(pa);  // [P0_0.KV, P0_1.KV, A1.KV, A1.State]
        ASSERT_EQ(a_all.size(), 4u);
        std::vector<CacheKey> a1_keys{a_all[2], a_all[3]};
        for (const auto& k : a1_keys) {
            CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(k.group_id, 0);
            ASSERT_TRUE(blk);
            cache.coordinator.Host().CacheHostBlock(blk, k, std::nullopt);
        }
        ASSERT_TRUE(cache.coordinator.ClearDeviceCache());

        // Place P0.State, A1.State (together in Disk parent 1) and A1.KV (Disk parent 0).
        // Evict only A1.KV from Host so P0.State and A1.State give both P0 and A1
        // exclusive Host size > 0 while P0_0.KV and P0_1.KV remain dirty on Host.
        const std::array<CacheKey, 3> disk_keys{p0_keys[2], a1_keys[1], a1_keys[0]};
        CopyToDisk(cache, disk_keys);
        cache.EvictFromHost(std::span<const CacheKey>(&a1_keys[0], 1));
        auto held_host = HoldFreeHost(cache);

        cache.disks.StartCleaning();
        const auto writes = cache.disks.TakeCommands();
        ASSERT_EQ(writes.size(), 1u) << "GDS must still attempt subset branch P0 if superset branch A1 fails";
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(p0_keys[0]));
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(p0_keys[2]));
        EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(a1_keys[0]));
    }
}

TEST(DiskTierTest, CleanReserveLruRunsDeviceKvDuplicatePassWhenCandidatesEmptyOrDrained) {
    // 1. Initially empty `candidates`: hybrid model with Host State checkpoint
    //    S0 PINNED, while Host KV page KV0 is unpinned on Device + Host + Disk.
    //    CleanReserveStatus must still run VisitHostKvDuplicateCandidates and
    //    count KV0's whole clean parent.
    {
        DiskConfig limits = Limits();
        limits.max_host_blocks = 2;
        limits.max_write_host_blocks = 1;
        DiskTierCache cache(FullAndState(), /*disk_parents=*/4, limits, /*host_parents=*/2);

        const Prompt p(1, 1);
        auto tables = cache.OnDevice(p);
        cache.coordinator.Free(tables);
        const auto keys = cache.DeviceKeys(p);  // [KV0, S0]
        ASSERT_EQ(keys.size(), 2u);
        for (const auto& k : keys) {
            CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(k.group_id, 0);
            ASSERT_TRUE(blk);
            cache.coordinator.Host().CacheHostBlock(blk, k, std::nullopt);
        }
        CopyToDisk(cache, std::span<const CacheKey>(&keys[0], 1));
        CacheBlockRef pin_s0 = cache.coordinator.Store().AcquireHostCachedBlock(keys[1]);
        ASSERT_TRUE(pin_s0);

        EXPECT_TRUE(cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/1).meets_target)
            << "initially empty candidates must still invoke VisitHostKvDuplicateCandidates";
    }

    // 2. Drained `candidates` after lone `kDemoted` checkpoint whose pass-1
    //    duplicate scan deferred unheld Device KV duplicates: popping the lone
    //    kDemoted checkpoint empties `candidates`, and the loop must still run
    //    pass 2 for the unheld Device+Disk KV duplicate parent.
    {
        DiskConfig limits = Limits();
        limits.max_host_blocks = 4;
        limits.max_write_host_blocks = 2;
        DiskTierCache cache(FullAndState(), /*disk_parents=*/4, limits, /*host_parents=*/4);

        const Prompt p_base(1, 2);
        const Prompt p_child(2, 2);
        auto tables = cache.OnDevice(p_child);
        cache.coordinator.Free(tables);
        const auto ckeys = cache.DeviceKeys(p_child);  // [KV0, KV1, S1]
        auto base_tables = cache.OnDevice(p_base);
        cache.coordinator.Free(base_tables);
        const auto bkeys = cache.DeviceKeys(p_base);  // [KV0, S0]

        // Put KV0, KV1, S1, and demoted S0 on Host. Keep Device KV0 unheld.
        // Pin S1 on Host so KV0 still supports a pinned checkpoint when S0 pops.
        auto demoted_session = std::make_shared<SessionCacheTag>();
        for (const auto& k : ckeys) {
            CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(k.group_id, 0);
            ASSERT_TRUE(blk);
            cache.coordinator.Host().CacheHostBlock(blk, k, std::nullopt);
        }
        {
            auto& sindex = cache.coordinator.Store().Groups()[bkeys[1].group_id].Index();
            CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(bkeys[1].group_id, 0);
            ASSERT_TRUE(blk);
            sindex.Register(cache.host, blk, bkeys[1], CacheCoordinatorTestAccess::NextAccessEpoch(cache.coordinator),
                            0, CacheBoundaryKind::kEndpoint, nullptr, demoted_session);
            demoted_session->demoted = true;
            sindex.DemoteSessions(cache.host, {demoted_session.get()});
        }
        // Evict S0 from Device so S0 ranks kDemoted (not kCoveredByDevice).
        if (const auto dev_s0 = cache.coordinator.Store().LocationOf(cache.device, bkeys[1].group_id, bkeys[1])) {
            ASSERT_TRUE(cache.coordinator.Evictor().EvictCachedBlock(
                bkeys[1].group_id, *dev_s0, &CacheEvictor::DeviceEvictionStats::admission, nullptr));
        }
        // Put KV0 on Disk (unheld Device KV duplicate) and pin S1 on Host.
        CopyToDisk(cache, std::span<const CacheKey>(&ckeys[0], 1));
        CacheBlockRef pin_s1 = cache.coordinator.Store().AcquireHostCachedBlock(ckeys[2]);
        ASSERT_TRUE(pin_s1);

        EXPECT_TRUE(cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/1).meets_target)
            << "draining a lone kDemoted candidate must still run pass-2 unheld Device KV duplicates";
    }
}

TEST(DiskTierTest, DeviceCoveredHostEntriesDoNotPingPongAndGdsKeepsPastSplitDiskDependent) {
    // 1. LRU: A (Device+Host+Disk) and B (Device+Host dirty), disk_parents = 1
    //    < target = 2 -> must report disk_saturated and emit 0 writes (no A<->B).
    {
        DiskConfig limits = Limits();
        limits.max_host_blocks = 2;
        limits.max_write_host_blocks = 2;
        limits.max_blocks_per_operation = 2;
        DiskTierCache cache(FullOnly(), /*disk_parents=*/1, limits, /*host_parents=*/2);

        const Prompt pa(1, 1);
        const Prompt pb(1, 2);
        auto ta = cache.OnDevice(pa);
        cache.coordinator.Free(ta);
        auto tb = cache.OnDevice(pb);
        cache.coordinator.Free(tb);
        const auto ka = cache.DeviceKeys(pa);
        const auto kb = cache.DeviceKeys(pb);
        for (const auto& k : {ka[0], kb[0]}) {
            CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(k.group_id, 0);
            ASSERT_TRUE(blk);
            cache.coordinator.Host().CacheHostBlock(blk, k, std::nullopt);
        }
        CopyToDisk(cache, ka);

        const auto report = cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/2);
        EXPECT_FALSE(report.meets_target);
        EXPECT_TRUE(report.disk_saturated);
        for (int tick = 0; tick < 8; ++tick) {
            cache.disks.StartCleaning();
            EXPECT_TRUE(cache.disks.TakeCommands().empty()) << "must not ping-pong Device-covered A <-> B";
        }
    }

    // 2. GDS: P0 -> P1 where P0.KV is Host+Disk (NOT Device -> split == 0) and
    //    P1.KV is Device+Host+Disk (past split!). CleanReserveStatus must keep
    //    P1.KV in counted_disk_clean_parents.
    {
        DiskConfig limits = GdsDiskLimits();
        limits.max_host_blocks = 6;
        limits.max_write_host_blocks = 6;
        DiskTierCache cache(FullAndState(), /*disk_parents=*/3, limits, /*host_parents=*/6);
        ConfigureDiskGds(cache);

        const Prompt chain(2, 20);
        auto t = cache.OnDevice(chain);
        cache.coordinator.Free(t);
        const auto keys = cache.DeviceKeys(chain);  // [P0.KV, P1.KV, P1.State]
        ASSERT_EQ(keys.size(), 3u);
        for (const auto& k : keys) {
            CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(k.group_id, 0);
            ASSERT_TRUE(blk);
            cache.coordinator.Host().CacheHostBlock(blk, k, std::nullopt);
        }
        CopyToDisk(cache, keys);
        const auto dirty_other = cache.OnHostOnly(Prompt(2, 21));  // fills remaining 3 Host parents
        // Re-populate P1.KV on Device while removing P0.KV and P1.State from Device
        // so P1.KV sits past split == 0 on Device.
        t = cache.OnDevice(chain);
        cache.coordinator.Free(t);
        for (const CacheKey& k : {keys[0], keys[2]}) {
            const auto dev_loc = cache.coordinator.Store().LocationOf(cache.device, k.group_id, k);
            ASSERT_TRUE(dev_loc);
            ASSERT_TRUE(cache.coordinator.Evictor().EvictCachedBlock(
                k.group_id, *dev_loc, &CacheEvictor::DeviceEvictionStats::admission, nullptr));
        }

        const auto p1_host_loc = cache.coordinator.Store().LocationOf(cache.host, keys[1].group_id, keys[1]);
        ASSERT_TRUE(p1_host_loc);
        const auto report = cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/6);
        EXPECT_TRUE(report.counted_disk_clean_parents.contains(p1_host_loc->lcm_block_id))
            << "GDS entry past split must remain Disk-dependent";
        EXPECT_TRUE(report.disk_saturated);
        (void)dirty_other;
    }
}

TEST(DiskTierTest, MultiPageDirtyChainWithSparseTipDoesNotPingPongOrInflateDropped) {
    // FullOnly, packing = 4, disk_parents = 1 (4 Disk slots), host_parents = 4,
    // target = 2: H1 (4/4) clean on Disk; 6-page dirty chain B0..B5 spans
    // H2 (4/4), H3 (1/4), H4 (1/4). Truncating B0..B5 to [B0..B3] leaves H2
    // under dirty descendants B4, B5 (0 clean parents) -> must decline without
    // evicting H1, without ping-pong, and without inflating DroppedCleanings.
    std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = kGrain}};
    DiskConfig limits = Limits();
    limits.max_host_blocks = 12;
    limits.max_write_host_blocks = 8;  // target = 2
    limits.max_blocks_per_operation = 8;
    DiskTierCache cache(specs, /*disk_parents=*/1, limits, /*host_parents=*/4);

    const auto a = cache.OnHostOnly(Prompt(4, 1));  // H1 (4/4)
    CopyToDisk(cache, a);

    // Place B0..B3 in H2 (4/4), B4 in H3 (1/4), B5 in H4 (1/4).
    const Prompt b_chain(6, 2);
    auto tb = cache.OnDevice(b_chain);
    cache.coordinator.Free(tb);
    const auto b_keys = cache.DeviceKeys(b_chain);
    ASSERT_EQ(b_keys.size(), 6u);
    for (std::size_t idx = 0; idx < 4; ++idx) {
        CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(b_keys[idx].group_id, 0);
        ASSERT_TRUE(blk);
        cache.coordinator.Host().CacheHostBlock(blk, b_keys[idx], std::nullopt);
    }
    {
        CacheBlockRef b4 = cache.coordinator.Host().AcquireHostBlock(b_keys[4].group_id, 0);
        ASSERT_TRUE(b4);
        cache.coordinator.Host().CacheHostBlock(b4, b_keys[4], std::nullopt);
        std::vector<CacheBlockRef> fillers;
        for (int i = 0; i < 3; ++i) {
            fillers.push_back(cache.coordinator.Host().AcquireHostBlock(0, 0));
            ASSERT_TRUE(fillers.back());
        }
        CacheBlockRef b5 = cache.coordinator.Host().AcquireHostBlock(b_keys[5].group_id, 0);
        ASSERT_TRUE(b5);
        cache.coordinator.Host().CacheHostBlock(b5, b_keys[5], std::nullopt);
    }
    ASSERT_TRUE(cache.coordinator.ClearDeviceCache());

    for (int tick = 0; tick < 10; ++tick) {
        cache.disks.StartCleaning();
        EXPECT_TRUE(cache.disks.TakeCommands().empty())
            << "tick " << tick << " must not evict H1 for truncated dense prefix of B0..B5";
    }
    for (const auto& k : a) {
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(k));
    }
    EXPECT_EQ(cache.disks.DroppedCleanings(), 0u);
}

TEST(DiskTierTest, DeviceAndDiskRepairTipStaysPinnedDuringAncestorRepair) {
    // 1. KV-only (FullOnly, min_clean_tokens = 8, disk_parents = 1):
    //    P0 (4 tok) is on Device + Host (dirty); P1 (8 tok) is on Device + Disk
    //    (NOT Host). Repairing P0 under P1 must keep P1 pinned in disk_deps so
    //    placement cannot evict P1 to write P0.
    {
        DiskConfig limits = Limits();
        limits.min_clean_tokens = 8;
        limits.max_host_blocks = 2;
        limits.max_write_host_blocks = 2;
        DiskTierCache cache(FullOnly(), /*disk_parents=*/1, limits, /*host_parents=*/2);

        const Prompt chain(2, 1);
        auto t = cache.OnDevice(chain);
        cache.coordinator.Free(t);
        const auto keys = cache.DeviceKeys(chain);  // [P0, P1]
        for (const auto& k : keys) {
            CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(k.group_id, 0);
            ASSERT_TRUE(blk);
            cache.coordinator.Host().CacheHostBlock(blk, k, std::nullopt);
        }
        CopyToDisk(cache, std::span<const CacheKey>(&keys[1], 1));
        cache.EvictFromHost(std::span<const CacheKey>(&keys[1], 1));  // P1 on Device+Disk, P0 on Device+Host

        cache.disks.StartCleaning();
        EXPECT_TRUE(cache.disks.TakeCommands().empty())
            << "Device+Disk repair tip P1 must stay pinned and not be evicted by P0";
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[1]));
        EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[0]));
    }

    // 2. Hybrid (FullAndState, disk_parents = 2):
    //    P0.KV on Device + Host (dirty); P1.KV and P1.State on Device + Disk
    //    (NOT Host). Repairing P0.KV under P1 must keep P1.State pinned in
    //    disk_deps so placement cannot evict P1.State.
    {
        DiskConfig limits = Limits();
        limits.max_host_blocks = 4;
        limits.max_write_host_blocks = 4;
        DiskTierCache cache(FullAndState(), /*disk_parents=*/2, limits, /*host_parents=*/2);

        const Prompt chain(2, 2);
        auto t = cache.OnDevice(chain);
        cache.coordinator.Free(t);
        const auto keys = cache.DeviceKeys(chain);  // [P0.KV, P1.KV, P1.State]
        for (const auto& k : keys) {
            CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(k.group_id, 0);
            ASSERT_TRUE(blk);
            cache.coordinator.Host().CacheHostBlock(blk, k, std::nullopt);
        }
        const std::array<CacheKey, 2> tip_keys{keys[1], keys[2]};
        CopyToDisk(cache, tip_keys);
        cache.EvictFromHost(tip_keys);

        cache.disks.StartCleaning();
        EXPECT_TRUE(cache.disks.TakeCommands().empty())
            << "Device+Disk hybrid repair tip P1.State must stay pinned during placement";
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[1]));
        EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[2]));
    }
}

TEST(DiskTierTest, ResumedNonStateEpochZeroEntryIsCleanableInReserveCheck) {
    // FullOnly, disk_parents = 1, target = 2:
    // A is Device+Host+Disk (Device-covered victim); B is a Host-only non-State
    // KV entry whose session was demoted (setting last_access_epoch == 0 ==
    // kSupersededAccessEpoch) and then resumed (`session->demoted = false`).
    // CleanReserveStatus + StartCleaning must treat B as cleanable (not
    // disk_saturated) and replace A with B on Disk.
    DiskConfig limits = Limits();
    limits.max_host_blocks = 2;
    limits.max_write_host_blocks = 2;
    limits.max_blocks_per_operation = 2;
    DiskTierCache cache(FullOnly(), /*disk_parents=*/1, limits, /*host_parents=*/2);

    auto session = std::make_shared<SessionCacheTag>();
    auto& index = cache.coordinator.Store().Groups()[0].Index();
    const Prompt pb(1, 2);
    std::vector<CacheKey> kb;
    {
        auto tb = cache.OnDevice(pb);
        cache.coordinator.Free(tb);
        kb = cache.DeviceKeys(pb);
        ASSERT_EQ(kb.size(), 1u);
        CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(kb[0].group_id, 0);
        ASSERT_TRUE(blk);
        index.Register(cache.host, blk, kb[0], CacheCoordinatorTestAccess::NextAccessEpoch(cache.coordinator), 0,
                       CacheBoundaryKind::kEndpoint, nullptr, session);
        blk.reset();
        ASSERT_TRUE(cache.coordinator.ClearDeviceCache());
    }
    // Demote (sets non-State KV epoch to 0 == kSupersededAccessEpoch), then
    // resume the session without touching the entry.
    session->demoted = true;
    ASSERT_EQ(index.DemoteSessions(cache.host, {session.get()}), 1u);
    session->demoted = false;
    ASSERT_EQ(index.Inspect(cache.host, kb[0])->metadata.eviction.last_access_epoch,
              CacheStore::kSupersededAccessEpoch);

    const Prompt pa(1, 1);
    auto ta = cache.OnDevice(pa);
    cache.coordinator.Free(ta);
    const auto ka = cache.DeviceKeys(pa);
    {
        CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(ka[0].group_id, 0);
        ASSERT_TRUE(blk);
        cache.coordinator.Host().CacheHostBlock(blk, ka[0], std::nullopt);
    }
    CopyToDisk(cache, ka);  // A is on Device + Host + Disk

    cache.disks.StartCleaning();
    const auto cmds = cache.disks.TakeCommands();
    ASSERT_EQ(cmds.size(), 1u) << "resumed non-State KV at epoch 0 must remain cleanable";
    cache.disks.Complete(cache::DiskDone{.op_id = cmds[0].op_id, .success = true});
    EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(kb[0]));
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

TEST(DiskTierTest, LruHybridCleaningMatchesHostSegmentFirstStateLocationTieBreaker) {
    // Two State groups (group 1 and group 2) plus Full KV (group 0).
    // Create two dirty checkpoints A and B with identical State epoch and
    // boundary length where A's State parent IDs in group order are (3, 1) and
    // B's are (2, 4). planHostSegments ranks by first State group (2 < 3 -> B
    // first); LRU cleaning must pick B first too.
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kGrain},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    DiskConfig limits = Limits();
    limits.max_host_blocks = 8;
    limits.max_write_host_blocks = 8;
    limits.max_blocks_per_operation = 3;  // room for exactly 1 checkpoint (KV + State1 + State2)
    DiskTierCache cache(specs, /*disk_parents=*/8, limits, /*host_parents=*/8);

    const Prompt pa(1, 1);
    const Prompt pb(1, 2);
    auto ta = cache.OnDevice(pa);
    cache.coordinator.Free(ta);
    const auto ka = cache.DeviceKeys(pa);  // [KV_A, S1_A, S2_A]
    auto tb = cache.OnDevice(pb);
    cache.coordinator.Free(tb);
    const auto kb = cache.DeviceKeys(pb);  // [KV_B, S1_B, S2_B]
    ASSERT_EQ(ka.size(), 3u);
    ASSERT_EQ(kb.size(), 3u);

    // Allocate Host LCM parents in order 1, 2, 3, 4, 5, 6 so:
    //   S2_A -> parent 1, S1_B -> parent 2, S1_A -> parent 3, S2_B -> parent 4.
    const std::uint64_t tied_epoch = CacheCoordinatorTestAccess::NextAccessEpoch(cache.coordinator);
    auto reg_host = [&](const CacheKey& key) {
        CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(key.group_id, 0);
        EXPECT_TRUE(blk);
        const std::int32_t parent_id = blk->Location().lcm_block_id;
        cache.coordinator.Store().Groups()[key.group_id].Index().Register(
            cache.host, blk, key, tied_epoch, 0, CacheBoundaryKind::kEndpoint, nullptr, SessionCacheOwner{});
        return parent_id;
    };
    const std::int32_t p_s2_a = reg_host(ka[2]);
    const std::int32_t p_s1_b = reg_host(kb[1]);
    const std::int32_t p_s1_a = reg_host(ka[1]);
    const std::int32_t p_s2_b = reg_host(kb[2]);
    reg_host(ka[0]);
    reg_host(kb[0]);
    ASSERT_TRUE(cache.coordinator.ClearDeviceCache());
    ASSERT_LT(p_s2_a, p_s1_b);
    ASSERT_LT(p_s1_b, p_s1_a);
    ASSERT_LT(p_s1_a, p_s2_b);

    cache.disks.StartCleaning();
    const auto writes = cache.disks.TakeCommands();
    ASSERT_EQ(writes.size(), 1u);
    cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
    EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(kb[1]))
        << "cleaning must rank tied multi-State checkpoints by first State group location (B before A)";
    EXPECT_TRUE(cache.coordinator.Disk().ContainsDiskCachedBlock(kb[2]));
    EXPECT_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(ka[1]));
}

}  // namespace
}  // namespace tokenspeed::test
