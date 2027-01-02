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

#include <iostream>
#include "parameterized_test.h"
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include "scheduler_test.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <memory>
#include <memory_resource>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "cache/coordinator/cache_coordinator.h"
#include "cache/coordinator/recovery_route.h"
#include "cache/coordinator/gds_tiered.h"
#include "cache/coordinator/tier_eviction_planner.h"
#include "cache/core/block_pool.h"
#include "cache/prefix/prefix_hasher.h"
#include "cache/tier/cleaning_ticket_builder.h"
#include "cache/tier/disk_manager.h"
#include "cache/tier/peer_exports.h"
#include "cache/tier/peer_host_landings.h"
#include "cache/tier/transfer_manager.h"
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

TEST_CASE("DiskConfigTest.BoundsRowsPerOperation") {
    auto limits = Limits();
    limits.max_blocks_per_operation = 1 << 20;
    CHECK_NOTHROW(limits.Validate());
    for (const auto rows : {0, (1 << 20) + 1}) {
        limits.max_blocks_per_operation = rows;
        CHECK_THROWS_AS(limits.Validate(), std::invalid_argument);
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
        CHECK(AdmitForTest(coordinator, tables, static_cast<std::int32_t>(prompt.tokens.size())));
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
            CHECK(block);
            coordinator.Host().CacheHostBlock(block, key, std::nullopt);
        }
        CHECK(coordinator.ClearDeviceCache());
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
            REQUIRE(location);
            REQUIRE(coordinator.Evictor().EvictHostCachedBlock(key.group_id, *location,
                                                               &CacheEvictor::HostEvictionStats::lru));
        }
    }

    // Starts one cleaning write and returns it.
    DiskOperation Clean(std::span<const CacheKey> keys) {
        disks.QueueCleaning(keys);
        disks.StartCleaning();
        const std::vector<DiskOperation> commands = disks.TakeCommands();
        CHECK(commands.size() == 1u);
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
        REQUIRE(batch.allocated == 1u);
        const auto source = cache.coordinator.Store().Groups()[key.group_id].Index().Inspect(cache.host, key);
        REQUIRE(source);
        cache.coordinator.Disk().CacheDiskBlock(batch.blocks[0], key, source->metadata);
    }
}

TEST_CASE("DiskTierTest.CleaningWritesDirtyHostEntriesAndPublishesThemOnDisk") {
    DiskTierCache cache(FullOnly(), /*disk_parents=*/16);
    const Prompt prompt(4, 1);
    const std::vector<CacheKey> keys = cache.OnHostOnly(prompt);
    REQUIRE(keys.size() == 4u);

    const DiskOperation write = cache.Clean(keys);
    CHECK(write.kind == DiskOpKind::kWrite);
    REQUIRE(write.group_ids.size() == 4u);
    CHECK(std::ranges::all_of(write.host_blocks, [](std::int32_t block) { return block > 0; }));
    CHECK(std::ranges::all_of(write.disk_blocks, [](std::int32_t block) { return block > 0; }));
    // Nothing is on the Disk before every owner reports the write.
    CHECK_FALSE(std::ranges::any_of(
        keys, [&](const CacheKey& key) { return cache.coordinator.Disk().ContainsDiskCachedBlock(key); }));
    {
        INFO("the write holds its Host sources");
        CHECK(cache.coordinator.Host().NumPinnedHostCachedBlocks() == 4);
    }

    cache.disks.Complete(cache::DiskDone{.op_id = write.op_id, .success = true});
    {
        INFO("the Host entries stay, now clean");
        CHECK((std::ranges::all_of(keys, [&](const CacheKey& key) {
            return cache.coordinator.Disk().ContainsDiskCachedBlock(key) &&
                   cache.coordinator.Host().ContainsHostCachedBlock(key);
        })));
    }
    CHECK(cache.coordinator.Host().NumPinnedHostCachedBlocks() == 0);
    CHECK_FALSE(cache.disks.HasPending());
    CHECK(cache.disks.WrittenBlocks() == 4u);
    CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(cache.coordinator).empty());

    // A clean entry is not written again.
    cache.disks.QueueCleaning(keys);
    cache.disks.StartCleaning();
    CHECK(cache.disks.TakeCommands().empty());
}

TEST_CASE("DiskTierTest.CleaningAPageWritesTheDirtyPagesAboveItFirst") {
    DiskTierCache cache(FullOnly(), /*disk_parents=*/16);
    const Prompt prompt(4, 1);
    const std::vector<CacheKey> keys = cache.OnHostOnly(prompt);
    const DiskOperation write = cache.Clean(std::span{keys}.last(1));
    REQUIRE(write.group_ids.size() == 4u);
    cache.disks.Complete(cache::DiskDone{.op_id = write.op_id, .success = true});
    for (const CacheKey& key : keys) {
        CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
    }
}

TEST_CASE("DiskTierTest.AFailedWritePublishesNothing") {
    DiskTierCache cache(FullOnly(), /*disk_parents=*/16);
    const Prompt prompt(2, 1);
    const std::vector<CacheKey> keys = cache.OnHostOnly(prompt);
    const DiskOperation write = cache.Clean(keys);
    cache.disks.Complete(cache::DiskDone{.op_id = write.op_id, .success = false});
    CHECK(cache.coordinator.Disk().NumDiskCachedBlocks() == 0);
    {
        INFO("the unpublished Disk blocks go back");
        CHECK(cache.disk.NumOccupiedSlots() == 0);
    }
    CHECK(cache.disks.FailedWrites() == 1u);
}

TEST_CASE("DiskTierTest.APrefetchReadsACleanedPrefixTheHostDroppedBackIntoHost") {
    DiskTierCache cache(FullOnly(), /*disk_parents=*/16);
    const Prompt prompt(4, 1);
    const std::vector<CacheKey> keys = cache.OnHostOnly(prompt);
    const DiskOperation write = cache.Clean(keys);
    cache.disks.Complete(cache::DiskDone{.op_id = write.op_id, .success = true});
    cache.EvictFromHost(keys);
    REQUIRE(cache.HostHitTokens(prompt) == 0);

    StorageLease read = cache.disks.StartRead(prompt.Prefix());
    REQUIRE(read);
    const std::vector<DiskOperation> commands = cache.disks.TakeCommands();
    REQUIRE(commands.size() == 1u);
    CHECK(commands[0].kind == DiskOpKind::kRead);
    {
        INFO("the read's sources are the cleaned blocks");
        CHECK(commands[0].disk_blocks == write.disk_blocks);
    }
    {
        INFO("nothing is published before the read completes");
        CHECK(cache.HostHitTokens(prompt) == 0);
    }
    CHECK_FALSE(cache.disks.Completed(read.OperationId()));

    cache.disks.Complete(cache::DiskDone{.op_id = read.OperationId(), .success = true});
    CHECK(cache.disks.Completed(read.OperationId()));
    CHECK(cache.HostHitTokens(prompt) == 16);
    {
        INFO("the lease holds them for its request");
        CHECK(cache.coordinator.Host().NumPinnedHostCachedBlocks() == 4);
    }
    read.reset();
    CHECK(cache.coordinator.Host().NumPinnedHostCachedBlocks() == 0);
    CHECK_FALSE(cache.disks.HasPending());
    CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(cache.coordinator).empty());
}

TEST_CASE("DiskTierTest.APrefetchReadsOnlyWhatTheHostLacks") {
    DiskTierCache cache(FullOnly(), /*disk_parents=*/16);
    const Prompt prompt(4, 1);
    const std::vector<CacheKey> keys = cache.OnHostOnly(prompt);
    const DiskOperation write = cache.Clean(keys);
    cache.disks.Complete(cache::DiskDone{.op_id = write.op_id, .success = true});
    cache.EvictFromHost(std::span{keys}.last(2));
    REQUIRE(cache.HostHitTokens(prompt) == 8);

    StorageLease read = cache.disks.StartRead(prompt.Prefix());
    REQUIRE(read);
    const std::vector<DiskOperation> commands = cache.disks.TakeCommands();
    REQUIRE(commands.size() == 1u);
    CHECK(commands[0].group_ids.size() == 2u);
    cache.disks.Complete(cache::DiskDone{.op_id = read.OperationId(), .success = true});
    CHECK(cache.HostHitTokens(prompt) == 16);
}

TEST_CASE("DiskTierTest.AFailedReadDropsOnlyConfirmedUnreadableRows") {
    DiskTierCache cache(FullOnly(), /*disk_parents=*/16);
    const Prompt prompt(3, 1);
    const std::vector<CacheKey> keys = cache.OnHostOnly(prompt);
    CopyToDisk(cache, keys);
    cache.EvictFromHost(keys);

    // A cancelled operation or a caller error has no confirmed failed rows.
    {
        StorageLease read = cache.disks.StartRead(prompt.Prefix());
        REQUIRE(read);
        REQUIRE(cache.disks.TakeCommands().size() == 1u);
        cache.disks.Complete(cache::DiskDone{.op_id = read.OperationId(), .success = false});
        CHECK(cache.coordinator.Disk().NumDiskCachedBlocks() == 3);
        CHECK(cache.HostHitTokens(prompt) == 0);
    }

    StorageLease read = cache.disks.StartRead(prompt.Prefix());
    REQUIRE(read);
    auto commands = cache.disks.TakeCommands();
    REQUIRE(commands.size() == 1u);
    REQUIRE(commands.front().disk_blocks.size() == 3u);
    cache.disks.Complete(cache::DiskDone{.op_id = read.OperationId(), .success = false, .failed_rows = {1}});
    {
        INFO("a failed read publishes no Host rows");
        CHECK(cache.HostHitTokens(prompt) == 0);
    }
    CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[0]));
    CHECK_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[1]));
    CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[2]));
    CHECK(cache.coordinator.Evictor().DiskEvictions().read_failure.blocks == 1u);
    CHECK(cache.disks.NumHeldHostBlocks() == 0u);
}

TEST_CASE("DiskTierTest.DisablingDiskKeepsIssuedReadAndCleaningBlocksUntilCompletion") {
    DiskTierCache cache(FullOnly(), /*disk_parents=*/16);
    const Prompt prompt(3, 1);
    const auto keys = cache.OnHostOnly(prompt);
    CopyToDisk(cache, keys);
    cache.EvictFromHost(keys);
    StorageLease read = cache.disks.StartRead(prompt.Prefix());
    REQUIRE(read);
    REQUIRE(cache.disks.TakeCommands().size() == 1u);
    const Prompt other(2, 2);
    const auto other_keys = cache.OnHostOnly(other);
    const auto write = cache.Clean(other_keys);
    const auto held = cache.disks.NumHeldHostBlocks();
    const auto free_disk = cache.coordinator.Disk().NumFreeLcmBlocks();
    REQUIRE(held == keys.size() + other_keys.size());

    cache.disks.Disable();
    cache.disks.Disable();
    CHECK(cache.coordinator.Disk().NumDiskCachedBlocks() == 0);
    CHECK(cache.coordinator.Disk().NumFreeLcmBlocks() == free_disk);
    CHECK(cache.disks.NumHeldHostBlocks() == held);
    CHECK_FALSE(cache.disks.StartRead(prompt.Prefix()));
    cache.disks.QueueCleaning(other_keys);
    cache.disks.StartCleaning();
    CHECK(cache.disks.TakeCommands().empty());

    cache.disks.Complete(cache::DiskDone{.op_id = write.op_id, .success = true});
    {
        INFO("late writes cannot republish Disk");
        CHECK(cache.coordinator.Disk().NumDiskCachedBlocks() == 0);
    }
    CHECK(cache.disks.DroppedCleanings() == other_keys.size());
    CHECK(cache.disks.NumHeldHostBlocks() == keys.size());
    cache.disks.Complete(cache::DiskDone{.op_id = read.OperationId(), .success = true});
    CHECK(cache.disks.NumHeldHostBlocks() == 0u);
    CHECK(cache.coordinator.Disk().NumFreeLcmBlocks() == 16);
    CHECK(cache.HostHitTokens(prompt) == 0);
    {
        INFO("Host remains available");
        CHECK(cache.HostHitTokens(other) == 8);
    }
}

TEST_CASE("DiskTierTest.ARequestThatGivesUpBeforeTheReadIsIssuedWithdrawsIt") {
    DiskTierCache cache(FullOnly(), /*disk_parents=*/16);
    const Prompt prompt(2, 1);
    const std::vector<CacheKey> keys = cache.OnHostOnly(prompt);
    const DiskOperation write = cache.Clean(keys);
    cache.disks.Complete(cache::DiskDone{.op_id = write.op_id, .success = true});
    cache.EvictFromHost(keys);

    StorageLease read = cache.disks.StartRead(prompt.Prefix());
    REQUIRE(read);
    read.reset();
    CHECK(cache.disks.TakeCommands().empty());
    CHECK_FALSE(cache.disks.HasPending());
    CHECK(cache.coordinator.Disk().NumPinnedDiskCachedBlocks() == 0);
}

TEST_CASE("DiskTierTest.ARequestThatGivesUpWhileTheReadRunsKeepsItsBlocksUntilItRetires") {
    DiskTierCache cache(FullOnly(), /*disk_parents=*/16);
    const Prompt prompt(2, 1);
    const std::vector<CacheKey> keys = cache.OnHostOnly(prompt);
    const DiskOperation write = cache.Clean(keys);
    cache.disks.Complete(cache::DiskDone{.op_id = write.op_id, .success = true});
    cache.EvictFromHost(keys);

    StorageLease read = cache.disks.StartRead(prompt.Prefix());
    REQUIRE(read);
    const std::uint64_t id = read.OperationId();
    REQUIRE(cache.disks.TakeCommands().size() == 1u);
    read.reset();
    // The device may still write the destinations.
    CHECK(cache.disks.HasPending());
    CHECK(cache.disks.NumHeldHostBlocks() == 2u);
    cache.disks.Complete(cache::DiskDone{.op_id = id, .success = true});
    CHECK_FALSE(cache.disks.HasPending());
    {
        INFO("a read its request gave up publishes nothing");
        CHECK(cache.HostHitTokens(prompt) == 0);
    }
}

TEST_CASE("DiskTierTest.ADiskPlacementEvictsTheLeastRecentlyUsedEntries") {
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
        REQUIRE(first_host_pins.back());
    }
    const std::vector<CacheKey> second_keys = cache.OnHostOnly(second);
    const DiskOperation second_write = cache.Clean(second_keys);
    REQUIRE(second_write.group_ids.size() == 4u);
    cache.disks.Complete(cache::DiskDone{.op_id = second_write.op_id, .success = true});
    CHECK(cache.coordinator.Evictor().DiskEvictions().lru.blocks == 4u);
    {
        INFO("the first prompt's Host entries are dirty again");
        CHECK(cache.coordinator.Evictor().DiskEvictions().lru.host_resident == 4u);
    }
    for (const CacheKey& key : second_keys) {
        CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
    }
    CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(cache.coordinator).empty());
}

TEST_CASE("DiskTierTest.AnEntryAReadHoldsIsNotEvictedForCleaning") {
    DiskTierCache cache(FullOnly(), /*disk_parents=*/2);
    const Prompt first(2, 1);
    const Prompt second(2, 2);
    const std::vector<CacheKey> first_keys = cache.OnHostOnly(first);
    const DiskOperation first_write = cache.Clean(first_keys);
    cache.disks.Complete(cache::DiskDone{.op_id = first_write.op_id, .success = true});
    cache.EvictFromHost(first_keys);
    StorageLease read = cache.disks.StartRead(first.Prefix());
    REQUIRE(read);
    REQUIRE(cache.disks.TakeCommands().size() == 1u);

    const std::vector<CacheKey> second_keys = cache.OnHostOnly(second);
    cache.disks.QueueCleaning(second_keys);
    cache.disks.StartCleaning();
    {
        INFO("no Disk block is free of the read");
        CHECK(cache.disks.TakeCommands().empty());
    }
    CHECK(cache.disks.DroppedCleanings() == 2u);
    cache.disks.Complete(cache::DiskDone{.op_id = read.OperationId(), .success = true});
    CHECK(cache.HostHitTokens(first) == 8);
}

TEST_CASE("DiskTierTest.APageOnTheDiskKeepsTheHostPagesUnderItResumable") {
    DiskTierCache cache(FullOnly(), /*disk_parents=*/16);
    const Prompt prompt(4, 1);
    const std::vector<CacheKey> keys = cache.OnHostOnly(prompt);
    CopyToDisk(cache, std::span{keys}.first(1));
    // The Host drops the clean root page: on the Disk alone, it is no gap.
    cache.EvictFromHost(std::span{keys}.first(1));
    cache.coordinator.CollectDeadEntries();
    for (const CacheKey& key : std::span{keys}.subspan(1)) {
        CHECK(cache.coordinator.Host().ContainsHostCachedBlock(key));
    }
    // A prefetch brings the root page back; the prompt then resumes in full.
    StorageLease read = cache.disks.StartRead(prompt.Prefix());
    REQUIRE(read);
    const std::vector<DiskOperation> commands = cache.disks.TakeCommands();
    REQUIRE(commands.size() == 1u);
    CHECK(commands[0].group_ids.size() == 1u);
    cache.disks.Complete(cache::DiskDone{.op_id = read.OperationId(), .success = true});
    CHECK(cache.HostHitTokens(prompt) == 16);
}

TEST_CASE("DiskTierTest.APageNoTierHoldsStillLeavesTheHostPagesUnderItDead") {
    DiskTierCache cache(FullOnly(), /*disk_parents=*/16);
    const Prompt prompt(3, 1);
    const std::vector<CacheKey> keys = cache.OnHostOnly(prompt);
    cache.EvictFromHost(std::span{keys}.first(1));
    cache.coordinator.CollectDeadEntries();
    CHECK(cache.coordinator.Host().NumHostCachedBlocks() == 0);
}

TEST_CASE("DiskTierTest.AStateCheckpointIsCleanedWithItsHistoryAndPrefetchedWithIt") {
    DiskTierCache cache(FullAndState(), /*disk_parents=*/16);
    const Prompt prompt(3, 1);
    const std::vector<CacheKey> keys = cache.OnHostOnly(prompt);
    {
        INFO("three pages and the checkpoint at the prompt end");
        REQUIRE(keys.size() == 4u);
    }
    REQUIRE(cache.HostHitTokens(prompt) == 12);

    // Cleaning the checkpoint takes the pages under it along.
    const CacheKey& checkpoint = keys.back();
    REQUIRE(checkpoint.group_id == 1u);
    const DiskOperation write = cache.Clean(std::span{&checkpoint, 1});
    CHECK(write.group_ids.size() == 4u);
    cache.disks.Complete(cache::DiskDone{.op_id = write.op_id, .success = true});
    cache.EvictFromHost(keys);
    REQUIRE(cache.HostHitTokens(prompt) == 0);

    StorageLease read = cache.disks.StartRead(prompt.Prefix());
    REQUIRE(read);
    const std::vector<DiskOperation> commands = cache.disks.TakeCommands();
    REQUIRE(commands.size() == 1u);
    CHECK(commands[0].group_ids.size() == 4u);
    cache.disks.Complete(cache::DiskDone{.op_id = read.OperationId(), .success = true});
    {
        INFO("the checkpoint resumes the prompt end");
        CHECK(cache.HostHitTokens(prompt) == 12);
    }
    CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(cache.coordinator).empty());
}

// A Host placement drops clean entries -- the Disk holds them too -- before
// dirty ones, whatever their age (docs/rfcs/0006-disk-tier.md, Invariant 3).
TEST_CASE("DiskTierTest.AWriteBackPlacementDropsANewerCleanPageBeforeAnOlderDirtyOne") {
    DiskTierCache cache(FullOnly(), /*disk_parents=*/16, Limits(), /*host_parents=*/4);
    const std::vector<CacheKey> dirty = cache.OnHostOnly(Prompt(2, 1));
    const std::vector<CacheKey> clean = cache.OnHostOnly(Prompt(2, 2));
    CopyToDisk(cache, clean);
    REQUIRE(cache.coordinator.Host().NumFreeLcmBlocks() == 0);

    const HostCache::HostAllocationBatch batch = cache.PlaceSegment(1);
    CHECK(batch.stats.allocated == 1u);
    {
        INFO("the clean leaf leaves, though it is the newest");
        CHECK_FALSE(cache.OnHost(clean[1]));
    }
    CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(clean[1]));
    CHECK(cache.OnHost(clean[0]));
    {
        INFO("no dirty entry is lost while a clean one can make room");
        CHECK(std::ranges::all_of(dirty, [&](const CacheKey& key) { return cache.OnHost(key); }));
    }
    CHECK(cache.coordinator.Evictor().HostEvictions().clean.blocks == 1u);
    CHECK(cache.coordinator.Evictor().HostEvictions().lru.blocks == 0u);
    CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(cache.coordinator).empty());
}

TEST_CASE("DiskTierTest.AWriteBackPlacementDropsACleanCheckpointWithItsHistoryBeforeADirtyOne") {
    DiskTierCache cache(FullAndState(), /*disk_parents=*/16, Limits(), /*host_parents=*/8);
    const std::vector<CacheKey> dirty = cache.OnHostOnly(Prompt(3, 1));
    const std::vector<CacheKey> clean = cache.OnHostOnly(Prompt(3, 2));
    {
        INFO("three pages and the checkpoint at the prompt end");
        REQUIRE(clean.size() == 4u);
    }
    CopyToDisk(cache, clean);
    REQUIRE(cache.coordinator.Host().NumFreeLcmBlocks() == 0);

    CHECK(cache.PlaceSegment(1).stats.allocated == 1u);
    CHECK(std::ranges::none_of(clean, [&](const CacheKey& key) { return cache.OnHost(key); }));
    CHECK(std::ranges::all_of(dirty, [&](const CacheKey& key) { return cache.OnHost(key); }));
    CHECK(cache.coordinator.Evictor().HostEvictions().clean.blocks == 4u);
    CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(cache.coordinator).empty());
}

// A checkpoint whose State the Disk holds still ranks as dirty when the
// victim it becomes would take a Host page the Disk lacks.
TEST_CASE("DiskTierTest.ACleanCheckpointAboveADirtyPageRanksAsDirty") {
    DiskTierCache cache(FullAndState(), /*disk_parents=*/16, Limits(), /*host_parents=*/8);
    const std::vector<CacheKey> older = cache.OnHostOnly(Prompt(3, 1));
    const std::vector<CacheKey> newer = cache.OnHostOnly(Prompt(3, 2));
    CopyToDisk(cache, newer);
    // The newer prompt's root page is dirty again; its checkpoint is not.
    REQUIRE(cache.coordinator.Disk().DropUnreadableEntry(newer[0]));
    REQUIRE(cache.coordinator.Disk().ContainsDiskCachedBlock(newer.back()));

    CHECK(cache.PlaceSegment(1).stats.allocated == 1u);
    {
        INFO("taking the newer checkpoint would take its dirty root page along");
        CHECK(std::ranges::all_of(newer, [&](const CacheKey& key) { return cache.OnHost(key); }));
    }
    {
        INFO("the older checkpoint leaves first, by recency");
        CHECK(std::ranges::none_of(older, [&](const CacheKey& key) { return cache.OnHost(key); }));
    }
    CHECK(cache.coordinator.Evictor().HostEvictions().clean.blocks == 0u);
    CHECK(cache.coordinator.Evictor().HostEvictions().lru.blocks == 4u);
    CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(cache.coordinator).empty());
}

// A holder lists, for a peer, each page from the fastest tier holding it;
// its Disk pages are pushed (docs/rfcs/0006-disk-tier.md, Peer sharing).
TEST_CASE("DiskTierTest.APeerListingNamesEachPageFromTheFastestTierHoldingIt") {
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
    {
        INFO("the Disk extends the Host's two pages");
        CHECK(answer.num_tokens == 16);
    }
    REQUIRE(answer.pages.size() == 4u);
    for (std::int32_t slot = 0; slot < 4; ++slot) {
        CHECK(answer.pages[static_cast<std::size_t>(slot)].slot == slot);
        CHECK(answer.pages[static_cast<std::size_t>(slot)].tier == (slot < 2 ? CacheTier::kHost : CacheTier::kDisk));
    }
    {
        INFO("a Disk page names its Disk block");
        CHECK(answer.pages[2].block_id == write.disk_blocks[2]);
    }
    REQUIRE(answer.pages[2].slot_gen > 0u);
    CHECK(answer.pages[2].slot_gen != answer.pages[3].slot_gen);
    auto stale = answer;
    --stale.pages[2].slot_gen;

    // The hard pin holds the Disk blocks too, until the release.
    PeerExports exports{PeerConfig{.name = "holder",
                                   .incarnation = 1,
                                   .max_leases = 4,
                                   .lookup_timeout_us = 100,
                                   .min_fetch_tokens = 1,
                                   .landing_tier = PeerLandingTier::kDevice,
                                   .max_host_landing_bytes = 0,
                                   .host_ready_timeout_us = 0}};
    CHECK_FALSE(exports.Pin(cache.coordinator, lookup, stale));
    CHECK(cache.coordinator.Host().NumPinnedHostCachedBlocks() == 0);
    CHECK(cache.coordinator.Disk().NumPinnedDiskCachedBlocks() == 0);
    REQUIRE(exports.Pin(cache.coordinator, lookup, answer));
    CHECK(cache.coordinator.Disk().NumPinnedDiskCachedBlocks() == 2);
    CHECK(cache.coordinator.Host().NumPinnedHostCachedBlocks() == 2);
    exports.Release(lookup.lease);
    CHECK(cache.coordinator.Host().NumPinnedHostCachedBlocks() == 0);
    CHECK(cache.coordinator.Disk().NumPinnedDiskCachedBlocks() == 0);
}

TEST_CASE("DiskTierTest.APeerListingWithoutADiskGainIsTheDeviceAndHostOne") {
    DiskTierCache cache(FullAndState(), /*disk_parents=*/16);
    const Prompt prompt(3, 1);
    cache.OnHostOnly(prompt);
    const cache::PeerLookup lookup{.lease = {.reader = "reader", .id = 1},
                                   .prefix_hashes = prompt.hashes,
                                   .tokens = prompt.tokens,
                                   .max_tokens = static_cast<std::int32_t>(prompt.tokens.size())};
    const PeerAnswer answer = PeerExports::AnswerLookup(cache.coordinator, lookup, /*include_disk=*/true);
    CHECK(answer.num_tokens == 12);
    CHECK(std::ranges::none_of(answer.pages, [](const PeerPage& page) { return page.tier == CacheTier::kDisk; }));
}

TEST_CASE("DiskTierTest.AClearDropsTheDiskTierWithTheOthers") {
    DiskTierCache cache(FullAndState(), /*disk_parents=*/16);
    const Prompt prompt(2, 1);
    const std::vector<CacheKey> keys = cache.OnHostOnly(prompt);
    const DiskOperation write = cache.Clean(keys);
    cache.disks.Complete(cache::DiskDone{.op_id = write.op_id, .success = true});
    REQUIRE(cache.coordinator.Disk().NumDiskCachedBlocks() > 0);
    REQUIRE(cache.coordinator.CacheIsClearable(/*include_host=*/true));
    REQUIRE(cache.coordinator.ClearCache());
    CHECK(cache.coordinator.Disk().NumDiskCachedBlocks() == 0);
    CHECK(cache.coordinator.Store().Boundaries().Size() == 0u);
}

TEST_CASE("DiskTierTest.AHeldDiskEntryRefusesAClear") {
    DiskTierCache cache(FullOnly(), /*disk_parents=*/16);
    const Prompt prompt(2, 1);
    const std::vector<CacheKey> keys = cache.OnHostOnly(prompt);
    const DiskOperation write = cache.Clean(keys);
    cache.disks.Complete(cache::DiskDone{.op_id = write.op_id, .success = true});
    cache.EvictFromHost(keys);
    StorageLease read = cache.disks.StartRead(prompt.Prefix());
    REQUIRE(read);
    CHECK_FALSE(cache.coordinator.CacheIsClearable(/*include_host=*/true));
    CHECK_FALSE(cache.coordinator.ClearCache());
}

TEST_CASE("DiskTierTest.RetainingStorageClearDropsOnlyUnpinnedDiskEntries") {
    DiskTierCache cache(FullOnly(), /*disk_parents=*/16);
    const Prompt prompt(2, 1);
    const std::vector<CacheKey> keys = cache.OnHostOnly(prompt);
    REQUIRE_FALSE(keys.empty());
    CopyToDisk(cache, keys);
    cache.EvictFromHost(keys);
    REQUIRE(cache.coordinator.Disk().NumDiskCachedBlocks() > 0);

    {
        const CacheBlockRef pin = cache.coordinator.Disk().AcquireDiskCachedBlock(keys.front());
        REQUIRE(pin);
        CHECK_FALSE(cache.coordinator.CacheIsClearableAfterStorageDrain({}, {}));
        CHECK_FALSE(cache.coordinator.CacheIsClearableRetainingStorage({}));
    }
    CHECK(cache.coordinator.CacheIsClearableAfterStorageDrain({}, {}));
    {
        const auto unindexed = cache.disk.AcquireBlocks(/*group_id=*/0, /*num=*/1);
        REQUIRE(unindexed.size() == 1u);
        CHECK_FALSE(cache.coordinator.CacheIsClearableRetainingStorage({}));
    }
    REQUIRE(cache.coordinator.CacheIsClearableRetainingStorage({}));
    cache.coordinator.ClearCacheRetainingStorage();
    CHECK(cache.coordinator.Disk().NumDiskCachedBlocks() == 0);
    CHECK(cache.disk.NumOccupiedSlots() == 0);
    CHECK(cache.coordinator.Store().Boundaries().Size() == 0u);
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
        REQUIRE(FindForwardBatch(PlanOnce()) != nullptr);
        SendForwardDone("seed", {900});
        SendFinish("seed");
        Submit(RequestSpec{
            .request_id = "pressure", .admission_id = 22, .tokens = MakeTokens(23, 101), .max_new_tokens = 1});
        const ExecutionPlan pressure = PlanOnce();
        REQUIRE_FALSE(ExtractCacheOpsOfKind<WriteBackBatch>(pressure).empty());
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
                {
                    INFO("only a clean entry is dropped");
                    REQUIRE(coordinator.Disk().ContainsDiskCachedBlock(key));
                }
                REQUIRE(
                    coordinator.Evictor().EvictHostCachedBlock(0, *location, &CacheEvictor::HostEvictionStats::lru));
                ++dropped;
            }
        }
        REQUIRE(dropped == 1);
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<DiskTierSchedulerTest>,
                 "DiskTierSchedulerTest.AWriteBackIsCleanedToDiskInTheNextPlan") {
    Tick(1);
    SeedOnHost();
    CHECK(scheduler_->GetDiskStats().queued_cleanings == 0u);
    const std::vector<DiskOperation> writes = DiskOps(PlanOnce());
    REQUIRE(writes.size() == 1u);
    CHECK(writes[0].kind == DiskOpKind::kWrite);
    CHECK(writes[0].group_ids.size() == 1u);
    {
        INFO("a Disk write in flight counts as pending storage");
        CHECK(scheduler_->StoragePending());
    }
    AckDisk(writes[0], /*success=*/true);
    CHECK(scheduler_->GetDiskStats().disk_blocks == 1u);
    CHECK_FALSE(scheduler_->StoragePending());
}

TEST_CASE_METHOD(scheduler_test::Prepared<DiskTierSchedulerTest>,
                 "DiskTierSchedulerTest.APageOnlyTheDiskHoldsIsPrefetchedThenAdmittedAsAHostHit") {
    Tick(1);
    SeedOnHost();
    const std::vector<DiskOperation> writes = DiskOps(PlanOnce());
    REQUIRE(writes.size() == 1u);
    AckDisk(writes[0], /*success=*/true);
    DropSeedFromHost();

    Submit(RequestSpec{.request_id = "hit", .tokens = MakeTokens(9), .max_new_tokens = 1});
    const ExecutionPlan prefetch = PlanOnce();
    {
        INFO("the prompt waits for its prefetch, holding no pages");
        CHECK(Idle(prefetch));
    }
    const std::vector<DiskOperation> reads = DiskOps(prefetch);
    REQUIRE(reads.size() == 1u);
    CHECK(reads[0].kind == DiskOpKind::kRead);
    {
        INFO("the Device holds the first page");
        CHECK(reads[0].group_ids.size() == 1u);
    }
    CHECK(scheduler_->GetDiskStats().waiting_requests == 1u);
    {
        INFO("still reading");
        CHECK(Idle(PlanOnce()));
    }

    AckDisk(reads[0], /*success=*/true);
    const ExecutionPlan admitted = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(admitted);
    REQUIRE(batch != nullptr);
    REQUIRE(batch->request_ids == std::vector<std::string>{"hit"});
    {
        INFO("the Device page and the prefetched page resume the prompt");
        CHECK(batch->extend_prefix_lens == std::vector<std::int32_t>{8});
    }
    CHECK_FALSE(ExtractCacheOpsOfKind<LoadBackBatch>(admitted).empty());
    {
        INFO("the admission took the Ready hold");
        CHECK(scheduler_->GetDiskStats().ready_requests == 0u);
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<DiskTierSchedulerTest>,
                 "DiskTierSchedulerTest.APrefetchPastItsDeadlineAdmitsFromTheLocalHit") {
    Tick(1);
    SeedOnHost();
    const std::vector<DiskOperation> writes = DiskOps(PlanOnce());
    REQUIRE(writes.size() == 1u);
    AckDisk(writes[0], /*success=*/true);
    DropSeedFromHost();

    Submit(RequestSpec{.request_id = "hit", .tokens = MakeTokens(9), .max_new_tokens = 1});
    const std::vector<DiskOperation> reads = DiskOps(PlanOnce());
    REQUIRE(reads.size() == 1u);
    Tick(5000);
    const ExecutionPlan admitted = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(admitted);
    REQUIRE(batch != nullptr);
    {
        INFO("the Device page alone");
        CHECK(batch->extend_prefix_lens == std::vector<std::int32_t>{4});
    }
    CHECK(scheduler_->GetDiskStats().wait_timeouts == 1u);
    {
        INFO("the read keeps its blocks until it retires");
        CHECK(scheduler_->StoragePending());
    }
    AckDisk(reads[0], /*success=*/true);
    CHECK_FALSE(scheduler_->StoragePending());
}

TEST_CASE_METHOD(scheduler_test::Prepared<DiskTierSchedulerTest>,
                 "DiskTierSchedulerTest.DiskPrefetchAcquiresNoSlotUntilItsHostLoadHasAnAdmission") {
    auto sink = std::make_shared<RecordingCacheEventSink>();
    scheduler_->SetCacheEventSink(sink);
    Tick(1);
    SeedOnHost();
    const auto writes = DiskOps(PlanOnce());
    REQUIRE(writes.size() == 1u);
    AckDisk(writes.front(), /*success=*/true);
    DropSeedFromHost();
    const auto prior_ownership = sink->slots.size();
    REQUIRE(sink->prefix_loads.empty());

    Submit(RequestSpec{.request_id = "hit", .admission_id = 33, .tokens = MakeTokens(9), .max_new_tokens = 1});
    const auto prefetch = PlanOnce();
    REQUIRE(Idle(prefetch));
    const auto reads = DiskOps(prefetch);
    REQUIRE(reads.size() == 1u);
    CHECK(reads.front().kind == DiskOpKind::kRead);
    CHECK(scheduler_->AllocatedRequestSlots() == 0);
    CHECK(sink->slots.size() == prior_ownership);
    {
        INFO("Disk-to-Host is not a Device prefix load");
        CHECK(sink->prefix_loads.empty());
    }

    AckDisk(reads.front(), /*success=*/true);
    {
        INFO("Disk retirement alone assigns no request slot");
        CHECK(sink->slots.size() == prior_ownership);
    }
    const auto admitted = PlanOnce();
    const auto loads = ExtractCacheOpsOfKind<LoadBackBatch>(admitted);
    REQUIRE(loads.size() == 1u);
    const auto& load = std::get<LoadBackBatch>(loads.front());
    REQUIRE(load.op_ids.size() == 1u);
    REQUIRE(sink->prefix_loads.size() == 1u);
    const auto scheduled = sink->prefix_loads.front();
    REQUIRE(FindForwardBatch(admitted) != nullptr);
    CHECK(FindForwardBatch(admitted)->extend_prefix_lens == std::vector<std::int32_t>{8});
    CHECK(load.src_pages.front() == reads.front().host_blocks);
    CHECK(scheduled.op_id == load.op_ids.front());
    CHECK(scheduled.telemetry == load.telemetry.front());
    CHECK(scheduled.telemetry.admission_id == 33u);
    CHECK(scheduled.telemetry.request_pool_index == sink->slots.back().slot);
    CHECK(scheduled.telemetry.slot_generation == sink->slots.back().generation);

    // A late Host-to-Device completion still belongs to this admission,
    // even after the external request id is reused by another owner.
    SendAbortEvent("hit");
    DrainForwardResults("hit");
    PlanOnce();
    Submit(RequestSpec{.request_id = "hit", .admission_id = 44, .tokens = MakeTokens(2, 500), .max_new_tokens = 1});
    REQUIRE(FindForwardBatch(PlanOnce()) != nullptr);
    CHECK(sink->slots.back().admission_id == 44u);
    CHECK(load.telemetry.front().admission_id == 33u);
    SendLoadBackDone(scheduled.op_id);
    CHECK(scheduler_->AllocatedRequestSlots() == 1);
    CHECK(sink->restores.empty());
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

class DiskTierStateRouteTest : public DiskTierKvEventsTest, public scheduler_test::Parameter<int> {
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

const auto kDiskTierStateRouteTestCases =
    scheduler_test::NumberedCases<DiskTierStateRouteTest::ParamType>(std::array{1, 2});

PARAMETERIZED_TEST_CASE(DiskTierStateRouteTest, DeviceHistoryRecoversWithStateOnLowerTiers, "Hybrid") {
    auto& coordinator = SchedulerTestAccess::Coordinator(*scheduler_);
    auto& store = coordinator.Store();
    const Prompt prompt(1, 111);
    Request request(RequestSpec{.request_id = "state", .tokens = prompt.tokens}, kGrain, /*awaits_bootstrap=*/false);
    SchedulerTestAccess::RegisterKvEventPages(*scheduler_, request, prompt.hashes, 0);
    const auto event_hash = request.KvEventBlockHashes(1).front();
    std::vector<BlockTable> tables(coordinator.NumGroups());
    REQUIRE(AdmitForTest(coordinator, tables, kGrain));
    coordinator.CacheCompletedBlocks(
        tables,
        RequestProgress{.completed_pages = CompletedPages{.tokens = prompt.tokens,
                                                          .prefix_hashes = prompt.hashes,
                                                          .publish_state = true,
                                                          .boundary_kind = CacheBoundaryKind::kEndpoint},
                        .num_computed_tokens = kGrain},
        CacheCoordinatorTestAccess::NextAccessEpoch(coordinator));
    coordinator.Free(tables);
    REQUIRE(scheduler_->DrainKvEvents().size() == 1u);

    const CacheKey history{.content_hash = ContentHash{prompt.hashes.front()}};
    const CacheKey state{.group_id = static_cast<std::uint32_t>(GetParam()), .content_hash = history.content_hash};
    for (const auto& key : {history, state}) {
        auto block = coordinator.Host().AcquireHostBlock(key.group_id, 0);
        REQUIRE(block);
        coordinator.Host().CacheHostBlock(block, key, std::nullopt);
    }
    const auto state_location = store.LocationOf(store.DevicePool(), state.group_id, state);
    REQUIRE(state_location);
    REQUIRE(coordinator.Evictor().EvictCachedBlockAlone(state.group_id, *state_location,
                                                        &CacheEvictor::DeviceEvictionStats::admission,
                                                        /*write_back_segment=*/nullptr));
    const auto host_events = scheduler_->DrainKvEvents();
    REQUIRE(host_events.size() == 1u);
    const auto& host_stored = std::get<KvBlockStoredEvent>(host_events.front());
    CHECK(host_stored.medium == KvEventMedium::kHost);
    CHECK(host_stored.block_hashes == std::vector{event_hash});
    const auto host_probe = coordinator.Prober().ProbePromptPrefix(prompt.Prefix());
    CHECK(host_probe.host.num_common_tokens == kGrain);

    const std::array group{state.group_id};
    const std::array bucket{0};
    auto allocation = coordinator.Disk().AcquireDiskBlocks(group, bucket);
    REQUIRE(allocation.allocated == 1u);
    const auto source = store.Groups()[state.group_id].Index().Inspect(*store.HostPool(), state);
    REQUIRE(source);
    coordinator.Disk().CacheDiskBlock(allocation.blocks.front(), state, source->metadata);
    const auto host_location = store.LocationOf(*store.HostPool(), state.group_id, state);
    REQUIRE(host_location);
    REQUIRE(coordinator.Evictor().EvictHostCachedBlock(state.group_id, *host_location,
                                                       &CacheEvictor::HostEvictionStats::lru));
    const auto disk_events = scheduler_->DrainKvEvents();
    REQUIRE(disk_events.size() == 3u);
    CHECK((std::ranges::any_of(disk_events, [&](const auto& event) {
        const auto* stored = std::get_if<KvBlockStoredEvent>(&event);
        return stored && stored->medium == KvEventMedium::kDisk && stored->block_hashes == std::vector{event_hash};
    })));
    CHECK(store.LocationOf(store.DevicePool(), 0, history));
    if (GetParam() == 2) {
        CHECK(store.LocationOf(store.DevicePool(), 1, CacheKey{.group_id = 1, .content_hash = history.content_hash}));
    }
}

class DiskTierDeepKvEventsTest : public DiskTierKvEventsTest, public scheduler_test::Parameter<AttnKind> {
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

const auto kDiskTierDeepKvEventsTestCases = scheduler_test::NamedCases<DiskTierDeepKvEventsTest::ParamType>(
    std::array{AttnKind::kSlidingWindow, AttnKind::kState},
    [](const auto& param) { return param == AttnKind::kState ? "FullState" : "FullSwa"; });

PARAMETERIZED_TEST_CASE(DiskTierDeepKvEventsTest, DisableDiskWithdrawsADeepHybridRoute, "Hybrid") {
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
        REQUIRE(block);
        coordinator.Host().CacheHostBlock(block, key, std::nullopt);
    };
    for (const auto& key : store.KeysForGroup(hashes, 0)) add_host(key);
    const CacheKey root{.group_id = 1, .content_hash = ContentHash{hashes.front()}};
    const CacheKey tip{.group_id = 1, .content_hash = ContentHash{hashes.back()}};
    add_host(root);
    add_host(tip);

    const auto expect_stores = [&](const std::vector<KvCacheEvent>& events, KvEventMedium medium) {
        REQUIRE(events.size() == block_hashes.size());
        for (std::size_t i = 0; i < events.size(); ++i) {
            const auto* stored = std::get_if<KvBlockStoredEvent>(&events[i]);
            REQUIRE(stored != nullptr);
            CHECK(stored->medium == medium);
            CHECK(stored->block_hashes == std::vector{block_hashes[i]});
            CHECK(stored->parent_block_hash == (i == 0 ? std::nullopt : std::optional{block_hashes[i - 1]}));
        }
    };
    expect_stores(scheduler_->DrainKvEvents(), KvEventMedium::kHost);

    const auto evict_to_disk = [&](const CacheKey& key) {
        const std::array group{key.group_id};
        const std::array bucket{0};
        auto disk = coordinator.Disk().AcquireDiskBlocks(group, bucket);
        REQUIRE(disk.allocated == 1u);
        const auto source = store.Groups()[key.group_id].Index().Inspect(*store.HostPool(), key);
        REQUIRE(source);
        coordinator.Disk().CacheDiskBlock(disk.blocks[0], key, source->metadata);
        const auto location = store.LocationOf(*store.HostPool(), key.group_id, key);
        REQUIRE(location);
        REQUIRE(
            coordinator.Evictor().EvictHostCachedBlock(key.group_id, *location, &CacheEvictor::HostEvictionStats::lru));
    };
    evict_to_disk(root);
    if (GetParam() == AttnKind::kState) {
        {
            INFO("the Host checkpoint at the tip sustains the whole route");
            CHECK(scheduler_->DrainKvEvents().empty());
        }
        evict_to_disk(tip);
    }
    auto events = scheduler_->DrainKvEvents();
    std::vector<KvCacheEvent> disk_stores;
    std::vector<std::uint64_t> host_removals;
    for (auto& event : events) {
        if (const auto* removed = std::get_if<KvBlockRemovedEvent>(&event)) {
            CHECK(removed->medium == KvEventMedium::kHost);
            host_removals.insert(host_removals.end(), removed->block_hashes.begin(), removed->block_hashes.end());
        } else {
            disk_stores.push_back(std::move(event));
        }
    }
    const std::vector<std::uint64_t> reversed_hashes(block_hashes.rbegin(), block_hashes.rend());
    CHECK(host_removals == reversed_hashes);
    expect_stores(disk_stores, KvEventMedium::kDisk);

    if (GetParam() == AttnKind::kState) {
        // Every page now owns a Disk checkpoint. Disabling Disk must discard
        // the aggregate counts without walking the ancestry once per row.
        for (const auto& hash : std::span{hashes}.subspan(1, hashes.size() - 2)) {
            const std::array group{1u};
            const std::array bucket{0};
            auto disk = coordinator.Disk().AcquireDiskBlocks(group, bucket);
            REQUIRE(disk.allocated == 1u);
            coordinator.Disk().CacheDiskBlock(disk.blocks.front(),
                                              CacheKey{.group_id = 1, .content_hash = ContentHash{hash}}, {});
        }
        REQUIRE(store.Boundaries().Find(root.content_hash)->checkpoint_boundaries_in_subtree[BoundaryTree::kDisk] ==
                kPages);
    }
    scheduler_->DisableDisk();
    CHECK(store.Boundaries().Find(root.content_hash)->checkpoint_boundaries_in_subtree[BoundaryTree::kDisk] == 0);
    const auto start = std::chrono::steady_clock::now();
    events = scheduler_->DrainKvEvents();
    const auto elapsed = std::chrono::steady_clock::now() - start;
    const auto latency_ms = std::chrono::duration<double, std::milli>(elapsed).count();
    std::cout << "drain_latency_ms" << "=" << (std::to_string(latency_ms)) << '\n';
    CHECK(latency_ms < 5000.0);
    std::vector<std::uint64_t> disk_removals;
    for (const auto& event : events) {
        const auto* removed = std::get_if<KvBlockRemovedEvent>(&event);
        REQUIRE(removed != nullptr);
        CHECK(removed->medium == KvEventMedium::kDisk);
        disk_removals.insert(disk_removals.end(), removed->block_hashes.begin(), removed->block_hashes.end());
    }
    CHECK(disk_removals == reversed_hashes);
    CHECK(scheduler_->DrainKvEvents().empty());
}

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

TEST_CASE_METHOD(scheduler_test::Prepared<DiskTierWideKvEventsTest>,
                 "DiskTierWideKvEventsTest.RootStateMutationKeepsLeafRoutes") {
    auto& coordinator = SchedulerTestAccess::Coordinator(*scheduler_);
    auto& store = coordinator.Store();
    CacheKey root_state{.group_id = 1};
    std::uint64_t root_event_hash = 0;
    const auto add_host = [&](const CacheKey& key) {
        auto block = coordinator.Host().AcquireHostBlock(key.group_id, 0);
        REQUIRE(block);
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
        REQUIRE(allocation.allocated == 1u);
        coordinator.Disk().CacheDiskBlock(allocation.blocks.front(), CacheKey{.group_id = 1, .content_hash = leaf}, {});
    }
    const auto initial = scheduler_->DrainKvEvents();
    REQUIRE(initial.size() == kBranches + 1u);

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
        REQUIRE(location);
        REQUIRE(coordinator.Evictor().EvictHostCachedBlock(root_state.group_id, *location,
                                                           &CacheEvictor::HostEvictionStats::lru));
        const auto removals = drain();
        // The root remains visible on Disk through the leaves.
        REQUIRE(removals.size() == 2u);
        const auto& removed = std::get<KvBlockRemovedEvent>(removals[0]);
        const auto& stored = std::get<KvBlockStoredEvent>(removals[1]);
        CHECK(removed.medium == KvEventMedium::kHost);
        CHECK(removed.block_hashes == std::vector{root_event_hash});
        CHECK(stored.medium == KvEventMedium::kDisk);
        CHECK(stored.block_hashes == std::vector{root_event_hash});

        add_host(root_state);
        const auto stores = drain();
        REQUIRE(stores.size() == 2u);
        const auto& disk_removed = std::get<KvBlockRemovedEvent>(stores[0]);
        const auto& host_stored = std::get<KvBlockStoredEvent>(stores[1]);
        CHECK(disk_removed.medium == KvEventMedium::kDisk);
        CHECK(disk_removed.block_hashes == std::vector{root_event_hash});
        CHECK(host_stored.medium == KvEventMedium::kHost);
        CHECK(host_stored.block_hashes == std::vector{root_event_hash});
    }
    const auto latency_ms = std::chrono::duration<double, std::milli>(drain_time).count();
    std::cout << "drain_latency_ms" << "=" << (std::to_string(latency_ms)) << '\n';
    CHECK(latency_ms < 2000.0);
    CHECK(scheduler_->DrainKvEvents().empty());
}

TEST_CASE_METHOD(scheduler_test::Prepared<DiskTierWideKvEventsTest>,
                 "DiskTierWideKvEventsTest.IndividualLeafWithdrawalsKeepSharedPrefixVisible") {
    auto& coordinator = SchedulerTestAccess::Coordinator(*scheduler_);
    auto& store = coordinator.Store();
    std::vector<CacheKey> leaves;
    std::vector<std::uint64_t> leaf_event_hashes;
    std::uint64_t root_event_hash = 0;
    const auto add_host = [&](const CacheKey& key) {
        auto block = coordinator.Host().AcquireHostBlock(key.group_id, 0);
        REQUIRE(block);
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
    REQUIRE(events.size() == kBranches + 1u);
    CHECK(std::get<KvBlockStoredEvent>(events.front()).block_hashes == std::vector{root_event_hash});

    std::chrono::steady_clock::duration drain_time{};
    constexpr std::size_t kDrains = 512;
    for (std::size_t i = 0; i < kDrains; ++i) {
        auto key = leaves[i];
        for (const std::uint32_t group : {0u, 1u}) {
            // Half of the changes also unlink the leaf from the route tree.
            if (group == 0 && i % 2 == 0) continue;
            key.group_id = group;
            const auto location = store.LocationOf(*store.HostPool(), group, key);
            REQUIRE(location);
            REQUIRE(
                coordinator.Evictor().EvictHostCachedBlock(group, *location, &CacheEvictor::HostEvictionStats::lru));
        }
        const auto start = std::chrono::steady_clock::now();
        events = scheduler_->DrainKvEvents();
        drain_time += std::chrono::steady_clock::now() - start;
        REQUIRE(events.size() == 1u);
        const auto* removed = std::get_if<KvBlockRemovedEvent>(&events.front());
        REQUIRE(removed != nullptr);
        CHECK(removed->medium == KvEventMedium::kHost);
        CHECK(removed->block_hashes == std::vector{leaf_event_hashes[i]});
    }
    const auto latency_ms = std::chrono::duration<double, std::milli>(drain_time).count();
    std::cout << "drain_latency_ms" << "=" << (std::to_string(latency_ms)) << '\n';
    CHECK(latency_ms < 5000.0);
    CHECK(scheduler_->DrainKvEvents().empty());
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

TEST_CASE_METHOD(scheduler_test::Prepared<SplitDiskHistoryKvEventsTest>,
                 "SplitDiskHistoryKvEventsTest.SplitHistoryPublishesBoundaryAndDescendant") {
    auto& coordinator = SchedulerTestAccess::Coordinator(*scheduler_);
    auto& store = coordinator.Store();
    const Prompt prompt(2, 110);
    Request request(RequestSpec{.request_id = "split", .tokens = prompt.tokens}, kGrain, /*awaits_bootstrap=*/false);
    SchedulerTestAccess::RegisterKvEventPages(*scheduler_, request, prompt.hashes, 0);
    const auto hashes = request.KvEventBlockHashes(prompt.hashes.size());
    auto publication =
        store.Boundaries().LinkPublication(CompletedPages{.tokens = prompt.tokens, .prefix_hashes = prompt.hashes});
    const auto keys = store.KeysForGroup(prompt.hashes, 0);
    REQUIRE(keys.size() == 4u);
    for (const auto& key : keys) {
        if (key.page_offset == 0) {
            auto block = coordinator.Host().AcquireHostBlock(0, 0);
            REQUIRE(block);
            coordinator.Host().CacheHostBlock(block, key, std::nullopt);
        } else {
            const std::array group{0u};
            const std::array bucket{0};
            auto allocation = coordinator.Disk().AcquireDiskBlocks(group, bucket);
            REQUIRE(allocation.allocated == 1u);
            coordinator.Disk().CacheDiskBlock(allocation.blocks.front(), key, {});
        }
    }
    const auto events = scheduler_->DrainKvEvents();
    REQUIRE(events.size() == 2u);
    for (std::size_t i = 0; i < events.size(); ++i) {
        const auto* stored = std::get_if<KvBlockStoredEvent>(&events[i]);
        REQUIRE(stored != nullptr);
        CHECK(stored->medium == KvEventMedium::kDisk);
        CHECK(stored->block_hashes == std::vector{hashes[i]});
        CHECK(stored->parent_block_hash == (i == 0 ? std::nullopt : std::optional{hashes[i - 1]}));
        CHECK(coordinator.BoundaryEventStatusFor(CacheKey{.content_hash = ContentHash{prompt.hashes[i]}}, 0)
                  .disk_publishable);
    }
    CHECK(coordinator.Disk().DropUnreadableEntry(keys[1]));
    const auto removals = scheduler_->DrainKvEvents();
    REQUIRE(removals.size() == 2u);
    for (std::size_t i = 0; i < removals.size(); ++i) {
        const auto* removed = std::get_if<KvBlockRemovedEvent>(&removals[i]);
        REQUIRE(removed != nullptr);
        CHECK(removed->medium == KvEventMedium::kDisk);
        CHECK(removed->block_hashes == std::vector{hashes[1 - i]});
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<DiskTierKvEventsTest>,
                 "DiskTierKvEventsTest.ACleanedBoundaryIsOutOnTheDiskStream") {
    Tick(1);
    SeedOnHost();
    scheduler_->DrainKvEvents();
    const std::vector<DiskOperation> writes = DiskOps(PlanOnce());
    REQUIRE(writes.size() == 1u);
    AckDisk(writes[0], /*success=*/true);
    const std::vector<KvCacheEvent> events = scheduler_->DrainKvEvents();
    {
        INFO("the cleaned page is out on the Disk stream");
        CHECK((std::ranges::any_of(events, [](const KvCacheEvent& event) {
            const auto* stored = std::get_if<KvBlockStoredEvent>(&event);
            return stored != nullptr && stored->medium == KvEventMedium::kDisk;
        })));
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<DiskTierKvEventsTest>,
                 "DiskTierKvEventsTest.DisableDiskRevokesDiskEventsAndWaitingPromptAdmitsFromDevice") {
    Tick(1);
    SeedOnHost();
    (void)scheduler_->DrainKvEvents();
    const auto writes = DiskOps(PlanOnce());
    REQUIRE(writes.size() == 1u);
    AckDisk(writes[0], /*success=*/true);
    std::vector<std::uint64_t> stored_hashes;
    for (const auto& event : scheduler_->DrainKvEvents()) {
        const auto* stored = std::get_if<KvBlockStoredEvent>(&event);
        if (stored && stored->medium == KvEventMedium::kDisk) stored_hashes = stored->block_hashes;
    }
    REQUIRE_FALSE(stored_hashes.empty());
    DropSeedFromHost();
    Submit(RequestSpec{.request_id = "hit", .tokens = MakeTokens(9), .max_new_tokens = 1});
    const auto reads = DiskOps(PlanOnce());
    REQUIRE(reads.size() == 1u);
    REQUIRE(scheduler_->GetDiskStats().held_host_blocks == 1u);

    scheduler_->DisableDisk();
    scheduler_->DisableDisk();
    std::vector<std::uint64_t> removed_hashes;
    for (const auto& event : scheduler_->DrainKvEvents()) {
        const auto* removed = std::get_if<KvBlockRemovedEvent>(&event);
        if (removed && removed->medium == KvEventMedium::kDisk) removed_hashes = removed->block_hashes;
    }
    CHECK(removed_hashes == stored_hashes);

    const ExecutionPlan admitted = PlanOnce();
    CHECK(DiskOps(admitted).empty());
    const ForwardBatch* batch = FindForwardBatch(admitted);
    REQUIRE(batch != nullptr);
    CHECK(batch->extend_prefix_lens == std::vector<std::int32_t>{4});
    CHECK(scheduler_->GetDiskStats().held_host_blocks == 1u);
    AckDisk(reads[0], /*success=*/true);
    CHECK(scheduler_->GetDiskStats().held_host_blocks == 0u);
    CHECK_FALSE(scheduler_->StoragePending());
}

TEST_CASE_METHOD(scheduler_test::Prepared<DiskTierSchedulerTest>,
                 "DiskTierSchedulerTest.ACacheClearDrainsTheDiskOperationsInFlight") {
    Tick(1);
    SeedOnHost();
    const std::vector<DiskOperation> writes = DiskOps(PlanOnce());
    REQUIRE(writes.size() == 1u);
    {
        INFO("the write is in flight");
        CHECK_FALSE(scheduler_->CanClearCache());
    }
    {
        INFO("the drain discounts the write's Host sources");
        CHECK(scheduler_->CanPrepareStorageClear());
    }
    {
        INFO("a write finishing later would publish old contents");
        CHECK_FALSE(scheduler_->CanClearCacheRetainingStorage());
    }
    scheduler_->CancelStorageForClear();
    {
        INFO("cancelling leaves the issued write to retire");
        CHECK(scheduler_->StorageCurrentPending());
    }
    AckDisk(writes[0], /*success=*/true);
    CHECK_FALSE(scheduler_->StorageCurrentPending());
    REQUIRE(scheduler_->ClearCache());
    CHECK(scheduler_->GetDiskStats().disk_blocks == 0u);
}

TEST_CASE_METHOD(scheduler_test::Prepared<DiskTierSchedulerTest>,
                 "DiskTierSchedulerTest.ACacheClearDrainsAnIssuedDiskRead") {
    Tick(1);
    SeedOnHost();
    const auto writes = DiskOps(PlanOnce());
    REQUIRE(writes.size() == 1u);
    AckDisk(writes.front(), /*success=*/true);
    DropSeedFromHost();
    Submit(RequestSpec{.request_id = "hit", .tokens = MakeTokens(9), .max_new_tokens = 1});
    const auto reads = DiskOps(PlanOnce());
    REQUIRE(reads.size() == 1u);
    REQUIRE(reads.front().kind == DiskOpKind::kRead);
    CHECK_FALSE(scheduler_->CanClearCache());
    CHECK(scheduler_->CanPrepareStorageClear());
    scheduler_->CancelStorageForClear();
    CHECK(scheduler_->GetDiskStats().waiting_requests == 0u);
    CHECK(scheduler_->StorageCurrentPending());
    AckDisk(reads.front(), /*success=*/true);
    CHECK_FALSE(scheduler_->StorageCurrentPending());
    CHECK(scheduler_->ClearCache());
    CHECK(scheduler_->GetDiskStats().disk_blocks == 0u);
}

TEST_CASE_METHOD(scheduler_test::Prepared<DiskTierSchedulerTest>,
                 "DiskTierSchedulerTest.AnExternalDiskPinRefusesCacheClearPreparation") {
    Tick(1);
    SeedOnHost();
    const auto writes = DiskOps(PlanOnce());
    REQUIRE(writes.size() == 1u);
    AckDisk(writes.front(), /*success=*/true);
    DropSeedFromHost();
    auto& coordinator = SchedulerTestAccess::Coordinator(*scheduler_);
    const Prompt prompt(2, 0);
    auto pin = coordinator.Disk().AcquireDiskCachedBlock(
        CacheKey{.group_id = 0, .content_hash = ContentHash{prompt.hashes.back()}});
    REQUIRE(pin);
    CHECK_FALSE(scheduler_->CanPrepareStorageClear());
    pin = {};
    CHECK(scheduler_->CanPrepareStorageClear());
}

TEST_CASE_METHOD(scheduler_test::Prepared<DiskTierSchedulerTest>,
                 "DiskTierSchedulerTest.QuarantinedDiskOperationsHoldBlocksWithoutPendingProgress") {
    Tick(1);
    SeedOnHost();
    const auto writes = DiskOps(PlanOnce());
    REQUIRE(writes.size() == 1u);
    const auto held = scheduler_->GetDiskStats().held_host_blocks;
    REQUIRE(held > 0u);
    scheduler_->DisableDisk();
    CHECK(scheduler_->StorageProgressPending());
    scheduler_->QuarantineDiskOperation(writes[0].op_id);
    CHECK_FALSE(scheduler_->StorageProgressPending());
    CHECK_FALSE(scheduler_->StorageCurrentPending());
    CHECK(scheduler_->StoragePending());
    CHECK_FALSE(scheduler_->CanPrepareStorageClear());
    CHECK(scheduler_->StorageNonStorageClearable());
    CHECK_FALSE(scheduler_->CanClearCacheRetainingStorage());
    CHECK_FALSE(scheduler_->ClearCache());
    CHECK(scheduler_->GetDiskStats().held_host_blocks == held);
}

TEST_CASE("DiskTierConfigTest.ADiskTierNeedsHostWriteBackAndItsLimits") {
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
    {
        INFO("no disk_config");
        CHECK_THROWS_AS(config.Validate(), std::invalid_argument);
    }
    config.disk_config = DiskConfig{.max_operations = 1,
                                    .max_blocks_per_operation = 1,
                                    .max_host_blocks = 1,
                                    .max_write_host_blocks = 1,
                                    .max_queued_cleanings = 1,
                                    .min_prefetch_tokens = 1,
                                    .wait_timeout_us = 1,
                                    .ready_timeout_us = 1};
    {
        INFO("write-through Host");
        CHECK_THROWS_AS(config.Validate(), std::invalid_argument);
    }
    config.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
    CHECK_NOTHROW(config.Validate());
    // Credits count blocks: up to the eight usable parents times the packing.
    config.host_group_packing = {3};
    config.disk_config->max_host_blocks = 24;
    CHECK_NOTHROW(config.Validate());
    config.disk_config->max_host_blocks = 25;
    {
        INFO("more credits than Host blocks");
        CHECK_THROWS_AS(config.Validate(), std::invalid_argument);
    }
    config.disk_config->max_host_blocks = 1;
    config.disk_allocator.total_pages = 1;
    {
        INFO("disk_config without a Disk tier");
        CHECK_THROWS_AS(config.Validate(), std::invalid_argument);
    }
}

TEST_CASE("DiskTierTest.CleaningAdmissionAndReadSlotReservation") {
    // 1. Cleaning reserves foreground read slots (`max_write_ops = max(1, 4/4) = 1`).
    DiskConfig limits = Limits();
    limits.max_operations = 4;
    limits.max_blocks_per_operation = 1;
    DiskTierCache c1(FullOnly(), 16, limits);
    c1.disks.QueueCleaning(c1.OnHostOnly(Prompt(2, 1)));
    c1.disks.QueueCleaning(c1.OnHostOnly(Prompt(2, 2)));
    c1.disks.StartCleaning();
    REQUIRE(c1.disks.TakeCommands().size() == 1u);
    c1.disks.StartCleaning();
    CHECK(c1.disks.TakeCommands().empty());
    CHECK(c1.disks.HasReadCredits());

    // 2. min_clean_tokens and require_reuse_for_cleaning skip unready branches
    // from residency until they become eligible.
    DiskConfig gated = Limits();
    gated.min_clean_tokens = 12;
    DiskTierCache c2(FullOnly(), 16, gated);
    const auto short_keys = c2.OnHostOnly(Prompt(2, 1));  // 8 < 12
    c2.disks.StartCleaning();
    CHECK(c2.disks.TakeCommands().empty());
    CHECK(c2.disks.DroppedCleanings() == 0u);
    const auto long_keys = c2.OnHostOnly(Prompt(4, 2));  // 16 >= 12
    const auto long_write = c2.Clean(std::span{long_keys}.last(1));
    CHECK(long_write.group_ids.size() == 4u);
    c2.disks.Complete(cache::DiskDone{.op_id = long_write.op_id, .success = true});
    for (const auto& key : long_keys) CHECK(c2.coordinator.Disk().ContainsDiskCachedBlock(key));
    for (const auto& key : short_keys) CHECK_FALSE(c2.coordinator.Disk().ContainsDiskCachedBlock(key));

    DiskConfig reuse = Limits();
    reuse.require_reuse_for_cleaning = true;
    DiskTierCache c3(FullOnly(), 16, reuse);
    const auto cold = c3.OnHostOnly(Prompt(2, 1));
    c3.disks.StartCleaning();
    // Not reused yet: nothing is written, and nothing is lost either.
    CHECK(c3.disks.TakeCommands().empty());
    CHECK(c3.disks.DroppedCleanings() == 0u);
    // A later admission acquires the Host entries: the next plan rediscovers and cleans them.
    {
        auto& index = c3.coordinator.Store().Groups()[0].Index();
        const auto probe = FullAttnMatcher{}.Probe(index, c3.host, cold, 0, 2, /*extra_hits=*/nullptr);
        const PrefixMatch reused =
            index.AcquireMatched(c3.host, cold, 0, probe, CacheCoordinatorTestAccess::NextAccessEpoch(c3.coordinator),
                                 /*session=*/nullptr);
        CHECK(reused.blocks.size() == 2u);
    }
    c3.disks.StartCleaning();
    const auto writes = c3.disks.TakeCommands();
    REQUIRE(writes.size() == 1u);
    CHECK(writes[0].group_ids.size() == 2u);
    CHECK(c3.disks.DroppedCleanings() == 0u);

    // An entry the Host drops while unreused is never written.
    DiskTierCache c4(FullOnly(), 16, reuse);
    const auto gone = c4.OnHostOnly(Prompt(2, 3));
    c4.disks.StartCleaning();
    CHECK(c4.disks.TakeCommands().empty());
    c4.EvictFromHost(std::span{gone}.last(1));
    c4.EvictFromHost(std::span{gone}.first(1));
    c4.disks.StartCleaning();
    CHECK(c4.disks.TakeCommands().empty());
    CHECK(c4.coordinator.Disk().NumDiskCachedBlocks() == 0);
}

TEST_CASE("DiskTierTest.PartialHostCreditExhaustionRetryableAndInt32BlockBound") {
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
    REQUIRE(r1.lease);
    const auto r2 = cache.disks.TryStartRead(p2.Prefix(), /*local_tokens=*/0);
    CHECK_FALSE(r2.lease);
    CHECK(r2.retryable);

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
    CHECK_THROWS_AS(cfg.Validate(), std::invalid_argument);
}

TEST_CASE_METHOD(scheduler_test::Prepared<DiskTierKvEventsTest>,
                 "DiskTierKvEventsTest.FailedReadDropsDiskEntryAndUnblocksWithoutPermanentLockout") {
    Tick(1);
    SeedOnHost();
    scheduler_->DrainKvEvents();
    const auto writes = DiskOps(PlanOnce());
    REQUIRE(writes.size() == 1u);
    AckDisk(writes[0], /*success=*/true);
    REQUIRE_FALSE(scheduler_->DrainKvEvents().empty());
    DropSeedFromHost();

    Submit(RequestSpec{.request_id = "hit", .tokens = MakeTokens(9), .max_new_tokens = 1});
    const ExecutionPlan prefetch = PlanOnce();
    REQUIRE(Idle(prefetch));
    const auto reads = DiskOps(prefetch);
    REQUIRE(reads.size() == 1u);

    // Failed Disk read drops the unreadable Disk entry and lets the request admit locally.
    AckDisk(reads[0], /*success=*/false, {0});
    CHECK(scheduler_->GetDiskStats().disk_blocks == 0u);
    CHECK(scheduler_->GetDiskStats().failed_reads == 1u);
    const ExecutionPlan admitted = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(admitted);
    REQUIRE(batch != nullptr);
    CHECK(batch->extend_prefix_lens == std::vector<std::int32_t>{4});
}

TEST_CASE_METHOD(scheduler_test::Prepared<DiskTierKvEventsTest>,
                 "DiskTierKvEventsTest.SaturatedDiskCreditsDeferRetryUntilInFlightOperationFinishes") {
    Tick(1);
    SeedOnHost();
    const auto writes = DiskOps(PlanOnce());
    REQUIRE(writes.size() == 1u);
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
    REQUIRE_FALSE(first_reads.empty());
    // While in-flight operations occupy all credits, another round emits no duplicate reads
    // and leaves waiting requests ready to retry once credits free up.
    const ExecutionPlan second = scheduler_->NextExecutionPlan({.allow_prefill = false});
    CHECK(DiskOps(second).empty());
    for (const auto& op : first_reads) {
        AckDisk(op, /*success=*/true);
    }
    const ExecutionPlan admitted = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(admitted);
    REQUIRE(batch != nullptr);
    CHECK_FALSE(batch->request_ids.empty());
}

TEST_CASE("DiskTierTest.DeviceOnlyAuxiliaryRowsCannotCompleteAHostSuffix") {
    for (const auto kind : {AttnKind::kState, AttnKind::kSlidingWindow}) {
        INFO(static_cast<int>(kind));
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
        CHECK(cache.coordinator.GetBoundaryEventStatus(tip, 0, /*disk_enabled=*/true).host_publishable);

        const CacheKey device_root{.content_hash = ContentHash{prompt.hashes.front()}};
        const auto root_location = cache.coordinator.Store().LocationOf(cache.device, 0, device_root);
        REQUIRE(root_location);
        REQUIRE(cache.coordinator.Evictor().EvictCachedBlockAlone(
            0, *root_location, &CacheEvictor::DeviceEvictionStats::admission, /*write_back_segment=*/nullptr));
        auto auxiliary = tip;
        auxiliary.group_id = 1;
        cache.EvictFromHost(std::span{&auxiliary, 1});
        REQUIRE(cache.coordinator.Store().Groups()[1].Index().Contains(cache.device, auxiliary));
        const bool recovers = kind == AttnKind::kState;
        CHECK(cache.coordinator.GetBoundaryEventStatus(tip, 0, /*disk_enabled=*/true).host_publishable == recovers);
        CHECK((cache.HostHitTokens(prompt) == static_cast<std::int32_t>(prompt.tokens.size())) == recovers);
    }
}

TEST_CASE("DiskTierTest.HybridStateDiskOnlyResidencyAndHotDescendantVisibility") {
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
        CHECK(cache.coordinator
                  .GetBoundaryEventStatus(CacheKey{.content_hash = ContentHash{h}}, 0,
                                          /*disk_enabled=*/true)
                  .host_publishable);
    }

    // Evicting P3 State too makes all pages Disk-only and notifies every ancestor with kLowerTierResidency.
    observed.clear();
    cache.EvictFromHost(std::vector<CacheKey>{CacheKey{.group_id = 1, .content_hash = p3}});
    for (const auto& h : turn2.hashes) {
        const ContentHash ch{h};
        CHECK(std::ranges::find(observed, ch) != observed.end());
        const auto st =
            cache.coordinator.GetBoundaryEventStatus(CacheKey{.content_hash = ch}, 0, /*disk_enabled=*/true);
        CHECK_FALSE(st.host_publishable);
        CHECK(st.disk_publishable);
    }

    // Prefetching P3 State back to Host restores host_publishable and notifies P1.
    observed.clear();
    StorageLease read = cache.disks.StartRead(turn2.Prefix());
    REQUIRE(read);
    REQUIRE(cache.disks.TakeCommands().size() == 1u);
    cache.disks.Complete(cache::DiskDone{.op_id = read.OperationId(), .success = true});
    CHECK(std::ranges::find(observed, p1) != observed.end());
    for (const auto& h : turn2.hashes) {
        CHECK(cache.coordinator
                  .GetBoundaryEventStatus(CacheKey{.content_hash = ContentHash{h}}, 0,
                                          /*disk_enabled=*/true)
                  .host_publishable);
    }
    CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(cache.coordinator).empty());
}

TEST_CASE("DiskTierTest.HybridPeerListAndPinKeepsDeviceStateWhenKvIsOnDisk") {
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
    REQUIRE(AdmitForTest(cache.coordinator, tables, static_cast<std::int32_t>(prompt.tokens.size())));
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
        REQUIRE(location);
        REQUIRE(cache.coordinator.Evictor().EvictCachedBlockAlone(
            0, *location, &CacheEvictor::DeviceEvictionStats::admission, /*write_back_segment=*/nullptr));
    }

    const cache::PeerLookup lookup{.lease = {.reader = "tp8-reader", .id = 1},
                                   .prefix_hashes = prompt.hashes,
                                   .tokens = prompt.tokens,
                                   .max_tokens = static_cast<std::int32_t>(prompt.tokens.size())};
    const PeerAnswer answer = PeerExports::AnswerLookup(cache.coordinator, lookup, /*include_disk=*/true);
    REQUIRE(answer.num_tokens == static_cast<std::int32_t>(prompt.tokens.size()));
    REQUIRE(answer.pages.size() == 3u);
    auto find_page = [&](std::uint32_t group, std::int32_t slot) {
        const auto it = std::ranges::find_if(answer.pages,
                                             [&](const PeerPage& p) { return p.group_id == group && p.slot == slot; });
        CHECK(it != answer.pages.end());
        return it != answer.pages.end() ? *it : PeerPage{};
    };
    CHECK(find_page(0u, 0).tier == CacheTier::kDisk);
    CHECK(find_page(0u, 1).tier == CacheTier::kDisk);
    CHECK(find_page(1u, kPeerStateSlot).tier == CacheTier::kDevice);

    PeerConfig peer_cfg{.name = "holder",
                        .incarnation = 1,
                        .max_leases = 4,
                        .lookup_timeout_us = 1000,
                        .min_fetch_tokens = kGrain,
                        .landing_tier = PeerLandingTier::kDevice,
                        .max_host_landing_bytes = 0,
                        .host_ready_timeout_us = 0,
                        .versioned_shards = true};
    PeerExports exports{peer_cfg};
    REQUIRE(exports.Pin(cache.coordinator, lookup, answer));
    CHECK(exports.NumPinnedBlocks() == 3u);
    {
        INFO("Disk + Device pins hold blocks");
        CHECK_FALSE(cache.coordinator.ClearCache());
    }

    exports.Release(answer.lease);
    CHECK(exports.NumPinnedBlocks() == 0u);
    CHECK(exports.NumLeases() == 0u);
    CHECK(cache.coordinator.ClearCache());
}

TEST_CASE("DiskTierTest.HybridPeerListWithoutDiskKeepsDeviceStateWhenKvIsOnHost") {
    // Regression test for P2-1: when Device KV is evicted (split_tokens == 0)
    // while Host KV and a Device State checkpoint are both present, both
    // `AnswerLookupWithoutDisk` (`ListPrefix`) and `ExportPrefix` must report
    // the Device State checkpoint (`kDevice`) alongside Host KV (`kHost`).
    DiskTierCache cache(FullAndState(), 16);
    const Prompt prompt(2, 83);
    std::vector<BlockTable> tables(2);
    REQUIRE(AdmitForTest(cache.coordinator, tables, static_cast<std::int32_t>(prompt.tokens.size())));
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
        REQUIRE(host_blk);
        cache.coordinator.Host().CacheHostBlock(host_blk, key, std::nullopt);
        const auto dev_loc = cache.coordinator.Store().LocationOf(cache.device, 0, key);
        REQUIRE(dev_loc);
        REQUIRE(cache.coordinator.Evictor().EvictCachedBlockAlone(
            0, *dev_loc, &CacheEvictor::DeviceEvictionStats::admission, /*write_back_segment=*/nullptr));
    }

    const cache::PeerLookup lookup{.lease = {.reader = "no-disk-reader", .id = 1},
                                   .prefix_hashes = prompt.hashes,
                                   .tokens = prompt.tokens,
                                   .max_tokens = static_cast<std::int32_t>(prompt.tokens.size())};
    const PeerAnswer answer = PeerExports::AnswerLookup(cache.coordinator, lookup, /*include_disk=*/false);
    REQUIRE(answer.num_tokens == static_cast<std::int32_t>(prompt.tokens.size()));
    REQUIRE(answer.pages.size() == 3u);
    auto find_page = [&](std::uint32_t group, std::int32_t slot) {
        const auto it = std::ranges::find_if(answer.pages,
                                             [&](const PeerPage& p) { return p.group_id == group && p.slot == slot; });
        CHECK(it != answer.pages.end());
        return it != answer.pages.end() ? *it : PeerPage{};
    };
    CHECK(find_page(0u, 0).tier == CacheTier::kHost);
    CHECK(find_page(0u, 1).tier == CacheTier::kHost);
    CHECK(find_page(1u, kPeerStateSlot).tier == CacheTier::kDevice);

    const auto exported = cache.coordinator.ExportPrefix(cache.coordinator.Prober().ProbePromptPrefix(prompt.Prefix()));
    CHECK(exported.num_tokens == answer.num_tokens);
    REQUIRE(exported.blocks.size() == 3u);
    CHECK(exported.blocks[2].tier == CacheTier::kDevice);
}

TEST_CASE("DiskTierTest.ShardedDiskPrefetchPreservesDiskBlockOwnerBucket") {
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
    REQUIRE(AdmitForTest(cache.coordinator, tables, static_cast<std::int32_t>(prompt.tokens.size())));
    CacheCompletedBlocksForTest(cache.coordinator, tables, prompt.hashes,
                                CacheCoordinatorTestAccess::NextAccessEpoch(cache.coordinator),
                                /*first_new_prefix_page=*/0, static_cast<std::int32_t>(prompt.tokens.size()),
                                CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                /*publish_state=*/true);
    cache.coordinator.Free(tables);
    std::vector<CacheKey> keys = cache.DeviceKeys(prompt);
    REQUIRE(keys.size() == 6u);  // 5 KV pages + 1 State checkpoint
    std::int32_t kv_idx = 0;
    for (const CacheKey& key : keys) {
        const std::int32_t bucket = key.group_id == 0 ? ((kv_idx++ + 3) % 8) : 0;
        CacheBlockRef block = cache.coordinator.Host().AcquireHostBlock(key.group_id, bucket);
        REQUIRE(block);
        cache.coordinator.Host().CacheHostBlock(block, key, std::nullopt);
    }
    REQUIRE(cache.coordinator.ClearDeviceCache());

    // Clean Host -> Disk (Disk preserves each Host block's owner bucket).
    const DiskOperation write = cache.Clean(keys);
    REQUIRE(write.group_ids.size() == 6u);
    cache.disks.Complete(cache::DiskDone{.op_id = write.op_id, .success = true});
    cache.EvictFromHost(keys);

    // Prefetch Disk -> Host: every row must pair equal-owner Host and Disk blocks.
    StorageLease read = cache.disks.StartRead(prompt.Prefix());
    REQUIRE(read);
    const auto ops = cache.disks.TakeCommands();
    REQUIRE(ops.size() == 1u);
    const DiskOperation& op = ops[0];
    REQUIRE(op.group_ids.size() == 6u);
    for (std::size_t row = 0; row < op.group_ids.size(); ++row) {
        if (op.group_ids[row] == 0u) {
            {
                INFO("row " << row << " paired Host and Disk blocks from different KVP8 owners");
                CHECK((op.host_blocks[row] - 1) % 8 == (op.disk_blocks[row] - 1) % 8);
            }
        }
    }
    cache.disks.Complete(cache::DiskDone{.op_id = op.op_id, .success = true});
    for (const CacheKey& key : keys) {
        CHECK(cache.OnHost(key));
    }
}

TEST_CASE("DiskTierTest.ShardedDiskPrefetchMixedTiersPreservesOwners") {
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
    REQUIRE(AdmitForTest(cache.coordinator, tables, static_cast<std::int32_t>(prompt.tokens.size())));
    CacheCompletedBlocksForTest(cache.coordinator, tables, prompt.hashes,
                                CacheCoordinatorTestAccess::NextAccessEpoch(cache.coordinator),
                                /*first_new_prefix_page=*/0, static_cast<std::int32_t>(prompt.tokens.size()),
                                CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                /*publish_state=*/true);
    cache.coordinator.Free(tables);
    std::vector<CacheKey> keys = cache.DeviceKeys(prompt);
    REQUIRE(keys.size() == 6u);
    std::int32_t kv_idx = 0;
    for (const CacheKey& key : keys) {
        const std::int32_t bucket = key.group_id == 0 ? ((kv_idx++ + 5) % 8) : 0;
        CacheBlockRef block = cache.coordinator.Host().AcquireHostBlock(key.group_id, bucket);
        REQUIRE(block);
        cache.coordinator.Host().CacheHostBlock(block, key, std::nullopt);
    }
    REQUIRE(cache.coordinator.ClearDeviceCache());
    const DiskOperation write = cache.Clean(keys);
    cache.disks.Complete(cache::DiskDone{.op_id = write.op_id, .success = true});
    // Evict only pages 2..4 + State from Host; keep pages 0..1 on Host.
    std::vector<CacheKey> tail_keys(keys.begin() + 2, keys.end());
    cache.EvictFromHost(tail_keys);

    StorageLease read = cache.disks.StartRead(prompt.Prefix());
    REQUIRE(read);
    const auto ops = cache.disks.TakeCommands();
    REQUIRE(ops.size() == 1u);
    const DiskOperation& op = ops[0];
    REQUIRE(op.group_ids.size() == 4u);  // only the 3 Disk KV tail pages + State
    for (std::size_t row = 0; row < op.group_ids.size(); ++row) {
        if (op.group_ids[row] == 0u) {
            CHECK((op.host_blocks[row] - 1) % 8 == (op.disk_blocks[row] - 1) % 8);
        }
    }
    cache.disks.Complete(cache::DiskDone{.op_id = op.op_id, .success = true});
    for (const CacheKey& key : keys) {
        CHECK(cache.OnHost(key));
    }
}

TEST_CASE("DiskTierTest.DiskNodeEntriesIncludesDiskOnlyStateCheckpoint") {
    // Regression test for Fix #3: CacheStore::NodeEntries(disk_pool, node) must
    // check `BoundaryTree::kDisk` (not `kDevice`) so Disk-only State checkpoints
    // are enumerated even when neither Device nor Host holds a checkpoint.
    DiskTierCache cache(FullAndState(), 16);
    const Prompt prompt(2, 101);
    const std::vector<CacheKey> keys = cache.OnHostOnly(prompt);
    cache.disks.Complete(cache::DiskDone{.op_id = cache.Clean(keys).op_id, .success = true});
    cache.EvictFromHost(keys);

    const BoundaryTree::Node* tip = cache.coordinator.Store().Boundaries().Find(ContentHash{prompt.hashes.back()});
    REQUIRE(tip != nullptr);
    REQUIRE_FALSE(tip->HasCheckpoint(BoundaryTree::kDevice));
    REQUIRE_FALSE(tip->HasCheckpoint(BoundaryTree::kHost));
    REQUIRE(tip->HasCheckpoint(BoundaryTree::kDisk));

    const auto entries = cache.coordinator.Store().NodeEntries(*cache.coordinator.Store().DiskPool(), *tip);
    const bool found_state =
        std::ranges::any_of(entries, [](const CacheStore::NodeEntry& e) { return e.group_id == 1; });
    const bool found_full =
        std::ranges::any_of(entries, [](const CacheStore::NodeEntry& e) { return e.group_id == 0; });
    CHECK(found_state);
    CHECK(found_full);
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
    REQUIRE(stored.size() == 1u);
    REQUIRE(std::holds_alternative<KvBlockStoredEvent>(stored[0]));
    CHECK(std::get<KvBlockStoredEvent>(stored[0]).medium == KvEventMedium::kDisk);

    bool notified = false;
    cache.coordinator.SetCacheMutationSink([&](const CacheKey& key, CacheMutation mutation) {
        notified |= key.content_hash == boundary.content_hash && mutation == CacheMutation::kLowerTierResidency;
    });
    invalidate();
    REQUIRE(notified);
    const auto removed = project();
    REQUIRE(removed.size() == 1u);
    REQUIRE(std::holds_alternative<KvBlockRemovedEvent>(removed[0]));
    const auto& event = std::get<KvBlockRemovedEvent>(removed[0]);
    CHECK(event.medium == KvEventMedium::kDisk);
    CHECK(event.block_hashes == (std::vector<std::uint64_t>{hash}));
    CHECK(project().empty());
    cache.coordinator.SetCacheMutationSink(nullptr);
}

TEST_CASE("DiskTierTest.SwaDiskOnlyBoundaryReportsDiskPublishable") {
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
        REQUIRE(keys.size() == 2u);
        CopyToDisk(cache, keys);
        cache.EvictFromHost(std::span{keys}.subspan(1));
        ExpectDiskBoundaryWithdrawal(cache, prompt, [&] {
            if (disable) {
                cache.disks.Disable();
            } else {
                StorageLease read = cache.disks.StartRead(prompt.Prefix());
                REQUIRE(read);
                const auto commands = cache.disks.TakeCommands();
                REQUIRE(commands.size() == 1u);
                REQUIRE(commands[0].group_ids == (std::vector<std::uint32_t>{1}));
                cache.disks.Complete(
                    cache::DiskDone{.op_id = read.OperationId(), .success = false, .failed_rows = {0}});
                CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[0]));
            }
        });
        CHECK(cache.OnHost(keys[0]));
        CHECK(cache.HostHitTokens(prompt) == 0);
    }
}

TEST_CASE("DiskTierTest.LosingOneOfMultipleStateGroupsWithdrawsDiskBoundary") {
    auto specs = FullAndState();
    specs.push_back(specs.back());
    for (bool disk_history : {false, true}) {
        DiskTierCache cache(specs, 16);
        const Prompt prompt(1, 109);
        const auto keys = cache.OnHostOnly(prompt);
        REQUIRE(keys.size() == 3u);
        CopyToDisk(cache, keys);
        if (disk_history) cache.EvictFromHost(std::span{keys}.first(1));
        cache.EvictFromHost(std::span{keys}.subspan(1, 1));  // State siblings leave Host together.
        ExpectDiskBoundaryWithdrawal(cache, prompt,
                                     [&] { CHECK(cache.coordinator.Disk().DropUnreadableEntry(keys[1])); });
        CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[0]));
        CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[2]));
        CHECK(cache.HostHitTokens(prompt) == 0);
    }
}

TEST_CASE("DiskTierTest.SwaPartialHostEvictionAtMultiBlockBoundaryReportsDiskPublishable") {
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
    CHECK_FALSE(before.device_publishable);
    CHECK(before.host_publishable);
    CHECK(before.disk_publishable);

    std::vector<CacheKey> tip_swa_keys;
    for (const CacheKey& key : keys) {
        if (key.group_id == 1 && key.content_hash == tip_hash) {
            tip_swa_keys.push_back(key);
        }
    }
    REQUIRE(tip_swa_keys.size() == 2u);

    bool notified_tip = false;
    cache.coordinator.SetCacheMutationSink([&](const CacheKey& key, CacheMutation mutation) {
        if (mutation == CacheMutation::kLowerTierResidency && key.content_hash == tip_hash) {
            notified_tip = true;
        }
    });

    // Evict only ONE of the two required SWA blocks at the tip boundary from Host.
    cache.EvictFromHost(std::vector<CacheKey>{tip_swa_keys.front()});

    CHECK(notified_tip);
    const auto after =
        cache.coordinator.GetBoundaryEventStatus(CacheKey{.content_hash = tip_hash}, 0, /*disk_enabled=*/true);
    CHECK_FALSE(after.device_publishable);
    CHECK_FALSE(after.host_publishable);
    CHECK(after.disk_publishable);
}

TEST_CASE("DiskTierTest.SwaDiskOnlyBoundaryWithStateChecksDescendantWindow") {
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
    REQUIRE(swa_keys.size() == 2u);
    cache.EvictFromHost(swa_keys);

    // At the tip (page 2), no deeper child holds a RAM checkpoint -> Disk publishable.
    const auto tip_status = cache.coordinator.GetBoundaryEventStatus(
        CacheKey{.content_hash = ContentHash{prompt.hashes[2]}}, 0, /*disk_enabled=*/true);
    CHECK_FALSE(tip_status.device_publishable);
    CHECK_FALSE(tip_status.host_publishable);
    CHECK(tip_status.disk_publishable);

    // The middle boundary is a structural ancestor of the Disk route.
    const auto mid_status = cache.coordinator.GetBoundaryEventStatus(
        CacheKey{.content_hash = ContentHash{prompt.hashes[1]}}, 0, /*disk_enabled=*/true);
    CHECK_FALSE(mid_status.device_publishable);
    CHECK_FALSE(mid_status.host_publishable);
    CHECK(mid_status.disk_publishable);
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

TEST_CASE("DiskTierTest.IncrementalBoundaryRoutesAgreeWithRebuild") {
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
        REQUIRE(block);
        coordinator.Host().CacheHostBlock(block, key, std::nullopt);
    }
    const auto snapshot = [&] {
        std::vector<std::array<std::size_t, 10>> routes;
        const auto capture = [&](const CacheKey& key, std::int32_t tail_tokens) {
            const auto* node = tree.Find(key.content_hash);
            CHECK(node != nullptr);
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
        CHECK(incremental == snapshot());
    };
    // Host entries can register before the publication links the roots.
    const auto* tip = tree.Find(tail.hash);
    REQUIRE(tip != nullptr);
    CHECK(tip->parent == nullptr);
    compare();
    CHECK_FALSE(tip->routes.endpoint_ram);
    auto publication = tree.LinkPublication(
        CompletedPages{.tokens = prompt.tokens, .prefix_hashes = prompt.hashes, .tail = tail, .publish_state = true});
    compare();
    CHECK(tip->parent == tree.Find(ContentHash{prompt.hashes.back()}));
    CHECK(tip->routes.endpoint_ram);

    std::vector<BlockTable> tables(specs.size());
    REQUIRE(AdmitForTest(coordinator, tables, 23));
    coordinator.CacheCompletedBlocks(
        tables,
        {.completed_pages =
             CompletedPages{
                 .tokens = prompt.tokens, .prefix_hashes = prompt.hashes, .tail = tail, .publish_state = true},
         .num_computed_tokens = 23},
        CacheCoordinatorTestAccess::NextAccessEpoch(coordinator));
    coordinator.Free(tables);
    compare();
    CHECK(coordinator.BoundaryEventStatusFor(keys[5], 3).device_publishable);

    CopyToDisk(cache, keys);
    REQUIRE(coordinator.ClearDeviceCache());
    // Lose the RAM route by removing only the State checkpoint.
    cache.EvictFromHost(std::span{keys}.subspan(6, 1));
    compare();
    CHECK_FALSE(tip->routes.endpoint_ram);
    CHECK(tip->routes.endpoint_disk);
    CHECK(coordinator.BoundaryEventStatusFor(keys[5], 3).disk_publishable);

    // Remove a Full-history page on both lower tiers, leaving the endpoints indexed.
    cache.EvictFromHost(std::span{keys}.subspan(2, 1));
    REQUIRE(coordinator.Disk().DropUnreadableEntry(keys[2]));
    compare();
    CHECK_FALSE(tip->routes.endpoint_disk);
}

TEST_CASE("DiskTierTest.MovingARoutedRootUpdatesItsNewParent") {
    DiskTierCache cache(FullAndState(), 16);
    const Prompt child(1, 8);
    const auto child_keys = cache.OnHostOnly(child);
    auto& coordinator = cache.coordinator;
    coordinator.RefreshBoundaryRoutes(true);
    auto& tree = CacheCoordinatorTestAccess::Store(coordinator).Boundaries();
    auto* child_node = tree.Find(child_keys.front().content_hash);
    REQUIRE(child_node != nullptr);
    REQUIRE(child_node->routes.ram_route);

    Prompt parent(1, 9);
    const CacheKey parent_key{.group_id = 0, .content_hash = ContentHash{parent.hashes.front()}};
    auto block = coordinator.Host().AcquireHostBlock(0, 0);
    REQUIRE(block);
    coordinator.Host().CacheHostBlock(block, parent_key, std::nullopt);
    auto hold = tree.LinkPublication(CompletedPages{.tokens = parent.tokens, .prefix_hashes = parent.hashes});
    coordinator.RefreshBoundaryRoutes(true);
    const auto* parent_node = tree.Find(parent_key.content_hash);
    REQUIRE(parent_node != nullptr);
    CHECK_FALSE(parent_node->routes.ram_route);

    // Link an existing routed root below a parent whose own State is absent.
    parent.tokens.insert(parent.tokens.end(), child.tokens.begin(), child.tokens.end());
    parent.hashes.push_back(child.hashes.front());
    auto linked = tree.LinkPublication(
        CompletedPages{.tokens = parent.tokens, .prefix_hashes = parent.hashes, .first_new_prefix_page = 1});
    coordinator.RefreshBoundaryRoutes(true);
    CHECK(child_node->parent == parent_node);
    CHECK(child_node->routes.ram_route);
    CHECK(parent_node->routes.ram_route);
    CHECK(parent_node->routes.ram_children == 1u);
    CHECK_FALSE(parent_node->routes.endpoint_ram);
    coordinator.RefreshBoundaryRoutes(false);
    coordinator.RefreshBoundaryRoutes(true);
    CHECK(parent_node->routes.ram_route);
    CHECK(parent_node->routes.ram_children == 1u);
}

TEST_CASE("DiskTierTest.BoundaryRoutesAndKvEventsScaleWithNewDecodePages") {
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
        REQUIRE(blocks.size() == 1u);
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
        REQUIRE(changed.size() == 1u);
        REQUIRE(changed.front() == key.content_hash);
        REQUIRE(status.device_publishable);
        REQUIRE(batch.Size() == 1u);
        // Appending one decode page must visit only the new boundary and check
        // at most its immediate parent (O(1) per page, never O(depth)).
        REQUIRE(route_stats.visited_nodes <= 2u);
        REQUIRE(route_stats.ancestor_steps <= 1u);
        REQUIRE(kv_stats.visited_nodes == 1u);
        total_route_visits += route_stats.visited_nodes;
        total_ancestor_steps += route_stats.ancestor_steps;
        total_kv_visits += kv_stats.visited_nodes;
        parent_hash = hash;
    }
    CHECK(total_route_visits <= static_cast<std::size_t>(2 * kPages));
    CHECK(total_ancestor_steps <= static_cast<std::size_t>(kPages));
    CHECK(total_kv_visits == static_cast<std::size_t>(kPages));
    const auto elapsed_ms = std::chrono::duration<double, std::milli>(elapsed).count();
    std::cout << "incremental_route_and_kv_event_ms" << "=" << (std::to_string(elapsed_ms)) << '\n';
}

TEST_CASE("DiskTierTest.BatchPrefillBoundaryRoutesScaleLinearlyWithPublishedPages") {
    constexpr std::int32_t kPageTokens = 64;
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
    const std::vector<std::int32_t> packing{1};
    for (const std::int32_t pages_count : {512, 2048}) {
        INFO(pages_count);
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
                REQUIRE(blocks.size() == 1u);
                coordinator.CacheDeviceBlock(
                    blocks.front(), CacheKey{.group_id = 0, .content_hash = ContentHash{hashes[i]}}, i,
                    CacheBoundaryKind::kChunk, CacheCoordinatorTestAccess::NextAccessEpoch(coordinator));
            }
        }
        CacheCoordinatorTestAccess::BoundaryRouteRefreshStats batch_stats;
        const auto batch_changed =
            CacheCoordinatorTestAccess::RefreshBoundaryRoutesWithStats(coordinator, /*disk_enabled=*/true, batch_stats);
        CHECK(batch_changed.size() == static_cast<std::size_t>(pages_count));
        CHECK(batch_stats.visited_nodes == static_cast<std::size_t>(pages_count));
        // Deduplicating while climbing uninitialized ancestors keeps work O(N)
        // instead of O(N^2) (at most N - 1 steps for an N-page chain).
        CHECK(batch_stats.ancestor_steps < static_cast<std::size_t>(pages_count));

        // Extending the already-initialized chain in a second batch must also
        // stay linear in the newly published suffix.
        {
            auto publication = tree.LinkPublication(
                CompletedPages{.tokens = tokens, .prefix_hashes = hashes, .first_new_prefix_page = pages_count});
            const std::array<std::int32_t, 1> bucket{0};
            for (std::int32_t i = pages_count; i < total_pages; ++i) {
                auto blocks = device.AcquireBlocksInBuckets(0, bucket);
                REQUIRE(blocks.size() == 1u);
                coordinator.CacheDeviceBlock(
                    blocks.front(), CacheKey{.group_id = 0, .content_hash = ContentHash{hashes[i]}}, i,
                    CacheBoundaryKind::kChunk, CacheCoordinatorTestAccess::NextAccessEpoch(coordinator));
            }
        }
        CacheCoordinatorTestAccess::BoundaryRouteRefreshStats ext_stats;
        const auto ext_changed =
            CacheCoordinatorTestAccess::RefreshBoundaryRoutesWithStats(coordinator, /*disk_enabled=*/true, ext_stats);
        CHECK(ext_changed.size() == static_cast<std::size_t>(kExtension));
        CHECK(ext_stats.visited_nodes == static_cast<std::size_t>(kExtension + 1));
        CHECK(ext_stats.ancestor_steps <= static_cast<std::size_t>(kExtension));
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
        REQUIRE(blks.size() == 1u);
        coordinator.CacheDeviceBlock(blks.front(), key, block_idx, kind,
                                     CacheCoordinatorTestAccess::NextAccessEpoch(coordinator));
    }
    void CacheHost(const CacheKey& key) {
        auto blk = coordinator.Host().AcquireHostBlock(key.group_id, 0);
        REQUIRE(blk);
        coordinator.Host().CacheHostBlock(blk, key, std::nullopt);
    }
    void CacheDisk(const CacheKey& key) {
        const std::array group{key.group_id};
        const std::array<std::int32_t, 1> bucket{0};
        auto batch = coordinator.Disk().AcquireDiskBlocks(group, bucket);
        REQUIRE(batch.allocated == 1u);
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
        CHECK(incremental == CaptureForestRoutes(coordinator));
    }
};

TEST_CASE("DiskTierTest.BatchedHostToDiskCleaningPrunesUnchangedDescendantChain") {
    constexpr std::int32_t kPages = 2048;
    constexpr std::int32_t kBatchPages = 64;
    constexpr std::int32_t kPageTokens = 64;
    for (const bool hybrid : {false, true}) {
        INFO(hybrid);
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
            {
                INFO("batch start=" << start);
                CHECK(stats.visited_nodes == static_cast<std::size_t>(kBatchPages));
            }
            {
                INFO("batch start=" << start);
                CHECK(stats.ancestor_steps == 0u);
            }
            {
                INFO("batch start=" << start);
                CHECK(stats.examined_child_links == 0u);
            }
            {
                INFO("batch start=" << start);
                CHECK(changed.size() == static_cast<std::size_t>(kBatchPages));
            }
        }
        env.ExpectMatchesRebuild();
        for (int idle = 0; idle < 2; ++idle) {
            CacheCoordinatorTestAccess::BoundaryRouteRefreshStats idle_stats;
            CHECK(env.RefreshWithStats(idle_stats).empty());
            CHECK(idle_stats.visited_nodes == 0u);
            CHECK(idle_stats.ancestor_steps == 0u);
        }
    }
}

TEST_CASE("DiskTierTest.HighFanoutSharedPrefixPrunesUntouchedLeafBranches") {
    constexpr std::int32_t kSharedPages = 4;
    constexpr std::int32_t kBranches = 1024;
    for (const bool hybrid : {false, true}) {
        INFO(hybrid);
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
            CHECK(stats.visited_nodes == static_cast<std::size_t>(kSharedPages));
            CHECK(stats.examined_child_links == 0u);
            CHECK(changed.size() == static_cast<std::size_t>(kSharedPages));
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
                REQUIRE(env.coordinator.ClearDeviceCache());
            }
            CacheCoordinatorTestAccess::BoundaryRouteRefreshStats stats;
            env.RefreshWithStats(stats);
            CHECK(stats.visited_nodes <= 3u);
            CHECK(stats.examined_child_links <= 3u);
            env.ExpectMatchesRebuild();
        }

        // 3. Partial Device load on shared page 3: Full-only prunes immediately (1 node, 0 child links), while hybrid
        //    SWA refreshes the 1,024 leaves whose sliding window overlaps page 3.
        env.CacheDevice(
            CacheKey{.group_id = hybrid ? 1u : 0u, .content_hash = ContentHash{shared.hashes[3]}, .page_offset = 0}, 6,
            CacheBoundaryKind::kChunk);
        CacheCoordinatorTestAccess::BoundaryRouteRefreshStats stats;
        env.RefreshWithStats(stats);
        CHECK(stats.visited_nodes == (hybrid ? static_cast<std::size_t>(1 + kBranches) : 1u));
        CHECK(stats.examined_child_links == (hybrid ? static_cast<std::size_t>(kBranches) : 0u));
        env.ExpectMatchesRebuild();
    }
}

TEST_CASE("DiskTierTest.RandomHybridTreeMutationsMatchFullBoundaryRouteRebuild") {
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
                    REQUIRE(env.coordinator.Disk().DropUnreadableEntry(key));
                } else {
                    env.CacheDisk(key);
                }
            }
        }
        INFO(round);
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

TEST_CASE("DiskGdsTest.ReusingAHostPeerMustPinItUntilTheWriteBackReleasesIt") {
    DiskTierCache cache(FullAndState(), /*disk_parents=*/16, Limits(), /*host_parents=*/3);
    ConfigureDiskGds(cache);
    auto& coordinator = cache.coordinator;
    const Prompt prompt(2, 405);
    auto tables = cache.OnDevice(prompt);
    coordinator.Free(tables);
    const auto keys = cache.DeviceKeys(prompt);
    REQUIRE(keys.size() == 3u);
    for (const auto& key : keys) {
        auto block = coordinator.Host().AcquireHostBlock(key.group_id, 0);
        REQUIRE(block);
        coordinator.Host().CacheHostBlock(block, key, std::nullopt);
    }
    CopyToDisk(cache, keys);
    REQUIRE(cache.host.NumEmptyLcmBlocks() == 0);
    const auto& key = keys.front();
    const auto& index = coordinator.Store().Groups()[key.group_id].Index();
    const auto* node = coordinator.Store().Boundaries().Find(key.content_hash);
    REQUIRE(node != nullptr);
    const auto is_clean = [&]() { return coordinator.Host().CleanReserveStatus(/*target_parents=*/3).meets_target; };
    REQUIRE(is_clean());
    REQUIRE(node->PinnedHostEntries() == 0);
    const auto before = index.Inspect(cache.host, key);
    REQUIRE(before);
    REQUIRE_FALSE(before->pinned);
    const auto location = coordinator.Store().LocationOf(cache.device, key.group_id, key);
    REQUIRE(location);
    {
        CacheEvictor::EvictedSegment segment;
        REQUIRE(coordinator.Evictor().EvictCachedBlockAlone(key.group_id, *location,
                                                            &CacheEvictor::DeviceEvictionStats::admission, &segment));
        REQUIRE(segment.members.size() == 1u);
        REQUIRE(segment.members.front().host_block);
        const auto snapshot = index.Inspect(cache.host, key);
        REQUIRE(snapshot);
        CHECK(snapshot->pinned);
        CHECK(node->PinnedHostEntries() == 1);
        CHECK_FALSE(is_clean());
    }
    const auto after = index.Inspect(cache.host, key);
    REQUIRE(after);
    CHECK_FALSE(after->pinned);
    CHECK(node->PinnedHostEntries() == 0);
    CHECK(is_clean());
}

TEST_CASE("DiskGdsTest.CleaningGatesTheTipAndPreservesColdAncestorDependencies") {
    for (bool disk_tip : {false, true}) {
        INFO(disk_tip);
        auto limits = GdsDiskLimits();
        limits.min_clean_tokens = 12;
        limits.require_reuse_for_cleaning = true;
        DiskTierCache cache(FullAndState(), 32, limits);
        ConfigureDiskGds(cache);
        const auto short_keys = cache.OnHostOnly(Prompt(2, 1));
        const auto long_keys = cache.OnHostOnly(Prompt(4, 2));
        cache.disks.StartCleaning();
        CHECK(cache.disks.TakeCommands().empty());
        // Reuse both tips: the short branch stays gated by length. Cold
        // ancestors still belong to the eligible long branch's Disk closure.
        for (const auto& key : {short_keys[1], long_keys[3]}) {
            const std::array tip{key};
            auto& index = cache.coordinator.Store().Groups()[0].Index();
            const auto probe = FullAttnMatcher{}.Probe(index, cache.host, tip, 0, 1, /*extra_hits=*/nullptr);
            const auto reused = index.AcquireMatched(cache.host, tip, 0, probe,
                                                     CacheCoordinatorTestAccess::NextAccessEpoch(cache.coordinator),
                                                     /*session=*/nullptr);
            REQUIRE(reused.blocks.size() == 1u);
        }
        const std::array tip{long_keys[3]};
        if (disk_tip) {
            CopyToDisk(cache, tip);
            cache.EvictFromHost(tip);
        }
        cache.disks.StartCleaning();
        const auto writes = cache.disks.TakeCommands();
        REQUIRE(writes.size() == 1u);
        CHECK(writes[0].group_ids.size() == (long_keys.size() - (disk_tip ? 1u : 0u)));
        cache.disks.Complete(cache::DiskDone{writes[0].op_id, true});
        for (const auto& key : long_keys) CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
        for (const auto& key : short_keys) CHECK_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
    }
}

TEST_CASE("DiskGdsTest.CleaningLeavesReadCreditsAndPartialHostCreditsRemainRetryable") {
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
    REQUIRE(first_read.lease);
    const auto second_read = cache.disks.TryStartRead(second.Prefix(), /*local_tokens=*/0);
    CHECK_FALSE(second_read.lease);
    CHECK(second_read.retryable);
    cache.disks.TakeCommands();
    cache.disks.Complete(cache::DiskDone{first_read.lease.OperationId(), true});

    auto write_limits = GdsDiskLimits();
    write_limits.max_blocks_per_operation = 1;
    DiskTierCache writing(FullAndState(), 32, write_limits);
    ConfigureDiskGds(writing);
    writing.OnHostOnly(Prompt(2, 3));
    writing.OnHostOnly(Prompt(2, 4));
    writing.disks.StartCleaning();
    REQUIRE(writing.disks.TakeCommands().size() == 1u);
    writing.disks.StartCleaning();
    CHECK(writing.disks.TakeCommands().empty());
    CHECK(writing.disks.HasReadCredits());
}

TEST_CASE("DiskGdsTest.DiskAncestorProtectsHostStateAndReadArrivalDoesNotCountAsReuse") {
    DiskTierCache cache(FullAndState(), 32, GdsDiskLimits());
    ConfigureDiskGds(cache);
    const Prompt a(4, 1), b(1, 2);
    const auto a_keys = cache.OnHostOnly(a);
    const auto b_keys = cache.OnHostOnly(b);
    {
        const auto used = cache.coordinator.ExportListing(
            cache.coordinator.Prober().ListPrefix(cache.coordinator.Prober().ProbePromptPrefix(b.Prefix())));
        REQUIRE(used.num_tokens > 0);
    }
    CopyToDisk(cache, std::span{a_keys}.first(1));
    cache.EvictFromHost(std::span{a_keys}.first(1));
    const ContentHash hash{a.hashes.back()};
    auto& store = cache.coordinator.Store();
    const auto route = ResolveBoundaryRecovery(store, hash);
    CHECK_FALSE(route.ready);
    CHECK(route.disk_recoverable);
    CHECK_THAT(route.disk_read_cost, Catch::Matchers::WithinAbs(0.01, 1e-12));
    CHECK(cache.coordinator.GdsStats().broken_units == 0u);
    auto held = HoldFreeHost(cache);
    auto destination = cache.coordinator.Host().AcquireHostBlock(1, 0);
    REQUIRE(destination);
    CHECK(cache.coordinator.Host().ContainsHostCachedBlock(a_keys.back()));
    CHECK_FALSE(cache.coordinator.Host().ContainsHostCachedBlock(b_keys.back()));
    CHECK(cache.coordinator.GdsStats().host_watermark > 0);
    auto before = store.Checkpoints().RecoveryPoints();
    auto read = cache.disks.StartRead(a.Prefix());
    REQUIRE(read);
    auto commands = cache.disks.TakeCommands();
    REQUIRE(commands.size() == 1u);
    CHECK(commands[0].group_ids.size() == 1u);
    cache.disks.Complete(cache::DiskDone{read.OperationId(), true});
    CHECK(ResolveBoundaryRecovery(store, hash).ready);
    CHECK(cache.HostHitTokens(a) == 16);
    const auto after = store.Checkpoints().RecoveryPoints();
    REQUIRE(before.size() == after.size());
    CHECK_THAT(before.front().stamp, Catch::Matchers::WithinULP(static_cast<double>(after.front().stamp), 4));
    CHECK_THAT(before.front().host_stamp, Catch::Matchers::WithinULP(static_cast<double>(after.front().host_stamp), 4));
}

TEST_CASE("DiskGdsTest.RejectedHostSegmentRestoresCoverageBeforeLaterSingleRows") {
    DiskTierCache cache(FullAndState(), 32, GdsDiskLimits());
    ConfigureDiskGds(cache);
    const Prompt prompt(1, 1);
    const auto keys = cache.OnHostOnly(prompt);
    REQUIRE(keys.size() == 2u);
    CopyToDisk(cache, std::span{keys}.first(1));
    auto held = HoldFreeHost(cache);
    const std::array<std::uint32_t, 5> groups{1, 1, 1, 1, 1};
    const std::array<std::int32_t, 5> buckets{0, 0, 0, 0, 0};
    const std::array<std::size_t, 4> ends{2, 3, 4, 5};
    const auto& store = cache.coordinator.Store();
    // Only the clean KV page can leave. The two-row segment tries that
    // removal but cannot fit; one following row can use it, and no more can.
    auto selected =
        PlanTieredHostAllocation(store, cache.coordinator.Evictor().GdsRanker(), groups, buckets, ends, false, false);
    CHECK(selected.accepted == (std::vector<bool>{false, false, true, false, false}));
    REQUIRE(selected.plan->host_removals.size() == 1u);
    CHECK(selected.plan->host_removals.front().key == keys.front());
    CHECK(selected.plan->stats.host_clean_copies_released == 1u);
    CHECK(selected.plan->stats.host_copy_rejections == 4u);
    CHECK(selected.plan->losses.empty());
    CHECK(selected.plan->fresh_rejections.empty());
    CHECK_THAT(selected.plan->stats.host_watermark, Catch::Matchers::WithinULP(static_cast<double>(0), 4));
    for (const auto& key : keys) CHECK(cache.OnHost(key));

    std::pmr::monotonic_buffer_resource arena;
    auto victims = TieredVictims(selected.plan, &arena);
    CacheCoordinatorTestAccess::CommitVictims(cache.coordinator, victims);
    CHECK_FALSE(cache.OnHost(keys.front()));
    CHECK(cache.OnHost(keys.back()));
    CHECK(cache.host.NumEmptyLcmBlocks() == 1);
    CHECK(ResolveBoundaryRecovery(store, ContentHash{prompt.hashes.back()}).disk_recoverable);
    CHECK(cache.coordinator.GdsStats().logical_evictions == 0u);
    CHECK_THAT(cache.coordinator.GdsStats().host_watermark, Catch::Matchers::WithinULP(static_cast<double>(0), 4));
}

TEST_CASE("DiskGdsTest.OneAckReleasesPreservationHoldsBetweenSegments") {
    DiskTierCache cache(FullAndState(), /*disk_parents=*/8);
    ConfigureDiskGds(cache);
    auto& coordinator = cache.coordinator;
    TierTransferManager transfers(coordinator);
    // Each segment preserves its Host KV block until its State copy lands.
    struct Releases {
        HostCache& host;
        std::vector<std::int32_t> published;
    } releases{coordinator.Host(), {}};
    std::array<CacheBlockUniqueObserver, 2> observers;
    releases.published.reserve(observers.size());
    for (std::size_t i = 0; i < observers.size(); ++i) {
        const Prompt prompt(1, static_cast<std::int32_t>(i + 1));
        auto tables = cache.OnDevice(prompt);
        coordinator.Free(tables);
        const auto keys = cache.DeviceKeys(prompt);
        REQUIRE(keys.size() == 2u);
        auto block = coordinator.Host().AcquireHostBlock(0, 0);
        REQUIRE(block);
        coordinator.Host().CacheHostBlock(block, keys[0], std::nullopt);
        auto plan = std::make_shared<TieredGdsPlan>();
        plan->host_kept.push_back(keys[0]);
        plan->host_copies.push_back(keys[1]);
        for (const auto& key : keys) {
            const auto location = coordinator.Store().LocationOf(cache.device, key.group_id, key);
            REQUIRE(location);
            plan->device_removals.push_back({key.group_id, *location, key, false});
        }
        const auto eviction = TieredVictims(plan, std::pmr::get_default_resource());
        const CacheEvictor::VictimReasons reasons{
            .victim = &CacheEvictor::DeviceEvictionStats::admission,
            .stranded_suffix = &CacheEvictor::DeviceEvictionStats::stranded_suffix,
            .request_reclaim = &CacheEvictor::DeviceEvictionStats::request_reclaim};
        REQUIRE(coordinator.Evictor().EvictPlanned(eviction, /*write_back=*/true, reasons).empty());
        observers[i].Observe(
            block,
            [](void* context) noexcept {
                auto& seen = *static_cast<Releases*>(context);
                seen.published.push_back(seen.host.NumHostCachedBlocks());
            },
            &releases);
    }
    const auto op = transfers.StartEvictionStores();
    REQUIRE(op);
    REQUIRE(op->transfers.size() == 2u);
    REQUIRE(releases.published.empty());
    CHECK(transfers.CompleteWriteBack(op->op_id).size() == 2u);
    // The two KV entries are already cached. Each landing adds one State entry.
    CHECK(releases.published == (std::vector<std::int32_t>{3, 4}));
}

TEST_CASE("DiskGdsTest.OptionalRowsReclaimDeviceDuplicatesThenDiskCopiesWithoutLogicalLoss") {
    DiskTierCache cache(FullAndState(), 32, GdsDiskLimits());
    ConfigureDiskGds(cache);
    const Prompt old(1, 1), active(1, 2);
    const auto old_keys = cache.OnHostOnly(old);
    CopyToDisk(cache, std::span{old_keys}.first(1));
    auto tables = cache.OnDevice(active);
    const CacheKey duplicate{.group_id = 1, .content_hash = ContentHash{active.hashes.back()}};
    {
        auto block = cache.host.AcquireBlock(1);
        REQUIRE(block);
        cache.coordinator.Host().CacheHostBlock(block, duplicate, std::nullopt);
    }
    auto held = HoldFreeHost(cache);
    const std::array<std::uint32_t, 3> groups{1, 1, 1};
    const std::array<std::int32_t, 3> buckets{};
    auto placed = cache.coordinator.Host().AcquireHostCopies(groups, buckets);
    REQUIRE(placed.blocks.size() == groups.size());
    CHECK(placed.blocks[0]);
    CHECK(placed.blocks[1]);
    CHECK_FALSE(placed.blocks[2]);
    CHECK_FALSE(cache.OnHost(duplicate));
    CHECK_FALSE(cache.OnHost(old_keys.front()));
    CHECK(cache.OnHost(old_keys.back()));
    const auto& store = cache.coordinator.Store();
    const auto route = ResolveBoundaryRecovery(store, ContentHash{old.hashes.back()});
    CHECK(route.disk_recoverable);
    CHECK(route.disk_read_cost > 0);
    CHECK(ResolveBoundaryRecovery(store, duplicate.content_hash).device_ready);
    CHECK(cache.coordinator.GdsStats().host_clean_copies_released == 1u);
    CHECK(cache.coordinator.GdsStats().host_copy_rejections == 1u);
    CHECK(cache.coordinator.GdsStats().logical_evictions == 0u);
    CHECK(cache.coordinator.GdsStats().logical_rejections == 0u);
    CHECK_THAT(cache.coordinator.GdsStats().host_watermark, Catch::Matchers::WithinULP(static_cast<double>(0), 4));
    cache.coordinator.Free(tables);
}

TEST_CASE("DiskGdsTest.CleanStatePrecedesDirtyLossUnderBothPolicies") {
    for (bool gds : {false, true}) {
        INFO(gds);
        DiskTierCache cache(FullAndState(), 32, GdsDiskLimits());
        if (gds) ConfigureDiskGds(cache);
        const auto a = cache.OnHostOnly(Prompt(4, 1));
        const auto b = cache.OnHostOnly(Prompt(1, 2));
        CopyToDisk(cache, std::span{a}.last(1));
        auto held = HoldFreeHost(cache);
        auto block = cache.coordinator.Host().AcquireHostBlock(1, 0);
        REQUIRE(block);
        CHECK_FALSE(cache.coordinator.Host().ContainsHostCachedBlock(a.back()));
        CHECK(cache.coordinator.Host().ContainsHostCachedBlock(b.back()));
        CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(a.back()));
        const auto stats = cache.coordinator.GdsStats();
        CHECK_THAT(stats.host_watermark, Catch::Matchers::WithinULP(static_cast<double>(0), 4));
        CHECK(stats.logical_evictions == 0u);
        CHECK(stats.logical_rejections == 0u);
        if (gds) {
            CHECK(stats.host_clean_copies_released == 1u);
        }
    }
}

TEST_CASE("DiskGdsTest.BlockPlacementReclaimsDeadEntriesBeforeCleanCopies") {
    for (bool gds : {false, true}) {
        for (bool whole : {false, true}) {
            for (bool gap : {false, true}) {
                INFO(gds << ":" << whole << ":" << gap);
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
                REQUIRE(placed.stats.allocated == 1u);
                for (const auto& key : clean) CHECK(cache.OnHost(key));
                CHECK(std::ranges::count_if(dead, [&](const CacheKey& key) { return cache.OnHost(key); }) <
                      dead_before);
                CHECK(cache.coordinator.GdsStats().host_watermark == 0);
            }
        }
    }
}

TEST_CASE("DiskGdsTest.BlockPlacementReclaimsDeviceCopiesBeforeCleanCopies") {
    for (bool gds : {false, true}) {
        for (bool whole : {false, true}) {
            INFO(gds << ":" << whole);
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
            REQUIRE(placed.stats.allocated == 2u);
            for (const auto& key : clean) CHECK(cache.OnHost(key));
            for (const auto& key : duplicate) CHECK_FALSE(cache.OnHost(key));
            CHECK(cache.coordinator.Prober().ProbePromptPrefix(duplicate_prompt.Prefix()).device.num_common_tokens ==
                  4);
            CHECK(cache.coordinator.GdsStats().host_watermark == 0);
            cache.coordinator.Free(device_tables);
        }
    }
}

TEST_CASE("DiskGdsTest.BlockPlacementKeepsHostDescendantsOfADiskAncestorLive") {
    for (bool gds : {false, true}) {
        INFO(gds);
        DiskTierCache cache(FullAndState(), 32, GdsDiskLimits());
        if (gds) ConfigureDiskGds(cache);
        const auto clean = cache.OnHostOnly(Prompt(1, 1));
        CopyToDisk(cache, clean);
        const auto disk_backed = cache.OnHostOnly(Prompt(2, 2));
        CopyToDisk(cache, std::span{disk_backed}.first(1));
        cache.EvictFromHost(std::span{disk_backed}.first(1));
        auto held = HoldFreeHost(cache);
        auto block = cache.coordinator.Host().AcquireHostBlock(1, 0);
        REQUIRE(block);
        for (const auto& key : std::span{disk_backed}.subspan(1)) CHECK(cache.OnHost(key));
        CHECK(std::ranges::count_if(clean, [&](const CacheKey& key) { return cache.OnHost(key); }) < std::ssize(clean));
        CHECK(cache.coordinator.GdsStats().host_watermark == 0);
    }
}

TEST_CASE("DiskGdsTest.AFailedWholeLandingLeavesHostContentAndPolicyUnchanged") {
    for (bool gds : {false, true}) {
        INFO(gds);
        DiskTierCache cache(FullAndState(), 32, GdsDiskLimits());
        if (gds) ConfigureDiskGds(cache);
        const auto keys = cache.OnHostOnly(Prompt(1, 1));
        auto held = HoldFreeHost(cache);
        const auto before = cache.coordinator.GdsStats();
        const std::array<std::uint32_t, 3> groups{1, 1, 1};
        const std::array<std::int32_t, 3> buckets{0, 0, 0};
        auto landing = cache.coordinator.Host().AcquireHostLanding(groups, buckets);
        CHECK(landing.stats.allocated == 0u);
        for (const auto& key : keys) CHECK(cache.coordinator.Host().ContainsHostCachedBlock(key));
        const auto after = cache.coordinator.GdsStats();
        CHECK(after.committed_plans == before.committed_plans);
        CHECK(after.logical_evictions == before.logical_evictions);
        CHECK_THAT(after.host_watermark, Catch::Matchers::WithinULP(static_cast<double>(before.host_watermark), 4));
    }
}

TEST_CASE("DiskGdsTest.DiskRemovalInvalidatesRoutesEvenWhileAnIoOwnerKeepsTheBytes") {
    DiskTierCache cache(FullAndState(), 32, GdsDiskLimits());
    ConfigureDiskGds(cache);
    const Prompt prompt(3, 1);
    const auto keys = cache.OnHostOnly(prompt);
    CopyToDisk(cache, std::span{keys}.first(1));
    cache.EvictFromHost(std::span{keys}.first(1));
    auto source = cache.coordinator.Disk().AcquireDiskCachedBlock(keys[0]);
    const auto free_before = cache.disk.NumEmptyLcmBlocks();
    REQUIRE(cache.coordinator.Disk().DropUnreadableEntry(keys[0]));
    CHECK_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[0]));
    CHECK(cache.disk.NumEmptyLcmBlocks() == free_before);
    CHECK_FALSE(ResolveBoundaryRecovery(cache.coordinator.Store(), ContentHash{prompt.hashes.back()}).Available());
    CHECK(cache.coordinator.GdsStats().disk_route_losses == 1u);
    CHECK_THAT(cache.coordinator.GdsStats().host_watermark, Catch::Matchers::WithinULP(static_cast<double>(0), 4));
    source.reset();
    CHECK(cache.disk.NumEmptyLcmBlocks() == free_before + 1);
}

TEST_CASE("DiskGdsTest.CleaningUsesCurrentHostScoresInsteadOfAckOrder") {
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
    REQUIRE(commands.size() == 1u);
    REQUIRE(commands[0].host_blocks.size() == 1u);
    auto source =
        cache.coordinator.Store().Groups()[cheaper.front().group_id].Index().Find(cache.host, cheaper.front());
    CHECK(commands[0].host_blocks[0] == cache.coordinator.Allocator(0).ResolveCacheBlockId(*source));
    {
        INFO("history before its State");
        CHECK(commands[0].group_ids[0] == 0u);
    }
    CHECK_THAT(cache.coordinator.GdsStats().host_watermark, Catch::Matchers::WithinULP(static_cast<double>(0), 4));
    cache.disks.Complete(cache::DiskDone{commands[0].op_id, true});
}

TEST_CASE("DiskGdsTest.CleaningUsesTheDirtyIndexWithoutAccumulatingAckNotifications") {
    auto limits = GdsDiskLimits();
    limits.max_queued_cleanings = 1;
    DiskTierCache cache(FullAndState(), 32, limits);
    ConfigureDiskGds(cache);
    const auto keys = cache.OnHostOnly(Prompt(1, 1));
    for (int repeat = 0; repeat < 3; ++repeat) cache.disks.QueueCleaning(keys);
    CHECK(cache.disks.NumQueuedCleanings() == 0u);
    CHECK(cache.disks.DroppedCleanings() == 0u);
    cache.disks.StartCleaning();
    const auto commands = cache.disks.TakeCommands();
    REQUIRE(commands.size() == 1u);
    CHECK(commands.front().group_ids.size() == keys.size());
    cache.disks.Complete(cache::DiskDone{commands.front().op_id, true});
    for (const auto& key : keys) CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
    CHECK(cache.disks.DroppedCleanings() == 0u);
}

TEST_CASE("DiskGdsTest.DiskLossMakesHostDirtyWithoutAnotherWriteBackAck") {
    DiskTierCache cache(FullAndState(), 32, GdsDiskLimits());
    ConfigureDiskGds(cache);
    const auto keys = cache.OnHostOnly(Prompt(1, 1));
    CopyToDisk(cache, keys);
    for (const auto& key : keys) REQUIRE(cache.coordinator.Disk().DropUnreadableEntry(key));
    CHECK(cache.disks.NumQueuedCleanings() == 0u);
    cache.disks.StartCleaning();
    auto commands = cache.disks.TakeCommands();
    REQUIRE(commands.size() == 1u);
    CHECK(commands[0].group_ids.size() == keys.size());
    cache.disks.Complete(cache::DiskDone{commands[0].op_id, true});
    for (const auto& key : keys) CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
}

TEST_CASE("DiskGdsTest.CreditRejectionDoesNotEvictHostForAnUnstartedRead") {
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
    REQUIRE(commands.size() == 1u);
    auto held = HoldFreeHost(cache);
    const auto before = cache.coordinator.GdsStats();
    CHECK_FALSE(cache.disks.StartRead(disk_prompt.Prefix()));
    for (const auto& key : host_keys) CHECK(cache.coordinator.Host().ContainsHostCachedBlock(key));
    CHECK(cache.coordinator.GdsStats().committed_plans == before.committed_plans);
    CHECK_THAT(cache.coordinator.GdsStats().host_watermark,
               Catch::Matchers::WithinULP(static_cast<double>(before.host_watermark), 4));
    cache.disks.Complete(cache::DiskDone{commands[0].op_id, true});
}

TEST_CASE("DiskGdsTest.CleaningWaitsForPublishedPrerequisitesAndKeepsThemDuringPlacement") {
    auto limits = GdsDiskLimits();
    limits.max_blocks_per_operation = 1;
    DiskTierCache cache(FullAndState(), 1, limits);
    ConfigureDiskGds(cache);
    const auto keys = cache.OnHostOnly(Prompt(1, 1));
    cache.disks.StartCleaning();
    cache.disks.StartCleaning();
    auto commands = cache.disks.TakeCommands();
    {
        INFO("an in-flight ancestor is not a Disk prerequisite");
        REQUIRE(commands.size() == 1u);
    }
    CHECK(commands[0].group_ids == std::vector<std::uint32_t>{0});
    cache.disks.Complete(cache::DiskDone{commands[0].op_id, false});
    cache.disks.StartCleaning();
    commands = cache.disks.TakeCommands();
    REQUIRE(commands.size() == 1u);
    CHECK(commands[0].group_ids == std::vector<std::uint32_t>{0});
    cache.disks.Complete(cache::DiskDone{commands[0].op_id, true});
    cache.disks.StartCleaning();
    {
        INFO("one Disk parent cannot hold the whole closure");
        CHECK(cache.disks.TakeCommands().empty());
    }
    CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(keys.front()));
    CHECK_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys.back()));
    CHECK(cache.coordinator.Host().NumPinnedHostCachedBlocks() == 0);
}

TEST_CASE("DiskGdsTest.StorageClearPreparationDiscountsCleaningDependencies") {
    DiskTierCache cache(FullAndState(), 16, GdsDiskLimits());
    ConfigureDiskGds(cache);
    const auto keys = cache.OnHostOnly(Prompt(1, 1));
    REQUIRE(keys.size() == 2u);
    CopyToDisk(cache, std::span{keys}.first(1));
    cache.disks.StartCleaning();
    const auto commands = cache.disks.TakeCommands();
    REQUIRE(commands.size() == 1u);
    REQUIRE(commands.front().group_ids == std::vector<std::uint32_t>{1});
    REQUIRE(cache.coordinator.Disk().NumPinnedDiskCachedBlocks() == 1u);
    const auto host_refs = cache.disks.HeldHostBlockRefs();
    CHECK_FALSE(cache.coordinator.CacheIsClearableAfterStorageDrain(host_refs, {}));
    CHECK(cache.coordinator.CacheIsClearableAfterStorageDrain(host_refs, cache.disks.HeldDiskBlockRefs()));
    cache.disks.Complete(cache::DiskDone{commands.front().op_id, true});
}

TEST_CASE("DiskGdsTest.CleaningVisitorStopsBeforeLaterCandidateExpansion") {
    DiskTierCache cache(FullAndState(), 32, GdsDiskLimits());
    // A merged HLD interval must not price KV blocks as the much larger State block.
    cache.coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Gds(PrefillCost{1, 0}, {0.01, 10}));
    cache.OnHostOnly(Prompt(4, 1));
    cache.OnHostOnly(Prompt(4, 2));
    std::vector<ContentHash> candidates;
    VisitGdsHostCleaningCandidates(cache.coordinator.Store(), cache.coordinator.Evictor().GdsRanker(),
                                   [&](const HostCleaningCandidate& candidate) {
                                       candidates.push_back(candidate.hash);
                                       return true;
                                   });
    REQUIRE(candidates.size() == 2u);
    std::vector<ContentHash> visited;
    VisitGdsHostCleaningCandidates(cache.coordinator.Store(), cache.coordinator.Evictor().GdsRanker(),
                                   [&](const HostCleaningCandidate& candidate) {
                                       visited.push_back(candidate.hash);
                                       return false;
                                   });
    CHECK(visited == std::vector<ContentHash>{candidates.front()});
}

TEST_CASE("DiskGdsTest.AnOlderMemoryAncestorCanBeCheaperThanTheNearestDiskAncestor") {
    DiskTierCache cache(FullAndState(), 32, GdsDiskLimits());
    cache.coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Gds(PrefillCost{1, 0}, {0.01, 10}));
    cache.OnHostOnly(Prompt(1, 1));
    const auto middle = cache.OnHostOnly(Prompt(2, 1));
    const Prompt deep(4, 1);
    cache.OnHostOnly(deep);
    CopyToDisk(cache, std::span{middle}.last(1));
    cache.EvictFromHost(std::span{middle}.last(1));
    std::vector<HostCleaningCandidate> candidates;
    VisitGdsHostCleaningCandidates(cache.coordinator.Store(), cache.coordinator.Evictor().GdsRanker(),
                                   [&](HostCleaningCandidate candidate) {
                                       candidates.push_back(std::move(candidate));
                                       return true;
                                   });
    const auto found =
        std::ranges::find_if(candidates, [&](const auto& c) { return c.hash == ContentHash{deep.hashes.back()}; });
    REQUIRE(found != candidates.end());
    // Resume at 4 costs 12; resume at 8 costs 10 + 8. The deep point
    // exclusively retains two KV slots and its State slot.
    CHECK_THAT(found->score, Catch::Matchers::WithinULP(static_cast<double>(12.0 / 3), 4));
}

TEST_CASE("DiskGdsTest.ALateFailedReadDoesNotInvalidateANewCopyOfTheSameKey") {
    DiskTierCache cache(FullAndState(), 32, GdsDiskLimits());
    ConfigureDiskGds(cache);
    const auto keys = cache.OnHostOnly(Prompt(1, 1));
    CopyToDisk(cache, keys);
    auto old_source = cache.coordinator.Disk().AcquireDiskCachedBlock(keys.front());
    REQUIRE(cache.coordinator.Disk().DropUnreadableEntry(keys.front(), old_source));
    CopyToDisk(cache, std::span{keys}.first(1));
    CHECK_FALSE(cache.coordinator.Disk().DropUnreadableEntry(keys.front(), old_source));
    CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(keys.front()));
    CHECK(cache.coordinator.Disk().AcquireDiskCachedBlock(keys.front()) != old_source);
}

TEST_CASE("DiskGdsTest.DiskOnlyTailRestoresFullHistoryStateAndTheRequiredWindow") {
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
    REQUIRE(AdmitForTest(cache.coordinator, tables, 11));
    cache.coordinator.CacheCompletedBlocks(
        tables,
        {.completed_pages =
             CompletedPages{
                 .tokens = prompt.tokens, .prefix_hashes = prompt.hashes, .tail = prefix.tail, .publish_state = true},
         .num_computed_tokens = 11},
        CacheCoordinatorTestAccess::NextAccessEpoch(cache.coordinator));
    cache.coordinator.Free(tables);
    const auto required = cache.coordinator.Storage().SharedPrefixKeys(prefix, 64);
    REQUIRE(required.max_tokens == 11);
    for (const auto& key : required.keys) {
        auto block = cache.coordinator.Host().AcquireHostBlock(key.group_id, 0);
        REQUIRE(block);
        cache.coordinator.Host().CacheHostBlock(block, key, std::nullopt);
    }
    cache.coordinator.Host().CacheHostTail(ContentHash{prompt.hashes.back()}, *prefix.tail);
    REQUIRE(cache.coordinator.ClearDeviceCache());
    CopyToDisk(cache, required.keys);
    cache.EvictFromHost(required.keys);
    const auto route = ResolveBoundaryRecovery(cache.coordinator.Store(), prefix.tail->hash);
    CHECK(route.disk_recoverable);
    CHECK_FALSE(route.ready);
    CHECK_THAT(route.disk_read_cost, Catch::Matchers::WithinAbs(required.keys.size() * 0.01, 1e-12));
    auto lease = cache.disks.StartRead(prefix);
    REQUIRE(lease);
    const auto commands = cache.disks.TakeCommands();
    REQUIRE(commands.size() == 1u);
    CHECK(commands[0].group_ids.size() == required.keys.size());
    cache.disks.Complete(cache::DiskDone{lease.OperationId(), true});
    CHECK(cache.coordinator.Prober().ProbePromptPrefix(prefix).host.num_common_tokens == 11);
    CHECK(ResolveBoundaryRecovery(cache.coordinator.Store(), prefix.tail->hash).ready);
}

TEST_CASE("DiskGdsTest.CleanPlacementPricesSharedReadsBeforeUniqueReads") {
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
    REQUIRE(destination);
    CHECK(cache.coordinator.Host().ContainsHostCachedBlock(shallow.front()));
    CHECK_FALSE(cache.coordinator.Host().ContainsHostCachedBlock(deep.back()));
    CHECK(cache.coordinator.Host().ContainsHostCachedBlock(shallow.back()));
    CHECK_THAT(cache.coordinator.GdsStats().host_watermark, Catch::Matchers::WithinULP(static_cast<double>(0), 4));
    CHECK(cache.coordinator.GdsStats().logical_evictions == 0u);
}

TEST_CASE("DiskGdsTest.PartialOnDiskBoundaryCleansRemainingDirtySwaAndStateKeys") {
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
    REQUIRE_FALSE(full_only.empty());
    REQUIRE_FALSE(dirty_expected.empty());
    CopyToDisk(cache, full_only);

    // Every boundary node already has `OnDisk() == true` via group 0, yet GDS
    // cleaning must still flush the dirty State (group 1) and SWA (group 2) keys.
    cache.disks.StartCleaning();
    const auto commands = cache.disks.TakeCommands();
    REQUIRE_FALSE(commands.empty());
    for (const auto& cmd : commands) {
        cache.disks.Complete(cache::DiskDone{.op_id = cmd.op_id, .success = true});
    }
    for (const auto& key : dirty_expected) {
        {
            INFO("GDS cleaning missed dirty group " << key.group_id);
            CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
        }
    }
}

TEST_CASE("DiskTierTest.LruCleaningSkipsWritesAboveWatermarkAndCleansWhenBelow") {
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
    {
        INFO("free capacity meets clean reserve target");
        CHECK(cache.disks.TakeCommands().empty());
    }

    // One more dirty block drops free capacity to 3 < 4 -> wakes cleaning for oldest prompt p1.
    const auto p4 = cache.OnHostOnly(Prompt(1, 4));
    cache.disks.StartCleaning();
    const auto writes = cache.disks.TakeCommands();
    REQUIRE(writes.size() == 1u);
    REQUIRE(writes[0].group_ids.size() == 4u);
    cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
    for (const auto& key : p1) CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
    for (const auto& key : p2) CHECK_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
    for (const auto& key : p3) CHECK_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
    for (const auto& key : p4) CHECK_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));

    // Safe capacity is now 3 free + 4 clean = 7 >= 4 -> cleaning stays idle again.
    cache.disks.StartCleaning();
    CHECK(cache.disks.TakeCommands().empty());

    // Consuming the 3 free blocks leaves 0 free + 4 clean = 4 >= 4 (still idle).
    const auto p5 = cache.OnHostOnly(Prompt(3, 5));
    REQUIRE(cache.coordinator.Host().NumFreeLcmBlocks() == 0);
    cache.disks.StartCleaning();
    CHECK(cache.disks.TakeCommands().empty());

    // A write-back placement of 1 more block drops 1 clean copy of p1, leaving
    // 0 free + 3 clean = 3 < 4 -> cleaning wakes up for the next oldest prompt p2.
    const auto placed = cache.PlaceSegment(1);
    REQUIRE(placed.stats.allocated == 1u);
    cache.disks.StartCleaning();
    const auto next_writes = cache.disks.TakeCommands();
    REQUIRE(next_writes.size() == 1u);
    cache.disks.Complete(cache::DiskDone{.op_id = next_writes[0].op_id, .success = true});
    for (const auto& key : p2) CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
    for (const auto& key : p5) CHECK_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
}

TEST_CASE("DiskTierTest.LruCleaningSelectsLeastRecentlyUsedNotAckOrder") {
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
    CHECK(cache.disks.NumQueuedCleanings() == 0u);

    cache.disks.StartCleaning();
    const auto writes = cache.disks.TakeCommands();
    REQUIRE(writes.size() == 1u);
    REQUIRE(writes[0].group_ids.size() == 4u);
    cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
    for (const auto& key : cold) CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
    for (const auto& key : hot) CHECK_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
    for (const auto& key : mid) CHECK_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
}

TEST_CASE("DiskTierTest.CleanReserveTargetDividesWriteCreditsByDensestHostPacking") {
    // Hybrid packed layout (e.g., packing=8 Full + packing=1 State):
    // 16 Host parents * packing 8 = 128 densest-group blocks.
    // 12.5% write credit share = 16 blocks = 2.0 parent-equivalents.
    // Without dividing by max_packing, min(16, 16) would collapse target to 100% of Host.
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 8, .block_granularity = kGrain},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0}};
    for (bool gds : {false, true}) {
        INFO(gds);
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
        REQUIRE(cache.host.NumEmptyLcmBlocks() > 2);
        cache.disks.StartCleaning();
        {
            INFO("packed model must stay above 2.0-parent reserve");
            CHECK(cache.disks.TakeCommands().empty());
        }

        // Add more prompts until free parents drop below 2.0 -> cleaning wakes up.
        for (int s = 11; s <= 13; ++s) {
            cache.OnHostOnly(Prompt(1, s));
        }
        REQUIRE(cache.host.NumEmptyLcmBlocks() < 2);
        cache.disks.StartCleaning();
        const auto writes = cache.disks.TakeCommands();
        REQUIRE(writes.size() == 1u);
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        CHECK(cache.coordinator.Disk().NumDiskCachedBlocks() > 0);
    }
}

TEST_CASE("DiskTierTest.LruCleaningRediscoversHostEntriesAfterDiskEvictionWithoutNewAck") {
    DiskTierCache cache(FullAndState(), /*disk_parents=*/16);
    const auto keys = cache.OnHostOnly(Prompt(2, 1));
    CopyToDisk(cache, keys);
    for (const auto& key : keys) REQUIRE(cache.coordinator.Disk().DropUnreadableEntry(key));
    CHECK(cache.disks.NumQueuedCleanings() == 0u);

    cache.disks.StartCleaning();
    const auto writes = cache.disks.TakeCommands();
    REQUIRE(writes.size() == 1u);
    CHECK(writes[0].group_ids.size() == keys.size());
    cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
    for (const auto& key : keys) CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
}

TEST_CASE("DiskTierTest.LruCleaningGatesTipAndPreservesColdAncestors") {
    for (bool disk_tip : {false, true}) {
        INFO(disk_tip);
        DiskConfig limits = Limits();
        limits.min_clean_tokens = 12;
        limits.require_reuse_for_cleaning = true;
        DiskTierCache cache(FullAndState(), /*disk_parents=*/32, limits);
        const auto short_keys = cache.OnHostOnly(Prompt(2, 1));
        const auto long_keys = cache.OnHostOnly(Prompt(4, 2));
        cache.disks.StartCleaning();
        CHECK(cache.disks.TakeCommands().empty());

        // Reusing ONLY KV (group 0) or copying ONLY KV to Disk at a hybrid tip
        // must NOT bypass `require_reuse_for_cleaning` for an un-reused State.
        {
            const std::array kv_tip{long_keys[3]};
            auto& kv_index = cache.coordinator.Store().Groups()[0].Index();
            const auto probe = FullAttnMatcher{}.Probe(kv_index, cache.host, kv_tip, 0, 1, /*extra_hits=*/nullptr);
            const auto reused = kv_index.AcquireMatched(cache.host, kv_tip, 0, probe,
                                                        CacheCoordinatorTestAccess::NextAccessEpoch(cache.coordinator),
                                                        /*session=*/nullptr);
            REQUIRE(reused.blocks.size() == 1u);
            if (disk_tip) {
                CopyToDisk(cache, kv_tip);
            }
            cache.disks.StartCleaning();
            {
                INFO("KV reuse or KV-only Disk residency must not bypass reuse gating for un-reused State");
                CHECK(cache.disks.TakeCommands().empty());
            }
            if (disk_tip) {
                REQUIRE(cache.coordinator.Disk().DropUnreadableEntry(long_keys[3]));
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
            REQUIRE(reused.blocks.size() == 1u);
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
        REQUIRE(writes.size() == 1u);
        CHECK(writes[0].group_ids.size() == (long_keys.size() - (disk_tip ? 2u : 0u)));
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        for (const auto& key : long_keys) CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
        for (const auto& key : short_keys) CHECK_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
    }
}

TEST_CASE("DiskTierTest.LruCleaningWaitsForInFlightAncestorsAndPinsDiskPrerequisites") {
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
    {
        INFO("an in-flight KV ancestor blocks its State checkpoint");
        REQUIRE(commands.size() == 1u);
    }
    CHECK(commands[0].group_ids == std::vector<std::uint32_t>{0});

    // Failed write retries KV on next pass.
    cache.disks.Complete(cache::DiskDone{.op_id = commands[0].op_id, .success = false});
    cache.disks.StartCleaning();
    commands = cache.disks.TakeCommands();
    REQUIRE(commands.size() == 1u);
    CHECK(commands[0].group_ids == std::vector<std::uint32_t>{0});
    cache.disks.Complete(cache::DiskDone{.op_id = commands[0].op_id, .success = true});

    // Now KV occupies the sole Disk parent; trying to write State must pin KV
    // as a Disk dependency so Disk placement cannot evict KV to fit State.
    cache.disks.StartCleaning();
    {
        INFO("one Disk parent cannot hold both KV and State");
        CHECK(cache.disks.TakeCommands().empty());
    }
    CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(keys.front()));
    CHECK_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys.back()));
    CHECK(cache.coordinator.Host().NumPinnedHostCachedBlocks() == 0);
}

TEST_CASE("DiskTierTest.LruCleaningSkipsSupersededStateAndResumesAfterUse") {
    for (bool issued : {false, true}) {
        INFO(issued);
        DiskTierCache cache(FullAndState(), /*disk_parents=*/32, Limits());
        cache.coordinator.SetCheckpointDemotion(true);
        const auto keys = cache.OnHostOnly(Prompt(2, 1));
        REQUIRE(keys.back().group_id == 1u);
        cache.disks.StartCleaning();
        REQUIRE(cache.disks.NumOperations() == 1u);
        std::vector<DiskOperation> commands;
        if (issued) commands = cache.disks.TakeCommands();
        REQUIRE(cache.coordinator.DemoteEntries(std::span{keys}.last(1)) == 1);
        if (issued) {
            REQUIRE(commands.size() == 1u);
            cache.disks.Complete(cache::DiskDone{.op_id = commands[0].op_id, .success = true});
        } else {
            CHECK(cache.disks.TakeCommands().empty());
        }
        CHECK_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys.back()));
        CHECK(cache.coordinator.Host().NumPinnedHostCachedBlocks() == 0);
        CHECK(cache.disks.NumOperations() == 0u);
        cache.coordinator.Host().TouchHostKeys(keys);
        cache.disks.StartCleaning();
        const auto retry = cache.disks.TakeCommands();
        REQUIRE(retry.size() == 1u);
        cache.disks.Complete(cache::DiskDone{.op_id = retry.front().op_id, .success = true});
        CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(keys.back()));
    }
}

TEST_CASE("DiskTierTest.LruPartialOnDiskBoundaryCleansRemainingDirtySwaAndStateKeys") {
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
    REQUIRE_FALSE(full_only.empty());
    REQUIRE_FALSE(dirty_expected.empty());
    CopyToDisk(cache, full_only);

    cache.disks.StartCleaning();
    const auto commands = cache.disks.TakeCommands();
    REQUIRE_FALSE(commands.empty());
    for (const auto& cmd : commands) {
        cache.disks.Complete(cache::DiskDone{.op_id = cmd.op_id, .success = true});
    }
    for (const auto& key : dirty_expected) {
        {
            INFO("LRU cleaning missed dirty group " << key.group_id);
            CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
        }
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<DiskTierSchedulerTest>,
                 "DiskTierSchedulerTest.LruWatermarkHoldsBackWritesUntilHostReachesReserveThreshold") {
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
    CHECK(DiskOps(PlanOnce()).empty());
    CHECK(scheduler_->GetDiskStats().disk_blocks == 0u);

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
    {
        INFO("crossing the Host clean reserve threshold must trigger LRU Disk cleaning");
        CHECK(saw_write);
    }
    CHECK(scheduler_->GetDiskStats().disk_blocks > 0u);
}

TEST_CASE("DiskTierTest.LruCleanReserveMatchesSegmentEvictionUnderTruncationAndSharedPrefix") {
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
        REQUIRE(cache.host.NumEmptyLcmBlocks() == 2);

        cache.disks.StartCleaning();
        auto w1 = cache.disks.TakeCommands();
        REQUIRE(w1.size() == 1u);
        REQUIRE(w1[0].group_ids.size() == 4u);
        cache.disks.Complete(cache::DiskDone{.op_id = w1[0].op_id, .success = true});
        CHECK_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(a.back()));

        // A's 4 KV blocks are on Disk, but A's State is still dirty: clean
        // parents must still be 0, so the next StartCleaning finishes SA.
        cache.disks.StartCleaning();
        auto w2 = cache.disks.TakeCommands();
        {
            INFO("interior clean KV under dirty State must not satisfy LRU watermark");
            REQUIRE(w2.size() == 1u);
        }
        cache.disks.Complete(cache::DiskDone{.op_id = w2[0].op_id, .success = true});
        for (const auto& key : a) CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
        CHECK_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(b.back()));
        (void)c;

        // Fill remaining 2 empty parents, then trigger real segment eviction:
        // Host must evict clean A with 0 dirty LRU evictions.
        cache.OnHostOnly(Prompt(1, 4));
        REQUIRE(cache.host.NumEmptyLcmBlocks() == 0);
        const auto placed = cache.PlaceSegment(1);
        REQUIRE(placed.stats.allocated == 1u);
        CHECK(cache.coordinator.Evictor().HostEvictions().clean.blocks > 0u);
        CHECK(cache.coordinator.Evictor().HostEvictions().lru.blocks == 0u);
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
            REQUIRE(blk);
            cache.coordinator.Host().CacheHostBlock(blk, b4_key, std::nullopt);
            REQUIRE(cache.coordinator.ClearDeviceCache());
        }
        // Clean P0..P3 and A4 to Disk, then drop clean leaf A4 from Host.
        CopyToDisk(cache, a_keys);
        cache.EvictFromHost(std::span{a_keys}.last(1));
        // Add 2 more dirty pages so empty == 1 < target 4 while P0..P3 remain
        // clean on Disk above dirty leaf B4.
        cache.OnHostOnly(Prompt(2, 20));
        REQUIRE(cache.host.NumEmptyLcmBlocks() == 1);

        cache.disks.StartCleaning();
        const auto writes = cache.disks.TakeCommands();
        {
            INFO("shared clean prefix under dirty leaf B4 must not starve LRU cleaning");
            REQUIRE(writes.size() == 1u);
        }
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(b4_key));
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
        REQUIRE(cache.host.NumEmptyLcmBlocks() == 0);
        CopyToDisk(cache, keys);
        REQUIRE(cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/1).meets_target);

        // Invalidate Disk's copy of ancestor KV0 while KV1 and State1 remain on Disk.
        REQUIRE(cache.coordinator.Disk().DropUnreadableEntry(keys[0]));
        CHECK_FALSE(cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/1).meets_target);

        cache.disks.StartCleaning();
        const auto writes = cache.disks.TakeCommands();
        {
            INFO("dirty exclusive ancestor above terminal checkpoint must trigger repair");
            REQUIRE(writes.size() == 1u);
        }
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[0]));
        CHECK(cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/1).meets_target);

        const auto placed = cache.PlaceSegment(1);
        REQUIRE(placed.stats.allocated == 1u);
        CHECK(cache.coordinator.Evictor().HostEvictions().clean.blocks > 0u);
        CHECK(cache.coordinator.Evictor().HostEvictions().lru.blocks == 0u);
    }
}

TEST_CASE("DiskTierTest.CleanReserveRejectsGroupBoundHolesFractionalTargetAndCountsWholeParents") {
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
        INFO(write_credits);
        DiskConfig limits = Limits();
        limits.max_host_blocks = std::max(8, write_credits);
        limits.max_write_host_blocks = write_credits;
        limits.max_blocks_per_operation = 8;
        DiskTierCache cache(specs, /*disk_parents=*/16, limits, /*host_parents=*/2);

        const auto keys = cache.OnHostOnly(Prompt(2, 1));  // 2 Full KV in 1 parent + 1 State in 1 parent
        REQUIRE(cache.host.NumEmptyLcmBlocks() == 0);
        CopyToDisk(cache, std::span{keys}.first(2));  // KV clean, State dirty!

        cache.disks.StartCleaning();
        const auto writes = cache.disks.TakeCommands();
        {
            INFO("group-bound Full holes and un-evictable KV must not hide dirty State");
            REQUIRE(writes.size() == 1u);
        }
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(keys.back()));

        // Now State segment placement evicts cleanly without dirty loss.
        const std::array<std::uint32_t, 1> g{1};
        const std::array<std::int32_t, 1> b{0};
        const std::array segs{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 1}};
        auto batch = cache.coordinator.Host().AcquireHostSegments(g, b, segs);
        REQUIRE(batch.stats.allocated == 1u);
        CHECK(cache.coordinator.Evictor().HostEvictions().clean.blocks > 0u);
        CHECK(cache.coordinator.Evictor().HostEvictions().lru.blocks == 0u);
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
        REQUIRE(writes.size() == 1u);
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        for (const auto& key : keys) CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(key));

        DiskConfig bad = Limits();
        bad.max_write_host_blocks = 0;
        CHECK_THROWS_AS(bad.Validate(), std::invalid_argument);
    }
}

TEST_CASE("DiskTierTest.LruNeverPublishesStateWithMissingPendingOrInvalidatedPrerequisites") {
    // 1. Missing KV row on boundary 0 (2 KV blocks per page): boundary 0 has
    //    only offset 0 on Disk while offset 1 is absent from Device/Host/Disk.
    //    LRU must NEVER publish boundary 1's State onto Disk.
    {
        const std::vector<CacheGroupSpec> specs{
            {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2},
            {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0}};
        DiskTierCache cache(specs, /*disk_parents=*/16, Limits());
        const auto keys = cache.OnHostOnly(Prompt(2, 1));  // 4 Full (2 per page) + 1 State
        REQUIRE(keys.size() == 5u);
        CopyToDisk(cache, std::span{keys}.first(1));    // page 0, offset 0 only
        cache.EvictFromHost(std::span{keys}.first(2));  // drop both page 0 rows from Host

        cache.disks.StartCleaning();
        {
            INFO("must not publish State when page 0 offset 1 is missing");
            CHECK(cache.disks.TakeCommands().empty());
        }
        CHECK_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys.back()));
    }

    // 2. Pending WriteBack on ancestor P0: P0 has PendingHostStores() > 0 while
    //    P1 + State1 are on Host. Cleaning waits until P0 lands on Host.
    {
        DiskTierCache cache(FullAndState(), /*disk_parents=*/16, Limits());
        const auto keys = cache.OnHostOnly(Prompt(2, 1));  // P0, P1, State1
        cache.EvictFromHost(std::span{keys}.first(1));
        BoundaryTree::Node* p0_node = cache.coordinator.Store().Boundaries().Find(keys[0].content_hash);
        REQUIRE(p0_node != nullptr);
        {
            CacheEvictor::PendingHostStore pending(cache.coordinator.Evictor(), *p0_node, keys[0],
                                                   /*checkpoint=*/false, /*reserved=*/false);
            REQUIRE(p0_node->PendingHostStores() > 0);
            cache.disks.StartCleaning();
            {
                INFO("must wait for pending ancestor WriteBack");
                CHECK(cache.disks.TakeCommands().empty());
            }
        }
        // Now land P0 on Host and verify cleaning writes P0, P1, State1 cleanly.
        CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(keys[0].group_id, 0);
        REQUIRE(blk);
        cache.coordinator.Host().CacheHostBlock(blk, keys[0], std::nullopt);
        cache.disks.StartCleaning();
        const auto writes = cache.disks.TakeCommands();
        REQUIRE(writes.size() == 1u);
        CHECK(writes[0].group_ids.size() == 3u);
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        for (const auto& key : keys) CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
    }

    // 3. Failed Disk read invalidates a Disk prerequisite mid-write: Complete()
    //    must suppress publishing dependent State/suffix rows.
    {
        DiskTierCache cache(FullAndState(), /*disk_parents=*/16, Limits());
        const auto keys = cache.OnHostOnly(Prompt(2, 1));  // P0, P1, State1
        CopyToDisk(cache, std::span{keys}.first(1));       // P0 on Disk
        cache.disks.StartCleaning();
        const auto writes = cache.disks.TakeCommands();
        REQUIRE(writes.size() == 1u);
        REQUIRE(writes[0].group_ids.size() == 2u);  // P1, State1

        // Simulate a failed Disk read dropping P0 from Disk index before write ACK.
        REQUIRE(cache.coordinator.Disk().DropUnreadableEntry(keys[0]));
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        CHECK_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[1]));
        {
            INFO("State must not be published after its Disk prerequisite was invalidated mid-write");
            CHECK_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[2]));
        }
    }
}

TEST_CASE("DiskTierTest.LruDiskOnlyTipRepairsLostFullOnlyAncestorUnderMinCleanTokens") {
    DiskConfig limits = Limits();
    limits.min_clean_tokens = 8;
    limits.max_blocks_per_operation = 1;
    DiskTierCache cache(FullOnly(), /*disk_parents=*/16, limits);
    const auto keys = cache.OnHostOnly(Prompt(2, 1));  // P0 (4 tok), P1 (8 tok)

    // Clean P0 then P1 one row per op.
    for (int i = 0; i < 2; ++i) {
        cache.disks.StartCleaning();
        const auto w = cache.disks.TakeCommands();
        REQUIRE(w.size() == 1u);
        cache.disks.Complete(cache::DiskDone{.op_id = w[0].op_id, .success = true});
    }
    REQUIRE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[0]));
    REQUIRE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[1]));

    // Make P1 Disk-only, then lose P0 from Disk while P0 remains on Host.
    cache.EvictFromHost(std::span{keys}.last(1));
    REQUIRE(cache.coordinator.Disk().DropUnreadableEntry(keys[0]));

    cache.disks.StartCleaning();
    const auto repair = cache.disks.TakeCommands();
    {
        INFO("Disk-only tip P1 (8 tok) must trigger repair of lost ancestor P0 (4 tok)");
        REQUIRE(repair.size() == 1u);
    }
    cache.disks.Complete(cache::DiskDone{.op_id = repair[0].op_id, .success = true});
    CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[0]));
}

TEST_CASE("DiskTierTest.LruHybridCleaningMatchesHostSegmentStateEpochOrder") {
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
    REQUIRE(writes.size() == 1u);
    cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
    for (const auto& key : branch_b) CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
    for (const auto& key : branch_a) CHECK_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
    (void)branch_c;
}

TEST_CASE("DiskTierTest.LruTinyDiskSaturationPreventsPingPongAndResumesAfterEviction") {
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
    {
        INFO("saturated tiny Disk must stop after Round 1 without ping-pong");
        CHECK(cache.disks.WrittenBlocks() == 2u);
    }

    cache.EvictFromHost(p1);
    cache.disks.StartCleaning();
    const auto resumed = cache.disks.TakeCommands();
    REQUIRE(resumed.size() == 1u);
    cache.disks.Complete(cache::DiskDone{.op_id = resumed[0].op_id, .success = true});
    for (const auto& key : p2) CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
    (void)p3;
}

TEST_CASE("DiskTierTest.IncrementalPlacementPreventsMultiBranchSelfPinDeadlock") {
    // 2-parent Disk holds {KV1, KV2}. Host holds dirty {State1 (needs KV1),
    // State2 (needs KV2)} with credits >= 2. Batch-wide pre-pinning would pin
    // both KV1 and KV2 simultaneously and deadlock (kept == 0) or invert LRU
    // order; incremental per-branch placement must place B0 (State1) cleanly
    // under both LRU and GDS.
    for (bool gds : {false, true}) {
        INFO(gds);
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
        {
            INFO("incremental placement must not self-deadlock on multi-branch disk_deps");
            REQUIRE(writes.size() == 1u);
        }
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        // B1 (older) must be preserved and completed with State1, evicting KV2.
        CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(b1[0]));
        CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(b1[1]));
        CHECK_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(b2[0]));
    }
}

TEST_CASE("DiskTierTest.LruEnforcesDeviceSplitRevalidatesDeviceDepsAndSupportsSplitState") {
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
            REQUIRE(blk);
            cache.coordinator.Host().CacheHostBlock(blk, key, std::nullopt);
        }
        CopyToDisk(cache, std::span{keys}.first(1));
        cache.EvictFromHost(std::span{keys}.first(1));
        // Keep ONLY P1 on Device (drop P0, P2, State2 from Device -> split == 0).
        for (const auto& key : {keys[0], keys[2], keys[3]}) {
            const auto loc = cache.coordinator.Store().LocationOf(cache.device, key.group_id, key);
            REQUIRE(loc);
            REQUIRE(
                cache.coordinator.Evictor()
                    .EvictCachedBlockAlone(key.group_id, *loc, &CacheEvictor::DeviceEvictionStats::admission, nullptr)
                    .has_value());
        }

        cache.disks.StartCleaning();
        {
            INFO("Device-only P1 past split=0 must not permit publishing P2+State2");
            CHECK(cache.disks.TakeCommands().empty());
        }
        CHECK_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[3]));
    }

    // 2. Valid Device prefix P0 (split == 4) with Host P1+State1: evicting P0
    //    from Device before ACK must suppress publishing P1+State1; keeping P0
    //    on Device across ACK publishes P1+State1 and allows Disk prefetch.
    for (bool evict_device_before_ack : {true, false}) {
        INFO(evict_device_before_ack);
        DiskTierCache cache(FullAndState(), /*disk_parents=*/16, Limits());
        const Prompt p(2, 2);
        auto tables = cache.OnDevice(p);
        cache.coordinator.Free(tables);
        const auto keys = cache.DeviceKeys(p);  // P0, P1, State1
        for (const auto& key : {keys[1], keys[2]}) {
            CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(key.group_id, 0);
            REQUIRE(blk);
            cache.coordinator.Host().CacheHostBlock(blk, key, std::nullopt);
        }
        // Keep ONLY P0 on Device.
        for (const auto& key : {keys[1], keys[2]}) {
            const auto loc = cache.coordinator.Store().LocationOf(cache.device, key.group_id, key);
            REQUIRE(loc);
            REQUIRE(
                cache.coordinator.Evictor()
                    .EvictCachedBlockAlone(key.group_id, *loc, &CacheEvictor::DeviceEvictionStats::admission, nullptr)
                    .has_value());
        }

        cache.disks.StartCleaning();
        const auto writes = cache.disks.TakeCommands();
        REQUIRE(writes.size() == 1u);
        REQUIRE(writes[0].group_ids.size() == 2u);  // P1, State1

        if (evict_device_before_ack) {
            REQUIRE(cache.coordinator.ClearDeviceCache());
        }
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        if (evict_device_before_ack) {
            CHECK_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[1]));
            {
                INFO("evicting Device prerequisite before ACK must suppress publication");
                CHECK_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[2]));
            }
        } else {
            CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[1]));
            CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[2]));
            cache.EvictFromHost(std::span{keys}.subspan(1));
            StorageLease read = cache.disks.StartRead(p.Prefix());
            {
                INFO("published checkpoint with live Device prefix must be recoverable via Disk prefetch");
                REQUIRE(read);
            }
            const auto rcmds = cache.disks.TakeCommands();
            REQUIRE(rcmds.size() == 1u);
            cache.disks.Complete(cache::DiskDone{.op_id = rcmds[0].op_id, .success = true});
            CHECK(cache.HostHitTokens(p) == 8);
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
        REQUIRE(keys.size() == 3u);
        // Move Full and State_A to Host; keep State_B on Device only.
        for (const auto& key : {keys[0], keys[1]}) {
            CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(key.group_id, 0);
            REQUIRE(blk);
            cache.coordinator.Host().CacheHostBlock(blk, key, std::nullopt);
            const auto loc = cache.coordinator.Store().LocationOf(cache.device, key.group_id, key);
            REQUIRE(loc);
            REQUIRE(
                cache.coordinator.Evictor()
                    .EvictCachedBlockAlone(key.group_id, *loc, &CacheEvictor::DeviceEvictionStats::admission, nullptr)
                    .has_value());
        }

        cache.disks.StartCleaning();
        const auto writes = cache.disks.TakeCommands();
        {
            INFO("split Device/Host State checkpoint must be cleaned");
            REQUIRE(writes.size() == 1u);
        }
        REQUIRE(writes[0].group_ids.size() == 2u);
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[0]));
        CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[1]));
        CHECK_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[2]));

        // Evict Host copies and verify Disk prefetch recovers using State_B on Device.
        cache.EvictFromHost(std::span{keys}.first(2));
        StorageLease read = cache.disks.StartRead(p.Prefix());
        REQUIRE(read);
        const auto rcmds = cache.disks.TakeCommands();
        REQUIRE(rcmds.size() == 1u);
        cache.disks.Complete(cache::DiskDone{.op_id = rcmds[0].op_id, .success = true});
        CHECK(cache.HostHitTokens(p) == 4);
    }
}

TEST_CASE("DiskTierTest.AcquireDiskBlocksPrefixEvictsZeroDiskEntriesWhenRowZeroFails") {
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
    REQUIRE(writes.size() == 1u);
    REQUIRE(writes[0].group_ids == std::vector<std::uint32_t>{0});
    cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
    CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(b_keys[0]));
    {
        INFO("failed row 0 must not evict newer Full_X");
        CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(x_keys[0]));
    }
    {
        INFO("Branch B must evict older Full_A instead of newer Full_X");
        CHECK_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(a_keys[0]));
    }
}

TEST_CASE("DiskTierTest.PersistentDiskWriteErrorsBackOffAndResumeOnStateChange") {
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
        {
            INFO("attempt " << attempt);
            REQUIRE(cmds.size() == 1u);
        }
        cache.disks.Complete(cache::DiskDone{.op_id = cmds[0].op_id, .success = false});
    }
    CHECK(cache.disks.FailedWrites() == 3u);

    // During the 8-tick cooldown, unrelated Device churn (allocating/freeing
    // Device prompts and advancing admission count) must NOT reopen writes.
    for (int tick = 0; tick < 8; ++tick) {
        auto dev_tables = cache.OnDevice(Prompt(1, 100 + tick));
        cache.coordinator.Free(dev_tables);
        REQUIRE(cache.coordinator.ClearDeviceCache());
        cache.disks.StartCleaning();
        {
            INFO("cooldown tick " << tick << " must ignore Device churn");
            CHECK(cache.disks.TakeCommands().empty());
        }
    }

    // Tick 9 emits a single timed probe even on a completely unchanged cache.
    // Failing the 4th probe doubles the cooldown to 16 ticks.
    cache.disks.StartCleaning();
    const auto probe4 = cache.disks.TakeCommands();
    {
        INFO("timed probe must fire after initial 8-tick cooldown");
        REQUIRE(probe4.size() == 1u);
    }
    cache.disks.Complete(cache::DiskDone{.op_id = probe4[0].op_id, .success = false});
    CHECK(cache.disks.FailedWrites() == 4u);

    for (int tick = 0; tick < 16; ++tick) {
        cache.disks.StartCleaning();
        {
            INFO("doubled cooldown tick " << tick);
            CHECK(cache.disks.TakeCommands().empty());
        }
    }

    // After the 16-tick cooldown expires on the unchanged idle cache, the next
    // probe succeeds and immediately clears the backoff for subsequent writes.
    cache.disks.StartCleaning();
    const auto probe5 = cache.disks.TakeCommands();
    {
        INFO("timed probe must detect drive recovery on unchanged idle cache");
        REQUIRE(probe5.size() == 1u);
    }
    cache.disks.Complete(cache::DiskDone{.op_id = probe5[0].op_id, .success = true});
    CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(p1[0]));

    const auto p2 = cache.OnHostOnly(Prompt(1, 2));
    cache.disks.StartCleaning();
    const auto resumed = cache.disks.TakeCommands();
    {
        INFO("successful probe must clear write backoff immediately");
        REQUIRE(resumed.size() == 1u);
    }
    cache.disks.Complete(cache::DiskDone{.op_id = resumed[0].op_id, .success = true});
    CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(p2[0]));
}

TEST_CASE("DiskTierTest.RepairWritePinsDiskCheckpointStateAndTipDuringPlacement") {
    // 1. Full+State Disk-only checkpoint repair on a full 3-parent Disk (LRU and GDS):
    //    Disk holds {P1.KV (ep 1), P1.State (ep 1, kEstablished), Z (ep 2)}.
    //    Host holds dirty P0.KV (ep 1). Repairing P0.KV under P1 must pin BOTH
    //    P1.KV and P1.State so AcquireDiskBlocksPrefix evicts Z, never P1.State.
    for (bool gds : {false, true}) {
        INFO(gds);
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
        REQUIRE(writes.size() == 1u);
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(chain[0]));
        CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(chain[1]));
        {
            INFO("repair must pin Disk checkpoint State so Disk LRU never evicts it");
            CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(chain[2]));
        }
        CHECK_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(z[0]));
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
        CHECK(cache.disks.TakeCommands().empty());
        CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(chain[1]));
        {
            INFO("failed repair must not destroy the Disk checkpoint being repaired");
            CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(chain[2]));
        }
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
        REQUIRE(writes.size() == 1u);
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(chain[0]));
        {
            INFO("KV-only repair must pin Disk tip P1 so Disk LRU evicts Z instead");
            CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(chain[1]));
        }
        CHECK_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(z[0]));
    }
}

TEST_CASE("DiskTierTest.KvOnlyCleaningPrioritizesNextHostLeafVictimBeforeInteriorPage") {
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
    REQUIRE(a_all.size() == 2u);
    {
        CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(a_all[1].group_id, 0);
        REQUIRE(blk);
        cache.coordinator.Host().CacheHostBlock(blk, a_all[1], std::nullopt);
    }
    REQUIRE(cache.coordinator.ClearDeviceCache());

    cache.disks.StartCleaning();
    const auto writes = cache.disks.TakeCommands();
    REQUIRE(writes.size() == 1u);
    cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
    {
        INFO("independent older Host leaf B must be cleaned before interior page A0 under newer leaf A1");
        CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(b[0]));
    }
    CHECK_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(a0[0]));
}

TEST_CASE("DiskTierTest.LruRejectsBrokenDeviceSplitEvenWhenEvictedPageRemainsOnDisk") {
    // 3-page chain A -> B -> C: A on Device+Disk, B on Device-only, C on Host
    // (dirty). Original split is after B (A and B recorded in device_deps).
    // Evicting Device A while leaving Disk A breaks the contiguous Device
    // prefix and strands Device-only B. Must be rejected BOTH before
    // TakeCommands() and before Complete().
    for (bool evict_before_take : {true, false}) {
        INFO(evict_before_take);
        DiskTierCache cache(FullOnly(), /*disk_parents=*/16, Limits());
        const Prompt p(3, 1);
        auto t = cache.OnDevice(p);
        cache.coordinator.Free(t);
        const auto keys = cache.DeviceKeys(p);  // [A, B, C]
        REQUIRE(keys.size() == 3u);

        // Put A on Disk (and evict A from Host), keep A & B on Device, put C on Host only.
        {
            CacheBlockRef ha = cache.coordinator.Host().AcquireHostBlock(keys[0].group_id, 0);
            REQUIRE(ha);
            cache.coordinator.Host().CacheHostBlock(ha, keys[0], std::nullopt);
            ha.reset();
            CopyToDisk(cache, std::span<const CacheKey>(&keys[0], 1));
            cache.EvictFromHost(std::span<const CacheKey>(&keys[0], 1));
        }
        {
            CacheBlockRef hc = cache.coordinator.Host().AcquireHostBlock(keys[2].group_id, 0);
            REQUIRE(hc);
            cache.coordinator.Host().CacheHostBlock(hc, keys[2], std::nullopt);
        }
        const auto dev_c = cache.coordinator.Store().LocationOf(cache.device, keys[2].group_id, keys[2]);
        REQUIRE(dev_c);
        REQUIRE(cache.coordinator.Evictor().EvictCachedBlock(keys[2].group_id, *dev_c,
                                                             &CacheEvictor::DeviceEvictionStats::admission, nullptr));

        cache.disks.StartCleaning();
        const auto evict_device_a = [&] {
            const auto dev_a = cache.coordinator.Store().LocationOf(cache.device, keys[0].group_id, keys[0]);
            REQUIRE(dev_a);
            REQUIRE(cache.coordinator.Evictor().EvictCachedBlock(
                keys[0].group_id, *dev_a, &CacheEvictor::DeviceEvictionStats::admission, nullptr));
            REQUIRE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[0]));
        };
        if (evict_before_take) {
            evict_device_a();
            {
                INFO("losing Device A (even with Disk A present) must cancel queued write before issue");
                CHECK(cache.disks.TakeCommands().empty());
            }
        } else {
            const auto writes = cache.disks.TakeCommands();
            REQUIRE(writes.size() == 1u);
            evict_device_a();
            cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
            {
                INFO("losing Device A before ACK must suppress publishing C");
                CHECK_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(keys[2]));
            }
        }
        CHECK(cache.coordinator.Host().NumPinnedHostCachedBlocks() == 0);
        CHECK(cache.coordinator.Disk().NumPinnedDiskCachedBlocks() == 0);
    }
}

TEST_CASE("DiskTierTest.TailCapEvictionCancelsQueuedAndSuppressesInFlightTailCleaning") {
    // Exercise tail-cap eviction at three lifecycle points:
    // 0: queued tail write evicted from TailTable before TakeCommands()
    // 1: in-flight tail write evicted from TailTable before Complete()
    // 2: in-flight repair of ancestor P0 beneath a Disk tail evicted before Complete()
    for (int mode = 0; mode < 3; ++mode) {
        INFO(mode);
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
            CHECK(AdmitForTest(cache.coordinator, tables, static_cast<std::int32_t>(tokens.size())));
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
                    CHECK(blk);
                    cache.coordinator.Host().CacheHostBlock(blk, k, std::nullopt);
                }
                if (put_on_disk) {
                    const std::array<CacheKey, 2> tkeys{kv, st};
                    CopyToDisk(cache, tkeys);
                    if (!put_on_host) cache.EvictFromHost(tkeys);
                }
            }
            cache.coordinator.Host().CacheHostTail(ContentHash{base.hashes.back()}, tail_pub);
            CHECK(cache.coordinator.ClearDeviceCache());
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
            REQUIRE_FALSE(cache.coordinator.Store().Boundaries().Tails().Contains(target_tail[0].content_hash));
        };

        if (mode == 0) {
            overflow_tail_cap();
            {
                INFO("tail-cap eviction before TakeCommands must cancel queued tail write");
                CHECK(cache.disks.TakeCommands().empty());
            }
            CHECK_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(target_tail[0]));
            CHECK_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(target_tail[1]));
        } else {
            const auto writes = cache.disks.TakeCommands();
            REQUIRE(writes.size() == 1u);
            overflow_tail_cap();
            cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
            if (mode == 1) {
                CHECK_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(target_tail[0]));
                CHECK_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(target_tail[1]));
            } else {
                {
                    INFO("tail-cap eviction during ancestor repair must suppress publishing P0");
                    CHECK_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(base_keys[0]));
                }
            }
        }
        CHECK(cache.coordinator.Host().NumPinnedHostCachedBlocks() == 0);
        CHECK(cache.coordinator.Disk().NumPinnedDiskCachedBlocks() == 0);
    }
}

TEST_CASE("DiskTierTest.PeerHostLandingFullOnlyIsVisibleToKvEventsAndLruCleaning") {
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
    REQUIRE(started.has_value());
    const auto landed = landings.Finish("peer-land-0", kGrain);
    REQUIRE(landed == kGrain);
    // Release the Ready hold (as admission does) before LRU cleaning inspects it.
    started.reset();

    const CacheKey root_key{.group_id = 0, .content_hash = ContentHash{prompt.hashes[0]}};
    const auto* root_node = cache.coordinator.Store().Boundaries().Find(root_key.content_hash);
    REQUIRE(root_node != nullptr);
    CHECK(root_node->boundary_tokens == kGrain);
    cache.coordinator.RefreshBoundaryRoutes(/*disk_enabled=*/true);
    const auto status0 = cache.coordinator.BoundaryEventStatusFor(root_key, 0);
    CHECK(status0.host_publishable);

    // Subsequent page-1 publication with first_new_prefix_page = 1 must keep the
    // root boundary valid and allow LRU cleaning of both landed and new pages.
    const CacheKey page1_key{.group_id = 0, .content_hash = ContentHash{prompt.hashes[1]}};
    {
        auto pub = cache.coordinator.Store().Boundaries().LinkPublication(
            CompletedPages{.tokens = prompt.tokens, .prefix_hashes = prompt.hashes, .first_new_prefix_page = 1});
        CacheBlockRef host_block1 = cache.coordinator.Host().AcquireHostBlock(0, 0);
        REQUIRE(host_block1);
        cache.coordinator.Host().CacheHostBlock(host_block1, page1_key, std::nullopt);
    }

    cache.coordinator.RefreshBoundaryRoutes(/*disk_enabled=*/true);
    CHECK(cache.coordinator.BoundaryEventStatusFor(page1_key, 0).host_publishable);

    const DiskOperation write = cache.Clean(std::array<CacheKey, 2>{root_key, page1_key});
    CHECK(write.kind == DiskOpKind::kWrite);
    CHECK(write.disk_blocks.size() == 2u);
    cache.disks.Complete(cache::DiskDone{.op_id = write.op_id, .success = true});
    CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(root_key));
    CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(page1_key));
}

TEST_CASE("DiskTierTest.LargeSinkTokensDoesNotOverflowInLruCleaning") {
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = kGrain,
         .sink_tokens = std::numeric_limits<std::int32_t>::max(),
         .block_granularity = kGrain},
    };
    DiskTierCache cache(specs, /*disk_parents=*/16);
    const Prompt prompt(2, 709);
    const std::vector<CacheKey> keys = cache.OnHostOnly(prompt);
    REQUIRE(keys.size() == 2u);

    const DiskOperation write = cache.Clean(keys);
    CHECK(write.kind == DiskOpKind::kWrite);
    CHECK(write.disk_blocks.size() == 2u);
    cache.disks.Complete(cache::DiskDone{.op_id = write.op_id, .success = true});
    for (const CacheKey& key : keys) {
        CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
    }
}

TEST_CASE("DiskTierTest.CleaningBacksOffUnderUnadmittedChurnAndWakesOnQualifyingEvents") {
    // 1. Full Host filled with < min_clean_tokens dirty entries + non-full Disk:
    //    StartCleaning() backs off exponentially across continuous short-prompt
    //    churn (both LRU and GDS) and wakes immediately when a >= min_clean_tokens
    //    branch lands on Host.
    for (bool gds : {false, true}) {
        INFO(gds);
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
        REQUIRE(cache.host.NumEmptyLcmBlocks() == 0);
        REQUIRE(cache.disk.NumEmptyLcmBlocks() > 0);

        // First empty scan enters backoff (8 ticks); 100 ticks of continuous
        // short-prompt churn must skip >= 95 scans (exponential: 8+16+32+64).
        cache.disks.StartCleaning();
        CHECK(cache.disks.TakeCommands().empty());
        CHECK(cache.disks.IdleScanSkips() == 0u);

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
            CHECK(cache.disks.TakeCommands().empty());
        }
        {
            INFO("short-prompt Host churn must not defeat empty-scan exponential backoff");
            CHECK(cache.disks.IdleScanSkips() >= 95u);
        }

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
        CHECK(cache.disks.IdleScanSkips() == skips_before);
        const auto writes = cache.disks.TakeCommands();
        {
            INFO("qualifying >= min_clean_tokens branch must wake cleaning immediately");
            REQUIRE(writes.size() == 1u);
        }
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        for (const auto& key : long_keys) {
            CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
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
        CHECK(cache.disks.TakeCommands().empty());
        for (int tick = 0; tick < 25; ++tick) {
            if (tick % 4 == 0) {
                cache.EvictFromHost(cold_prompts.front());
                cold_prompts.pop_front();
                cold_prompts.push_back(cache.OnHostOnly(Prompt(2, cold_seed++)));
            }
            cache.disks.StartCleaning();
            CHECK(cache.disks.TakeCommands().empty());
        }
        {
            INFO("un-reused Host inserts must stay backed off");
            CHECK(cache.disks.IdleScanSkips() >= 22u);
        }

        // Reuse target_branch's State checkpoint on Host -> wakes immediately.
        {
            const std::array tip{target_branch.back()};
            auto& state_index = cache.coordinator.Store().Groups()[1].Index();
            const GroupPrefixProbe probe{.hits = {1}};
            const auto reused = state_index.AcquireMatched(
                cache.host, tip, 0, probe, CacheCoordinatorTestAccess::NextAccessEpoch(cache.coordinator),
                /*session=*/nullptr);
            REQUIRE(reused.blocks.size() == 1u);
        }
        const std::uint64_t skips_before = cache.disks.IdleScanSkips();
        cache.disks.StartCleaning();
        CHECK(cache.disks.IdleScanSkips() == skips_before);
        const auto writes = cache.disks.TakeCommands();
        {
            INFO("reusing a qualifying Host branch must wake cleaning immediately");
            REQUIRE(writes.size() == 1u);
        }
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        for (const auto& key : target_branch) {
            CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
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
        DiskTierCache cache(FullAndState(), /*disk_parents=*/64, limits, /*host_parents=*/16);

        const auto chain = cache.OnHostOnly(Prompt(3, 77));  // P0, P1, P2, State2
        CopyToDisk(cache, chain);
        // Evict P1, P2, State2 from Host; keep P0 on Host+Disk.
        cache.EvictFromHost(std::span{chain}.subspan(1));
        std::int32_t short_seed = 400;
        while (cache.host.NumEmptyLcmBlocks() > 0) {
            cache.OnHostOnly(Prompt(1, short_seed++));
        }

        cache.disks.StartCleaning();
        CHECK(cache.disks.TakeCommands().empty());
        cache.disks.StartCleaning();
        CHECK(cache.disks.TakeCommands().empty());
        CHECK(cache.disks.IdleScanSkips() == 1u);

        // Drop ancestor P0 from Disk -> must wake immediately and repair P0.
        REQUIRE(cache.coordinator.Disk().DropUnreadableEntry(chain[0]));
        const std::uint64_t skips_before = cache.disks.IdleScanSkips();
        cache.disks.StartCleaning();
        CHECK(cache.disks.IdleScanSkips() == skips_before);
        const auto repair = cache.disks.TakeCommands();
        {
            INFO("Disk removal must wake backed-off cleaning immediately for repair");
            REQUIRE(repair.size() == 1u);
        }
        cache.disks.Complete(cache::DiskDone{.op_id = repair[0].op_id, .success = true});
        CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(chain[0]));
    }

    // 4. Undemoting a qualifying Host branch wakes cleaning immediately.
    {
        DiskConfig limits = Limits();
        limits.min_clean_tokens = 2 * kGrain;
        DiskTierCache cache(FullAndState(), /*disk_parents=*/32, limits, /*host_parents=*/16);
        cache.coordinator.SetCheckpointDemotion(true);

        const auto keys = cache.OnHostOnly(Prompt(2, 88));
        REQUIRE_FALSE(keys.empty());
        REQUIRE(keys.back().group_id == 1u);
        REQUIRE(cache.coordinator.DemoteEntries(std::span{keys}.last(1)) == 1);

        cache.disks.StartCleaning();
        CHECK(cache.disks.TakeCommands().empty());
        cache.disks.StartCleaning();
        CHECK(cache.disks.TakeCommands().empty());
        CHECK(cache.disks.IdleScanSkips() == 1u);

        cache.coordinator.Host().TouchHostKeys(keys);
        const std::uint64_t skips_before = cache.disks.IdleScanSkips();
        cache.disks.StartCleaning();
        CHECK(cache.disks.IdleScanSkips() == skips_before);
        const auto writes = cache.disks.TakeCommands();
        {
            INFO("undemoting a qualifying Host branch must wake cleaning immediately");
            REQUIRE(writes.size() == 1u);
        }
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        for (const auto& key : keys) {
            CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
        }
    }

    // 5. require_reuse_for_cleaning=true + dirty repair ancestor at
    //    boundary_tokens >= min_clean_tokens landing on Host under an existing
    //    Disk tip/checkpoint wakes repair immediately (even without Host reuse).
    //    Tests both FullOnly() (is_primary_group == true, directly exercising
    //    the independent NoteRepairHostInsert check) and FullAndState().
    for (bool full_only : {true, false}) {
        INFO(full_only);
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
        CHECK(cache.disks.TakeCommands().empty());
        cache.disks.StartCleaning();
        CHECK(cache.disks.TakeCommands().empty());
        CHECK(cache.disks.IdleScanSkips() == 1u);

        // Now dirty ancestor P1 (boundary_tokens == 8 >= min_clean_tokens) lands
        // on Host beneath the Disk tip/checkpoint (with was_acquired == false).
        // NoteRepairHostInsert() must wake cleaning immediately to repair P1.
        {
            CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(chain[1].group_id, 0);
            REQUIRE(blk);
            cache.coordinator.Host().CacheHostBlock(blk, chain[1], std::nullopt);
        }
        const std::uint64_t skips_before = cache.disks.IdleScanSkips();
        cache.disks.StartCleaning();
        CHECK(cache.disks.IdleScanSkips() == skips_before);
        const auto repair = cache.disks.TakeCommands();
        {
            INFO("dirty repair ancestor >= min_clean_tokens must wake cleaning immediately under require_reuse");
            REQUIRE(repair.size() == 1u);
        }
        cache.disks.Complete(cache::DiskDone{.op_id = repair[0].op_id, .success = true});
        CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(chain[1]));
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
            REQUIRE(reused.blocks.size() == 1u);
        }
        BoundaryTree::Node* a0_node = cache.coordinator.Store().Boundaries().Find(branch_a[0].content_hash);
        BoundaryTree::Node* b0_node = cache.coordinator.Store().Boundaries().Find(branch_b[0].content_hash);
        REQUIRE(a0_node != nullptr);
        REQUIRE(b0_node != nullptr);

        // Hold both A0 and B0 pending -> StartCleaning() enters backoff.
        std::optional<CacheEvictor::PendingHostStore> pending_a(std::in_place, cache.coordinator.Evictor(), *a0_node,
                                                                branch_a[0], /*checkpoint=*/false, /*reserved=*/false);
        CacheEvictor::PendingHostStore pending_b(cache.coordinator.Evictor(), *b0_node, branch_b[0],
                                                 /*checkpoint=*/false, /*reserved=*/false);
        cache.disks.StartCleaning();
        CHECK(cache.disks.TakeCommands().empty());
        cache.disks.StartCleaning();
        CHECK(cache.disks.TakeCommands().empty());
        CHECK(cache.disks.IdleScanSkips() == 1u);

        // Settle A0 while B0 remains pending (pending_host_keys: 2 -> 1 > 0):
        // monotonic pending_host_key_settlements must wake cleaning immediately.
        pending_a.reset();
        REQUIRE(cache.coordinator.Store().PendingHostKeys().size() == 1u);
        const std::uint64_t skips_before = cache.disks.IdleScanSkips();
        cache.disks.StartCleaning();
        CHECK(cache.disks.IdleScanSkips() == skips_before);
        const auto writes = cache.disks.TakeCommands();
        {
            INFO(
                "settling a blocking pending Host store must wake cleaning even while "
                "unrelated pending stores remain active");
            REQUIRE(writes.size() == 1u);
        }
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        for (const auto& key : branch_a) {
            CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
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
            CHECK(cache.disks.TakeCommands().empty());
        }
        {
            INFO("sustained un-cleanable pending-store churn must still back off via wakeup-storm breaker");
            CHECK(cache.disks.IdleScanSkips() - skips_before_churn >= 45u);
        }
    }
}

TEST_CASE("DiskTierTest.LruCleaningLargePoolShortPromptsDoesNotSpin") {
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
    REQUIRE(cache.host.NumEmptyLcmBlocks() == 0);
    REQUIRE(cache.disk.NumEmptyLcmBlocks() > 0);
    const auto reserve = cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/16);
    REQUIRE_FALSE(reserve.meets_target);
    REQUIRE_FALSE(reserve.disk_saturated);

    const auto t0 = std::chrono::steady_clock::now();
    cache.disks.StartCleaning();
    const auto t1 = std::chrono::steady_clock::now();
    CHECK(cache.disks.TakeCommands().empty());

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
        CHECK(cache.disks.TakeCommands().empty());
    }
    const double first_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "first_scan_ms" << "=" << (std::to_string(first_ms)) << '\n';
    std::cout << "ticks_200_cleaning_ms" << "=" << (std::to_string(cleaning_total_ms)) << '\n';
    std::cout << "idle_scan_skips" << "=" << (std::to_string(cache.disks.IdleScanSkips())) << '\n';
    CHECK(cache.disks.IdleScanSkips() >= 190u);
    CHECK(cleaning_total_ms < 500.0);

    // Once a qualifying >= min_clean_tokens branch lands on Host, cleaning must
    // still wake immediately and publish it to Disk.
    const auto qualifying = cache.OnHostOnly(Prompt(4, 999999));
    cache.disks.StartCleaning();
    const auto writes = cache.disks.TakeCommands();
    REQUIRE(writes.size() == 1u);
    cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
    for (const auto& key : qualifying) {
        CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(key));
    }
}

TEST_CASE("DiskTierTest.LruCleaningHybridZeroMinTokensWithDemotedCheckpointsAndKvChurn") {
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
        DiskTierCache cache(packed_hybrid, /*disk_parents=*/64, limits, /*host_parents=*/16);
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
            REQUIRE(cache.coordinator.DemoteEntries(state_only) == 1);
        }
        while (cache.host.NumEmptyLcmBlocks() > 0) {
            branches.push_back(cache.OnHostOnly(Prompt(1, 100 + static_cast<std::int32_t>(branches.size()))));
        }
        REQUIRE(cache.host.NumEmptyLcmBlocks() == 0);

        const auto reserve_met = cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/4);
        {
            INFO("4 demoted whole State parents must satisfy target=4 clean reserve");
            CHECK(reserve_met.meets_target);
        }
        cache.disks.StartCleaning();
        CHECK(cache.disks.TakeCommands().empty());

        // Evict one demoted State parent and refill with a live dirty branch so
        // only 3 demoted State parents remain (< target 4): CleanReserveStatus
        // must report meets_target=false with empty counted_disk_clean_parents,
        // and StartCleaning() must wake and clean the oldest live dirty branch.
        cache.EvictFromHost(std::span{branches[0]}.last(1));
        cache.OnHostOnly(Prompt(1, 999));
        REQUIRE(cache.host.NumEmptyLcmBlocks() == 0);
        const auto reserve_below = cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/4);
        CHECK_FALSE(reserve_below.meets_target);
        {
            INFO("non-Disk demoted parents must not be recorded as Disk-backed reserve parents");
            CHECK(reserve_below.counted_disk_clean_parents.empty());
        }

        cache.disks.StartCleaning();
        const auto writes = cache.disks.TakeCommands();
        REQUIRE(writes.size() == 1u);
        cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
        CHECK(cache.coordinator.Disk().NumDiskCachedBlocks() > 0);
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
            REQUIRE(pin);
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
                    REQUIRE(blk);
                    cache.coordinator.Host().CacheHostBlock(blk, k, std::nullopt);
                }
            }
            REQUIRE(cache.coordinator.ClearDeviceCache());
        }
        REQUIRE(cache.host.NumEmptyLcmBlocks() == 0);
        REQUIRE_FALSE(cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/8).meets_target);

        // First scan finds 0 cleanable branches and enters backoff.
        cache.disks.StartCleaning();
        CHECK(cache.disks.TakeCommands().empty());
        CHECK(cache.disks.IdleScanSkips() == 0u);

        // 100 ticks of continuous non-State KV inserts (min_clean_tokens=0!):
        // MUST NOT trigger spurious wakeups on a Hybrid model.
        for (int tick = 0; tick < 100; ++tick) {
            if (tick % 2 == 0) {
                const Prompt p(1, kv_seed++);
                auto tables = cache.OnDevice(p);
                cache.coordinator.Free(tables);
                const auto kv_key = cache.DeviceKeys(p).front();
                CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(0, 0);
                REQUIRE(blk);
                cache.coordinator.Host().CacheHostBlock(blk, kv_key, std::nullopt);
                REQUIRE(cache.coordinator.ClearDeviceCache());
            }
            cache.disks.StartCleaning();
            CHECK(cache.disks.TakeCommands().empty());
        }
        {
            INFO("non-State KV inserts must not defeat Hybrid idle-scan backoff even when min_clean_tokens=0");
            CHECK(cache.disks.IdleScanSkips() >= 95u);
        }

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
                REQUIRE(pin);
                pins.push_back(std::move(pin));
                live_pinned.push_back(keys);
            }
            cache.disks.StartCleaning();
            CHECK(cache.disks.TakeCommands().empty());
        }
        {
            INFO("wakeup-storm breaker must enforce exponential backoff after repeated empty wakeups");
            CHECK(cache.disks.IdleScanSkips() - skips_before_storm >= 85u);
        }
    }
}

TEST_CASE("DiskTierTest.LruCleaningRepairFallbackDoesNotStarveBehindOlderEntries") {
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
        INFO(older_prompts);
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
        const std::array<CacheKey, 2> tip_evict_order{repair_chain[2], repair_chain[1]};
        cache.EvictFromHost(tip_evict_order);

        // Fill remaining Host parents so empty_parents < target.
        std::int32_t filler_seed = 800000;
        while (cache.host.NumEmptyLcmBlocks() > 0) {
            cache.OnHostOnly(Prompt(1, filler_seed++));
        }
        REQUIRE_FALSE(cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/8).meets_target);

        bool repaired = false;
        const int max_ticks = older_prompts * 20 < 16384 ? 1 : 20;
        for (int tick = 0; tick < max_ticks && !repaired; ++tick) {
            cache.disks.StartCleaning();
            const auto writes = cache.disks.TakeCommands();
            if (!writes.empty()) {
                REQUIRE(writes.size() == 1u);
                cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
                repaired = cache.coordinator.Disk().ContainsDiskCachedBlock(repair_chain[0]);
            }
        }
        {
            INFO("repairable dirty ancestor behind " << (older_prompts * 20) << " older Host entries must not starve");
            CHECK(repaired);
        }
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
        REQUIRE(keys.size() == 11u);
        const std::uint64_t straddle_epoch = CacheCoordinatorTestAccess::NextAccessEpoch(cache.coordinator);
        for (std::size_t i = 0; i < 10; ++i) {
            CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(keys[i].group_id, 0);
            REQUIRE(blk);
            PrefixCacheIndex::CachedBlockMetadata meta{};
            meta.eviction.last_access_epoch = straddle_epoch;
            meta.eviction.logical_block_index = static_cast<std::int32_t>(i);
            meta.eviction.boundary_kind = CacheBoundaryKind::kChunk;
            meta.max_access_epoch = straddle_epoch;
            cache.coordinator.Host().CacheHostBlock(blk, keys[i], meta);
        }
        {
            CacheBlockRef sblk = cache.coordinator.Host().AcquireHostBlock(keys[10].group_id, 0);
            REQUIRE(sblk);
            cache.coordinator.Host().CacheHostBlock(sblk, keys[10], std::nullopt);
        }
        REQUIRE(cache.coordinator.ClearDeviceCache());
        // Copy pages 1..9 and State to Disk; evict State from Host (Disk-only
        // checkpoint) while leaving pages 0..9 on Host (only page 0 is dirty).
        CopyToDisk(cache, std::span{keys}.subspan(1));
        cache.EvictFromHost(std::span{keys}.last(1));

        std::int32_t filler_seed = 960000;
        while (cache.host.NumEmptyLcmBlocks() > 0) {
            cache.OnHostOnly(Prompt(1, filler_seed++));
        }
        REQUIRE_FALSE(cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/8).meets_target);

        // Tick 1 hits kMaxRepairFallbackRawSteps mid-straddle_epoch before
        // reaching page 0.
        cache.disks.StartCleaning();
        {
            INFO("tick 1 should hit raw step budget mid-epoch before reaching page 0");
            CHECK(cache.disks.TakeCommands().empty());
        }

        // Subsequent probes must resume from last_completed_epoch (re-entering
        // straddle_epoch) and repair page 0 without skipping it.
        bool repaired = false;
        for (int tick = 0; tick < 20 && !repaired; ++tick) {
            cache.disks.StartCleaning();
            const auto writes = cache.disks.TakeCommands();
            if (!writes.empty()) {
                REQUIRE(writes.size() == 1u);
                cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
                repaired = cache.coordinator.Disk().ContainsDiskCachedBlock(keys[0]);
            }
        }
        {
            INFO("dirty ancestor in tail of straddling epoch must not be skipped on resume");
            CHECK(repaired);
        }
    }
    // SLRU repair scan crossing Probationary -> Protected boundary:
    // place 18,000 non-repairable Probationary KV blocks + 18,000 non-repairable
    // Protected KV blocks ahead of a dirty Protected ancestor needed by a
    // Disk-only checkpoint. Resuming by full EvictionRank (slru_tier, epoch)
    // must advance across the tier boundary and repair the Protected ancestor
    // instead of cycling inside Probationary.
    {
        DiskConfig limits = Limits();
        limits.min_clean_tokens = 2 * kGrain;
        limits.require_reuse_for_cleaning = true;
        limits.max_host_blocks = 256;
        limits.max_write_host_blocks = 256;
        limits.max_blocks_per_operation = 64;
        constexpr int kProbPrompts = 900;  // 900 * 20 = 18,000 Probationary KV blocks
        constexpr int kProtPrompts = 900;  // 900 * 20 = 18,000 Protected KV blocks
        // Host capacity must leave 75% Protected cap > 18,000 KV blocks + repair ancestor.
        const std::int32_t kv_parents = ((kProbPrompts + kProtPrompts) * 20 + 31) / 32;
        const std::int32_t state_parents = kProbPrompts + kProtPrompts;
        const std::int32_t host_parents = kv_parents + state_parents + 64;
        DiskTierCache cache(specs, /*disk_parents=*/64, limits, host_parents);
        cache.coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        // Populate 18,000 Protected KV entries (older epochs) + 18,000 Probationary
        // KV entries (newer epochs, so epoch-only resume would jump back into them).
        for (int i = 0; i < kProtPrompts; ++i) {
            const auto keys = cache.OnHostOnly(Prompt(20, 300000 + i));
            cache.coordinator.Host().TouchHostKeys(std::span{keys}.first(20));
        }
        // Repairable dirty ancestor promoted into Protected AFTER the 18,000
        // Protected entries above, so reaching it requires resuming inside tier 1.
        const auto repair_chain = cache.OnHostOnly(Prompt(2, 970000));  // P0, P1, State1
        cache.coordinator.Host().TouchHostKeys(std::span{repair_chain}.first(1));
        REQUIRE(
            cache.coordinator.GroupPrefixIndex(0).Inspect(cache.host, repair_chain[0])->metadata.eviction.slru_tier ==
            1u);
        const std::array<CacheKey, 2> tip_keys{repair_chain[1], repair_chain[2]};
        CopyToDisk(cache, tip_keys);
        const std::array<CacheKey, 2> tip_evict_order{repair_chain[2], repair_chain[1]};
        cache.EvictFromHost(tip_evict_order);

        for (int i = 0; i < kProbPrompts; ++i) {
            cache.OnHostOnly(Prompt(20, 400000 + i));
        }

        std::int32_t filler_seed = 980000;
        while (cache.host.NumEmptyLcmBlocks() > 0) {
            cache.OnHostOnly(Prompt(1, filler_seed++));
        }
        REQUIRE_FALSE(cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/8).meets_target);

        // Scan 1 (tick 0) covers 16,384 Probationary entries (backoff 8);
        // Scan 2 (tick 9) crosses into Protected (backoff 16);
        // Scan 3 (tick 26) reaches and repairs the Protected ancestor.
        bool repaired = false;
        for (int tick = 0; tick < 40 && !repaired; ++tick) {
            cache.disks.StartCleaning();
            const auto writes = cache.disks.TakeCommands();
            if (!writes.empty()) {
                REQUIRE(writes.size() == 1u);
                cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
                repaired = cache.coordinator.Disk().ContainsDiskCachedBlock(repair_chain[0]);
            }
        }
        {
            INFO("SLRU repair scan must resume by full EvictionRank across Probationary -> Protected");
            CHECK(repaired);
        }
    }
}

TEST_CASE("DiskTierTest.SlruRepairFallbackResumesWithinSingleOversizedDemotionRank") {
    // Regression test: when a single Protected-cap bulk demotion places
    // > 2 * 16,384 non-repairable blocks and a trailing dirty repairable
    // ancestor into ONE Probationary rank (same refresh epoch), both Hybrid and
    // KV-only fallback scans must:
    //   1) seek directly past saved tie-breakers in O(log N) and stream entries
    //      lazily in candidate order (including interior blocks), keeping
    //      entries visited per tick bounded by kMaxRepairFallbackRawSteps
    //      instead of re-reading all N entries on every tick; and
    //   2) resume across multiple chunks within that same rank and eventually
    //      repair the trailing ancestor.
    constexpr std::size_t kBudget = 16384u;

    // 1) Hybrid (Full + State): 34,000 (> 2 * 16,384) non-repairable
    //    Probationary KV blocks preceding a dirty ancestor needed by a
    //    Disk-only checkpoint in one rank.
    {
        const std::vector<CacheGroupSpec> specs{
            {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 32, .block_granularity = kGrain},
            {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        };
        DiskConfig limits = Limits();
        limits.min_clean_tokens = 2 * kGrain;
        limits.require_reuse_for_cleaning = true;
        limits.max_host_blocks = 256;
        limits.max_write_host_blocks = 256;
        limits.max_blocks_per_operation = 1;
        // 5,600 parents * 32 = 179,200 weight; 75% Protected cap = 134,400 weight.
        constexpr std::int32_t kHostParents = 5600;
        constexpr int kBulkPrompts = 170;  // 170 * 200 = 34,000 KV blocks (> 2 * 16,384)
        constexpr int kPagesPerPrompt = 200;
        constexpr std::size_t kBulkBlocks =
            static_cast<std::size_t>(kBulkPrompts) * static_cast<std::size_t>(kPagesPerPrompt);
        DiskTierCache cache(specs, /*disk_parents=*/64, limits, kHostParents);
        cache.coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        std::vector<CacheKey> bulk_kv_keys;
        bulk_kv_keys.reserve(kBulkBlocks);
        for (int i = 0; i < kBulkPrompts; ++i) {
            const auto keys = cache.OnHostOnly(Prompt(kPagesPerPrompt, 500000 + i));
            bulk_kv_keys.insert(bulk_kv_keys.end(), keys.begin(), keys.begin() + kPagesPerPrompt);
        }
        // Repair chain allocated AFTER all bulk prompts so P0 (logical_block_index = 0)
        // has a larger lcm_block_id than every bulk prompt's page-0 block and
        // sorts LAST inside the shared demotion rank.
        const auto repair_chain = cache.OnHostOnly(Prompt(2, 590000));  // P0, P1, State1
        const CacheKey& repair_ancestor = repair_chain[0];
        const std::array<CacheKey, 2> tip_keys{repair_chain[1], repair_chain[2]};
        CopyToDisk(cache, tip_keys);
        const std::array<CacheKey, 2> tip_evict_order{repair_chain[2], repair_chain[1]};
        cache.EvictFromHost(tip_evict_order);

        // Promote the 34,000 bulk KV blocks and P0 into Protected (weight 34,001).
        cache.coordinator.Host().TouchHostKeys(bulk_kv_keys);
        cache.coordinator.Host().TouchHostKeys(std::span{&repair_ancestor, 1});

        // Fill Protected up to 15 weight below the 134,400 cap with 3,137 newer
        // State checkpoints (3,137 * 32 = 100,384; total Protected = 134,385).
        std::vector<CacheKey> filler_states;
        filler_states.reserve(3137);
        for (int i = 0; i < 3137; ++i) {
            const auto keys = cache.OnHostOnly(Prompt(1, 510000 + i));
            filler_states.push_back(keys.back());
        }
        cache.coordinator.Host().TouchHostKeys(filler_states);

        // Promote 1,064 newer State checkpoints (weight 34,048) in ONE
        // TouchHostKeys call so all 34,000 bulk KV blocks AND P0 are demoted
        // into ONE single Probationary rank sharing one refresh epoch.
        std::vector<CacheKey> pusher_states;
        pusher_states.reserve(1064);
        for (int i = 0; i < 1064; ++i) {
            const auto keys = cache.OnHostOnly(Prompt(1, 520000 + i));
            pusher_states.push_back(keys.back());
        }
        cache.coordinator.Host().TouchHostKeys(pusher_states);

        const auto ancestor_snap = cache.coordinator.GroupPrefixIndex(0).Inspect(cache.host, repair_ancestor);
        REQUIRE(ancestor_snap.has_value());
        REQUIRE(ancestor_snap->metadata.eviction.slru_tier == 0u);
        const std::uint64_t demoted_epoch = ancestor_snap->metadata.eviction.last_access_epoch;
        for (const CacheKey& k : bulk_kv_keys) {
            const auto snap = cache.coordinator.GroupPrefixIndex(0).Inspect(cache.host, k);
            REQUIRE(snap.has_value());
            REQUIRE(snap->metadata.eviction.slru_tier == 0u);
            REQUIRE(snap->metadata.eviction.last_access_epoch == demoted_epoch);
        }

        std::int32_t filler_seed = 530000;
        while (cache.host.NumEmptyLcmBlocks() > 0) {
            cache.OnHostOnly(Prompt(1, filler_seed++));
        }
        REQUIRE_FALSE(cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/8).meets_target);

        // Tick 1 exhausts the 16,384 raw-step budget inside the single demotion
        // rank without reading all 34,000 entries.
        cache.disks.StartCleaning();
        CHECK(cache.disks.TakeCommands().empty());
        const std::size_t tick1_visited = cache.disks.LastRepairScanEntriesVisited();
        CHECK(tick1_visited >= kBudget);
        CHECK(tick1_visited <= kBudget + 2u);

        // Subsequent ticks must seek directly past saved tie-breakers, visiting
        // at most kBudget + 2 entries per tick and ~N total across all chunks.
        std::size_t total_visited = tick1_visited;
        std::size_t active_scan_ticks = 1u;
        bool repaired = false;
        for (int tick = 0; tick < 60 && !repaired; ++tick) {
            cache.disks.StartCleaning();
            const std::size_t visited = cache.disks.LastRepairScanEntriesVisited();
            if (visited > 0u) {
                ++active_scan_ticks;
                CHECK(visited <= kBudget + 2u);
                total_visited += visited;
            }
            const auto writes = cache.disks.TakeCommands();
            if (!writes.empty()) {
                REQUIRE(writes.size() == 1u);
                cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
                repaired = cache.coordinator.Disk().ContainsDiskCachedBlock(repair_ancestor);
            }
        }
        {
            // Older unpromoted Probationary KV blocks from filler/pusher states
            // (3,137 + 1,064 = 4,201) plus the 34,001-entry demotion rank =
            // 38,202 total entries visited across 3 chunks with zero re-reads.
            INFO("Hybrid SLRU repair fallback must stream O(budget) per tick across a >2*16,384 demotion rank");
            CHECK(repaired);
            CHECK(active_scan_ticks == 3u);
            CHECK(total_visited <= kBulkBlocks + 4250u);
        }
    }

    // 2) KV-only (FullOnly): same single > 2 * 16,384 demotion rank in Phase 2
    //    fallback (repairable interior ancestor sits under a pinned Disk-clean
    //    leaf so Phase 1 cannot peel it).
    {
        const std::vector<CacheGroupSpec> specs{
            {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 32, .block_granularity = kGrain},
        };
        DiskConfig limits = Limits();
        limits.min_clean_tokens = 2 * kGrain;
        limits.require_reuse_for_cleaning = true;
        limits.max_host_blocks = 256;
        limits.max_write_host_blocks = 256;
        limits.max_blocks_per_operation = 1;
        // 4,400 parents * 32 = 140,800 blocks; 75% Protected cap = 105,600 blocks.
        constexpr std::int32_t kHostParents = 4400;
        constexpr int kBulkPrompts = 170;  // 170 * 200 = 34,000 blocks (> 2 * 16,384)
        constexpr int kPagesPerPrompt = 200;
        constexpr std::size_t kBulkBlocks =
            static_cast<std::size_t>(kBulkPrompts) * static_cast<std::size_t>(kPagesPerPrompt);
        DiskTierCache cache(specs, /*disk_parents=*/64, limits, kHostParents);
        cache.coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

        std::vector<CacheKey> bulk_kv_keys;
        bulk_kv_keys.reserve(kBulkBlocks);
        for (int i = 0; i < kBulkPrompts; ++i) {
            const auto keys = cache.OnHostOnly(Prompt(kPagesPerPrompt, 600000 + i));
            bulk_kv_keys.insert(bulk_kv_keys.end(), keys.begin(), keys.end());
        }
        // Repair chain {P0, P1}: copy P1 to Disk and pin P1 on Host so Phase 1
        // skips P1 and only Phase 2 can reach dirty interior ancestor P0.
        const auto repair_chain = cache.OnHostOnly(Prompt(2, 690000));
        REQUIRE(repair_chain.size() == 2u);
        const CacheKey& repair_ancestor = repair_chain[0];
        const CacheKey& repair_tip = repair_chain[1];
        CopyToDisk(cache, std::span{&repair_tip, 1});
        CacheBlockRef pin_tip = cache.coordinator.Store().AcquireHostCachedBlock(repair_tip);
        REQUIRE(pin_tip);

        cache.coordinator.Host().TouchHostKeys(bulk_kv_keys);
        cache.coordinator.Host().TouchHostKeys(std::span{&repair_ancestor, 1});

        // Fill Protected to exact cap 105,600 (34,001 + 71,599).
        constexpr std::size_t kFillerBlocks = 71599u;
        std::vector<CacheKey> filler_keys;
        filler_keys.reserve(kFillerBlocks);
        for (int i = 0; i < 358; ++i) {
            const auto keys = cache.OnHostOnly(Prompt(kPagesPerPrompt, 610000 + i));
            for (const CacheKey& k : keys) {
                if (filler_keys.size() < kFillerBlocks) {
                    filler_keys.push_back(k);
                }
            }
        }
        REQUIRE(filler_keys.size() == kFillerBlocks);
        cache.coordinator.Host().TouchHostKeys(filler_keys);

        // Promote 34,001 newer blocks in ONE TouchHostKeys call -> demotes all
        // 34,000 bulk blocks AND P0 into ONE single Probationary rank.
        constexpr std::size_t kPusherBlocks = kBulkBlocks + 1u;
        std::vector<CacheKey> pusher_keys;
        pusher_keys.reserve(kPusherBlocks);
        for (int i = 0; i < 171; ++i) {
            const auto keys = cache.OnHostOnly(Prompt(kPagesPerPrompt, 620000 + i));
            for (const CacheKey& k : keys) {
                if (pusher_keys.size() < kPusherBlocks) {
                    pusher_keys.push_back(k);
                }
            }
        }
        REQUIRE(pusher_keys.size() == kPusherBlocks);
        cache.coordinator.Host().TouchHostKeys(pusher_keys);

        const auto ancestor_snap = cache.coordinator.GroupPrefixIndex(0).Inspect(cache.host, repair_ancestor);
        REQUIRE(ancestor_snap.has_value());
        REQUIRE(ancestor_snap->metadata.eviction.slru_tier == 0u);
        const std::uint64_t demoted_epoch = ancestor_snap->metadata.eviction.last_access_epoch;
        for (const CacheKey& k : bulk_kv_keys) {
            const auto snap = cache.coordinator.GroupPrefixIndex(0).Inspect(cache.host, k);
            REQUIRE(snap.has_value());
            REQUIRE(snap->metadata.eviction.slru_tier == 0u);
            REQUIRE(snap->metadata.eviction.last_access_epoch == demoted_epoch);
        }

        std::int32_t filler_seed = 630000;
        while (cache.host.NumEmptyLcmBlocks() > 0) {
            cache.OnHostOnly(Prompt(1, filler_seed++));
        }
        REQUIRE_FALSE(cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/8).meets_target);

        cache.disks.StartCleaning();
        CHECK(cache.disks.TakeCommands().empty());
        const std::size_t tick1_visited = cache.disks.LastRepairScanEntriesVisited();
        CHECK(tick1_visited >= kBudget);
        CHECK(tick1_visited <= kBudget + 2u);

        std::size_t total_visited = tick1_visited;
        std::size_t active_scan_ticks = 1u;
        bool repaired = false;
        for (int tick = 0; tick < 60 && !repaired; ++tick) {
            cache.disks.StartCleaning();
            const std::size_t visited = cache.disks.LastRepairScanEntriesVisited();
            if (visited > 0u) {
                ++active_scan_ticks;
                CHECK(visited <= kBudget + 2u);
                total_visited += visited;
            }
            const auto writes = cache.disks.TakeCommands();
            if (!writes.empty()) {
                REQUIRE(writes.size() == 1u);
                cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
                repaired = cache.coordinator.Disk().ContainsDiskCachedBlock(repair_ancestor);
            }
        }
        {
            // 200 older unpromoted leftover blocks from filler/pusher prompts
            // plus the 34,001-entry demotion rank = 34,201 total entries across
            // 3 chunks with zero re-reads.
            INFO("KV-only SLRU repair fallback must stream O(budget) per tick across a >2*16,384 demotion rank");
            CHECK(repaired);
            CHECK(active_scan_ticks == 3u);
            CHECK(total_visited <= kBulkBlocks + 250u);
        }
        pin_tip.reset();
    }
}

TEST_CASE("DiskTierTest.AcquireHostLandingLargeDiskCleanPoolBenchmark") {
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
    REQUIRE(cache.host.NumEmptyLcmBlocks() == 0);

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
        REQUIRE(planner.FitWhole(demand));
        planner.Minimize(demand);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double avg_plan_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / kIters;

    const auto t2 = std::chrono::steady_clock::now();
    auto landed = cache.coordinator.Host().AcquireHostLanding(groups, buckets);
    const auto t3 = std::chrono::steady_clock::now();
    const double landing_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
    CHECK(landed.stats.allocated == 64u);
    std::fprintf(stderr,
                 "[BENCH] AcquireHostLanding (53.9K Disk-clean + 10.2K older dirty): "
                 "FitWhole+Minimize avg=%.3f ms, AcquireHostLanding=%.3f ms\n",
                 avg_plan_ms, landing_ms);
    {
        INFO("streaming HostCopyCursor FitWhole must stay demand-bounded (<5ms CI bound)");
        CHECK(avg_plan_ms < 5.0);
    }
}

TEST_CASE("DiskTierTest.CleanReserveStatusDeepHybridChainsBenchmark") {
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
    REQUIRE(cache.host.NumEmptyLcmBlocks() == 0);

    const std::int32_t target_parents = host_parents / 2;
    constexpr int kIters = 10;
    bool meets = false;
    // Warm the reusable arena once before timing steady-state per-tick cost.
    REQUIRE(cache.coordinator.Host().CleanReserveStatus(target_parents).meets_target);
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < kIters; ++it) {
        const auto report = cache.coordinator.Host().CleanReserveStatus(target_parents);
        meets = report.meets_target;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double avg_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / kIters;
    CHECK(meets);
    std::fprintf(stderr,
                 "[BENCH] CleanReserveStatus (500 x 64-page branches, 32K nodes, 128.5K Host blocks, target=%d): "
                 "avg=%.3f ms\n",
                 target_parents, avg_ms);
}

TEST_CASE("DiskTierTest.HostCopyCursorMatchesEagerReferenceAcrossAllStages") {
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
    REQUIRE(dead_keys.size() == 3u);
    cache.EvictFromHost(std::span{dead_keys}.subspan(1, 1));

    // Device + Host duplicate prompt (State in Stage 2, Full KV in Stage 3).
    const Prompt dev_dup(2, 102);
    auto dev_tables = cache.OnDevice(dev_dup);
    cache.coordinator.Free(dev_tables);
    const auto dev_dup_keys = cache.DeviceKeys(dev_dup);
    for (const CacheKey& k : dev_dup_keys) {
        CacheBlockRef blk = cache.coordinator.Host().AcquireHostBlock(k.group_id, 0);
        REQUIRE(blk);
        cache.coordinator.Host().CacheHostBlock(blk, k, std::nullopt);
    }

    // Multi-State Disk-clean prompt with differing sibling epochs:
    // State group 1 at older epoch, State group 2 touched to a strictly newer epoch.
    const auto multi_ep_keys = cache.OnHostOnly(Prompt(1, 103));
    REQUIRE(multi_ep_keys.size() == 3u);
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
    REQUIRE(sib_pin);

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
        std::vector<HostCopyVictim> out;
        std::unordered_set<CacheBlockLocation, CacheBlockLocationHash> seen;
        for (const auto& group : store.Groups()) {
            group.Index().ForEachEntry(host, [&](const CacheKey& key, const auto& entry) {
                if (entry.pinned || seen.contains(entry.location) || !group.Index().Contains(disk, key)) return;
                HostCopyVictim copy{entry.metadata.eviction.last_access_epoch, {{group.Id(), entry.location}}};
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
                out.push_back(std::move(copy));
            });
        }
        std::ranges::sort(out, eager_older);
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
    REQUIRE(got_all.size() == exp_all.size());
    for (std::size_t i = 0; i < exp_all.size(); ++i) {
        {
            INFO("victim index " << i);
            CHECK(got_all[i].epoch == exp_all[i].epoch);
        }
        {
            INFO("victim index " << i);
            CHECK(got_all[i].members == exp_all[i].members);
        }
    }

    const auto got_disk = DiskCleanHostCopies(store);
    const auto exp_disk = eager_disk_clean();
    REQUIRE(got_disk.size() == exp_disk.size());
    for (std::size_t i = 0; i < exp_disk.size(); ++i) {
        {
            INFO("disk-clean index " << i);
            CHECK(got_disk[i].epoch == exp_disk[i].epoch);
        }
        {
            INFO("disk-clean index " << i);
            CHECK(got_disk[i].members == exp_disk[i].members);
        }
    }
}

TEST_CASE("DiskTierTest.CleanReserveStatusTracksHostPinsAndDiskInvalidationInO1") {
    DiskConfig limits = Limits();
    limits.max_host_blocks = 8;
    limits.max_write_host_blocks = 8;
    limits.max_blocks_per_operation = 8;
    DiskTierCache cache(FullAndState(), /*disk_parents=*/16, limits, /*host_parents=*/3);

    // 2-page prompt fills all 3 Host parents (2 Full KV + 1 State) and is copied to Disk.
    const auto keys = cache.OnHostOnly(Prompt(2, 700));
    REQUIRE(keys.size() == 3u);  // P0.KV, P1.KV, P1.State
    CopyToDisk(cache, keys);
    REQUIRE(cache.host.NumEmptyLcmBlocks() == 0);
    CHECK(cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/3).meets_target);

    // Pinning ancestor P0.KV via Find() makes P0's parent dirty (stopping climb
    // below P0 so P1.KV and P1.State remain independently clean: 2/3 parents).
    {
        CacheBlockRef pin = cache.coordinator.Store().Groups()[0].Index().Find(cache.host, keys[0]);
        REQUIRE(pin);
        CHECK_FALSE(cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/3).meets_target);
        CHECK(cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/2).meets_target);
    }
    // Dropping `pin` immediately restores all three clean Host parents.
    CHECK(cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/3).meets_target);

    // Pinning leaf P1.KV via AcquireCleaningSource() blocks P0's subtree as
    // well as P1.KV and P1.State (0/3 clean parents).
    {
        auto src = cache.coordinator.Store().Groups()[0].Index().AcquireCleaningSource(cache.host, keys[1]);
        REQUIRE(src);
        CHECK_FALSE(cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/1).meets_target);
    }
    CHECK(cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/3).meets_target);

    // Bulk Disk invalidation clears disk_common_by_parent and DiskHostPairs().
    cache.coordinator.Disk().InvalidateAll();
    CHECK_FALSE(cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/1).meets_target);
}

TEST_CASE("DiskTierTest.LruModeHasZeroGdsSideEffectsAndSwitchesCleanlyToGds") {
    DiskConfig limits = Limits();
    limits.max_host_blocks = 16;
    limits.max_write_host_blocks = 16;
    limits.max_blocks_per_operation = 16;
    DiskTierCache cache(FullAndState(), /*disk_parents=*/16, limits, /*host_parents=*/16);
    auto& coordinator = cache.coordinator;
    const BoundaryTree& tree = coordinator.Store().Boundaries();

    const auto expect_lru_isolated = [&] {
        CHECK_FALSE(coordinator.UsesGds());
        CHECK_FALSE(tree.GdsEnabled());
        CHECK_FALSE(tree.HasDiskGdsObserver());
        CHECK(tree.GdsCheckpoints() == nullptr);
        CHECK(tree.PrefixMutations() == nullptr);
        CHECK(tree.FirstDiskOrphan() == nullptr);
        CHECK(coordinator.Disk().GdsTrackedLeaves() == 0u);
        CHECK(coordinator.Disk().GdsHeapSize() == 0u);
        CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(coordinator).empty());
    };

    expect_lru_isolated();

    // Populate Device, Host, and Disk entries (including State checkpoints and Disk-only KV orphans)
    // under LRU: zero GDS subtree counters, zero Disk orphan list maintenance, zero GDS observer work.
    const auto p1 = Prompt(3, 800);
    const auto keys = cache.OnHostOnly(p1);
    REQUIRE(keys.size() == 4u);  // 3 Full KV + 1 State checkpoint
    CopyToDisk(cache, keys);
    expect_lru_isolated();

    // Evict State from Host and Disk to leave Disk KV orphans while staying in LRU.
    const CacheKey& state_key = keys.back();
    REQUIRE(coordinator.Disk().DropUnreadableEntry(state_key));
    REQUIRE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coordinator, state_key));
    expect_lru_isolated();

    // Clear all caches (leaving zero checkpoints so policy reconfiguration is valid),
    // seed Disk-only KV pages under LRU, and verify switching LRU -> GDS rebuilds
    // BoundaryTree GDS state (including Disk orphans) and binds DiskGdsObserver.
    REQUIRE(coordinator.ClearCache());
    expect_lru_isolated();

    const auto p_orphan = Prompt(2, 900);
    for (const auto& h : p_orphan.hashes) {
        CacheBlockRef kv = cache.disk.AcquireBlock(0);
        REQUIRE(kv);
        coordinator.Disk().CacheDiskBlock(kv, CacheKey{.group_id = 0, .content_hash = ContentHash{h}}, {});
    }
    expect_lru_isolated();

    coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Gds(PrefillCost{1.0, 0.0}, {0.01, 0.01}));
    CHECK(coordinator.UsesGds());
    CHECK(tree.GdsEnabled());
    CHECK(tree.HasDiskGdsObserver());
    CHECK(tree.GdsCheckpoints() != nullptr);
    CHECK(tree.PrefixMutations() != nullptr);
    CHECK(tree.FirstDiskOrphan() != nullptr);
    CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(coordinator).empty());

    // Publishing a Disk checkpoint under GDS tracks it in DiskCache's GDS index, and
    // re-running DiskCache::ConfigureEviction rebuilds the tracked leaf from BoundaryTree.
    const auto p2 = Prompt(2, 950);
    const auto keys2 = cache.OnHostOnly(p2);
    CopyToDisk(cache, keys2);
    CHECK(coordinator.Disk().GdsTrackedLeaves() == 1u);
    coordinator.Disk().ConfigureEviction();
    CHECK(coordinator.Disk().GdsTrackedLeaves() == 1u);
    CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(coordinator).empty());

    // Switching back to LRU clears GDS observer, tracked Disk leaves, and BoundaryTree GDS state.
    REQUIRE(coordinator.ClearCache());
    coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Lru());
    expect_lru_isolated();
}

TEST_CASE("DiskTierTest.LruRepairFallbackSkipsSingleOversizedEpochWithoutRereading") {
    // Regression test: under default LRU (no tie-order index),
    // when a single epoch-0 bucket has > 4 * 16,384 non-repairable entries
    // ahead of a repairable dirty ancestor at epoch > 0, the fallback scan
    // must skip the exhausted epoch 0 on tick 0 (matching origin/main's exact
    // rule) instead of re-reading epoch 0 across multiple backoff cycles.
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 32, .block_granularity = kGrain},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    DiskConfig limits = Limits();
    limits.min_clean_tokens = 2 * kGrain;
    limits.require_reuse_for_cleaning = true;
    limits.max_host_blocks = 256;
    limits.max_write_host_blocks = 256;
    limits.max_blocks_per_operation = 1;

    constexpr int kEpoch0Prompts = 330;  // 330 * 200 = 66,000 epoch-0 KV blocks
    constexpr int kPagesPerPrompt = 200;
    constexpr std::int32_t kHostParents = 2500;
    DiskTierCache cache(specs, /*disk_parents=*/64, limits, kHostParents);
    REQUIRE_FALSE(cache.coordinator.Store().UsesSlru());

    // Seed 66,000 non-repairable Host KV entries demoted to epoch 0.
    for (int i = 0; i < kEpoch0Prompts; ++i) {
        const auto keys = cache.OnHostOnly(Prompt(kPagesPerPrompt, 700000 + i));
        for (int p = 0; p < kPagesPerPrompt; ++p) {
            cache.coordinator.GroupPrefixIndex(0).Demote(cache.host, keys[static_cast<std::size_t>(p)], /*epoch=*/0,
                                                         /*write_back_holds=*/0);
        }
    }
    // Add one dirty repairable ancestor at epoch > 0 whose tip lives on Disk.
    const auto repair_chain = cache.OnHostOnly(Prompt(2, 790000));
    const CacheKey& repair_ancestor = repair_chain[0];
    const std::array<CacheKey, 2> tip_keys{repair_chain[1], repair_chain[2]};
    CopyToDisk(cache, tip_keys);
    cache.EvictFromHost(tip_keys);
    // Mark `repair_ancestor` reused so `require_reuse_for_cleaning` admits it.
    cache.coordinator.Host().TouchHostKeys(std::span{&repair_ancestor, 1});

    std::int32_t filler_seed = 780000;
    while (cache.host.NumEmptyLcmBlocks() > 0) {
        cache.OnHostOnly(Prompt(1, filler_seed++));
    }
    REQUIRE_FALSE(cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/8).meets_target);

    // Tick 0 scans 16,384 entries of epoch 0, skips epoch 0 (backoff 8 ticks),
    // and Tick 9 (the very next scan after backoff) immediately repairs the
    // epoch > 0 ancestor! Total ticks <= 15 (vs 124 ticks when re-reading epoch 0).
    int ticks_to_repair = -1;
    std::size_t active_scan_ticks = 0;
    for (int tick = 0; tick < 20; ++tick) {
        cache.disks.StartCleaning();
        if (cache.disks.LastRepairScanEntriesVisited() > 0u) {
            ++active_scan_ticks;
        }
        const auto writes = cache.disks.TakeCommands();
        if (!writes.empty()) {
            REQUIRE(writes.size() == 1u);
            cache.disks.Complete(cache::DiskDone{.op_id = writes[0].op_id, .success = true});
            if (cache.coordinator.Disk().ContainsDiskCachedBlock(repair_ancestor)) {
                ticks_to_repair = tick + 1;
                break;
            }
        }
    }
    CHECK(ticks_to_repair > 0);
    CHECK(ticks_to_repair <= 15);
    CHECK(active_scan_ticks <= 2u);
}

TEST_CASE("DiskTierTest.SlruCleaningDoesNotPingPongWithDiskLru") {
    // Regression test: when Disk holds a single-parent capacity smaller than
    // Host and Host runs SLRU (Probationary vs Protected) while Disk runs plain
    // LRU by epoch, cleaning must terminate instead of ping-ponging a
    // Probationary high-epoch block and a Protected low-epoch block indefinitely.
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = kGrain},
    };
    DiskConfig limits = Limits();
    limits.min_clean_tokens = kGrain;
    limits.require_reuse_for_cleaning = false;
    limits.max_host_blocks = 8;
    limits.max_write_host_blocks = 8;
    limits.max_blocks_per_operation = 2;
    limits.clean_reserve_host_blocks = 8;

    // Host has 3 parents (12 blocks); Disk has 1 parent (4 blocks).
    DiskTierCache cache(specs, /*disk_parents=*/1, limits, /*host_parents=*/3);
    cache.coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

    // Older prompt promoted to Protected (tier 1, low epoch).
    const auto prot_keys = cache.OnHostOnly(Prompt(4, 810000));
    cache.coordinator.Host().TouchHostKeys(prot_keys);
    // Newer prompts stay Probationary (tier 0, higher epochs).
    cache.OnHostOnly(Prompt(4, 810001));
    cache.OnHostOnly(Prompt(4, 810002));
    REQUIRE(cache.host.NumEmptyLcmBlocks() == 0);

    // Run cleaning ticks: after Disk fills with the highest-urgency Host SLRU
    // entries, cleaning must stop issuing new writes (no infinite ping-pong).
    std::size_t write_ops = 0;
    std::size_t consecutive_idle = 0;
    for (int tick = 0; tick < 64; ++tick) {
        cache.disks.StartCleaning();
        const auto writes = cache.disks.TakeCommands();
        if (writes.empty()) {
            ++consecutive_idle;
            if (consecutive_idle >= 10u) {
                break;
            }
            continue;
        }
        consecutive_idle = 0;
        write_ops += writes.size();
        for (const auto& op : writes) {
            cache.disks.Complete(cache::DiskDone{.op_id = op.op_id, .success = true});
        }
    }
    CHECK(write_ops > 0u);
    CHECK(write_ops <= 8u);
    CHECK(consecutive_idle >= 10u);
}

TEST_CASE("DiskTierTest.LruRepairFallbackResumesWithinOversizedNonzeroEpoch") {
    // Regression test: under default LRU, when 65,601 Host KV blocks share a
    // single nonzero epoch and the first 65,600 clean blocks span >4 scan
    // budgets (16,384 steps each) ahead of a dirty root page needed by a
    // Disk-only checkpoint, the scan must stream and seek in O(log N) within
    // that nonzero epoch without reloading earlier entries on each tick.
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 32, .block_granularity = kGrain},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    DiskConfig limits = Limits();
    limits.min_clean_tokens = 2 * kGrain;
    limits.require_reuse_for_cleaning = false;
    limits.max_host_blocks = 256;
    limits.max_write_host_blocks = 256;
    limits.max_blocks_per_operation = 1;

    constexpr int kPagesPerPrompt = 205;
    constexpr int kNumPrompts = 320;  // 320 * 205 = 65,600 clean blocks (> 4 * 16,384) ahead of repair_root
    constexpr std::int32_t kHostParents = 2500;
    constexpr std::int32_t kDiskParents = 2500;
    // Set the clean reserve above the clean parents so StartCleaning always
    // runs the repair fallback even while the clean blocks sit on Disk.
    limits.clean_reserve_host_blocks = kHostParents * 32;
    DiskTierCache cache(specs, kDiskParents, limits, kHostParents);
    REQUIRE_FALSE(cache.coordinator.Store().UsesSlru());

    // Seed 65,600 clean Host+Disk KV blocks FIRST so they occupy lower
    // `lcm_block_id` locations and sort strictly ahead of `repair_root` in
    // `available_order` within the shared nonzero epoch.
    std::vector<CacheKey> shared_epoch_keys;
    shared_epoch_keys.reserve(static_cast<std::size_t>(kNumPrompts) * static_cast<std::size_t>(kPagesPerPrompt) + 4u);
    for (int i = 0; i < kNumPrompts; ++i) {
        const auto keys = cache.OnHostOnly(Prompt(kPagesPerPrompt, 821000 + i));
        CopyToDisk(cache, keys);
        for (const CacheKey& key : keys) {
            if (key.group_id == 0) {
                shared_epoch_keys.push_back(key);
            }
        }
    }
    // Build one 2-page hybrid chain AFTER the 65,600 blocks so its dirty root
    // page 0 sits at the very end of the shared nonzero epoch while its tip
    // (KV page 1 + State checkpoint) is Disk-only.
    const auto repair_chain = cache.OnHostOnly(Prompt(2, 820000));
    const CacheKey& repair_root = repair_chain[0];
    const std::array<CacheKey, 2> tip_keys{repair_chain[1], repair_chain[2]};
    CopyToDisk(cache, tip_keys);
    cache.EvictFromHost(tip_keys);
    shared_epoch_keys.push_back(repair_root);
    REQUIRE(shared_epoch_keys.size() > 65536u);

    // Touch all 65,601 Host KV blocks in one shared nonzero epoch.
    cache.coordinator.Host().TouchHostKeys(shared_epoch_keys);
    std::int32_t filler_seed = 830000;
    while (cache.host.NumEmptyLcmBlocks() > 0) {
        cache.OnHostOnly(Prompt(1, filler_seed++));
    }
    REQUIRE_FALSE(cache.coordinator.Host().CleanReserveStatus(/*target_parents=*/kHostParents).meets_target);

    int repair_tick = -1;
    std::size_t active_scan_ticks = 0;
    std::size_t total_entries_visited = 0;
    for (int tick = 0; tick < 200; ++tick) {
        cache.disks.StartCleaning();
        const std::size_t visited = cache.disks.LastRepairScanEntriesVisited();
        if (visited > 0u) {
            ++active_scan_ticks;
            total_entries_visited += visited;
        }
        const auto writes = cache.disks.TakeCommands();
        for (const auto& op : writes) {
            cache.disks.Complete(cache::DiskDone{.op_id = op.op_id, .success = true});
        }
        if (cache.coordinator.Disk().ContainsDiskCachedBlock(repair_root)) {
            repair_tick = tick;
            break;
        }
    }
    // Must span 5 scan budgets to reach the 65,601st entry and visit each
    // entry at most once across all ticks (linear O(N), not 5 * 65,601).
    CHECK(repair_tick > 0);
    CHECK(active_scan_ticks == 5u);
    CHECK(total_entries_visited <= shared_epoch_keys.size() + 64u);
}

TEST_CASE("DiskTierTest.LruRepairResumeAcrossMultiGroupOversizedAndShrinkingEpoch") {
    // Regression test: in a multi-group non-SLRU repair scan where both group 0
    // and group 1 start above kRepairIndexOrderThreshold (16,384) at epoch E,
    // tick 1 switches higher groups to StreamMode::kIndexOrder lazily (never
    // eagerly loading 16,384 entries of group 1 on every tick), and resuming
    // via SeekAfterCandidate keeps group 1 in kIndexOrder even if group 1
    // shrinks to <= 16,384 before tick 2, visiting every remaining entry in
    // both groups at epoch E exactly once before reverting to Before() order at
    // epoch E + 1.
    constexpr std::size_t kInitialPerGroup = 16600;
    constexpr std::size_t kEvictFromGroup1 = 600;  // drops group 1 to 16,000 <= 16,384
    constexpr std::size_t kLaterEpochPerGroup = 8;
    constexpr std::size_t kTickBudget = 512;
    constexpr std::uint64_t kSharedEpoch = 42;
    constexpr std::uint64_t kLaterEpoch = 43;

    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = kGrain},
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = kGrain},
    };
    const std::int32_t kHostParents = static_cast<std::int32_t>((kInitialPerGroup + kLaterEpochPerGroup) / 2 + 32);
    DiskConfig limits = Limits();
    limits.min_clean_tokens = kGrain;
    limits.require_reuse_for_cleaning = false;
    DiskTierCache cache(specs, /*disk_parents=*/64, limits, kHostParents);

    struct EntryInfo {
        std::uint32_t group_id;
        CacheBlockLocation location;
        bool operator==(const EntryInfo&) const = default;
    };
    struct EntryInfoHash {
        std::size_t operator()(const EntryInfo& e) const noexcept {
            const std::size_t a = std::hash<std::uint32_t>{}(e.group_id);
            const std::size_t b = std::hash<std::int32_t>{}(e.location.lcm_block_id);
            const std::size_t c = std::hash<std::int32_t>{}(e.location.slot_index);
            return a ^ (b * 0x9e3779b97f4a7c15ULL + (c << 6) + (c >> 2));
        }
    };

    std::unordered_set<EntryInfo, EntryInfoHash> expected_shared;
    std::unordered_set<EntryInfo, EntryInfoHash> expected_later;
    std::vector<CacheBlockLocation> g1_evict_locations;
    g1_evict_locations.reserve(kEvictFromGroup1);

    auto& g0_index = cache.coordinator.GroupPrefixIndex(0);
    auto& g1_index = cache.coordinator.GroupPrefixIndex(1);
    const auto seed_entries = [&](std::uint32_t group_id, PrefixCacheIndex& index, std::size_t count,
                                  std::uint64_t epoch, std::uint64_t salt, bool record_evict) {
        for (std::size_t i = 0; i < count; ++i) {
            CacheBlockRef block = cache.coordinator.Host().AcquireHostBlock(group_id, 0);
            REQUIRE(block);
            const CacheBlockLocation loc = block->Location();
            const std::array<std::int32_t, 4> toks{static_cast<std::int32_t>(salt + i),
                                                   static_cast<std::int32_t>(group_id + 1),
                                                   static_cast<std::int32_t>(epoch), 7};
            const CacheKey key{.group_id = group_id, .content_hash = HashPrefixPage(toks, ContentHash{})};
            index.Register(cache.host, block, key, epoch, /*logical_block_index=*/static_cast<std::int32_t>(i % 16),
                           CacheBoundaryKind::kEndpoint, /*newly_cached=*/nullptr, SessionCacheOwner{});
            if (epoch == kSharedEpoch) {
                expected_shared.insert(EntryInfo{.group_id = group_id, .location = loc});
                if (record_evict && g1_evict_locations.size() < kEvictFromGroup1) {
                    g1_evict_locations.push_back(loc);
                }
            } else {
                expected_later.insert(EntryInfo{.group_id = group_id, .location = loc});
            }
        }
    };
    seed_entries(0, g0_index, kInitialPerGroup, kSharedEpoch, 9000000, /*record_evict=*/false);
    seed_entries(1, g1_index, kInitialPerGroup, kSharedEpoch, 9100000, /*record_evict=*/true);
    seed_entries(0, g0_index, kLaterEpochPerGroup, kLaterEpoch, 9200000, /*record_evict=*/false);
    seed_entries(1, g1_index, kLaterEpochPerGroup, kLaterEpoch, 9300000, /*record_evict=*/false);

    std::pmr::monotonic_buffer_resource scratch;
    const CacheEvictionCandidates::LocationSet empty_locations{&scratch};
    const auto never_selected = [](CacheBlockLocation) { return false; };

    std::unordered_set<EntryInfo, EntryInfoHash> seen_shared;
    std::unordered_set<EntryInfo, EntryInfoHash> seen_later;
    bool shrunk_group1 = false;
    std::size_t tick = 0;
    std::optional<CacheEvictionCandidates::Candidate> resume_after;
    std::optional<std::uint32_t> resume_index_order_start;
    while (true) {
        CacheEvictionCandidates candidates =
            CacheEvictionCandidates::ForRepairScan(cache.coordinator.Store().Groups(), cache.host);
        if (resume_after) {
            candidates.SeekAfterCandidate(*resume_after, resume_index_order_start);
        }
        std::size_t yielded = 0;
        std::optional<CacheEvictionCandidates::Candidate> last;
        while (yielded < kTickBudget) {
            const auto cand = candidates.Next({}, empty_locations, empty_locations, never_selected);
            if (!cand) {
                break;
            }
            const EntryInfo info{.group_id = cand->group_id, .location = cand->location};
            if (cand->last_access_epoch == kSharedEpoch) {
                REQUIRE(seen_shared.insert(info).second);
            } else {
                REQUIRE(cand->last_access_epoch == kLaterEpoch);
                // After epoch E finishes, epoch E + 1 reverts to normal Before()
                // order (never INT64_MAX sentinel).
                CHECK(cand->position_rank != std::numeric_limits<std::int64_t>::max());
                REQUIRE(seen_later.insert(info).second);
            }
            last = cand;
            ++yielded;
        }
        const std::size_t scanned = candidates.ScannedCandidates();
        if (tick == 0) {
            // Tick 0 reads the 16,384 cap from group 0 plus at most 1 lazy peek
            // from group 1 (never 16,384 eager entries from group 1!).
            CHECK(scanned <= 16384u + 16u);
            REQUIRE(last.has_value());
            REQUIRE(last->group_id == 0u);
            REQUIRE(last->position_rank == std::numeric_limits<std::int64_t>::max());
            // Shrink group 1 at epoch E below 16,384 before tick 1!
            for (const CacheBlockLocation& loc : g1_evict_locations) {
                REQUIRE(g1_index.Evict(cache.host, loc));
                expected_shared.erase(EntryInfo{.group_id = 1u, .location = loc});
            }
            shrunk_group1 = true;
        } else {
            // Subsequent resumed ticks stream lazily in O(budget), never
            // reloading 16,384 entries from group 1.
            CHECK(scanned <= kTickBudget + kLaterEpochPerGroup * 2u + 8u);
        }
        ++tick;
        if (yielded < kTickBudget) {
            break;
        }
        resume_after = last;
        resume_index_order_start = last ? candidates.IndexOrderStartGroupForRank(last->Rank()) : std::nullopt;
        REQUIRE(tick < 200u);
    }
    CHECK(shrunk_group1);
    CHECK(seen_shared == expected_shared);
    CHECK(seen_later == expected_later);

    // Case 2 (stale kIndexOrder across consecutive oversized epochs):
    // Group 0 has entries in oversized epoch E1 AND oversized epoch E2;
    // Group 1 has NO entries in E1 and 32 entries in E2 (<= cap). Resuming at
    // E1 sets Group 1 to kIndexOrder(E1). When Group 0 finishes E1 and hits
    // oversized E2 in the same traversal, loadOversizedRepairRank must update
    // Group 1's stale kIndexOrder(E1) to kIndexOrder(E2) so Group 1 does NOT
    // reset to kDefault and jump ahead of Group 0 (which would cause duplicates
    // on a subsequent resume).
    {
        constexpr std::size_t kE1Tail = 16500;
        constexpr std::size_t kE2Group0 = 16500;
        constexpr std::size_t kE2Group1 = 32;
        constexpr std::uint64_t kE1 = 50;
        constexpr std::uint64_t kE2 = 51;
        const std::int32_t kParents2 = static_cast<std::int32_t>((kE1Tail + kE2Group0 + kE2Group1) / 4 + 64);
        DiskTierCache cache2(specs, /*disk_parents=*/64, limits, kParents2);
        auto& g0 = cache2.coordinator.GroupPrefixIndex(0);
        auto& g1 = cache2.coordinator.GroupPrefixIndex(1);

        std::unordered_set<EntryInfo, EntryInfoHash> expected_e1;
        std::unordered_set<EntryInfo, EntryInfoHash> expected_e2;
        const auto add_entries = [&](std::uint32_t gid, PrefixCacheIndex& idx, std::size_t count, std::uint64_t epoch,
                                     std::uint64_t salt, std::unordered_set<EntryInfo, EntryInfoHash>& dst) {
            for (std::size_t i = 0; i < count; ++i) {
                CacheBlockRef blk = cache2.coordinator.Host().AcquireHostBlock(gid, 0);
                REQUIRE(blk);
                const CacheBlockLocation loc = blk->Location();
                const std::array<std::int32_t, 4> toks{static_cast<std::int32_t>(salt + i),
                                                       static_cast<std::int32_t>(gid + 10),
                                                       static_cast<std::int32_t>(epoch), 11};
                const CacheKey key{.group_id = gid, .content_hash = HashPrefixPage(toks, ContentHash{})};
                idx.Register(cache2.host, blk, key, epoch, /*logical_block_index=*/static_cast<std::int32_t>(i % 16),
                             CacheBoundaryKind::kEndpoint, /*newly_cached=*/nullptr, SessionCacheOwner{});
                dst.insert(EntryInfo{.group_id = gid, .location = loc});
            }
        };
        add_entries(0, g0, kE1Tail, kE1, 9400000, expected_e1);
        add_entries(0, g0, kE2Group0, kE2, 9500000, expected_e2);
        add_entries(1, g1, kE2Group1, kE2, 9600000, expected_e2);

        std::unordered_set<EntryInfo, EntryInfoHash> seen_e1;
        std::unordered_set<EntryInfo, EntryInfoHash> seen_e2;
        std::optional<CacheEvictionCandidates::Candidate> cursor_cand;
        std::optional<std::uint32_t> cursor_split;
        // Tick 0 consumes 16,384 of E1 (leaving 116 entries of E1 in group 0).
        // Tick 1 resumes in E1 (setting group 1 to kIndexOrder(E1)), drains the
        // remaining 116 entries of E1, and crosses into oversized E2 in the
        // SAME tick!
        for (std::size_t t = 0; t < 16; ++t) {
            CacheEvictionCandidates cands =
                CacheEvictionCandidates::ForRepairScan(cache2.coordinator.Store().Groups(), cache2.host);
            if (cursor_cand) {
                cands.SeekAfterCandidate(*cursor_cand, cursor_split);
            }
            std::size_t yielded = 0;
            std::optional<CacheEvictionCandidates::Candidate> last;
            while (yielded < 16384u) {
                const auto cand = cands.Next({}, empty_locations, empty_locations, never_selected);
                if (!cand) break;
                const EntryInfo info{.group_id = cand->group_id, .location = cand->location};
                if (cand->last_access_epoch == kE1) {
                    REQUIRE(seen_e1.insert(info).second);
                } else {
                    REQUIRE(cand->last_access_epoch == kE2);
                    // On Tick 1, group 1 must NOT jump ahead of group 0 at E2.
                    if (t == 1u) {
                        CHECK(cand->group_id == 0u);
                    }
                    REQUIRE(seen_e2.insert(info).second);
                }
                last = cand;
                ++yielded;
            }
            if (yielded < 16384u) break;
            cursor_cand = last;
            cursor_split = last ? cands.IndexOrderStartGroupForRank(last->Rank()) : std::nullopt;
        }
        CHECK(seen_e1 == expected_e1);
        CHECK(seen_e2 == expected_e2);
    }

    // Case 3 (tick ends on normal candidate while a higher group switched to
    // kIndexOrder and then shrunk below the threshold before resumption):
    // Group 0 has 16,384 normal entries ending at logical_block_index 0;
    // Group 1 has 16,385 entries (triggering kIndexOrder for groups 1 and 2);
    // Group 2 has 1 entry at logical_block_index 1 (normal position_rank -1 < 0).
    // Tick 0 consumes Group 0 and ends on a normal candidate with
    // index_order_start_group == 1. Evicting 1 entry from Group 1 drops it to
    // 16,384. Tick 1 must restore kIndexOrder for groups >= 1 so Group 2's
    // entry is NOT dropped by filterResumedCandidates!
    {
        constexpr std::size_t kG0Count = 16384;
        constexpr std::size_t kG1Count = 16385;
        constexpr std::uint64_t kEpoch = 77;
        const std::vector<CacheGroupSpec> three_specs{
            {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = kGrain},
            {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = kGrain},
            {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = kGrain},
        };
        const std::int32_t kParents3 = static_cast<std::int32_t>((kG0Count + kG1Count + 16) / 4 + 64);
        DiskTierCache cache3(three_specs, /*disk_parents=*/64, limits, kParents3);
        auto& g0 = cache3.coordinator.GroupPrefixIndex(0);
        auto& g1 = cache3.coordinator.GroupPrefixIndex(1);
        auto& g2 = cache3.coordinator.GroupPrefixIndex(2);

        std::unordered_set<EntryInfo, EntryInfoHash> expected;
        CacheBlockLocation g1_evict_loc{};
        for (std::size_t i = 0; i < kG0Count; ++i) {
            CacheBlockRef blk = cache3.coordinator.Host().AcquireHostBlock(0, 0);
            REQUIRE(blk);
            const CacheBlockLocation loc = blk->Location();
            const std::array<std::int32_t, 4> toks{static_cast<std::int32_t>(9700000 + i), 1, 77, 1};
            const CacheKey key{.group_id = 0, .content_hash = HashPrefixPage(toks, ContentHash{})};
            // Position 0 is last in closed-prefix Before() order (-pos).
            const std::int32_t pos = (i + 1u == kG0Count) ? 0 : 2;
            g0.Register(cache3.host, blk, key, kEpoch, pos, CacheBoundaryKind::kEndpoint, /*newly_cached=*/nullptr,
                        SessionCacheOwner{});
            expected.insert(EntryInfo{.group_id = 0, .location = loc});
        }
        for (std::size_t i = 0; i < kG1Count; ++i) {
            CacheBlockRef blk = cache3.coordinator.Host().AcquireHostBlock(1, 0);
            REQUIRE(blk);
            const CacheBlockLocation loc = blk->Location();
            const std::array<std::int32_t, 4> toks{static_cast<std::int32_t>(9800000 + i), 2, 77, 1};
            const CacheKey key{.group_id = 1, .content_hash = HashPrefixPage(toks, ContentHash{})};
            g1.Register(cache3.host, blk, key, kEpoch, /*logical_block_index=*/0, CacheBoundaryKind::kEndpoint,
                        /*newly_cached=*/nullptr, SessionCacheOwner{});
            expected.insert(EntryInfo{.group_id = 1, .location = loc});
            if (i == 0u) {
                g1_evict_loc = loc;
            }
        }
        // Group 2: single block at logical_block_index = 1 (normal position_rank = -1 < 0).
        CacheBlockLocation g2_loc{};
        {
            CacheBlockRef blk = cache3.coordinator.Host().AcquireHostBlock(2, 0);
            REQUIRE(blk);
            g2_loc = blk->Location();
            const std::array<std::int32_t, 4> toks{9900000, 3, 77, 1};
            const CacheKey key{.group_id = 2, .content_hash = HashPrefixPage(toks, ContentHash{})};
            g2.Register(cache3.host, blk, key, kEpoch, /*logical_block_index=*/1, CacheBoundaryKind::kEndpoint,
                        /*newly_cached=*/nullptr, SessionCacheOwner{});
            expected.insert(EntryInfo{.group_id = 2, .location = g2_loc});
        }

        std::unordered_set<EntryInfo, EntryInfoHash> seen;
        std::optional<CacheEvictionCandidates::Candidate> cursor_cand;
        std::optional<std::uint32_t> cursor_split;
        for (std::size_t t = 0; t < 16; ++t) {
            CacheEvictionCandidates cands =
                CacheEvictionCandidates::ForRepairScan(cache3.coordinator.Store().Groups(), cache3.host);
            if (cursor_cand) {
                cands.SeekAfterCandidate(*cursor_cand, cursor_split);
            }
            std::size_t yielded = 0;
            std::optional<CacheEvictionCandidates::Candidate> last;
            while (yielded < 16384u) {
                const auto cand = cands.Next({}, empty_locations, empty_locations, never_selected);
                if (!cand) break;
                REQUIRE(seen.insert(EntryInfo{.group_id = cand->group_id, .location = cand->location}).second);
                last = cand;
                ++yielded;
            }
            if (t == 0u) {
                // Tick 0 consumed all 16,384 normal entries of Group 0 ending at
                // position_rank == 0 while Group 1 triggered kIndexOrder split at 1.
                REQUIRE(last.has_value());
                CHECK(last->group_id == 0u);
                CHECK(last->position_rank == 0);
                CHECK(cands.IndexOrderStartGroupForRank(last->Rank()) == std::optional<std::uint32_t>{1u});
                CHECK_FALSE(seen.contains(EntryInfo{.group_id = 2, .location = g2_loc}));
                // Shrink Group 1 below the threshold (16,384 <= 16,384) before Tick 1.
                REQUIRE(g1.Evict(cache3.host, g1_evict_loc));
                expected.erase(EntryInfo{.group_id = 1, .location = g1_evict_loc});
            }
            if (yielded < 16384u) break;
            cursor_cand = last;
            cursor_split = last ? cands.IndexOrderStartGroupForRank(last->Rank()) : std::nullopt;
        }
        CHECK(seen.contains(EntryInfo{.group_id = 2, .location = g2_loc}));
        CHECK(seen == expected);
    }
}

TEST_CASE("DiskTierTest.SlruCleaningAvoidsEvictingMultiStateCheckpointWithMoreUrgentSibling") {
    // Regression test: under Host SLRU with multiple State groups, outside the
    // counted clean reserve, a Disk checkpoint whose State group 1 is Protected
    // on Host and State group 2 is an older Probationary sibling (both unpinned
    // on Disk) must NOT be evicted when cleaning a branch ranked between them
    // (because EvictDiskCachedBlock co-evicts both State siblings).
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = kGrain},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    DiskConfig limits = Limits();
    limits.min_clean_tokens = kGrain;
    limits.require_reuse_for_cleaning = false;
    limits.max_host_blocks = 16;
    limits.max_write_host_blocks = 16;
    limits.max_blocks_per_operation = 8;

    // Disk has 3 parents: 1 for KV, 2 for the two State groups (exactly holds
    // one 1-page multi-State checkpoint, forcing eviction for any second one).
    DiskTierCache cache(specs, /*disk_parents=*/3, limits, /*host_parents=*/16);
    cache.coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Slru());

    // Prompt A: 1-page checkpoint (KV + State1 + State2), cached on Host + Disk.
    const auto keys_a = cache.OnHostOnly(Prompt(1, 840000));
    REQUIRE(keys_a.size() == 3u);
    const CacheKey& a_kv = keys_a[0];
    const CacheKey& a_s1 = keys_a[1];
    const CacheKey& a_s2 = keys_a[2];
    CopyToDisk(cache, keys_a);
    REQUIRE(cache.coordinator.Disk().ContainsDiskCachedBlock(a_s1));
    REQUIRE(cache.coordinator.Disk().ContainsDiskCachedBlock(a_s2));

    // Promote ONLY State1 (and KV) of A to Protected; leave State2 of A
    // Probationary at its older epoch.
    const std::array<CacheKey, 2> promote_a{a_kv, a_s1};
    cache.coordinator.Host().TouchHostKeys(promote_a);

    // Prompt B: newer Probationary checkpoint ranked BETWEEN A's Probationary
    // State2 (tier 0, older epoch) and A's Protected State1 (tier 1). Place
    // B's KV block on Disk already (sharing Disk parent 0 with A's KV) so
    // cleaning B's two State blocks MUST evict A's Disk State checkpoint
    // (parents 1 and 2). Because A's State1 has group_id 1 < 2, Disk LRU tries
    // the Protected State1 sibling first.
    const auto keys_b = cache.OnHostOnly(Prompt(1, 840001));
    REQUIRE(keys_b.size() == 3u);
    CopyToDisk(cache, std::span{&keys_b[0], 1});

    PlannedCleaningBranch branch_b{};
    branch_b.tip_hash = keys_b[0].content_hash;
    branch_b.tip_boundary_tokens = kGrain;
    branch_b.disk_deps.push_back({.boundary_tokens = kGrain, .key = keys_b[0]});
    branch_b.rows.push_back({.boundary_tokens = kGrain, .key = keys_b[1]});
    branch_b.rows.push_back({.boundary_tokens = kGrain, .key = keys_b[2]});

    const std::unordered_set<CacheKey, CacheKeyHash> empty_in_flight;
    const std::unordered_set<std::int32_t> empty_clean_reserve;

    // Exercise CleaningTicketBuilder directly with an empty counted clean
    // reserve so ONLY the SLRU sibling urgency check protects A's checkpoint:
    // Disk must evict A's State to place B, and must decline because A's
    // unpinned Disk sibling State2 is more urgent on Host than B.
    {
        CleaningTicketBuilder builder{cache.coordinator, CleaningGates{}, /*credits=*/8, empty_in_flight,
                                      empty_clean_reserve};
        const CleaningFeedStatus status = builder.FeedBranch(branch_b);
        CHECK_FALSE(status.placed);
        const auto result = builder.Finish();
        CHECK_FALSE(result.ticket.has_value());
    }
    CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(a_s1));
    CHECK(cache.coordinator.Disk().ContainsDiskCachedBlock(a_s2));

    // Control case: once A's State2 sibling is also promoted to Protected
    // (making both siblings less urgent than Probationary B), feeding the
    // exact same branch succeeds and evicts both of A's Disk State siblings.
    cache.coordinator.Host().TouchHostKeys(std::span{&a_s2, 1});
    {
        CleaningTicketBuilder builder{cache.coordinator, CleaningGates{}, /*credits=*/8, empty_in_flight,
                                      empty_clean_reserve};
        const CleaningFeedStatus status = builder.FeedBranch(branch_b);
        CHECK(status.placed);
        const auto result = builder.Finish();
        REQUIRE(result.ticket.has_value());
        CHECK(result.ticket->keys.size() == 2u);
    }
    CHECK_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(a_s1));
    CHECK_FALSE(cache.coordinator.Disk().ContainsDiskCachedBlock(a_s2));
}

}  // namespace
}  // namespace tokenspeed::test
