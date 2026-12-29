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
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include "cache/coordinator/gds_rank_worker.h"
#include "cache/core/block_pool.h"
#include "cache/core/cache_types.h"
#include "cache/prefix/prefix_hasher.h"
#include "prefix_hash_text.h"
#include "cache/tier/transfer.h"
#include "cache/tier/transfer_manager.h"
#include "cache/tier/storage_manager.h"
#include "cache_test_access.h"
#include "integration_test_helper.h"
#include "scheduler/scheduler.h"
#include "scheduler/types.h"

namespace tokenspeed::test {

namespace {
PromptPrefix StoragePrompt(std::span<const std::string> hashes, std::int32_t grain) {
    return {.prefix_hashes = hashes, .tokens = {}, .max_tokens = static_cast<std::int32_t>(hashes.size()) * grain};
}
}  // namespace

static_assert(std::is_aggregate_v<WriteBackOperation>);
static_assert(std::is_aggregate_v<LoadBackOperation>);

TEST(CacheOperationTest, WriteBackFlattensOpsInOrderWithPerOpGuard) {
    WriteBackOperation op;
    op.op_id = 7;
    op.transfers = {CacheTransfer{0, 1, 11}, CacheTransfer{0, 2, 22}};
    WriteBackOperation pinned;
    pinned.op_id = 8;
    pinned.transfers = {CacheTransfer{0, 3, 33}};
    pinned.source_pinned = true;

    WriteBackBatch batch({op, pinned});

    ASSERT_EQ(batch.op_ids, std::vector<std::uint32_t>({7, 8}));
    EXPECT_EQ(batch.group_ids[0], std::vector<std::uint32_t>({0, 0}));
    EXPECT_EQ(batch.src_pages[0], std::vector<std::int32_t>({1, 2}));
    EXPECT_EQ(batch.dst_pages[0], std::vector<std::int32_t>({11, 22}));
    EXPECT_EQ(batch.src_pages[1], std::vector<std::int32_t>({3}));
    EXPECT_EQ(batch.dst_pages[1], std::vector<std::int32_t>({33}));
    EXPECT_EQ(batch.source_pinned, std::vector<bool>({false, true}))
        << "the guard travels per op; an unset op reads as stream-ordered";
}

TEST(CacheOperationTest, RepeatedTransferWithinOnePlanIsASchedulerBug) {
    // A store skips keys already in flight and a load targets freshly acquired
    // pages, so the same (group, source, destination) cannot legitimately
    // appear twice in one plan -- neither within an op nor across ops. The
    // wire type refuses it instead of silently dropping the repeat, which
    // would hand the runtime an op it can never acknowledge.
    WriteBackOperation within;
    within.op_id = 7;
    within.transfers = {CacheTransfer{0, 1, 11}, CacheTransfer{0, 1, 11}};
    EXPECT_THROW(WriteBackBatch{{within}}, std::runtime_error);

    WriteBackOperation first;
    first.op_id = 7;
    first.transfers = {CacheTransfer{0, 2, 22}};
    WriteBackOperation second;
    second.op_id = 8;
    second.transfers = {CacheTransfer{0, 2, 22}};
    EXPECT_THROW(WriteBackBatch({first, second}), std::runtime_error);

    LoadBackOperation load;
    load.op_id = 9;
    load.transfers = {CacheTransfer{0, 10, 20}, CacheTransfer{0, 10, 20}};
    EXPECT_THROW(LoadBackBatch{{load}}, std::runtime_error);
}

TEST(CacheOperationTest, PackedPageStridesSpreadAcrossTransferIndexSlots) {
    // At half capacity a well-distributed hash reaches about 400 distinct
    // starting slots. Fixed low bits collapse these rows into 64 or fewer.
    for (const std::int32_t stride : {64, 128, 256}) {
        std::array<bool, 1024> used{};
        for (std::int32_t i = 1; i <= 512; ++i) {
            const CacheTransfer row{.group_id = 1, .source_page = i * stride, .destination_page = (i + 1) * stride};
            used[CacheTransferHash{}(row) & (used.size() - 1)] = true;
        }
        EXPECT_GT(std::ranges::count(used, true), 256) << "stride " << stride;
    }
}

TEST(CacheOperationTest, TransferHashesSurviveMovingColumnsAndDuplicateChecksAcrossOps) {
    const std::string hash(64, 'b');
    WriteBackOperation store{.op_id = 7, .transfers = {{1, 2, 3, hash, 4}}};
    WriteBackOperation other{.op_id = 8, .transfers = {{1, 4, 5, hash, 5}}};
    std::vector<WriteBackOperation> stores{store, other};
    WriteBackBatch batch{std::move(stores)};
    EXPECT_EQ(batch.content_hashes.at(0).at(0), hash);
    EXPECT_EQ(batch.content_hashes.at(1).at(0), hash);
    EXPECT_EQ(batch.page_offsets.at(1).at(0), 5);
    EXPECT_THROW(WriteBackBatch({store, other, store}), std::runtime_error);

    LoadBackOperation load{.op_id = 9, .transfers = store.transfers, .request_id = "request"};
    LoadBackOperation next{.op_id = 10, .transfers = other.transfers, .request_id = "next"};
    LoadBackBatch loads({load, next});
    EXPECT_EQ(loads.request_ids.at(1), "next");
    EXPECT_EQ(loads.content_hashes, batch.content_hashes);
    EXPECT_EQ(loads.page_offsets, batch.page_offsets);
    EXPECT_THROW(LoadBackBatch({load, next, load}), std::runtime_error);
}

TEST(CacheOperationTest, OpWithoutTransfersIsASchedulerBug) {
    WriteBackOperation store;
    store.op_id = 7;
    EXPECT_THROW(WriteBackBatch{{store}}, std::runtime_error);

    LoadBackOperation load;
    load.op_id = 9;
    EXPECT_THROW(LoadBackBatch{{load}}, std::runtime_error);
}

TEST(CacheOperationTest, SnapshotStoreMayCarryNoPageRowsButNeverADuplicate) {
    // The tail leg always rides the plan for its slot-state blob, so an op
    // with no page row is legal; a repeated (group, source, destination) is a
    // scheduler bug, within and across ops.
    SnapshotStoreOperation blob_only{.op_id = 3, .request_id = "r", .request_pool_index = 2, .snapshot_slot = 1};
    SnapshotStoreOperation pages{.op_id = 4,
                                 .request_id = "s",
                                 .request_pool_index = 3,
                                 .snapshot_slot = 2,
                                 .transfers = {CacheTransfer{0, 5, 7}, CacheTransfer{1, 5, 7}}};
    SnapshotStoreBatch batch({blob_only, pages});
    ASSERT_EQ(batch.op_ids, std::vector<std::uint32_t>({3, 4}));
    EXPECT_EQ(batch.request_ids, std::vector<std::string>({"r", "s"}));
    EXPECT_EQ(batch.request_pool_indices, std::vector<std::int32_t>({2, 3}));
    EXPECT_EQ(batch.snapshot_slots, std::vector<std::int32_t>({1, 2}));
    EXPECT_TRUE(batch.src_pages[0].empty());
    EXPECT_EQ(batch.group_ids[1], std::vector<std::uint32_t>({0, 1}));
    EXPECT_EQ(batch.src_pages[1], std::vector<std::int32_t>({5, 5}));
    EXPECT_EQ(batch.dst_pages[1], std::vector<std::int32_t>({7, 7}));

    SnapshotStoreOperation repeated = pages;
    repeated.op_id = 5;
    EXPECT_THROW(SnapshotStoreBatch({pages, repeated}), std::runtime_error);
    SnapshotStoreOperation unslotted = blob_only;
    unslotted.snapshot_slot = -1;
    EXPECT_THROW(SnapshotStoreBatch({unslotted}), std::runtime_error);
}

TEST(CacheOperationTest, SnapshotRestoreRowsNameTheirSourceTierAndCarryL2Keys) {
    SnapshotRestoreOperation op{
        .op_id = 9,
        .request_id = "r",
        .request_pool_index = 4,
        .snapshot_slot = 1,
        .transfers =
            {CacheTransfer{
                 .group_id = 0, .source_page = 10, .destination_page = 20, .content_hash = "h0", .page_offset = 3},
             CacheTransfer{.group_id = 0, .source_page = 11, .destination_page = 21}},
        .source_tier = {HostTier::kL2, HostTier::kSnapshotPool},
    };
    SnapshotRestoreOperation blob_only{.op_id = 10, .request_id = "s", .request_pool_index = 5, .snapshot_slot = 2};
    SnapshotRestoreBatch batch({op, blob_only});
    ASSERT_EQ(batch.op_ids, std::vector<std::uint32_t>({9, 10}));
    EXPECT_EQ(batch.request_pool_indices, std::vector<std::int32_t>({4, 5}));
    EXPECT_EQ(batch.src_pages[0], std::vector<std::int32_t>({10, 11}));
    EXPECT_EQ(batch.dst_pages[0], std::vector<std::int32_t>({20, 21}));
    EXPECT_EQ(batch.content_hashes[0], std::vector<std::string>({"h0", ""}));
    EXPECT_EQ(batch.page_offsets[0], std::vector<std::int32_t>({3, 0}));
    EXPECT_EQ(batch.source_tiers[0], std::vector<std::uint8_t>({0, 1}));
    EXPECT_TRUE(batch.src_pages.at(1).empty());
    EXPECT_TRUE(batch.content_hashes.at(1).empty());
    EXPECT_TRUE(batch.page_offsets.at(1).empty());
    EXPECT_TRUE(batch.source_tiers.at(1).empty());

    SnapshotRestoreOperation untiered = op;
    untiered.source_tier.pop_back();
    EXPECT_THROW(SnapshotRestoreBatch({untiered}), std::runtime_error) << "every row names its source tier";
    SnapshotRestoreOperation repeated = op;
    repeated.op_id = 10;
    EXPECT_THROW(SnapshotRestoreBatch({op, repeated}), std::runtime_error);
}

TEST(CacheOperationTest, EveryTierTransferPairsBlocksOfEqualResidue) {
    // Under page-cyclic sharding the rank that owns one end of a copy must own
    // the other: a Host block in another bucket than its Device source is
    // refused when the op is built.
    BlockPool device_pool{2, {2}};
    BlockPool host_pool{2, {2}};
    const std::array specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull,
        .cache_blocks_per_lcm_block = 2,
        .block_granularity = 2,
        .shard_count = 2,
    }};
    CacheCoordinator coordinator = MakeCoordinator(specs, /*prefix_granularity=*/2, device_pool,
                                                   /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                                                   /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    TierTransferManager transfers{coordinator};
    std::vector<CacheBlockRef> device = device_pool.AcquireBlocksInBuckets(0, std::array<std::int32_t, 1>{0});
    std::vector<CacheBlockRef> same_bucket = host_pool.AcquireBlocksInBuckets(0, std::array<std::int32_t, 1>{0});
    std::vector<CacheBlockRef> other_bucket = host_pool.AcquireBlocksInBuckets(0, std::array<std::int32_t, 1>{1});
    ASSERT_EQ(device.size() + same_bucket.size() + other_bucket.size(), 3u);
    const CacheKey key{.group_id = 0, .content_hash = ContentHash{"h0"}};
    coordinator.Host().CacheHostBlock(same_bucket.front(), key, std::nullopt);
    coordinator.Host().CacheHostBlock(other_bucket.front(), CacheKey{.group_id = 0, .content_hash = ContentHash{"h1"}},
                                      std::nullopt);

    std::vector<BlockTransfer> ok;
    ok.push_back(
        BlockTransfer{.group_id = 0, .source = same_bucket.front(), .destination = device.front(), .key = key});
    EXPECT_NO_THROW(transfers.StartPrefixLoad(std::move(ok)));

    std::vector<BlockTransfer> crossed;
    crossed.push_back(BlockTransfer{.group_id = 0,
                                    .source = other_bucket.front(),
                                    .destination = device.front(),
                                    .key = CacheKey{.group_id = 0, .content_hash = ContentHash{"h1"}}});
    EXPECT_THROW(transfers.StartPrefixLoad(std::move(crossed)), std::runtime_error);
}

TEST(CacheOperationTest, ALoadExportsEachTiersBlockIdWithItsOwnPacking) {
    BlockPool device_pool{2, {4}};
    BlockPool host_pool{2, {6}};
    const std::array specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull,
        .cache_blocks_per_lcm_block = 4,
        .block_granularity = 2,
        .shard_count = 2,
    }};
    CacheCoordinator coordinator = MakeCoordinator(specs, /*prefix_granularity=*/2, device_pool,
                                                   /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                                                   /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    TierTransferManager manager{coordinator};
    const std::array<std::int32_t, 8> buckets{0, 1, 0, 1, 0, 1, 0, 1};
    const auto device = device_pool.AcquireBlocksInBuckets(0, std::span{buckets}.first(6));
    auto host = host_pool.AcquireBlocksInBuckets(0, buckets);
    ASSERT_EQ(device.size(), 6);
    ASSERT_EQ(host.size(), 8);
    const CacheKey key{.group_id = 0, .content_hash = ContentHash{"compact-host"}};
    coordinator.Host().CacheHostBlock(host.back(), key, std::nullopt);
    std::vector<BlockTransfer> rows;
    rows.push_back(BlockTransfer{.group_id = 0, .source = host.back(), .destination = device.back(), .key = key});
    const auto load = manager.StartPrefixLoad(std::move(rows));
    ASSERT_EQ(load.transfers.size(), 1);
    EXPECT_EQ(load.transfers.front().source_page, 8);
    EXPECT_EQ(load.transfers.front().destination_page, 6);
    manager.CompleteLoadBack(load.op_id);
}

TEST(CacheOperationTest, SamePagesInDifferentGroupsAreDistinctTransfers) {
    WriteBackOperation op;
    op.op_id = 10;
    op.transfers = {
        CacheTransfer{.group_id = 0, .source_page = 1, .destination_page = 11},
        CacheTransfer{.group_id = 1, .source_page = 1, .destination_page = 11},
    };

    WriteBackBatch batch({op});

    EXPECT_EQ(batch.group_ids[0], std::vector<std::uint32_t>({0, 1}));
    EXPECT_EQ(batch.src_pages[0], std::vector<std::int32_t>({1, 1}));
    EXPECT_EQ(batch.dst_pages[0], std::vector<std::int32_t>({11, 11}));
}

TEST(CacheOperationTest, LoadBackPreservesTransferOrder) {
    LoadBackOperation op;
    op.op_id = 9;
    op.transfers = {
        CacheTransfer{0, 10, 20},
        CacheTransfer{0, 30, 40},
    };

    LoadBackBatch batch({op});

    ASSERT_EQ(batch.op_ids, std::vector<std::uint32_t>({9}));
    EXPECT_EQ(batch.group_ids[0], std::vector<std::uint32_t>({0, 0}));
    EXPECT_EQ(batch.src_pages[0], std::vector<std::int32_t>({10, 30}));
    EXPECT_EQ(batch.dst_pages[0], std::vector<std::int32_t>({20, 40}));
}

// Ordinary Device prefix entries feed Host L2 only under the write-through
// policy and never on the D role, whose Host tier holds retraction images
// only; a Host tier that is absent (the null page alone) or disabled feeds
// nothing whatever the policy says.
TEST(CacheOperationTest, HostWritePolicySelectsWhatFeedsHost) {
    using Policy = SchedulerConfig::HostWritePolicy;
    using Case = std::tuple<Role, Policy, std::int32_t, bool>;  // host pages, disable_l2_cache
    std::vector<Case> streaming;
    for (const Role role : {Role::kFused, Role::kP, Role::kD}) {
        for (const Policy policy : {Policy::kUnspecified, Policy::kWriteThrough, Policy::kWriteBack}) {
            for (const std::int32_t host_pages : {1, 2}) {
                for (const bool disable_l2_cache : {false, true}) {
                    SchedulerConfig config;
                    config.role = role;
                    config.host_write_policy = policy;
                    config.host_allocator.total_pages = host_pages;
                    config.disable_l2_cache = disable_l2_cache;
                    EXPECT_EQ(config.HasHostCache(), host_pages == 2 && !disable_l2_cache);
                    if (config.StreamsDeviceCacheToHost()) {
                        streaming.emplace_back(role, policy, host_pages, disable_l2_cache);
                    }
                }
            }
        }
    }
    const std::vector<Case> expected{
        {Role::kFused, Policy::kWriteThrough, 2, false},
        {Role::kP, Policy::kWriteThrough, 2, false},
    };
    EXPECT_EQ(streaming, expected);
}

TEST(CacheOperationTest, DecodeCanStartWithoutHostL2) {
    const auto make_config = [] {
        SchedulerConfig config;
        config.prefix_granularity = 2;
        config.device_allocator.total_pages = 4;
        config.host_allocator.total_pages = 4;
        config.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        config.max_scheduled_tokens = 2;
        config.max_batch_size = 1;
        config.max_resident_requests = config.max_batch_size;
        config.role = Role::kD;
        config.cache_groups.push_back(CacheGroupConfig{
            .group_id = "full",
            .block_granularity = 2,
            .total_pages = 4,
            .attn_kind = AttnKind::kFull,
            .transfer_policy = CacheTransferPolicy::FullSuffix,
        });
        SetTestSnapshotPool(config);
        return config;
    };

    SchedulerConfig disabled = make_config();
    disabled.disable_l2_cache = true;
    SetTestSnapshotPool(disabled);
    EXPECT_NO_THROW(Scheduler{WithHostPackingFromDevice(std::move(disabled))});

    SchedulerConfig empty = make_config();
    empty.host_allocator.total_pages = 1;
    SetTestSnapshotPool(empty);
    EXPECT_NO_THROW(Scheduler{WithHostPackingFromDevice(std::move(empty))});
}

TEST(CacheOperationTest, DeviceRequestLimitDoesNotDependOnHostCapacity) {
    const auto make_config = [](std::int32_t host_pages) {
        SchedulerConfig config;
        config.prefix_granularity = 2;
        config.device_allocator.total_pages = 9;
        config.host_allocator.total_pages = host_pages;
        config.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        config.max_scheduled_tokens = 8;
        config.max_batch_size = 2;
        config.max_resident_requests = config.max_batch_size;
        config.role = Role::kD;
        config.cache_groups.push_back(CacheGroupConfig{
            .group_id = "full",
            .block_granularity = 2,
            .total_pages = 9,
            .attn_kind = AttnKind::kFull,
            .transfer_policy = CacheTransferPolicy::FullSuffix,
        });
        SetTestSnapshotPool(config);
        return WithHostPackingFromDevice(config);
    };

    Scheduler small_host{make_config(/*host_pages=*/2)};
    Scheduler large_host{make_config(/*host_pages=*/64)};

    EXPECT_EQ(small_host.MaxSingleRequestTokens(), large_host.MaxSingleRequestTokens());
}

TEST(CacheOperationTest, EarlySharedL2WriteKeepsOwnedSourceAcrossDeduplication) {
    BlockPool device_pool{4, {1}};
    BlockPool host_pool{4, {1}};
    const std::array specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull,
        .cache_blocks_per_lcm_block = 1,
        .block_granularity = 2,
    }};
    auto coordinator = MakeCoordinator(specs, 2, device_pool, false, &host_pool, nullptr, nullptr, false, false, 0);
    TierTransferManager transfers{coordinator};
    std::vector<BlockTable> completed(1), canonical(1), unrelated(1);
    const auto admit = [&](std::vector<BlockTable>& tables) {
        const std::array demands{GroupDemand{.table = &tables[0], .extent = DenseGrowth{2}}};
        return coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{}, {}, std::nullopt,
                                 std::nullopt, {}, {});
    };
    auto own_outcome = admit(completed);
    auto canonical_outcome = admit(canonical);
    auto other_outcome = admit(unrelated);
    auto* own_admission = std::get_if<AdmissionResult>(&own_outcome);
    auto* canonical_admission = std::get_if<AdmissionResult>(&canonical_outcome);
    auto* other_admission = std::get_if<AdmissionResult>(&other_outcome);
    ASSERT_NE(own_admission, nullptr);
    ASSERT_NE(canonical_admission, nullptr);
    ASSERT_NE(other_admission, nullptr);
    const auto source_id = [&](const std::vector<BlockTable>& tables) {
        return coordinator.Allocator(0).ResolveCacheBlockId(*tables[0].Blocks()[0]);
    };
    const auto owned_source = source_id(completed);
    const auto canonical_source = source_id(canonical);
    const auto unrelated_source = source_id(unrelated);
    ASSERT_NE(owned_source, canonical_source);
    const std::array<std::string, 1> hashes{"ready"}, other_hashes{"pending"};
    coordinator.CacheFullBlocks(canonical, hashes, canonical_admission->access_epoch, 0, CacheBoundaryKind::kChunk);
    coordinator.CacheFullBlocks(unrelated, other_hashes, other_admission->access_epoch, 0, CacheBoundaryKind::kChunk);
    const RequestProgress progress{
        .completed_pages =
            CompletedPages{
                .prefix_hashes = hashes,
                .first_new_prefix_page = 0,
                .publish_state = false,
                .boundary_kind = CacheBoundaryKind::kChunk,
                .stream_completed_to_host = false,
            },
        .num_computed_tokens = 2,
    };
    const auto free_before_pin = device_pool.NumEmptyLcmBlocks();
    auto sources = coordinator.PinCompletedBlocksForStore(completed, progress, /*first_store_page=*/0);
    ASSERT_EQ(sources.size(), 1u);
    coordinator.CacheCompletedBlocks(completed, progress, own_admission->access_epoch);
    EXPECT_EQ(source_id(completed), canonical_source);
    coordinator.Host().QueueCachedBlocksForStore(other_hashes);
    coordinator.Host().QueueCachedBlocksForStore(hashes);
    const SharedL2Config limits{.max_writes_in_flight = 1, .max_keys_per_write = 8};
    auto early_writes = transfers.StartEarlySharedL2Writes(limits, std::move(sources));
    ASSERT_EQ(early_writes.size(), 1u);
    EXPECT_EQ(early_writes[0].device_blocks, (std::vector<std::int32_t>{owned_source}));
    EXPECT_EQ(early_writes[0].keys.front().content_hash, ContentHash{"ready"});
    EXPECT_TRUE(coordinator.Host().HasPendingStores());
    EXPECT_TRUE(transfers.StartSharedL2Writes(limits).empty());
    // Deduplication replaced the request's block. Only the write holds it until the ACK.
    EXPECT_EQ(device_pool.NumEmptyLcmBlocks(), free_before_pin);
    transfers.CompleteSharedL2Write(cache::SharedL2WriteDone{early_writes[0].op_id});
    EXPECT_EQ(device_pool.NumEmptyLcmBlocks(), free_before_pin + 1);
    auto ordinary = transfers.StartSharedL2Writes(limits);
    ASSERT_EQ(ordinary.size(), 1u);
    EXPECT_EQ(ordinary[0].device_blocks, (std::vector<std::int32_t>{unrelated_source}));
    EXPECT_EQ(ordinary[0].keys.front().content_hash, ContentHash{"pending"});
    transfers.CompleteSharedL2Write(cache::SharedL2WriteDone{ordinary[0].op_id});
    coordinator.Free(completed);
    coordinator.Free(canonical);
    coordinator.Free(unrelated);
}

TEST(CacheOperationTest, PinnedStoreSourcesIncludeLocallyCachedPrefixPages) {
    BlockPool device_pool{8, {1}};
    BlockPool host_pool{8, {1}};
    const std::array specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull,
        .cache_blocks_per_lcm_block = 1,
        .block_granularity = 2,
    }};
    auto coordinator = MakeCoordinator(specs, 2, device_pool, false, &host_pool, nullptr, nullptr, false, false, 0);
    TierTransferManager transfers{coordinator};
    std::vector<BlockTable> tables(1);
    const std::array demands{GroupDemand{.table = &tables[0], .extent = DenseGrowth{4}}};
    auto outcome = coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{}, {}, std::nullopt,
                                     std::nullopt, {}, {});
    auto* admission = std::get_if<AdmissionResult>(&outcome);
    ASSERT_NE(admission, nullptr);
    const std::array<std::string, 2> hashes{"p0", "p1"};
    const RequestProgress progress{
        .completed_pages =
            CompletedPages{
                .prefix_hashes = hashes,
                // Page 0 was already cached locally (first_new_prefix_page = 1),
                // while shared L2 still needs both pages starting at first_store_page = 0.
                .first_new_prefix_page = 1,
                .publish_state = false,
                .boundary_kind = CacheBoundaryKind::kChunk,
                .stream_completed_to_host = false,
            },
        .num_computed_tokens = 4,
    };
    coordinator.CacheFullBlocks(tables, std::span<const std::string>{hashes}.first(1), admission->access_epoch, 0,
                                CacheBoundaryKind::kChunk);
    auto sources = coordinator.PinCompletedBlocksForStore(tables, progress, /*first_store_page=*/0);
    ASSERT_EQ(sources.size(), 2u);
    coordinator.CacheCompletedBlocks(tables, progress, admission->access_epoch);
    coordinator.Host().QueueCachedBlocksForStore(hashes);
    const SharedL2Config limits{.max_writes_in_flight = 1, .max_keys_per_write = 8};
    auto early_writes = transfers.StartEarlySharedL2Writes(limits, std::move(sources));
    ASSERT_EQ(early_writes.size(), 1u);
    ASSERT_EQ(early_writes[0].keys.size(), 2u);
    EXPECT_EQ(early_writes[0].keys[0].content_hash, ContentHash{"p0"});
    EXPECT_EQ(early_writes[0].keys[1].content_hash, ContentHash{"p1"});
    EXPECT_FALSE(coordinator.Host().HasPendingStores());
    transfers.CompleteSharedL2Write(cache::SharedL2WriteDone{early_writes[0].op_id});
    coordinator.Free(tables);
}

TEST(CacheOperationTest, StartEarlySharedL2WritesTopsUpBatchPastInFlightCandidates) {
    BlockPool device_pool{8, {1}};
    BlockPool host_pool{8, {1}};
    const std::array specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull,
        .cache_blocks_per_lcm_block = 1,
        .block_granularity = 2,
    }};
    auto coordinator = MakeCoordinator(specs, 2, device_pool, false, &host_pool, nullptr, nullptr, false, false, 0);
    TierTransferManager transfers{coordinator};
    std::vector<BlockTable> tables(1);
    const std::array demands{GroupDemand{.table = &tables[0], .extent = DenseGrowth{10}}};
    auto outcome = coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{}, {}, std::nullopt,
                                     std::nullopt, {}, {});
    auto* admission = std::get_if<AdmissionResult>(&outcome);
    ASSERT_NE(admission, nullptr);
    const std::array<std::string, 5> hashes{"k0", "k1", "k2", "k3", "k4"};
    const RequestProgress progress{
        .completed_pages =
            CompletedPages{
                .prefix_hashes = hashes,
                .first_new_prefix_page = 0,
                .publish_state = false,
                .boundary_kind = CacheBoundaryKind::kChunk,
                .stream_completed_to_host = false,
            },
        .num_computed_tokens = 10,
    };
    auto sources = coordinator.PinCompletedBlocksForStore(tables, progress, /*first_store_page=*/0);
    ASSERT_EQ(sources.size(), 5u);
    coordinator.CacheCompletedBlocks(tables, progress, admission->access_epoch);
    // Start a write for k0 so the early writes must skip it.
    coordinator.Host().QueueCachedBlocksForStore(std::span<const std::string>{hashes}.first(1));
    const SharedL2Config seed_limits{.max_writes_in_flight = 2, .max_keys_per_write = 1};
    auto in_flight = transfers.StartSharedL2Writes(seed_limits);
    ASSERT_EQ(in_flight.size(), 1u);
    EXPECT_EQ(in_flight[0].keys.front().content_hash, ContentHash{"k0"});

    // Neither the in-flight key nor a duplicate consumes a slot in either batch.
    const std::array<std::string, 6> pending{"k0", "k1", "k2", "k1", "k3", "k4"};
    coordinator.Host().QueueCachedBlocksForStore(pending);
    const SharedL2Config batch_limits{.max_writes_in_flight = 3, .max_keys_per_write = 2};
    auto early_writes = transfers.StartEarlySharedL2Writes(batch_limits, std::move(sources));
    ASSERT_EQ(early_writes.size(), 2u);
    ASSERT_EQ(early_writes[0].keys.size(), 2u);
    EXPECT_EQ(early_writes[0].keys[0].content_hash, ContentHash{"k1"});
    EXPECT_EQ(early_writes[0].keys[1].content_hash, ContentHash{"k2"});
    ASSERT_EQ(early_writes[1].keys.size(), 2u);
    EXPECT_EQ(early_writes[1].keys[0].content_hash, ContentHash{"k3"});
    EXPECT_EQ(early_writes[1].keys[1].content_hash, ContentHash{"k4"});
    EXPECT_FALSE(coordinator.Host().HasPendingStores());
    transfers.CompleteSharedL2Write(cache::SharedL2WriteDone{in_flight[0].op_id});
    transfers.CompleteSharedL2Write(cache::SharedL2WriteDone{early_writes[0].op_id});
    transfers.CompleteSharedL2Write(cache::SharedL2WriteDone{early_writes[1].op_id});
    coordinator.Free(tables);
}

TEST(CacheOperationTest, EarlyWriteLimitLeavesRemainingStoresInQueueOrder) {
    BlockPool device_pool{8, {1}};
    BlockPool host_pool{8, {1}};
    const std::array specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull,
        .cache_blocks_per_lcm_block = 1,
        .block_granularity = 2,
    }};
    auto coordinator = MakeCoordinator(specs, 2, device_pool, false, &host_pool, nullptr, nullptr, false, false, 0);
    TierTransferManager transfers{coordinator};
    std::vector<BlockTable> tables(1);
    const auto admission = AdmitForTest(coordinator, tables, 8);
    ASSERT_TRUE(admission);
    const std::array<std::string, 4> hashes{"a", "b", "c", "d"};
    coordinator.CacheFullBlocks(tables, hashes, admission->access_epoch, 0, CacheBoundaryKind::kChunk);
    coordinator.Host().QueueCachedBlocksForStore(hashes);

    // Both b and d are ready, but only b fits. The next ordinary batch must still see a, c, d.
    CacheCoordinator::PinnedStoreSources pinned_sources;
    for (const auto i : {1, 3}) {
        pinned_sources.emplace(CacheKey{.group_id = 0, .content_hash = ContentHash{hashes[i]}}, tables[0].Blocks()[i]);
    }
    const SharedL2Config limits{.max_writes_in_flight = 1, .max_keys_per_write = 1};
    const auto early = transfers.StartEarlySharedL2Writes(limits, std::move(pinned_sources));
    ASSERT_EQ(early.size(), 1u);
    ASSERT_EQ(early[0].keys.size(), 1u);
    EXPECT_EQ(early[0].keys[0].content_hash, ContentHash{"b"});
    transfers.CompleteSharedL2Write(cache::SharedL2WriteDone{early[0].op_id});

    const auto pending = coordinator.Host().TakePendingStores();
    ASSERT_EQ(pending.size(), 3u);
    EXPECT_EQ(pending[0].key.content_hash, ContentHash{"a"});
    EXPECT_EQ(pending[1].key.content_hash, ContentHash{"c"});
    EXPECT_EQ(pending[2].key.content_hash, ContentHash{"d"});
    coordinator.Free(tables);
}

TEST(CacheOperationTest, EarlySharedL2WritesSkipEndedSessionsWithoutUsingWriteCredit) {
    BlockPool device_pool{4, {1}};
    BlockPool host_pool{4, {1}};
    const std::array specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull,
        .cache_blocks_per_lcm_block = 1,
        .block_granularity = 2,
    }};
    auto coordinator = MakeCoordinator(specs, 2, device_pool, false, &host_pool, nullptr, nullptr, true, false, 0);
    std::vector<BlockTable> ended_tables(1), live_tables(1);
    const auto admit = [&](std::vector<BlockTable>& tables, const std::string& session) {
        const std::array demands{GroupDemand{.table = &tables[0], .extent = DenseGrowth{2}}};
        return coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{}, {}, std::nullopt,
                                 std::nullopt, session, {});
    };
    auto ended_outcome = admit(ended_tables, "ended-session");
    auto live_outcome = admit(live_tables, "live-session");
    auto* ended_admitted = std::get_if<AdmissionResult>(&ended_outcome);
    auto* live_admitted = std::get_if<AdmissionResult>(&live_outcome);
    ASSERT_NE(ended_admitted, nullptr);
    ASSERT_NE(live_admitted, nullptr);
    const std::array<std::string, 1> ended_hash{"ended"}, live_hash{"live"};
    coordinator.CacheFullBlocks(ended_tables, ended_hash, ended_admitted->access_epoch, 0, CacheBoundaryKind::kChunk);
    coordinator.CacheFullBlocks(live_tables, live_hash, live_admitted->access_epoch, 0, CacheBoundaryKind::kChunk);
    coordinator.Host().QueueCachedBlocksForStore(ended_hash);
    coordinator.Host().QueueCachedBlocksForStore(live_hash);
    coordinator.DemoteSession("ended-session", /*ended=*/true);

    TierTransferManager transfers{coordinator};
    CacheCoordinator::PinnedStoreSources sources;
    sources.emplace(CacheKey{.group_id = 0, .content_hash = ContentHash{"ended"}, .page_offset = 0},
                    ended_tables[0].Blocks()[0]);
    sources.emplace(CacheKey{.group_id = 0, .content_hash = ContentHash{"live"}, .page_offset = 0},
                    live_tables[0].Blocks()[0]);
    const SharedL2Config limits{.max_writes_in_flight = 1, .max_keys_per_write = 1};
    auto early_writes = transfers.StartEarlySharedL2Writes(limits, std::move(sources));
    ASSERT_EQ(early_writes.size(), 1u);
    ASSERT_EQ(early_writes[0].keys.size(), 1u);
    EXPECT_EQ(early_writes[0].keys[0].content_hash, ContentHash{"live"});
    EXPECT_FALSE(coordinator.Host().HasPendingStores());
    transfers.CompleteSharedL2Write(cache::SharedL2WriteDone{early_writes[0].op_id});

    coordinator.Free(ended_tables);
    coordinator.Free(live_tables);
    ended_admitted->session_access = {};
    live_admitted->session_access = {};
}

TEST(CacheOperationTest, StreamOrderedStorePinsNoDeviceSource) {
    BlockPool device_pool{2, {1}};
    BlockPool host_pool{1, {1}};
    const std::array specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull,
        .cache_blocks_per_lcm_block = 1,
        .block_granularity = 2,
    }};
    CacheCoordinator coordinator = MakeCoordinator(
        specs, /*prefix_granularity=*/2, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
        /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    TierTransferManager transfers{coordinator};

    std::vector<BlockTable> tables(1);
    std::vector<GroupDemand> demands{{.table = &tables[0], .extent = DenseGrowth{2}}};
    auto outcome = coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{},
                                     /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt,
                                     /*session_id=*/{}, /*cache_group_id=*/{});
    auto* admission = std::get_if<AdmissionResult>(&outcome);
    ASSERT_NE(admission, nullptr);
    const std::array<std::string, 1> hashes{"h0"};
    coordinator.CacheFullBlocks(tables, hashes, admission->access_epoch, /*first_prefix_page=*/0,
                                CacheBoundaryKind::kChunk);

    coordinator.Host().QueueCachedBlocksForStore(hashes);
    auto write_back = transfers.StartPendingStores(StoreSourceGuard::kStreamOrdered, HostStoreCause::kPublication);
    ASSERT_TRUE(write_back);
    EXPECT_FALSE(write_back->source_pinned);
    EXPECT_FALSE(transfers.HasPinnedStoresInFlight());
    coordinator.Free(tables);
    // The ticket pins no Device source: the runtime orders the D2H copy on
    // the forward thread's stream ahead of any reuse, so the cache stays clearable.
    EXPECT_TRUE(coordinator.ClearDeviceCache());
    EXPECT_EQ(coordinator.Host().StoreCandidatesDroppedByFlush(), 0u) << "the drain took the only candidate";

    transfers.CompleteWriteBack(write_back->op_id);
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(CacheKey{.group_id = 0, .content_hash = ContentHash{"h0"}}));
    const TierTransferManager::WriteBackStats& publication_stores =
        transfers.WriteBackStatsFor(HostStoreCause::kPublication);
    EXPECT_EQ(publication_stores.ops, 1u);
    EXPECT_EQ(publication_stores.blocks, (std::vector<std::uint64_t>{1}));
}

TEST(CacheOperationTest, PinnedStoreHoldsDeviceSourceUntilAck) {
    BlockPool device_pool{1, {1}};
    BlockPool host_pool{1, {1}};
    const std::array specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull,
        .cache_blocks_per_lcm_block = 1,
        .block_granularity = 2,
    }};
    CacheCoordinator coordinator = MakeCoordinator(
        specs, /*prefix_granularity=*/2, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
        /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    TierTransferManager transfers{coordinator};

    std::vector<BlockTable> tables(1);
    std::vector<GroupDemand> demands{{.table = &tables[0], .extent = DenseGrowth{2}}};
    auto outcome = coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{},
                                     /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt,
                                     /*session_id=*/{}, /*cache_group_id=*/{});
    auto* admission = std::get_if<AdmissionResult>(&outcome);
    ASSERT_NE(admission, nullptr);
    const std::array<std::string, 1> hashes{"h0"};
    coordinator.CacheFullBlocks(tables, hashes, admission->access_epoch, /*first_prefix_page=*/0,
                                CacheBoundaryKind::kChunk);

    coordinator.Host().QueueCachedBlocksForStore(hashes);
    auto write_back = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kFinish);
    ASSERT_TRUE(write_back);
    EXPECT_TRUE(write_back->source_pinned);
    EXPECT_TRUE(transfers.HasPinnedStoresInFlight());
    EXPECT_EQ(transfers.WriteBackStatsFor(HostStoreCause::kFinish).blocks, (std::vector<std::uint64_t>{1}));
    EXPECT_EQ(transfers.WriteBackStatsFor(HostStoreCause::kPublication).ops, 0u) << "the cause picks the counters";
    coordinator.Free(tables);
    // The owner is gone, but the ticket still holds the Device source: it is
    // neither evictable nor clearable until the runtime acknowledges the copy.
    EXPECT_FALSE(coordinator.ClearDeviceCache());
    std::vector<BlockTable> newcomer(1);
    std::vector<GroupDemand> newcomer_demands{{.table = &newcomer[0], .extent = DenseGrowth{2}}};
    EXPECT_TRUE(std::holds_alternative<AdmissionShortfall>(
        coordinator.Admit(coordinator.Prober().ProbePrefix({}), newcomer_demands, RequestProgress{},
                          /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt,
                          /*session_id=*/{}, /*cache_group_id=*/{})))
        << "the only Device block is pinned by the in-flight store";

    transfers.CompleteWriteBack(write_back->op_id);
    EXPECT_FALSE(transfers.HasPinnedStoresInFlight());
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(CacheKey{.group_id = 0, .content_hash = ContentHash{"h0"}}));
    EXPECT_TRUE(std::holds_alternative<AdmissionResult>(
        coordinator.Admit(coordinator.Prober().ProbePrefix({}), newcomer_demands, RequestProgress{},
                          /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt,
                          /*session_id=*/{}, /*cache_group_id=*/{})))
        << "the ACK released the pin; the block is evictable again";
}

TEST(CacheOperationTest, HostDestinationCannotBeReusedBeforeWriteBackAck) {
    BlockPool device_pool{2, {1}};
    BlockPool host_pool{1, {1}};
    const std::array specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull,
        .cache_blocks_per_lcm_block = 1,
        .block_granularity = 2,
    }};
    CacheCoordinator coordinator = MakeCoordinator(
        specs, /*prefix_granularity=*/2, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
        /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    TierTransferManager transfers{coordinator};
    const auto cache_device = [&](const CacheKey& key) {
        CacheBlockRef block = device_pool.AcquireBlock(key.group_id);
        ASSERT_TRUE(block);
        coordinator.GroupPrefixIndex(static_cast<std::int32_t>(key.group_id))
            .Register(device_pool, block, key, /*access_epoch=*/1, /*logical_block_index=*/-1,
                      CacheBoundaryKind::kChunk,
                      /*newly_cached=*/nullptr, /*session=*/nullptr);
    };

    const CacheKey first_key{.group_id = 0, .content_hash = ContentHash{"first"}};
    cache_device(first_key);
    const std::array first_hashes{first_key.content_hash.ToString()};
    coordinator.Host().QueueCachedBlocksForStore(first_hashes);
    auto first = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
    ASSERT_TRUE(first);
    ASSERT_EQ(first->transfers.size(), 1u);
    const std::int32_t destination = first->transfers.front().destination_page;

    const CacheKey second_key{.group_id = 0, .content_hash = ContentHash{"second"}};
    cache_device(second_key);
    const std::array second_hashes{second_key.content_hash.ToString()};
    coordinator.Host().QueueCachedBlocksForStore(second_hashes);
    EXPECT_FALSE(transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication));
    const TierTransferManager::WriteBackStats& publication_stores =
        transfers.WriteBackStatsFor(HostStoreCause::kPublication);
    EXPECT_EQ(publication_stores.no_placement, 1u)
        << "the only Host block is the in-flight ticket's unpublished destination";
    EXPECT_EQ(publication_stores.ops, 1u);

    transfers.CompleteWriteBack(first->op_id);
    coordinator.Host().QueueCachedBlocksForStore(second_hashes);
    auto second = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
    ASSERT_TRUE(second);
    ASSERT_EQ(second->transfers.size(), 1u);
    EXPECT_EQ(second->transfers.front().destination_page, destination);
    transfers.CompleteWriteBack(second->op_id);
    // Three drained candidates, each in one outcome: two stored, one unplaced.
    EXPECT_EQ(publication_stores.ops, 2u);
    EXPECT_EQ(publication_stores.blocks, (std::vector<std::uint64_t>{2}));
    EXPECT_EQ(publication_stores.host_cached + publication_stores.in_flight + publication_stores.evicted_before_drain +
                  publication_stores.no_placement + publication_stores.blocks[0],
              3u);
}

TEST(CacheOperationTest, RetractionStoreSkipsWhenHostHasNoPlacement) {
    BlockPool device_pool{2, {1}};
    BlockPool host_pool{1, {1}};
    const std::array specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull,
        .cache_blocks_per_lcm_block = 1,
        .block_granularity = 2,
    }};
    CacheCoordinator coordinator = MakeCoordinator(
        specs, /*prefix_granularity=*/2, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
        /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    TierTransferManager transfers{coordinator};

    CacheBlockRef host_pin = host_pool.AcquireBlock(/*group_id=*/0);
    ASSERT_TRUE(host_pin);
    std::vector<BlockTable> tables(1);
    std::vector<GroupDemand> demands{{.table = &tables[0], .extent = DenseGrowth{2}}};
    auto outcome = coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{},
                                     /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt,
                                     /*session_id=*/{}, /*cache_group_id=*/{});
    auto* admission = std::get_if<AdmissionResult>(&outcome);
    ASSERT_NE(admission, nullptr);
    const std::array<std::string, 1> hashes{"h0"};
    coordinator.CacheFullBlocks(tables, hashes, admission->access_epoch, /*first_prefix_page=*/0,
                                CacheBoundaryKind::kChunk);

    coordinator.Host().QueueCachedBlocksForStore(hashes);
    EXPECT_FALSE(transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kFinish));
    const TierTransferManager::WriteBackStats& finish_stores = transfers.WriteBackStatsFor(HostStoreCause::kFinish);
    EXPECT_EQ(finish_stores.no_placement, 1u);
    EXPECT_EQ(finish_stores.ops, 0u);
    EXPECT_EQ(transfers.WriteBackStatsFor(HostStoreCause::kRetraction).snapshot_fallback, 0u)
        << "a drain is no retraction attempt";
    coordinator.Free(tables);
    EXPECT_TRUE(coordinator.ClearDeviceCache());
}

TEST(CacheOperationTest, PendingStoresAllocateInCandidateOrderAcrossGroups) {
    BlockPool device_pool{3, {2, 1}};
    BlockPool host_pool{1, {2, 1}};
    const std::array specs{
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull,
            .cache_blocks_per_lcm_block = 2,
            .block_granularity = 2,
        },
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull,
            .cache_blocks_per_lcm_block = 1,
            .block_granularity = 2,
        },
    };
    CacheCoordinator coordinator = MakeCoordinator(
        specs, /*prefix_granularity=*/2, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
        /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    TierTransferManager transfers{coordinator};

    const auto cache_block = [&](BlockPool& pool, const CacheKey& key) {
        GroupAllocator& allocator = coordinator.Allocator(static_cast<std::int32_t>(key.group_id));
        CacheBlockRef block = pool.AcquireBlock(key.group_id);
        EXPECT_TRUE(block);
        const std::int32_t page = allocator.ResolveDeviceCacheBlockId(block->Location());
        coordinator.GroupPrefixIndex(static_cast<std::int32_t>(key.group_id))
            .Register(pool, block, key, /*access_epoch=*/1, /*logical_block_index=*/-1, CacheBoundaryKind::kChunk,
                      /*newly_cached=*/nullptr, /*session=*/nullptr);
        block.reset();
        return page;
    };

    cache_block(host_pool, CacheKey{.group_id = 0, .content_hash = ContentHash{"old-0"}});
    cache_block(host_pool, CacheKey{.group_id = 0, .content_hash = ContentHash{"old-1"}});

    const CacheKey group_one{.group_id = 1, .content_hash = ContentHash{"new-1"}};
    const std::int32_t group_one_source = cache_block(device_pool, group_one);
    const std::array group_one_hashes{group_one.content_hash.ToString()};
    coordinator.Host().QueueCachedBlocksForStore(group_one_hashes);

    const CacheKey group_zero_first{.group_id = 0, .content_hash = ContentHash{"new-0"}};
    const CacheKey group_zero_second{.group_id = 0, .content_hash = ContentHash{"new-2"}};
    cache_block(device_pool, group_zero_first);
    cache_block(device_pool, group_zero_second);
    const std::array group_zero_hashes{group_zero_first.content_hash.ToString(),
                                       group_zero_second.content_hash.ToString()};
    coordinator.Host().QueueCachedBlocksForStore(group_zero_hashes);

    auto write_back = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);

    ASSERT_TRUE(write_back);
    // The first candidate reclaims the old parent across groups. Its new
    // destination is pinned until the ACK, so the later stores cannot take it.
    ASSERT_EQ(write_back->transfers.size(), 1u);
    EXPECT_EQ(write_back->transfers[0].group_id, 1u);
    EXPECT_EQ(write_back->transfers[0].source_page, group_one_source);
    // Group 0's parent went whole to group 1; group 0's own two found no placement.
    const TierTransferManager::WriteBackStats& publication_stores =
        transfers.WriteBackStatsFor(HostStoreCause::kPublication);
    EXPECT_EQ(publication_stores.blocks, (std::vector<std::uint64_t>{0, 1}));
    EXPECT_EQ(publication_stores.no_placement, 2u);
    EXPECT_EQ(publication_stores.host_cached + publication_stores.in_flight + publication_stores.evicted_before_drain,
              0u);
    EXPECT_EQ(coordinator.Evictor().HostEvictions().lru.blocks, 2u);
    EXPECT_EQ(coordinator.Evictor().HostEvictions().lru.device_resident, 0u);

    transfers.CompleteWriteBack(write_back->op_id);
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(group_one));
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(group_zero_first));
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(group_zero_second));
}

// Every candidate a drain takes lands in exactly one outcome.
TEST(CacheOperationTest, PendingStoreDrainCountsEachCandidateOnce) {
    BlockPool device_pool{4, {1}};
    BlockPool host_pool{4, {1}};
    const std::array specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull,
        .cache_blocks_per_lcm_block = 1,
        .block_granularity = 2,
    }};
    CacheCoordinator coordinator = MakeCoordinator(
        specs, /*prefix_granularity=*/2, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
        /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    TierTransferManager transfers{coordinator};
    const CacheKey on_host{.group_id = 0, .content_hash = ContentHash{"on-host"}};
    const CacheKey stored{.group_id = 0, .content_hash = ContentHash{"stored"}};
    const CacheKey travelling{.group_id = 0, .content_hash = ContentHash{"travelling"}};
    const CacheKey evicted{.group_id = 0, .content_hash = ContentHash{"evicted"}};
    for (const CacheKey& key : {on_host, stored, travelling, evicted}) {
        CacheBlockRef block = device_pool.AcquireBlock(0);
        ASSERT_TRUE(block);
        coordinator.GroupPrefixIndex(0).Register(device_pool, block, key, /*access_epoch=*/1,
                                                 /*logical_block_index=*/-1, CacheBoundaryKind::kChunk,
                                                 /*newly_cached=*/nullptr, /*session=*/nullptr);
    }
    CacheBlockRef host_copy = host_pool.AcquireBlock(0);
    coordinator.Host().CacheHostBlock(host_copy, on_host, std::nullopt);
    host_copy.reset();

    coordinator.Host().QueueCachedBlocksForStore(std::array{travelling.content_hash.ToString()});
    const auto earlier = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kFinish);
    ASSERT_TRUE(earlier);

    coordinator.Host().QueueCachedBlocksForStore(
        std::array{on_host.content_hash.ToString(), stored.content_hash.ToString(), stored.content_hash.ToString(),
                   travelling.content_hash.ToString(), evicted.content_hash.ToString()});
    const CacheBlockLocation evicted_location = coordinator.GroupPrefixIndex(0).Find(device_pool, evicted)->Location();
    ASSERT_TRUE(coordinator.GroupPrefixIndex(0).Evict(device_pool, evicted_location));
    const auto store = transfers.StartPendingStores(StoreSourceGuard::kPinnedUntilAck, HostStoreCause::kPublication);
    ASSERT_TRUE(store);
    ASSERT_EQ(store->transfers.size(), 1u);
    EXPECT_EQ(store->transfers.front().content_hash, stored.content_hash.ToString());

    const TierTransferManager::WriteBackStats& publication_stores =
        transfers.WriteBackStatsFor(HostStoreCause::kPublication);
    EXPECT_EQ(publication_stores.host_cached, 1u);
    EXPECT_EQ(publication_stores.in_flight, 2u) << "queued twice in the drain, and carried by the earlier store";
    EXPECT_EQ(publication_stores.evicted_before_drain, 1u);
    EXPECT_EQ(publication_stores.no_placement, 0u);
    EXPECT_EQ(publication_stores.blocks, (std::vector<std::uint64_t>{1}));
    EXPECT_EQ(publication_stores.ops, 1u);
    EXPECT_EQ(transfers.WriteBackStatsFor(HostStoreCause::kFinish).blocks, (std::vector<std::uint64_t>{1}));
    transfers.CompleteWriteBack(store->op_id);
    transfers.CompleteWriteBack(earlier->op_id);
}

TEST(CacheOperationTest, RetractionReleaseEstimateExcludesBlocksOwnedByAnotherRequest) {
    BlockPool device_pool{2, {1}};
    const std::array specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull,
        .cache_blocks_per_lcm_block = 1,
        .block_granularity = 2,
    }};
    CacheCoordinator coordinator =
        MakeCoordinator(specs, /*prefix_granularity=*/2, device_pool,
                        /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);

    std::vector<BlockTable> tables(1);
    std::vector<GroupDemand> demands{{.table = &tables[0], .extent = DenseGrowth{4}}};
    auto outcome = coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{},
                                     /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt,
                                     /*session_id=*/{}, /*cache_group_id=*/{});
    auto* admission = std::get_if<AdmissionResult>(&outcome);
    ASSERT_NE(admission, nullptr);
    const std::array<std::string, 2> hashes{"h0", "h1"};
    coordinator.CacheFullBlocks(tables, hashes, admission->access_epoch, /*first_prefix_page=*/0,
                                CacheBoundaryKind::kChunk);

    CacheBlockRef other_request_ref = tables[0].Blocks()[1];
    EXPECT_EQ(coordinator.EstimateReleasableCapacity(tables).shared_lcm_blocks, 1);
    other_request_ref.reset();
    EXPECT_EQ(coordinator.EstimateReleasableCapacity(tables).shared_lcm_blocks, 2);
}

TEST(CacheOperationTest, DecodeRejectsRequestWhoseMaximumExtentCannotFitDevice) {
    SchedulerConfig config;
    config.prefix_granularity = 2;
    config.device_allocator.total_pages = 4;
    config.host_allocator.total_pages = 10;
    config.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
    config.max_scheduled_tokens = 8;
    config.max_batch_size = 2;
    config.max_resident_requests = config.max_batch_size;
    config.role = Role::kD;
    config.cache_groups.push_back(CacheGroupConfig{
        .group_id = "full",
        .block_granularity = 2,
        .total_pages = 4,
        .attn_kind = AttnKind::kFull,
        .transfer_policy = CacheTransferPolicy::FullSuffix,
    });
    SetTestSnapshotPool(config);
    Scheduler scheduler{WithHostPackingFromDevice(std::move(config))};
    ASSERT_EQ(scheduler.MaxSingleRequestTokens(), 6);
    RequestSpec spec{
        .request_id = "too-large-for-device",
        .tokens = {1, 2, 3, 4},
        .max_new_tokens = 4,
    };

    EXPECT_THROW(scheduler.SubmitRequests({spec}), std::invalid_argument);
}

TEST(CacheOperationTest, PrefillAcceptsPromptThatFitsWithoutReservingDecodeTokens) {
    SchedulerConfig config;
    config.prefix_granularity = 2;
    config.device_allocator.total_pages = 5;
    config.host_allocator.total_pages = 10;
    config.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
    config.max_scheduled_tokens = 8;
    config.max_batch_size = 2;
    config.max_resident_requests = config.max_batch_size;
    config.role = Role::kP;
    config.cache_groups.push_back(CacheGroupConfig{
        .group_id = "full",
        .block_granularity = 2,
        .total_pages = 5,
        .attn_kind = AttnKind::kFull,
        .transfer_policy = CacheTransferPolicy::FullSuffix,
    });
    SetTestSnapshotPool(config);
    Scheduler scheduler{WithHostPackingFromDevice(std::move(config))};
    // Four usable blocks: three for the prompt and the decode width the P
    // reserves for its drafter, one for a tail changing hands.
    ASSERT_EQ(scheduler.MaxSingleRequestTokens(), 6);
    RequestSpec spec{
        .request_id = "prefill-only-capacity",
        .tokens = {1, 2, 3, 4, 5, 6},
        .max_new_tokens = 100,
    };

    EXPECT_NO_THROW(scheduler.SubmitRequests({spec}));
}

// A State group's slot 1 is published only at a natural checkpoint
// (publish_state) and then streams to Host like any other entry; an ordinary
// chunk end leaves it request-private.
TEST(CacheOperationTest, StateCheckpointStreamsOnlyWhenPublished) {
    for (const auto guard : {StoreSourceGuard::kPinnedUntilAck, StoreSourceGuard::kStreamOrdered}) {
        SCOPED_TRACE(static_cast<int>(guard));
        BlockPool pool(2, {1});
        BlockPool host_pool(2, {1});
        const std::array specs{CacheGroupSpec{.attn_kind = AttnKind::kState, .block_granularity = 0}};
        auto coordinator =
            MakeCoordinator(specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                            /*snapshot_pool=*/nullptr, true, /*write_back_evictions=*/false,
                            /*checkpoint_retention_requests=*/0);
        TierTransferManager transfers(coordinator);
        const std::vector<std::string> hashes{"state2"};
        const CacheKey key{.group_id = 0, .content_hash = ContentHash{hashes[0]}};
        std::vector<BlockTable> tables{
            BlockTable::FromBlocks(/*group_id=*/0, {pool.AcquireBlock(0), pool.AcquireBlock(0)}, 0)};
        CacheCompletedBlocksForTest(coordinator, tables, hashes, 1, 0, 2, CacheBoundaryKind::kChunk, true,
                                    /*publish_state=*/false);
        EXPECT_FALSE(coordinator.GroupPrefixIndex(0).Contains(pool, key));
        EXPECT_FALSE(transfers.StartPendingStores(guard, HostStoreCause::kPublication));
        CacheCompletedBlocksForTest(coordinator, tables, hashes, 2, 0, 2, CacheBoundaryKind::kEndpoint, true,
                                    /*publish_state=*/true);
        EXPECT_TRUE(coordinator.GroupPrefixIndex(0).Contains(pool, key));
        EXPECT_EQ(coordinator.GroupPrefixIndex(0).Find(pool, key), tables[0].Blocks()[1]) << "slot 1 is the checkpoint";
        const auto store = transfers.StartPendingStores(guard, HostStoreCause::kPublication);
        ASSERT_TRUE(store);
        ASSERT_EQ(store->transfers.size(), 1u);
        EXPECT_EQ(store->source_pinned, guard == StoreSourceGuard::kPinnedUntilAck);
        EXPECT_EQ(transfers.WriteBackStatsFor(HostStoreCause::kPublication).blocks, (std::vector<std::uint64_t>{1}))
            << "the State group's checkpoint, once published";
        coordinator.Free(tables);
        EXPECT_EQ(coordinator.ClearDeviceCache(), guard == StoreSourceGuard::kStreamOrdered);
        EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(key));
        transfers.CompleteWriteBack(store->op_id);
        EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(key));
        EXPECT_FALSE(transfers.HasAnyInFlight());
        EXPECT_TRUE(coordinator.ClearDeviceCache());
    }
}

TEST(CacheOperationTest, HostRestoredStateCheckpointRemainsCachedAfterLoadAckAndWorkingRelease) {
    BlockPool pool(1, {1});
    BlockPool host_pool(1, {1});
    const std::array specs{CacheGroupSpec{.attn_kind = AttnKind::kState, .block_granularity = 0}};
    auto coordinator = MakeCoordinator(specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                                       /*snapshot_pool=*/nullptr, false, /*write_back_evictions=*/false,
                                       /*checkpoint_retention_requests=*/0);
    TierTransferManager transfers(coordinator);
    const std::vector<std::string> hashes{"restored-state"};
    const CacheKey key{.group_id = 0, .content_hash = ContentHash{hashes[0]}};
    CacheBlockRef source = coordinator.Host().AcquireHostBlock(0, /*bucket=*/0);
    ASSERT_TRUE(source);
    coordinator.Host().CacheHostBlock(source, key, std::nullopt);
    CacheBlockRef destination = pool.AcquireBlock(0);
    const auto location = destination->Location();
    coordinator.CacheDeviceBlock(destination, key, /*logical_block_index=*/-1, CacheBoundaryKind::kEndpoint,
                                 /*access_epoch=*/1);
    std::vector<BlockTable> tables{BlockTable::FromBlocks(/*group_id=*/0, {std::move(destination)}, 0)};
    std::vector<BlockTransfer> pairs;
    pairs.push_back(BlockTransfer{.source = std::move(source), .destination = tables[0].Blocks()[0]});
    const auto load = transfers.StartPrefixLoad(std::move(pairs));
    coordinator.Free(tables);
    EXPECT_FALSE(coordinator.ClearDeviceCache()) << "load completion still owns the destination";
    transfers.CompleteLoadBack(load.op_id);
    EXPECT_FALSE(transfers.HasAnyInFlight());
    EXPECT_TRUE(coordinator.GroupPrefixIndex(0).Contains(pool, key));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(key));
    const auto metadata = coordinator.GroupPrefixIndex(0).MetadataFor(pool, location);
    ASSERT_TRUE(metadata);
    EXPECT_EQ(metadata->eviction.boundary_kind, CacheBoundaryKind::kEndpoint);
    EXPECT_EQ(coordinator.Prober().ProbePrefix(hashes).device.num_common_tokens, 2);
    EXPECT_TRUE(coordinator.ClearDeviceCache());
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), 1);
}

TEST(CacheOperationTest, L3StorageRequiresHostCache) {
    SchedulerConfig config;
    config.prefix_granularity = 2;
    config.device_allocator.total_pages = 4;
    config.host_allocator.total_pages = 1;
    config.max_scheduled_tokens = 2;
    config.max_batch_size = 1;
    config.max_resident_requests = config.max_batch_size;
    config.enable_l3_storage = true;
    config.cache_groups.push_back(CacheGroupConfig{
        .group_id = "full",
        .block_granularity = 2,
        .total_pages = 4,
        .attn_kind = AttnKind::kFull,
    });
    SetTestSnapshotPool(config);
    EXPECT_THROW(Scheduler{WithHostPackingFromDevice(std::move(config))}, std::invalid_argument);
}

TEST(CacheOperationTest, L3StorageAcceptsHostCache) {
    SchedulerConfig config;
    config.prefix_granularity = 2;
    config.device_allocator.total_pages = 4;
    config.host_allocator.total_pages = 8;
    config.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
    config.max_scheduled_tokens = 2;
    config.max_batch_size = 1;
    config.max_resident_requests = config.max_batch_size;
    config.enable_l3_storage = true;
    config.cache_groups.push_back(CacheGroupConfig{
        .group_id = "full",
        .block_granularity = 2,
        .total_pages = 4,
        .attn_kind = AttnKind::kFull,
    });
    SetTestSnapshotPool(config);
    config.storage_config = StorageConfig{
        8, 32, 4, 32, 16, 2, 100, 100, StoragePressure{8, 1048576, 1000}, StoragePressure{4, 524288, 500}};
    EXPECT_NO_THROW(Scheduler{WithHostPackingFromDevice(std::move(config))});
}

TEST(CacheOperationTest, HostHitsLoadWithoutKeys) {
    BlockPool device_pool{4, {1}};
    BlockPool host_pool{4, {1}};
    const std::array specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull,
        .cache_blocks_per_lcm_block = 1,
        .block_granularity = 2,
    }};
    CacheCoordinator coordinator = MakeCoordinator(specs, /*prefix_granularity=*/2, device_pool,
                                                   /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                                                   /*snapshot_pool=*/nullptr,
                                                   /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    ASSERT_FALSE(coordinator.Storage().Enabled());

    CacheBlockRef host_block = host_pool.AcquireBlock(/*group_id=*/0);
    ASSERT_TRUE(host_block);
    const CacheKey key{.group_id = 0, .content_hash = ContentHash{"h0"}};
    coordinator.Host().CacheHostBlock(host_block, key, std::nullopt);
    host_block.reset();

    auto probe = coordinator.Prober().ProbePrefix(std::array<std::string, 1>{"h0"});
    EXPECT_EQ(probe.host.num_common_tokens, 2);

    std::vector<BlockTable> tables(1);
    std::vector<GroupDemand> demands{{.table = &tables[0], .extent = DenseGrowth{2}}};
    auto outcome = coordinator.Admit(std::move(probe), demands, RequestProgress{}, /*copy_in_blocks=*/{},
                                     /*copy_in_point=*/std::nullopt,
                                     /*request_access_epoch=*/std::nullopt, /*session_id=*/{}, /*cache_group_id=*/{});
    auto* admission = std::get_if<AdmissionResult>(&outcome);
    ASSERT_NE(admission, nullptr);
    ASSERT_EQ(admission->load_pairs.size(), 1u);
    EXPECT_TRUE(admission->load_pairs[0].key.content_hash.empty());

    TierTransferManager transfers(coordinator);
    LoadBackOperation op = transfers.StartPrefixLoad(std::move(admission->load_pairs));
    EXPECT_EQ(transfers.PrefixLoadStats().ops, 1u);
    EXPECT_EQ(transfers.PrefixLoadStats().blocks, (std::vector<std::uint64_t>{1}));
    transfers.CompleteLoadBack(op.op_id);
}

TEST(CacheOperationTest, ExpandPrefixKeysCoversGroupsAndOffsets) {
    BlockPool device_pool{4, {1}};
    BlockPool host_pool{4, {1}};
    const std::array specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull,
        .cache_blocks_per_lcm_block = 1,
        .block_granularity = 2,
    }};
    CacheCoordinator coordinator = MakeCoordinator(
        specs, /*prefix_granularity=*/4, device_pool, /*enable_l3_storage=*/true, &host_pool, /*disk_pool=*/nullptr,
        /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const std::vector<CacheKey> keys = coordinator.Store().ExpandPrefixKeys(std::array<std::string, 1>{"h0"});
    ASSERT_EQ(keys.size(), 2u);
    EXPECT_EQ(keys[0].content_hash, ContentHash{"h0"});
    EXPECT_EQ(keys[0].page_offset, 0);
    EXPECT_EQ(keys[1].page_offset, 1);
}

TEST(CacheOperationTest, WriteBackBatchCarriesStorageKeys) {
    WriteBackOperation op;
    op.op_id = 3;
    op.transfers = {CacheTransfer{
        .group_id = 0,
        .source_page = 1,
        .destination_page = 11,
        .content_hash = "h0",
        .page_offset = 0,
    }};

    WriteBackBatch batch({op});

    ASSERT_EQ(batch.content_hashes[0], std::vector<std::string>({"h0"}));
    ASSERT_EQ(batch.page_offsets[0], std::vector<std::int32_t>({0}));
}

TEST(CacheOperationTest, AdmissionLoadPairsKeepHostPinnedAfterTableFree) {
    BlockPool device_pool{8, {1}};
    BlockPool host_pool{2, {1}};
    const std::array specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull,
        .cache_blocks_per_lcm_block = 1,
        .block_granularity = 2,
    }};
    CacheCoordinator coordinator = MakeCoordinator(
        specs, /*prefix_granularity=*/2, device_pool, /*enable_l3_storage=*/true, &host_pool, /*disk_pool=*/nullptr,
        /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const CacheKey key_h0{.group_id = 0, .content_hash = ContentHash{"h0"}};
    const CacheKey key_h1{.group_id = 0, .content_hash = ContentHash{"h1"}};
    for (const CacheKey& key : {key_h0, key_h1}) {
        CacheBlockRef host_block = coordinator.Host().AcquireHostBlock(/*group_id=*/0, /*bucket=*/0);
        ASSERT_TRUE(host_block);
        coordinator.Host().CacheHostBlock(host_block, key, std::nullopt);
    }

    auto probe = coordinator.Prober().ProbePrefix(std::array<std::string, 2>{"h0", "h1"});
    ASSERT_EQ(probe.host.num_common_tokens, 4);
    std::vector<BlockTable> tables(1);
    std::vector<GroupDemand> demands{{.table = &tables[0], .extent = DenseGrowth{2}}};
    auto outcome = coordinator.Admit(std::move(probe), demands, RequestProgress{}, /*copy_in_blocks=*/{},
                                     /*copy_in_point=*/std::nullopt,
                                     /*request_access_epoch=*/std::nullopt, /*session_id=*/{}, /*cache_group_id=*/{});
    auto* admission = std::get_if<AdmissionResult>(&outcome);
    ASSERT_NE(admission, nullptr);
    ASSERT_FALSE(admission->load_pairs.empty());
    EXPECT_EQ(coordinator.Host().NumPinnedHostCachedBlocks(), 2);

    coordinator.Free(tables);
    EXPECT_EQ(coordinator.Host().NumPinnedHostCachedBlocks(), 2)
        << "Host sources in load_pairs stay pinned after Free(tables); retry must reset admission";
    outcome = AdmissionShortfall{};
    EXPECT_EQ(coordinator.Host().NumPinnedHostCachedBlocks(), 0);
}

class AsyncStorageTransactionTest : public ::testing::Test {
protected:
    BlockPool device{16, {1}};
    BlockPool host{4, {1}};
    std::array<CacheGroupSpec, 1> specs{
        {CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2}}};
    CacheCoordinator coordinator{MakeCoordinator(specs, 2, device, true, &host, /*disk_pool=*/nullptr, nullptr, true,
                                                 /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0)};
    StorageTransferManager storage{coordinator,
                                   StorageConfig{4, 16, 4, 3, 32, 2, 100, 100, {8, 1048576, 1000}, {4, 524288, 500}}};
    std::vector<std::string> hashes{"h0", "h1", "h2"};
    CacheKey key(const std::string& hash) { return CacheKey{.group_id = 0, .content_hash = ContentHash{hash}}; }
};

class AsyncStorageTailTest : public ::testing::Test {
protected:
    BlockPool device{64, {2, 2, 1}};
    BlockPool host{64, {2, 2, 1}};
    std::array<CacheGroupSpec, 3> specs{
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2, .shard_count = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = 4,
                       .cache_blocks_per_lcm_block = 2,
                       .block_granularity = 2,
                       .shard_count = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0}};
    CacheCoordinator coordinator{MakeCoordinator(specs, 4, device, true, &host, /*disk_pool=*/nullptr, nullptr, true,
                                                 /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0)};
    StorageTransferManager storage{coordinator,
                                   StorageConfig{4, 64, 32, 16, 64, 1, 100, 100, {8, 1048576, 1000}, {4, 524288, 500}}};
    std::vector<std::int32_t> tokens{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
    std::vector<std::string> hashes{
        HashPrefixPage(std::span{tokens}.first(4), ""),
        HashPrefixPage(std::span{tokens}.subspan(4, 4), HashPrefixPage(std::span{tokens}.first(4), ""))};

    PromptPrefix prompt(std::int32_t bound, bool include_tail) const {
        PromptPrefix result{.prefix_hashes = std::span{hashes}.first(bound / 4), .tokens = tokens, .max_tokens = bound};
        if (include_tail && bound % 4 != 0) {
            const ContentHash prior =
                result.prefix_hashes.empty() ? ContentHash{} : ContentHash{result.prefix_hashes.back()};
            result.tail =
                TailPublication{.tail_tokens = bound % 4,
                                .hash = HashPrefixPage(std::span{tokens}.subspan(bound / 4 * 4, bound % 4), prior)};
        }
        return result;
    }
};

TEST_F(AsyncStorageTailTest, RetiredGetPublishesTailForOrdinaryMatching) {
    const auto prefix = prompt(11, true);
    const auto query = coordinator.Storage().MissingStorageKeys(prefix, 64);
    ASSERT_EQ(query.max_tokens, 11);
    ASSERT_EQ(coordinator.NumTailEntries(), 0u);
    StorageLease read = storage.StartRead(prefix, query.keys);
    ASSERT_TRUE(read);
    const auto id = read.OperationId();
    const auto commands = storage.TakeCommands();
    ASSERT_EQ(commands.size(), 1u);
    const auto& op = std::get<StorageGetOperation>(commands[0]);
    // Six full-history blocks, the two SWA lookback blocks and one state.
    ASSERT_EQ(op.keys.size(), 9u);
    EXPECT_EQ(coordinator.Prober().ProbePromptPrefix(prompt(11, false)).host.num_common_tokens, 0);
    storage.Complete(cache::StorageDone{id, std::vector<std::uint8_t>(9, 1), true, std::vector<std::uint8_t>(9, 0)});
    const auto ordinary = coordinator.Prober().ProbePromptPrefix(prompt(11, false));
    ASSERT_EQ(ordinary.host.num_common_tokens, 11);
    ASSERT_TRUE(ordinary.host.tail);
    EXPECT_EQ(ordinary.host.tail->hash, prefix.tail->hash);
    EXPECT_EQ(coordinator.NumTailEntries(), 1u);
    for (std::size_t i = 0; i < op.keys.size(); ++i) {
        const auto& key = op.keys[i];
        if (key.group_id == 2 || key.content_hash != prefix.tail->hash) continue;
        const auto block = coordinator.Store().AcquireHostCachedBlock(key);
        ASSERT_TRUE(block);
        EXPECT_EQ(coordinator.Allocator(key.group_id).BucketOf(block->Location()), key.page_offset % 2);
    }
    read.reset();
    EXPECT_EQ(storage.NumHeldBlocks(), 0u);
}

TEST_F(AsyncStorageTailTest, QueryHitTokensCountEachGroupsActualTailSpan) {
    auto missing = coordinator.Storage().MissingStorageKeys(prompt(3, true), 64);
    ASSERT_EQ(missing.keys.size(), 5u);
    auto query = storage.StartQuery(std::move(missing.keys), std::move(missing.key_tokens));
    ASSERT_TRUE(query);
    storage.TakeCommands();
    storage.Complete(cache::StorageDone{query.OperationId(), {1, 1, 1, 1, 1}, true, {0, 0, 0, 0, 0}});
    EXPECT_EQ(storage.RecordQueryHits(query.OperationId()).size(), 5u);
    // Full history and SWA each cover 2 + 1 tokens; the state covers all three.
    EXPECT_EQ(storage.QueryHitTokens(), 9u);
}

TEST_F(AsyncStorageTailTest, FirstPageTailNeedsNoFullPageHash) {
    const auto prefix = prompt(3, true);
    const auto query = coordinator.Storage().MissingStorageKeys(prefix, 64);
    ASSERT_EQ(query.max_tokens, 3);
    ASSERT_TRUE(prefix.prefix_hashes.empty());
    const StorageLease read = storage.StartRead(prefix, query.keys);
    ASSERT_TRUE(read);
    const auto op = std::get<StorageGetOperation>(storage.TakeCommands()[0]);
    storage.Complete(cache::StorageDone{read.OperationId(), std::vector<std::uint8_t>(op.keys.size(), 1), true,
                                        std::vector<std::uint8_t>(op.keys.size(), 0)});
    EXPECT_EQ(coordinator.Prober().ProbePromptPrefix(prompt(3, false)).host.num_common_tokens, 3);
}

TEST_F(AsyncStorageTailTest, QueryBudgetKeepsTailGroupsTogether) {
    const auto prefix = prompt(11, true);
    // The tail needs nine objects, while the preceding aligned boundary
    // needs seven. Eight credits must not include a partial tail group set.
    const auto query = coordinator.Storage().MissingStorageKeys(prefix, 8);
    EXPECT_EQ(query.max_tokens, 8);
    EXPECT_EQ(query.keys.size(), 7u);
    EXPECT_TRUE(
        std::ranges::none_of(query.keys, [&](const auto& key) { return key.content_hash == prefix.tail->hash; }));
}

TEST_F(AsyncStorageTailTest, QueryBudgetPrioritizesTheCompleteTail) {
    const auto prefix = prompt(11, true);
    const auto query = coordinator.Storage().MissingStorageKeys(prefix, 12);
    EXPECT_EQ(query.max_tokens, 11);
    EXPECT_LE(query.keys.size(), 12u);
    const auto reservation = coordinator.Storage().ReserveStoragePrefix(prefix, query.keys, 9);
    ASSERT_TRUE(reservation.tail);
    EXPECT_EQ(reservation.tail->hash, prefix.tail->hash);
    EXPECT_EQ(reservation.blocks.size(), 9u);
}

TEST_F(AsyncStorageTailTest, HostBudgetRetriesTheImmediatelyPrecedingAlignedBoundary) {
    const auto prefix = prompt(11, true);
    const auto query = coordinator.Storage().MissingStorageKeys(prefix, 64);
    const auto reservation = coordinator.Storage().ReserveStoragePrefix(prefix, query.keys, 8);
    // T=11 needs nine references; T=8 needs seven. Subtracting a full
    // prefix granularity from 11 would incorrectly skip this boundary.
    EXPECT_EQ(reservation.blocks.size(), 7u);
    EXPECT_FALSE(reservation.tail);
    EXPECT_EQ(std::ranges::count_if(reservation.keys, [](const auto& key) { return key.group_id == 2; }), 1);
    EXPECT_TRUE(
        std::ranges::none_of(reservation.keys, [&](const auto& key) { return key.content_hash == prefix.tail->hash; }));
}

TEST_F(AsyncStorageTailTest, PartialGetCannotResumeWithoutItsExactState) {
    const auto prefix = prompt(11, true);
    const auto query = coordinator.Storage().MissingStorageKeys(prefix, 64);
    const StorageLease read = storage.StartRead(prefix, query.keys);
    ASSERT_TRUE(read);
    const auto op = std::get<StorageGetOperation>(storage.TakeCommands()[0]);
    std::vector<std::uint8_t> success, failures;
    for (const auto& key : op.keys) {
        success.push_back(key.group_id != 2);
        failures.push_back(key.group_id == 2);
    }
    storage.Complete(cache::StorageDone{read.OperationId(), success, true, failures});
    EXPECT_EQ(coordinator.Prober().ProbePromptPrefix(prompt(11, false)).host.num_common_tokens, 0);
    EXPECT_EQ(coordinator.NumTailEntries(), 1u);
}

TEST_F(AsyncStorageTailTest, DetachedGetNeverPublishesTail) {
    const auto prefix = prompt(11, true);
    const auto query = coordinator.Storage().MissingStorageKeys(prefix, 64);
    StorageLease read = storage.StartRead(prefix, query.keys);
    ASSERT_TRUE(read);
    const auto id = read.OperationId();
    const auto op = std::get<StorageGetOperation>(storage.TakeCommands()[0]);
    read.reset();
    storage.Complete(cache::StorageDone{id, std::vector<std::uint8_t>(op.keys.size(), 1), true,
                                        std::vector<std::uint8_t>(op.keys.size(), 0)});
    EXPECT_EQ(coordinator.NumTailEntries(), 0u);
    EXPECT_EQ(coordinator.Host().NumHostCachedBlocks(), 0);
    EXPECT_EQ(storage.NumHeldBlocks(), 0u);
}

TEST_F(AsyncStorageTailTest, KnownTailBelowTheRequestBoundCanBeRestored) {
    const auto known = prompt(7, true);
    auto state = coordinator.Host().AcquireHostBlock(2, 0);
    ASSERT_TRUE(state);
    coordinator.Host().CacheHostBlock(state, {.group_id = 2, .content_hash = known.tail->hash}, std::nullopt);
    coordinator.Host().CacheHostTail(ContentHash{hashes[0]}, *known.tail);
    state.reset();
    const auto longer = prompt(11, true);
    const auto query = coordinator.Storage().MissingStorageKeys(longer, 64);
    std::vector<CacheKey> hits;
    for (const auto& key : query.keys) {
        if ((key.group_id == 0 && key.content_hash == ContentHash{hashes[0]}) || key.content_hash == known.tail->hash) {
            hits.push_back(key);
        }
    }
    const StorageLease read = storage.StartRead(longer, hits);
    ASSERT_TRUE(read);
    const auto op = std::get<StorageGetOperation>(storage.TakeCommands()[0]);
    ASSERT_EQ(op.keys.size(), 6u);
    EXPECT_EQ(storage.NumHeldBlocks(), 6u) << "only new GET destinations hold I/O credits";
    storage.Complete(
        cache::StorageDone{read.OperationId(), std::vector<std::uint8_t>(6, 1), true, std::vector<std::uint8_t>(6, 0)});
    EXPECT_EQ(coordinator.Prober().ProbePromptPrefix(prompt(11, false)).host.num_common_tokens, 7);
}

TEST_F(AsyncStorageTailTest, DifferentTokensUnderTheSamePriorDoNotQueryTheKnownTail) {
    const auto known = prompt(7, true);
    auto state = coordinator.Host().AcquireHostBlock(2, 0);
    coordinator.Host().CacheHostBlock(state, {.group_id = 2, .content_hash = known.tail->hash}, std::nullopt);
    coordinator.Host().CacheHostTail(ContentHash{hashes[0]}, *known.tail);
    tokens[6] = 100;
    const auto query = coordinator.Storage().MissingStorageKeys(prompt(7, true), 64);
    EXPECT_TRUE(
        std::ranges::none_of(query.keys, [&](const auto& key) { return key.content_hash == known.tail->hash; }));
    EXPECT_EQ(coordinator.Prober().ProbePromptPrefix(prompt(7, false)).host.num_common_tokens, 0);
}

TEST_F(AsyncStorageTailTest, UnknownRetirementDoesNotPublishTailMetadata) {
    const auto prefix = prompt(11, true);
    const auto query = coordinator.Storage().MissingStorageKeys(prefix, 64);
    const StorageLease read = storage.StartRead(prefix, query.keys);
    ASSERT_TRUE(read);
    const auto op = std::get<StorageGetOperation>(storage.TakeCommands()[0]);
    storage.Complete(cache::StorageDone{read.OperationId(), std::vector<std::uint8_t>(op.keys.size(), 1), false,
                                        std::vector<std::uint8_t>(op.keys.size(), 0)});
    EXPECT_EQ(coordinator.NumTailEntries(), 0u);
    EXPECT_EQ(coordinator.Host().NumHostCachedBlocks(), 0);
    EXPECT_EQ(storage.NumQuarantined(), 1u);
    EXPECT_EQ(storage.NumHeldBlocks(), op.keys.size());
}

TEST_F(AsyncStorageTransactionTest, ReadReservesHostWithoutDeviceAllocation) {
    StorageLease read = storage.StartRead(StoragePrompt(hashes, 2), coordinator.Store().ExpandPrefixKeys(hashes));
    ASSERT_TRUE(read);
    EXPECT_EQ(storage.NumHeldBlocks(), 3u);
    EXPECT_EQ(device.NumEmptyLcmBlocks(), 16);
    EXPECT_EQ(coordinator.Prober().ProbePrefix(hashes).host.num_common_tokens, 0);
    storage.TakeCommands();
    storage.Complete(cache::StorageDone{read.OperationId(), {1, 1, 1}, true, {0, 0, 0}});
    EXPECT_EQ(coordinator.Prober().ProbePrefix(hashes).host.num_common_tokens, 6);
    read.reset();
    EXPECT_EQ(storage.NumHeldBlocks(), 0u);
}

TEST_F(AsyncStorageTransactionTest, PartialGetPublishesOnlyCompleteObjects) {
    StorageLease read = storage.StartRead(StoragePrompt(hashes, 2), coordinator.Store().ExpandPrefixKeys(hashes));
    storage.TakeCommands();
    storage.Complete(cache::StorageDone{read.OperationId(), {1, 0, 1}, true, {0, 1, 0}});
    EXPECT_EQ(coordinator.Prober().ProbePrefix(hashes).host.num_common_tokens, 2);
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(key("h1")));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(key("h2")));
    read.reset();
    EXPECT_EQ(storage.NumHeldBlocks(), 0u);
}

TEST_F(AsyncStorageTransactionTest, UnknownRetirementKeepsTargetsQuarantined) {
    StorageLease read = storage.StartRead(StoragePrompt(hashes, 2), coordinator.Store().ExpandPrefixKeys(hashes));
    storage.TakeCommands();
    storage.Complete(cache::StorageDone{read.OperationId(), {0, 0, 0}, false, {0, 0, 0}});
    read.reset();
    EXPECT_EQ(storage.NumHeldBlocks(), 3u);
    EXPECT_EQ(storage.NumQuarantined(), 1u);
    EXPECT_EQ(coordinator.Prober().ProbePrefix(hashes).host.num_common_tokens, 0);
    EXPECT_THROW(storage.ClearMetadata(), std::logic_error);
}

TEST_F(AsyncStorageTransactionTest, CancellationBeforeDispatchReleasesReservation) {
    StorageLease read = storage.StartRead(StoragePrompt(hashes, 2), coordinator.Store().ExpandPrefixKeys(hashes));
    read.reset();
    EXPECT_TRUE(storage.TakeCommands().empty());
    EXPECT_FALSE(storage.HasPending());
    EXPECT_EQ(host.NumEmptyLcmBlocks(), 4);
}

TEST_F(AsyncStorageTransactionTest, ValidatesTokenSpansOnlyForQueriesThatCanStart) {
    EXPECT_FALSE(storage.StartQuery({}, {2}));
    EXPECT_THROW(storage.StartQuery({key("h0")}, {}), std::runtime_error);
    EXPECT_TRUE(storage.TakeCommands().empty());
    EXPECT_FALSE(storage.HasPending());
}

// Whoever holds the lease holds the operation: a move hands it on without
// detaching, and assigning over a live lease detaches the operation it held.
TEST_F(AsyncStorageTransactionTest, MovingALeaseHandsTheOperationOn) {
    StorageLease query = storage.StartQuery(std::vector<CacheKey>{key("h0")}, {2});
    ASSERT_TRUE(query);
    const std::uint64_t query_id = query.OperationId();
    StorageLease held = std::move(query);
    // NOLINTNEXTLINE(bugprone-use-after-move): checks the moved-from state
    EXPECT_FALSE(query);
    EXPECT_EQ(held.OperationId(), query_id);
    EXPECT_EQ(storage.NumOperations(), 1u) << "the move detached nothing";
    const auto issued = storage.TakeCommands();
    ASSERT_EQ(issued.size(), 1u);
    ASSERT_TRUE(std::holds_alternative<StorageQueryOperation>(issued[0]));

    StorageLease read = storage.StartRead(StoragePrompt(hashes, 2), coordinator.Store().ExpandPrefixKeys(hashes));
    ASSERT_TRUE(read);
    const std::uint64_t read_id = read.OperationId();
    EXPECT_EQ(storage.NumHeldBlocks(), 3u);
    held = std::move(read);
    EXPECT_EQ(held.OperationId(), read_id);
    // The issued query is cancelled; the GET, still queued, stays.
    const auto commands = storage.TakeCommands();
    ASSERT_EQ(commands.size(), 2u);
    EXPECT_EQ(std::get<StorageGetOperation>(commands[0]).op_id, read_id);
    EXPECT_EQ(std::get<StorageCancelOperation>(commands[1]).op_id, query_id);
    EXPECT_EQ(storage.NumHeldBlocks(), 3u);
    { const StorageLease last = std::move(held); }
    // Leaving scope detaches the issued GET as reset() would: it is
    // cancelled and keeps its destinations until the runtime retires it.
    const auto cancel = storage.TakeCommands();
    ASSERT_EQ(cancel.size(), 1u);
    EXPECT_EQ(std::get<StorageCancelOperation>(cancel[0]).op_id, read_id);
    EXPECT_EQ(storage.NumHeldBlocks(), 3u);
    storage.Complete(cache::StorageDone{read_id, {1, 1, 1}, true, {0, 0, 0}});
    EXPECT_EQ(storage.NumHeldBlocks(), 0u);
    EXPECT_EQ(coordinator.Prober().ProbePrefix(hashes).host.num_common_tokens, 0) << "a detached GET publishes nothing";
}

TEST_F(AsyncStorageTransactionTest, HostPublicationDoesNotProveRemoteExistence) {
    auto ref = host.AcquireBlock(0);
    coordinator.Host().CacheHostBlock(ref, key("h0"), std::nullopt);
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(key("h0")));
    EXPECT_EQ(storage.NumOperations(), 0u);
    EXPECT_TRUE(storage.TakeCommands().empty());
}

TEST_F(AsyncStorageTransactionTest, PutPinsOnlyAtDispatchAndFailureKeepsL2) {
    auto ref = host.AcquireBlock(0);
    coordinator.Host().CacheHostBlock(ref, key("h0"), std::nullopt);
    ref.reset();
    storage.QueueBackups(std::array{key("h0")});
    EXPECT_EQ(storage.NumHeldBlocks(), 0u);
    storage.StartBackups();
    auto commands = storage.TakeCommands();
    ASSERT_EQ(commands.size(), 1u);
    EXPECT_TRUE(std::holds_alternative<StoragePutOperation>(commands[0]));
    EXPECT_EQ(storage.NumHeldBlocks(), 1u);
    storage.Complete(cache::StorageDone{std::get<StoragePutOperation>(commands[0]).op_id, {0}, true, {0}});
    EXPECT_EQ(storage.NumHeldBlocks(), 0u);
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(key("h0")));
}

TEST_F(AsyncStorageTransactionTest, SlowBackupsLeaveHostCreditsForAnUnrelatedRead) {
    StorageTransferManager transfers{
        coordinator, StorageConfig{4, 16, 4, 16, 32, 2, 100, 100, {8, 1048576, 1000}, {4, 524288, 500}}};
    std::vector<CacheKey> backup_keys;
    for (int i = 0; i < 4; ++i) {
        auto ref = host.AcquireBlock(0);
        auto cache_key = key("backup" + std::to_string(i));
        coordinator.Host().CacheHostBlock(ref, cache_key, std::nullopt);
        backup_keys.push_back(cache_key);
    }
    transfers.QueueBackups(backup_keys);
    transfers.StartBackups();
    const auto puts = transfers.TakeCommands();
    ASSERT_EQ(puts.size(), 1u);
    ASSERT_TRUE(std::holds_alternative<StoragePutOperation>(puts[0]));
    // The PUT remains in flight while a different prefix needs Host targets.
    StorageLease read = transfers.StartRead(StoragePrompt(hashes, 2), coordinator.Store().ExpandPrefixKeys(hashes));
    ASSERT_TRUE(read);
    const auto gets = transfers.TakeCommands();
    ASSERT_EQ(gets.size(), 1u);
    EXPECT_EQ(std::get<StorageGetOperation>(gets[0]).keys.size(), 2u);
    EXPECT_EQ(transfers.NumHeldBlocks(), 4u);
    transfers.Complete(cache::StorageDone{read.OperationId(), {1, 1}, true, {0, 0}});
    read.reset();
    EXPECT_EQ(coordinator.Prober().ProbePrefix(hashes).host.num_common_tokens, 4);
    EXPECT_EQ(transfers.NumHeldBlocks(), std::get<StoragePutOperation>(puts[0]).keys.size());
    transfers.Complete(
        cache::StorageDone{std::get<StoragePutOperation>(puts[0]).op_id,
                           std::vector<std::uint8_t>(std::get<StoragePutOperation>(puts[0]).keys.size(), 1), true,
                           std::vector<std::uint8_t>(std::get<StoragePutOperation>(puts[0]).keys.size(), 0)});
    EXPECT_EQ(transfers.NumHeldBlocks(), 0u);
    transfers.StartBackups();
    EXPECT_TRUE(transfers.TakeCommands().empty());
    EXPECT_EQ(transfers.NumUnavailableDroppedBackups(), 2u)
        << "the unrelated read evicted the nonowning queued sources";
    EXPECT_EQ(transfers.NumBackupCandidates(), 0u);
}

TEST_F(AsyncStorageTransactionTest, TemporaryWriteCreditExhaustionRetainsResidentCandidates) {
    for (const auto& hash : hashes) {
        auto ref = host.AcquireBlock(0);
        coordinator.Host().CacheHostBlock(ref, key(hash), std::nullopt);
    }
    storage.QueueBackups(coordinator.Store().ExpandPrefixKeys(hashes));
    storage.StartBackups();
    auto commands = storage.TakeCommands();
    ASSERT_EQ(commands.size(), 1u);
    ASSERT_EQ(std::get<StoragePutOperation>(commands[0]).keys.size(), 2u);
    const auto first = std::get<StoragePutOperation>(commands[0]).op_id;
    for (int round = 0; round < 3; ++round) {
        storage.StartBackups();
        EXPECT_TRUE(storage.TakeCommands().empty());
        EXPECT_EQ(storage.NumBackupCandidates(), 1u);
        EXPECT_EQ(storage.NumHeldBlocks(), 2u);
    }
    storage.Complete(cache::StorageDone{first, {1, 1}, true, {0, 0}});
    storage.StartBackups();
    commands = storage.TakeCommands();
    ASSERT_EQ(commands.size(), 1u);
    EXPECT_EQ(std::get<StoragePutOperation>(commands[0]).keys, std::vector<CacheKey>{key("h2")});
    EXPECT_EQ(storage.NumBackupCandidates(), 0u);
    storage.Complete(cache::StorageDone{std::get<StoragePutOperation>(commands[0]).op_id, {1}, true, {0}});
    EXPECT_EQ(storage.NumHeldBlocks(), 0u);
    EXPECT_EQ(coordinator.Prober().ProbePrefix(hashes).host.num_common_tokens, 6);
}

TEST_F(AsyncStorageTransactionTest, ReadCreditsDelayBackupsWithoutDroppingCandidates) {
    StorageLease read = storage.StartRead(StoragePrompt(hashes, 2), coordinator.Store().ExpandPrefixKeys(hashes));
    storage.TakeCommands();
    storage.Complete(cache::StorageDone{read.OperationId(), {1, 1, 1}, true, {0, 0, 0}});
    storage.QueueBackups(coordinator.Store().ExpandPrefixKeys(hashes));
    storage.StartBackups();
    auto commands = storage.TakeCommands();
    ASSERT_EQ(commands.size(), 1u);
    ASSERT_EQ(std::get<StoragePutOperation>(commands[0]).keys.size(), 1u);
    storage.StartBackups();
    EXPECT_EQ(storage.NumBackupCandidates(), 2u);
    EXPECT_EQ(storage.NumHeldBlocks(), 4u);
    storage.Complete(cache::StorageDone{std::get<StoragePutOperation>(commands[0]).op_id, {1}, true, {0}});
    read.reset();
    storage.StartBackups();
    commands = storage.TakeCommands();
    ASSERT_EQ(commands.size(), 1u);
    EXPECT_EQ(std::get<StoragePutOperation>(commands[0]).keys.size(), 2u);
    EXPECT_EQ(storage.NumBackupCandidates(), 0u);
}

TEST_F(AsyncStorageTransactionTest, BackupQueueIsBoundedAndCleanupCountsOnlyQueuedCandidates) {
    storage.QueueBackups(std::array{key("h0"), key("h1"), key("h2"), key("h3")});
    EXPECT_EQ(storage.NumBackupCandidates(), 3u);
    EXPECT_EQ(storage.NumOverflowDroppedBackups(), 1u);
    EXPECT_EQ(storage.NumHeldBlocks(), 0u);
    storage.DropBackups();
    storage.DropBackups();
    EXPECT_EQ(storage.NumCleanupDroppedBackups(), 3u);
    EXPECT_EQ(storage.NumBackupCandidates(), 0u);
    storage.QueueBackups(std::array{key("h0")});
    storage.ClearMetadata();
    EXPECT_EQ(storage.NumCleanupDroppedBackups(), 4u);
    EXPECT_EQ(storage.NumOverflowDroppedBackups(), 1u);
    EXPECT_EQ(storage.NumPressureDroppedBackups(), 0u);
}

TEST_F(AsyncStorageTransactionTest, SlowBackupsLeaveOperationCreditsForQueries) {
    StorageTransferManager transfers{
        coordinator, StorageConfig{4, 16, 16, 16, 32, 2, 100, 100, {8, 1048576, 1000}, {4, 524288, 500}}};
    for (int i = 0; i < 4; ++i) {
        auto ref = host.AcquireBlock(0);
        const auto cache_key = key("backup" + std::to_string(i));
        coordinator.Host().CacheHostBlock(ref, cache_key, std::nullopt);
        ref.reset();
        transfers.QueueBackups(std::array{cache_key});
        transfers.StartBackups();
        transfers.TakeCommands();
    }
    const StorageLease query = transfers.StartQuery(coordinator.Store().ExpandPrefixKeys(hashes), {2, 2, 2});
    EXPECT_TRUE(query);
    EXPECT_LE(transfers.NumHeldBlocks(), 2u);
}

TEST_F(AsyncStorageTransactionTest, AOneCreditBudgetStillAllowsReads) {
    StorageTransferManager transfers{
        coordinator, StorageConfig{1, 16, 1, 16, 32, 2, 100, 100, {8, 1048576, 1000}, {4, 524288, 500}}};
    auto ref = host.AcquireBlock(0);
    coordinator.Host().CacheHostBlock(ref, key("backup"), std::nullopt);
    ref.reset();
    transfers.QueueBackups(std::array{key("backup")});
    transfers.StartBackups();
    EXPECT_TRUE(transfers.TakeCommands().empty());
    EXPECT_EQ(transfers.NumHeldBlocks(), 0u);
    EXPECT_EQ(transfers.NumBackupCandidates(), 0u);
    EXPECT_EQ(transfers.NumDisabledDroppedBackups(), 1u);
    StorageLease query = transfers.StartQuery(coordinator.Store().ExpandPrefixKeys(hashes), {2, 2, 2});
    ASSERT_TRUE(query);
    transfers.Complete(cache::StorageDone{query.OperationId(), {1, 1, 1}, true, {0, 0, 0}});
    query.reset();
    EXPECT_TRUE(transfers.StartRead(StoragePrompt(hashes, 2), coordinator.Store().ExpandPrefixKeys(hashes)));
}

TEST_F(AsyncStorageTransactionTest, EitherZeroWriteBudgetRejectsCandidatesImmediately) {
    for (const auto& [operations, blocks] : std::array{std::pair{1, 4}, std::pair{4, 1}}) {
        StorageTransferManager transfers{
            coordinator,
            StorageConfig{operations, 16, blocks, 3, 32, 2, 100, 100, {8, 1048576, 1000}, {4, 524288, 500}}};
        transfers.QueueBackups(coordinator.Store().ExpandPrefixKeys(hashes));
        transfers.StartBackups();
        EXPECT_EQ(transfers.NumBackupCandidates(), 0u);
        EXPECT_EQ(transfers.NumDisabledDroppedBackups(), 3u);
        EXPECT_EQ(transfers.NumHeldBlocks(), 0u);
        EXPECT_TRUE(transfers.TakeCommands().empty());
    }
}

TEST_F(AsyncStorageTransactionTest, PressureGateDropsBackupsAndRequiresAllLowWatermarks) {
    auto ref = host.AcquireBlock(0);
    coordinator.Host().CacheHostBlock(ref, key("backup"), std::nullopt);
    ref.reset();
    storage.QueueBackups(std::array{key("backup")});
    storage.UpdatePressure({8, 0, 0});
    EXPECT_TRUE(storage.PressureGateClosed());
    EXPECT_EQ(storage.NumBackupCandidates(), 0u);
    storage.QueueBackups(std::array{key("backup")});
    storage.StartBackups();
    EXPECT_EQ(storage.NumPressureDroppedBackups(), 2u);
    EXPECT_FALSE(storage.StartQuery(coordinator.Store().ExpandPrefixKeys(hashes), {2, 2, 2}));
    EXPECT_FALSE(storage.StartRead(StoragePrompt(hashes, 2), coordinator.Store().ExpandPrefixKeys(hashes)));
    EXPECT_EQ(storage.NumHeldBlocks(), 0u);
    EXPECT_TRUE(storage.TakeCommands().empty());
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(key("backup")));
    for (const auto pressure :
         std::array{StoragePressure{5, 0, 0}, StoragePressure{0, 524289, 0}, StoragePressure{0, 0, 501}}) {
        storage.UpdatePressure(pressure);
        EXPECT_TRUE(storage.PressureGateClosed());
    }
    storage.UpdatePressure({4, 524288, 500});
    EXPECT_FALSE(storage.PressureGateClosed());
    storage.StartBackups();
    EXPECT_TRUE(storage.TakeCommands().empty()) << "dropped backups must not burst on recovery";
    EXPECT_TRUE(storage.StartQuery(coordinator.Store().ExpandPrefixKeys(hashes), {2, 2, 2}));
}

TEST_F(AsyncStorageTransactionTest, QueuedBytesAndStalledNativeWorkCanClosePressureGate) {
    for (const auto pressure : std::array{StoragePressure{0, 1048576, 0}, StoragePressure{0, 0, 1000}}) {
        storage.UpdatePressure(pressure);
        EXPECT_TRUE(storage.PressureGateClosed());
        storage.UpdatePressure({0, 0, 0});
        EXPECT_FALSE(storage.PressureGateClosed());
    }
}

TEST_F(AsyncStorageTransactionTest, PressureDoesNotRetireActiveReadOrPreventItsPublication) {
    StorageLease read = storage.StartRead(StoragePrompt(hashes, 2), coordinator.Store().ExpandPrefixKeys(hashes));
    storage.TakeCommands();
    storage.UpdatePressure({0, 0, 1000});
    EXPECT_EQ(storage.NumHeldBlocks(), 3u);
    EXPECT_TRUE(storage.TakeCommands().empty());
    storage.Complete(cache::StorageDone{read.OperationId(), {1, 1, 1}, true, {0, 0, 0}});
    EXPECT_EQ(coordinator.Prober().ProbePrefix(hashes).host.num_common_tokens, 6);
    EXPECT_EQ(storage.NumHeldBlocks(), 3u) << "Ready data still holds its references";
    read.reset();
    EXPECT_EQ(storage.NumHeldBlocks(), 0u);
}

TEST_F(AsyncStorageTransactionTest, PressureRecoveryCannotClearQuarantine) {
    const StorageLease read = storage.StartRead(StoragePrompt(hashes, 2), coordinator.Store().ExpandPrefixKeys(hashes));
    storage.TakeCommands();
    storage.UpdatePressure({0, 0, 1000});
    storage.Complete(cache::StorageDone{read.OperationId(), {0, 0, 0}, false, {0, 0, 0}});
    storage.UpdatePressure({0, 0, 0});
    EXPECT_FALSE(storage.PressureGateClosed());
    EXPECT_FALSE(storage.CanStart());
    EXPECT_EQ(storage.NumHeldBlocks(), 3u);
    EXPECT_EQ(storage.NumQuarantined(), 1u);
}

TEST_F(AsyncStorageTransactionTest, HostCreditExhaustionRejectsQueryBeforeBackendWork) {
    hashes.push_back("h3");
    const StorageLease read = storage.StartRead(StoragePrompt(hashes, 2), coordinator.Store().ExpandPrefixKeys(hashes));
    ASSERT_TRUE(read);
    ASSERT_EQ(storage.NumHeldBlocks(), 4u);
    EXPECT_FALSE(storage.StartQuery(std::vector<CacheKey>{key("new")}, {2}));
}

TEST_F(AsyncStorageTransactionTest, NegativeMetadataRemainsBoundedAfterRetirement) {
    for (int i = 0; i < 20; ++i) {
        std::vector<std::string> unique{std::to_string(i)};
        StorageLease read = storage.StartRead(StoragePrompt(unique, 2), coordinator.Store().ExpandPrefixKeys(unique));
        storage.TakeCommands();
        storage.Complete(cache::StorageDone{read.OperationId(), {0}, true, {1}});
        read.reset();
    }
    EXPECT_EQ(storage.NumNegativeKeys(), 3u);
    EXPECT_FALSE(storage.HasPending());
    EXPECT_EQ(host.NumEmptyLcmBlocks(), 4);
}

TEST(CacheOperationTest, ShardedL3PartialReadUsesOrdinaryOwnerPreservingAdmission) {
    for (const std::int32_t shards : {2, 4}) {
        SCOPED_TRACE(shards);
        BlockPool device{16, {4, 1}};
        BlockPool host{16, {4, 1}};
        const std::array specs{
            CacheGroupSpec{.attn_kind = AttnKind::kFull,
                           .cache_blocks_per_lcm_block = 4,
                           .block_granularity = 2,
                           .shard_count = shards},
            CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        };
        auto coordinator = MakeCoordinator(specs, 4, device, true, &host, /*disk_pool=*/nullptr, nullptr, true,
                                           /*write_back_evictions=*/false,
                                           /*checkpoint_retention_requests=*/0);
        StorageTransferManager storage{
            coordinator, StorageConfig{4, 32, 16, 16, 32, 1, 100, 100, {8, 1048576, 1000}, {4, 524288, 500}}};
        const std::array<std::string, 3> hashes{"h0", "h1", "h2"};
        StorageLease read = storage.StartRead(StoragePrompt(hashes, 4), coordinator.Store().ExpandPrefixKeys(hashes));
        ASSERT_TRUE(read);
        const auto commands = storage.TakeCommands();
        ASSERT_EQ(commands.size(), 1u);
        const auto& get = std::get<StorageGetOperation>(commands[0]);
        ASSERT_EQ(get.keys.size(), 9u);
        EXPECT_EQ(device.NumEmptyLcmBlocks(), 16) << "L3 reads hold no Device capacity";
        std::vector<std::uint8_t> successes;
        std::vector<std::uint8_t> failures;
        for (std::size_t i = 0; i < get.keys.size(); ++i) {
            const auto& key = get.keys[i];
            const auto page = std::find(hashes.begin(), hashes.end(), key.content_hash.ToString()) - hashes.begin();
            const auto bucket = key.group_id == 0 ? (page * 2 + key.page_offset) % shards : 0;
            EXPECT_EQ((get.host_blocks[i] - 1) % specs[key.group_id].shard_count, bucket);
            successes.push_back(key.content_hash != ContentHash{"h2"});
            failures.push_back(key.content_hash == ContentHash{"h2"});
        }
        storage.Complete(cache::StorageDone{read.OperationId(), successes, true, failures});
        EXPECT_EQ(coordinator.Prober().ProbePrefix(hashes).host.num_common_tokens, 8);
        EXPECT_EQ(coordinator.Host().NumPinnedHostCachedBlocks(), 6);
        std::vector<BlockTable> tables(2);
        std::vector<GroupDemand> demands{
            {.table = &tables[0], .extent = DenseGrowth{12}},
            {.table = &tables[1], .extent = DenseGrowth{12}},
        };
        auto outcome =
            coordinator.Admit(coordinator.Prober().ProbePrefix(hashes), demands, RequestProgress{},
                              /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt,
                              /*request_access_epoch=*/std::nullopt, /*session_id=*/{}, /*cache_group_id=*/{});
        auto* admission = std::get_if<AdmissionResult>(&outcome);
        ASSERT_NE(admission, nullptr);
        EXPECT_EQ(admission->host_prefix_tokens, 8);
        ASSERT_EQ(admission->load_pairs.size(), 6u);
        for (const auto& pair : admission->load_pairs) {
            const auto& allocator = coordinator.Allocator(pair.group_id);
            EXPECT_EQ(allocator.BucketOf(pair.source->Location()), allocator.BucketOf(pair.destination->Location()));
        }
        read.reset();
        TierTransferManager transfers(coordinator);
        auto load = transfers.StartPrefixLoad(std::move(admission->load_pairs));
        transfers.CompleteLoadBack(load.op_id);
        EXPECT_EQ(coordinator.Host().NumPinnedHostCachedBlocks(), 0);
        coordinator.Free(tables);
    }
}

TEST(CacheOperationTest, ShardedL3ReservationRespectsBucketPressureAndExistingHostPrefix) {
    BlockPool device{4, {4}};
    BlockPool host{1, {4}};
    const std::array specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = 2, .shard_count = 4}};
    auto coordinator = MakeCoordinator(specs, 2, device, true, &host, /*disk_pool=*/nullptr, nullptr, true,
                                       /*write_back_evictions=*/false,
                                       /*checkpoint_retention_requests=*/0);
    const std::array<std::string, 4> hashes{"h0", "h1", "h2", "h3"};
    auto pinned = host.AcquireBlocksInBuckets(0, std::array<std::int32_t, 1>{2});
    auto warm = host.AcquireBlocksInBuckets(0, std::array<std::int32_t, 1>{0});
    coordinator.Host().CacheHostBlock(warm.front(), CacheKey{.group_id = 0, .content_hash = ContentHash{"h0"}},
                                      std::nullopt);
    warm.clear();
    const auto prompt = StoragePrompt(hashes, 2);
    const auto query = coordinator.Storage().MissingStorageKeys(prompt, 16);
    ASSERT_EQ(query.keys.size(), 3u);
    // Bucket 2 cannot accept h2, so only the shorter complete prefix fits.
    auto short_read = coordinator.Storage().ReserveStoragePrefix(prompt, query.keys, 4);
    ASSERT_EQ(short_read.keys.size(), 1u);
    EXPECT_EQ(short_read.keys[0].content_hash, ContentHash{"h1"});
    EXPECT_EQ(coordinator.Allocator(0).BucketOf(short_read.blocks[0]->Location()), 1);
    short_read.blocks.clear();
    pinned.clear();
    const auto full_read = coordinator.Storage().ReserveStoragePrefix(prompt, query.keys, 4);
    ASSERT_EQ(full_read.keys.size(), 3u);
    for (std::size_t i = 0; i < full_read.keys.size(); ++i) {
        EXPECT_EQ(full_read.keys[i].content_hash, ContentHash{hashes[i + 1]});
        EXPECT_EQ(coordinator.Allocator(0).BucketOf(full_read.blocks[i]->Location()), static_cast<std::int32_t>(i + 1));
    }
    EXPECT_EQ(device.NumEmptyLcmBlocks(), 4);
    EXPECT_EQ(coordinator.Host().NumPinnedHostCachedBlocks(), 0);
}

TEST(CacheOperationTest, StorageReservationPinsAllWarmHitsBeforeEviction) {
    BlockPool device{4, {1}};
    BlockPool host{2, {1}};
    std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2}};
    auto coordinator = MakeCoordinator(specs, 2, device, true, &host, /*disk_pool=*/nullptr, nullptr, true,
                                       /*write_back_evictions=*/false,
                                       /*checkpoint_retention_requests=*/0);
    const CacheKey later{.group_id = 0, .content_hash = ContentHash{"h1"}};
    const CacheKey unrelated{.group_id = 0, .content_hash = ContentHash{"other"}};
    auto first = host.AcquireBlock(0);
    auto second = host.AcquireBlock(0);
    coordinator.Host().CacheHostBlock(first, later, std::nullopt);
    coordinator.Host().CacheHostBlock(second, unrelated, std::nullopt);
    first.reset();
    second.reset();
    const std::array hashes{std::string{"h0"}, std::string{"h1"}};
    auto reservation = coordinator.Storage().ReserveStoragePrefix(
        StoragePrompt(hashes, 2), std::array{CacheKey{.group_id = 0, .content_hash = ContentHash{"h0"}}}, 2);
    ASSERT_EQ(reservation.blocks.size(), 1u);
    EXPECT_EQ(coordinator.Host().NumPinnedHostCachedBlocks(), 0);
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(later));
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(unrelated));
    auto reused = coordinator.Host().AcquireHostBlock(0, 0);
    ASSERT_TRUE(reused);
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(later));
}

TEST_F(AsyncStorageTransactionTest, AnIndependentPutStillProtectsAWarmGetDependency) {
    auto warm = coordinator.Host().AcquireHostBlock(0, 0);
    coordinator.Host().CacheHostBlock(warm, key("h0"), std::nullopt);
    const auto location = warm->Location();
    warm.reset();
    storage.QueueBackups(std::array{key("h0")});
    storage.StartBackups();
    const auto writes = storage.TakeCommands();
    ASSERT_EQ(writes.size(), 1u);
    const auto put = std::get<StoragePutOperation>(writes[0]);
    const StorageLease read = storage.StartRead(StoragePrompt(hashes, 2), coordinator.Store().ExpandPrefixKeys(hashes));
    ASSERT_TRUE(read);
    const auto reads = storage.TakeCommands();
    ASSERT_EQ(reads.size(), 1u);
    const auto get = std::get<StorageGetOperation>(reads[0]);
    EXPECT_EQ(storage.NumHeldBlocks(), put.keys.size() + get.keys.size());
    EXPECT_FALSE(coordinator.GroupPrefixIndex(0).Evict(host, location));
    storage.Complete(cache::StorageDone{put.op_id, {1}, true, {0}});
    ASSERT_TRUE(coordinator.GroupPrefixIndex(0).Evict(host, location));
    EXPECT_EQ(storage.NumHeldBlocks(), get.keys.size());
    storage.Complete(cache::StorageDone{read.OperationId(), {1, 1}, true, {0, 0}});
    EXPECT_EQ(coordinator.Prober().ProbePrefix(hashes).host.num_common_tokens, 0);
}

TEST_F(AsyncStorageTransactionTest, AllFailedQueryIsCompleteAndDuplicateResultsStayIgnored) {
    auto query = storage.StartQuery({key("h0")}, {2});
    ASSERT_TRUE(query);
    const auto id = query.OperationId();
    ASSERT_EQ(storage.TakeCommands().size(), 1u);
    EXPECT_FALSE(storage.Completed(id));

    EXPECT_THROW(storage.Complete(cache::StorageDone{id, {}, true, {}}), std::invalid_argument);
    EXPECT_FALSE(storage.Completed(id));
    storage.Complete(cache::StorageDone{id, {0}, true, {0}});
    EXPECT_TRUE(storage.Completed(id));
    EXPECT_TRUE(storage.RecordQueryHits(id).empty());

    storage.Complete(cache::StorageDone{id, {1}, true, {0}});
    EXPECT_TRUE(storage.Completed(id));
    EXPECT_TRUE(storage.RecordQueryHits(id).empty());
    EXPECT_EQ(storage.QueryHitTokens(), 0u);
    query.reset();
    EXPECT_EQ(storage.NumOperations(), 0u);
}

TEST_F(AsyncStorageTransactionTest, RejectedReadDoesNotPoisonObjectsAndCanRetry) {
    StorageLease read = storage.StartRead(StoragePrompt(hashes, 2), coordinator.Store().ExpandPrefixKeys(hashes));
    storage.TakeCommands();
    storage.Complete(cache::StorageDone{read.OperationId(), {0, 0, 0}, true, {0, 0, 0}});
    EXPECT_EQ(storage.NumNegativeKeys(), 0u);
    EXPECT_EQ(coordinator.Prober().ProbePrefix(hashes).host.num_common_tokens, 0);
    read.reset();
    EXPECT_EQ(storage.NumHeldBlocks(), 0u);
    auto missing = coordinator.Storage().MissingStorageKeys(StoragePrompt(hashes, 2), 3);
    StorageLease query = storage.StartQuery(std::move(missing.keys), std::move(missing.key_tokens));
    ASSERT_TRUE(query);
    storage.TakeCommands();
    storage.Complete(cache::StorageDone{query.OperationId(), {1, 1, 1}, true, {0, 0, 0}});
    const auto hits = storage.RecordQueryHits(query.OperationId());
    EXPECT_EQ(storage.QueryHitTokens(), 6u);
    EXPECT_EQ(storage.RecordQueryHits(query.OperationId()), hits);
    EXPECT_EQ(storage.QueryHitTokens(), 6u);
    EXPECT_EQ(hits.size(), 3u);
    query.reset();
    read = storage.StartRead(StoragePrompt(hashes, 2), hits);
    ASSERT_TRUE(read);
    storage.TakeCommands();
    storage.Complete(cache::StorageDone{read.OperationId(), {1, 1, 1}, true, {0, 0, 0}});
    EXPECT_EQ(coordinator.Prober().ProbePrefix(hashes).host.num_common_tokens, 6);
}

TEST_F(AsyncStorageTransactionTest, OnlyConfirmedObjectFailuresEnterNegativeCache) {
    const StorageLease read = storage.StartRead(StoragePrompt(hashes, 2), coordinator.Store().ExpandPrefixKeys(hashes));
    storage.TakeCommands();
    storage.Complete(cache::StorageDone{read.OperationId(), {0, 0, 1}, true, {0, 1, 0}});
    EXPECT_EQ(storage.NumNegativeKeys(), 1u);
    EXPECT_FALSE(storage.IsNegative(key("h0")));
    EXPECT_TRUE(storage.IsNegative(key("h1")));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(key("h2")));
}

TEST_F(AsyncStorageTransactionTest, MalformedObjectFactsCannotCompleteOrReleaseRead) {
    const StorageLease read = storage.StartRead(StoragePrompt(hashes, 2), coordinator.Store().ExpandPrefixKeys(hashes));
    const auto id = read.OperationId();
    storage.TakeCommands();
    EXPECT_THROW(storage.Complete(cache::StorageDone{id, {1, 1, 1}, true, {0}}), std::invalid_argument);
    EXPECT_THROW(storage.Complete(cache::StorageDone{id, {1, 1, 1}, true, {0, 1, 0}}), std::invalid_argument);
    EXPECT_EQ(storage.NumHeldBlocks(), 3u);
    EXPECT_FALSE(storage.Completed(id));
    EXPECT_EQ(coordinator.Prober().ProbePrefix(hashes).host.num_common_tokens, 0);
    storage.Complete(cache::StorageDone{id, {1, 1, 1}, true, {0, 0, 0}});
}

TEST_F(AsyncStorageTransactionTest, RetainingClearRejectsUnindexedNonStorageHostAndDeviceOwners) {
    auto private_host = host.AcquireBlock(0);
    ASSERT_TRUE(private_host);
    EXPECT_TRUE(coordinator.CacheIsClearableAfterStorageDrain(storage.HeldBlockRefs(), {}));
    EXPECT_FALSE(coordinator.CacheIsClearableRetainingStorage(storage.HeldBlockRefs()));
    EXPECT_EQ(host.NumOccupiedSlots(), 1);
    private_host.reset();
    auto private_device = device.AcquireBlock(0);
    ASSERT_TRUE(private_device);
    EXPECT_TRUE(coordinator.CacheIsClearableAfterStorageDrain(storage.HeldBlockRefs(), {}));
    EXPECT_FALSE(coordinator.CacheIsClearableRetainingStorage(storage.HeldBlockRefs()));
    private_device.reset();
    EXPECT_TRUE(coordinator.CacheIsClearableRetainingStorage(storage.HeldBlockRefs()));
}

TEST_F(AsyncStorageTransactionTest, RetainingClearRejectsAPeerExportSharingAnUnsafeHostSource) {
    auto source = host.AcquireBlock(0);
    ASSERT_TRUE(source);
    coordinator.Host().CacheHostBlock(source, key("h0"), std::nullopt);
    source.reset();
    storage.QueueBackups(std::array{key("h0")});
    storage.StartBackups();
    const auto put = std::get<StoragePutOperation>(storage.TakeCommands().front());
    storage.Complete(cache::StorageDone{put.op_id, {0}, false, {0}});
    ASSERT_TRUE(coordinator.CacheIsClearableRetainingStorage(storage.HeldBlockRefs()));

    auto peer = coordinator.ExportPrefix(coordinator.Prober().ProbePrefix(std::span{hashes}.first(1)));
    ASSERT_EQ(peer.num_tokens, 2);
    ASSERT_EQ(peer.blocks.size(), 1u);
    EXPECT_EQ(peer.blocks.front().tier, CacheTier::kHost);
    EXPECT_EQ(peer.blocks.front().block.operator->(), storage.HeldBlockRefs().front()->operator->());
    EXPECT_FALSE(coordinator.CacheIsClearableAfterStorageDrain(storage.HeldBlockRefs(), {}));
    EXPECT_FALSE(coordinator.CacheIsClearableRetainingStorage(storage.HeldBlockRefs()));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(key("h0")));
    peer.blocks.clear();
    EXPECT_TRUE(coordinator.CacheIsClearableAfterStorageDrain(storage.HeldBlockRefs(), {}));
    EXPECT_TRUE(coordinator.CacheIsClearableRetainingStorage(storage.HeldBlockRefs()));
}

TEST_F(AsyncStorageTransactionTest, RetainingClearRejectsAPeerExportOfTheDevicePrefix) {
    auto source = device.AcquireBlock(0);
    ASSERT_TRUE(source);
    coordinator.Store().Groups()[0].Index().Register(device, source, key("h0"), 1, -1, CacheBoundaryKind::kChunk,
                                                     nullptr, {});
    source.reset();
    ASSERT_TRUE(coordinator.CacheIsClearableRetainingStorage(storage.HeldBlockRefs()));

    auto peer = coordinator.ExportPrefix(coordinator.Prober().ProbePrefix(std::span{hashes}.first(1)));
    ASSERT_EQ(peer.num_tokens, 2);
    ASSERT_EQ(peer.blocks.size(), 1u);
    EXPECT_EQ(peer.blocks.front().tier, CacheTier::kDevice);
    EXPECT_FALSE(coordinator.CacheIsClearableRetainingStorage(storage.HeldBlockRefs()));
    EXPECT_EQ(device.NumOccupiedSlots(), 1);
    peer.blocks.clear();
    EXPECT_TRUE(coordinator.CacheIsClearableRetainingStorage(storage.HeldBlockRefs()));
}

TEST_F(AsyncStorageTransactionTest, RetainedPendingGetRetiresWithoutPublishingIntoTheClearedCache) {
    auto read = storage.StartRead(StoragePrompt(hashes, 2), coordinator.Store().ExpandPrefixKeys(hashes));
    ASSERT_TRUE(read);
    const auto id = read.OperationId();
    ASSERT_EQ(storage.TakeCommands().size(), 1u);
    EXPECT_FALSE(storage.CanRetainForClear({})) << "an attached lease must be reset by its actual owner";
    EXPECT_TRUE(storage.CanRetainForClear(std::array{id}));
    EXPECT_TRUE(coordinator.CacheIsClearableRetainingStorage(storage.HeldBlockRefs()));
    read.reset();
    storage.CancelBackups();
    const auto epoch = storage.PublicationEpoch();
    storage.RetainForClear();
    coordinator.ClearCacheRetainingStorage();
    EXPECT_TRUE(storage.HasRetainedOperations());
    EXPECT_EQ(storage.PublicationEpoch(), epoch + 1);
    EXPECT_EQ(host.NumOccupiedSlots(), 3);
    EXPECT_EQ(coordinator.Host().NumHostCachedBlocks(), 0);
    storage.Complete(cache::StorageDone{id, {1, 1, 1}, true, {0, 0, 0}});
    EXPECT_EQ(host.NumOccupiedSlots(), 0);
    EXPECT_EQ(coordinator.Host().NumHostCachedBlocks(), 0);
    EXPECT_EQ(storage.NumPublishedKeys(), 0u);
    EXPECT_FALSE(storage.HasRetainedOperations());
    EXPECT_TRUE(storage.CanStart());
    auto next_query = storage.StartQuery({key("new")}, {2});
    EXPECT_TRUE(next_query);
}

TEST_F(AsyncStorageTransactionTest, RetainedUnsafeGetLeavesRemainingSpaceForNewQueryGetAndPut) {
    auto old_read = storage.StartRead(StoragePrompt(hashes, 2), coordinator.Store().ExpandPrefixKeys(hashes));
    ASSERT_TRUE(old_read);
    const auto old_id = old_read.OperationId();
    storage.TakeCommands();
    storage.Complete(cache::StorageDone{old_id, {0, 0, 0}, false, {0, 0, 0}});
    std::vector<CacheBlockLocation> old_locations;
    for (const auto* ref : storage.HeldBlockRefs()) old_locations.push_back((*ref)->Location());
    ASSERT_EQ(old_locations.size(), 3u);
    ASSERT_FALSE(storage.CanStart());
    ASSERT_TRUE(coordinator.CacheIsClearableRetainingStorage(storage.HeldBlockRefs()));
    old_read.reset();
    storage.CancelBackups();
    storage.RetainForClear();
    coordinator.ClearCacheRetainingStorage();
    ASSERT_TRUE(storage.CanStart());
    EXPECT_EQ(storage.NumQuarantined(), 1u);
    EXPECT_EQ(storage.NumBlockingQuarantined(), 0u);

    auto query = storage.StartQuery({key("new")}, {2});
    ASSERT_TRUE(query);
    ASSERT_EQ(storage.TakeCommands().size(), 1u);
    storage.Complete(cache::StorageDone{query.OperationId(), {1}, true, {0}});
    query.reset();
    std::array<std::string, 1> new_hashes{"new"};
    auto next = storage.StartRead(StoragePrompt(new_hashes, 2), coordinator.Store().ExpandPrefixKeys(new_hashes));
    ASSERT_TRUE(next);
    const auto get = std::get<StorageGetOperation>(storage.TakeCommands().front());
    ASSERT_EQ(get.keys.size(), 1u);
    ASSERT_EQ(storage.HeldBlockRefs().size(), 4u);
    const auto new_location = (*storage.HeldBlockRefs().back())->Location();
    EXPECT_EQ(std::ranges::find(old_locations, new_location), old_locations.end());
    storage.Complete(cache::StorageDone{next.OperationId(), {1}, true, {0}});
    next.reset();
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(key("new")));
    storage.QueueBackups(std::array{key("new")});
    storage.StartBackups();
    const auto put = std::get<StoragePutOperation>(storage.TakeCommands().front());
    storage.Complete(cache::StorageDone{put.op_id, {1}, true, {0}});
    EXPECT_EQ(storage.NumHeldBlocks(), 3u);
    EXPECT_TRUE(storage.WasPublished(key("new")));
    for (const auto location : old_locations) EXPECT_TRUE(host.IsOccupied(location));
    EXPECT_TRUE(storage.CanStart());

    // A new, non-retained unknown completion must still close admission.
    std::array<std::string, 1> later_hashes{"later"};
    auto later = storage.StartRead(StoragePrompt(later_hashes, 2), coordinator.Store().ExpandPrefixKeys(later_hashes));
    ASSERT_TRUE(later);
    storage.TakeCommands();
    storage.Complete(cache::StorageDone{later.OperationId(), {0}, false, {0}});
    EXPECT_EQ(storage.NumBlockingQuarantined(), 1u);
    EXPECT_FALSE(storage.CanStart());
}

TEST_F(AsyncStorageTransactionTest, RetainedTicketsStillConsumeTheGlobalOperationBudget) {
    auto limits = storage.Config();
    limits.max_operations = 2;
    StorageTransferManager bounded{coordinator, limits};
    auto first = bounded.StartQuery({key("first")}, {2});
    auto second = bounded.StartQuery({key("second")}, {2});
    ASSERT_TRUE(first && second);
    const auto first_id = first.OperationId();
    bounded.TakeCommands();
    first.reset();
    second.reset();
    bounded.TakeCommands();
    bounded.RetainForClear();
    EXPECT_TRUE(bounded.HasRetainedOperations());
    EXPECT_FALSE(bounded.HasCurrentPending());
    EXPECT_EQ(bounded.NumRetainedOperations(), 2u);
    EXPECT_EQ(bounded.NumRetainedHostBlocks(), 0u);
    bounded.UpdateRetainedCapacityWarning();
    EXPECT_TRUE(bounded.RetainedCapacityExhausted());
    EXPECT_EQ(bounded.NumRetainedCapacityWarnings(), 1u);
    bounded.UpdateRetainedCapacityWarning();
    EXPECT_EQ(bounded.NumRetainedCapacityWarnings(), 1u);
    EXPECT_FALSE(bounded.CanStart());
    EXPECT_FALSE(bounded.StartQuery({key("third")}, {2}));
    bounded.Complete(cache::StorageDone{first_id, {0}, true, {0}});
    bounded.UpdateRetainedCapacityWarning();
    EXPECT_FALSE(bounded.RetainedCapacityExhausted());
    EXPECT_TRUE(bounded.CanStart());
    auto third = bounded.StartQuery({key("third")}, {2});
    EXPECT_TRUE(third);
    EXPECT_TRUE(bounded.HasCurrentPending());
    bounded.UpdateRetainedCapacityWarning();
    EXPECT_TRUE(bounded.RetainedCapacityExhausted());
    EXPECT_EQ(bounded.NumRetainedCapacityWarnings(), 2u);
}

TEST_F(AsyncStorageTransactionTest, RetainedHostCreditsWarnOnlyWhenCapacityBecomesExhausted) {
    auto limits = storage.Config();
    limits.max_host_blocks = 2;
    StorageTransferManager bounded{coordinator, limits};
    const auto prompt = StoragePrompt(std::span{hashes}.first(1), 2);
    auto first = bounded.StartRead(prompt, std::array{key("h0")});
    auto second = bounded.StartRead(prompt, std::array{key("h0")});
    ASSERT_TRUE(first && second);
    const auto first_id = first.OperationId();
    bounded.TakeCommands();
    first.reset();
    second.reset();
    bounded.TakeCommands();
    bounded.RetainForClear();
    EXPECT_EQ(bounded.NumRetainedOperations(), 2u);
    EXPECT_EQ(bounded.NumRetainedHostBlocks(), 2u);
    EXPECT_EQ(bounded.NumHeldBlocks(), 2u);
    EXPECT_FALSE(bounded.HasCurrentPending());
    bounded.UpdateRetainedCapacityWarning();
    EXPECT_TRUE(bounded.RetainedCapacityExhausted());
    for (int round = 0; round < 3; ++round) bounded.UpdateRetainedCapacityWarning();
    EXPECT_EQ(bounded.NumRetainedCapacityWarnings(), 1u);

    bounded.Complete(cache::StorageDone{first_id, {0}, true, {0}});
    bounded.UpdateRetainedCapacityWarning();
    EXPECT_FALSE(bounded.RetainedCapacityExhausted());
    EXPECT_EQ(bounded.NumRetainedHostBlocks(), 1u);
    auto current = bounded.StartRead(prompt, std::array{key("h0")});
    ASSERT_TRUE(current);
    const auto current_id = current.OperationId();
    bounded.TakeCommands();
    bounded.UpdateRetainedCapacityWarning();
    EXPECT_TRUE(bounded.RetainedCapacityExhausted());
    EXPECT_EQ(bounded.NumRetainedCapacityWarnings(), 2u);
    EXPECT_EQ(bounded.NumRetainedHostBlocks(), 1u);
    EXPECT_EQ(bounded.NumHeldBlocks(), 2u);
    bounded.Complete(cache::StorageDone{current_id, {0}, false, {0}});
    EXPECT_TRUE(bounded.HasCurrentPending()) << "current unknown retirement must still block clear draining";
    EXPECT_EQ(bounded.NumBlockingQuarantined(), 1u);
}

TEST_F(AsyncStorageTransactionTest, RetainingClearCountsInvalidatedHostEntriesAsFlushAndKeepsUnsafeSources) {
    for (const auto& hash : hashes) {
        auto ref = host.AcquireBlock(0);
        coordinator.Host().CacheHostBlock(ref, key(hash), std::nullopt);
    }
    storage.QueueBackups(std::array{key("h0")});
    storage.StartBackups();
    const auto put = std::get<StoragePutOperation>(storage.TakeCommands().front());
    storage.CancelBackups();
    storage.RetainForClear();
    ASSERT_TRUE(coordinator.CacheIsClearableRetainingStorage(storage.HeldBlockRefs()));
    coordinator.ClearCacheRetainingStorage();
    EXPECT_EQ(coordinator.Evictor().HostEvictions().flush.blocks, 3u);
    EXPECT_EQ(coordinator.Evictor().HostEvictions().flush.device_resident, 0u);
    EXPECT_EQ(host.NumOccupiedSlots(), 1);
    EXPECT_EQ(storage.NumRetainedHostBlocks(), 1u);
    EXPECT_EQ(coordinator.GroupPrefixIndex(0).NumEntries(host), 0);
    coordinator.ClearCacheRetainingStorage();
    EXPECT_EQ(coordinator.Evictor().HostEvictions().flush.blocks, 3u);
    storage.Complete(cache::StorageDone{put.op_id, {0}, true, {0}});
    EXPECT_EQ(host.NumOccupiedSlots(), 0);
}

TEST(CacheOperationTest, RetainingClearKeepsMixedPackingIoLocationsIdenticalAcrossMirrors) {
    struct Replica {
        BlockPool device{8, {2, 1}};
        BlockPool host{8, {2, 1}};
        std::array<CacheGroupSpec, 2> specs{
            CacheGroupSpec{.attn_kind = AttnKind::kFull,
                           .cache_blocks_per_lcm_block = 2,
                           .block_granularity = 2,
                           .shard_count = 2},
            CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        };
        CacheCoordinator coordinator{MakeCoordinator(specs, 4, device, true, &host, /*disk_pool=*/nullptr, nullptr,
                                                     true,
                                                     /*write_back_evictions=*/false,
                                                     /*checkpoint_retention_requests=*/0)};
        StorageTransferManager storage{
            coordinator, StorageConfig{8, 32, 16, 32, 32, 1, 100, 100, {8, 1048576, 1000}, {4, 524288, 500}}};
        CacheKey put_key{.group_id = 0, .content_hash = ContentHash{"put"}};
        StorageLease read;
        CacheBlockLocation put_location;
        CacheBlockLocation free_sibling;
        std::vector<CacheBlockLocation> retained_locations;
        std::vector<CacheBlockRef> new_blocks;
        std::vector<CacheBlockLocation> new_locations;

        void Prepare() {
            auto source = host.AcquireBlocksInBuckets(0, std::array<std::int32_t, 1>{0}).front();
            auto sibling = host.AcquireBlocksInBuckets(0, std::array<std::int32_t, 1>{1}).front();
            auto other = host.AcquireBlock(1);
            ASSERT_TRUE(source && sibling && other);
            put_location = source->Location();
            free_sibling = sibling->Location();
            ASSERT_EQ(put_location.lcm_block_id, free_sibling.lcm_block_id);
            coordinator.Host().CacheHostBlock(source, put_key, std::nullopt);
            coordinator.Host().CacheHostBlock(
                sibling, CacheKey{.group_id = 0, .content_hash = ContentHash{"free"}, .page_offset = 1}, std::nullopt);
            coordinator.Host().CacheHostBlock(other, CacheKey{.group_id = 1, .content_hash = ContentHash{"other"}},
                                              std::nullopt);
            source.reset();
            sibling.reset();
            other.reset();
            auto device_copy = device.AcquireBlock(0);
            coordinator.Store().Groups()[0].Index().Register(device, device_copy, put_key, 1, -1,
                                                             CacheBoundaryKind::kChunk, nullptr, {});
            const auto device_parents = coordinator.Store().Groups()[0].Index().EntriesByParent(device);
            ASSERT_FALSE(device_parents.empty());
            EXPECT_EQ(device_parents[device_copy->Location().lcm_block_id].count, 1);
            device_copy.reset();
            storage.QueueBackups(std::array{put_key});
            storage.StartBackups();
            auto puts = storage.TakeCommands();
            ASSERT_EQ(puts.size(), 1u);
            const auto put = std::get<StoragePutOperation>(puts.front());
            std::array<std::string, 1> hashes{"get"};
            read = storage.StartRead(StoragePrompt(hashes, 4), coordinator.Store().ExpandPrefixKeys(hashes));
            ASSERT_TRUE(read);
            auto gets = storage.TakeCommands();
            ASSERT_EQ(gets.size(), 1u);
            const auto get = std::get<StorageGetOperation>(gets.front());
            ASSERT_EQ(get.keys.size(), 3u);
            storage.Complete(cache::StorageDone{put.op_id, {0}, false, {0}});
            storage.Complete(cache::StorageDone{read.OperationId(), {0, 0, 0}, false, {0, 0, 0}});
            for (const auto* ref : storage.HeldBlockRefs()) retained_locations.push_back((*ref)->Location());
            ASSERT_EQ(retained_locations.size(), 4u);
        }

        void ClearAndAllocate() {
            ASSERT_TRUE(coordinator.CacheIsClearableRetainingStorage(storage.HeldBlockRefs()));
            read.reset();
            storage.CancelBackups();
            storage.RetainForClear();
            coordinator.ClearCacheRetainingStorage();
            EXPECT_EQ(coordinator.Host().NumHostCachedBlocks(), 0);
            EXPECT_EQ(device.NumOccupiedSlots(), 0);
            for (const auto& group : coordinator.Store().Groups()) {
                for (const auto& parent : group.Index().EntriesByParent(device)) {
                    EXPECT_EQ(parent.count, 0);
                    EXPECT_EQ(parent.count_at_newest, 0);
                    EXPECT_EQ(parent.newest_access_epoch, 0u);
                }
            }
            EXPECT_EQ(host.NumOccupiedSlots(), 4);
            for (const auto location : retained_locations) EXPECT_TRUE(host.IsOccupied(location));
            // A retained child keeps its mixed-packing parent bound, while the
            // unheld sibling slot becomes available to that same group.
            EXPECT_EQ(host.BoundGroup(put_location.lcm_block_id), std::optional<std::uint32_t>{0});
            for (const auto& [group, bucket] : std::array<std::pair<std::uint32_t, std::int32_t>, 4>{
                     std::pair{0u, 1}, std::pair{1u, 0}, std::pair{0u, 0}, std::pair{0u, 1}}) {
                auto block = coordinator.Host().AcquireHostBlock(group, bucket);
                ASSERT_TRUE(block);
                const auto location = block->Location();
                EXPECT_EQ(std::ranges::find(retained_locations, location), retained_locations.end());
                new_locations.push_back(location);
                new_blocks.push_back(std::move(block));
            }
            ASSERT_FALSE(new_locations.empty());
            EXPECT_EQ(new_locations.front(), free_sibling);
            EXPECT_TRUE(storage.CanStart());
            EXPECT_TRUE(storage.HasRetainedOperations());
            EXPECT_EQ(storage.NumBlockingQuarantined(), 0u);
            // The old namespace's PUT uses the same logical CacheKey but must
            // not suppress a write of that key from a fresh physical block.
            coordinator.Host().CacheHostBlock(new_blocks.front(), put_key, std::nullopt);
            storage.QueueBackups(std::array{put_key});
            storage.StartBackups();
            auto commands = storage.TakeCommands();
            ASSERT_EQ(commands.size(), 1u);
            const auto put = std::get<StoragePutOperation>(commands.front());
            ASSERT_EQ(put.keys, std::vector<CacheKey>{put_key});
            storage.Complete(cache::StorageDone{put.op_id, {1}, true, {0}});
            EXPECT_TRUE(storage.WasPublished(put_key));
            EXPECT_EQ(storage.NumHeldBlocks(), 4u);
        }
    };

    Replica first;
    Replica second;
    first.Prepare();
    second.Prepare();
    EXPECT_EQ(first.retained_locations, second.retained_locations);
    auto private_pin = first.coordinator.Store().AcquireHostCachedBlock(first.put_key);
    ASSERT_TRUE(private_pin);
    EXPECT_FALSE(first.coordinator.CacheIsClearableRetainingStorage(first.storage.HeldBlockRefs()))
        << "being allowlisted does not permit an additional request/private owner";
    EXPECT_TRUE(second.coordinator.CacheIsClearableRetainingStorage(second.storage.HeldBlockRefs()));
    EXPECT_EQ(first.coordinator.Host().NumHostCachedBlocks(), second.coordinator.Host().NumHostCachedBlocks());
    private_pin.reset();
    first.ClearAndAllocate();
    second.ClearAndAllocate();
    EXPECT_EQ(first.new_locations, second.new_locations);
}

TEST_F(AsyncStorageTailTest, RetainingClearDropsTailAndBoundaryMetadataWithoutDroppingUnsafeSource) {
    const auto prefix = prompt(11, true);
    const auto keys = coordinator.Storage().MissingStorageKeys(prefix, 64).keys;
    auto read = storage.StartRead(prefix, keys);
    ASSERT_TRUE(read);
    const auto get = std::get<StorageGetOperation>(storage.TakeCommands().front());
    storage.Complete(cache::StorageDone{read.OperationId(), std::vector<std::uint8_t>(get.keys.size(), 1), true,
                                        std::vector<std::uint8_t>(get.keys.size(), 0)});
    read.reset();
    ASSERT_EQ(coordinator.NumTailEntries(), 1u);
    storage.QueueBackups(std::array{get.keys.front()});
    storage.StartBackups();
    const auto put = std::get<StoragePutOperation>(storage.TakeCommands().front());
    storage.Complete(cache::StorageDone{put.op_id, {0}, false, {0}});
    ASSERT_EQ(storage.NumHeldBlocks(), 1u);
    const auto retained = (*storage.HeldBlockRefs().front())->Location();
    ASSERT_TRUE(coordinator.CacheIsClearableRetainingStorage(storage.HeldBlockRefs()));
    storage.CancelBackups();
    storage.RetainForClear();
    coordinator.ClearCacheRetainingStorage();
    EXPECT_EQ(coordinator.NumTailEntries(), 0u);
    EXPECT_EQ(coordinator.Store().Boundaries().Size(), 0u);
    EXPECT_EQ(coordinator.Store().Checkpoints().Size(), 0u);
    EXPECT_EQ(coordinator.Host().NumHostCachedBlocks(), 0);
    EXPECT_EQ(host.NumOccupiedSlots(), 1);
    EXPECT_TRUE(host.IsOccupied(retained));
    EXPECT_EQ(storage.NumPublishedKeys(), 0u);
}

TEST_F(AsyncStorageTailTest, RetainingClearReleasesPendingGdsGetRecoveryMetadata) {
    coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}));
    const auto prefix = prompt(11, true);
    const auto keys = coordinator.Storage().MissingStorageKeys(prefix, 64).keys;
    auto read = storage.StartRead(prefix, keys);
    ASSERT_TRUE(read);
    const auto id = read.OperationId();
    const auto get = std::get<StorageGetOperation>(storage.TakeCommands().front());
    ASSERT_GT(coordinator.Store().Boundaries().Size(), 0u);
    ASSERT_EQ(coordinator.Store().Checkpoints().Size(), 1u);

    ASSERT_TRUE(coordinator.CacheIsClearableRetainingStorage(storage.HeldBlockRefs()));
    read.reset();
    EXPECT_EQ(coordinator.Store().Boundaries().Size(), 0u);
    EXPECT_EQ(coordinator.Store().Checkpoints().Size(), 0u);
    {
        const auto snap = coordinator.Evictor().GdsRanker()->SyncAndSnapshot();
        ASSERT_NE(snap, nullptr);
        EXPECT_EQ(snap->total_boundary_nodes, 0u);
        EXPECT_EQ(snap->total_checkpoints, 0u);
    }

    storage.RetainForClear();
    coordinator.ClearCacheRetainingStorage();
    EXPECT_EQ(coordinator.Store().Boundaries().Size(), 0u);
    EXPECT_EQ(coordinator.Store().Checkpoints().Size(), 0u);
    EXPECT_EQ(coordinator.Host().NumHostCachedBlocks(), 0);
    EXPECT_EQ(host.NumOccupiedSlots(), static_cast<std::int64_t>(get.keys.size()));

    storage.Complete(cache::StorageDone{id, std::vector<std::uint8_t>(get.keys.size(), 1), true,
                                        std::vector<std::uint8_t>(get.keys.size(), 0)});
    EXPECT_EQ(host.NumOccupiedSlots(), 0);
    EXPECT_EQ(coordinator.Host().NumHostCachedBlocks(), 0);
    EXPECT_FALSE(storage.HasRetainedOperations());
}

TEST_F(AsyncStorageTailTest, RetainingClearReleasesQuarantinedGdsGetRecoveryMetadata) {
    coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}));
    const auto prefix = prompt(11, true);
    const auto keys = coordinator.Storage().MissingStorageKeys(prefix, 64).keys;
    auto read = storage.StartRead(prefix, keys);
    ASSERT_TRUE(read);
    const auto id = read.OperationId();
    const auto get = std::get<StorageGetOperation>(storage.TakeCommands().front());
    ASSERT_GT(coordinator.Store().Boundaries().Size(), 0u);
    ASSERT_EQ(coordinator.Store().Checkpoints().Size(), 1u);

    storage.Complete(cache::StorageDone{id, std::vector<std::uint8_t>(get.keys.size(), 0), false,
                                        std::vector<std::uint8_t>(get.keys.size(), 0)});
    EXPECT_EQ(coordinator.Store().Boundaries().Size(), 0u);
    EXPECT_EQ(coordinator.Store().Checkpoints().Size(), 0u);
    {
        const auto snap = coordinator.Evictor().GdsRanker()->SyncAndSnapshot();
        ASSERT_NE(snap, nullptr);
        EXPECT_EQ(snap->total_boundary_nodes, 0u);
        EXPECT_EQ(snap->total_checkpoints, 0u);
    }

    ASSERT_TRUE(coordinator.CacheIsClearableRetainingStorage(storage.HeldBlockRefs()));
    read.reset();
    storage.RetainForClear();
    coordinator.ClearCacheRetainingStorage();
    EXPECT_EQ(coordinator.Store().Boundaries().Size(), 0u);
    EXPECT_EQ(coordinator.Store().Checkpoints().Size(), 0u);
    EXPECT_EQ(storage.NumQuarantined(), 1u);
    EXPECT_EQ(storage.NumBlockingQuarantined(), 0u);
    EXPECT_EQ(host.NumOccupiedSlots(), static_cast<std::int64_t>(get.keys.size()));
}

TEST_F(AsyncStorageTailTest, CompletedGdsGetTransfersOwnershipToPublishedHostAndDropsOnFailure) {
    coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}));
    const auto prefix = prompt(11, true);
    const auto keys = coordinator.Storage().MissingStorageKeys(prefix, 64).keys;

    // A retired failed GET drops its recovery metadata immediately on Complete(),
    // even while the request still holds the completed lease, without leaking
    // mirrored boundary nodes in GdsRankWorker.
    auto failed_read = storage.StartRead(prefix, keys);
    ASSERT_TRUE(failed_read);
    const auto failed_get = std::get<StorageGetOperation>(storage.TakeCommands().front());
    ASSERT_GT(coordinator.Store().Boundaries().Size(), 0u);
    ASSERT_EQ(coordinator.Store().Checkpoints().Size(), 1u);
    storage.Complete(cache::StorageDone{failed_read.OperationId(), std::vector<std::uint8_t>(failed_get.keys.size(), 0),
                                        true, std::vector<std::uint8_t>(failed_get.keys.size(), 0)});
    EXPECT_EQ(coordinator.Store().Boundaries().Size(), 0u);
    EXPECT_EQ(coordinator.Store().Checkpoints().Size(), 0u);
    {
        const auto snap = coordinator.Evictor().GdsRanker()->SyncAndSnapshot();
        ASSERT_NE(snap, nullptr);
        EXPECT_EQ(snap->total_boundary_nodes, 0u);
        EXPECT_EQ(snap->total_checkpoints, 0u);
    }
    failed_read.reset();

    // A retired successful GET transfers boundary/checkpoint ownership to the
    // published Host entries and remains recoverable after lease detachment.
    auto ok_read = storage.StartRead(prefix, keys);
    ASSERT_TRUE(ok_read);
    const auto ok_get = std::get<StorageGetOperation>(storage.TakeCommands().front());
    storage.Complete(cache::StorageDone{ok_read.OperationId(), std::vector<std::uint8_t>(ok_get.keys.size(), 1), true,
                                        std::vector<std::uint8_t>(ok_get.keys.size(), 0)});
    ok_read.reset();
    EXPECT_EQ(coordinator.NumTailEntries(), 1u);
    EXPECT_GT(coordinator.Store().Boundaries().Size(), 0u);
    EXPECT_EQ(coordinator.Store().Checkpoints().Size(), 1u);
    {
        const auto snap = coordinator.Evictor().GdsRanker()->SyncAndSnapshot();
        ASSERT_NE(snap, nullptr);
        EXPECT_GT(snap->total_boundary_nodes, 0u);
        EXPECT_EQ(snap->total_checkpoints, 1u);
    }
    EXPECT_EQ(coordinator.Prober().ProbePromptPrefix(prompt(11, false)).host.num_common_tokens, 11);
}

TEST_F(AsyncStorageTailTest, PartialGdsGetDropsUnpublishedCheckpointWhileKeepingPublishedKv) {
    coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Gds({1.0, 0.0}));
    const auto prefix = prompt(11, true);
    const auto keys = coordinator.Storage().MissingStorageKeys(prefix, 64).keys;
    auto read = storage.StartRead(prefix, keys);
    ASSERT_TRUE(read);
    const auto get = std::get<StorageGetOperation>(storage.TakeCommands().front());

    // KV blocks succeed while the State checkpoint block (group 2) fails.
    std::vector<std::uint8_t> success(get.keys.size(), 1);
    std::vector<std::uint8_t> object_failures(get.keys.size(), 0);
    std::size_t state_count = 0;
    for (std::size_t i = 0; i < get.keys.size(); ++i) {
        if (get.keys[i].group_id == 2) {
            success[i] = 0;
            object_failures[i] = 1;
            ++state_count;
        }
    }
    ASSERT_EQ(state_count, 1u);
    storage.Complete(cache::StorageDone{read.OperationId(), std::move(success), true, std::move(object_failures)});
    EXPECT_EQ(coordinator.Store().Checkpoints().Size(), 0u);
    EXPECT_GT(coordinator.Store().Boundaries().Size(), 0u);
    EXPECT_EQ(coordinator.Host().NumHostCachedBlocks(), static_cast<std::int32_t>(get.keys.size() - 1));
    {
        const auto snap = coordinator.Evictor().GdsRanker()->SyncAndSnapshot();
        ASSERT_NE(snap, nullptr);
        EXPECT_EQ(snap->total_checkpoints, 0u);
        EXPECT_GT(snap->total_boundary_nodes, 0u);
    }

    read.reset();
    storage.RetainForClear();
    coordinator.ClearCacheRetainingStorage();
    EXPECT_EQ(coordinator.Store().Boundaries().Size(), 0u);
    EXPECT_EQ(coordinator.Store().Checkpoints().Size(), 0u);
    {
        const auto snap = coordinator.Evictor().GdsRanker()->SyncAndSnapshot();
        ASSERT_NE(snap, nullptr);
        EXPECT_EQ(snap->total_boundary_nodes, 0u);
        EXPECT_EQ(snap->total_checkpoints, 0u);
    }
}

}  // namespace tokenspeed::test
