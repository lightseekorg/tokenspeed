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

#include "scheduler/kv_event_reconciler.h"

#include "scheduler_test.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

#include "cache/coordinator/cache_coordinator.h"
#include "cache/core/block_pool.h"
#include "cache/core/cache_types.h"
#include "cache_coordinator_test_fixture.h"
#include "cache_test_access.h"
#include "integration_test_helper.h"
#include "scheduler/kv_cache_events.h"
#include "scheduler/request.h"
#include "scheduler/scheduler.h"

namespace tokenspeed::test {
namespace {

constexpr std::int32_t kPageTokens = 2;

using EventTuple = std::tuple<bool, KvEventMedium, std::uint64_t>;

std::vector<EventTuple> SummarizeBatch(const KvEventBatch& batch) {
    std::vector<EventTuple> summary;
    for (const auto& event : batch.ToEvents()) {
        if (const auto* stored = std::get_if<KvBlockStoredEvent>(&event)) {
            summary.emplace_back(true, stored->medium, stored->block_hashes.front());
        } else {
            const auto& removed = std::get<KvBlockRemovedEvent>(event);
            summary.emplace_back(false, removed.medium, removed.block_hashes.front());
        }
    }
    return summary;
}

void ExpectBatchesBitExact(const KvEventBatch& lhs, const KvEventBatch& rhs) {
    CHECK(std::ranges::equal(lhs.Stored(), rhs.Stored()));
    CHECK(std::ranges::equal(lhs.Media(), rhs.Media()));
    CHECK(std::ranges::equal(lhs.HasParent(), rhs.HasParent()));
    CHECK(std::ranges::equal(lhs.Parents(), rhs.Parents()));
    CHECK(std::ranges::equal(lhs.BlockSizes(), rhs.BlockSizes()));
    CHECK(std::ranges::equal(lhs.HashOffsets(), rhs.HashOffsets()));
    CHECK(std::ranges::equal(lhs.TokenOffsets(), rhs.TokenOffsets()));
    CHECK(std::ranges::equal(lhs.Hashes(), rhs.Hashes()));
    CHECK(std::ranges::equal(lhs.Tokens(), rhs.Tokens()));
}

void PublishPages(CacheCoordinator& coordinator, KvEventReconciler* reconciler, Request& request,
                  std::span<const std::string> hashes, std::int32_t num_tokens, std::optional<TailPublication> tail) {
    std::vector<BlockTable> tables(static_cast<std::size_t>(coordinator.NumGroups()));
    std::vector<GroupDemand> demands;
    demands.reserve(tables.size());
    for (BlockTable& table : tables) {
        demands.push_back(GroupDemand{.table = &table, .extent = DenseGrowth{num_tokens}});
    }
    const AdmissionOutcome outcome =
        coordinator.Admit(coordinator.Prober().ProbePrefix(std::span<const std::string>{}), demands, RequestProgress{},
                          /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt,
                          /*session_id=*/{}, /*cache_group_id=*/{});
    const auto* admitted = std::get_if<AdmissionResult>(&outcome);
    REQUIRE(admitted != nullptr);
    const CompletedPages completed{
        .tokens = request.TokenSlice(0, num_tokens),
        .prefix_hashes = hashes,
        .first_new_prefix_page = 0,
        .tail = std::move(tail),
        .publish_state = false,
        .boundary_kind = CacheBoundaryKind::kEndpoint,
    };
    if (reconciler != nullptr) {
        reconciler->RegisterPublication(request, hashes, completed);
    }
    coordinator.CacheCompletedBlocks(tables,
                                     RequestProgress{.completed_pages = completed, .num_computed_tokens = num_tokens},
                                     admitted->access_epoch);
    coordinator.Free(tables);
}

TEST_CASE("KvEventReconcilerTest.DetachesMutationSinkOnTeardownBeforeCoordinatorDestruction") {
    BlockPool device_pool(16, {1});
    const std::array specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
    auto coordinator = MakeCoordinator(specs, kPageTokens, device_pool, /*enable_l3_storage=*/false,
                                       /*host_pool=*/nullptr, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                       /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                       /*checkpoint_retention_requests=*/0);

    // Disabled reconciler must not overwrite an existing sink on construct or destruct.
    int external_sink_calls = 0;
    coordinator.SetCacheMutationSink([&](const CacheKey&, CacheMutation) { ++external_sink_calls; });
    {
        KvEventReconciler disabled{coordinator, kPageTokens, /*enabled=*/false, /*per_group_events=*/false};
        CHECK_FALSE(disabled.Enabled());
        CHECK(disabled.DrainBatch(/*disk_routes_enabled=*/false).Empty());
    }
    CHECK(static_cast<bool>(coordinator.Store().MutationSink()));
    Request probe_req(RequestSpec{.request_id = "external_sink_probe", .tokens = {9, 10, 11, 12}}, kPageTokens,
                      /*awaits_bootstrap=*/false);
    PublishPages(coordinator, /*reconciler=*/nullptr, probe_req, probe_req.PromptPrefixHashes(), /*num_tokens=*/4,
                 std::nullopt);
    CHECK(external_sink_calls > 0);
    coordinator.SetCacheMutationSink(nullptr);
    REQUIRE(coordinator.ClearCache());

    Request request(RequestSpec{.request_id = "teardown", .tokens = {1, 2, 3, 4}}, kPageTokens,
                    /*awaits_bootstrap=*/false);
    const std::span<const std::string> hashes = request.PromptPrefixHashes();
    {
        KvEventReconciler reconciler{coordinator, kPageTokens, /*enabled=*/true, /*per_group_events=*/false};
        CHECK(reconciler.Enabled());
        CHECK(static_cast<bool>(coordinator.Store().MutationSink()));
        PublishPages(coordinator, &reconciler, request, hashes, /*num_tokens=*/4, std::nullopt);
        REQUIRE(reconciler.DrainBatch(/*disk_routes_enabled=*/false).Size() == 2u);
    }

    // Reconciler teardown must detach the sink while cached entries remain live
    // in coordinator so later mutations and coordinator teardown never call into it.
    CHECK_FALSE(static_cast<bool>(coordinator.Store().MutationSink()));
    CHECK(coordinator.ClearCache());
}

TEST_CASE("KvEventReconcilerTest.ReconcilesDirtyBoundariesCoalescesWithinRoundAndDropsUnpublishedDescriptors") {
    BlockPool device_pool(16, {1});
    const std::array specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
    auto coordinator = MakeCoordinator(specs, kPageTokens, device_pool, /*enable_l3_storage=*/false,
                                       /*host_pool=*/nullptr, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                       /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                       /*checkpoint_retention_requests=*/0);
    KvEventReconciler reconciler{coordinator, kPageTokens, /*enabled=*/true, /*per_group_events=*/false};

    Request req(RequestSpec{.request_id = "dirty", .tokens = {10, 11, 12, 13}}, kPageTokens,
                /*awaits_bootstrap=*/false);
    const std::span<const std::string> hashes = req.PromptPrefixHashes();
    const std::uint64_t h0 = HashKvBlock(std::array<std::int32_t, 2>{10, 11}, std::nullopt);
    const std::uint64_t h1 = HashKvBlock(std::array<std::int32_t, 2>{12, 13}, h0);

    // Registering without publishing emits nothing and drops unused descriptors on drain.
    reconciler.RegisterPrefixPages(req, hashes, 0, 2);
    CHECK(reconciler.DrainBatch(/*disk_routes_enabled=*/false).Empty());

    // Publishing and clearing in the same round coalesces to no visible delta.
    PublishPages(coordinator, &reconciler, req, hashes, /*num_tokens=*/4, std::nullopt);
    REQUIRE(coordinator.ClearCache());
    CHECK(reconciler.DrainBatch(/*disk_routes_enabled=*/false).Empty());

    // Publishing across a drain emits parent-first stores; clearing emits leaf-first removals.
    PublishPages(coordinator, &reconciler, req, hashes, /*num_tokens=*/4, std::nullopt);
    CHECK(SummarizeBatch(reconciler.DrainBatch(/*disk_routes_enabled=*/false)) ==
          (std::vector<EventTuple>{{true, KvEventMedium::kDevice, h0}, {true, KvEventMedium::kDevice, h1}}));
    CHECK(reconciler.DrainBatch(/*disk_routes_enabled=*/false).Empty());

    REQUIRE(coordinator.ClearCache());
    CHECK(SummarizeBatch(reconciler.DrainBatch(/*disk_routes_enabled=*/false)) ==
          (std::vector<EventTuple>{{false, KvEventMedium::kDevice, h1}, {false, KvEventMedium::kDevice, h0}}));
    CHECK(reconciler.DrainBatch(/*disk_routes_enabled=*/false).Empty());
}

TEST_CASE("KvEventReconcilerTest.TracksUndescribedLowerTierBoundariesAcrossEvictionPromotionAndClear") {
    BlockPool device_pool(16, {1});
    BlockPool host_pool(16, {1});
    const std::array specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
    auto coordinator = MakeCoordinator(specs, kPageTokens, device_pool, /*enable_l3_storage=*/false, &host_pool,
                                       /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                       /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                       /*checkpoint_retention_requests=*/0);
    KvEventReconciler reconciler{coordinator, kPageTokens, /*enabled=*/true, /*per_group_events=*/false};

    Request req(RequestSpec{.request_id = "lower_tier", .tokens = {1, 2, 3, 4, 5, 6}}, kPageTokens,
                /*awaits_bootstrap=*/false);
    const std::span<const std::string> hashes = req.PromptPrefixHashes();
    REQUIRE(hashes.size() == 3u);
    const std::uint64_t h0 = HashKvBlock(std::array<std::int32_t, 2>{1, 2}, std::nullopt);
    const std::uint64_t h1 = HashKvBlock(std::array<std::int32_t, 2>{3, 4}, h0);
    const std::uint64_t h2 = HashKvBlock(std::array<std::int32_t, 2>{5, 6}, h1);

    auto put_host = [&](std::size_t page) {
        CacheBlockRef block = coordinator.Host().AcquireHostBlock(/*group_id=*/0, /*bucket=*/0);
        REQUIRE(block);
        coordinator.Host().CacheHostBlock(block, CacheKey{.group_id = 0, .content_hash = ContentHash{hashes[page]}},
                                          std::nullopt);
    };

    // Case 1: undescribed Host block evicted before any prompt supplies tokens.
    put_host(0);
    CHECK(reconciler.DrainBatch(/*disk_routes_enabled=*/false).Empty());
    REQUIRE(CacheCoordinatorTestAccess::EvictHostCachedBlock(
        coordinator, CacheKey{.group_id = 0, .content_hash = ContentHash{hashes[0]}}));
    reconciler.RegisterUndescribedLowerTierPages(req, hashes);
    CHECK(reconciler.DrainBatch(/*disk_routes_enabled=*/false).Empty());

    // Case 2: Host pages 0 and 2 arrive without local publication while page 1 is absent.
    // Prompt admission registers only the resident runs (0 and 2), skipping cold page 1.
    put_host(0);
    put_host(2);
    reconciler.RegisterUndescribedLowerTierPages(req, hashes);
    CHECK(SummarizeBatch(reconciler.DrainBatch(/*disk_routes_enabled=*/false)) ==
          (std::vector<EventTuple>{{true, KvEventMedium::kHost, h0}}));

    // Page 1 was cold during admission so landing it on Host stays undescribed until
    // promoted; once registered, both page 1 and waiting child page 2 surface on Host.
    put_host(1);
    CHECK(reconciler.DrainBatch(/*disk_routes_enabled=*/false).Empty());
    reconciler.RegisterUndescribedLowerTierPages(req, hashes);
    CHECK(SummarizeBatch(reconciler.DrainBatch(/*disk_routes_enabled=*/false)) ==
          (std::vector<EventTuple>{{true, KvEventMedium::kHost, h1}, {true, KvEventMedium::kHost, h2}}));

    // Case 3: ClearUndescribedLowerTier drops stale tracking when Host cache is cleared.
    REQUIRE(coordinator.ClearCache());
    reconciler.ClearUndescribedLowerTier();
    CHECK(
        SummarizeBatch(reconciler.DrainBatch(/*disk_routes_enabled=*/false)) ==
        (std::vector<EventTuple>{
            {false, KvEventMedium::kHost, h2}, {false, KvEventMedium::kHost, h1}, {false, KvEventMedium::kHost, h0}}));
    put_host(0);
    REQUIRE(coordinator.ClearCache());
    reconciler.ClearUndescribedLowerTier();
    reconciler.RegisterUndescribedLowerTierPages(req, hashes);
    CHECK(reconciler.DrainBatch(/*disk_routes_enabled=*/false).Empty());
}

TEST_CASE("KvEventReconcilerTest.DiskRouteToggleRefreshesDiskVisibilityExclusively") {
    BlockPool device_pool(16, {1});
    BlockPool host_pool(16, {1});
    BlockPool disk_pool(16, {1});
    const std::array specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
    auto coordinator = MakeCoordinator(specs, kPageTokens, device_pool, /*enable_l3_storage=*/false, &host_pool,
                                       &disk_pool, /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                       /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
    KvEventReconciler reconciler{coordinator, kPageTokens, /*enabled=*/true, /*per_group_events=*/false};

    Request req(RequestSpec{.request_id = "disk", .tokens = {21, 22}}, kPageTokens, /*awaits_bootstrap=*/false);
    const std::span<const std::string> hashes = req.PromptPrefixHashes();
    REQUIRE(hashes.size() == 1u);
    const std::uint64_t h0 = HashKvBlock(std::array<std::int32_t, 2>{21, 22}, std::nullopt);
    const CacheKey key{.group_id = 0, .content_hash = ContentHash{hashes[0]}};

    PublishPages(coordinator, &reconciler, req, hashes, /*num_tokens=*/2, std::nullopt);
    REQUIRE(SummarizeBatch(reconciler.DrainBatch(/*disk_routes_enabled=*/true)) ==
            (std::vector<EventTuple>{{true, KvEventMedium::kDevice, h0}}));

    // Mirror onto Host and Disk, then drop Device and Host so only Disk holds the page.
    {
        CacheBlockRef host_block = coordinator.Host().AcquireHostBlock(/*group_id=*/0, /*bucket=*/0);
        REQUIRE(host_block);
        coordinator.Host().CacheHostBlock(host_block, key, std::nullopt);
    }
    const auto host_entry = coordinator.Store().Groups()[0].Index().Inspect(host_pool, key);
    REQUIRE(host_entry.has_value());

    {
        const std::array<std::uint32_t, 1> group_ids{0};
        const std::array<std::int32_t, 1> buckets{0};
        auto disk_alloc = coordinator.Disk().AcquireDiskBlocks(group_ids, buckets);
        REQUIRE(disk_alloc.allocated == 1u);
        coordinator.Disk().CacheDiskBlock(disk_alloc.blocks[0], key, host_entry->metadata);
    }

    const auto dev_loc = CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, 0, key);
    REQUIRE(dev_loc.has_value());
    REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, 0, *dev_loc));
    REQUIRE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coordinator, key));

    CHECK(SummarizeBatch(reconciler.DrainBatch(/*disk_routes_enabled=*/true)) ==
          (std::vector<EventTuple>{{false, KvEventMedium::kDevice, h0}, {true, KvEventMedium::kDisk, h0}}));

    // Toggling disk_routes_enabled refreshes Disk routes without any new cache mutation.
    CHECK(SummarizeBatch(reconciler.DrainBatch(/*disk_routes_enabled=*/false)) ==
          (std::vector<EventTuple>{{false, KvEventMedium::kDisk, h0}}));
    CHECK(SummarizeBatch(reconciler.DrainBatch(/*disk_routes_enabled=*/true)) ==
          (std::vector<EventTuple>{{true, KvEventMedium::kDisk, h0}}));
}

TEST_CASE("KvEventReconcilerTest.ExtractsRetractionImageTailsAndRestoresDroppedDescriptors") {
    BlockPool device_pool(16, {1});
    const std::array specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}};
    auto coordinator = MakeCoordinator(specs, kPageTokens, device_pool, /*enable_l3_storage=*/false,
                                       /*host_pool=*/nullptr, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                       /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                       /*checkpoint_retention_requests=*/0);
    KvEventReconciler reconciler{coordinator, kPageTokens, /*enabled=*/true, /*per_group_events=*/false};

    Request req(RequestSpec{.request_id = "restore", .tokens = {31, 32, 33, 34, 35}}, kPageTokens,
                /*awaits_bootstrap=*/false);
    const std::span<const std::string> hashes = req.PromptPrefixHashes();
    REQUIRE(hashes.size() == 2u);
    const std::optional<TailPublication> tail = req.TailPublicationAt(/*num_computed_tokens=*/5, hashes.back());
    REQUIRE(tail.has_value());

    const std::uint64_t h0 = HashKvBlock(std::array<std::int32_t, 2>{31, 32}, std::nullopt);
    const std::uint64_t h1 = HashKvBlock(std::array<std::int32_t, 2>{33, 34}, h0);
    const std::uint64_t h_tail = HashKvBlock(std::array<std::int32_t, 1>{35}, h1);

    PublishPages(coordinator, &reconciler, req, hashes, /*num_tokens=*/5, tail);
    const auto initial_events = SummarizeBatch(reconciler.DrainBatch(/*disk_routes_enabled=*/false));
    CHECK(initial_events == (std::vector<EventTuple>{{true, KvEventMedium::kDevice, h0},
                                                     {true, KvEventMedium::kDevice, h1},
                                                     {true, KvEventMedium::kDevice, h_tail}}));

    // Build an image containing full-page Host slots, duplicate tail Host slots, and a snapshot-only slot.
    RetractionImage image;
    ImageTable table;
    table.slots.push_back(ImageSlot{.slot_index = 0, .key = CacheKey{.content_hash = ContentHash{hashes[0]}}});
    table.slots.push_back(ImageSlot{.slot_index = 1, .key = CacheKey{.content_hash = ContentHash{hashes[1]}}});
    table.slots.push_back(ImageSlot{.slot_index = 2, .key = CacheKey{.content_hash = tail->hash}});
    table.slots.push_back(ImageSlot{.slot_index = 3, .key = CacheKey{.content_hash = tail->hash}});
    table.slots.push_back(ImageSlot{.slot_index = 4, .key = CacheKey{}});
    image.tables.push_back(std::move(table));

    const std::vector<std::int32_t> extracted_tails = reconciler.TailsOf(image);
    CHECK(extracted_tails == (std::vector<std::int32_t>{5}));

    // Evict and drain so all descriptors are dropped, then restore via RegisterRestore alone.
    REQUIRE(coordinator.ClearCache());
    CHECK(SummarizeBatch(reconciler.DrainBatch(/*disk_routes_enabled=*/false)) ==
          (std::vector<EventTuple>{{false, KvEventMedium::kDevice, h_tail},
                                   {false, KvEventMedium::kDevice, h1},
                                   {false, KvEventMedium::kDevice, h0}}));

    reconciler.RegisterRestore(req, hashes, extracted_tails);
    PublishPages(coordinator, /*reconciler=*/nullptr, req, hashes, /*num_tokens=*/5, tail);
    CHECK(SummarizeBatch(reconciler.DrainBatch(/*disk_routes_enabled=*/false)) == initial_events);
}

TEST_CASE("KvEventReconcilerTest.MirroredRanksProduceBitExactBatchesAcrossPhysicalLayouts") {
    struct Rank {
        BlockPool device_pool{32, {1}};
        BlockPool host_pool{32, {1}};
        CacheCoordinator coordinator;
        KvEventReconciler reconciler;

        Rank()
            : coordinator{MakeCoordinator(
                  std::array{CacheGroupSpec{
                      .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens}},
                  kPageTokens, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                  /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                  /*checkpoint_retention_requests=*/0)},
              reconciler{coordinator, kPageTokens, /*enabled=*/true, /*per_group_events=*/false} {}
    };

    Rank rank_a;
    Rank rank_b;

    // Permute rank_b's physical pool free order so allocated block IDs diverge from rank_a.
    {
        std::vector<CacheBlockRef> held;
        for (int i = 0; i < 12; ++i) {
            held.push_back(rank_b.device_pool.AcquireBlock(0));
        }
        for (int i = 11; i >= 0; i -= 2) {
            held[static_cast<std::size_t>(i)].reset();
        }
        for (int i = 0; i < 12; i += 2) {
            held[static_cast<std::size_t>(i)].reset();
        }
    }

    auto run_step = [&](Rank& rank, const std::string& id, std::vector<std::int32_t> tokens, bool mirror_first_to_host,
                        bool evict_second_page) {
        Request req(RequestSpec{.request_id = id, .tokens = std::move(tokens)}, kPageTokens,
                    /*awaits_bootstrap=*/false);
        const std::span<const std::string> hashes = req.PromptPrefixHashes();
        const auto num_tokens = req.TokenSize();
        const std::optional<TailPublication> tail =
            (num_tokens % kPageTokens != 0) ? req.TailPublicationAt(num_tokens, hashes.back()) : std::nullopt;
        PublishPages(rank.coordinator, &rank.reconciler, req, hashes, num_tokens, tail);
        if (mirror_first_to_host && !hashes.empty()) {
            CacheBlockRef host_block = rank.coordinator.Host().AcquireHostBlock(/*group_id=*/0, /*bucket=*/0);
            CHECK(host_block);
            rank.coordinator.Host().CacheHostBlock(
                host_block, CacheKey{.group_id = 0, .content_hash = ContentHash{hashes[0]}}, std::nullopt);
        }
        if (evict_second_page && hashes.size() >= 2u) {
            const CacheKey key{.group_id = 0, .content_hash = ContentHash{hashes[1]}};
            const auto loc = CacheCoordinatorTestAccess::DeviceLocationOf(rank.coordinator, 0, key);
            CHECK(loc.has_value());
            if (loc) {
                CHECK(CacheCoordinatorTestAccess::EvictCachedBlock(rank.coordinator, 0, *loc));
            }
        }
        return rank.reconciler.DrainBatch(/*disk_routes_enabled=*/false);
    };

    const KvEventBatch batch_a1 = run_step(rank_a, "p1", {1, 2, 3, 4, 5}, /*mirror_first_to_host=*/true,
                                           /*evict_second_page=*/false);
    const KvEventBatch batch_b1 = run_step(rank_b, "p1", {1, 2, 3, 4, 5}, /*mirror_first_to_host=*/true,
                                           /*evict_second_page=*/false);
    REQUIRE(batch_a1.Size() > 0u);
    ExpectBatchesBitExact(batch_a1, batch_b1);

    const KvEventBatch batch_a2 = run_step(rank_a, "p2", {1, 2, 3, 4, 9, 10}, /*mirror_first_to_host=*/false,
                                           /*evict_second_page=*/true);
    const KvEventBatch batch_b2 = run_step(rank_b, "p2", {1, 2, 3, 4, 9, 10}, /*mirror_first_to_host=*/false,
                                           /*evict_second_page=*/true);
    REQUIRE(batch_a2.Size() > 0u);
    ExpectBatchesBitExact(batch_a2, batch_b2);

    REQUIRE(rank_a.coordinator.ClearCache());
    REQUIRE(rank_b.coordinator.ClearCache());
    rank_a.reconciler.ClearUndescribedLowerTier();
    rank_b.reconciler.ClearUndescribedLowerTier();
    const KvEventBatch batch_a3 = rank_a.reconciler.DrainBatch(/*disk_routes_enabled=*/false);
    const KvEventBatch batch_b3 = rank_b.reconciler.DrainBatch(/*disk_routes_enabled=*/false);
    REQUIRE(batch_a3.Size() > 0u);
    ExpectBatchesBitExact(batch_a3, batch_b3);
}

namespace {

SchedulerConfig MakePerGroupSchedulerConfig(std::vector<CacheGroupConfig> groups, bool per_group_events) {
    SchedulerConfig cfg;
    cfg.prefix_granularity = kPageTokens;
    cfg.device_allocator.total_pages = 33;
    cfg.host_allocator.total_pages = 0;
    cfg.snapshot_allocator.total_pages = 1;
    cfg.disable_l2_cache = true;
    cfg.enable_l3_storage = false;
    cfg.max_scheduled_tokens = 32;
    cfg.max_batch_size = 4;
    cfg.max_resident_requests = 4;
    cfg.decode_input_tokens = 1;
    cfg.overlap_schedule_depth = 0;
    cfg.enable_kv_cache_events = true;
    cfg.per_group_events = per_group_events;
    cfg.cache_groups = std::move(groups);
    return cfg;
}

CacheGroupConfig FullGroup(std::string id = "full_attention") {
    return CacheGroupConfig{.group_id = std::move(id),
                            .block_granularity = kPageTokens,
                            .total_pages = 33,
                            .cache_blocks_per_lcm_block = 1,
                            .attn_kind = AttnKind::kFull};
}

CacheGroupConfig StateGroup(std::string id = "linear_attention") {
    return CacheGroupConfig{.group_id = std::move(id),
                            .block_granularity = 0,
                            .total_pages = 33,
                            .cache_blocks_per_lcm_block = 1,
                            .attn_kind = AttnKind::kState};
}

CacheGroupConfig SwaGroup(std::int32_t window_tokens, std::string id = "sliding_attention", bool replayable = false) {
    return CacheGroupConfig{.group_id = std::move(id),
                            .block_granularity = kPageTokens,
                            .total_pages = 33,
                            .cache_blocks_per_lcm_block = 1,
                            .attn_kind = AttnKind::kSlidingWindow,
                            .sliding_window_tokens = window_tokens,
                            .replayable = replayable};
}

void RunSingleRequestPrompt(Scheduler& sched, const std::string& id, std::vector<std::int32_t> tokens) {
    sched.SubmitRequests({RequestSpec{.request_id = id, .tokens = std::move(tokens), .max_new_tokens = 1}});
    (void)sched.NextExecutionPlan(Scheduler::PlanOptions{.allow_prefill = true, .apply_prefill_watermark = false});
    ExecutionEvent done;
    done.With(forward::ExtendResult{.request_id = id, .tokens = {999}});
    done.With(forward::Finish{.request_id = id});
    sched.Advance(done);
}

}  // namespace

TEST_CASE("KvEventReconcilerTest.PlainFullModelKeepsFlatPathEvenWhenPerGroupEnabled") {
    for (const bool with_replayable_swa : {false, true}) {
        std::vector<CacheGroupConfig> groups{FullGroup()};
        if (with_replayable_swa) {
            groups.push_back(SwaGroup(/*window_tokens=*/4, "replayable_swa", /*replayable=*/true));
        }
        Scheduler flat_sched(MakePerGroupSchedulerConfig(groups, /*per_group_events=*/false));
        Scheduler optin_sched(MakePerGroupSchedulerConfig(groups, /*per_group_events=*/true));

        RunSingleRequestPrompt(flat_sched, "r1", {1, 2, 3, 4, 5, 6});
        RunSingleRequestPrompt(optin_sched, "r1", {1, 2, 3, 4, 5, 6});

        const KvEventBatch flat_store = flat_sched.DrainKvEventBatch();
        const KvEventBatch optin_store = optin_sched.DrainKvEventBatch();
        REQUIRE(flat_store.Size() == 3u);
        CHECK_FALSE(flat_store.HasGroupMetadata());
        CHECK_FALSE(optin_store.HasGroupMetadata());
        CHECK(optin_store.ByteSize() == flat_store.ByteSize());
        ExpectBatchesBitExact(flat_store, optin_store);

        REQUIRE(flat_sched.ClearCache());
        REQUIRE(optin_sched.ClearCache());
        const KvEventBatch flat_rm = flat_sched.DrainKvEventBatch();
        const KvEventBatch optin_rm = optin_sched.DrainKvEventBatch();
        CHECK_FALSE(optin_rm.HasGroupMetadata());
        CHECK(optin_rm.ByteSize() == flat_rm.ByteSize());
        ExpectBatchesBitExact(flat_rm, optin_rm);
    }
}

TEST_CASE("KvEventReconcilerTest.PerGroupFalsePreservesFlatDynamoParityOnHybrids") {
    for (const auto& groups : std::vector<std::vector<CacheGroupConfig>>{
             {FullGroup(), StateGroup()},
             {FullGroup(), SwaGroup(/*window_tokens=*/4)},
             {FullGroup(), StateGroup(), SwaGroup(/*window_tokens=*/4)},
         }) {
        Scheduler sched(MakePerGroupSchedulerConfig(groups, /*per_group_events=*/false));
        RunSingleRequestPrompt(sched, "r1", {1, 2, 3, 4, 5, 6, 7, 8});
        const KvEventBatch batch = sched.DrainKvEventBatch();
        REQUIRE(batch.Size() == 4u);
        CHECK_FALSE(batch.HasGroupMetadata());
        for (const auto& event : batch.ToEvents()) {
            const auto& stored = std::get<KvBlockStoredEvent>(event);
            CHECK_FALSE(stored.group_idx.has_value());
            CHECK(stored.spec_kind == KvEventSpecKind::kNone);
            CHECK_FALSE(stored.sliding_window.has_value());
        }
    }
}

TEST_CASE("KvEventReconcilerTest.PerGroupTrueCoversAllSixHybridAndNonFullLayouts") {
    const std::vector<std::int32_t> tokens{1, 2, 3, 4, 5, 6, 7, 8};
    const std::uint64_t h0 = HashKvBlock(std::array<std::int32_t, 2>{1, 2}, std::nullopt);
    const std::uint64_t h1 = HashKvBlock(std::array<std::int32_t, 2>{3, 4}, h0);
    const std::uint64_t h2 = HashKvBlock(std::array<std::int32_t, 2>{5, 6}, h1);
    const std::uint64_t h3 = HashKvBlock(std::array<std::int32_t, 2>{7, 8}, h2);

    auto collect_stores = [](const KvEventBatch& batch) {
        std::map<std::uint32_t, std::vector<std::tuple<std::uint64_t, KvEventSpecKind, std::optional<std::uint32_t>>>>
            by_group;
        for (const auto& ev : batch.ToEvents()) {
            const auto& s = std::get<KvBlockStoredEvent>(ev);
            REQUIRE(s.group_idx.has_value());
            by_group[*s.group_idx].emplace_back(s.block_hashes.front(), s.spec_kind, s.sliding_window);
        }
        return by_group;
    };
    auto collect_removes = [](const KvEventBatch& batch) {
        std::map<std::uint32_t, std::vector<std::uint64_t>> by_group;
        for (const auto& ev : batch.ToEvents()) {
            const auto& r = std::get<KvBlockRemovedEvent>(ev);
            REQUIRE(r.group_idx.has_value());
            by_group[*r.group_idx].push_back(r.block_hashes.front());
        }
        return by_group;
    };

    SECTION("1. Full + State") {
        Scheduler sched(MakePerGroupSchedulerConfig({FullGroup(), StateGroup()}, /*per_group_events=*/true));
        RunSingleRequestPrompt(sched, "r1", tokens);
        const KvEventBatch stored = sched.DrainKvEventBatch();
        REQUIRE(stored.HasGroupMetadata());
        const auto by_g = collect_stores(stored);
        REQUIRE(by_g.size() == 2u);
        CHECK(by_g.at(0).size() == 4u);
        CHECK(std::get<1>(by_g.at(0)[0]) == KvEventSpecKind::kFullAttention);
        // State checkpoint lands at prompt end (h3).
        REQUIRE(by_g.at(1).size() == 1u);
        CHECK(std::get<0>(by_g.at(1)[0]) == h3);
        CHECK(std::get<1>(by_g.at(1)[0]) == KvEventSpecKind::kMamba);
        CHECK_FALSE(std::get<2>(by_g.at(1)[0]).has_value());

        REQUIRE(sched.ClearCache());
        const auto rem = collect_removes(sched.DrainKvEventBatch());
        CHECK(rem.at(0) == (std::vector<std::uint64_t>{h3, h2, h1, h0}));
        CHECK(rem.at(1) == (std::vector<std::uint64_t>{h3}));
    }

    SECTION("2. Full + SWA") {
        Scheduler sched(MakePerGroupSchedulerConfig({FullGroup(), SwaGroup(4)}, /*per_group_events=*/true));
        RunSingleRequestPrompt(sched, "r1", tokens);
        const KvEventBatch stored = sched.DrainKvEventBatch();
        REQUIRE(stored.HasGroupMetadata());
        const auto by_g = collect_stores(stored);
        REQUIRE(by_g.size() == 2u);
        CHECK(by_g.at(0).size() == 4u);
        // Window=4 tokens over 8-token prompt retains trailing pages h2 and h3.
        REQUIRE(by_g.at(1).size() == 2u);
        CHECK(std::get<0>(by_g.at(1)[0]) == h2);
        CHECK(std::get<0>(by_g.at(1)[1]) == h3);
        CHECK(std::get<1>(by_g.at(1)[0]) == KvEventSpecKind::kSlidingWindow);
        CHECK(std::get<2>(by_g.at(1)[0]) == 4u);

        REQUIRE(sched.ClearCache());
        const auto rem = collect_removes(sched.DrainKvEventBatch());
        CHECK(rem.at(0) == (std::vector<std::uint64_t>{h3, h2, h1, h0}));
        CHECK(rem.at(1) == (std::vector<std::uint64_t>{h3, h2}));
    }

    SECTION("3. Full + State + SWA") {
        Scheduler sched(
            MakePerGroupSchedulerConfig({FullGroup(), StateGroup(), SwaGroup(4)}, /*per_group_events=*/true));
        RunSingleRequestPrompt(sched, "r1", tokens);
        const auto by_g = collect_stores(sched.DrainKvEventBatch());
        REQUIRE(by_g.size() == 3u);
        CHECK(by_g.at(0).size() == 4u);
        CHECK(std::get<1>(by_g.at(0)[0]) == KvEventSpecKind::kFullAttention);
        REQUIRE(by_g.at(1).size() == 1u);
        CHECK(std::get<0>(by_g.at(1)[0]) == h3);
        CHECK(std::get<1>(by_g.at(1)[0]) == KvEventSpecKind::kMamba);
        REQUIRE(by_g.at(2).size() == 2u);
        CHECK(std::get<0>(by_g.at(2)[0]) == h2);
        CHECK(std::get<0>(by_g.at(2)[1]) == h3);
        CHECK(std::get<1>(by_g.at(2)[0]) == KvEventSpecKind::kSlidingWindow);
        CHECK(std::get<2>(by_g.at(2)[0]) == 4u);
    }

    SECTION("4. State-only") {
        CHECK_THROWS_AS(Scheduler(MakePerGroupSchedulerConfig({StateGroup()}, /*per_group_events=*/false)),
                        std::invalid_argument);
        Scheduler sched(MakePerGroupSchedulerConfig({StateGroup()}, /*per_group_events=*/true));
        RunSingleRequestPrompt(sched, "r1", tokens);
        const KvEventBatch batch = sched.DrainKvEventBatch();
        const auto by_g = collect_stores(batch);
        REQUIRE(by_g.size() == 1u);
        REQUIRE(by_g.at(0).size() == 1u);
        CHECK(std::get<0>(by_g.at(0)[0]) == h3);
        CHECK(std::get<1>(by_g.at(0)[0]) == KvEventSpecKind::kMamba);
        // Sparse State checkpoint elides its absent predecessor h2.
        CHECK(std::get<KvBlockStoredEvent>(batch.ToEvents()[0]).parent_block_hash == std::nullopt);
        REQUIRE(sched.ClearCache());
        CHECK(collect_removes(sched.DrainKvEventBatch()).at(0) == (std::vector<std::uint64_t>{h3}));
    }

    SECTION("5. SWA-only") {
        CHECK_THROWS_AS(Scheduler(MakePerGroupSchedulerConfig({SwaGroup(4)}, /*per_group_events=*/false)),
                        std::invalid_argument);
        Scheduler sched(MakePerGroupSchedulerConfig({SwaGroup(4)}, /*per_group_events=*/true));
        RunSingleRequestPrompt(sched, "r1", tokens);
        const KvEventBatch batch = sched.DrainKvEventBatch();
        const auto events = batch.ToEvents();
        const auto by_g = collect_stores(batch);
        REQUIRE(by_g.size() == 1u);
        REQUIRE(by_g.at(0).size() == 2u);
        CHECK(std::get<0>(by_g.at(0)[0]) == h2);
        CHECK(std::get<0>(by_g.at(0)[1]) == h3);
        CHECK(std::get<1>(by_g.at(0)[0]) == KvEventSpecKind::kSlidingWindow);
        CHECK(std::get<2>(by_g.at(0)[0]) == 4u);
        // Window head h2 elides absent parent h1; h3 chains cleanly off visible h2.
        CHECK(std::get<KvBlockStoredEvent>(events[0]).parent_block_hash == std::nullopt);
        CHECK(std::get<KvBlockStoredEvent>(events[1]).parent_block_hash == h2);
        REQUIRE(sched.ClearCache());
        CHECK(collect_removes(sched.DrainKvEventBatch()).at(0) == (std::vector<std::uint64_t>{h3, h2}));
    }

    SECTION("6. State + SWA") {
        CHECK_THROWS_AS(Scheduler(MakePerGroupSchedulerConfig({StateGroup(), SwaGroup(4)}, /*per_group_events=*/false)),
                        std::invalid_argument);
        Scheduler sched(MakePerGroupSchedulerConfig({StateGroup(), SwaGroup(4)}, /*per_group_events=*/true));
        RunSingleRequestPrompt(sched, "r1", tokens);
        const KvEventBatch batch = sched.DrainKvEventBatch();
        const auto by_g = collect_stores(batch);
        REQUIRE(by_g.size() == 2u);
        REQUIRE(by_g.at(0).size() == 1u);
        CHECK(std::get<0>(by_g.at(0)[0]) == h3);
        CHECK(std::get<1>(by_g.at(0)[0]) == KvEventSpecKind::kMamba);
        REQUIRE(by_g.at(1).size() == 2u);
        CHECK(std::get<0>(by_g.at(1)[0]) == h2);
        CHECK(std::get<0>(by_g.at(1)[1]) == h3);
        CHECK(std::get<1>(by_g.at(1)[0]) == KvEventSpecKind::kSlidingWindow);
        CHECK(std::get<2>(by_g.at(1)[0]) == 4u);
        for (const auto& ev : batch.ToEvents()) {
            const auto& s = std::get<KvBlockStoredEvent>(ev);
            if (*s.group_idx == 1u && s.block_hashes.front() == h2) {
                // Window head h2 elides absent parent h1.
                CHECK(s.parent_block_hash == std::nullopt);
            } else {
                // Both SWA(h3) and State(h3) share visible parent h2.
                CHECK(s.parent_block_hash == h2);
            }
        }
        REQUIRE(sched.ClearCache());
        const auto rem = collect_removes(sched.DrainKvEventBatch());
        CHECK(rem.at(0) == (std::vector<std::uint64_t>{h3}));
        CHECK(rem.at(1) == (std::vector<std::uint64_t>{h3, h2}));
    }
}

TEST_CASE("KvEventReconcilerTest.PerGroupSwaMultiGranularityPartialWindowPages") {
    constexpr std::int32_t kPrefixGran = 64;
    constexpr std::int32_t kSwaBlockGran = 16;  // 4 SWA sub-blocks per prefix page
    auto make_cfg = [&](std::int32_t window_tokens) {
        SchedulerConfig cfg;
        cfg.prefix_granularity = kPrefixGran;
        cfg.device_allocator.total_pages = 33;
        cfg.host_allocator.total_pages = 0;
        cfg.snapshot_allocator.total_pages = 1;
        cfg.disable_l2_cache = true;
        cfg.enable_l3_storage = false;
        cfg.max_scheduled_tokens = 256;
        cfg.max_batch_size = 4;
        cfg.max_resident_requests = 4;
        cfg.decode_input_tokens = 1;
        cfg.overlap_schedule_depth = 0;
        cfg.enable_kv_cache_events = true;
        cfg.per_group_events = true;
        cfg.cache_groups = {
            CacheGroupConfig{.group_id = "full_attention",
                             .block_granularity = kPrefixGran,
                             .total_pages = 33,
                             .cache_blocks_per_lcm_block = 1,
                             .attn_kind = AttnKind::kFull},
            CacheGroupConfig{.group_id = "sliding_attention",
                             .block_granularity = kSwaBlockGran,
                             .total_pages = 33 * 4,
                             .cache_blocks_per_lcm_block = 4,
                             .attn_kind = AttnKind::kSlidingWindow,
                             .sliding_window_tokens = window_tokens},
        };
        return cfg;
    };

    std::vector<std::int32_t> tokens(128);
    for (std::size_t i = 0; i < tokens.size(); ++i) tokens[i] = static_cast<std::int32_t>(i + 1);
    const std::uint64_t p0 = HashKvBlock(std::span<const std::int32_t>(tokens.data(), 64), std::nullopt);
    const std::uint64_t p1 = HashKvBlock(std::span<const std::int32_t>(tokens.data() + 64, 64), p0);

    SECTION("sliding_window < prefix_granularity (W=32, page=64, block=16)") {
        Scheduler sched(make_cfg(/*window_tokens=*/32));
        RunSingleRequestPrompt(sched, "r32", tokens);
        const auto events = sched.DrainKvEventBatch().ToEvents();
        std::vector<std::uint64_t> swa_hashes;
        for (const auto& ev : events) {
            const auto& s = std::get<KvBlockStoredEvent>(ev);
            if (s.group_idx == 1u) {
                CHECK(s.spec_kind == KvEventSpecKind::kSlidingWindow);
                CHECK(s.sliding_window == 32u);
                swa_hashes.push_back(s.block_hashes.front());
            }
        }
        // Trailing 32 tokens lie in the last 2 sub-blocks of p1; p1 must NOT be dropped.
        CHECK(swa_hashes == (std::vector<std::uint64_t>{p1}));
    }

    SECTION("sliding_window not a multiple of prefix_granularity (W=80, page=64, block=16)") {
        Scheduler sched(make_cfg(/*window_tokens=*/80));
        RunSingleRequestPrompt(sched, "r80", tokens);
        const auto events = sched.DrainKvEventBatch().ToEvents();
        std::vector<std::uint64_t> swa_hashes;
        for (const auto& ev : events) {
            const auto& s = std::get<KvBlockStoredEvent>(ev);
            if (s.group_idx == 1u) {
                CHECK(s.spec_kind == KvEventSpecKind::kSlidingWindow);
                CHECK(s.sliding_window == 80u);
                swa_hashes.push_back(s.block_hashes.front());
            }
        }
        // 80-token window over 128-token prompt covers partial leading page p0 (1 sub-block) + full p1 (4 sub-blocks).
        CHECK(swa_hashes == (std::vector<std::uint64_t>{p0, p1}));
    }
}

TEST_CASE("KvEventReconcilerTest.RealCoordinatorHoleEvictionSafeForMainAndNonMainGroups") {
    BlockPool device_pool(32, {1, 1, 1});
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = 8,
                       .cache_blocks_per_lcm_block = 1,
                       .block_granularity = kPageTokens},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    auto coordinator = MakeCoordinator(specs, kPageTokens, device_pool, /*enable_l3_storage=*/false,
                                       /*host_pool=*/nullptr, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                       /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                       /*checkpoint_retention_requests=*/0);
    KvEventReconciler reconciler{coordinator, kPageTokens, /*enabled=*/true, /*per_group_events=*/true};
    REQUIRE(reconciler.PerGroupActive());

    Request req(RequestSpec{.request_id = "hole", .tokens = {1, 2, 3, 4, 5, 6, 7, 8}}, kPageTokens,
                /*awaits_bootstrap=*/false);
    const std::span<const std::string> hashes = req.PromptPrefixHashes();
    REQUIRE(hashes.size() == 4u);
    const std::uint64_t hA = HashKvBlock(std::array<std::int32_t, 2>{1, 2}, std::nullopt);
    const std::uint64_t hB = HashKvBlock(std::array<std::int32_t, 2>{3, 4}, hA);
    const std::uint64_t hC = HashKvBlock(std::array<std::int32_t, 2>{5, 6}, hB);
    const std::uint64_t hD = HashKvBlock(std::array<std::int32_t, 2>{7, 8}, hC);

    auto publish_page_in_group = [&](std::uint32_t group_id, std::size_t page_idx) {
        CacheBlockRef block = device_pool.AcquireBlock(group_id);
        REQUIRE(block);
        coordinator.CacheDeviceBlock(
            block, CacheKey{.group_id = group_id, .content_hash = ContentHash{hashes[page_idx]}},
            static_cast<std::int32_t>(page_idx), CacheBoundaryKind::kEndpoint, /*access_epoch=*/1);
    };

    // 1. Publish A -> B -> C across Full (0), SWA (1), and Mamba checkpoint at C (2).
    reconciler.RegisterPrefixPages(req, hashes, 0, 3);
    for (std::size_t p = 0; p < 3; ++p) {
        publish_page_in_group(0, p);
        publish_page_in_group(1, p);
    }
    publish_page_in_group(2, 2);

    std::map<std::uint64_t, std::optional<std::uint64_t>> main_visible;
    std::map<std::uint32_t, std::set<std::uint64_t>> non_main_visible;
    auto apply_compressed = [&](const KvEventBatch& batch) {
        for (const auto& ev : batch.ToEvents()) {
            if (const auto* r = std::get_if<KvBlockRemovedEvent>(&ev)) {
                REQUIRE(r->group_idx.has_value());
                const std::uint32_t g = *r->group_idx;
                for (const std::uint64_t h : r->block_hashes) {
                    if (g == 0) {
                        REQUIRE(main_visible.erase(h) == 1u);
                        bool erased = true;
                        while (erased) {
                            erased = false;
                            for (auto it = main_visible.begin(); it != main_visible.end();) {
                                if (it->second.has_value() && !main_visible.contains(*it->second)) {
                                    it = main_visible.erase(it);
                                    erased = true;
                                } else {
                                    ++it;
                                }
                            }
                        }
                    } else {
                        REQUIRE(non_main_visible[g].erase(h) == 1u);
                    }
                }
            } else {
                const auto& s = std::get<KvBlockStoredEvent>(ev);
                REQUIRE(s.group_idx.has_value());
                const std::uint32_t g = *s.group_idx;
                const std::uint64_t h = s.block_hashes.front();
                if (g == 0) {
                    if (s.parent_block_hash.has_value()) {
                        REQUIRE(main_visible.contains(*s.parent_block_hash));
                    }
                    REQUIRE(main_visible.emplace(h, s.parent_block_hash).second);
                } else {
                    REQUIRE(main_visible.contains(h));
                    REQUIRE(non_main_visible[g].insert(h).second);
                }
            }
        }
    };

    const KvEventBatch b1 = reconciler.DrainBatch(/*disk_routes_enabled=*/false);
    REQUIRE(b1.Size() == 7u);  // Full(A,B,C) + SWA(A,B,C) + Mamba(C)
    apply_compressed(b1);

    // 2. Evict B from Full and SWA while C stays resident in Full, SWA, and Mamba.
    for (const std::uint32_t g : {0u, 1u}) {
        const CacheKey key_b{.group_id = g, .content_hash = ContentHash{hashes[1]}};
        const auto loc = CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, g, key_b);
        REQUIRE(loc.has_value());
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, g, *loc));
    }
    const KvEventBatch b2 = reconciler.DrainBatch(/*disk_routes_enabled=*/false);
    REQUIRE(b2.Size() == 5u);  // C withdrawn from Mamba(2), SWA(1), Full(0), then B from SWA(1), Full(0)
    apply_compressed(b2);
    CHECK(main_visible.size() == 1u);
    CHECK(main_visible.contains(hA));
    CHECK(non_main_visible[1] == (std::set<std::uint64_t>{hA}));
    CHECK(non_main_visible[2].empty());

    // 3. Restore B(parent=A) in Full and SWA: still-resident C republishes across all 3 groups.
    reconciler.RegisterPrefixPages(req, hashes, 1, 2);
    publish_page_in_group(0, 1);
    publish_page_in_group(1, 1);
    const KvEventBatch b3 = reconciler.DrainBatch(/*disk_routes_enabled=*/false);
    REQUIRE(b3.Size() == 5u);
    apply_compressed(b3);
    CHECK(main_visible.size() == 3u);
    CHECK(non_main_visible[1] == (std::set<std::uint64_t>{hA, hB, hC}));
    CHECK(non_main_visible[2] == (std::set<std::uint64_t>{hC}));

    // 4. Publish D(parent=C) across Full, SWA, and Mamba: succeeds with zero missing-parent errors.
    reconciler.RegisterPrefixPages(req, hashes, 3, 4);
    publish_page_in_group(0, 3);
    publish_page_in_group(1, 3);
    publish_page_in_group(2, 3);
    const KvEventBatch b4 = reconciler.DrainBatch(/*disk_routes_enabled=*/false);
    REQUIRE(b4.Size() == 3u);
    apply_compressed(b4);
    CHECK(main_visible.size() == 4u);
    CHECK(main_visible.contains(hD));
    CHECK(non_main_visible[1] == (std::set<std::uint64_t>{hA, hB, hC, hD}));
    CHECK(non_main_visible[2] == (std::set<std::uint64_t>{hC, hD}));
}

TEST_CASE("KvEventReconcilerTest.PerGroupDiskRouteToggleAndMultiTierTracking") {
    BlockPool device_pool(16, {1, 1});
    BlockPool host_pool(16, {1, 1});
    BlockPool disk_pool(16, {1, 1});
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPageTokens},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    auto coordinator = MakeCoordinator(specs, kPageTokens, device_pool, /*enable_l3_storage=*/false, &host_pool,
                                       &disk_pool, /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                       /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
    KvEventReconciler reconciler{coordinator, kPageTokens, /*enabled=*/true, /*per_group_events=*/true};
    REQUIRE(reconciler.PerGroupActive());

    Request req(RequestSpec{.request_id = "disk_pg", .tokens = {41, 42}}, kPageTokens, /*awaits_bootstrap=*/false);
    const std::span<const std::string> hashes = req.PromptPrefixHashes();
    REQUIRE(hashes.size() == 1u);
    reconciler.RegisterPrefixPages(req, hashes, 0, 1);

    for (const std::uint32_t g : {0u, 1u}) {
        const CacheKey key{.group_id = g, .content_hash = ContentHash{hashes[0]}};
        CacheBlockRef dev = device_pool.AcquireBlock(g);
        REQUIRE(dev);
        coordinator.CacheDeviceBlock(dev, key, 0, CacheBoundaryKind::kEndpoint, 1);

        CacheBlockRef host = coordinator.Host().AcquireHostBlock(g, 0);
        REQUIRE(host);
        coordinator.Host().CacheHostBlock(host, key, std::nullopt);
        const auto host_entry = coordinator.Store().Groups()[g].Index().Inspect(host_pool, key);
        REQUIRE(host_entry.has_value());

        const std::array<std::uint32_t, 1> gids{g};
        const std::array<std::int32_t, 1> buckets{0};
        auto disk_alloc = coordinator.Disk().AcquireDiskBlocks(gids, buckets);
        REQUIRE(disk_alloc.allocated == 1u);
        coordinator.Disk().CacheDiskBlock(disk_alloc.blocks[0], key, host_entry->metadata);
    }

    const KvEventBatch initial = reconciler.DrainBatch(/*disk_routes_enabled=*/true);
    CHECK(initial.Size() == 6u);  // 2 groups x 3 media

    // Toggle disk off: removes both groups from Disk only.
    const KvEventBatch disk_off = reconciler.DrainBatch(/*disk_routes_enabled=*/false);
    REQUIRE(disk_off.Size() == 2u);
    for (const auto& ev : disk_off.ToEvents()) {
        CHECK(std::get<KvBlockRemovedEvent>(ev).medium == KvEventMedium::kDisk);
    }
    // Toggle disk back on: restores both groups on Disk.
    const KvEventBatch disk_on = reconciler.DrainBatch(/*disk_routes_enabled=*/true);
    REQUIRE(disk_on.Size() == 2u);
    for (const auto& ev : disk_on.ToEvents()) {
        CHECK(std::get<KvBlockStoredEvent>(ev).medium == KvEventMedium::kDisk);
    }
}

TEST_CASE("KvEventReconcilerTest.PerGroupSwaPartialHostEvictionWithdrawsHostWhileKeepingDisk") {
    // Prefix granularity = 4, SWA block granularity = 2 -> 2 SWA sub-blocks per
    // page (window = 8, sink = 2). Evicting ONE of the 2 required SWA sub-blocks
    // at the tip from Host must withdraw Host SWA while Disk SWA stays published.
    constexpr std::int32_t kPage4 = 4;
    BlockPool device_pool(24, {1, 2});
    BlockPool host_pool(24, {1, 2});
    BlockPool disk_pool(24, {1, 2});
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPage4},
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = 8,
                       .sink_tokens = 2,
                       .cache_blocks_per_lcm_block = 2,
                       .block_granularity = 2},
    };
    auto coordinator = MakeCoordinator(specs, kPage4, device_pool, /*enable_l3_storage=*/false, &host_pool, &disk_pool,
                                       /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                       /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
    KvEventReconciler reconciler{coordinator, kPage4, /*enabled=*/true, /*per_group_events=*/true};
    REQUIRE(reconciler.PerGroupActive());

    Request req(RequestSpec{.request_id = "swa_partial", .tokens = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}}, kPage4,
                /*awaits_bootstrap=*/false);
    const std::span<const std::string> hashes = req.PromptPrefixHashes();
    REQUIRE(hashes.size() == 3u);
    reconciler.RegisterPrefixPages(req, hashes, 0, 3);

    // Populate Full (1 block/page) and SWA (2 blocks/page on pages 1..2, sink offset 0 on page 0)
    // on both Host and Disk.
    for (std::size_t p = 0; p < 3; ++p) {
        const ContentHash h{hashes[p]};
        const CacheKey full_key{.group_id = 0, .content_hash = h, .page_offset = 0};
        CacheBlockRef host_f = coordinator.Host().AcquireHostBlock(0, 0);
        REQUIRE(host_f);
        coordinator.Host().CacheHostBlock(host_f, full_key, std::nullopt);
        const auto host_f_entry = coordinator.Store().Groups()[0].Index().Inspect(host_pool, full_key);
        REQUIRE(host_f_entry.has_value());
        const std::array<std::uint32_t, 1> g0{0};
        const std::array<std::int32_t, 1> b0{0};
        auto disk_f = coordinator.Disk().AcquireDiskBlocks(g0, b0);
        REQUIRE(disk_f.allocated == 1u);
        coordinator.Disk().CacheDiskBlock(disk_f.blocks[0], full_key, host_f_entry->metadata);

        const std::vector<std::int32_t> offsets =
            (p == 0) ? std::vector<std::int32_t>{0} : std::vector<std::int32_t>{0, 1};
        for (const std::int32_t off : offsets) {
            const CacheKey swa_key{.group_id = 1, .content_hash = h, .page_offset = off};
            CacheBlockRef host_s = coordinator.Host().AcquireHostBlock(1, 0);
            REQUIRE(host_s);
            coordinator.Host().CacheHostBlock(host_s, swa_key, std::nullopt);
            const auto host_s_entry = coordinator.Store().Groups()[1].Index().Inspect(host_pool, swa_key);
            REQUIRE(host_s_entry.has_value());
            const std::array<std::uint32_t, 1> g1{1};
            auto disk_s = coordinator.Disk().AcquireDiskBlocks(g1, b0);
            REQUIRE(disk_s.allocated == 1u);
            coordinator.Disk().CacheDiskBlock(disk_s.blocks[0], swa_key, host_s_entry->metadata);
        }
    }

    const KvEventBatch initial = reconciler.DrainBatch(/*disk_routes_enabled=*/true);
    // All 3 Full pages on Host+Disk (6) + SWA pages 1..2 on Host+Disk (4) = 10 stores (page 0 has no linked children).
    REQUIRE(initial.Size() >= 10u);

    // Evict ONLY ONE of the two required SWA sub-blocks at tip page 2 from Host.
    const CacheKey tip_swa_off0{.group_id = 1, .content_hash = ContentHash{hashes[2]}, .page_offset = 0};
    const auto tip_entry = coordinator.Store().Groups()[1].Index().Inspect(host_pool, tip_swa_off0);
    REQUIRE(tip_entry.has_value());
    REQUIRE(coordinator.Store().Groups()[1].Index().Evict(host_pool, tip_entry->location).has_value());

    const KvEventBatch after_partial = reconciler.DrainBatch(/*disk_routes_enabled=*/true);
    REQUIRE(after_partial.Size() == 1u);
    const auto partial_events = after_partial.ToEvents();
    const auto& removed = std::get<KvBlockRemovedEvent>(partial_events[0]);
    CHECK(removed.group_idx == 1u);
    CHECK(removed.medium == KvEventMedium::kHost);
    const std::uint64_t h0 = HashKvBlock(std::array<std::int32_t, 4>{1, 2, 3, 4}, std::nullopt);
    const std::uint64_t h1 = HashKvBlock(std::array<std::int32_t, 4>{5, 6, 7, 8}, h0);
    const std::uint64_t h2 = HashKvBlock(std::array<std::int32_t, 4>{9, 10, 11, 12}, h1);
    CHECK(removed.block_hashes == std::vector<std::uint64_t>{h2});
}

TEST_CASE("KvEventReconcilerTest.PerGroupSwaSplitDeviceHostLongSinkAndNearIntMaxWindow") {
    SECTION("1. Split Device-prefix / Host-suffix window (page=64, block=16, W=80)") {
        constexpr std::int32_t kPage64 = 64;
        BlockPool device_pool(24, {1, 4});
        BlockPool host_pool(24, {1, 4});
        const std::array specs{
            CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPage64},
            CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                           .sliding_window = 80,
                           .cache_blocks_per_lcm_block = 4,
                           .block_granularity = 16},
        };
        auto coordinator = MakeCoordinator(specs, kPage64, device_pool, /*enable_l3_storage=*/false, &host_pool,
                                           /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                           /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                           /*checkpoint_retention_requests=*/0);
        KvEventReconciler reconciler{coordinator, kPage64, /*enabled=*/true, /*per_group_events=*/true};

        std::vector<std::int32_t> tokens(128);
        for (std::size_t i = 0; i < tokens.size(); ++i) tokens[i] = static_cast<std::int32_t>(i + 1);
        Request req(RequestSpec{.request_id = "split_dh", .tokens = tokens}, kPage64, /*awaits_bootstrap=*/false);
        const std::span<const std::string> hashes = req.PromptPrefixHashes();
        REQUIRE(hashes.size() == 2u);
        reconciler.RegisterPrefixPages(req, hashes, 0, 1);

        // Link publication parent->child just as CacheCompletedBlocks / CacheWrittenHostBlocks do.
        CompletedPages completed;
        completed.prefix_hashes = hashes;
        auto pub_hold = CacheCoordinatorTestAccess::Store(coordinator).Boundaries().LinkPublication(completed);

        // Page 0: Full + SWA offset 3 ONLY on Device (leading partial window for T=128).
        CacheBlockRef dev_f0 = device_pool.AcquireBlock(0);
        REQUIRE(dev_f0);
        coordinator.CacheDeviceBlock(dev_f0, CacheKey{.group_id = 0, .content_hash = ContentHash{hashes[0]}}, 0,
                                     CacheBoundaryKind::kEndpoint, 1);
        CacheBlockRef dev_s0 = device_pool.AcquireBlock(1);
        REQUIRE(dev_s0);
        coordinator.CacheDeviceBlock(dev_s0,
                                     CacheKey{.group_id = 1, .content_hash = ContentHash{hashes[0]}, .page_offset = 3},
                                     0, CacheBoundaryKind::kEndpoint, 1);
        // Drain 1 (before Page 1 lands on Host): Page 0 partial offset 3 is NOT yet justified.
        const auto drain1 = reconciler.DrainBatch(/*disk_routes_enabled=*/false).ToEvents();
        REQUIRE(drain1.size() == 1u);
        CHECK(std::get<KvBlockStoredEvent>(drain1[0]).group_idx == 0u);

        // Page 1: Full + SWA offsets 0..3 ONLY on Host (split Device-prefix / Host-suffix window).
        // Arriving on Host re-reconciles Page 0 so Page 0 publishes SWA on Device in Drain 2.
        reconciler.RegisterPrefixPages(req, hashes, 1, 2);
        CacheBlockRef host_f1 = coordinator.Host().AcquireHostBlock(0, 0);
        REQUIRE(host_f1);
        coordinator.Host().CacheHostBlock(host_f1, CacheKey{.group_id = 0, .content_hash = ContentHash{hashes[1]}},
                                          std::nullopt);
        for (std::int32_t off = 0; off < 4; ++off) {
            CacheBlockRef host_s1 = coordinator.Host().AcquireHostBlock(1, 0);
            REQUIRE(host_s1);
            coordinator.Host().CacheHostBlock(
                host_s1, CacheKey{.group_id = 1, .content_hash = ContentHash{hashes[1]}, .page_offset = off},
                std::nullopt);
        }
        pub_hold.reset();

        const auto events = reconciler.DrainBatch(/*disk_routes_enabled=*/false).ToEvents();
        bool saw_p0_swa_device = false;
        bool saw_p1_swa_host = false;
        const std::uint64_t p0 = HashKvBlock(std::span<const std::int32_t>(tokens.data(), 64), std::nullopt);
        const std::uint64_t p1 = HashKvBlock(std::span<const std::int32_t>(tokens.data() + 64, 64), p0);
        for (const auto& ev : events) {
            const auto& s = std::get<KvBlockStoredEvent>(ev);
            if (s.group_idx == 1u && s.medium == KvEventMedium::kDevice && s.block_hashes.front() == p0) {
                saw_p0_swa_device = true;
            }
            if (s.group_idx == 1u && s.medium == KvEventMedium::kHost && s.block_hashes.front() == p1) {
                saw_p1_swa_host = true;
            }
        }
        CHECK(saw_p0_swa_device);
        CHECK(saw_p1_swa_host);
    }

    SECTION("2. Long-prompt sink-only page (page=64, block=16, W=64, sink=16, prompt=320)") {
        constexpr std::int32_t kPage64 = 64;
        SchedulerConfig cfg;
        cfg.prefix_granularity = kPage64;
        cfg.device_allocator.total_pages = 33;
        cfg.host_allocator.total_pages = 0;
        cfg.snapshot_allocator.total_pages = 1;
        cfg.disable_l2_cache = true;
        cfg.enable_l3_storage = false;
        cfg.max_scheduled_tokens = 512;
        cfg.max_batch_size = 4;
        cfg.max_resident_requests = 4;
        cfg.decode_input_tokens = 1;
        cfg.overlap_schedule_depth = 0;
        cfg.enable_kv_cache_events = true;
        cfg.per_group_events = true;
        cfg.cache_groups = {
            CacheGroupConfig{.group_id = "full_attention",
                             .block_granularity = kPage64,
                             .total_pages = 33,
                             .cache_blocks_per_lcm_block = 1,
                             .attn_kind = AttnKind::kFull},
            CacheGroupConfig{.group_id = "sliding_attention",
                             .block_granularity = 16,
                             .total_pages = 33 * 4,
                             .cache_blocks_per_lcm_block = 4,
                             .attn_kind = AttnKind::kSlidingWindow,
                             .sliding_window_tokens = 64,
                             .sink_tokens = 16},
        };
        Scheduler sched(cfg);
        std::vector<std::int32_t> tokens(320);  // 5 pages; intermediate pages 1..3 have 0 SWA entries (> 64 + 64)
        for (std::size_t i = 0; i < tokens.size(); ++i) tokens[i] = static_cast<std::int32_t>(i + 1);
        RunSingleRequestPrompt(sched, "long_sink", tokens);

        const std::uint64_t p0 = HashKvBlock(std::span<const std::int32_t>(tokens.data(), 64), std::nullopt);
        std::uint64_t prev = p0;
        for (std::size_t p = 1; p < 5; ++p) {
            prev = HashKvBlock(std::span<const std::int32_t>(tokens.data() + p * 64, 64), prev);
        }
        const std::uint64_t p4 = prev;

        std::vector<std::uint64_t> swa_hashes;
        for (const auto& ev : sched.DrainKvEventBatch().ToEvents()) {
            const auto& s = std::get<KvBlockStoredEvent>(ev);
            if (s.group_idx == 1u) {
                swa_hashes.push_back(s.block_hashes.front());
            }
        }
        // Page 0 holds sink block offset 0; page 4 holds trailing window offsets 0..3.
        CHECK(swa_hashes == (std::vector<std::uint64_t>{p0, p4}));
    }

    SECTION("3. Partial eviction of required suffix sub-block on W=32, page=64, block=16") {
        constexpr std::int32_t kPage64 = 64;
        BlockPool device_pool(24, {1, 4});
        const std::array specs{
            CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPage64},
            CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                           .sliding_window = 32,
                           .cache_blocks_per_lcm_block = 4,
                           .block_granularity = 16},
        };
        auto coordinator = MakeCoordinator(specs, kPage64, device_pool, /*enable_l3_storage=*/false,
                                           /*host_pool=*/nullptr, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                           /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                           /*checkpoint_retention_requests=*/0);
        KvEventReconciler reconciler{coordinator, kPage64, /*enabled=*/true, /*per_group_events=*/true};

        std::vector<std::int32_t> tokens(64);
        for (std::size_t i = 0; i < tokens.size(); ++i) tokens[i] = static_cast<std::int32_t>(i + 1);
        Request req(RequestSpec{.request_id = "w32_evict", .tokens = tokens}, kPage64, /*awaits_bootstrap=*/false);
        const std::span<const std::string> hashes = req.PromptPrefixHashes();
        reconciler.RegisterPrefixPages(req, hashes, 0, 1);

        CacheBlockRef f0 = device_pool.AcquireBlock(0);
        REQUIRE(f0);
        coordinator.CacheDeviceBlock(f0, CacheKey{.group_id = 0, .content_hash = ContentHash{hashes[0]}}, 0,
                                     CacheBoundaryKind::kEndpoint, 1);
        for (const std::int32_t off : {2, 3}) {
            CacheBlockRef s0 = device_pool.AcquireBlock(1);
            REQUIRE(s0);
            coordinator.CacheDeviceBlock(
                s0, CacheKey{.group_id = 1, .content_hash = ContentHash{hashes[0]}, .page_offset = off}, 0,
                CacheBoundaryKind::kEndpoint, 1);
        }
        // Both required suffix blocks {2, 3} present -> Full + SWA both publish.
        CHECK(reconciler.DrainBatch(/*disk_routes_enabled=*/false).Size() == 2u);

        // Evict offset 2 (leaving only offset 3): SWA must withdraw immediately.
        const CacheKey key_off2{.group_id = 1, .content_hash = ContentHash{hashes[0]}, .page_offset = 2};
        const auto loc = CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, 1, key_off2);
        REQUIRE(loc.has_value());
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, 1, *loc));

        const auto after = reconciler.DrainBatch(/*disk_routes_enabled=*/false).ToEvents();
        REQUIRE(after.size() == 1u);
        CHECK(std::get<KvBlockRemovedEvent>(after[0]).group_idx == 1u);
    }

    SECTION("4. Near-INT32_MAX sliding_window has zero signed overflow") {
        constexpr std::int32_t kPage4 = 4;
        constexpr std::int32_t kNearMaxWindow = std::numeric_limits<std::int32_t>::max() - 2;
        BlockPool device_pool(24, {1, 2});
        const std::array specs{
            CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPage4},
            CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                           .sliding_window = kNearMaxWindow,
                           .cache_blocks_per_lcm_block = 2,
                           .block_granularity = 2},
        };
        auto coordinator = MakeCoordinator(specs, kPage4, device_pool, /*enable_l3_storage=*/false,
                                           /*host_pool=*/nullptr, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                           /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                           /*checkpoint_retention_requests=*/0);
        KvEventReconciler reconciler{coordinator, kPage4, /*enabled=*/true, /*per_group_events=*/true};

        Request req(RequestSpec{.request_id = "max_win", .tokens = {1, 2, 3, 4}}, kPage4, /*awaits_bootstrap=*/false);
        const std::span<const std::string> hashes = req.PromptPrefixHashes();
        reconciler.RegisterPrefixPages(req, hashes, 0, 1);

        CacheBlockRef f0 = device_pool.AcquireBlock(0);
        REQUIRE(f0);
        coordinator.CacheDeviceBlock(f0, CacheKey{.group_id = 0, .content_hash = ContentHash{hashes[0]}}, 0,
                                     CacheBoundaryKind::kEndpoint, 1);
        for (const std::int32_t off : {0, 1}) {
            CacheBlockRef s0 = device_pool.AcquireBlock(1);
            REQUIRE(s0);
            coordinator.CacheDeviceBlock(
                s0, CacheKey{.group_id = 1, .content_hash = ContentHash{hashes[0]}, .page_offset = off}, 0,
                CacheBoundaryKind::kEndpoint, 1);
        }
        CHECK(reconciler.DrainBatch(/*disk_routes_enabled=*/false).Size() == 2u);

        // Evict offset 0 at T=4 with W=INT32_MAX-2: (W-1)%4 == 0 -> lead_off == 0 -> withdraws with 0 UB!
        const CacheKey key_off0{.group_id = 1, .content_hash = ContentHash{hashes[0]}, .page_offset = 0};
        const auto loc = CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, 1, key_off0);
        REQUIRE(loc.has_value());
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, 1, *loc));

        const auto after = reconciler.DrainBatch(/*disk_routes_enabled=*/false).ToEvents();
        REQUIRE(after.size() == 1u);
        CHECK(std::get<KvBlockRemovedEvent>(after[0]).group_idx == 1u);
    }

    SECTION("5. Partial eviction on tip page with W=80, page=64, block=16 withdraws tip and dependent partial lead") {
        constexpr std::int32_t kPage64 = 64;
        BlockPool device_pool(24, {1, 4});
        const std::array specs{
            CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPage64},
            CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                           .sliding_window = 80,
                           .cache_blocks_per_lcm_block = 4,
                           .block_granularity = 16},
        };
        auto coordinator = MakeCoordinator(specs, kPage64, device_pool, /*enable_l3_storage=*/false,
                                           /*host_pool=*/nullptr, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                           /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                           /*checkpoint_retention_requests=*/0);
        KvEventReconciler reconciler{coordinator, kPage64, /*enabled=*/true, /*per_group_events=*/true};

        std::vector<std::int32_t> tokens(128);
        for (std::size_t i = 0; i < tokens.size(); ++i) tokens[i] = static_cast<std::int32_t>(i + 1);
        Request req(RequestSpec{.request_id = "w80_tip", .tokens = tokens}, kPage64, /*awaits_bootstrap=*/false);
        const std::span<const std::string> hashes = req.PromptPrefixHashes();
        reconciler.RegisterPrefixPages(req, hashes, 0, 2);

        CompletedPages completed;
        completed.prefix_hashes = hashes;
        auto pub_hold = CacheCoordinatorTestAccess::Store(coordinator).Boundaries().LinkPublication(completed);

        // Publish Full (p0, p1), SWA leading partial p0 (offset 3), and SWA tip p1 (offsets 0..3).
        for (std::size_t p = 0; p < 2; ++p) {
            CacheBlockRef f = device_pool.AcquireBlock(0);
            REQUIRE(f);
            coordinator.CacheDeviceBlock(f, CacheKey{.group_id = 0, .content_hash = ContentHash{hashes[p]}},
                                         static_cast<std::int32_t>(p), CacheBoundaryKind::kEndpoint, 1);
        }
        CacheBlockRef s0 = device_pool.AcquireBlock(1);
        REQUIRE(s0);
        coordinator.CacheDeviceBlock(s0,
                                     CacheKey{.group_id = 1, .content_hash = ContentHash{hashes[0]}, .page_offset = 3},
                                     0, CacheBoundaryKind::kEndpoint, 1);
        for (std::int32_t off = 0; off < 4; ++off) {
            CacheBlockRef s1 = device_pool.AcquireBlock(1);
            REQUIRE(s1);
            coordinator.CacheDeviceBlock(
                s1, CacheKey{.group_id = 1, .content_hash = ContentHash{hashes[1]}, .page_offset = off}, 1,
                CacheBoundaryKind::kEndpoint, 1);
        }
        pub_hold.reset();
        REQUIRE(reconciler.DrainBatch(/*disk_routes_enabled=*/false).Size() == 4u);  // Full(p0,p1) + SWA(p0,p1)

        // Evict offsets 0..2 on tip page 1 (leaving only offset 3): tip page 1 requires all 4
        // sub-blocks so SWA(p1) must withdraw, and p0's partial offset 3 loses its justified
        // descendant so SWA(p0) must also withdraw!
        for (const std::int32_t off : {0, 1, 2}) {
            const CacheKey key{.group_id = 1, .content_hash = ContentHash{hashes[1]}, .page_offset = off};
            const auto loc = CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, 1, key);
            REQUIRE(loc.has_value());
            REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, 1, *loc));
        }
        const auto after = reconciler.DrainBatch(/*disk_routes_enabled=*/false).ToEvents();
        REQUIRE(after.size() == 2u);
        CHECK(std::get<KvBlockRemovedEvent>(after[0]).group_idx == 1u);
        CHECK(std::get<KvBlockRemovedEvent>(after[1]).group_idx == 1u);
    }

    SECTION("6. Partial eviction on in-window sink page (page=64, block=16, W=64, sink=16, T=64)") {
        constexpr std::int32_t kPage64 = 64;
        BlockPool device_pool(24, {1, 4});
        const std::array specs{
            CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPage64},
            CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                           .sliding_window = 64,
                           .sink_tokens = 16,
                           .cache_blocks_per_lcm_block = 4,
                           .block_granularity = 16},
        };
        auto coordinator = MakeCoordinator(specs, kPage64, device_pool, /*enable_l3_storage=*/false,
                                           /*host_pool=*/nullptr, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                           /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                           /*checkpoint_retention_requests=*/0);
        KvEventReconciler reconciler{coordinator, kPage64, /*enabled=*/true, /*per_group_events=*/true};

        std::vector<std::int32_t> tokens(64);
        for (std::size_t i = 0; i < tokens.size(); ++i) tokens[i] = static_cast<std::int32_t>(i + 1);
        Request req(RequestSpec{.request_id = "sink_in_win", .tokens = tokens}, kPage64, /*awaits_bootstrap=*/false);
        const std::span<const std::string> hashes = req.PromptPrefixHashes();
        reconciler.RegisterPrefixPages(req, hashes, 0, 1);

        CacheBlockRef f0 = device_pool.AcquireBlock(0);
        REQUIRE(f0);
        coordinator.CacheDeviceBlock(f0, CacheKey{.group_id = 0, .content_hash = ContentHash{hashes[0]}}, 0,
                                     CacheBoundaryKind::kEndpoint, 1);
        for (std::int32_t off = 0; off < 4; ++off) {
            CacheBlockRef s0 = device_pool.AcquireBlock(1);
            REQUIRE(s0);
            coordinator.CacheDeviceBlock(
                s0, CacheKey{.group_id = 1, .content_hash = ContentHash{hashes[0]}, .page_offset = off}, 0,
                CacheBoundaryKind::kEndpoint, 1);
        }
        REQUIRE(reconciler.DrainBatch(/*disk_routes_enabled=*/false).Size() == 2u);

        // Evict offsets 1..3 leaving ONLY sink offset 0 on an in-window tip page (no downstream
        // boundary past page 0): SWA must withdraw immediately.
        for (const std::int32_t off : {1, 2, 3}) {
            const CacheKey key{.group_id = 1, .content_hash = ContentHash{hashes[0]}, .page_offset = off};
            const auto loc = CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, 1, key);
            REQUIRE(loc.has_value());
            REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, 1, *loc));
        }
        const auto after = reconciler.DrainBatch(/*disk_routes_enabled=*/false).ToEvents();
        REQUIRE(after.size() == 1u);
        CHECK(std::get<KvBlockRemovedEvent>(after[0]).group_idx == 1u);
    }

    SECTION("7. Non-page-aligned tail prompt (T=96, page=64, block=16, W=64)") {
        constexpr std::int32_t kPage64 = 64;
        for (const bool evict_tail_instead_of_off2 : {false, true}) {
            BlockPool device_pool(24, {1, 4});
            const std::array specs{
                CacheGroupSpec{
                    .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kPage64},
                CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                               .sliding_window = 64,
                               .cache_blocks_per_lcm_block = 4,
                               .block_granularity = 16},
            };
            auto coordinator = MakeCoordinator(specs, kPage64, device_pool, /*enable_l3_storage=*/false,
                                               /*host_pool=*/nullptr, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                               /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                               /*checkpoint_retention_requests=*/0);
            KvEventReconciler reconciler{coordinator, kPage64, /*enabled=*/true, /*per_group_events=*/true};

            std::vector<std::int32_t> tokens(96);
            for (std::size_t i = 0; i < tokens.size(); ++i) tokens[i] = static_cast<std::int32_t>(i + 1);
            Request req(RequestSpec{.request_id = "tail96", .tokens = tokens}, kPage64, /*awaits_bootstrap=*/false);
            const std::span<const std::string> hashes = req.PromptPrefixHashes();
            REQUIRE(hashes.size() == 1u);
            const auto tail_pub = req.TailPublicationAt(96, hashes[0]);
            REQUIRE(tail_pub.has_value());
            REQUIRE(tail_pub->tail_tokens == 32);

            CompletedPages completed;
            completed.prefix_hashes = hashes;
            completed.tail = tail_pub;
            reconciler.RegisterPublication(req, hashes, completed);
            auto pub_hold = CacheCoordinatorTestAccess::Store(coordinator).Boundaries().LinkPublication(completed);

            // Publish Full on p0 and tail, SWA on p0 (offsets 0..3) and tail (offsets 0..1).
            CacheBlockRef f0 = device_pool.AcquireBlock(0);
            REQUIRE(f0);
            coordinator.CacheDeviceBlock(f0, CacheKey{.group_id = 0, .content_hash = ContentHash{hashes[0]}}, 0,
                                         CacheBoundaryKind::kEndpoint, 1);
            CacheBlockRef ft = device_pool.AcquireBlock(0);
            REQUIRE(ft);
            coordinator.CacheDeviceBlock(ft, CacheKey{.group_id = 0, .content_hash = tail_pub->hash}, 1,
                                         CacheBoundaryKind::kEndpoint, 1);
            for (std::int32_t off = 0; off < 4; ++off) {
                CacheBlockRef s0 = device_pool.AcquireBlock(1);
                REQUIRE(s0);
                coordinator.CacheDeviceBlock(
                    s0, CacheKey{.group_id = 1, .content_hash = ContentHash{hashes[0]}, .page_offset = off}, 0,
                    CacheBoundaryKind::kEndpoint, 1);
            }
            for (std::int32_t off = 0; off < 2; ++off) {
                CacheBlockRef st = device_pool.AcquireBlock(1);
                REQUIRE(st);
                coordinator.CacheDeviceBlock(
                    st, CacheKey{.group_id = 1, .content_hash = tail_pub->hash, .page_offset = off}, 1,
                    CacheBoundaryKind::kEndpoint, 1);
            }
            pub_hold.reset();
            REQUIRE(reconciler.DrainBatch(/*disk_routes_enabled=*/false).Size() == 4u);  // Full(p0,tail) + SWA(p0,tail)

            // Evict offsets 0 and 1 on page 0 while the 96-token tail stays cached:
            // window for T=96 starts at row 33 -> offset 2, so {2, 3} keeps page 0 published!
            for (const std::int32_t off : {0, 1}) {
                const CacheKey key{.group_id = 1, .content_hash = ContentHash{hashes[0]}, .page_offset = off};
                const auto loc = CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, 1, key);
                REQUIRE(loc.has_value());
                REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, 1, *loc));
            }
            CHECK(reconciler.DrainBatch(/*disk_routes_enabled=*/false).Empty());

            if (!evict_tail_instead_of_off2) {
                // Evicting offset 2 breaks the 96-token tail's required [2, 4) suffix -> withdraws p0.
                const CacheKey key2{.group_id = 1, .content_hash = ContentHash{hashes[0]}, .page_offset = 2};
                const auto loc2 = CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, 1, key2);
                REQUIRE(loc2.has_value());
                REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, 1, *loc2));
                const auto rm = reconciler.DrainBatch(/*disk_routes_enabled=*/false).ToEvents();
                REQUIRE(rm.size() == 1u);
                CHECK(std::get<KvBlockRemovedEvent>(rm[0]).group_idx == 1u);
            } else {
                // Evicting the 96-token tail removes the sole descendant justifying p0's {2, 3} ->
                // re-reconciles and withdraws both tail SWA and p0 SWA!
                for (const std::int32_t off : {0, 1}) {
                    const CacheKey key{.group_id = 1, .content_hash = tail_pub->hash, .page_offset = off};
                    const auto loc = CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, 1, key);
                    REQUIRE(loc.has_value());
                    REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, 1, *loc));
                }
                const auto rm = reconciler.DrainBatch(/*disk_routes_enabled=*/false).ToEvents();
                REQUIRE(rm.size() == 2u);
                CHECK(std::get<KvBlockRemovedEvent>(rm[0]).group_idx == 1u);
                CHECK(std::get<KvBlockRemovedEvent>(rm[1]).group_idx == 1u);
            }
        }
    }
}

}  // namespace
}  // namespace tokenspeed::test
