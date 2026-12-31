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
#include "scheduler/kv_cache_events.h"
#include "scheduler/request.h"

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
        KvEventReconciler disabled{coordinator, kPageTokens, /*enabled=*/false};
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
        KvEventReconciler reconciler{coordinator, kPageTokens, /*enabled=*/true};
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
    KvEventReconciler reconciler{coordinator, kPageTokens, /*enabled=*/true};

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
    KvEventReconciler reconciler{coordinator, kPageTokens, /*enabled=*/true};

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
    KvEventReconciler reconciler{coordinator, kPageTokens, /*enabled=*/true};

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
    KvEventReconciler reconciler{coordinator, kPageTokens, /*enabled=*/true};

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
              reconciler{coordinator, kPageTokens, /*enabled=*/true} {}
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

}  // namespace
}  // namespace tokenspeed::test
