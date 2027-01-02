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

#include "cache_coordinator_test_fixture.h"

#include <functional>
#include <limits>
#include <set>
#include <stdexcept>
#include <tuple>
#include <unordered_set>

#include "cache/coordinator/lone_request_admission.h"
#include "scheduler/request.h"

namespace tokenspeed::test {
namespace {

TEST_CASE("CacheCoordinatorAdmissionBuckets.HostHitDestinationsPreserveSourceOwnership") {
    for (const std::int32_t shards : {1, 2, 4}) {
        INFO(shards);
        BlockPool device_pool(4, {8});
        BlockPool host_pool(4, {8});
        const std::array specs{CacheGroupSpec{.attn_kind = AttnKind::kFull,
                                              .cache_blocks_per_lcm_block = 8,
                                              .block_granularity = 4,
                                              .shard_count = shards}};
        auto coordinator =
            MakeCoordinator(specs, 4, device_pool, false, &host_pool, /*disk_pool=*/nullptr, nullptr, false, true,
                            /*checkpoint_retention_requests=*/0);
        const std::vector<std::string> hashes{"first", "second", "third", "fourth"};
        std::vector<std::int32_t> source_buckets;
        for (std::size_t i = 0; i < hashes.size(); ++i) {
            const std::int32_t bucket = static_cast<std::int32_t>((i + 1) % shards);
            auto source = coordinator.Host().AcquireHostBlock(0, bucket);
            REQUIRE(source);
            source_buckets.push_back(coordinator.Allocator(0).BucketOf(source->Location()));
            coordinator.Host().CacheHostBlock(source, CacheKey{.group_id = 0, .content_hash = ContentHash{hashes[i]}},
                                              std::nullopt);
        }
        std::vector<BlockTable> tables(1);
        const std::array demands{GroupDemand{.table = &tables[0], .extent = DenseGrowth{4}}};
        auto outcome = coordinator.Admit(coordinator.Prober().ProbePrefix(hashes), demands, RequestProgress{},
                                         /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt,
                                         /*session_id=*/{}, /*cache_group_id=*/{});
        const auto* admitted = std::get_if<AdmissionResult>(&outcome);
        REQUIRE(admitted != nullptr);
        CHECK(admitted->host_prefix_tokens == 16);
        REQUIRE(admitted->load_pairs.size() == hashes.size());
        for (std::size_t i = 0; i < admitted->load_pairs.size(); ++i) {
            const auto& transfer = admitted->load_pairs[i];
            CHECK(coordinator.Allocator(0).BucketOf(transfer.source->Location()) == source_buckets[i]);
            CHECK(coordinator.Allocator(0).BucketOf(transfer.destination->Location()) == source_buckets[i]);
        }
        coordinator.Free(tables);
    }
}

TEST_CASE("CacheCoordinatorPreparedKeysTest.ProbeOwnsKeysAfterRequestIsReleased") {
    BlockPool pool(4, {1});
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2}};
    auto coordinator = MakeCoordinator(specs, 2, pool, false, nullptr, /*disk_pool=*/nullptr, nullptr, false, false,
                                       /*checkpoint_retention_requests=*/0);
    PrefixProbe probe;
    {
        Request request(RequestSpec{.request_id = "prepared", .tokens = {1, 2, 3, 4, 5, 6, 7}}, 2,
                        /*awaits_bootstrap=*/false);
        const auto hashes = request.PromptPrefixHashes();
        for (const auto& hash : hashes) CacheForGroup(coordinator, pool, hash, 0);
        auto* admission = request.AdmissionResourcesPtr();
        REQUIRE(admission != nullptr);
        admission->prefix_keys = coordinator.Prober().PreparePrefixKeys(hashes);
        probe = coordinator.Prober().ProbePromptPrefix({
            .prefix_hashes = hashes,
            .tokens = request.TokenSlice(0, 7),
            .max_tokens = 6,
            .prepared_keys = admission->prefix_keys,
        });
    }
    std::vector<BlockTable> tables(1);
    const std::array demands{GroupDemand{.table = &tables[0], .extent = DenseGrowth{1}}};
    const AdmissionOutcome outcome = coordinator.Admit(std::move(probe), demands, RequestProgress{},
                                                       /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt,
                                                       std::nullopt, /*session_id=*/{}, /*cache_group_id=*/{});
    const auto* admitted = std::get_if<AdmissionResult>(&outcome);
    REQUIRE(admitted != nullptr);
    CHECK(admitted->device_prefix_tokens == 6);
    CHECK(tables[0].NumBlocks() == 4);
}

// A replayable group is never matched, so it expands no prepared keys, and an
// admission acquires nothing for it on either tier -- also when the Host
// suffix starts above page 0, where the group's key range would begin.
TEST_CASE("CacheCoordinatorPreparedKeysTest.ReplayableGroupsExpandNoKeysAndHoldNoHits") {
    BlockPool device_pool(32, {1, 1});
    BlockPool host_pool(32, {1, 1});
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = 2,
                       .replayable = true,
                       .cache_blocks_per_lcm_block = 1,
                       .block_granularity = 1},
    };
    auto coordinator =
        MakeCoordinator(specs, 4, device_pool, false, &host_pool, /*disk_pool=*/nullptr, nullptr, false, true,
                        /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> hashes{"p0", "p1", "p2", "p3"};
    const PreparedPrefixKeys keys = coordinator.Prober().PreparePrefixKeys(hashes);
    REQUIRE(keys->size() == 2u);
    {
        INFO("the 1-token window group would expand four keys per page");
        CHECK((*keys)[1].empty());
    }
    std::vector<CacheKey> full_keys = coordinator.Store().ExpandPrefixKeys(hashes);
    std::erase_if(full_keys, [](const CacheKey& key) { return key.group_id != 0; });
    CHECK((*keys)[0] == full_keys);

    // The Device holds the Full group's first two pages, the Host the last two.
    for (std::size_t page = 0; page < hashes.size(); ++page) {
        for (std::int32_t offset = 0; offset < 2; ++offset) {
            const CacheKey key = Key(hashes[page], 0, offset);
            if (page < 2) {
                CacheBlockRef block = device_pool.AcquireBlock(0);
                REQUIRE(block);
                coordinator.GroupPrefixIndex(0).Register(device_pool, block, key, NextTestAccessEpoch(),
                                                         static_cast<std::int32_t>(page) * 2 + offset,
                                                         CacheBoundaryKind::kChunk, /*newly_cached=*/nullptr,
                                                         /*session=*/nullptr);
            } else {
                CacheBlockRef block = coordinator.Host().AcquireHostBlock(0, 0);
                REQUIRE(block);
                coordinator.Host().CacheHostBlock(block, key, std::nullopt);
            }
        }
    }
    auto probe = coordinator.Prober().ProbePromptPrefix(
        {.prefix_hashes = hashes, .tokens = {}, .max_tokens = 16, .tail = std::nullopt, .prepared_keys = keys});
    CHECK(probe.device.full_page_tokens == 8);
    CHECK(probe.host.num_common_tokens == 16);
    std::vector<BlockTable> tables(2);
    const std::array demands{GroupDemand{.table = &tables[0], .extent = DenseGrowth{4}},
                             GroupDemand{.table = &tables[1], .extent = DenseGrowth{4}}};
    auto outcome = coordinator.Admit(std::move(probe), demands, RequestProgress{}, /*copy_in_blocks=*/{},
                                     /*copy_in_point=*/std::nullopt, std::nullopt, /*session_id=*/{},
                                     /*cache_group_id=*/{});
    const auto* admitted = std::get_if<AdmissionResult>(&outcome);
    REQUIRE(admitted != nullptr);
    CHECK(admitted->device_prefix_tokens == 8);
    CHECK(admitted->host_prefix_tokens == 16);
    REQUIRE(admitted->load_pairs.size() == 4u);
    for (const BlockTransfer& transfer : admitted->load_pairs) {
        CHECK(transfer.group_id == 0u);
    }
    // The Full group holds the eight hit blocks and two fresh ones; the
    // replayable group only the fresh replay window [14, 16) and growth.
    CHECK(tables[0].NumBlocks() == 10);
    CHECK(tables[1].NumBlocks() == 20);
    const auto replay_slots = tables[1].Blocks();
    CHECK(std::all_of(replay_slots.begin(), replay_slots.begin() + 14, [](const CacheBlockRef& b) { return !b; }));
    CHECK(std::all_of(replay_slots.begin() + 14, replay_slots.end(), [](const CacheBlockRef& b) { return b; }));
    CHECK(admitted->new_page_ids[1].size() == 6u);
    coordinator.Free(tables);
}

// Exercises PrefixProber::MayHavePromptHitAtLeast with prepared_keys unset
// (the shared-L2-proxy cold-prompt path) and prepared_keys set, across
// multi-block-per-prefix-page groups, Device + Host full pages, published
// tails on page 0 and later pages, partial group coverage, and a missing
// earlier page.
TEST_CASE("CacheCoordinatorPreparedKeysTest.MayHavePromptHitAtLeastMatchesProbePromptPrefixWithoutPreparedKeys") {
    constexpr std::int32_t kPrefixGranularity = 16;
    BlockPool device_pool(64, {4, 1});
    BlockPool host_pool(64, {4, 1});
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = 4},
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 16},
    };
    auto coordinator = MakeCoordinator(specs, kPrefixGranularity, device_pool, false, &host_pool, /*disk_pool=*/nullptr,
                                       nullptr, false, true, /*checkpoint_retention_requests=*/0);

    std::vector<std::int32_t> tokens(64);
    for (std::int32_t i = 0; i < 64; ++i) tokens[static_cast<std::size_t>(i)] = 100 + i;
    Request request(RequestSpec{.request_id = "multi", .tokens = tokens}, kPrefixGranularity,
                    /*awaits_bootstrap=*/false);
    const auto hashes = request.PromptPrefixHashes();
    REQUIRE(hashes.size() == 4u);
    const PreparedPrefixKeys prepared = coordinator.Prober().PreparePrefixKeys(hashes);

    const auto check_all_bounds = [&](bool expect_exact) {
        const PromptPrefix unprepared{
            .prefix_hashes = hashes,
            .tokens = tokens,
            .max_tokens = 63,
            .prepared_keys = nullptr,
        };
        const PromptPrefix with_prepared{
            .prefix_hashes = hashes,
            .tokens = tokens,
            .max_tokens = 63,
            .prepared_keys = prepared,
        };
        const PrefixProbe probe = coordinator.Prober().ProbePromptPrefix(unprepared);
        const std::int32_t hit = std::max(probe.device.num_common_tokens, probe.host.num_common_tokens);
        for (std::int32_t min_hit = 0; min_hit <= 64; ++min_hit) {
            const bool got_unprepared = coordinator.Prober().MayHavePromptHitAtLeast(unprepared, min_hit);
            const bool got_prepared = coordinator.Prober().MayHavePromptHitAtLeast(with_prepared, min_hit);
            INFO("min_hit=" << min_hit << " hit=" << hit << " expect_exact=" << expect_exact);
            CHECK(got_unprepared == got_prepared);
            if (hit >= min_hit) {
                CHECK(got_unprepared);
            } else if (expect_exact) {
                CHECK_FALSE(got_unprepared);
            }
        }
        return hit;
    };

    const auto cache_page = [&](std::size_t page, std::size_t group, bool on_host) {
        const std::int32_t per_page = coordinator.Store().BlocksPerBoundary(static_cast<std::int32_t>(group));
        for (std::int32_t offset = 0; offset < per_page; ++offset) {
            const CacheKey key = Key(hashes[page], static_cast<std::uint32_t>(group), offset);
            if (!on_host) {
                CacheBlockRef block = device_pool.AcquireBlock(static_cast<std::int32_t>(group));
                REQUIRE(block);
                coordinator.GroupPrefixIndex(group).Register(
                    device_pool, block, key, NextTestAccessEpoch(), static_cast<std::int32_t>(page) * per_page + offset,
                    CacheBoundaryKind::kChunk, /*newly_cached=*/nullptr, /*session=*/nullptr);
            } else {
                CacheBlockRef block = coordinator.Host().AcquireHostBlock(static_cast<std::int32_t>(group), 0);
                REQUIRE(block);
                coordinator.Host().CacheHostBlock(block, key, std::nullopt);
            }
        }
    };

    // 1. Empty cache -> hit 0, every min_hit >= 1 rejected.
    CHECK(check_all_bounds(/*expect_exact=*/true) == 0);

    // 2. Published tail on page 0 ([0, 10)) via real Admit publication.
    {
        std::vector<BlockTable> tables(2);
        const std::array prompt_demands{GroupDemand{.table = &tables[0], .extent = DenseGrowth{10}},
                                        GroupDemand{.table = &tables[1], .extent = DenseGrowth{10}}};
        REQUIRE(std::holds_alternative<AdmissionResult>(coordinator.Admit(coordinator.Prober().ProbePrefix({}),
                                                                          prompt_demands, RequestProgress{}, {},
                                                                          std::nullopt, std::nullopt, {}, {})));
        const std::string tail0_hash = HashPrefixPage(token_span(tokens.data(), 10), "");
        const RequestProgress progress{
            .completed_pages =
                CompletedPages{
                    .prefix_hashes = {},
                    .first_new_prefix_page = 0,
                    .tail = TailPublication{.tail_tokens = 10, .hash = ContentHash{tail0_hash}},
                    .owner_tail = OwnerTail::kFinal,
                    .boundary_kind = CacheBoundaryKind::kEndpoint,
                },
            .num_computed_tokens = 10,
        };
        const std::array empty_demands{GroupDemand{.table = &tables[0], .extent = DenseGrowth{0}},
                                       GroupDemand{.table = &tables[1], .extent = DenseGrowth{0}}};
        REQUIRE(std::holds_alternative<AdmissionResult>(coordinator.Admit(
            coordinator.Prober().ProbePrefix({}), empty_demands, progress, {}, std::nullopt, std::nullopt, {}, {})));
        coordinator.Free(tables);
        CHECK(check_all_bounds(/*expect_exact=*/true) == 10);
    }

    // 3. Full pages 0..1 on Device (32 tokens), then partial group coverage on
    // reachable page 2 (only group 0 cached -> rejected), then both groups on
    // Host for page 2 (48 tokens).
    cache_page(0, 0, /*on_host=*/false);
    cache_page(0, 1, /*on_host=*/false);
    cache_page(1, 0, /*on_host=*/false);
    cache_page(1, 1, /*on_host=*/false);
    cache_page(2, 0, /*on_host=*/true);
    CHECK(check_all_bounds(/*expect_exact=*/true) == 32);
    cache_page(2, 1, /*on_host=*/true);
    CHECK(check_all_bounds(/*expect_exact=*/true) == 48);

    // 4. Published tail inside page 3 ([48, 58)) hanging off prior hashes[2].
    {
        std::vector<BlockTable> tables(2);
        const std::array prompt_demands{GroupDemand{.table = &tables[0], .extent = DenseGrowth{58}},
                                        GroupDemand{.table = &tables[1], .extent = DenseGrowth{58}}};
        REQUIRE(std::holds_alternative<AdmissionResult>(coordinator.Admit(coordinator.Prober().ProbePrefix({}),
                                                                          prompt_demands, RequestProgress{}, {},
                                                                          std::nullopt, std::nullopt, {}, {})));
        const std::string tail3_hash = HashPrefixPage(token_span(tokens.data() + 48, 10), hashes[2]);
        const RequestProgress progress{
            .completed_pages =
                CompletedPages{
                    .prefix_hashes = hashes.first(3),
                    .first_new_prefix_page = 0,
                    .tail = TailPublication{.tail_tokens = 10, .hash = ContentHash{tail3_hash}},
                    .owner_tail = OwnerTail::kFinal,
                    .boundary_kind = CacheBoundaryKind::kEndpoint,
                },
            .num_computed_tokens = 58,
        };
        const std::array empty_demands{GroupDemand{.table = &tables[0], .extent = DenseGrowth{0}},
                                       GroupDemand{.table = &tables[1], .extent = DenseGrowth{0}}};
        REQUIRE(std::holds_alternative<AdmissionResult>(coordinator.Admit(
            coordinator.Prober().ProbePrefix({}), empty_demands, progress, {}, std::nullopt, std::nullopt, {}, {})));
        coordinator.Free(tables);
        CHECK(check_all_bounds(/*expect_exact=*/true) == 58);
    }

    // 5. Missing earlier page (hole at page 0 while page 1 is cached): filter
    // remains a sound necessary condition (accepts page 1 even though ProbePromptPrefix
    // stops at the hole).
    {
        BlockPool hole_device(32, {4, 1});
        auto hole_coord = MakeCoordinator(specs, kPrefixGranularity, hole_device, false, nullptr, nullptr, nullptr,
                                          false, false, /*checkpoint_retention_requests=*/0);
        for (std::size_t g = 0; g < 2; ++g) {
            const std::int32_t per_page = hole_coord.Store().BlocksPerBoundary(static_cast<std::int32_t>(g));
            for (std::int32_t offset = 0; offset < per_page; ++offset) {
                CacheBlockRef block = hole_device.AcquireBlock(static_cast<std::int32_t>(g));
                REQUIRE(block);
                hole_coord.GroupPrefixIndex(g).Register(
                    hole_device, block, Key(hashes[1], static_cast<std::uint32_t>(g), offset), NextTestAccessEpoch(),
                    per_page + offset, CacheBoundaryKind::kChunk, /*newly_cached=*/nullptr, /*session=*/nullptr);
            }
        }
        const PromptPrefix unprepared{
            .prefix_hashes = hashes, .tokens = tokens, .max_tokens = 63, .prepared_keys = nullptr};
        CHECK(hole_coord.Prober().ProbePromptPrefix(unprepared).device.num_common_tokens == 0);
        CHECK(hole_coord.Prober().MayHavePromptHitAtLeast(unprepared, 32));
        CHECK_FALSE(hole_coord.Prober().MayHavePromptHitAtLeast(unprepared, 48));
    }
}

// Asserts no null hole inside the last min(len, pages_needed) blocks.
void ExpectSwaWindowIntact(const PrefixMatch& m, std::int32_t window, std::int32_t block_granularity) {
    std::int32_t len = static_cast<std::int32_t>(m.blocks.size());
    std::int32_t pages_needed = (window - 1 + block_granularity - 1) / block_granularity;
    std::int32_t need = std::min(len, pages_needed);
    for (std::int32_t i = len - need; i < len; ++i) {
        {
            INFO("null hole inside the last window at slot " << i << " of " << len);
            CHECK(m.blocks[static_cast<std::size_t>(i)]);
        }
    }
}

TEST_CASE("FullAttnMatcherTest.ProbeRequiresExplicitL3HitSet") {
    BlockPool pool(8, {1});
    PrefixCacheIndex index(/*group_id=*/0);
    const CacheKey key{.group_id = 0, .content_hash = ContentHash{"l3"}};
    const std::array keys{key};
    std::unordered_set<CacheKey, CacheKeyHash> l3_hits{key};

    CHECK(FullAttnMatcher{}
              .Probe(index, pool, keys, /*begin_block=*/0, /*end_block=*/1, /*extra_hits=*/nullptr)
              .hits.empty());
    const GroupPrefixProbe probe =
        FullAttnMatcher{}.Probe(index, pool, keys, /*begin_block=*/0, /*end_block=*/1, &l3_hits);
    REQUIRE(probe.hits.size() == 1u);
    CHECK(probe.hits.front() == 1);
}

TEST_CASE("CacheGroupTest.HoldsSpecGroupIdManager") {
    BlockPool pool(8, {1});
    auto mgr = std::make_unique<GroupAllocator>(/*cache_blocks_per_lcm_block=*/1, /*group_id=*/7, /*shard_count=*/1,
                                                /*kept_head_blocks=*/0);
    CacheGroup g(
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        std::move(mgr), std::make_unique<FullAttnMatcher>());
    CHECK(g.Id() == 7u);
    CHECK(g.Spec().attn_kind == AttnKind::kFull);
}

TEST_CASE("MakeCoordinatorTest.BuildsOneGroupPerSpec") {
    BlockPool pool(16, {1, 1});
    std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 10,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 4},
    };
    CacheCoordinator coord =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    CHECK(coord.NumGroups() == 2);
}

TEST_CASE("MakeCoordinatorTest.UsesOneCacheBlockPerLcmBlockByDefault") {
    BlockPool pool(1, {1});
    const std::array specs{CacheGroupSpec{.block_granularity = 4}};

    CacheCoordinator coordinator = MakeCoordinator(specs, /*prefix_granularity=*/4, pool, /*enable_l3_storage=*/false,
                                                   /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                                                   /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    CHECK(coordinator.Allocator(0).CacheBlocksPerLcmBlock() == 1);
}

TEST_CASE("MakeCoordinatorTest.Qwen35UsesUniformLogicalPWithDifferentPacking") {
    BlockPool pool(32, {8, 1, 1, 1});
    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 8, .block_granularity = 128},
        {.attn_kind = AttnKind::kState, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        {.attn_kind = AttnKind::kState, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        {.attn_kind = AttnKind::kState, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    CacheCoordinator coord = MakeCoordinator(specs, /*prefix_granularity=*/128, pool, /*enable_l3_storage=*/false,
                                             /*host_pool=*/nullptr, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                             /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                             /*checkpoint_retention_requests=*/0);
    CHECK(coord.PrefixGranularity() == 128);
    CHECK(coord.GroupBlockGranularity(0) == 128);
    CHECK(coord.GroupIsState(1));
    CHECK(coord.Store().BlocksPerBoundary(0) == 1);
    CHECK(coord.Store().BlocksPerBoundary(1) == 1);
    CHECK(coord.Allocator(0).CacheBlocksPerLcmBlock() == 8);
    CHECK(coord.Allocator(1).CacheBlocksPerLcmBlock() == 1);

    std::vector<BlockTable> tables(coord.NumGroups());
    REQUIRE(AdmitForTest(coord, tables, /*num_tokens=*/128));
    CHECK(tables[0].NumBlocks() == 1);
    for (std::size_t i = 1; i < tables.size(); ++i) {
        {
            INFO("a State table is two slots");
            REQUIRE(tables[i].NumBlocks() == 2);
        }
        {
            INFO("no checkpoint: cold start leaves slot 0 null");
            CHECK_FALSE(tables[i].Blocks()[0]);
        }
        {
            INFO("the live slot");
            CHECK(tables[i].Blocks()[1]);
        }
    }

    // The page completes at a natural checkpoint: every group publishes.
    const std::vector<std::string> hashes = ContentHashes({std::vector<std::int32_t>(128, 7)});
    CacheCompletedBlocksForTest(coord, tables, hashes, NextTestAccessEpoch(), /*first_new_prefix_page=*/0,
                                /*num_computed_tokens=*/128, CacheBoundaryKind::kEndpoint,
                                /*stream_completed_to_host=*/false, /*publish_state=*/true);
    coord.Free(tables);
    CoordinatorMatch match = MatchPrefixForTest(coord, hashes).device;
    CHECK(match.num_common_tokens == 128);
    REQUIRE(match.per_group.size() == specs.size());
    for (const PrefixMatch& group_match : match.per_group) {
        CHECK(group_match.NumHitBlocks() == 1);
    }
}

TEST_CASE("MakeCoordinatorTest.ManagersMayUseSmallerPagesThanTheCoordinatorDomain") {
    BlockPool pool(32, {2, 3});
    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 2, .block_granularity = 8},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 8,
         .cache_blocks_per_lcm_block = 3,
         .block_granularity = 2},
    };

    CacheCoordinator coordinator = MakeCoordinator(specs, /*prefix_granularity=*/8, pool, /*enable_l3_storage=*/false,
                                                   /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                                                   /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    CHECK(coordinator.PrefixGranularity() == 8);
    CHECK(coordinator.GroupBlockGranularity(0) == 8);
    CHECK(coordinator.GroupBlockGranularity(1) == 2);
}

// A parent held only by an unpinned cache entry is available to eviction but
// not empty: the per-step gauge counts it as cached, the leak check as free.
TEST_CASE("CacheCoordinatorCapacityTest.EmptyParentsExcludeCacheOnlyParents") {
    BlockPool pool(2, {2});
    const std::array specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 2, .block_granularity = 4}};
    CacheCoordinator coordinator = MakeCoordinator(specs, /*prefix_granularity=*/4, pool, /*enable_l3_storage=*/false,
                                                   /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                                                   /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    PrefixCacheIndex& index = coordinator.GroupPrefixIndex(0);
    const CacheKey key = Key("cached", /*group_id=*/0);

    CacheBlockRef request_ref = pool.AcquireBlock(/*group_id=*/0);
    index.Register(pool, request_ref, key, /*access_epoch=*/1, /*logical_block_index=*/0, CacheBoundaryKind::kChunk,
                   /*newly_cached=*/nullptr, /*session=*/nullptr);
    CHECK(coordinator.NumEmptyLcmBlocks() == 1);
    CHECK(coordinator.NumAvailableLcmBlocks() == 1);

    request_ref.reset();
    CHECK(coordinator.NumEmptyLcmBlocks() == 1);
    CHECK(coordinator.NumAvailableLcmBlocks() == 2);

    CHECK(index.Evict(pool, CacheBlockLocation{.lcm_block_id = 1, .slot_index = 0}).has_value());
    CHECK(coordinator.NumEmptyLcmBlocks() == 2);
    CHECK(coordinator.NumAvailableLcmBlocks() == 2);
}

TEST_CASE("CacheCoordinatorCapacityTest.GroupAvailablePagesTracksLocalSlotsAndEmptyParents") {
    BlockPool pool(3, {4, 2});
    const std::array specs{
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 4, .block_granularity = 4},
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 2, .block_granularity = 4},
    };
    CacheCoordinator coordinator = MakeCoordinator(specs, /*prefix_granularity=*/4, pool, /*enable_l3_storage=*/false,
                                                   /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                                                   /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    CHECK(coordinator.GroupAvailablePages(0) == 12);
    CHECK(coordinator.GroupAvailablePages(1) == 6);
    CacheBlockRef group_zero = pool.AcquireBlock(/*group_id=*/0);
    CHECK(coordinator.GroupAvailablePages(0) == 11);
    CHECK(coordinator.GroupAvailablePages(1) == 4);
    CacheBlockRef group_one = pool.AcquireBlock(/*group_id=*/1);
    CHECK(coordinator.GroupAvailablePages(0) == 7);
    CHECK(coordinator.GroupAvailablePages(1) == 3);
}

TEST_CASE("CacheCoordinatorTest.ExpandsOneLogicalHashIntoPerGroupCacheBlocks") {
    BlockPool pool(32, {2, 3});
    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 2, .block_granularity = 8},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 5,
         .cache_blocks_per_lcm_block = 3,
         .block_granularity = 2},
    };
    CacheCoordinator coordinator = MakeCoordinator(specs, /*prefix_granularity=*/8, pool, /*enable_l3_storage=*/false,
                                                   /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                                                   /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(coordinator.NumGroups());
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/8));
    REQUIRE(tables[0].NumBlocks() == 1);
    REQUIRE(tables[1].NumBlocks() == 4);

    const std::vector<std::string> hashes = ContentHashes({std::vector<std::int32_t>(8, 7)});
    CacheCompletedBlocksForTest(coordinator, tables, hashes, NextTestAccessEpoch(), /*first_new_prefix_page=*/0,
                                /*num_computed_tokens=*/8, CacheBoundaryKind::kChunk,
                                /*stream_completed_to_host=*/false, /*publish_state=*/false);
    CHECK(coordinator.GroupPrefixIndex(0).Contains(pool, Key(hashes[0], 0)));
    CHECK_FALSE(coordinator.GroupPrefixIndex(1).Contains(pool, Key(hashes[0], 1, 0)));
    CHECK_FALSE(coordinator.GroupPrefixIndex(1).Contains(pool, Key(hashes[0], 1, 1)));
    CHECK(coordinator.GroupPrefixIndex(1).Contains(pool, Key(hashes[0], 1, 2)));
    CHECK(coordinator.GroupPrefixIndex(1).Contains(pool, Key(hashes[0], 1, 3)));
    coordinator.Free(tables);

    const PrefixProbe probe = coordinator.Prober().ProbePrefix(hashes);
    CHECK(probe.device.num_common_tokens == 8);
    REQUIRE(probe.device.per_group[0].hits.size() == 1u);
    REQUIRE(probe.device.per_group[1].hits.size() == 4u);
    CHECK(probe.device.per_group[1].hits == (std::vector<std::uint8_t>{0, 0, 1, 1}));
}

TEST_CASE("MakeCoordinatorTest.RejectsNonPositiveLogicalPOrPacking") {
    BlockPool pool(8, {1});
    const std::vector<CacheGroupSpec> valid = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 128},
    };
    CHECK_THROWS_AS(MakeCoordinator(valid, /*prefix_granularity=*/0, pool, /*enable_l3_storage=*/false,
                                    /*host_pool=*/nullptr, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                    /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                    /*checkpoint_retention_requests=*/0),
                    std::runtime_error);
    CHECK_THROWS_AS(MakeCoordinator(valid, /*prefix_granularity=*/-1, pool, /*enable_l3_storage=*/false,
                                    /*host_pool=*/nullptr, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                    /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                    /*checkpoint_retention_requests=*/0),
                    std::runtime_error);

    const std::vector<CacheGroupSpec> zero_packing = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 0, .block_granularity = 128},
    };
    CHECK_THROWS_AS(MakeCoordinator(zero_packing, /*prefix_granularity=*/128, pool, /*enable_l3_storage=*/false,
                                    /*host_pool=*/nullptr, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                    /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                    /*checkpoint_retention_requests=*/0),
                    std::runtime_error);
}

TEST_CASE("CacheCoordinatorTest.RejectsManagerGeometryThatDiffersFromDomainOrSpec") {
    BlockPool pool(8, {1});
    std::vector<CacheGroup> wrong_p;
    wrong_p.emplace_back(CacheGroupSpec{.attn_kind = AttnKind::kFull,
                                        .sliding_window = 0,
                                        .cache_blocks_per_lcm_block = 1,
                                        .block_granularity = 48},
                         std::make_unique<GroupAllocator>(/*cache_blocks_per_lcm_block=*/1, /*group_id=*/0,
                                                          /*shard_count=*/1, /*kept_head_blocks=*/0),
                         std::make_unique<FullAttnMatcher>());
    CHECK_THROWS_AS(CacheCoordinator(std::move(wrong_p), /*prefix_granularity=*/128, pool, /*enable_l3_storage=*/false,
                                     /*host_pool=*/nullptr, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0, /*checkpoint_retention_leaf_distance=*/0,
                                     /*use_pinned_entry_bound=*/false),
                    std::runtime_error);

    std::vector<CacheGroup> wrong_k;
    wrong_k.emplace_back(CacheGroupSpec{.attn_kind = AttnKind::kFull,
                                        .sliding_window = 0,
                                        .cache_blocks_per_lcm_block = 8,
                                        .block_granularity = 128},
                         std::make_unique<GroupAllocator>(/*cache_blocks_per_lcm_block=*/1, /*group_id=*/0,
                                                          /*shard_count=*/1, /*kept_head_blocks=*/0),
                         std::make_unique<FullAttnMatcher>());
    CHECK_THROWS_AS(CacheCoordinator(std::move(wrong_k), /*prefix_granularity=*/128, pool, /*enable_l3_storage=*/false,
                                     /*host_pool=*/nullptr, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0, /*checkpoint_retention_leaf_distance=*/0,
                                     /*use_pinned_entry_bound=*/false),
                    std::runtime_error);

    // A spec sharded across two owners while its allocator balances nothing
    // would silently disable placement balancing; both must agree.
    BlockPool sharded_pool(8, {2});
    std::vector<CacheGroup> wrong_shards;
    wrong_shards.emplace_back(CacheGroupSpec{.attn_kind = AttnKind::kFull,
                                             .sliding_window = 0,
                                             .cache_blocks_per_lcm_block = 2,
                                             .block_granularity = 128,
                                             .shard_count = 2},
                              std::make_unique<GroupAllocator>(/*cache_blocks_per_lcm_block=*/2, /*group_id=*/0,
                                                               /*shard_count=*/1, /*kept_head_blocks=*/0),
                              std::make_unique<FullAttnMatcher>());
    CHECK_THROWS_AS(CacheCoordinator(std::move(wrong_shards), /*prefix_granularity=*/128, sharded_pool,
                                     /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                                     /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0, /*checkpoint_retention_leaf_distance=*/0,
                                     /*use_pinned_entry_bound=*/false),
                    std::runtime_error);
}

TEST_CASE("CacheCoordinatorTest.RejectsManagerGroupIdThatDiffersFromItsIndex") {
    BlockPool pool(8, {1});
    std::vector<CacheGroup> groups;
    groups.emplace_back(CacheGroupSpec{.attn_kind = AttnKind::kFull,
                                       .sliding_window = 0,
                                       .cache_blocks_per_lcm_block = 1,
                                       .block_granularity = 128},
                        std::make_unique<GroupAllocator>(/*cache_blocks_per_lcm_block=*/1,
                                                         /*group_id=*/1, /*shard_count=*/1, /*kept_head_blocks=*/0),
                        std::make_unique<FullAttnMatcher>());

    CHECK_THROWS_AS(CacheCoordinator(std::move(groups), /*prefix_granularity=*/128, pool, /*enable_l3_storage=*/false,
                                     /*host_pool=*/nullptr, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                     /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                     /*checkpoint_retention_requests=*/0, /*checkpoint_retention_leaf_distance=*/0,
                                     /*use_pinned_entry_bound=*/false),
                    std::runtime_error);
}

TEST_CASE("GroupAllocatorTest.ResolvesAffineKernelPageIdsAndRejectsInvalidLocations") {
    FullAttnManager full(/*block_granularity=*/128, /*cache_blocks_per_lcm_block=*/8);
    FullAttnManager state(/*block_granularity=*/128, /*cache_blocks_per_lcm_block=*/1);

    CHECK(full.ResolveDeviceCacheBlockId({.lcm_block_id = 1, .slot_index = 0}) == 1);
    CHECK(full.ResolveDeviceCacheBlockId({.lcm_block_id = 1, .slot_index = 7}) == 8);
    CHECK(full.ResolveDeviceCacheBlockId({.lcm_block_id = 2, .slot_index = 0}) == 9);
    CHECK(state.ResolveDeviceCacheBlockId({.lcm_block_id = 2, .slot_index = 0}) == 2);

    CHECK_THROWS_AS(full.ResolveDeviceCacheBlockId({.lcm_block_id = 0, .slot_index = 0}), std::runtime_error);
    CHECK_THROWS_AS(full.ResolveDeviceCacheBlockId({.lcm_block_id = 1, .slot_index = -1}), std::runtime_error);
    CHECK_THROWS_AS(full.ResolveDeviceCacheBlockId({.lcm_block_id = 1, .slot_index = 8}), std::runtime_error);
    CHECK_THROWS_AS(
        full.ResolveDeviceCacheBlockId({.lcm_block_id = std::numeric_limits<std::int32_t>::max(), .slot_index = 7}),
        std::runtime_error);
}

TEST_CASE("CacheKeyTest.NamespaceGroupAndOffsetArePartOfIdentity") {
    const CacheKey base{
        .namespace_id = kDefaultCacheNamespaceId,
        .group_id = 0,
        .content_hash = ContentHash{"hash"},
    };
    CacheKey other_group = base;
    other_group.group_id = 1;
    CacheKey other_namespace = base;
    other_namespace.namespace_id = 7;
    CacheKey other_offset = base;
    other_offset.page_offset = 1;

    CHECK(base != other_group);
    CHECK(base != other_namespace);
    CHECK(base != other_offset);
}

TEST_CASE("CacheKeyTest.HashPreservesNamespaceGroupAndContentIdentity") {
    const CacheKey base{
        .namespace_id = kDefaultCacheNamespaceId,
        .group_id = 0,
        .content_hash = ContentHash{"hash"},
    };
    CacheKey other_namespace = base;
    other_namespace.namespace_id = 1;
    CacheKey other_group = base;
    other_group.group_id = 1;
    CacheKey other_content = base;
    other_content.content_hash = ContentHash{"other"};
    CacheKey other_offset = base;
    other_offset.page_offset = 1;

    std::unordered_set<CacheKey, CacheKeyHash> keys{
        base, base, other_namespace, other_group, other_content, other_offset,
    };
    CHECK(keys.size() == 5u);
}

TEST_CASE("MakeCoordinatorTest.UsesOneLogicalGranularityAcrossGroups") {
    BlockPool pool(16, {8, 1});
    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 8, .block_granularity = 4},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 10,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 4},
    };
    CacheCoordinator coord = MakeCoordinator(specs, /*prefix_granularity=*/4, pool, /*enable_l3_storage=*/false,
                                             /*host_pool=*/nullptr, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                             /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                             /*checkpoint_retention_requests=*/0);
    CHECK(coord.PrefixGranularity() == 4);
    CHECK(coord.GroupBlockGranularity(0) == coord.GroupBlockGranularity(1));
}

TEST_CASE("CoordinatorMatchTest.BothGroupsAllMiss") {
    BlockPool pool(16, {1, 1});
    std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 10,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 4}};
    CacheCoordinator coord =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    std::vector<std::string> ch = ContentHashes({{1, 2, 3, 4}, {5, 6, 7, 8}});
    CoordinatorMatch m = MatchPrefixForTest(coord, ch).device;
    CHECK(m.num_common_tokens == 0);
    REQUIRE(m.per_group.size() == 2u);
    CHECK(m.per_group[0].blocks.empty());
    CHECK(m.per_group[1].blocks.empty());
}

TEST_CASE("CoordinatorMatchTest.CommonIsMinCoverageFullDeeperThanSwa") {
    // full caches 4 contiguous pages; swa (window 10 -> pages_needed 3)
    // caches only the last 3. Common = min(4, 3) = 3.
    BlockPool pool(32, {1, 1});
    std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 10,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 4}};
    CacheCoordinator coord =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    std::vector<std::string> ch = ContentHashes({{0, 0, 0, 0}, {1, 1, 1, 1}, {2, 2, 2, 2}, {3, 3, 3, 3}});
    for (const std::string& h : ch) CacheForGroup(coord, pool, h, 0);
    // swa front 3-run (a TAIL run would null-pad back to index 0 -> coverage 4).
    CacheForGroup(coord, pool, ch[0], 1);
    CacheForGroup(coord, pool, ch[1], 1);
    CacheForGroup(coord, pool, ch[2], 1);

    CoordinatorMatch m = MatchPrefixForTest(coord, ch).device;
    CHECK(m.num_common_tokens == 12);
    REQUIRE(m.per_group.size() == 2u);
    CHECK(m.per_group[0].blocks.size() == 3u);
    CHECK(m.per_group[1].blocks.size() == 3u);
    // Full had 4 real hits, truncated to 3 -> num_hit recomputed to 3.
    CHECK(m.per_group[0].NumHitBlocks() == 3);
}

TEST_CASE("CoordinatorMatchTest.TrimmedFullHitsDoNotRefreshAccessEpoch") {
    BlockPool pool(11, {1, 1});
    std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 10,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 4}};
    CacheCoordinator coord =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    std::vector<std::string> ch = ContentHashes({{0, 0, 0, 0}, {1, 1, 1, 1}, {2, 2, 2, 2}, {3, 3, 3, 3}});
    CacheForGroup(coord, pool, ch[0], 0);
    CacheForGroup(coord, pool, ch[1], 0);
    CacheForGroup(coord, pool, ch[2], 0);
    const std::int32_t trimmed = CacheForGroup(coord, pool, ch[3], 0);
    CacheForGroup(coord, pool, ch[0], 1);
    CacheForGroup(coord, pool, ch[1], 1);
    CacheForGroup(coord, pool, ch[2], 1);
    const CacheBlockLocation trimmed_location{.lcm_block_id = trimmed, .slot_index = 0};
    const std::optional<PrefixCacheIndex::CachedBlockMetadata> before =
        coord.GroupPrefixIndex(0).MetadataFor(pool, trimmed_location);
    REQUIRE(before);
    CoordinatorMatch match = MatchPrefixForTest(coord, ch).device;
    REQUIRE(match.num_common_tokens == 12);

    const std::optional<PrefixCacheIndex::CachedBlockMetadata> after =
        coord.GroupPrefixIndex(0).MetadataFor(pool, trimmed_location);
    REQUIRE(after);
    CHECK(after->eviction.last_access_epoch == before->eviction.last_access_epoch);
}

TEST_CASE("CoordinatorMatchTest.ProbeDoesNotRefreshAccessEpoch") {
    BlockPool pool(3, {1});
    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4}};
    CacheCoordinator coord =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    std::vector<std::string> ch = ContentHashes({{0, 0, 0, 0}, {1, 1, 1, 1}});
    const std::int32_t oldest = CacheForGroup(coord, pool, ch[0], 0);
    CacheForGroup(coord, pool, ch[1], 0);
    const CacheBlockLocation oldest_location{.lcm_block_id = oldest, .slot_index = 0};
    const std::optional<PrefixCacheIndex::CachedBlockMetadata> before =
        coord.GroupPrefixIndex(0).MetadataFor(pool, oldest_location);
    REQUIRE(before);

    PrefixProbe probe = coord.Prober().ProbePrefix(std::span<const std::string>{ch}.first(1));
    CHECK(probe.device.num_common_tokens == 4);
    CHECK(pool.NumEmptyLcmBlocks() == 1);
    const std::optional<PrefixCacheIndex::CachedBlockMetadata> after =
        coord.GroupPrefixIndex(0).MetadataFor(pool, oldest_location);
    REQUIRE(after);
    CHECK(after->eviction.last_access_epoch == before->eviction.last_access_epoch);
}

TEST_CASE("CacheCoordinatorTest.ClearDeviceCacheLeavesHostCacheUntouched") {
    BlockPool device_pool(4, {1});
    BlockPool host_pool(4, {1});
    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4}};
    CacheCoordinator coordinator = MakeCoordinator(
        specs, /*prefix_granularity=*/4, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
        /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> hashes = ContentHashes({{1, 2, 3, 4}});

    CacheForGroup(coordinator, device_pool, hashes[0], /*group_id=*/0);
    CacheForGroup(coordinator, host_pool, hashes[0], /*group_id=*/0);

    REQUIRE(coordinator.ClearDeviceCache());
    const PrefixProbe probe = coordinator.Prober().ProbePrefix(hashes);
    CHECK(probe.device.num_common_tokens == 0);
    CHECK(probe.host.num_common_tokens == 4);
    CHECK(device_pool.NumEmptyLcmBlocks() == 4);
    CHECK(host_pool.NumEmptyLcmBlocks() == 3);
    const CacheEvictor::DeviceEvictionCounts& flushed = coordinator.DeviceEvictions().flush;
    CHECK(flushed.blocks == 1u);
    {
        INFO("the Host tier still holds the page");
        CHECK(flushed.host_resident == 1u);
    }
}

TEST_CASE("CacheCoordinatorTest.DeviceEvictionCountsTheHostCopyAfterTheMutationHook") {
    BlockPool device(2, {1});
    BlockPool host(2, {1});
    const std::array specs{CacheGroupSpec{.attn_kind = AttnKind::kFull, .block_granularity = 4}};
    auto coordinator = MakeCoordinator(specs, 4, device, false, &host, nullptr, nullptr, true, false, 0);
    const auto hashes = ContentHashes({{1, 2, 3, 4}});
    const CacheKey key{.group_id = 0, .content_hash = ContentHash{hashes[0]}};
    CacheForGroup(coordinator, device, hashes[0], /*group_id=*/0);
    const auto host_page = CacheForGroup(coordinator, host, hashes[0], /*group_id=*/0);
    coordinator.Store().SetMutationSink([&](const CacheKey& removed, CacheMutation mutation) {
        if (removed == key && mutation == CacheMutation::kRemoved) {
            CHECK(coordinator.Store().Groups()[0].Index().Evict(host, {host_page, 0}) == key);
        }
    });
    REQUIRE(coordinator.ClearDeviceCache());
    CHECK(coordinator.DeviceEvictions().flush.blocks == 1u);
    CHECK(coordinator.DeviceEvictions().flush.host_resident == 0u);
    CHECK(coordinator.Prober().ProbePrefix(hashes).host.num_common_tokens == 0);
}

TEST_CASE("CacheCoordinatorTest.ClearCacheRemovesDeviceAndHostEntries") {
    BlockPool device_pool(4, {1});
    BlockPool host_pool(4, {1});
    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4}};
    CacheCoordinator coordinator = MakeCoordinator(
        specs, /*prefix_granularity=*/4, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
        /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> hashes = ContentHashes({{1, 2, 3, 4}});

    CacheForGroup(coordinator, device_pool, hashes[0], /*group_id=*/0);
    CacheForGroup(coordinator, host_pool, hashes[0], /*group_id=*/0);

    REQUIRE(coordinator.CacheIsClearable(/*include_host=*/true));
    REQUIRE(coordinator.ClearCache());
    CHECK(coordinator.CacheIsClearable(/*include_host=*/true));
    const PrefixProbe probe = coordinator.Prober().ProbePrefix(hashes);
    CHECK(probe.device.num_common_tokens == 0);
    CHECK(probe.host.num_common_tokens == 0);
    CHECK(device_pool.NumEmptyLcmBlocks() == 4);
    CHECK(host_pool.NumEmptyLcmBlocks() == 4);
}

TEST_CASE("CacheCoordinatorTest.ClearDeviceCacheRejectsPinnedEntryWithoutPartialMutation") {
    BlockPool pool(4, {1});
    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4}};
    CacheCoordinator coordinator = MakeCoordinator(specs, /*prefix_granularity=*/4, pool, /*enable_l3_storage=*/false,
                                                   /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                                                   /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> hashes = ContentHashes({{1, 2, 3, 4}, {5, 6, 7, 8}});
    CacheForGroup(coordinator, pool, hashes[0], /*group_id=*/0);
    CacheForGroup(coordinator, pool, hashes[1], /*group_id=*/0);
    CacheBlockRef pin = coordinator.AcquireDeviceCachedBlock(Key(hashes[0], /*group_id=*/0));

    CHECK_FALSE(coordinator.ClearDeviceCache());
    CHECK_FALSE(coordinator.CacheIsClearable(/*include_host=*/false));
    CHECK(coordinator.Prober().ProbePrefix(hashes).device.num_common_tokens == 8);
    {
        INFO("a refused clear evicts nothing");
        CHECK(coordinator.DeviceEvictions().flush.blocks == 0u);
    }

    pin.reset();
    CHECK(coordinator.CacheIsClearable(/*include_host=*/false));
    CHECK(coordinator.ClearDeviceCache());
    CHECK(coordinator.Prober().ProbePrefix(hashes).device.num_common_tokens == 0);
    CHECK(coordinator.DeviceEvictions().flush.blocks == 2u);
    {
        INFO("no Host pool");
        CHECK(coordinator.DeviceEvictions().flush.host_resident == 0u);
    }
}

TEST_CASE("CacheCoordinatorAdmissionTest.ReportsOnlyFreshlyAllocatedKernelPageIds") {
    BlockPool pool(4, {4, 1});
    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 4, .block_granularity = 4},
        {.attn_kind = AttnKind::kState, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    CacheCoordinator coordinator = MakeCoordinator(specs, /*prefix_granularity=*/4, pool, /*enable_l3_storage=*/false,
                                                   /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                                                   /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(coordinator.NumGroups());
    std::vector<GroupDemand> first_demands = {
        GroupDemand{.table = &tables[0], .extent = DenseGrowth{5}},
        GroupDemand{.table = &tables[1], .extent = StateStep{StateStep::Kind::kRotate}},
    };
    const AdmissionOutcome first_outcome =
        coordinator.Admit(coordinator.Prober().ProbePrefix({}), first_demands, RequestProgress{},
                          /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt,
                          /*session_id=*/{}, /*cache_group_id=*/{});
    const auto* first = std::get_if<AdmissionResult>(&first_outcome);
    REQUIRE(first != nullptr);
    REQUIRE(first->new_page_ids.size() == 2u);
    CHECK(first->new_page_ids[0] == coordinator.Allocator(0).BlockTablePageIds(tables[0]));
    REQUIRE(tables[1].NumBlocks() == 2);
    {
        INFO("cold start leaves slot 0 null");
        CHECK_FALSE(tables[1].Blocks()[0]);
    }
    {
        INFO("only the live State slot is allocated on cold start");
        CHECK(first->new_page_ids[1] ==
              std::vector<std::int32_t>{coordinator.Allocator(1).ResolveCacheBlockId(*tables[1].Blocks()[1])});
    }

    // One more token fits the full group's block, and a decode step releases
    // the State input without acquiring: nothing fresh to zero.
    std::vector<GroupDemand> tail_demands = {
        GroupDemand{.table = &tables[0], .extent = DenseGrowth{1}},
        GroupDemand{.table = &tables[1], .extent = StateStep{StateStep::Kind::kRelease}},
    };
    const AdmissionOutcome tail_outcome =
        coordinator.Admit(coordinator.Prober().ProbePrefix({}), tail_demands, RequestProgress{},
                          /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, first->access_epoch,
                          /*session_id=*/{}, /*cache_group_id=*/{});
    const auto* tail = std::get_if<AdmissionResult>(&tail_outcome);
    REQUIRE(tail != nullptr);
    REQUIRE(tail->new_page_ids.size() == 2u);
    CHECK(tail->new_page_ids[0].empty());
    CHECK(tail->new_page_ids[1].empty());
}

TEST_CASE("CacheCoordinatorAdmissionTest.AcquireMatchedFullPrefixUsesOneAccessEpoch") {
    BlockPool pool(8, {1});
    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
    };
    CacheCoordinator coordinator = MakeCoordinator(specs, /*prefix_granularity=*/4, pool, /*enable_l3_storage=*/false,
                                                   /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                                                   /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> hashes = ContentHashes({{1, 1, 1, 1}, {2, 2, 2, 2}, {3, 3, 3, 3}, {4, 4, 4, 4}});

    std::vector<BlockTable> cached_tables(coordinator.NumGroups());
    REQUIRE(AdmitForTest(coordinator, cached_tables, /*num_tokens=*/16));
    CacheFullBlocksForTest(coordinator, cached_tables, hashes);
    std::vector<CacheBlockLocation> locations;
    for (const CacheBlockRef& block_ref : cached_tables[0].Blocks()) {
        locations.push_back(block_ref->Location());
    }
    coordinator.Free(cached_tables);

    std::vector<BlockTable> hit_tables(coordinator.NumGroups());
    const std::array<std::int32_t, 1> no_new_tokens{0};
    std::vector<GroupDemand> hit_demands = FreshDemands(hit_tables, no_new_tokens);
    REQUIRE(std::holds_alternative<AdmissionResult>(
        coordinator.Admit(coordinator.Prober().ProbePrefix(hashes), hit_demands, RequestProgress{},
                          /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt,
                          /*session_id=*/{}, /*cache_group_id=*/{})));

    std::vector<std::uint64_t> access_epochs;
    for (CacheBlockLocation location : locations) {
        const std::optional<PrefixCacheIndex::CachedBlockMetadata> metadata =
            coordinator.GroupPrefixIndex(0).MetadataFor(pool, location);
        REQUIRE(metadata);
        access_epochs.push_back(metadata->eviction.last_access_epoch);
    }
    REQUIRE(access_epochs.size() == 4u);
    CHECK(std::ranges::all_of(access_epochs, [&](std::uint64_t epoch) { return epoch == access_epochs.front(); }));
}

TEST_CASE("CacheCoordinatorAdmissionTest.LaterChunksReuseRequestAccessEpoch") {
    BlockPool pool(8, {1});
    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
    };
    CacheCoordinator coordinator = MakeCoordinator(specs, /*prefix_granularity=*/4, pool, /*enable_l3_storage=*/false,
                                                   /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                                                   /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> hashes = ContentHashes({{1, 1, 1, 1}, {2, 2, 2, 2}, {3, 3, 3, 3}, {4, 4, 4, 4}});
    std::vector<BlockTable> tables(coordinator.NumGroups());

    const std::optional<AdmissionResult> first = AdmitForTest(coordinator, tables, /*num_tokens=*/8);
    REQUIRE(first);

    std::vector<GroupDemand> second_demands{GroupDemand{.table = &tables[0], .extent = DenseGrowth{8}}};
    const RequestProgress second_progress{
        .completed_pages =
            CompletedPages{
                .prefix_hashes = std::span<const std::string>(hashes).first(2),
                .first_new_prefix_page = 0,
                .boundary_kind = CacheBoundaryKind::kChunk,
            },
        .num_computed_tokens = 8,
    };
    const AdmissionOutcome second_outcome =
        coordinator.Admit(coordinator.Prober().ProbePrefix({}), second_demands, second_progress,
                          /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, first->access_epoch,
                          /*session_id=*/{}, /*cache_group_id=*/{});
    const auto* second = std::get_if<AdmissionResult>(&second_outcome);
    REQUIRE(second != nullptr);
    CHECK(second->access_epoch == first->access_epoch);

    std::vector<GroupDemand> final_publication{GroupDemand{.table = &tables[0]}};
    const RequestProgress final_progress{
        .completed_pages =
            CompletedPages{
                .prefix_hashes = hashes,
                .first_new_prefix_page = 2,
                .boundary_kind = CacheBoundaryKind::kEndpoint,
            },
        .num_computed_tokens = 16,
    };
    const AdmissionOutcome final_outcome =
        coordinator.Admit(coordinator.Prober().ProbePrefix({}), final_publication, final_progress,
                          /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, first->access_epoch,
                          /*session_id=*/{}, /*cache_group_id=*/{});
    REQUIRE(std::holds_alternative<AdmissionResult>(final_outcome));

    for (const CacheBlockRef& block_ref : tables[0].Blocks()) {
        const std::optional<PrefixCacheIndex::CachedBlockMetadata> metadata =
            coordinator.GroupPrefixIndex(0).MetadataFor(pool, block_ref->Location());
        REQUIRE(metadata);
        CHECK(metadata->eviction.last_access_epoch == first->access_epoch);
    }
}

TEST_CASE("CacheCoordinatorAdmissionTest.ProbeAndRejectedAdmissionDoNotAdvanceAccessEpoch") {
    BlockPool pool(1, {1});
    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
    };
    CacheCoordinator coordinator = MakeCoordinator(specs, /*prefix_granularity=*/4, pool, /*enable_l3_storage=*/false,
                                                   /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                                                   /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> hashes = ContentHashes({{1, 1, 1, 1}});
    std::vector<BlockTable> owner_tables(coordinator.NumGroups());

    const std::optional<AdmissionResult> owner = AdmitForTest(coordinator, owner_tables, /*num_tokens=*/4);
    REQUIRE(owner);
    coordinator.CacheFullBlocks(owner_tables, hashes, owner->access_epoch, /*first_prefix_page=*/0,
                                CacheBoundaryKind::kChunk);
    const CacheBlockLocation location = owner_tables[0].Blocks().front()->Location();

    PrefixProbe probe = coordinator.Prober().ProbePrefix(hashes);
    std::optional<PrefixCacheIndex::CachedBlockMetadata> metadata =
        coordinator.GroupPrefixIndex(0).MetadataFor(pool, location);
    REQUIRE(metadata);
    CHECK(metadata->eviction.last_access_epoch == owner->access_epoch);

    std::vector<BlockTable> rejected_tables(coordinator.NumGroups());
    std::vector<GroupDemand> rejected_demands{
        GroupDemand{.table = &rejected_tables[0], .extent = DenseGrowth{4}},
    };
    const bool shortfall = std::holds_alternative<AdmissionShortfall>(
        coordinator.Admit(std::move(probe), rejected_demands, RequestProgress{},
                          /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt,
                          /*session_id=*/{}, /*cache_group_id=*/{}));
    CHECK(shortfall);
    metadata = coordinator.GroupPrefixIndex(0).MetadataFor(pool, location);
    REQUIRE(metadata);
    CHECK(metadata->eviction.last_access_epoch == owner->access_epoch);

    coordinator.Free(owner_tables);
    std::vector<BlockTable> hit_tables(coordinator.NumGroups());
    std::vector<GroupDemand> hit_demands{
        GroupDemand{.table = &hit_tables[0]},
    };
    const AdmissionOutcome hit_outcome =
        coordinator.Admit(coordinator.Prober().ProbePrefix(hashes), hit_demands, RequestProgress{},
                          /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt,
                          /*session_id=*/{}, /*cache_group_id=*/{});
    const auto* hit = std::get_if<AdmissionResult>(&hit_outcome);
    REQUIRE(hit != nullptr);
    CHECK(hit->access_epoch == owner->access_epoch + 1);
}

TEST_CASE("CacheCoordinatorAdmissionTest.FullEvictionPrefersOlderRequestBeforePosition") {
    BlockPool pool(4, {1});
    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
    };
    CacheCoordinator coordinator = MakeCoordinator(specs, /*prefix_granularity=*/4, pool, /*enable_l3_storage=*/false,
                                                   /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                                                   /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> old_hashes = ContentHashes({{1, 1, 1, 1}});
    const std::vector<std::string> new_hashes = ContentHashes({{2, 2, 2, 2}, {3, 3, 3, 3}, {4, 4, 4, 4}});

    std::vector<BlockTable> old_tables(coordinator.NumGroups());
    const std::optional<AdmissionResult> old_request = AdmitForTest(coordinator, old_tables, /*num_tokens=*/4);
    REQUIRE(old_request);
    coordinator.CacheFullBlocks(old_tables, old_hashes, old_request->access_epoch, /*first_prefix_page=*/0,
                                CacheBoundaryKind::kChunk);
    coordinator.Free(old_tables);

    std::vector<BlockTable> new_tables(coordinator.NumGroups());
    const std::optional<AdmissionResult> new_request = AdmitForTest(coordinator, new_tables, /*num_tokens=*/12);
    REQUIRE(new_request);
    coordinator.CacheFullBlocks(new_tables, new_hashes, new_request->access_epoch, /*first_prefix_page=*/0,
                                CacheBoundaryKind::kChunk);
    coordinator.Free(new_tables);

    std::vector<BlockTable> contender(coordinator.NumGroups());
    REQUIRE(AdmitForTest(coordinator, contender, /*num_tokens=*/4));
    CHECK_FALSE(coordinator.GroupPrefixIndex(0).Contains(pool, Key(old_hashes[0], 0)));
    for (const std::string& hash : new_hashes) {
        CHECK(coordinator.GroupPrefixIndex(0).Contains(pool, Key(hash, 0)));
    }
}

TEST_CASE("CacheCoordinatorAdmissionTest.FullEvictionIsSuffixFirstWithinOneAccessEpoch") {
    BlockPool pool(4, {1});
    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
    };
    CacheCoordinator coordinator = MakeCoordinator(specs, /*prefix_granularity=*/4, pool, /*enable_l3_storage=*/false,
                                                   /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                                                   /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> hashes = ContentHashes({{1, 1, 1, 1}, {2, 2, 2, 2}, {3, 3, 3, 3}, {4, 4, 4, 4}});

    std::vector<BlockTable> cached_tables(coordinator.NumGroups());
    const std::optional<AdmissionResult> cached_request = AdmitForTest(coordinator, cached_tables, /*num_tokens=*/16);
    REQUIRE(cached_request);
    coordinator.CacheFullBlocks(cached_tables, hashes, cached_request->access_epoch, /*first_prefix_page=*/0,
                                CacheBoundaryKind::kChunk);
    coordinator.Free(cached_tables);

    std::vector<BlockTable> contender(coordinator.NumGroups());
    REQUIRE(AdmitForTest(coordinator, contender, /*num_tokens=*/4));
    for (std::size_t i = 0; i + 1 < hashes.size(); ++i) {
        CHECK(coordinator.GroupPrefixIndex(0).Contains(pool, Key(hashes[i], 0)));
    }
    CHECK_FALSE(coordinator.GroupPrefixIndex(0).Contains(pool, Key(hashes.back(), 0)));
}

TEST_CASE("CacheCoordinatorAdmissionTest.RejectedCachedHitDoesNotRefreshAccessEpoch") {
    BlockPool pool(2, {1});
    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4}};
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> hashes = ContentHashes({{1, 2, 3, 4}, {5, 6, 7, 8}});
    const std::int32_t cached_hit = CacheForGroup(coordinator, pool, hashes[0], 0);
    CacheBlockRef pinned = pool.AcquireBlock(/*group_id=*/0);
    REQUIRE(pinned);
    REQUIRE(pool.NumEmptyLcmBlocks() == 0);
    const CacheBlockLocation cached_location{.lcm_block_id = cached_hit, .slot_index = 0};
    const std::optional<PrefixCacheIndex::CachedBlockMetadata> before =
        coordinator.GroupPrefixIndex(0).MetadataFor(pool, cached_location);
    REQUIRE(before);

    std::vector<BlockTable> tables(coordinator.NumGroups());
    const std::array<std::int32_t, 1> tokens{4};
    std::vector<GroupDemand> demands = FreshDemands(tables, tokens);
    for (int retry = 0; retry < 2; ++retry) {
        PrefixProbe prefix = coordinator.Prober().ProbePrefix(std::span<const std::string>{hashes}.first(1));
        const bool shortfall = std::holds_alternative<AdmissionShortfall>(
            coordinator.Admit(std::move(prefix), demands, RequestProgress{},
                              /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt,
                              /*session_id=*/{}, /*cache_group_id=*/{}));
        CHECK(shortfall);
        CHECK(tables[0].Blocks().empty());
        CHECK(coordinator.GroupPrefixIndex(0).Contains(pool, cached_location));
        const std::optional<PrefixCacheIndex::CachedBlockMetadata> metadata =
            coordinator.GroupPrefixIndex(0).MetadataFor(pool, cached_location);
        REQUIRE(metadata);
        CHECK(metadata->eviction.last_access_epoch == before->eviction.last_access_epoch);
        CHECK_FALSE(metadata->eviction.was_acquired);
    }
}

TEST_CASE("CacheCoordinatorAdmissionTest.UsesPoolAllocationOrderForEmptyParents") {
    BlockPool pool(3, {1});
    std::vector<CacheBlockRef> held = pool.AcquireBlocks(/*group_id=*/0, /*num=*/3);
    REQUIRE(held.size() == 3u);
    const CacheBlockLocation first_released = held[2]->Location();
    const CacheBlockLocation second_released = held[0]->Location();
    held[2].reset();
    held[0].reset();

    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4}};
    CacheCoordinator coordinator = MakeCoordinator(specs, /*prefix_granularity=*/4, pool, /*enable_l3_storage=*/false,
                                                   /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                                                   /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(coordinator.NumGroups());

    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/8));

    REQUIRE(tables[0].NumBlocks() == 2);
    CHECK(tables[0].Blocks()[0]->Location() == first_released);
    CHECK(tables[0].Blocks()[1]->Location() == second_released);
}

TEST_CASE("CacheCoordinatorAdmissionTest.PacksSlotsFromOneNewParentTogether") {
    BlockPool pool(2, {2, 1});
    std::vector<CacheBlockRef> held = pool.AcquireBlocks(/*group_id=*/1, /*num=*/2);
    REQUIRE(held.size() == 2u);
    const CacheBlockLocation first_released = held[1]->Location();
    held[1].reset();
    held[0].reset();

    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 2, .block_granularity = 4}};
    CacheCoordinator coordinator = MakeCoordinator(specs, /*prefix_granularity=*/4, pool, /*enable_l3_storage=*/false,
                                                   /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                                                   /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(coordinator.NumGroups());

    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/8));

    REQUIRE(tables[0].NumBlocks() == 2);
    CHECK(tables[0].Blocks()[0]->Location().lcm_block_id == first_released.lcm_block_id);
    CHECK(tables[0].Blocks()[1]->Location().lcm_block_id == first_released.lcm_block_id);
    CHECK(tables[0].Blocks()[0]->Location().slot_index != tables[0].Blocks()[1]->Location().slot_index);
}

TEST_CASE("CacheCoordinatorAdmissionTest.FreeCachedHitCostsNoAdditionalPlacement") {
    BlockPool pool(2, {1});
    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4}};
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> hashes = ContentHashes({{1, 2, 3, 4}});
    const std::int32_t hit_parent = CacheForGroup(coordinator, pool, hashes[0], 0);
    REQUIRE(pool.NumEmptyLcmBlocks() == 1);

    std::vector<BlockTable> tables(coordinator.NumGroups());
    const std::array<std::int32_t, 1> tokens{4};
    std::vector<GroupDemand> demands = FreshDemands(tables, tokens);
    REQUIRE(std::holds_alternative<AdmissionResult>(
        coordinator.Admit(coordinator.Prober().ProbePrefix(hashes), demands, RequestProgress{},
                          /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt,
                          /*session_id=*/{}, /*cache_group_id=*/{})));

    REQUIRE(tables[0].NumBlocks() == 2);
    CHECK(tables[0].Blocks()[0]->Location().lcm_block_id == hit_parent);
    CHECK(tables[0].Blocks()[1]->Location().lcm_block_id != hit_parent);
    CHECK(pool.NumEmptyLcmBlocks() == 0);
}

TEST_CASE("CacheCoordinatorAdmissionTest.ReservedCapacityLivesInBlockTableUntilConsumed") {
    BlockPool pool(3, {1});
    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4}};
    CacheCoordinator coordinator = MakeCoordinator(specs, /*prefix_granularity=*/4, pool, /*enable_l3_storage=*/false,
                                                   /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                                                   /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(coordinator.NumGroups());
    const std::array<std::int32_t, 1> tokens{1};
    std::vector<GroupDemand> demands = FreshDemands(tables, tokens);
    demands[0].reserve_tokens = 8;

    const AdmissionOutcome outcome =
        coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{}, /*copy_in_blocks=*/{},
                          /*copy_in_point=*/std::nullopt, std::nullopt,
                          /*session_id=*/{}, /*cache_group_id=*/{});
    const auto* result = std::get_if<AdmissionResult>(&outcome);
    REQUIRE(result != nullptr);

    CHECK(result->load_pairs.empty());
    CHECK(tables[0].NumBlocks() == 3);
    CHECK(coordinator.GroupBlocksNeededFor(0, tables[0], /*num_tokens=*/8) == 0);
    const std::int32_t free_before_consume = pool.NumEmptyLcmBlocks();
    coordinator.ConsumeReservedTokens(tables, /*num_tokens=*/8);
    CHECK(tables[0].AvailableTokens() == 3);
    CHECK(pool.NumEmptyLcmBlocks() == free_before_consume);
}

TEST_CASE("CacheCoordinatorAdmissionTest.HeterogeneousGroupsSharePartialAndEmptyParents") {
    BlockPool pool(2, {2, 1});
    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 2, .block_granularity = 4},
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> hashes = ContentHashes({{1, 2, 3, 4}});
    const std::int32_t hit_parent = CacheForGroup(coordinator, pool, hashes[0], 0);
    REQUIRE(pool.NumEmptyLcmBlocks() == 1);

    std::vector<BlockTable> tables(coordinator.NumGroups());
    const std::array<std::int32_t, 2> tokens{4, 4};
    std::vector<GroupDemand> demands = FreshDemands(tables, tokens);
    REQUIRE(std::holds_alternative<AdmissionResult>(
        coordinator.Admit(coordinator.Prober().ProbePrefix(hashes), demands, RequestProgress{},
                          /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt,
                          /*session_id=*/{}, /*cache_group_id=*/{})));

    REQUIRE(tables[0].NumBlocks() == 1);
    CHECK(tables[0].Blocks()[0]->Location() == (CacheBlockLocation{.lcm_block_id = hit_parent, .slot_index = 1}));
    REQUIRE(tables[1].NumBlocks() == 1);
    CHECK(tables[1].Blocks()[0]->Location().lcm_block_id != hit_parent);
}

TEST_CASE("CacheCoordinatorAdmissionTest.PacksDemandBeforeConsumingAnotherGroupsOnlyParent") {
    BlockPool pool(2, {2, 1});
    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 2, .block_granularity = 4},
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> hashes = ContentHashes({{1, 2, 3, 4}});
    CacheForGroup(coordinator, pool, hashes[0], 0);

    std::vector<BlockTable> tables(coordinator.NumGroups());
    const std::array<std::int32_t, 2> tokens{8, 4};
    std::vector<GroupDemand> demands = FreshDemands(tables, tokens);
    REQUIRE(std::holds_alternative<AdmissionResult>(
        coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{},
                          /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt,
                          /*session_id=*/{}, /*cache_group_id=*/{})));

    REQUIRE(tables[0].NumBlocks() == 2);
    const std::int32_t packed_parent = tables[0].Blocks()[0]->Location().lcm_block_id;
    CHECK(tables[0].Blocks()[1]->Location().lcm_block_id == packed_parent);
    REQUIRE(tables[1].NumBlocks() == 1);
    CHECK(tables[1].Blocks()[0]->Location().lcm_block_id != packed_parent);
}

TEST_CASE("CacheCoordinatorAdmissionTest.RetriesWithCompactPackingWhenGreedyFreeSlotsWouldReject") {
    BlockPool pool(3, {2, 1});
    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 2, .block_granularity = 4},
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> hashes = ContentHashes({{1, 2, 3, 4}, {5, 6, 7, 8}});
    const std::int32_t first_partial_parent = CacheForGroup(coordinator, pool, hashes[0], 0);
    CacheBlockRef fills_first_parent = pool.AcquireBlock(/*group_id=*/0);
    const std::int32_t second_partial_parent = CacheForGroup(coordinator, pool, hashes[1], 0);
    fills_first_parent.reset();
    REQUIRE(first_partial_parent != second_partial_parent);
    REQUIRE(pool.NumEmptyLcmBlocks() == 1);

    std::vector<BlockTable> tables(coordinator.NumGroups());
    const std::array<std::int32_t, 2> tokens{8, 8};
    std::vector<GroupDemand> demands = FreshDemands(tables, tokens);
    REQUIRE(std::holds_alternative<AdmissionResult>(
        coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{},
                          /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt,
                          /*session_id=*/{}, /*cache_group_id=*/{})));

    REQUIRE(tables[0].NumBlocks() == 2);
    CHECK(tables[0].Blocks()[0]->Location().lcm_block_id == tables[0].Blocks()[1]->Location().lcm_block_id);
    REQUIRE(tables[1].NumBlocks() == 2);
    CHECK(tables[1].Blocks()[0]->Location().lcm_block_id != tables[1].Blocks()[1]->Location().lcm_block_id);
}

TEST_CASE("CacheCoordinatorAdmissionTest.KeepsCachedChildrenWhenUnpackedPlacementFits") {
    BlockPool pool(3, {2, 1});
    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 2, .block_granularity = 4},
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> hashes = ContentHashes({{1, 2, 3, 4}, {5, 6, 7, 8}});
    CacheForGroup(coordinator, pool, hashes[0], 0);
    CacheBlockRef fills_first_parent = pool.AcquireBlock(/*group_id=*/0);
    CacheForGroup(coordinator, pool, hashes[1], 0);
    fills_first_parent.reset();

    std::vector<BlockTable> tables(coordinator.NumGroups());
    const std::array<std::int32_t, 2> tokens{8, 0};
    std::vector<GroupDemand> demands = FreshDemands(tables, tokens);
    REQUIRE(std::holds_alternative<AdmissionResult>(
        coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{},
                          /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt,
                          /*session_id=*/{}, /*cache_group_id=*/{})));

    CHECK(coordinator.GroupPrefixIndex(0).NumEntries(pool) == 2);
}

TEST_CASE("CacheCoordinatorAdmissionTest.UsesEmptyParentBeforeEvictingCachedChild") {
    BlockPool pool(2, {2});
    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 2, .block_granularity = 4},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> hashes = ContentHashes({{1, 2, 3, 4}});
    CacheForGroup(coordinator, pool, hashes[0], 0);
    REQUIRE(pool.NumEmptyLcmBlocks() == 1);

    std::vector<BlockTable> tables(coordinator.NumGroups());
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/8));

    CHECK(coordinator.GroupPrefixIndex(0).NumEntries(pool) == 1);
    CHECK(tables[0].NumBlocks() == 2);
}

TEST_CASE("CacheCoordinatorAdmissionTest.DoesNotShareFreeSlotsFromBoundForeignParent") {
    BlockPool pool(1, {4, 1});
    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 4, .block_granularity = 4},
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    CacheBlockRef pinned = pool.AcquireBlock(/*group_id=*/0);
    REQUIRE(pinned);

    std::vector<BlockTable> tables(coordinator.NumGroups());
    const std::array<std::int32_t, 2> tokens{0, 4};
    std::vector<GroupDemand> demands = FreshDemands(tables, tokens);
    CHECK(std::holds_alternative<AdmissionShortfall>(
        coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{},
                          /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt,
                          /*session_id=*/{}, /*cache_group_id=*/{})));

    CHECK(pool.BoundGroup(1) == std::optional<std::uint32_t>{0});
    CHECK(tables[0].Blocks().empty());
    CHECK(tables[1].Blocks().empty());
}

TEST_CASE("CacheCoordinatorAdmissionTest.EvictsOldestCachedChildNeededForCapacity") {
    BlockPool pool(1, {2});
    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 2, .block_granularity = 4},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> hashes = ContentHashes({{1, 2, 3, 4}, {5, 6, 7, 8}});
    CacheForGroup(coordinator, pool, hashes[0], 0);
    CacheForGroup(coordinator, pool, hashes[1], 0);

    std::vector<BlockTable> tables(coordinator.NumGroups());
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/4));

    CHECK_FALSE(coordinator.GroupPrefixIndex(0).Contains(pool, Key(hashes[0], 0)));
    CHECK(coordinator.GroupPrefixIndex(0).Contains(pool, Key(hashes[1], 0)));
}

TEST_CASE("CacheCoordinatorAdmissionTest.ScatteredAvailableSlotsWaitForAWholeParentToBeReleasable") {
    BlockPool pool(2, {4, 1});
    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = 4},
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
    };
    auto coordinator = MakeCoordinator(specs, 4, pool, false, nullptr, /*disk_pool=*/nullptr, nullptr, false, false,
                                       /*checkpoint_retention_requests=*/0);
    const auto hashes = ContentHashes({{1, 1, 1, 1},
                                       {2, 2, 2, 2},
                                       {3, 3, 3, 3},
                                       {4, 4, 4, 4},
                                       {5, 5, 5, 5},
                                       {6, 6, 6, 6},
                                       {7, 7, 7, 7},
                                       {8, 8, 8, 8}});
    for (const auto& hash : hashes) {
        CacheForGroup(coordinator, pool, hash, 0);
    }
    CacheBlockRef first = coordinator.GroupPrefixIndex(0).Find(pool, Key(hashes[0], 0));
    CacheBlockRef second = coordinator.GroupPrefixIndex(0).Find(pool, Key(hashes[4], 0));
    REQUIRE(first->Location().lcm_block_id != second->Location().lcm_block_id);
    std::vector<BlockTable> tables(2);
    const auto demands = FreshDemands(tables, std::array<std::int32_t, 2>{0, 4});
    for (int attempt = 0; attempt < 2; ++attempt) {
        CHECK(std::holds_alternative<AdmissionShortfall>(
            coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{},
                              /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt,
                              /*session_id=*/{}, /*cache_group_id=*/{})));
        CHECK(coordinator.GroupPrefixIndex(0).NumEntries(pool) == 8);
        CHECK(tables[1].Blocks().empty());
    }
    first.reset();
    REQUIRE(std::holds_alternative<AdmissionResult>(
        coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{},
                          /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt,
                          /*session_id=*/{}, /*cache_group_id=*/{})));
    CHECK(coordinator.GroupPrefixIndex(0).NumEntries(pool) == 4);
    CHECK(tables[1].NumBlocks() == 1);
    CHECK(coordinator.GroupPrefixIndex(0).Contains(pool, Key(hashes[4], 0)));
}

TEST_CASE("CacheCoordinatorAdmissionTest.FullEvictionUsesAccessEpochInsteadOfPermanentHitClass") {
    BlockPool pool(2, {1});
    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> hashes = ContentHashes({{1, 2, 3, 4}, {5, 6, 7, 8}});

    std::vector<BlockTable> first_tables(coordinator.NumGroups());
    const std::optional<AdmissionResult> first = AdmitForTest(coordinator, first_tables, /*num_tokens=*/4);
    REQUIRE(first);
    coordinator.CacheFullBlocks(first_tables, std::span{hashes}.first(1), first->access_epoch, /*first_prefix_page=*/0,
                                CacheBoundaryKind::kChunk);
    coordinator.Free(first_tables);

    std::vector<BlockTable> hit_tables(coordinator.NumGroups());
    const std::array<std::int32_t, 1> no_new_tokens{0};
    std::vector<GroupDemand> hit_demands = FreshDemands(hit_tables, no_new_tokens);
    REQUIRE(std::holds_alternative<AdmissionResult>(
        coordinator.Admit(coordinator.Prober().ProbePrefix(std::span{hashes}.first(1)), hit_demands, RequestProgress{},
                          /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt,
                          /*session_id=*/{}, /*cache_group_id=*/{})));
    coordinator.Free(hit_tables);

    std::vector<BlockTable> second_tables(coordinator.NumGroups());
    const std::optional<AdmissionResult> second = AdmitForTest(coordinator, second_tables, /*num_tokens=*/4);
    REQUIRE(second);
    coordinator.CacheFullBlocks(second_tables, std::span{hashes}.subspan(1), second->access_epoch,
                                /*first_prefix_page=*/0, CacheBoundaryKind::kChunk);
    coordinator.Free(second_tables);
    REQUIRE(pool.NumEmptyLcmBlocks() == 0);

    std::vector<BlockTable> fresh_tables(coordinator.NumGroups());
    REQUIRE(AdmitForTest(coordinator, fresh_tables, /*num_tokens=*/4));

    CHECK_FALSE(coordinator.GroupPrefixIndex(0).Contains(pool, Key(hashes[0], 0)));
    CHECK(coordinator.GroupPrefixIndex(0).Contains(pool, Key(hashes[1], 0)));
}

TEST_CASE("CacheCoordinatorAdmissionTest.OrdinarySwaKeepsLongerUnhitFrontier") {
    BlockPool pool(2, {1});
    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 8,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 4},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> hashes = ContentHashes({{1, 2, 3, 4}, {5, 6, 7, 8}});
    constexpr std::uint64_t kSameAccessEpoch = 7;

    CacheBoundaryForGroup(coordinator, pool, hashes[0], /*group_id=*/0, kSameAccessEpoch,
                          /*logical_block_index=*/7);
    CacheBoundaryForGroup(coordinator, pool, hashes[1], /*group_id=*/0, kSameAccessEpoch,
                          /*logical_block_index=*/3);

    std::vector<BlockTable> tables(coordinator.NumGroups());
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/4));

    CHECK(coordinator.GroupPrefixIndex(0).Contains(pool, Key(hashes[0], 0)));
    CHECK_FALSE(coordinator.GroupPrefixIndex(0).Contains(pool, Key(hashes[1], 0)));
}

TEST_CASE("CacheCoordinatorAdmissionTest.MixedGroupTieEvictsNonClosedBeforeFullHistory") {
    BlockPool pool(3, {1, 1, 1});
    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        {.attn_kind = AttnKind::kState, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> hashes = ContentHashes({{1, 1, 1, 1}, {2, 2, 2, 2}, {3, 3, 3, 3}});
    constexpr std::uint64_t kSameAccessEpoch = 7;

    CacheBoundaryForGroup(coordinator, pool, hashes[0], /*group_id=*/0, kSameAccessEpoch,
                          /*logical_block_index=*/1);
    CacheBoundaryForGroup(coordinator, pool, hashes[1], /*group_id=*/1, kSameAccessEpoch,
                          /*logical_block_index=*/3, CacheBoundaryKind::kEndpoint);
    CacheBoundaryForGroup(coordinator, pool, hashes[2], /*group_id=*/2, kSameAccessEpoch,
                          /*logical_block_index=*/9);

    std::vector<BlockTable> tables(coordinator.NumGroups());
    std::vector<GroupDemand> demands = {
        {.table = &tables[0], .extent = DenseGrowth{4}},
        {.table = &tables[1], .extent = StateStep{StateStep::Kind::kKeep}},
        {.table = &tables[2]},
    };
    REQUIRE(std::holds_alternative<AdmissionResult>(
        coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{},
                          /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt,
                          /*session_id=*/{}, /*cache_group_id=*/{})));

    CHECK(coordinator.GroupPrefixIndex(0).Contains(pool, Key(hashes[0], 0)));
    CHECK_FALSE(coordinator.GroupPrefixIndex(1).Contains(pool, Key(hashes[1], 1)));
    CHECK(coordinator.GroupPrefixIndex(2).Contains(pool, Key(hashes[2], 2)));
}

TEST_CASE("CacheCoordinatorAdmissionTest.MergesGroupEpochsWithPinnedEntriesInEitherGroupOrder") {
    for (std::uint32_t state_group : {0u, 1u}) {
        INFO(state_group);
        const std::uint32_t full_group = 1 - state_group;
        BlockPool pool(3, {1, 1});
        std::vector<CacheGroupSpec> specs(2);
        specs[state_group] = CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1};
        specs[full_group] =
            CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 4};
        CacheCoordinator coordinator = MakeCoordinator(specs, 4, pool, false, nullptr, /*disk_pool=*/nullptr, nullptr,
                                                       false, false, /*checkpoint_retention_requests=*/0);
        const auto hashes = ContentHashes({{1, 1, 1, 1}, {2, 2, 2, 2}, {3, 3, 3, 3}});
        CacheBoundaryForGroup(coordinator, pool, hashes[0], full_group, 1, 0, CacheBoundaryKind::kEndpoint);
        CacheBoundaryForGroup(coordinator, pool, hashes[1], state_group, 2, 0, CacheBoundaryKind::kEndpoint);
        CacheBoundaryForGroup(coordinator, pool, hashes[2], full_group, 3, 1, CacheBoundaryKind::kEndpoint);
        CacheBlockRef pinned = coordinator.GroupPrefixIndex(full_group).Find(pool, Key(hashes[0], full_group));
        REQUIRE(pinned);
        std::vector<BlockTable> tables(2);
        std::vector<GroupDemand> demands(2);
        demands[state_group] = GroupDemand{.table = &tables[state_group], .extent = StateStep{StateStep::Kind::kKeep}};
        demands[full_group] = GroupDemand{.table = &tables[full_group], .extent = DenseGrowth{4}};
        REQUIRE(std::holds_alternative<AdmissionResult>(
            coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{},
                              /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt,
                              /*session_id=*/{}, /*cache_group_id=*/{})));
        CHECK(coordinator.GroupPrefixIndex(full_group).Contains(pool, Key(hashes[0], full_group)));
        CHECK_FALSE(coordinator.GroupPrefixIndex(state_group).Contains(pool, Key(hashes[1], state_group)));
        CHECK(coordinator.GroupPrefixIndex(full_group).Contains(pool, Key(hashes[2], full_group)));
    }
}

TEST_CASE("CacheCoordinatorAdmissionTest.RetriesWithFreshCursorsAfterPinnedAdmissionFails") {
    BlockPool pool(3, {1, 1, 1});
    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        {.attn_kind = AttnKind::kState, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
    };
    CacheCoordinator coordinator = MakeCoordinator(specs, /*prefix_granularity=*/4, pool, /*enable_l3_storage=*/false,
                                                   /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                                                   /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/true,
                                                   /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> hashes = ContentHashes({{1, 1, 1, 1}, {2, 2, 2, 2}, {3, 3, 3, 3}});
    constexpr std::uint64_t kSameAccessEpoch = 7;

    CacheBoundaryForGroup(coordinator, pool, hashes[0], /*group_id=*/0, kSameAccessEpoch,
                          /*logical_block_index=*/1, CacheBoundaryKind::kChunk);
    CacheBoundaryForGroup(coordinator, pool, hashes[1], /*group_id=*/1, kSameAccessEpoch,
                          /*logical_block_index=*/3, CacheBoundaryKind::kEndpoint);
    CacheBoundaryForGroup(coordinator, pool, hashes[2], /*group_id=*/2, /*access_epoch=*/1,
                          /*logical_block_index=*/9, CacheBoundaryKind::kChunk);

    std::vector<BlockTable> tables(coordinator.NumGroups());
    std::vector<GroupDemand> demands = {
        {.table = &tables[0], .extent = DenseGrowth{4}},
        {.table = &tables[1], .extent = StateStep{StateStep::Kind::kKeep}},
        {.table = &tables[2]},
    };
    std::vector<CacheBlockRef> pins;
    for (std::uint32_t group = 0; group < 3; ++group) {
        pins.push_back(coordinator.GroupPrefixIndex(group).Find(pool, Key(hashes[group], group, 0)));
        REQUIRE(pins.back());
    }
    for (int attempt = 0; attempt < 3; ++attempt) {
        CHECK(std::holds_alternative<AdmissionShortfall>(
            coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{},
                              /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt,
                              /*session_id=*/{}, /*cache_group_id=*/{})));
        for (const BlockTable& table : tables) {
            CHECK(table.NumBlocks() == 0);
        }
    }
    // A new plan must revisit exhausted streams after references are released.
    // The oldest epoch stays pinned; the unpinned tie still favors state.
    pins[0].reset();
    pins[1].reset();
    REQUIRE(std::holds_alternative<AdmissionResult>(
        coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{},
                          /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt,
                          /*session_id=*/{}, /*cache_group_id=*/{})));

    CHECK(coordinator.GroupPrefixIndex(0).Contains(pool, Key(hashes[0], 0, 0)));
    CHECK_FALSE(coordinator.GroupPrefixIndex(1).Contains(pool, Key(hashes[1], 1, 0)));
    CHECK(coordinator.GroupPrefixIndex(2).Contains(pool, Key(hashes[2], 2, 0)));
}

// The feasibility walk stops releasing at the block that completes the fit,
// yet reads that block's epoch whole: a pin later in the epoch is found and
// leaves the available order. The fit can complete at the walk's last
// unpinned block; one block more walks every epoch, fails, and finds every
// pin.
TEST_CASE("CacheCoordinatorAdmissionTest.AFitPartwayThroughAnEpochStillFindsThatEpochsPins") {
    for (const std::int32_t blocks : {5, 7, 8}) {
        INFO(blocks);
        BlockPool pool(8, {1});
        const std::array specs{
            CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 4}};
        CacheCoordinator coordinator = MakeCoordinator(specs, 4, pool, false, nullptr, /*disk_pool=*/nullptr, nullptr,
                                                       false, false, /*checkpoint_retention_requests=*/0);
        std::vector<std::string> hashes;
        for (std::int32_t i = 0; i < 8; ++i) {
            hashes.push_back(ContentHashes({{i, i, i, i}}).front());
            // Two epochs of four; in each, location order is registration order.
            CacheBoundaryForGroup(coordinator, pool, hashes.back(), /*group_id=*/0, /*access_epoch=*/i / 4 + 1,
                                  /*logical_block_index=*/0);
        }
        const PrefixCacheIndex& index = coordinator.GroupPrefixIndex(0);
        CacheBlockRef pinned = index.Find(pool, Key(hashes[7], 0));
        REQUIRE(pinned);
        REQUIRE(index.PotentiallyEvictableEntries(pool) == 8u);

        std::vector<BlockTable> tables(1);
        const bool fits = blocks < 8;
        const auto admitted = AdmitForTest(coordinator, tables, /*num_tokens=*/blocks * 4);
        REQUIRE(admitted.has_value() == fits);
        for (std::int32_t i = 0; i < 8; ++i) {
            {
                INFO(i);
                CHECK(index.Contains(pool, Key(hashes[i], 0)) == (!fits || i >= blocks));
            }
        }
        CHECK(tables[0].NumBlocks() == (fits ? blocks : 0));
        // The unpinned entries no victim took stay available; the pin does not.
        const std::size_t untaken = fits ? 7 - blocks : 7;
        CHECK(index.PotentiallyEvictableEntries(pool) == untaken);
        pinned.reset();
        CHECK(index.PotentiallyEvictableEntries(pool) == untaken + 1);
    }
}

// Two blocks per parent: releasing a block's partner empties a parent but
// takes its hole away, so the fit can complete well after the walk last
// asked. The walk still ends with the epoch the fit completes in, and never
// reads the next one: a pin there stays unfound.
TEST_CASE("CacheCoordinatorAdmissionTest.AFitCompletedLateInAnEpochEndsTheWalkThere") {
    BlockPool pool(4, {2});
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 4}};
    CacheCoordinator coordinator = MakeCoordinator(specs, 4, pool, false, nullptr, /*disk_pool=*/nullptr, nullptr,
                                                   false, false, /*checkpoint_retention_requests=*/0);
    std::vector<std::string> hashes;
    for (std::int32_t i = 0; i < 8; ++i) {
        hashes.push_back(ContentHashes({{i, i, i, i}}).front());
        // Two epochs of two parents each.
        CacheBoundaryForGroup(coordinator, pool, hashes.back(), /*group_id=*/0, /*access_epoch=*/i / 4 + 1,
                              /*logical_block_index=*/0);
    }
    const PrefixCacheIndex& index = coordinator.GroupPrefixIndex(0);
    CacheBlockRef pinned = index.Find(pool, Key(hashes[7], 0));
    REQUIRE(pinned);

    std::vector<BlockTable> tables(1);
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/3 * 4));
    for (std::int32_t i = 0; i < 8; ++i) {
        {
            INFO(i);
            CHECK(index.Contains(pool, Key(hashes[i], 0)) == (i >= 3));
        }
    }
    // Four entries of the second epoch, the pin among them, and the first
    // epoch's untaken one.
    CHECK(index.PotentiallyEvictableEntries(pool) == 5u);
}

TEST_CASE("CacheCoordinatorAdmissionTest.AReleasedCheckpointCanLeaveWithItsCanonicalPrefix") {
    for (const auto& [reverse_access_order, allow_block_eviction, state_groups] :
         {std::tuple{false, false, 1}, std::tuple{false, true, 1}, std::tuple{false, false, 3},
          std::tuple{false, true, 3}, std::tuple{true, false, 1}, std::tuple{true, true, 1}, std::tuple{true, false, 3},
          std::tuple{true, true, 3}}) {
        INFO(reverse_access_order);
        INFO(allow_block_eviction);
        INFO(state_groups);
        const auto num_groups = static_cast<std::size_t>(state_groups) + 1;
        const auto capacity = 5 + 2 * state_groups + (reverse_access_order ? 2 + state_groups : 0);
        const std::vector<std::int32_t> packing(num_groups, 1);
        BlockPool pool(capacity, packing);
        BlockPool host_pool(capacity, packing);
        std::vector<CacheGroupSpec> specs(
            num_groups,
            CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0});
        specs[0] = {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 4};
        auto coordinator =
            MakeCoordinator(specs, 4, pool, false, &host_pool, /*disk_pool=*/nullptr, nullptr, false, true,
                            /*checkpoint_retention_requests=*/0);
        LoneRequestAdmission lone{coordinator};
        const std::vector<std::string> hashes = ContentHashes({{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}});
        const auto prefix = std::span<const std::string>(hashes).first(2);
        // A plain copy: the analyzer cannot follow a lambda's capture of a
        // structured binding.
        const bool evict = allow_block_eviction;
        const auto admit = [&](std::vector<GroupDemand>& demands, const RequestProgress& progress) {
            if (evict) {
                return lone.Admit(coordinator.Prober().ProbePrefix({}), demands, progress,
                                  /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt,
                                  /*session_id=*/{}, /*cache_group_id=*/{});
            }
            return coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, progress, /*copy_in_blocks=*/{},
                                     /*copy_in_point=*/std::nullopt, std::nullopt, /*session_id=*/{},
                                     /*cache_group_id=*/{});
        };

        // A live older request can publish its KV under its admission epoch
        // after a newer request publishes State, reversing their eviction order.
        std::vector<BlockTable> older(num_groups);
        std::optional<std::uint64_t> older_epoch;
        if (reverse_access_order) {
            std::vector<GroupDemand> older_demands{{.table = &older[0], .extent = DenseGrowth{8}}};
            for (std::size_t group = 1; group < num_groups; ++group) {
                older_demands.push_back(
                    {.table = &older[group], .extent = StateStep{.kind = StateStep::Kind::kRotate}});
            }
            auto admission_outcome = admit(older_demands, RequestProgress{});
            const auto* admission = std::get_if<AdmissionResult>(&admission_outcome);
            REQUIRE(admission != nullptr);
            older_epoch = admission->access_epoch;
        }

        // The prefix has KV but no State checkpoint, so P must recompute it.
        std::vector<BlockTable> publisher(num_groups);
        std::vector<GroupDemand> publish_demands{{.table = &publisher[0], .extent = DenseGrowth{8}}};
        for (std::size_t group = 1; group < num_groups; ++group) {
            publish_demands.push_back(
                {.table = &publisher[group], .extent = StateStep{.kind = StateStep::Kind::kKeep}});
        }
        REQUIRE(std::holds_alternative<AdmissionResult>(admit(publish_demands, RequestProgress{})));
        coordinator.CacheCompletedBlocks(
            publisher,
            RequestProgress{.completed_pages = CompletedPages{.prefix_hashes = prefix}, .num_computed_tokens = 8},
            CacheCoordinatorTestAccess::NextAccessEpoch(coordinator));
        coordinator.Free(publisher);
        CHECK(coordinator.Prober().ProbePrefix(prefix).device.num_common_tokens == 0);

        std::vector<BlockTable> tables(num_groups);
        std::vector<GroupDemand> demands{{.table = &tables[0], .extent = DenseGrowth{8}}};
        for (std::size_t group = 1; group < num_groups; ++group) {
            demands.push_back({.table = &tables[group], .extent = StateStep{.kind = StateStep::Kind::kRotate}});
        }
        REQUIRE(std::holds_alternative<AdmissionResult>(admit(demands, RequestProgress{})));
        demands[0].extent = DenseGrowth{4};
        const RequestProgress junction{.completed_pages = CompletedPages{.prefix_hashes = prefix,
                                                                         .preserve_source_blocks = true,
                                                                         .publish_state = true,
                                                                         .boundary_kind = CacheBoundaryKind::kEndpoint},
                                       .num_computed_tokens = 8};
        REQUIRE(std::holds_alternative<AdmissionResult>(admit(demands, junction)));
        REQUIRE(pool.NumEmptyLcmBlocks() == 0);
        if (older_epoch) {
            coordinator.CacheCompletedBlocks(
                older,
                RequestProgress{
                    .completed_pages = CompletedPages{.prefix_hashes = prefix, .preserve_source_blocks = true},
                    .num_computed_tokens = 8},
                *older_epoch);
        }
        const auto sources = BlockTableLcmBlockIds(tables[0]);
        const CacheBlockLocation input_location = tables[1].Blocks()[0]->Location();
        const auto evictions_before = coordinator.DeviceEvictions();
        const auto next_chunk = RequestProgress{
            .completed_pages =
                CompletedPages{.prefix_hashes = hashes, .first_new_prefix_page = 2, .preserve_source_blocks = true},
            .num_computed_tokens = 12};

        // An outside reader prevents both reclaiming the input and evicting
        // its canonical prefix. A failed plan must leave the tables intact.
        CacheBlockRef outside_reader = tables[1].Blocks()[0];
        for (int attempt = 0; attempt < 2; ++attempt) {
            CHECK(std::holds_alternative<AdmissionShortfall>(admit(demands, next_chunk)));
            CHECK(BlockTableLcmBlockIds(tables[0]) == sources);
            CHECK(tables[1].Blocks()[0] == outside_reader);
            CHECK(pool.NumEmptyLcmBlocks() == 0);
        }
        outside_reader.reset();

        // Releasing the input pays for State rotation, but the next KV block
        // also needs the canonical prefix to leave. Its subtree must absorb
        // the input selected for reclaim, including when this segment was
        // already rejected before that selection.
        REQUIRE(std::holds_alternative<AdmissionResult>(admit(demands, next_chunk)));
        const auto after = BlockTableLcmBlockIds(tables[0]);
        REQUIRE(after.size() == sources.size() + 1);
        CHECK(std::equal(sources.begin(), sources.end(), after.begin()));
        CHECK_FALSE(coordinator.GroupPrefixIndex(1).Contains(pool, input_location));
        CHECK(coordinator.DeviceEvictions().request_reclaim.blocks - evictions_before.request_reclaim.blocks ==
              static_cast<std::size_t>(state_groups));
        CHECK(coordinator.DeviceEvictions().request_reclaim_for_write_back -
                  evictions_before.request_reclaim_for_write_back ==
              static_cast<std::size_t>(state_groups));
        std::unordered_set<CacheBlockLocation, CacheBlockLocationHash> written_back;
        auto segments = coordinator.TakeEvictedSegments();
        for (auto& segment : segments) {
            for (auto& member : segment.members) {
                CHECK(written_back.insert(member.device_location).second);
                member.host_block = host_pool.AcquireBlock(member.key.group_id);
                REQUIRE(member.host_block);
            }
            const auto count = segment.members.size();
            const auto settled_count =
                coordinator.Host().SettleEvictedSegment(std::move(segment), /*placed_on_host=*/true).size();
            CHECK(settled_count == count);
        }
        {
            INFO("two canonical KV blocks and the released State inputs");
            CHECK(written_back.size() == 2u + static_cast<std::size_t>(state_groups));
        }
        CHECK(coordinator.Prober().ProbePrefix(prefix).host.num_common_tokens == 8);
        CHECK(pool.NumEmptyLcmBlocks() == 1);
        CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(coordinator).empty());
        coordinator.Free(tables);
        coordinator.Free(older);
    }
}

// Under write-back the only cache is a State checkpoint whose segment holds a
// page in use (held here as a store ticket would hold it), and a request
// needs one parent more than the pool has empty. Admit leaves the checkpoint:
// its segment cannot leave whole. LoneRequestAdmission::Admit takes it alone,
// block by block. The scheduler tries Admit first and hands over to the lone
// admission only once it failed (scheduler/lone_request_recovery.cpp), so a
// failed Admit must change nothing: the two calls in a row admit exactly as
// the lone admission alone does.
TEST_CASE("CacheCoordinatorAdmissionTest.LoneAdmitAfterAFailedAdmitAdmitsAsIfCalledAlone") {
    struct Outcome {
        std::vector<std::vector<std::int32_t>> new_page_ids;
        std::uint64_t access_epoch{0};
        std::uint64_t evicted_blocks{0};
        bool checkpoint_cached{false};
    };
    const auto run = [](bool admit_first) {
        INFO(admit_first);
        BlockPool pool(6, {1, 1});
        BlockPool host_pool(6, {1, 1});
        const std::array specs{
            CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
            CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0}};
        auto coordinator = MakeCoordinator(specs, 4, pool, false, &host_pool, /*disk_pool=*/nullptr, nullptr, false,
                                           /*write_back_evictions=*/true,
                                           /*checkpoint_retention_requests=*/0);
        LoneRequestAdmission lone{coordinator};
        const std::vector<std::string> hashes = ContentHashes({{1, 2, 3, 4}, {5, 6, 7, 8}});
        // Two KV pages and the checkpoint after them stay cached: three of
        // the six parents.
        std::vector<BlockTable> publisher(2);
        CHECK(AdmitForTest(coordinator, publisher, 8));
        coordinator.CacheCompletedBlocks(
            publisher,
            RequestProgress{.completed_pages = CompletedPages{.prefix_hashes = hashes, .publish_state = true},
                            .num_computed_tokens = 8},
            CacheCoordinatorTestAccess::NextAccessEpoch(coordinator));
        const CacheBlockRef held_page = publisher[0].Blocks()[1];
        coordinator.Free(publisher);
        const CacheKey checkpoint{.group_id = 1, .content_hash = ContentHash{hashes[1]}};
        CHECK(coordinator.GroupPrefixIndex(1).Contains(pool, checkpoint));
        CHECK(pool.NumEmptyLcmBlocks() == 3);

        std::vector<BlockTable> tables(2);
        const std::array demands{GroupDemand{.table = &tables[0], .extent = DenseGrowth{16}},
                                 GroupDemand{.table = &tables[1], .extent = StateStep{.kind = StateStep::Kind::kKeep}}};
        if (admit_first) {
            CHECK(std::holds_alternative<AdmissionShortfall>(
                coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{},
                                  /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt,
                                  /*request_access_epoch=*/std::nullopt, /*session_id=*/{},
                                  /*cache_group_id=*/{})));
            CHECK(coordinator.GroupPrefixIndex(1).Contains(pool, checkpoint));
            CHECK(pool.NumEmptyLcmBlocks() == 3);
        }
        const AdmissionOutcome admitted_outcome =
            lone.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{}, /*copy_in_blocks=*/{},
                       /*copy_in_point=*/std::nullopt, /*request_access_epoch=*/std::nullopt, /*session_id=*/{},
                       /*cache_group_id=*/{});
        Outcome outcome;
        const auto* admitted = std::get_if<AdmissionResult>(&admitted_outcome);
        CHECK(admitted != nullptr);
        if (admitted != nullptr) {
            outcome.new_page_ids = admitted->new_page_ids;
            outcome.access_epoch = admitted->access_epoch;
        }
        outcome.evicted_blocks = coordinator.DeviceEvictions().admission.blocks;
        outcome.checkpoint_cached = coordinator.GroupPrefixIndex(1).Contains(pool, checkpoint);
        CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(coordinator).empty());
        coordinator.Free(tables);
        return outcome;
    };
    const Outcome alone = run(/*admit_first=*/false);
    CHECK_FALSE(alone.checkpoint_cached);
    CHECK(alone.evicted_blocks == 1u);
    CHECK(alone.new_page_ids[0].size() == 4u);
    const Outcome after_admit = run(/*admit_first=*/true);
    CHECK(after_admit.new_page_ids == alone.new_page_ids);
    CHECK(after_admit.access_epoch == alone.access_epoch);
    CHECK(after_admit.evicted_blocks == alone.evicted_blocks);
    CHECK(after_admit.checkpoint_cached == alone.checkpoint_cached);
}

TEST_CASE("CacheCoordinatorAdmissionTest.LiveHistoryCannotFundRotationButAReleasedInputCan") {
    for (const std::int32_t capacity : {18, 19}) {
        INFO(capacity);
        BlockPool pool(capacity, {1, 1});
        auto coordinator = MakeCoordinator(
            std::vector<CacheGroupSpec>{
                {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
                {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0}},
            4, pool, false, nullptr, /*disk_pool=*/nullptr, nullptr, false, false, /*checkpoint_retention_requests=*/0);
        std::vector<BlockTable> tables(2);
        std::vector<GroupDemand> demands{
            {.table = &tables[0], .extent = DenseGrowth{64}},
            {.table = &tables[1], .extent = StateStep{.kind = StateStep::Kind::kRotate}},
        };
        REQUIRE(std::holds_alternative<AdmissionResult>(
            coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{},
                              /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt,
                              /*session_id=*/{}, /*cache_group_id=*/{})));
        // Rotate once so slot 0 holds a real block while slot 1 is live (18 blocks total).
        demands[0].extent = DenseGrowth{0};
        REQUIRE(std::holds_alternative<AdmissionResult>(
            coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{},
                              /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt,
                              /*session_id=*/{}, /*cache_group_id=*/{})));
        REQUIRE(pool.NumEmptyLcmBlocks() == capacity - 18);
        const auto history = BlockTableLcmBlockIds(tables[0]);
        CacheBlockRef retained_input = tables[1].Blocks()[0];
        REQUIRE(retained_input);
        demands[0].extent = DenseGrowth{0};
        const RequestProgress progress{.num_computed_tokens = 64};
        if (capacity == 19) {
            // A spare parent funds the rotation even while an outside reader
            // retains the input. The live history is never released.
            REQUIRE(std::holds_alternative<AdmissionResult>(
                coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, progress,
                                  /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt,
                                  /*session_id=*/{}, /*cache_group_id=*/{})));
            CHECK(BlockTableLcmBlockIds(tables[0]) == history);
            CHECK(pool.NumEmptyLcmBlocks() == 0);
            continue;
        }
        const CacheBlockLocation output = tables[1].Blocks()[1]->Location();
        for (int attempt = 0; attempt < 2; ++attempt) {
            CHECK(std::holds_alternative<AdmissionShortfall>(
                coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, progress,
                                  /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt,
                                  /*session_id=*/{}, /*cache_group_id=*/{})));
            CHECK(BlockTableLcmBlockIds(tables[0]) == history);
            CHECK(tables[1].Blocks()[0] == retained_input);
            CHECK(tables[1].Blocks()[1]->Location() == output);
        }
        retained_input.reset();
        REQUIRE(std::holds_alternative<AdmissionResult>(
            coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, progress,
                              /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt,
                              /*session_id=*/{}, /*cache_group_id=*/{})));
        CHECK(BlockTableLcmBlockIds(tables[0]) == history);
        CHECK(tables[1].NumBlocks() == 2);
        CHECK(tables[1].Blocks()[0]);
        CHECK(tables[1].Blocks()[1]);
    }
}

TEST_CASE("CacheCoordinatorAdmissionTest.OnlyNewlyExpiredWindowSlotsCanFundGrowth") {
    BlockPool pool(2, {1});
    const std::vector<CacheGroupSpec> specs = {{.attn_kind = AttnKind::kSlidingWindow,
                                                .sliding_window = 5,
                                                .cache_blocks_per_lcm_block = 1,
                                                .block_granularity = 4}};
    auto coordinator = MakeCoordinator(specs, 4, pool, false, nullptr, /*disk_pool=*/nullptr, nullptr, false, false,
                                       /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(1);
    REQUIRE(AdmitForTest(coordinator, tables, 8));
    const auto original = BlockTableLcmBlockIds(tables[0]);
    std::vector<GroupDemand> demands = {{.table = &tables[0], .extent = DenseGrowth{4}}};
    const auto advance = [&](std::int32_t computed) {
        return std::holds_alternative<AdmissionResult>(coordinator.Admit(
            coordinator.Prober().ProbePrefix({}), demands, RequestProgress{.num_computed_tokens = computed},
            /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt, /*session_id=*/{},
            /*cache_group_id=*/{}));
    };
    CHECK_FALSE(advance(7));
    CHECK(BlockTableLcmBlockIds(tables[0]) == original);
    REQUIRE(advance(8));
    REQUIRE(tables[0].NumBlocks() == 3);
    CHECK_FALSE(tables[0].Blocks()[0]);
    CHECK(tables[0].Blocks()[1]);
    CHECK(tables[0].Blocks()[2]);
    // Reclaimed holes do not supply capacity a second time.
    CHECK_FALSE(advance(8));
    REQUIRE(advance(12));
    REQUIRE(tables[0].NumBlocks() == 4);
    CHECK_FALSE(tables[0].Blocks()[0]);
    CHECK_FALSE(tables[0].Blocks()[1]);
    CHECK(tables[0].Blocks()[2]);
    CHECK(tables[0].Blocks()[3]);
    CHECK(pool.NumEmptyLcmBlocks() == 0);
}

TEST_CASE("CacheCoordinatorAdmissionTest.ExpiredWindowPinsAndHolesDoNotFundGrowthUntilAnOwnerReleases") {
    BlockPool pool(4, {1});
    const std::vector<CacheGroupSpec> specs = {{.attn_kind = AttnKind::kSlidingWindow,
                                                .sliding_window = 5,
                                                .cache_blocks_per_lcm_block = 1,
                                                .block_granularity = 4}};
    auto coordinator = MakeCoordinator(specs, 4, pool, false, nullptr, /*disk_pool=*/nullptr, nullptr, false, false,
                                       /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(1);
    REQUIRE(AdmitForTest(coordinator, tables, 16));
    tables[0].EvictToNull(0).reset();
    const CacheBlockRef unrelated = pool.AcquireBlock(0);
    CacheBlockRef retained = tables[0].Blocks()[1];
    coordinator.CacheDeviceBlock(retained, CacheKey{.content_hash = ContentHash{"expired-window"}},
                                 /*logical_block_index=*/1, CacheBoundaryKind::kChunk, /*access_epoch=*/1);
    const auto before = BlockTableLcmBlockIds(tables[0]);
    const std::vector<GroupDemand> demands = {{.table = &tables[0], .extent = DenseGrowth{8}}};
    const RequestProgress progress{.num_computed_tokens = 16};
    CHECK(std::holds_alternative<AdmissionShortfall>(
        coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, progress, /*copy_in_blocks=*/{},
                          /*copy_in_point=*/std::nullopt, std::nullopt, /*session_id=*/{},
                          /*cache_group_id=*/{})));
    CHECK(BlockTableLcmBlockIds(tables[0]) == before);
    CHECK(tables[0].ReclaimedPrefixBlocks() == 0);

    // The cached block and the uncached expired block now fund two new
    // slots. Neither the hole nor the still-live window supplies capacity.
    retained.reset();
    REQUIRE(std::holds_alternative<AdmissionResult>(
        coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, progress, /*copy_in_blocks=*/{},
                          /*copy_in_point=*/std::nullopt, std::nullopt, /*session_id=*/{},
                          /*cache_group_id=*/{})));
    CHECK(tables[0].ReclaimedPrefixBlocks() == 3);
    REQUIRE(tables[0].NumBlocks() == 6);
    for (std::int32_t slot = 0; slot < 6; ++slot) {
        CHECK(static_cast<bool>(tables[0].Blocks()[slot]) == (slot >= 3));
    }
    CHECK(tables[0].Blocks()[3]->Location().lcm_block_id == before[3]);
    CHECK(pool.NumEmptyLcmBlocks() == 0);
}

TEST_CASE("CacheCoordinatorAdmissionTest.SkipsProtectedOldestEpochAndEvictsLaterEpochs") {
    BlockPool pool(3, {1});
    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
    };
    CacheCoordinator coordinator = MakeCoordinator(specs, /*prefix_granularity=*/4, pool, /*enable_l3_storage=*/false,
                                                   /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                                                   /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/true,
                                                   /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> hashes = ContentHashes({{1, 1, 1, 1}, {2, 2, 2, 2}, {3, 3, 3, 3}});

    // The first candidate epoch is entirely protected by the incoming prefix.
    // The two later epochs must still be considered to make space for the
    // remaining two pages of the request.
    CacheBoundaryForGroup(coordinator, pool, hashes[0], /*group_id=*/0, /*access_epoch=*/1,
                          /*logical_block_index=*/0, CacheBoundaryKind::kChunk);
    CacheBoundaryForGroup(coordinator, pool, hashes[1], /*group_id=*/0, /*access_epoch=*/2,
                          /*logical_block_index=*/1, CacheBoundaryKind::kChunk);
    CacheBoundaryForGroup(coordinator, pool, hashes[2], /*group_id=*/0, /*access_epoch=*/3,
                          /*logical_block_index=*/2, CacheBoundaryKind::kChunk);

    std::vector<BlockTable> tables(coordinator.NumGroups());
    std::vector<GroupDemand> demands = {
        {.table = &tables[0], .extent = DenseGrowth{8}},
    };
    REQUIRE(std::holds_alternative<AdmissionResult>(
        coordinator.Admit(coordinator.Prober().ProbePrefix(std::span{hashes}.first(1)), demands, RequestProgress{},
                          /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt,
                          /*session_id=*/{}, /*cache_group_id=*/{})));

    CHECK(coordinator.GroupPrefixIndex(0).Contains(pool, Key(hashes[0], /*group_id=*/0, /*page_offset=*/0)));
    CHECK_FALSE(coordinator.GroupPrefixIndex(0).Contains(pool, Key(hashes[1], /*group_id=*/0, /*page_offset=*/0)));
    CHECK_FALSE(coordinator.GroupPrefixIndex(0).Contains(pool, Key(hashes[2], /*group_id=*/0, /*page_offset=*/0)));
    CHECK(tables[0].NumBlocks() == 3);
}

TEST_CASE("CacheCoordinatorAdmissionTest.ProspectiveUncachedReclaimDoesNotEvictCachedBlock") {
    BlockPool pool(3, {1});
    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kState, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const std::string cached_hash = ContentHashes({{1, 1, 1, 1}}).front();
    CacheBoundaryForGroup(coordinator, pool, cached_hash, /*group_id=*/0, /*access_epoch=*/1,
                          /*logical_block_index=*/0, CacheBoundaryKind::kChunk);

    // Two prefill steps fill the pool: the cached checkpoint, the first
    // chunk's output (now slot 0) and the second chunk's live slot.
    std::vector<BlockTable> tables(coordinator.NumGroups());
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/4));
    std::vector<GroupDemand> demands = {{.table = &tables[0], .extent = StateStep{StateStep::Kind::kRotate}}};
    const RequestProgress progress{.num_computed_tokens = 4};
    REQUIRE(std::holds_alternative<AdmissionResult>(coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands,
                                                                      progress, /*copy_in_blocks=*/{},
                                                                      /*copy_in_point=*/std::nullopt, std::nullopt,
                                                                      /*session_id=*/{}, /*cache_group_id=*/{})));
    REQUIRE(pool.NumEmptyLcmBlocks() == 0);

    // The third step's rotation releases the request's own unpublished input
    // block, which funds its fresh live slot: the cached checkpoint stays.
    REQUIRE(std::holds_alternative<AdmissionResult>(
        coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{.num_computed_tokens = 8},
                          /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt,
                          /*session_id=*/{}, /*cache_group_id=*/{})));
    CHECK(coordinator.GroupPrefixIndex(0).Contains(pool, Key(cached_hash, 0)));
    CHECK(pool.NumEmptyLcmBlocks() == 0);
}

TEST_CASE("CacheCoordinatorAdmissionTest.RebindsOnlyAfterEvictingWholeForeignParent") {
    BlockPool pool(1, {2, 1});
    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 2, .block_granularity = 4},
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> hashes = ContentHashes({{1, 2, 3, 4}, {5, 6, 7, 8}});
    CacheForGroup(coordinator, pool, hashes[0], 0);
    CacheForGroup(coordinator, pool, hashes[1], 0);
    REQUIRE(pool.BoundGroup(1) == std::optional<std::uint32_t>{0});

    std::vector<BlockTable> tables(coordinator.NumGroups());
    const std::array<std::int32_t, 2> tokens{0, 4};
    std::vector<GroupDemand> demands = FreshDemands(tables, tokens);
    REQUIRE(std::holds_alternative<AdmissionResult>(
        coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{},
                          /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt,
                          /*session_id=*/{}, /*cache_group_id=*/{})));

    CHECK(pool.BoundGroup(1) == std::optional<std::uint32_t>{1});
    CHECK(tables[1].NumBlocks() == 1);
    CHECK(coordinator.GroupPrefixIndex(0).NumEntries(pool) == 0);
}

TEST_CASE("CacheCoordinatorAdmissionTest.UsesLocalSlotAfterEvictingAnotherWholeParent") {
    BlockPool pool(2, {2});
    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 2, .block_granularity = 4},
    };
    CacheCoordinator coordinator = MakeCoordinator(specs, /*prefix_granularity=*/4, pool, /*enable_l3_storage=*/false,
                                                   /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                                                   /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> hashes = ContentHashes({{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}});
    const std::int32_t old_full_parent = CacheForGroup(coordinator, pool, hashes[0], 0);
    CHECK(CacheForGroup(coordinator, pool, hashes[1], 0) == old_full_parent);
    const std::int32_t newest_partial_parent = CacheForGroup(coordinator, pool, hashes[2], 0);
    REQUIRE(old_full_parent != newest_partial_parent);

    std::vector<BlockTable> tables(coordinator.NumGroups());
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/12));

    CHECK_FALSE(coordinator.GroupPrefixIndex(0).Contains(pool, Key(hashes[0], 0)));
    CHECK_FALSE(coordinator.GroupPrefixIndex(0).Contains(pool, Key(hashes[1], 0)));
    CHECK(coordinator.GroupPrefixIndex(0).Contains(pool, Key(hashes[2], 0)));
    REQUIRE(tables[0].NumBlocks() == 3);
    CHECK(tables[0].Blocks()[0]->Location().lcm_block_id == newest_partial_parent);
    CHECK(tables[0].Blocks()[1]->Location().lcm_block_id == old_full_parent);
    CHECK(tables[0].Blocks()[2]->Location().lcm_block_id == old_full_parent);
}

TEST_CASE("CacheCoordinatorAdmissionTest.RestoresOlderSiblingWhenMiddleCandidateFreesRequiredParent") {
    BlockPool pool(2, {2, 1});
    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 2, .block_granularity = 4},
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
    };
    CacheCoordinator coordinator = MakeCoordinator(specs, /*prefix_granularity=*/4, pool, /*enable_l3_storage=*/false,
                                                   /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                                                   /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> hashes = ContentHashes({{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}});
    std::vector<CacheBlockRef> cached = pool.AcquireBlocks(/*group_id=*/0, /*num=*/3);
    REQUIRE(cached.size() == 3u);
    REQUIRE(cached[0]->Location().lcm_block_id == cached[1]->Location().lcm_block_id);
    REQUIRE(cached[0]->Location().lcm_block_id != cached[2]->Location().lcm_block_id);
    const std::int32_t middle_candidate_parent = cached[2]->Location().lcm_block_id;

    coordinator.GroupPrefixIndex(0).Register(pool, cached[0], Key(hashes[0], 0), /*access_epoch=*/1,
                                             /*logical_block_index=*/-1, CacheBoundaryKind::kChunk,
                                             /*newly_cached=*/nullptr, /*session=*/nullptr);
    coordinator.GroupPrefixIndex(0).Register(pool, cached[1], Key(hashes[1], 0), /*access_epoch=*/3,
                                             /*logical_block_index=*/-1, CacheBoundaryKind::kChunk,
                                             /*newly_cached=*/nullptr, /*session=*/nullptr);
    coordinator.GroupPrefixIndex(0).Register(pool, cached[2], Key(hashes[2], 0), /*access_epoch=*/2,
                                             /*logical_block_index=*/-1, CacheBoundaryKind::kChunk,
                                             /*newly_cached=*/nullptr, /*session=*/nullptr);
    cached.clear();

    std::vector<BlockTable> tables(coordinator.NumGroups());
    const std::array<std::int32_t, 2> tokens{0, 4};
    std::vector<GroupDemand> demands = FreshDemands(tables, tokens);
    REQUIRE(std::holds_alternative<AdmissionResult>(
        coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{},
                          /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt,
                          /*session_id=*/{}, /*cache_group_id=*/{})));

    CHECK(coordinator.GroupPrefixIndex(0).Contains(pool, Key(hashes[0], 0)));
    CHECK(coordinator.GroupPrefixIndex(0).Contains(pool, Key(hashes[1], 0)));
    CHECK_FALSE(coordinator.GroupPrefixIndex(0).Contains(pool, Key(hashes[2], 0)));
    REQUIRE(tables[1].NumBlocks() == 1);
    CHECK(tables[1].Blocks()[0]->Location().lcm_block_id == middle_candidate_parent);
}

TEST_CASE("CacheCoordinatorAdmissionTest.ProspectiveHitParentCannotBecomeVictim") {
    BlockPool pool(2, {2, 1});
    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 2, .block_granularity = 4},
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> hashes = ContentHashes({{1, 2, 3, 4}, {5, 6, 7, 8}});
    const std::int32_t protected_parent = CacheForGroup(coordinator, pool, hashes[0], 0);
    CacheForGroup(coordinator, pool, hashes[1], 0);
    CacheForGroup(coordinator, pool, hashes[0], 1);

    std::vector<BlockTable> tables(coordinator.NumGroups());
    const std::array<std::int32_t, 2> tokens{0, 4};
    std::vector<GroupDemand> demands = FreshDemands(tables, tokens);
    PrefixProbe prefix = coordinator.Prober().ProbePrefix(std::span<const std::string>{hashes}.first(1));

    const bool shortfall =
        std::holds_alternative<AdmissionShortfall>(coordinator.Admit(std::move(prefix), demands, RequestProgress{},
                                                                     /*copy_in_blocks=*/{},
                                                                     /*copy_in_point=*/std::nullopt, std::nullopt,
                                                                     /*session_id=*/{}, /*cache_group_id=*/{}));
    CHECK(shortfall);
    CHECK(pool.BoundGroup(protected_parent) == std::optional<std::uint32_t>{0});
    CHECK(coordinator.GroupPrefixIndex(0).NumEntries(pool) == 2);
    CHECK(tables[0].Blocks().empty());
    CHECK(tables[1].Blocks().empty());
}

TEST_CASE("CacheCoordinatorAdmissionTest.ReclaimsTableOwnerBeforeEvictingProspectiveVictim") {
    BlockPool pool(2, {1});
    const std::vector<CacheGroupSpec> specs = {{.attn_kind = AttnKind::kSlidingWindow,
                                                .sliding_window = 5,
                                                .cache_blocks_per_lcm_block = 1,
                                                .block_granularity = 4}};
    CacheCoordinator coordinator = MakeCoordinator(specs, /*prefix_granularity=*/4, pool, /*enable_l3_storage=*/false,
                                                   /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                                                   /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> hashes = ContentHashes({{1, 2, 3, 4}, {5, 6, 7, 8}});

    std::vector<BlockTable> tables(coordinator.NumGroups());
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/8));
    CacheFullBlocksForTest(coordinator, tables, hashes);
    const CacheBlockLocation reclaimed = tables[0].Blocks()[0]->Location();

    std::vector<GroupDemand> demands = {{.table = &tables[0], .extent = DenseGrowth{4}}};
    const RequestProgress progress{.num_computed_tokens = 8};
    REQUIRE(std::holds_alternative<AdmissionResult>(coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands,
                                                                      progress, /*copy_in_blocks=*/{},
                                                                      /*copy_in_point=*/std::nullopt, std::nullopt,
                                                                      /*session_id=*/{}, /*cache_group_id=*/{})));

    REQUIRE(tables[0].NumBlocks() == 3);
    CHECK_FALSE(tables[0].Blocks()[0]);
    REQUIRE(tables[0].Blocks()[2]);
    CHECK(tables[0].Blocks()[2]->Location() == reclaimed);
}

TEST_CASE("CacheCoordinatorAdmissionTest.EvictsProspectiveVictimCachedDuringCommit") {
    BlockPool pool(2, {1});
    const std::vector<CacheGroupSpec> specs = {{.attn_kind = AttnKind::kSlidingWindow,
                                                .sliding_window = 5,
                                                .cache_blocks_per_lcm_block = 1,
                                                .block_granularity = 4}};
    CacheCoordinator coordinator = MakeCoordinator(specs, /*prefix_granularity=*/4, pool, /*enable_l3_storage=*/false,
                                                   /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                                                   /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> hashes = ContentHashes({{1, 2, 3, 4}, {5, 6, 7, 8}});

    std::vector<BlockTable> tables(coordinator.NumGroups());
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/8));
    const CacheBlockLocation reclaimed = tables[0].Blocks()[0]->Location();

    std::vector<GroupDemand> demands = {{.table = &tables[0], .extent = DenseGrowth{4}}};
    const RequestProgress progress{
        .completed_pages =
            CompletedPages{
                .prefix_hashes = hashes,
                .first_new_prefix_page = 0,
                .boundary_kind = CacheBoundaryKind::kChunk,
            },
        .num_computed_tokens = 8,
    };
    REQUIRE(std::holds_alternative<AdmissionResult>(coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands,
                                                                      progress, /*copy_in_blocks=*/{},
                                                                      /*copy_in_point=*/std::nullopt, std::nullopt,
                                                                      /*session_id=*/{}, /*cache_group_id=*/{})));

    CHECK_FALSE(coordinator.GroupPrefixIndex(0).Contains(pool, Key(hashes[0], 0)));
    CHECK(coordinator.GroupPrefixIndex(0).Contains(pool, Key(hashes[1], 0)));
    REQUIRE(tables[0].Blocks()[2]);
    CHECK(tables[0].Blocks()[2]->Location() == reclaimed);
}

TEST_CASE("CacheCoordinatorAdmissionTest.RejectsProspectiveVictimWithAnExtraOwner") {
    BlockPool pool(2, {1});
    const std::vector<CacheGroupSpec> specs = {{.attn_kind = AttnKind::kSlidingWindow,
                                                .sliding_window = 5,
                                                .cache_blocks_per_lcm_block = 1,
                                                .block_granularity = 4}};
    CacheCoordinator coordinator = MakeCoordinator(specs, /*prefix_granularity=*/4, pool, /*enable_l3_storage=*/false,
                                                   /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                                                   /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> hashes = ContentHashes({{1, 2, 3, 4}, {5, 6, 7, 8}});

    std::vector<BlockTable> tables(coordinator.NumGroups());
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/8));
    CacheFullBlocksForTest(coordinator, tables, hashes);

    const std::array<CacheKey, 1> first_key{Key(hashes[0], /*group_id=*/0)};
    PrefixMatch extra_owner = coordinator.GroupPrefixIndex(0).AcquireMatched(
        pool, first_key, /*begin_block=*/0,
        coordinator.GroupMatcher(0).Probe(coordinator.GroupPrefixIndex(0), pool, first_key, /*begin_block=*/0,
                                          /*end_block=*/1, /*extra_hits=*/nullptr),
        NextTestAccessEpoch(), /*session=*/nullptr);
    REQUIRE(extra_owner.NumHitBlocks() == 1);

    std::vector<GroupDemand> demands = {{.table = &tables[0], .extent = DenseGrowth{4}}};
    const RequestProgress progress{.num_computed_tokens = 8};
    CHECK(std::holds_alternative<AdmissionShortfall>(coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands,
                                                                       progress, /*copy_in_blocks=*/{},
                                                                       /*copy_in_point=*/std::nullopt, std::nullopt,
                                                                       /*session_id=*/{}, /*cache_group_id=*/{})));
    CHECK(tables[0].NumBlocks() == 2);
    CHECK(tables[0].Blocks()[0]);
}

TEST_CASE("CoordinatorMatchTest.SwaMissForcesZeroCommon") {
    // full caches 2 pages, swa caches nothing -> common = min(2, 0) = 0.
    BlockPool pool(16, {1, 1});
    std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 10,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 4}};
    CacheCoordinator coord =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    std::vector<std::string> ch = ContentHashes({{0, 0, 0, 0}, {1, 1, 1, 1}});
    CacheForGroup(coord, pool, ch[0], 0);
    CacheForGroup(coord, pool, ch[1], 0);

    CoordinatorMatch m = MatchPrefixForTest(coord, ch).device;
    CHECK(m.num_common_tokens == 0);
    CHECK(m.per_group[0].blocks.empty());
    CHECK(m.per_group[1].blocks.empty());
}

TEST_CASE("CoordinatorAllocTest.ColdStartAllocatesAlignedPages") {
    BlockPool pool(32, {1, 1});
    std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 10,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 4}};
    CacheCoordinator coord =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    std::vector<std::string> ch = ContentHashes({{0, 0, 0, 0}, {1, 1, 1, 1}});
    PrefixProbe prefix = coord.Prober().ProbePrefix(ch);
    CHECK(prefix.device.num_common_tokens == 0);

    std::vector<BlockTable> tables(2);
    const bool admitted =
        AdmitForTest(coord, tables, std::move(prefix), GroupDemand{.extent = DenseGrowth{8}}).has_value();
    REQUIRE(admitted);
    // 8 tokens / page 4 = 2 pages in EACH group; tables aligned.
    CHECK(tables[0].NumBlocks() == 2);
    CHECK(tables[1].NumBlocks() == 2);
}

TEST_CASE("CoordinatorAllocTest.ClaimsCommonPrefixThenAllocatesRemainder") {
    BlockPool pool(64, {1, 1});
    std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 4,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 4}};
    CacheCoordinator coord =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    // swa window 4 -> pages_needed 1, so a single cached front page is a hit.
    std::vector<std::string> ch = ContentHashes({{0, 0, 0, 0}, {1, 1, 1, 1}});
    CacheForGroup(coord, pool, ch[0], 0);
    CacheForGroup(coord, pool, ch[0], 1);

    PrefixProbe prefix = coord.Prober().ProbePrefix(ch);
    REQUIRE(prefix.device.num_common_tokens == 4);

    std::vector<BlockTable> tables(2);
    // 8 tokens total, 1 page (4 tokens) common -> 4 uncached tokens -> +1 page each.
    const bool admitted =
        AdmitForTest(coord, tables, std::move(prefix), GroupDemand{.extent = DenseGrowth{4}}).has_value();
    REQUIRE(admitted);
    CHECK(tables[0].NumBlocks() == 2);  // 1 claimed + 1 allocated
    CHECK(tables[1].NumBlocks() == 2);
}

TEST_CASE("CoordinatorAllocTest.CrossGroupShortfallAllocatesNothing") {
    BlockPool pool(5, {1, 1});
    std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 10,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 4}};
    CacheCoordinator coord =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    std::vector<std::string> ch = ContentHashes({{0, 0, 0, 0}, {1, 1, 1, 1}, {2, 2, 2, 2}});
    PrefixProbe prefix = coord.Prober().ProbePrefix(ch);
    REQUIRE(prefix.device.num_common_tokens == 0);

    std::vector<BlockTable> tables(2);
    std::int32_t free_before = pool.NumEmptyLcmBlocks();
    // 12 tokens -> 3 pages per group = 6 needed, only 5 free -> fail, nothing taken.
    const bool admitted =
        AdmitForTest(coord, tables, std::move(prefix), GroupDemand{.extent = DenseGrowth{12}}).has_value();
    CHECK_FALSE(admitted);
    CHECK(tables[0].NumBlocks() == 0);
    CHECK(tables[1].NumBlocks() == 0);
    CHECK(pool.NumEmptyLcmBlocks() == free_before);  // untouched, not rolled back
}

TEST_CASE("CoordinatorStepTest.AcquireKeepsGroupsAligned") {
    BlockPool pool(32, {1, 1});
    std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 10,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 4}};
    CacheCoordinator coord =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(2);
    REQUIRE(AdmitForTest(coord, tables, 4));  // 1 page each
    CHECK(tables[0].NumBlocks() == 1);
    CHECK(tables[1].NumBlocks() == 1);
    REQUIRE(AdmitForTest(coord, tables, 4));  // 1 more each
    CHECK(tables[0].NumBlocks() == 2);
    CHECK(tables[1].NumBlocks() == 2);
}

TEST_CASE("CoordinatorStepTest.AcquireShortfallAllocatesNothing") {
    BlockPool pool(3, {1, 1});
    std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 10,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 4}};
    CacheCoordinator coord =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(2);
    std::int32_t free_before = pool.NumEmptyLcmBlocks();
    // 2 pages per group (8 tokens) = 4 blocks, only 3 free -> fail, nothing taken.
    CHECK_FALSE(AdmitForTest(coord, tables, 8));
    CHECK(tables[0].NumBlocks() == 0);
    CHECK(tables[1].NumBlocks() == 0);
    CHECK(pool.NumEmptyLcmBlocks() == free_before);
}

TEST_CASE("CoordinatorStepTest.CacheFullBlocksThenMatchHits") {
    BlockPool pool(32, {1, 1});
    std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 4,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 4}};
    CacheCoordinator coord =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    std::vector<std::string> ch = ContentHashes({{0, 0, 0, 0}});
    std::vector<BlockTable> tables(2);
    REQUIRE(AdmitForTest(coord, tables, 4));  // 1 page each
    CacheFullBlocksForTest(coord, tables, ch);

    CoordinatorMatch m = MatchPrefixForTest(coord, ch).device;
    CHECK(m.num_common_tokens == 4);
}

TEST_CASE("CoordinatorStepTest.FreeReturnsAllGroups") {
    BlockPool pool(32, {1, 1});
    std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 10,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 4}};
    CacheCoordinator coord =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(2);
    REQUIRE(AdmitForTest(coord, tables, 8));  // 2 pages each = 4 blocks
    std::int32_t free_mid = pool.NumEmptyLcmBlocks();
    coord.Free(tables);
    CHECK(tables[0].NumBlocks() == 0);
    CHECK(tables[1].NumBlocks() == 0);
    CHECK(pool.NumEmptyLcmBlocks() == free_mid + 4);
}

TEST_CASE("CoordinatorStepTest.EndToEndTwoRequestsSharePrefix") {
    BlockPool pool(64, {1, 1});
    std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 4,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 4}};
    CacheCoordinator coord =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    std::vector<std::string> ch = ContentHashes({{0, 0, 0, 0}, {1, 1, 1, 1}});

    // Request A: cold, allocate 2 pages each, cache both, free.
    {
        PrefixProbe prefix = coord.Prober().ProbePrefix(ch);
        CHECK(prefix.device.num_common_tokens == 0);
        std::vector<BlockTable> a(2);
        const bool admitted =
            AdmitForTest(coord, a, std::move(prefix), GroupDemand{.extent = DenseGrowth{8}}).has_value();
        REQUIRE(admitted);
        CacheFullBlocksForTest(coord, a, ch);
        coord.Free(a);
    }
    // Request B: shares the prefix -> common 2 pages in both groups.
    {
        PrefixProbe prefix = coord.Prober().ProbePrefix(ch);
        CHECK(prefix.device.num_common_tokens == 8);
        std::vector<BlockTable> b(2);
        const bool admitted = AdmitForTest(coord, b, std::move(prefix), GroupDemand{}).has_value();
        REQUIRE(admitted);
        CHECK(b[0].NumBlocks() == 2);
        CHECK(b[1].NumBlocks() == 2);
        coord.Free(b);
    }
}

TEST_CASE("CoordinatorStepTest.CacheFullBlocksAtSlotOffsetExtendsPrefix") {
    BlockPool pool(64, {1, 1});
    std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 4,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 4}};
    CacheCoordinator coord =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    std::vector<std::string> ch =
        ContentHashes({{0, 0, 0, 0}, {1, 1, 1, 1}, {2, 2, 2, 2}, {3, 3, 3, 3}, {4, 4, 4, 4}, {5, 5, 5, 5}});
    std::vector<BlockTable> tables(2);
    REQUIRE(AdmitForTest(coord, tables, 24));                       // 6 pages each
    CacheFullBlocksForTest(coord, tables, std::span(ch).first(4));  // prefill path: slots 0..3
    CacheFullBlocksForTest(coord, tables, std::span(ch).subspan(4), /*first_prefix_page=*/4);

    CoordinatorMatch m = MatchPrefixForTest(coord, ch).device;
    CHECK(m.num_common_tokens == 24);
    REQUIRE(m.per_group.size() == 2u);
    REQUIRE(m.per_group[0].blocks.size() == 6u);
    for (std::size_t s = 0; s < 6; ++s) {
        {
            INFO("slot " << s);
            CHECK(m.per_group[0].blocks[s] == tables[0].Blocks()[s]);
        }
    }
    // swa window 4 -> pages_needed 1: tail run maps to the offset-registered slot-5 block.
    REQUIRE(m.per_group[1].blocks.size() == 6u);
    CHECK(m.per_group[1].blocks[5] == tables[1].Blocks()[5]);
}

TEST_CASE("CoordinatorStepTest.CacheFullBlocksAtOffsetSkipsSwaHoles") {
    BlockPool pool(64, {1, 1});
    std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 4,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 4}};
    CacheCoordinator coord =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    std::vector<std::string> ch =
        ContentHashes({{0, 0, 0, 0}, {1, 1, 1, 1}, {2, 2, 2, 2}, {3, 3, 3, 3}, {4, 4, 4, 4}, {5, 5, 5, 5}});
    std::vector<BlockTable> tables(2);
    REQUIRE(AdmitForTest(coord, tables, 24));  // 6 pages each
    // num_computed=20 -> swa skipped = 20-4+1 = 17 -> 17/4 = 4 pages punched:
    // swa slots 0..3 are null holes.
    coord.ReclaimExpired(tables, /*num_computed_tokens=*/20);
    REQUIRE_FALSE(tables[1].Blocks()[3]);
    REQUIRE(tables[1].Blocks()[4]);

    CacheFullBlocksForTest(coord, tables, std::span(ch).subspan(2), /*first_prefix_page=*/2);
    for (std::size_t s = 2; s < 6; ++s) {
        {
            INFO("full slot " << s);
            CHECK(coord.GroupPrefixIndex(0).Contains(pool, Key(ch[s], 0)));
        }
    }
    CHECK_FALSE(coord.GroupPrefixIndex(1).Contains(pool, Key(ch[2], 1)));
    CHECK_FALSE(coord.GroupPrefixIndex(1).Contains(pool, Key(ch[3], 1)));
    CHECK(coord.GroupPrefixIndex(1).Contains(pool, Key(ch[4], 1)));
    CHECK(coord.GroupPrefixIndex(1).Contains(pool, Key(ch[5], 1)));
}

TEST_CASE("CoordinatorStepTest.CacheFullBlocksRejectsOutOfRangeFirstSlot") {
    BlockPool pool(32, {1, 1});
    std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 4,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 4}};
    CacheCoordinator coord =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    std::vector<std::string> ch = ContentHashes({{7, 7, 7, 7}});
    std::vector<BlockTable> tables(2);
    REQUIRE(AdmitForTest(coord, tables, 8));  // 2 pages each
    CHECK_THROWS_AS(CacheFullBlocksForTest(coord, tables, ch, /*first_prefix_page=*/2), std::runtime_error);
    CHECK_THROWS_AS(CacheFullBlocksForTest(coord, tables, ch, /*first_prefix_page=*/-1), std::runtime_error);
}

TEST_CASE("CoordinatorMatchTest.SwaRunCutByFullBoundDropsToNoValidMatch") {
    // full covers 4; swa's tail run {2,3,4} bounded to 4 leaves run {2,3} <
    // pages_needed 3 with holes at 0,1 -> no valid swa match, common = 0.
    BlockPool pool(64, {1, 1});
    std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 10,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 4}};
    CacheCoordinator coord =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    std::vector<std::string> ch = ContentHashes({{0, 0, 0, 0}, {1, 1, 1, 1}, {2, 2, 2, 2}, {3, 3, 3, 3}, {4, 4, 4, 4}});
    CacheForGroup(coord, pool, ch[0], 0);
    CacheForGroup(coord, pool, ch[1], 0);
    CacheForGroup(coord, pool, ch[2], 0);
    CacheForGroup(coord, pool, ch[3], 0);
    CacheForGroup(coord, pool, ch[2], 1);
    CacheForGroup(coord, pool, ch[3], 1);
    CacheForGroup(coord, pool, ch[4], 1);

    CoordinatorMatch m = MatchPrefixForTest(coord, ch).device;
    CHECK(m.num_common_tokens == 0);
    REQUIRE(m.per_group.size() == 2u);
    CHECK(m.per_group[0].blocks.empty());
    CHECK(m.per_group[1].blocks.empty());
    ExpectSwaWindowIntact(m.per_group[1], /*window=*/10, /*block_granularity=*/4);
}

TEST_CASE("CoordinatorMatchTest.FullShorterThanSwaBoundsSwaWithRunIntact") {
    // full covers 4; swa caches 1..4. Bounded to 4 the run {1,2,3} still reaches
    // pages_needed 3, so common stays 4 -- hole only OUTSIDE the last window.
    BlockPool pool(64, {1, 1});
    std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 10,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 4}};
    CacheCoordinator coord =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    std::vector<std::string> ch = ContentHashes({{0, 0, 0, 0}, {1, 1, 1, 1}, {2, 2, 2, 2}, {3, 3, 3, 3}, {4, 4, 4, 4}});
    CacheForGroup(coord, pool, ch[0], 0);
    CacheForGroup(coord, pool, ch[1], 0);
    CacheForGroup(coord, pool, ch[2], 0);
    CacheForGroup(coord, pool, ch[3], 0);
    CacheForGroup(coord, pool, ch[1], 1);
    CacheForGroup(coord, pool, ch[2], 1);
    CacheForGroup(coord, pool, ch[3], 1);
    CacheForGroup(coord, pool, ch[4], 1);

    CoordinatorMatch m = MatchPrefixForTest(coord, ch).device;
    CHECK(m.num_common_tokens == 16);
    REQUIRE(m.per_group.size() == 2u);
    CHECK(m.per_group[0].blocks.size() == 4u);
    CHECK(m.per_group[0].NumHitBlocks() == 4);
    REQUIRE(m.per_group[1].blocks.size() == 4u);
    CHECK_FALSE(m.per_group[1].blocks[0]);
    CHECK(m.per_group[1].blocks[1]);
    CHECK(m.per_group[1].blocks[2]);
    CHECK(m.per_group[1].blocks[3]);
    CHECK(m.per_group[1].NumHitBlocks() == 3);
    ExpectSwaWindowIntact(m.per_group[1], /*window=*/10, /*block_granularity=*/4);
}

TEST_CASE("CoordinatorMatchTest.SwaShorterThanFullTruncatesFull") {
    // swa's best valid match is 4 blocks [null, b1, b2, b3]; full truncates 5 -> 4.
    BlockPool pool(64, {1, 1});
    std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 10,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 4}};
    CacheCoordinator coord =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    std::vector<std::string> ch = ContentHashes({{0, 0, 0, 0}, {1, 1, 1, 1}, {2, 2, 2, 2}, {3, 3, 3, 3}, {4, 4, 4, 4}});
    for (const std::string& h : ch) CacheForGroup(coord, pool, h, 0);
    CacheForGroup(coord, pool, ch[1], 1);
    CacheForGroup(coord, pool, ch[2], 1);
    CacheForGroup(coord, pool, ch[3], 1);

    CoordinatorMatch m = MatchPrefixForTest(coord, ch).device;
    CHECK(m.num_common_tokens == 16);
    REQUIRE(m.per_group.size() == 2u);
    CHECK(m.per_group[0].blocks.size() == 4u);
    CHECK(m.per_group[0].NumHitBlocks() == 4);
    REQUIRE(m.per_group[1].blocks.size() == 4u);
    CHECK_FALSE(m.per_group[1].blocks[0]);
    CHECK(m.per_group[1].NumHitBlocks() == 3);
    ExpectSwaWindowIntact(m.per_group[1], /*window=*/10, /*block_granularity=*/4);
}

TEST_CASE("CoordinatorMatchTest.TwoSwaGroupsSharedBoundaryMatches") {
    // pages_needed 3. full: 5; both SWA groups cache {1,2,3}, so each accepts
    // the SAME boundary 4 in the single sweep -- no cascade, full truncates 5 -> 4.
    BlockPool pool(64, {1, 1, 1});
    std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 10,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 4},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 10,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 4},
    };
    CacheCoordinator coord =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    std::vector<std::string> ch = ContentHashes({{0, 0, 0, 0}, {1, 1, 1, 1}, {2, 2, 2, 2}, {3, 3, 3, 3}, {4, 4, 4, 4}});
    for (const std::string& h : ch) CacheForGroup(coord, pool, h, 0);
    for (std::uint32_t g : {1u, 2u}) {
        CacheForGroup(coord, pool, ch[1], g);
        CacheForGroup(coord, pool, ch[2], g);
        CacheForGroup(coord, pool, ch[3], g);
    }

    CoordinatorMatch m = MatchPrefixForTest(coord, ch).device;
    CHECK(m.num_common_tokens == 16);
    REQUIRE(m.per_group.size() == 3u);
    CHECK(m.per_group[0].blocks.size() == 4u);
    CHECK(m.per_group[0].NumHitBlocks() == 4);
    for (std::size_t i = 1; i < 3; ++i) {
        {
            INFO("group " << i);
            REQUIRE(m.per_group[i].blocks.size() == 4u);
        }
        {
            INFO("group " << i);
            CHECK_FALSE(m.per_group[i].blocks[0]);
        }
        {
            INFO("group " << i);
            CHECK(m.per_group[i].NumHitBlocks() == 3);
        }
        ExpectSwaWindowIntact(m.per_group[i], /*window=*/10, /*block_granularity=*/4);
    }
}

TEST_CASE("CoordinatorMatchTest.TwoSwaGroupsCascadingShrinkConverges") {
    // swaA first accepts boundary 5 (run {2,3,4}), then swaB shrinks the bound to 4 (run {1,2,3})
    // UNDER swaA's match; re-matching swaA at 4 fails its window ({1} missing) and cascades both
    // groups down to boundary 1 -- the greatest boundary ALL groups support (block 0 shared).
    BlockPool pool(64, {1, 1, 1});
    std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 10,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 4},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 10,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 4},
    };
    CacheCoordinator coord =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    std::vector<std::string> ch =
        ContentHashes({{0, 0, 0, 0}, {1, 1, 1, 1}, {2, 2, 2, 2}, {3, 3, 3, 3}, {4, 4, 4, 4}, {5, 5, 5, 5}});
    for (const std::string& h : ch) CacheForGroup(coord, pool, h, 0);
    CacheForGroup(coord, pool, ch[0], 1);
    CacheForGroup(coord, pool, ch[2], 1);
    CacheForGroup(coord, pool, ch[3], 1);
    CacheForGroup(coord, pool, ch[4], 1);
    CacheForGroup(coord, pool, ch[0], 2);
    CacheForGroup(coord, pool, ch[1], 2);
    CacheForGroup(coord, pool, ch[2], 2);
    CacheForGroup(coord, pool, ch[3], 2);

    CoordinatorMatch m = MatchPrefixForTest(coord, ch).device;
    CHECK(m.num_common_tokens == 4);
    REQUIRE(m.per_group.size() == 3u);
    for (std::size_t i = 0; i < 3; ++i) {
        {
            INFO("group " << i);
            REQUIRE(m.per_group[i].blocks.size() == 1u);
        }
        {
            INFO("group " << i);
            CHECK(m.per_group[i].blocks[0]);
        }
        {
            INFO("group " << i);
            CHECK(m.per_group[i].NumHitBlocks() == 1);
        }
    }
}

TEST_CASE("CoordinatorMatchTest.SwaGroupOrderDoesNotChangeConvergedCommon") {
    // The cascade fixture above with the two window groups swapped: convergence must land on the
    // same greatest common boundary regardless of sweep order among non-closed groups.
    BlockPool pool(64, {1, 1, 1});
    std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 10,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 4},  // = swaB above
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 10,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 4},  // = swaA above
    };
    CacheCoordinator coord =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    std::vector<std::string> ch =
        ContentHashes({{0, 0, 0, 0}, {1, 1, 1, 1}, {2, 2, 2, 2}, {3, 3, 3, 3}, {4, 4, 4, 4}, {5, 5, 5, 5}});
    for (const std::string& h : ch) CacheForGroup(coord, pool, h, 1);
    CacheForGroup(coord, pool, ch[0], 0);
    CacheForGroup(coord, pool, ch[1], 0);
    CacheForGroup(coord, pool, ch[2], 0);
    CacheForGroup(coord, pool, ch[3], 0);
    CacheForGroup(coord, pool, ch[0], 2);
    CacheForGroup(coord, pool, ch[2], 2);
    CacheForGroup(coord, pool, ch[3], 2);
    CacheForGroup(coord, pool, ch[4], 2);

    CoordinatorMatch m = MatchPrefixForTest(coord, ch).device;
    CHECK(m.num_common_tokens == 4);
}

TEST_CASE("CoordinatorMatchTest.MultiWindowThreeGroupsSharedBoundary") {
    // Mixed window sizes on one pool (the W=128 / W=4 / full shape, scaled to P=2: W=6 needs a
    // 3-page tail, W=2 needs 1): all three groups support boundary 5 and the pool stays unified.
    BlockPool pool(64, {1, 1, 1});
    std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 6,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 2},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 2,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 2},
    };
    CacheCoordinator coord =
        MakeCoordinator(specs, 2, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    std::vector<std::string> ch = ContentHashes({{0, 0}, {1, 1}, {2, 2}, {3, 3}, {4, 4}});
    for (const std::string& h : ch) CacheForGroup(coord, pool, h, 0);
    CacheForGroup(coord, pool, ch[2], 1);
    CacheForGroup(coord, pool, ch[3], 1);
    CacheForGroup(coord, pool, ch[4], 1);
    CacheForGroup(coord, pool, ch[4], 2);

    CoordinatorMatch m = MatchPrefixForTest(coord, ch).device;
    CHECK(m.num_common_tokens == 10);
    REQUIRE(m.per_group.size() == 3u);
    CHECK(m.per_group[0].NumHitBlocks() == 5);
    CHECK(m.per_group[1].blocks.size() == 5u);
    CHECK(m.per_group[1].NumHitBlocks() == 3);  // holes at 0,1
    CHECK(m.per_group[2].blocks.size() == 5u);
    CHECK(m.per_group[2].NumHitBlocks() == 1);  // holes at 0..3
    ExpectSwaWindowIntact(m.per_group[1], /*window=*/6, /*block_granularity=*/2);
    ExpectSwaWindowIntact(m.per_group[2], /*window=*/2, /*block_granularity=*/2);
}

TEST_CASE("CoordinatorMatchTest.MultiWindowCascadeToZero") {
    // W=2's only cached page (3) forces boundary 4, where W=6 cannot cover {1,2,3} -> its
    // re-match collapses to 0 and drags the small window with it: no boundary works, common = 0.
    BlockPool pool(64, {1, 1, 1});
    std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 6,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 2},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 2,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 2},
    };
    CacheCoordinator coord =
        MakeCoordinator(specs, 2, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    std::vector<std::string> ch = ContentHashes({{0, 0}, {1, 1}, {2, 2}, {3, 3}, {4, 4}});
    for (const std::string& h : ch) CacheForGroup(coord, pool, h, 0);
    CacheForGroup(coord, pool, ch[2], 1);
    CacheForGroup(coord, pool, ch[3], 1);
    CacheForGroup(coord, pool, ch[4], 1);
    CacheForGroup(coord, pool, ch[3], 2);

    CoordinatorMatch m = MatchPrefixForTest(coord, ch).device;
    CHECK(m.num_common_tokens == 0);
    for (const PrefixMatch& g : m.per_group) {
        CHECK(g.blocks.empty());
    }
}

TEST_CASE("CoordinatorMatchTest.DeepCascadeRequiresSecondConvergeSweep") {
    // Forces the converge loop through a SECOND productive sweep: swaA re-matches to boundary 3,
    // then swaB's re-match lands at 2 UNDER swaA's already re-matched boundary, so swaA must
    // re-match again. Hand-computed greatest common boundary: 2 pages (A@3 valid but B@3 lacks
    // block 2; at 2 both windows clamp to begin over {0,1}).
    BlockPool pool(64, {1, 1, 1});
    std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 10,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 4},  // swaA, needed = 3
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 10,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 4},  // swaB, needed = 3
    };
    CacheCoordinator coord =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    std::vector<std::string> ch = ContentHashes({{0, 0, 0, 0},
                                                 {1, 1, 1, 1},
                                                 {2, 2, 2, 2},
                                                 {3, 3, 3, 3},
                                                 {4, 4, 4, 4},
                                                 {5, 5, 5, 5},
                                                 {6, 6, 6, 6},
                                                 {7, 7, 7, 7}});
    for (const std::string& h : ch) CacheForGroup(coord, pool, h, 0);
    for (int j : {0, 1, 2, 4, 5, 6}) CacheForGroup(coord, pool, ch[static_cast<std::size_t>(j)], 1);  // swaA
    for (int j : {0, 1, 3, 4, 5}) CacheForGroup(coord, pool, ch[static_cast<std::size_t>(j)], 2);     // swaB

    // Sweep: A {4,5,6} -> 7; B {3,4,5} -> 6. Converge pass 1: A@6 -> run {0,1,2} -> 3;
    // B@3 -> bottoming run {0,1} -> 2. Pass 2: A@2 -> bottoming {0,1} -> 2. Stable.
    CoordinatorMatch m = MatchPrefixForTest(coord, ch).device;
    CHECK(m.num_common_tokens == 8);
    REQUIRE(m.per_group.size() == 3u);
    for (std::size_t i = 0; i < 3; ++i) {
        {
            INFO("group " << i);
            REQUIRE(m.per_group[i].blocks.size() == 2u);
        }
        {
            INFO("group " << i);
            CHECK(m.per_group[i].NumHitBlocks() == 2);
        }
    }
}

TEST_CASE("CoordinatorMatchTest.MultiWindowSlideCreditSumsPerWindow") {
    // Retention is per-window: at 10 computed tokens W=6 has slid past 2 pages, W=2 past 4,
    // full past none -- the gate credit is their sum over the shared pool.
    BlockPool pool(64, {1, 1, 1});
    std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 6,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 2},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 2,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 2},
    };
    CacheCoordinator coord =
        MakeCoordinator(specs, 2, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(coord.NumGroups());
    REQUIRE(AdmitForTest(coord, tables, /*num_tokens=*/10));

    std::int32_t credit = 0;
    for (std::int32_t i = 0; i < coord.NumGroups(); ++i) {
        credit += coord.GroupBlocksReclaimableAt(i, tables[static_cast<std::size_t>(i)],
                                                 /*num_computed_tokens=*/10,
                                                 /*count_uncached=*/true);
    }
    CHECK(credit == 6);  // 0 (full) + 2 (W=6) + 4 (W=2)

    const std::int32_t free_before = pool.NumEmptyLcmBlocks();
    coord.ReclaimExpired(tables, /*num_computed_tokens=*/10);
    {
        INFO("reclaim must deliver exactly the credited pages");
        CHECK(pool.NumEmptyLcmBlocks() == free_before + 6);
    }
    coord.Free(tables);
}

TEST_CASE("CoordinatorMatchTest.AllFullGroupsMinTruncationUnchanged") {
    BlockPool pool(32, {1, 1});
    std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4}};
    CacheCoordinator coord =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    std::vector<std::string> ch = ContentHashes({{0, 0, 0, 0}, {1, 1, 1, 1}, {2, 2, 2, 2}});
    for (const std::string& h : ch) CacheForGroup(coord, pool, h, 0);
    CacheForGroup(coord, pool, ch[0], 1);
    CacheForGroup(coord, pool, ch[1], 1);

    CoordinatorMatch m = MatchPrefixForTest(coord, ch).device;
    CHECK(m.num_common_tokens == 8);
    REQUIRE(m.per_group.size() == 2u);
    CHECK(m.per_group[0].blocks.size() == 2u);
    CHECK(m.per_group[0].NumHitBlocks() == 2);
    CHECK(m.per_group[1].blocks.size() == 2u);
    CHECK(m.per_group[1].NumHitBlocks() == 2);
}

TEST_CASE("CoordinatorMatchTest.SingleFullGroupUnchanged") {
    BlockPool pool(16, {1});
    std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4}};
    CacheCoordinator coord =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    std::vector<std::string> ch = ContentHashes({{0, 0, 0, 0}, {1, 1, 1, 1}, {2, 2, 2, 2}});
    CacheForGroup(coord, pool, ch[0], 0);
    CacheForGroup(coord, pool, ch[1], 0);

    CoordinatorMatch m = MatchPrefixForTest(coord, ch).device;
    CHECK(m.num_common_tokens == 8);
    REQUIRE(m.per_group.size() == 1u);
    CHECK(m.per_group[0].blocks.size() == 2u);
    CHECK(m.per_group[0].NumHitBlocks() == 2);
}

TEST_CASE("CoordinatorMatchTest.SwaOnlyConfigKeepsTailRunWithLeadingHoles") {
    // No full bound: tail run {2,3,4} covers the window; leading holes null-pad to page 0.
    BlockPool pool(32, {1});
    std::vector<CacheGroupSpec> specs = {{.attn_kind = AttnKind::kSlidingWindow,
                                          .sliding_window = 10,
                                          .cache_blocks_per_lcm_block = 1,
                                          .block_granularity = 4}};
    CacheCoordinator coord =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    std::vector<std::string> ch = ContentHashes({{0, 0, 0, 0}, {1, 1, 1, 1}, {2, 2, 2, 2}, {3, 3, 3, 3}, {4, 4, 4, 4}});
    CacheForGroup(coord, pool, ch[2], 0);
    CacheForGroup(coord, pool, ch[3], 0);
    CacheForGroup(coord, pool, ch[4], 0);

    CoordinatorMatch m = MatchPrefixForTest(coord, ch).device;
    CHECK(m.num_common_tokens == 20);
    REQUIRE(m.per_group.size() == 1u);
    REQUIRE(m.per_group[0].blocks.size() == 5u);
    CHECK_FALSE(m.per_group[0].blocks[0]);
    CHECK_FALSE(m.per_group[0].blocks[1]);
    CHECK(m.per_group[0].NumHitBlocks() == 3);
    ExpectSwaWindowIntact(m.per_group[0], /*window=*/10, /*block_granularity=*/4);
}

TEST_CASE("CoordinatorAllocTest.RejectedAdmissionLeavesCachedPrefixUnclaimed") {
    BlockPool pool(5, {1, 1});
    std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 4,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 4}};
    CacheCoordinator coord =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    std::vector<std::string> ch = ContentHashes({{0, 0, 0, 0}, {1, 1, 1, 1}, {2, 2, 2, 2}});
    CacheForGroup(coord, pool, ch[0], 0);
    CacheForGroup(coord, pool, ch[0], 1);
    std::int32_t free_before = pool.NumEmptyLcmBlocks();

    PrefixProbe prefix = coord.Prober().ProbePrefix(ch);
    REQUIRE(prefix.device.num_common_tokens == 4);

    std::vector<BlockTable> tables(2);
    // Uncached 8 tokens -> 2 pages/group = 4 needed; 5 parents - 2 cached parents = 3 free -> fail.
    const bool admitted =
        AdmitForTest(coord, tables, std::move(prefix), GroupDemand{.extent = DenseGrowth{8}}).has_value();
    CHECK_FALSE(admitted);
    CHECK(tables[0].NumBlocks() == 0);
    CHECK(tables[1].NumBlocks() == 0);
    CHECK(pool.NumEmptyLcmBlocks() == free_before);
}

TEST_CASE("CacheCoordinatorReclaimExpired.OnlySlidingWindowGroupEvicts") {
    BlockPool pool(/*num_lcm_blocks=*/32, {1, 1});
    std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = 4,
                       .cache_blocks_per_lcm_block = 1,
                       .block_granularity = 2},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(coordinator.NumGroups());
    // 6 tokens -> 3 pages per group.
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/6));
    REQUIRE(tables[0].NumBlocks() == 3);
    REQUIRE(tables[1].NumBlocks() == 3);

    const std::vector<std::int32_t> full_snapshot = BlockTableLcmBlockIds(tables[0]);

    // num_computed_tokens=5 -> swa skipped=5-4+1=2 -> skipped_blocks=2/2=1 -> page 0 evicted.
    coordinator.ReclaimExpired(tables, /*num_computed_tokens=*/5);

    REQUIRE(tables[0].NumBlocks() == 3);
    const auto full_after = tables[0].Blocks();
    for (std::int32_t i = 0; i < tables[0].NumBlocks(); ++i) {
        {
            INFO("full group got a null hole at " << i);
            REQUIRE(full_after[i]);
        }
        {
            INFO("full group block " << i << " changed");
            CHECK(full_after[i]->Location().lcm_block_id == full_snapshot[i]);
        }
    }

    REQUIRE(tables[1].NumBlocks() == 3);
    CHECK_FALSE(tables[1].Blocks()[0]);
    CHECK(tables[1].Blocks()[1]);
    CHECK(tables[1].Blocks()[2]);
}

TEST_CASE("CoordinatorMatchTest.ThreeGroupsCommonIsMinCoverageAcrossAll") {
    BlockPool pool(64, {1, 1, 1});
    std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 40,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 4},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 40,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 4},
    };
    CacheCoordinator coord =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    std::vector<std::string> ch = ContentHashes({{0, 0, 0, 0}, {1, 1, 1, 1}, {2, 2, 2, 2}, {3, 3, 3, 3}});
    // Shortest window group first in index order: group 2's deeper match trims to
    // group 1's bound inside the sweep (the reverse order would be a cascade).
    for (const std::string& h : ch) CacheForGroup(coord, pool, h, 0);
    CacheForGroup(coord, pool, ch[0], 1);
    CacheForGroup(coord, pool, ch[1], 1);
    CacheForGroup(coord, pool, ch[0], 2);
    CacheForGroup(coord, pool, ch[1], 2);
    CacheForGroup(coord, pool, ch[2], 2);

    CoordinatorMatch m = MatchPrefixForTest(coord, ch).device;
    {
        INFO("common = min(4, 2, 3) pages, in tokens (P=4)");
        CHECK(m.num_common_tokens == 8);
    }
    REQUIRE(m.per_group.size() == 3u);
    CHECK(m.per_group[0].blocks.size() == 2u);
    CHECK(m.per_group[1].blocks.size() == 2u);
    CHECK(m.per_group[2].blocks.size() == 2u);
    CHECK(m.per_group[0].NumHitBlocks() == 2);
    CHECK(m.per_group[1].NumHitBlocks() == 2);
    CHECK(m.per_group[2].NumHitBlocks() == 2);
}

TEST_CASE("CoordinatorMatchTest.ThreeGroupsOneAllMissForcesZeroCommon") {
    BlockPool pool(64, {1, 1, 1});
    std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 40,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 4},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 40,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 4},
    };
    CacheCoordinator coord =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    std::vector<std::string> ch = ContentHashes({{0, 0, 0, 0}, {1, 1, 1, 1}});
    // Groups 0 and 2 fully cache both pages; group 1 caches nothing. The all-miss
    // group zeroes the bound before group 2 matches (the reverse would be a cascade).
    for (const std::string& h : ch) CacheForGroup(coord, pool, h, 0);
    for (const std::string& h : ch) CacheForGroup(coord, pool, h, 2);

    CoordinatorMatch m = MatchPrefixForTest(coord, ch).device;
    {
        INFO("one group all-miss -> common 0");
        CHECK(m.num_common_tokens == 0);
    }
}

TEST_CASE("CacheCoordinatorStoreCandidates.CollectsKeysWithoutPinningDeviceBlocks") {
    BlockPool pool(/*num_lcm_blocks=*/16, {1, 1});
    std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = 4,
                       .cache_blocks_per_lcm_block = 1,
                       .block_granularity = 2},
    };
    BlockPool host_pool(4, {1, 1});
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/true,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(coordinator.NumGroups());
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/4));
    std::vector<std::string> hashes = ContentHashes({{1, 2}, {3, 4}});
    const std::int32_t free_before = pool.NumEmptyLcmBlocks();

    CacheFullBlocksForTest(coordinator, tables, hashes, /*first_prefix_page=*/0);
    std::vector<HostCache::StoreCandidate> pending = coordinator.Host().TakePendingStores();

    REQUIRE(pending.size() == 2u);  // sliding-window group only; full-attention deferred
    CHECK(pool.NumEmptyLcmBlocks() == free_before);
    for (const BlockTable& table : tables) {
        for (const CacheBlockRef& block_ref : table.Blocks()) {
            {
                INFO("only the request table and Device cache own the block");
                CHECK(block_ref.use_count() == 2);
            }
        }
    }
    // Typed keys keep the group distinct without changing the content hash.
    std::unordered_set<CacheKey, CacheKeyHash> keys;
    for (const auto& c : pending) keys.insert(c.key);
    CHECK(keys.size() == 2u);
    for (std::size_t i = 0; i < pending.size(); ++i) {
        {
            INFO("candidate " << i);
            CHECK(pending[i].key == Key(hashes[i], /*group_id=*/1));
        }
    }

    // Re-registering the same hashes yields nothing new (IsCached skip).
    CacheFullBlocksForTest(coordinator, tables, hashes, 0);
    CHECK(coordinator.Host().TakePendingStores().empty());

    coordinator.Free(tables);
    CHECK(pool.NumEmptyLcmBlocks() == 12);  // four Manager-owned cache entries remain resident
}

TEST_CASE("CacheCoordinatorStoreCandidates.DisabledByDefaultCollectsNothing") {
    BlockPool pool(16, {1, 1});
    std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = 4,
                       .cache_blocks_per_lcm_block = 1,
                       .block_granularity = 2},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(coordinator.NumGroups());
    REQUIRE(AdmitForTest(coordinator, tables, 4));
    std::vector<std::string> hashes = ContentHashes({{1, 2}, {3, 4}});
    CacheFullBlocksForTest(coordinator, tables, hashes, 0);
    CHECK(coordinator.Host().TakePendingStores().empty());
    coordinator.Free(tables);
}

// Caller-side slide credit (the scheduler's batch gates run this exact per-group loop).
std::int32_t SlideCredit(const CacheCoordinator& coord, std::span<const BlockTable> tables,
                         std::int32_t num_computed_tokens) {
    std::int32_t total_freed = 0;
    for (std::int32_t i = 0; i < coord.NumGroups(); ++i) {
        total_freed += coord.GroupBlocksReclaimableAt(i, tables[static_cast<std::size_t>(i)], num_computed_tokens,
                                                      /*count_uncached=*/!coord.StreamsDeviceCacheToHost());
    }
    return total_freed;
}

// The exact slide-credit rule: collection-on credits a slide-out block only when it is cached;
// a pending store key does not pin the Device block before an operation is emitted.
TEST_CASE("CacheCoordinatorStoreCandidates.SlideCreditExcludesUncachedOnlyWhenCollecting") {
    BlockPool pool(16, {1});
    std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = 4,
                       .cache_blocks_per_lcm_block = 1,
                       .block_granularity = 2},
    };
    CacheCoordinator off =
        MakeCoordinator(specs, 2, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(off.NumGroups());
    REQUIRE(AdmitForTest(off, tables, /*num_tokens=*/8));  // pages 0..3; N=8 slides out pages 0,1
    {
        INFO("collection-off counts uncached ref-1 blocks");
        CHECK(SlideCredit(off, tables, 8) == 2);
    }
    off.Free(tables);

    BlockPool host_pool(4, {1});
    CacheCoordinator on =
        MakeCoordinator(specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/true,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables2(on.NumGroups());
    REQUIRE(AdmitForTest(on, tables2, 8));
    {
        INFO("collection-on excludes uncached slide-out blocks");
        CHECK(SlideCredit(on, tables2, 8) == 0);
    }

    std::vector<std::string> hashes = ContentHashes({{1, 2}, {3, 4}});
    CacheFullBlocksForTest(on, tables2, hashes, 0);
    {
        INFO("pending store keys do not change ownership");
        CHECK(SlideCredit(on, tables2, 8) == 2);
    }
    on.Host().TakePendingStores();
    on.Free(tables2);
}

}  // namespace

TEST_CASE("StoragePrefixReservationTest.DistributesRestoredPagesAcrossCyclicOwners") {
    BlockPool pool(4, {2});
    BlockPool host_pool(4, {2});
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2, .shard_count = 2},
    };
    CacheCoordinator coordinator = MakeCoordinator(
        specs, 2, pool, /*enable_l3_storage=*/true, &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const auto tokens = MakeTokens(7);
    const auto hashes = ComputePrefixHashes(
        std::array{token_span(tokens.data(), 2), token_span(tokens.data() + 2, 2), token_span(tokens.data() + 4, 2)},
        "");
    const PromptPrefix prompt{
        .prefix_hashes = hashes,
        .tokens = tokens,
        .max_tokens = 7,
        .tail = TailPublication{.tail_tokens = 1,
                                .hash = ContentHash{HashPrefixPage(token_span(tokens.data() + 6, 1), hashes.back())}}};
    const auto query = coordinator.Storage().MissingStorageKeys(prompt, 16);
    REQUIRE(query.keys.size() == 4u);
    const auto reservation = coordinator.Storage().ReserveStoragePrefix(prompt, query.keys, 4);
    REQUIRE(reservation.blocks.size() == 4u);
    REQUIRE(reservation.tail);
    CHECK(reservation.keys.back().content_hash == prompt.tail->hash);
    for (std::size_t i = 0; i < reservation.blocks.size(); ++i) {
        CHECK(coordinator.Allocator(0).BucketOf(reservation.blocks[i]->Location()) == static_cast<std::int32_t>(i % 2));
    }
}

TEST_CASE("StoragePrefixReservationTest.QueryBudgetIncludesPromptEndStateBeforeHistoricalCheckpoints") {
    constexpr std::int32_t kGrain = 128;
    BlockPool pool(128, std::vector<std::int32_t>(8, 1));
    BlockPool host_pool(128, std::vector<std::int32_t>(8, 1));
    std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kGrain}};
    for (int i = 0; i < 7; ++i) {
        specs.push_back(
            CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0});
    }
    auto coordinator =
        MakeCoordinator(specs, kGrain, pool, /*enable_l3_storage=*/true, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/true,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const auto tokens = MakeTokens(4097);
    std::vector<token_span> pages;
    for (std::size_t begin = 0; begin + kGrain <= tokens.size(); begin += kGrain) {
        pages.emplace_back(tokens.data() + begin, kGrain);
    }
    const auto hashes = ComputePrefixHashes(pages, "");
    const TailPublication tail{.tail_tokens = 1,
                               .hash = ContentHash{HashPrefixPage(token_span(tokens.data() + 4096, 1), hashes.back())}};
    const PromptPrefix prompt{.prefix_hashes = hashes, .tokens = tokens, .max_tokens = 4097, .tail = tail};
    const auto query = coordinator.Storage().MissingStorageKeys(prompt, 256);
    CHECK(query.max_tokens == 4097);
    CHECK(query.keys.size() <= 256u);
    CHECK(pool.NumEmptyLcmBlocks() == 128);
    CHECK(host_pool.NumEmptyLcmBlocks() == 128);

    // A writer publishes State at its natural prompt end, not at every
    // historical Full boundary. The complete 4097 hit needs only 40 objects.
    std::vector<CacheKey> hits;
    for (const auto& key : query.keys) {
        if (key.group_id == 0 || key.content_hash == tail.hash) hits.push_back(key);
    }
    const auto reservation = coordinator.Storage().ReserveStoragePrefix(prompt, hits, 128);
    REQUIRE(reservation.tail);
    CHECK(reservation.tail->hash == tail.hash);
    CHECK(reservation.keys.size() == 40u);
    CHECK(reservation.blocks.size() == 40u);
}

TEST_CASE("CacheCoordinatorStoreCandidates.EndedSessionSuppressesQueuedStoresWithoutFreeingActivePages") {
    for (bool ended : {false, true}) {
        BlockPool pool(16, {1});
        BlockPool host_pool(4, {1});
        const std::vector<CacheGroupSpec> specs{{.attn_kind = AttnKind::kSlidingWindow,
                                                 .sliding_window = 4,
                                                 .cache_blocks_per_lcm_block = 1,
                                                 .block_granularity = 2}};
        auto coordinator =
            MakeCoordinator(specs, 2, pool, false, &host_pool, /*disk_pool=*/nullptr, nullptr, true, false,
                            /*checkpoint_retention_requests=*/0);
        std::vector<BlockTable> tables(1);
        const std::vector<GroupDemand> demands{{.table = &tables[0], .extent = DenseGrowth{4}}};
        auto outcome = coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{},
                                         /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt, "session",
                                         /*cache_group_id=*/{});
        auto* admitted = std::get_if<AdmissionResult>(&outcome);
        REQUIRE(admitted != nullptr);
        const auto hashes = ContentHashes({{1, 2}, {3, 4}});
        coordinator.CacheFullBlocks(tables, hashes, admitted->access_epoch, 0, CacheBoundaryKind::kChunk);
        const auto free_before = pool.NumEmptyLcmBlocks();
        coordinator.DemoteSession("session", ended);
        CHECK(coordinator.Host().TakePendingStores().size() == (ended ? 0u : 2u));
        CHECK(pool.NumEmptyLcmBlocks() == free_before);
        CHECK(tables[0].NumBlocks() == 2);
        coordinator.Free(tables);
        admitted->session_access = {};
    }
}

// A request's session stays registered under its access epoch exactly as long
// as the handle its first admission returned: a continuing admission
// registers nothing of its own, a move hands the registration on, and
// dropping the last holder ends it.
TEST_CASE("CacheCoordinatorSessionAccess.TheRegistrationLivesAsLongAsItsHandle") {
    BlockPool pool(8, {1});
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2}};
    auto coordinator = MakeCoordinator(specs, 2, pool, false, nullptr, /*disk_pool=*/nullptr, nullptr, false, false,
                                       /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(1);
    const std::array demands{GroupDemand{.table = &tables[0], .extent = DenseGrowth{2}}};
    auto first_outcome = coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{},
                                           /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt,
                                           "session", /*cache_group_id=*/{});
    auto* first = std::get_if<AdmissionResult>(&first_outcome);
    REQUIRE(first != nullptr);
    const std::uint64_t epoch = first->access_epoch;
    REQUIRE(coordinator.SessionForAccess(epoch) != nullptr);
    CHECK(coordinator.SessionForAccess(epoch)->id == "session");

    auto continued = coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{},
                                       /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, epoch, "session",
                                       /*cache_group_id=*/{});
    REQUIRE(std::holds_alternative<AdmissionResult>(continued));
    continued = AdmissionShortfall{};
    {
        INFO("only the first admission's handle registers");
        CHECK(coordinator.SessionForAccess(epoch) != nullptr);
    }

    SessionAccess held = std::move(first->session_access);
    first_outcome = AdmissionShortfall{};
    {
        INFO("the move handed the registration on");
        CHECK(coordinator.SessionForAccess(epoch) != nullptr);
    }
    held = {};
    CHECK(coordinator.SessionForAccess(epoch) == nullptr);

    std::vector<BlockTable> untagged_tables(1);
    const std::array untagged_demands{GroupDemand{.table = &untagged_tables[0], .extent = DenseGrowth{2}}};
    const AdmissionOutcome untagged_outcome =
        coordinator.Admit(coordinator.Prober().ProbePrefix({}), untagged_demands, RequestProgress{},
                          /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt, {},
                          /*cache_group_id=*/{});
    const auto* untagged = std::get_if<AdmissionResult>(&untagged_outcome);
    REQUIRE(untagged != nullptr);
    CHECK(coordinator.SessionForAccess(untagged->access_epoch) == nullptr);
    coordinator.Free(tables);
    coordinator.Free(untagged_tables);
}

TEST_CASE("CacheCoordinatorCacheGroups.EndingACutPreservesItsGroupCacheAndStores") {
    BlockPool pool(8, {1});
    BlockPool host_pool(4, {1});
    const std::array specs{CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                                          .sliding_window = 4,
                                          .cache_blocks_per_lcm_block = 1,
                                          .block_granularity = 2}};
    auto coordinator = MakeCoordinator(specs, 2, pool, false, &host_pool, /*disk_pool=*/nullptr, nullptr, true, false,
                                       /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(1);
    const std::array demands{GroupDemand{.table = &tables[0], .extent = DenseGrowth{4}}};
    auto outcome = coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{}, {}, std::nullopt,
                                     std::nullopt, "cut", "teacher-group");
    auto* admitted = std::get_if<AdmissionResult>(&outcome);
    REQUIRE(admitted != nullptr);
    const auto owner = coordinator.SessionForAccess(admitted->access_epoch);
    REQUIRE(owner != nullptr);
    CHECK(owner->id == "teacher-group");
    const auto hashes = ContentHashes({{1, 2}, {3, 4}});
    coordinator.CacheFullBlocks(tables, hashes, admitted->access_epoch, 0, CacheBoundaryKind::kChunk);
    CHECK(coordinator.DemoteSessions({"cut", "teacher-group"}, true) == 0u);
    {
        INFO("session and group identifiers have separate namespaces");
        CHECK_FALSE(owner->ended);
    }
    CHECK_FALSE(owner->demoted);
    CHECK(coordinator.Host().TakePendingStores().size() == 2u);
    // A group hint cannot free blocks that its active cut still owns.
    CHECK(coordinator.DemoteCacheGroups({"teacher-group"}, false) == 0u);
    CHECK(tables[0].NumBlocks() == 2);
    coordinator.Free(tables);
    outcome = AdmissionShortfall{};
    CHECK(coordinator.DemoteCacheGroups({"teacher-group"}, true) == 2u);
    CHECK(owner->ended);
    CHECK(coordinator.Prober().ProbePrefix(hashes).device.num_common_tokens == 4);
}

TEST_CASE("CacheCoordinatorCacheGroups.SharedPrefixesStayMatchableAcrossGroupsAndIndividualSessions") {
    BlockPool pool(8, {1});
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2}};
    auto coordinator = MakeCoordinator(specs, 2, pool, false, nullptr, /*disk_pool=*/nullptr, nullptr, false, false,
                                       /*checkpoint_retention_requests=*/0);
    const auto hashes = ContentHashes({{1, 2}});
    for (const std::string group : {"one", "two", ""}) {
        std::vector<BlockTable> tables(1);
        const std::array demands{GroupDemand{.table = &tables[0], .extent = DenseGrowth{2}}};
        auto outcome = coordinator.Admit(coordinator.Prober().ProbePrefix(hashes), demands, RequestProgress{}, {},
                                         std::nullopt, std::nullopt, "cut-" + group, group);
        const auto* admitted = std::get_if<AdmissionResult>(&outcome);
        REQUIRE(admitted != nullptr);
        CHECK(admitted->device_prefix_tokens == (group == "one" ? 0 : 2));
        coordinator.CacheFullBlocks(tables, hashes, admitted->access_epoch, 0, CacheBoundaryKind::kChunk);
        coordinator.Free(tables);
    }
    CHECK(coordinator.DemoteCacheGroups({"one", "two"}, true) == 0u);
    CHECK(coordinator.Prober().ProbePrefix(hashes).device.num_common_tokens == 2);
}

TEST_CASE("CacheCoordinatorCacheGroups.OrdinaryEvictionReclaimsGroupsAndTheirOwnerMetadata") {
    BlockPool pool(1, {1});
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2}};
    auto coordinator = MakeCoordinator(specs, 2, pool, false, nullptr, /*disk_pool=*/nullptr, nullptr, false, false,
                                       /*checkpoint_retention_requests=*/0);
    std::weak_ptr<SessionCacheTag> previous;
    std::vector<std::string> previous_hashes;
    for (int i = 0; i < 10000; ++i) {
        std::vector<BlockTable> tables(1);
        const std::array demands{GroupDemand{.table = &tables[0], .extent = DenseGrowth{2}}};
        auto outcome = coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{}, {},
                                         std::nullopt, std::nullopt, "cut", "group-" + std::to_string(i));
        const auto* admitted = std::get_if<AdmissionResult>(&outcome);
        {
            INFO("a group owner must not pin cached blocks");
            REQUIRE(admitted != nullptr);
        }
        if (i > 0) {
            {
                INFO("eviction must release the old group's last strong owner");
                CHECK(previous.expired());
            }
            CHECK(coordinator.Prober().ProbePrefix(previous_hashes).device.num_common_tokens == 0);
        }
        previous = coordinator.SessionForAccess(admitted->access_epoch);
        previous_hashes = ContentHashes({{i, i + 1}});
        coordinator.CacheFullBlocks(tables, previous_hashes, admitted->access_epoch, 0, CacheBoundaryKind::kChunk);
        coordinator.Free(tables);
    }
    {
        INFO("stale weak owners must be swept instead of growing for every completed group");
        CHECK(CacheCoordinatorTestAccess::CacheGroupRegistrySize(coordinator) < 4096u);
    }
    {
        INFO("the surviving cache entry still owns its group");
        CHECK_FALSE(previous.expired());
    }
}

}  // namespace tokenspeed::test
