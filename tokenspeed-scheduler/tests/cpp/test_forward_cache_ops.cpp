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

#include "scheduler_test.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cache/allocator/group_allocator.h"
#include "cache/core/block_pool.h"
#include "cache/core/block_table.h"
#include "cache/core/cache_types.h"
#include "cache/coordinator/cache_coordinator.h"
#include "cache_test_access.h"
#include "integration_test_helper.h"
#include "scheduler/operations/cache.h"
#include "cache/prefix/prefix_hasher.h"
#include "scheduler/types.h"

namespace tokenspeed::test {
namespace {

template <class T>
concept HasLegacyGranularityField =
    requires(T value) { value.block_size; } || requires(T value) { value.cache_block_tokens; };

static_assert(!HasLegacyGranularityField<CacheGroupSpec>);

CacheCoordinator MakeTwoGroup(BlockPool& pool) {
    std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = 4,
                       .cache_blocks_per_lcm_block = 1,
                       .block_granularity = 2},
    };
    return MakeCoordinator(specs, 2, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                           /*snapshot_pool=*/nullptr,
                           /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                           /*checkpoint_retention_requests=*/0);
}

TEST_CASE("ForwardCacheOpsFree.ReturnsAllPagesToPool") {
    BlockPool pool(/*num_lcm_blocks=*/32, {1, 1});
    CacheCoordinator coordinator = MakeTwoGroup(pool);
    const std::int32_t free_before = pool.NumEmptyLcmBlocks();

    std::vector<BlockTable> tables(coordinator.NumGroups());
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/6));
    REQUIRE(pool.NumEmptyLcmBlocks() < free_before);

    coordinator.Free(tables);
    CHECK(pool.NumEmptyLcmBlocks() == free_before);
}

TEST_CASE("ForwardCacheOpsPrefill.FirstChunkAcquiresPagesForTokens") {
    BlockPool pool(/*num_lcm_blocks=*/32, {1, 1});
    CacheCoordinator coordinator = MakeTwoGroup(pool);
    std::vector<BlockTable> tables(coordinator.NumGroups());

    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/4));
    CHECK(tables[0].NumBlocks() == 2);
    CHECK(tables[1].NumBlocks() == 2);
}

TEST_CASE("ForwardCacheOpsPrefill.FirstChunkClaimsHitThenAcquiresOnlyRemainder") {
    BlockPool pool(/*num_lcm_blocks=*/32, {1, 1});
    // W=16: the SWA bounded match needs ceil((16-1)/2) = 8 > 4 contiguous pages,
    // so all 4 prefix pages stay real hits and nothing slides out of window.
    std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = 16,
                       .cache_blocks_per_lcm_block = 1,
                       .block_granularity = 2},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    // r1: 8 tokens -> 4 pages/group; freed blocks keep their hashes (prefix-hittable).
    std::vector<std::string> hashes8(4);
    for (std::size_t i = 0; i < hashes8.size(); ++i) {
        hashes8[i] = std::string(64, static_cast<char>('a' + i));
    }
    std::vector<BlockTable> r1(coordinator.NumGroups());
    REQUIRE(AdmitForTest(coordinator, r1, /*num_tokens=*/8));
    CacheFullBlocksForTest(coordinator, r1, hashes8);
    const std::vector<std::int32_t> r1_full_ids = BlockTableLcmBlockIds(r1[0]);
    const std::vector<std::int32_t> r1_swa_ids = BlockTableLcmBlockIds(r1[1]);
    coordinator.Free(r1);

    // r2: same 8-token prefix, 12-token prefill target -> 4 NEW tokens.
    {
        const PrefixProbe prefix = coordinator.Prober().ProbePrefix(hashes8);
        REQUIRE(prefix.device.num_common_tokens == 8);
        {
            INFO("W=16 must keep every SWA prefix page real");
            REQUIRE(std::ranges::count(prefix.device.per_group[1].hits, std::uint8_t{1}) == 4);
        }
    }

    // Claimed pages carry no available capacity: the next allocation starts a fresh block.
    {
        std::vector<BlockTable> probe(coordinator.NumGroups());
        REQUIRE(AdmitForTest(coordinator, probe, coordinator.Prober().ProbePrefix(hashes8), GroupDemand{}));
        CHECK(probe[0].AvailableTokens() == 0);
        CHECK(probe[1].AvailableTokens() == 0);
        CHECK(coordinator.GroupBlocksNeededFor(0, probe[0], /*num_tokens=*/4) == 2);
        CHECK(coordinator.GroupBlocksNeededFor(1, probe[1], /*num_tokens=*/4) == 2);
        coordinator.Free(probe);
    }

    const std::int32_t free_before = pool.NumEmptyLcmBlocks();
    std::vector<BlockTable> r2(coordinator.NumGroups());
    PrefixProbe prefix = coordinator.Prober().ProbePrefix(hashes8);
    const bool admitted =
        AdmitForTest(coordinator, r2, std::move(prefix), GroupDemand{.extent = DenseGrowth{4}}).has_value();
    REQUIRE(admitted);

    // Per-group table: 4 claimed prefix pages + ceil(4 new / 2) = 2 fresh = 6.
    REQUIRE(r2[0].NumBlocks() == 6);
    REQUIRE(r2[1].NumBlocks() == 6);

    for (std::int32_t i = 0; i < 4; ++i) {
        {
            INFO("full slot " << i);
            CHECK(r2[0].Blocks()[i]->Location().lcm_block_id == r1_full_ids[i]);
        }
        {
            INFO("swa slot " << i);
            CHECK(r2[1].Blocks()[i]->Location().lcm_block_id == r1_swa_ids[i]);
        }
    }

    // Match already pinned the 4 prefix pages/group before free_before; claim
    // only transfers those refs. This operation allocates 2 new pages/group.
    CHECK(free_before - pool.NumEmptyLcmBlocks() == 4);
}

TEST_CASE("ForwardCacheOpsPrefill.ChunkAcquiresAndCachesFullBlocks") {
    BlockPool pool(/*num_lcm_blocks=*/32, {1, 1});
    CacheCoordinator coordinator = MakeTwoGroup(pool);
    std::vector<BlockTable> tables(coordinator.NumGroups());

    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/4));

    // Second chunk: 4 more tokens -> +2 pages/group.
    // num_computed = 4 -> skipped = 4-4+1 = 1 -> 1/2 = 0 pages slid out yet.
    std::vector<std::string> hashes2{std::string(64, 'a'), std::string(64, 'b')};
    REQUIRE(AdmitForTest(coordinator, tables,
                         GroupDemand{
                             .extent = DenseGrowth{4},
                         },
                         RequestProgress{
                             .completed_pages =
                                 CompletedPages{
                                     .prefix_hashes = hashes2,
                                     .first_new_prefix_page = 0,
                                     .boundary_kind = CacheBoundaryKind::kChunk,
                                 },
                             .num_computed_tokens = 4,
                         }));
    CHECK(tables[0].NumBlocks() == 4);
    CHECK(tables[1].NumBlocks() == 4);
    for (const CacheBlockRef& block : tables[1].Blocks()) {
        {
            INFO("num_computed=4, W=4: no page is fully out of window yet");
            CHECK(block);
        }
    }
}

// Register-before-punch: CacheFullBlocks skips holes, so punched pages' hashes
// must be registered before the slide.
TEST_CASE("ForwardCacheOpsPrefill.ChunkSlidesSwaWindowAndKeepsPunchedPageHashes") {
    BlockPool pool(/*num_lcm_blocks=*/32, {1, 1});
    CacheCoordinator coordinator = MakeTwoGroup(pool);  // page=2, W=4
    std::vector<BlockTable> tables(coordinator.NumGroups());

    // Chunk 0: 8 tokens -> 4 pages/group (chunk >> window is fine: the slide
    // happens on the next admission.
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/8));
    const std::int32_t free_before_chunk = pool.NumEmptyLcmBlocks();

    // Chunk 1: num_computed = 8 -> skipped = 8-4+1 = 5 -> 5/2 = 2 pages fully
    // out of window: SWA slots 0,1 punched, then 2 fresh pages acquired.
    std::vector<std::string> hashes{std::string(64, 'a'), std::string(64, 'b'), std::string(64, 'c'),
                                    std::string(64, 'd')};
    REQUIRE(AdmitForTest(coordinator, tables,
                         GroupDemand{
                             .extent = DenseGrowth{4},
                         },
                         RequestProgress{
                             .completed_pages =
                                 CompletedPages{
                                     .prefix_hashes = hashes,
                                     .first_new_prefix_page = 0,
                                     .boundary_kind = CacheBoundaryKind::kChunk,
                                 },
                             .num_computed_tokens = 8,
                         }));

    CHECK(tables[0].NumBlocks() == 6);
    for (const CacheBlockRef& block : tables[0].Blocks()) {
        CHECK(block);
    }
    REQUIRE(tables[1].NumBlocks() == 6);
    CHECK_FALSE(tables[1].Blocks()[0]);
    CHECK_FALSE(tables[1].Blocks()[1]);
    for (std::int32_t i = 2; i < 6; ++i) {
        {
            INFO("slot " << i);
            CHECK(tables[1].Blocks()[i]);
        }
    }

    // Only the two-page resume tail is cached. The older two SWA pages become
    // free before four fresh pages are acquired, for a net cost of two.
    CHECK(pool.NumEmptyLcmBlocks() == free_before_chunk - 2);

    CHECK_FALSE(coordinator.GroupPrefixIndex(1).Contains(
        pool, CacheKey{.group_id = 1, .content_hash = ContentHash{hashes[0]}}));
    CHECK_FALSE(coordinator.GroupPrefixIndex(1).Contains(
        pool, CacheKey{.group_id = 1, .content_hash = ContentHash{hashes[1]}}));
    CHECK(coordinator.GroupPrefixIndex(1).Contains(pool,
                                                   CacheKey{.group_id = 1, .content_hash = ContentHash{hashes[2]}}));
    CHECK(coordinator.GroupPrefixIndex(1).Contains(pool,
                                                   CacheKey{.group_id = 1, .content_hash = ContentHash{hashes[3]}}));
}

// The first decode step (query at position P) only reads keys back to P - W + 1.
TEST_CASE("ForwardCacheOpsPrefill.ChunkSlidesSwaWindowBeforeAcquire") {
    BlockPool pool(/*num_lcm_blocks=*/32, {1, 1});
    CacheCoordinator coordinator = MakeTwoGroup(pool);  // page=2, W=4
    std::vector<BlockTable> tables(coordinator.NumGroups());

    // 12-token prefill -> 6 pages/group, tails full.
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/12));
    const std::int32_t free_before = pool.NumEmptyLcmBlocks();

    // num_computed = 12 -> skipped = 12-4+1 = 9 -> 9/2 = 4 pages punched
    // (slots 0..3); reserve 1 token -> 1 fresh page/group.
    std::vector<std::string> hashes(6, "");
    for (std::size_t i = 0; i < hashes.size(); ++i) {
        hashes[i] = std::string(64, static_cast<char>('a' + i));
    }
    REQUIRE(AdmitForTest(coordinator, tables,
                         GroupDemand{
                             .extent = DenseGrowth{1},
                         },
                         RequestProgress{
                             .completed_pages =
                                 CompletedPages{
                                     .prefix_hashes = hashes,
                                     .first_new_prefix_page = 0,
                                     .boundary_kind = CacheBoundaryKind::kChunk,
                                 },
                             .num_computed_tokens = 12,
                         }));

    REQUIRE(tables[1].NumBlocks() == 7);
    for (std::int32_t i = 0; i < 4; ++i) {
        {
            INFO("slot " << i);
            CHECK_FALSE(tables[1].Blocks()[i]);
        }
    }
    for (std::int32_t i = 4; i < 7; ++i) {
        {
            INFO("slot " << i);
            CHECK(tables[1].Blocks()[i]);
        }
    }
    CHECK(tables[0].NumBlocks() == 7);
    // Pool: the uncached SWA prefix frees four parents, then one page per group
    // consumes two parents.
    CHECK(pool.NumEmptyLcmBlocks() == free_before + 2);
}

TEST_CASE("ForwardCacheOpsDecode.StepAcquiresAndSlidesSwaWindow") {
    BlockPool pool(/*num_lcm_blocks=*/64, {1, 1});
    CacheCoordinator coordinator = MakeTwoGroup(pool);  // swa window=4, prefix_granularity=2
    std::vector<BlockTable> tables(coordinator.NumGroups());

    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/6));  // 3 pages/group

    for (std::int32_t computed = 7; computed <= 13; ++computed) {
        REQUIRE(AdmitForTest(coordinator, tables,
                             GroupDemand{
                                 .extent = DenseGrowth{1},
                             },
                             RequestProgress{
                                 .num_computed_tokens = computed,
                             }));
    }
    // 13 tokens -> ceil(13/2) = 7 pages.
    CHECK(tables[0].NumBlocks() == 7);
    std::int32_t full_nulls = 0;
    for (const CacheBlockRef& block : tables[0].Blocks()) {
        if (!block) ++full_nulls;
    }
    CHECK(full_nulls == 0);
    std::int32_t swa_active = 0;
    for (const CacheBlockRef& block : tables[1].Blocks()) {
        if (block) ++swa_active;
    }
    CHECK(swa_active <= 3);
}

TEST_CASE("ForwardCacheOpsDecode.DecodeStepRegistersFilledPages") {
    BlockPool pool(/*num_lcm_blocks=*/32, {1});
    std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(coordinator.NumGroups());

    // 8 tokens -> 4 full pages; pages 0-1 registered at prefill time.
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/8));
    std::vector<std::string> hashes(4);
    for (std::size_t i = 0; i < hashes.size(); ++i) {
        hashes[i] = std::string(64, static_cast<char>('a' + i));
    }
    CacheFullBlocksForTest(coordinator, tables, std::span<const std::string>(hashes).first(2));
    REQUIRE(MatchPrefixForTest(coordinator, hashes).device.num_common_tokens == 4);

    REQUIRE(AdmitForTest(coordinator, tables,
                         GroupDemand{
                             .extent = DenseGrowth{1},
                         },
                         RequestProgress{
                             .completed_pages =
                                 CompletedPages{
                                     .prefix_hashes = hashes,
                                     .first_new_prefix_page = 2,
                                     .boundary_kind = CacheBoundaryKind::kChunk,
                                 },
                             .num_computed_tokens = 8,
                         }));

    // Registration maps slots to this request's physical pages, not copies.
    const CoordinatorMatch hit = MatchPrefixForTest(coordinator, hashes).device;
    CHECK(hit.num_common_tokens == 8);
    for (std::int32_t i = 0; i < 4; ++i) {
        {
            INFO("slot " << i);
            CHECK(hit.per_group[0].blocks[i]->Location().lcm_block_id ==
                  tables[0].Blocks()[i]->Location().lcm_block_id);
        }
    }
}

TEST_CASE("ForwardCacheOpsDecode.AdmissionWithEmptyHashesOnlySlidesAndAllocates") {
    BlockPool pool(/*num_lcm_blocks=*/32, {1, 1});
    CacheCoordinator coordinator = MakeTwoGroup(pool);  // page=2, W=4
    std::vector<BlockTable> tables(coordinator.NumGroups());
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/8));  // 4 pages/group
    const std::int32_t free_before = pool.NumEmptyLcmBlocks();

    REQUIRE(AdmitForTest(coordinator, tables,
                         GroupDemand{
                             .extent = DenseGrowth{1},
                         },
                         RequestProgress{
                             .num_computed_tokens = 8,
                         }));

    CHECK(pool.NumEmptyLcmBlocks() == free_before);
    CHECK(tables[0].NumBlocks() == 5);
    CHECK(tables[1].NumBlocks() == 5);
    CHECK_FALSE(tables[1].Blocks()[0]);
    CHECK_FALSE(tables[1].Blocks()[1]);
    for (std::int32_t g = 0; g < coordinator.NumGroups(); ++g) {
        CHECK(coordinator.GroupPrefixIndex(g).NumEntries(pool) == 0);
        CHECK(tables[static_cast<std::size_t>(g)].AvailableTokens() == 1);
    }
}

TEST_CASE("MakeSpecsFromConfigTest.TranslatesCacheGroups") {
    SchedulerConfig config;
    config.prefix_granularity = 16;
    CacheGroupConfig full_grp;
    full_grp.group_id = "full";
    full_grp.block_granularity = 16;
    full_grp.attn_kind = AttnKind::kFull;
    CacheGroupConfig swa_grp;
    swa_grp.group_id = "swa";
    swa_grp.block_granularity = 16;
    swa_grp.attn_kind = AttnKind::kSlidingWindow;
    swa_grp.sliding_window_tokens = 128;
    config.cache_groups = {full_grp, swa_grp};

    std::vector<CacheGroupSpec> specs = MakeSpecsFromConfig(config);
    REQUIRE(specs.size() == 2u);
    CHECK(specs[0].attn_kind == AttnKind::kFull);
    CHECK(specs[0].sliding_window == 0);
    CHECK(specs[0].cache_blocks_per_lcm_block == 1);
    CHECK(specs[1].attn_kind == AttnKind::kSlidingWindow);
    CHECK(specs[1].sliding_window == 128);
    CHECK(specs[1].cache_blocks_per_lcm_block == 1);
}

TEST_CASE("MakeSpecsFromConfigTest.StateGroupCarriesNoSpan") {
    SchedulerConfig config;
    config.prefix_granularity = 4;
    CacheGroupConfig full_grp;
    full_grp.group_id = "full_attention";
    full_grp.block_granularity = 4;
    full_grp.attn_kind = AttnKind::kFull;
    CacheGroupConfig state_grp;
    state_grp.group_id = "linear_attention";
    state_grp.block_granularity = 0;
    state_grp.attn_kind = AttnKind::kState;
    config.cache_groups = {full_grp, state_grp};

    std::vector<CacheGroupSpec> specs = MakeSpecsFromConfig(config);
    REQUIRE(specs.size() == 2u);
    CHECK(specs[0].attn_kind == AttnKind::kFull);
    CHECK(specs[1].attn_kind == AttnKind::kState);
    CHECK(specs[1].sliding_window == 0);
    {
        INFO("a State group has no token span");
        CHECK(specs[1].block_granularity == 0);
    }
    CHECK(specs[1].cache_blocks_per_lcm_block == 1);
}

TEST_CASE("MakeSpecsFromConfigTest.Qwen35Fp8UsesOneLogicalPAndPerGroupPacking") {
    SchedulerConfig config;
    config.prefix_granularity = 128;
    CacheGroupConfig full;
    full.group_id = "full";
    full.block_granularity = 128;
    full.cache_blocks_per_lcm_block = 16;
    CacheGroupConfig state0;
    state0.group_id = "state0";
    state0.block_granularity = 0;
    state0.attn_kind = AttnKind::kState;
    CacheGroupConfig state1 = state0;
    state1.group_id = "state1";
    CacheGroupConfig state2 = state0;
    state2.group_id = "state2";
    config.cache_groups = {full, state0, state1, state2};

    std::vector<CacheGroupSpec> specs = MakeSpecsFromConfig(config);

    REQUIRE(specs.size() == 4u);
    CHECK(specs[0].cache_blocks_per_lcm_block == 16);
    CHECK(specs[1].cache_blocks_per_lcm_block == 1);
    CHECK(specs[2].cache_blocks_per_lcm_block == 1);
    CHECK(specs[3].cache_blocks_per_lcm_block == 1);
}

TEST_CASE("MakeSpecsFromConfigTest.PreservesPerGroupCachePageTokens") {
    SchedulerConfig config;
    config.prefix_granularity = 256;
    CacheGroupConfig history;
    history.group_id = "history";
    history.block_granularity = 256;
    CacheGroupConfig fine;
    fine.group_id = "compressor";
    fine.block_granularity = 4;
    config.cache_groups = {history, fine};

    const std::vector<CacheGroupSpec> specs = MakeSpecsFromConfig(config);

    REQUIRE(specs.size() == 2u);
    CHECK(specs[0].block_granularity == 256);
    CHECK(specs[1].block_granularity == 4);
}

// A configuration SchedulerConfig::Validate() accepts, so that each rejection
// test below can perturb exactly one field.
SchedulerConfig MakeValidConfig() {
    SchedulerConfig config;
    config.prefix_granularity = 128;
    config.device_allocator.total_pages = 32;
    config.max_scheduled_tokens = 1024;
    config.max_batch_size = 8;
    config.max_resident_requests = config.max_batch_size;
    CacheGroupConfig group;
    group.group_id = "full";
    group.block_granularity = 128;
    group.total_pages = config.device_allocator.total_pages;
    config.cache_groups = {group};
    SetTestSnapshotPool(config);
    return config;
}

// Every message naming a group must identify which one: a model mixes several.
void ExpectRejectedNamingGroup(const SchedulerConfig& config, const std::string& group_id) {
    try {
        WithHostPackingFromDevice(config).Validate();
        FAIL("invalid config was accepted");
    } catch (const std::invalid_argument& error) {
        {
            INFO(error.what());
            CHECK(std::string{error.what()}.find(group_id) != std::string::npos);
        }
    }
}

TEST_CASE("SchedulerConfigValidateTest.AcceptsAValidConfig") {
    CHECK_NOTHROW(WithHostPackingFromDevice(MakeValidConfig()).Validate());
}

TEST_CASE("SchedulerConfigValidateTest.HostPackingIsExplicitAndMayDifferFromDevicePacking") {
    auto config = MakeValidConfig();
    CHECK_THROWS_AS(config.Validate(), std::invalid_argument);
    config.host_group_packing = {3};
    CHECK_NOTHROW(config.Validate());
    config.host_group_packing = {0};
    CHECK_THROWS_AS(config.Validate(), std::invalid_argument);
    config.host_group_packing = {3, 1};
    CHECK_THROWS_AS(config.Validate(), std::invalid_argument);
    config.cache_groups.front().shard_count = 2;
    config.cache_groups.front().cache_blocks_per_lcm_block = 2;
    config.host_group_packing = {3};
    CHECK_THROWS_AS(config.Validate(), std::invalid_argument);
    config.host_group_packing = {6};
    CHECK_NOTHROW(config.Validate());
}

// The Host store hold caps are required where pinned Host stores exist --
// write-through streaming to a local Host L2 on the fused or P role -- both 0
// or both positive, and positive on the fused role only. Anywhere else they
// may be unset or both 0 (no hold), and positive caps are refused. Negative
// caps are refused everywhere.
TEST_CASE("SchedulerConfigValidateTest.HostStoreHoldCapsAreExplicitWhereStoresArePinned") {
    SchedulerConfig config = MakeValidConfig();
    config.host_allocator.total_pages = 32;
    config.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
    config.host_group_packing = {1};
    REQUIRE(config.HoldsPinnedHostStores());
    {
        INFO("missing caps");
        CHECK_THROWS_AS(config.Validate(), std::invalid_argument);
    }
    config.host_store_hold_max_plans = 32;
    {
        INFO("only one cap");
        CHECK_THROWS_AS(config.Validate(), std::invalid_argument);
    }
    config.host_store_hold_max_blocks = 2048;
    CHECK_NOTHROW(config.Validate());
    config.host_store_hold_max_plans = 0;
    config.host_store_hold_max_blocks = 0;
    {
        INFO("both 0 emits every store at once");
        CHECK_NOTHROW(config.Validate());
    }
    config.host_store_hold_max_blocks = 2048;
    {
        INFO("0 plans with a block cap");
        CHECK_THROWS_AS(config.Validate(), std::invalid_argument);
    }
    config.host_store_hold_max_plans = 32;
    config.host_store_hold_max_blocks = 0;
    {
        INFO("a hold with a zero block cap");
        CHECK_THROWS_AS(config.Validate(), std::invalid_argument);
    }
    config.host_store_hold_max_plans = -1;
    config.host_store_hold_max_blocks = -1;
    {
        INFO("negative caps");
        CHECK_THROWS_AS(config.Validate(), std::invalid_argument);
    }
    config.host_store_hold_max_plans = 32;
    config.host_store_hold_max_blocks = -1;
    {
        INFO("a negative block cap");
        CHECK_THROWS_AS(config.Validate(), std::invalid_argument);
    }

    config.host_store_hold_max_plans = 32;
    config.host_store_hold_max_blocks = 2048;
    SchedulerConfig write_back = config;
    write_back.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
    {
        INFO("write-back pins no publication store");
        CHECK_THROWS_AS(write_back.Validate(), std::invalid_argument);
    }
    write_back.host_store_hold_max_plans = 0;
    write_back.host_store_hold_max_blocks = 0;
    {
        INFO("0 and 0 (no hold) is valid under write-back");
        CHECK_NOTHROW(write_back.Validate());
    }
    write_back.host_store_hold_max_blocks = 2048;
    {
        INFO("a positive block cap under write-back");
        CHECK_THROWS_AS(write_back.Validate(), std::invalid_argument);
    }
    write_back.host_store_hold_max_plans.reset();
    write_back.host_store_hold_max_blocks.reset();
    CHECK_NOTHROW(write_back.Validate());

    SchedulerConfig no_host = config;
    no_host.disable_l2_cache = true;
    {
        INFO("no Host L2");
        CHECK_THROWS_AS(no_host.Validate(), std::invalid_argument);
    }
    no_host.host_store_hold_max_plans = 0;
    no_host.host_store_hold_max_blocks = 0;
    {
        INFO("0 and 0 (no hold) is valid without a Host L2");
        CHECK_NOTHROW(no_host.Validate());
    }

    SchedulerConfig prefill = config;
    prefill.role = Role::kP;
    prefill.cache_groups.front().transfer_policy = CacheTransferPolicy::FullSuffix;
    SetTestSnapshotPool(prefill);
    REQUIRE(prefill.HoldsPinnedHostStores());
    {
        INFO("every P-role plan extends or has no forward, so it holds nothing");
        CHECK_THROWS_AS(prefill.Validate(), std::invalid_argument);
    }
    prefill.host_store_hold_max_plans = 0;
    prefill.host_store_hold_max_blocks = 0;
    {
        INFO("the P role states 0 and 0 (no hold)");
        CHECK_NOTHROW(prefill.Validate());
    }
    prefill.host_store_hold_max_plans.reset();
    prefill.host_store_hold_max_blocks.reset();
    {
        INFO("the P role still states its caps");
        CHECK_THROWS_AS(prefill.Validate(), std::invalid_argument);
    }

    SchedulerConfig no_host_negative = config;
    no_host_negative.disable_l2_cache = true;
    no_host_negative.host_store_hold_max_plans = -1;
    no_host_negative.host_store_hold_max_blocks = 0;
    {
        INFO("negative caps without a Host L2");
        CHECK_THROWS_AS(no_host_negative.Validate(), std::invalid_argument);
    }

    SchedulerConfig decode = config;
    decode.role = Role::kD;
    decode.snapshot_allocator.total_pages = 1;
    decode.max_retracted_requests = 0;
    decode.cache_groups.front().transfer_policy = CacheTransferPolicy::FullSuffix;
    {
        INFO("the D role streams nothing to Host");
        CHECK_THROWS_AS(decode.Validate(), std::invalid_argument);
    }
    decode.host_store_hold_max_plans = 0;
    decode.host_store_hold_max_blocks = 0;
    {
        INFO("0 and 0 (no hold) is valid on the D role");
        CHECK_NOTHROW(decode.Validate());
    }
    decode.host_store_hold_max_plans = 32;
    {
        INFO("a positive plan cap on the D role");
        CHECK_THROWS_AS(decode.Validate(), std::invalid_argument);
    }
    decode.host_store_hold_max_plans.reset();
    decode.host_store_hold_max_blocks.reset();
    CHECK_NOTHROW(decode.Validate());
}

TEST_CASE("SchedulerConfigValidateTest.CheckpointRetentionStaysInRange") {
    SchedulerConfig config = MakeValidConfig();
    for (const std::int64_t requests : {std::int64_t{0}, kMaxCheckpointRetentionRequests}) {
        config.checkpoint_retention_requests = requests;
        CHECK_NOTHROW(WithHostPackingFromDevice(config).Validate());
    }
    for (const std::int64_t requests : {std::int64_t{-1}, kMaxCheckpointRetentionRequests + 1}) {
        config.checkpoint_retention_requests = requests;
        CHECK_THROWS_AS(WithHostPackingFromDevice(config).Validate(), std::invalid_argument);
    }
    config.checkpoint_retention_requests.reset();
    for (const std::int32_t leaf_distance : {0, kMaxCheckpointDistance - 1}) {
        config.checkpoint_retention_leaf_distance = leaf_distance;
        CHECK_NOTHROW(WithHostPackingFromDevice(config).Validate());
    }
    for (const std::int32_t leaf_distance : {-1, kMaxCheckpointDistance}) {
        config.checkpoint_retention_leaf_distance = leaf_distance;
        CHECK_THROWS_AS(WithHostPackingFromDevice(config).Validate(), std::invalid_argument);
    }
}

TEST_CASE("SchedulerConfigValidateTest.RejectsNonPositiveGlobalP") {
    SchedulerConfig config = MakeValidConfig();
    for (const std::int32_t prefix_granularity : {0, -1}) {
        config.prefix_granularity = prefix_granularity;
        CHECK_THROWS_AS(WithHostPackingFromDevice(config).Validate(), std::invalid_argument);
    }
}

TEST_CASE("SchedulerConfigValidateTest.RejectsNonPositivePerGroupPacking") {
    SchedulerConfig config = MakeValidConfig();
    for (const std::int32_t packing : {0, -1}) {
        config.cache_groups[0].cache_blocks_per_lcm_block = packing;
        ExpectRejectedNamingGroup(config, config.cache_groups[0].group_id);
    }
}

TEST_CASE("SchedulerConfigValidateTest.RejectsNonPositiveBlockGranularity") {
    SchedulerConfig config = MakeValidConfig();
    for (const std::int32_t block_granularity : {0, -1}) {
        config.cache_groups[0].block_granularity = block_granularity;
        ExpectRejectedNamingGroup(config, config.cache_groups[0].group_id);
    }
}

TEST_CASE("SchedulerConfigValidateTest.RejectsBlockGranularityThatDoesNotDivideP") {
    SchedulerConfig config = MakeValidConfig();
    config.cache_groups[0].block_granularity = 48;
    ExpectRejectedNamingGroup(config, config.cache_groups[0].group_id);
}

TEST_CASE("SchedulerConfigValidateTest.RejectsMissingSlidingWindowWithGroupId") {
    SchedulerConfig config = MakeValidConfig();
    config.cache_groups[0].group_id = "missing_window";
    config.cache_groups[0].attn_kind = AttnKind::kSlidingWindow;
    ExpectRejectedNamingGroup(config, "missing_window");
}

TEST_CASE("SchedulerConfigValidateTest.RejectsNonPositiveSlidingWindowWithGroupId") {
    SchedulerConfig config = MakeValidConfig();
    config.cache_groups[0].group_id = "nonpositive_window";
    config.cache_groups[0].attn_kind = AttnKind::kSlidingWindow;
    for (const std::int32_t window : {0, -1}) {
        config.cache_groups[0].sliding_window_tokens = window;
        ExpectRejectedNamingGroup(config, "nonpositive_window");
    }
}

TEST_CASE("SchedulerConfigValidateTest.RejectsWindowOnNonSlidingGroupWithGroupId") {
    // Only a sliding-window group slides rows out, so only it carries a
    // window: a State group holds checkpoints and a full group every row.
    SchedulerConfig config = MakeValidConfig();
    CacheGroupConfig& group = config.cache_groups[0];
    group.group_id = "windowed";
    group.sliding_window_tokens = 256;
    group.attn_kind = AttnKind::kState;
    group.block_granularity = 0;
    ExpectRejectedNamingGroup(config, "windowed");
    group.attn_kind = AttnKind::kFull;
    group.block_granularity = 128;
    ExpectRejectedNamingGroup(config, "windowed");

    group.attn_kind = AttnKind::kSlidingWindow;
    CHECK_NOTHROW(WithHostPackingFromDevice(config).Validate());
}

TEST_CASE("SchedulerConfigValidateTest.StateGroupHasNoTokenSpanAndNoChunkAlignmentRule") {
    // A State group's two slots hold whole states: it declares no span, and
    // the chunk budget owes it nothing (a chunk may be any length).
    SchedulerConfig config = MakeValidConfig();
    config.cache_groups[0].group_id = "state";
    config.cache_groups[0].attn_kind = AttnKind::kState;
    ExpectRejectedNamingGroup(config, "state");
    config.cache_groups[0].block_granularity = 0;
    CHECK_NOTHROW(WithHostPackingFromDevice(config).Validate());
    config.max_scheduled_tokens = 1;
    CHECK_NOTHROW(WithHostPackingFromDevice(config).Validate());
    // A full group still declares a positive span that divides P.
    config.cache_groups[0].attn_kind = AttnKind::kFull;
    ExpectRejectedNamingGroup(config, "state");
}

TEST_CASE("SchedulerConfigValidateTest.RejectsPdTransferPolicyMismatch") {
    SchedulerConfig config = MakeValidConfig();
    // A P or D role IS the cache-transfer PD protocol, so it demands an
    // explicit transfer_policy; the fused role (MakeValidConfig's default)
    // never does.
    config.role = Role::kD;
    CacheGroupConfig& history = config.cache_groups[0];

    // A full group ships its full suffix; leaving the policy to the default
    // or claiming a snapshot layout are both rejected.
    ExpectRejectedNamingGroup(config, history.group_id);
    history.transfer_policy = CacheTransferPolicy::LatestSnapshot;
    ExpectRejectedNamingGroup(config, history.group_id);
    history.transfer_policy = CacheTransferPolicy::FullSuffix;
    CHECK_NOTHROW(WithHostPackingFromDevice(config).Validate());

    // A State group is the mirror image.
    history.attn_kind = AttnKind::kState;
    history.block_granularity = 0;
    ExpectRejectedNamingGroup(config, history.group_id);
    history.transfer_policy = CacheTransferPolicy::LatestSnapshot;
    CHECK_NOTHROW(WithHostPackingFromDevice(config).Validate());
}

TEST_CASE("SchedulerConfigValidateTest.ReplayableRequiresASlidingWindowGroup") {
    SchedulerConfig config = MakeValidConfig();
    CacheGroupConfig& group = config.cache_groups[0];
    group.group_id = "swa";
    group.attn_kind = AttnKind::kSlidingWindow;
    group.sliding_window_tokens = 256;
    group.replayable = true;
    CHECK_NOTHROW(WithHostPackingFromDevice(config).Validate());

    // Only a sliding-window group can be regenerated: a full group is
    // prefix-closed and shared, and a State group cannot slide at all.
    SchedulerConfig full = MakeValidConfig();
    full.cache_groups[0].replayable = true;
    ExpectRejectedNamingGroup(full, full.cache_groups[0].group_id);
    group.attn_kind = AttnKind::kState;
    group.sliding_window_tokens.reset();
    group.block_granularity = 0;
    ExpectRejectedNamingGroup(config, "swa");
}

TEST_CASE("SchedulerConfigValidateTest.RejectsASlidingWindowThatABlockTakesPastInt32") {
    SchedulerConfig config = MakeValidConfig();
    CacheGroupConfig& group = config.cache_groups[0];
    group.group_id = "long_window";
    group.attn_kind = AttnKind::kSlidingWindow;
    group.sliding_window_tokens = std::numeric_limits<std::int32_t>::max() - group.block_granularity;
    CHECK_NOTHROW(WithHostPackingFromDevice(config).Validate());
    group.sliding_window_tokens = std::numeric_limits<std::int32_t>::max() - group.block_granularity + 1;
    ExpectRejectedNamingGroup(config, "long_window");
}

TEST_CASE("SchedulerConfigValidateTest.ReplayBudgetPastInt32IsRejected") {
    // A replayable window of 1.5 * 2^30 tokens: a hit chunk needs replay plus
    // a window, 3 * 2^30 tokens, which no int32 budget holds.
    SchedulerConfig config = MakeValidConfig();
    CacheGroupConfig swa;
    swa.group_id = "swa";
    swa.block_granularity = 64;
    swa.total_pages = config.device_allocator.total_pages;
    swa.attn_kind = AttnKind::kSlidingWindow;
    swa.sliding_window_tokens = 3 << 29;
    swa.replayable = true;
    config.cache_groups.push_back(swa);
    config.max_scheduled_tokens = std::numeric_limits<std::int32_t>::max();
    CHECK_THROWS_AS(WithHostPackingFromDevice(config).Validate(), std::invalid_argument);
}

TEST_CASE("SchedulerConfigValidateTest.ReplayNeedsBudgetForAWindowOnEveryRole") {
    SchedulerConfig config = MakeValidConfig();
    CacheGroupConfig swa;
    swa.group_id = "swa";
    swa.block_granularity = 64;
    swa.total_pages = config.device_allocator.total_pages;
    swa.attn_kind = AttnKind::kSlidingWindow;
    swa.sliding_window_tokens = 128;
    swa.replayable = true;
    config.cache_groups.push_back(swa);
    // P = 128 = W: the hit chunk needs W plus max(W, P) = 256 tokens of budget.
    config.max_scheduled_tokens = 255;
    {
        INFO("a hit chunk needs replay plus a window or page");
        CHECK_THROWS_AS(WithHostPackingFromDevice(config).Validate(), std::invalid_argument);
    }
    config.max_scheduled_tokens = 256;
    CHECK_NOTHROW(WithHostPackingFromDevice(config).Validate());
    // A window smaller than the prefix page still needs replay plus a page:
    // W = 2 leaves 6 of an 8-token budget, which no page-aligned chunk fits.
    SchedulerConfig small = config;
    small.cache_groups[1].sliding_window_tokens = 2;
    small.max_scheduled_tokens = 129;
    CHECK_THROWS_AS(WithHostPackingFromDevice(small).Validate(), std::invalid_argument);
    small.max_scheduled_tokens = 130;
    CHECK_NOTHROW(WithHostPackingFromDevice(small).Validate());

    // A State group beside a replayable one adds no rule of its own: chunks
    // are cut by budget and the replay window alone.
    SchedulerConfig with_state = config;
    CacheGroupConfig state;
    state.group_id = "state";
    state.block_granularity = 0;
    state.total_pages = config.device_allocator.total_pages;
    state.attn_kind = AttnKind::kState;
    with_state.cache_groups.push_back(state);
    CHECK_NOTHROW(WithHostPackingFromDevice(with_state).Validate());

    // PD roles transfer a replayable group as any sliding window's retained
    // tail; the prefill role replays locally, the decode role never does.
    for (const Role role : {Role::kP, Role::kD}) {
        SchedulerConfig pd = config;
        pd.role = role;
        for (CacheGroupConfig& group : pd.cache_groups) {
            group.transfer_policy = CacheTransferPolicy::FullSuffix;
        }
        SetTestSnapshotPool(pd);
        CHECK_NOTHROW(WithHostPackingFromDevice(pd).Validate());
    }
}

TEST_CASE("SchedulerConfigValidateTest.StateCheckpointInForwardRequiresPrefixCaching") {
    // The checkpoint only pays off through a prefix hit on it; without prefix
    // caching it would hold a State block for nothing.
    SchedulerConfig config = MakeValidConfig();
    config.state_checkpoint_in_forward = true;
    CHECK_NOTHROW(WithHostPackingFromDevice(config).Validate());
    config.disable_prefix_cache = true;
    CHECK_THROWS_AS(WithHostPackingFromDevice(config).Validate(), std::invalid_argument);
    config.state_checkpoint_in_forward = false;
    CHECK_NOTHROW(WithHostPackingFromDevice(config).Validate());

    // The D role computes no prompt, so it takes the flag without prefix
    // caching (PD launchers share one argument list between the roles); the
    // P role still refuses it.
    for (const Role role : {Role::kP, Role::kD}) {
        SchedulerConfig pd = MakeValidConfig();
        pd.role = role;
        for (CacheGroupConfig& group : pd.cache_groups) {
            group.transfer_policy = CacheTransferPolicy::FullSuffix;
        }
        SetTestSnapshotPool(pd);
        pd.disable_prefix_cache = true;
        CHECK_NOTHROW(WithHostPackingFromDevice(pd).Validate());
        pd.state_checkpoint_in_forward = true;
        if (role == Role::kD) {
            CHECK_NOTHROW(WithHostPackingFromDevice(pd).Validate());
        } else {
            CHECK_THROWS_AS(WithHostPackingFromDevice(pd).Validate(), std::invalid_argument);
        }
    }
}

TEST_CASE("SchedulerConfigValidateTest.DroppingShortPromptEndsTakesThePRoleAndTheInForwardCheckpoint") {
    // The drop extends the dead checkpoints the in-forward checkpoint skips,
    // at the P role's finish; the other roles refuse it instead of ignoring it.
    for (const Role role : {Role::kFused, Role::kP, Role::kD}) {
        INFO(static_cast<int>(role));
        SchedulerConfig config = MakeValidConfig();
        config.role = role;
        if (role != Role::kFused) {
            for (CacheGroupConfig& group : config.cache_groups) {
                group.transfer_policy = CacheTransferPolicy::FullSuffix;
            }
        }
        SetTestSnapshotPool(config);
        config.drop_short_prompt_end_checkpoints = true;
        {
            INFO("without the in-forward checkpoint");
            CHECK_THROWS_AS(WithHostPackingFromDevice(config).Validate(), std::invalid_argument);
        }
        config.state_checkpoint_in_forward = true;
        if (role == Role::kP) {
            CHECK_NOTHROW(WithHostPackingFromDevice(config).Validate());
        } else {
            CHECK_THROWS_AS(WithHostPackingFromDevice(config).Validate(), std::invalid_argument);
        }
    }
}

TEST_CASE("SchedulerConfigValidateTest.SnapshotPoolAndRetractedSlotsAreStatedTogether") {
    // The pool is explicit on every role: 0 pages says nothing, the null page
    // alone says "never retract" (and takes no blob slots), anything above it
    // needs blob slots -- and the P role, which never retracts, takes neither.
    SchedulerConfig config = MakeValidConfig();
    config.snapshot_allocator.total_pages = 0;
    config.max_retracted_requests = 0;
    CHECK_THROWS_AS(WithHostPackingFromDevice(config).Validate(), std::invalid_argument);
    config.snapshot_allocator.total_pages = 1;
    CHECK_NOTHROW(WithHostPackingFromDevice(config).Validate());
    config.max_retracted_requests = 4;
    {
        INFO("slots without a pool");
        CHECK_THROWS_AS(WithHostPackingFromDevice(config).Validate(), std::invalid_argument);
    }
    config.snapshot_allocator.total_pages = 16;
    CHECK_NOTHROW(WithHostPackingFromDevice(config).Validate());
    config.max_retracted_requests = 0;
    {
        INFO("a pool without slots");
        CHECK_THROWS_AS(WithHostPackingFromDevice(config).Validate(), std::invalid_argument);
    }
    config.max_retracted_requests = -1;
    CHECK_THROWS_AS(WithHostPackingFromDevice(config).Validate(), std::invalid_argument);

    config.max_retracted_requests = 4;
    config.role = Role::kP;
    config.cache_groups[0].transfer_policy = CacheTransferPolicy::FullSuffix;
    {
        INFO("the P role never retracts");
        CHECK_THROWS_AS(WithHostPackingFromDevice(config).Validate(), std::invalid_argument);
    }
    config.snapshot_allocator.total_pages = 1;
    config.max_retracted_requests = 0;
    CHECK_NOTHROW(WithHostPackingFromDevice(config).Validate());
}

TEST_CASE("SchedulerConfigValidateTest.ForcedRetractionRequiresASnapshotPool") {
    // The knob retracts through the capacity path, which images the victim:
    // with the null page alone there is nowhere to put the image.
    SchedulerConfig config = MakeValidConfig();
    config.snapshot_allocator.total_pages = 1;
    config.max_retracted_requests = 0;
    for (const std::int32_t interval : {3, -3}) {
        config.debug_force_retraction_interval = interval;
        {
            INFO("interval " << interval << " without a pool");
            CHECK_THROWS_AS(WithHostPackingFromDevice(config).Validate(), std::invalid_argument);
        }
    }
    config.snapshot_allocator.total_pages = 16;
    config.max_retracted_requests = 4;
    CHECK_NOTHROW(WithHostPackingFromDevice(config).Validate());
    config.debug_force_retraction_interval = 0;
    CHECK_NOTHROW(WithHostPackingFromDevice(config).Validate());
}

TEST_CASE("SchedulerConfigValidateTest.ForcedRetractionIntervalHasAnInt32Magnitude") {
    // Its magnitude is the period in plans; INT32_MIN has none in int32.
    SchedulerConfig config = MakeValidConfig();
    for (const std::int32_t interval :
         {std::numeric_limits<std::int32_t>::max(), -std::numeric_limits<std::int32_t>::max()}) {
        config.debug_force_retraction_interval = interval;
        {
            INFO(interval);
            CHECK_NOTHROW(WithHostPackingFromDevice(config).Validate());
        }
    }
    config.debug_force_retraction_interval = std::numeric_limits<std::int32_t>::min();
    CHECK_THROWS_AS(WithHostPackingFromDevice(config).Validate(), std::invalid_argument);
}

TEST_CASE("SchedulerConfigValidateTest.RejectsANegativeHostPageCount") {
    // 0 and the null page alone both mean no Host pool.
    SchedulerConfig config = MakeValidConfig();
    for (const std::int32_t pages : {0, 1}) {
        config.host_allocator.total_pages = pages;
        {
            INFO(pages);
            CHECK_NOTHROW(WithHostPackingFromDevice(config).Validate());
        }
    }
    for (const std::int32_t pages : {-1, std::numeric_limits<std::int32_t>::min()}) {
        config.host_allocator.total_pages = pages;
        {
            INFO(pages);
            CHECK_THROWS_AS(WithHostPackingFromDevice(config).Validate(), std::invalid_argument);
        }
    }
}

TEST_CASE("SchedulerConfigValidateTest.RetractionDiagnosticsNameTheServerArgs") {
    // The runtime surfaces these messages verbatim at startup, so each one
    // names the server arg the operator has to change.
    SchedulerConfig config = MakeValidConfig();
    config.snapshot_allocator.total_pages = 16;
    config.max_retracted_requests = 0;
    try {
        WithHostPackingFromDevice(config).Validate();
        FAIL("a pool without slots must be rejected");
    } catch (const std::invalid_argument& error) {
        {
            INFO(error.what());
            CHECK(std::string(error.what()).find("--retraction-snapshot-max-requests") != std::string::npos);
        }
        {
            INFO(error.what());
            CHECK(std::string(error.what()).find("--retraction-snapshot-host-gb") != std::string::npos);
        }
    }
    config.snapshot_allocator.total_pages = 1;
    config.debug_force_retraction_interval = 2;
    try {
        WithHostPackingFromDevice(config).Validate();
        FAIL("the knob without a pool must be rejected");
    } catch (const std::invalid_argument& error) {
        {
            INFO(error.what());
            CHECK(std::string(error.what()).find("--debug-force-retraction-interval") != std::string::npos);
        }
    }
}

TEST_CASE("SchedulerConfigValidateTest.L3StorageAcceptsCyclicOwnerGroups") {
    SchedulerConfig config = MakeValidConfig();
    config.host_allocator.total_pages = 32;
    config.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
    config.enable_l3_storage = true;
    config.storage_config = StorageConfig{
        8, 32, 4, 32, 16, 2, 100, 100, StoragePressure{8, 1048576, 1000}, StoragePressure{4, 524288, 500}};
    config.cache_groups[0].cache_blocks_per_lcm_block = 2;
    config.cache_groups[0].shard_count = 2;
    CHECK_NOTHROW(WithHostPackingFromDevice(config).Validate());
    config.cache_groups[0].shard_count = 1;
    CHECK_NOTHROW(WithHostPackingFromDevice(config).Validate());
}

// Credits count Host blocks in any group, up to the parents times the densest
// packing: a hybrid model's GET holds every KV page under its checkpoint.
TEST_CASE("SchedulerConfigValidateTest.L3HostCreditsCountBlocksOfTheDensestGroup") {
    SchedulerConfig config = MakeValidConfig();
    config.host_allocator.total_pages = 9;
    config.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
    config.enable_l3_storage = true;
    config.cache_groups[0].cache_blocks_per_lcm_block = 4;
    config = WithHostPackingFromDevice(config);
    REQUIRE(config.HostBlockCapacity() == 8 * 4);
    const auto credits = [](std::int32_t blocks) {
        return StorageConfig{
            8, 32, blocks, 32, 16, 2, 100, 100, StoragePressure{8, 1048576, 1000}, StoragePressure{4, 524288, 500}};
    };
    config.storage_config = credits(32);
    {
        INFO("more credits than parents");
        CHECK_NOTHROW(config.Validate());
    }
    config.storage_config = credits(33);
    {
        INFO("more credits than Host blocks");
        CHECK_THROWS_AS(config.Validate(), std::invalid_argument);
    }
}

TEST_CASE("SchedulerConfigValidateTest.AHostCacheRequiresAnExplicitWritePolicy") {
    // What feeds Host L2 is a cache policy, so a Host tier states it on every
    // role; without a Host tier (the null page alone, or disabled) there is
    // nothing to feed and the policy may stay unspecified.
    for (const Role role : {Role::kFused, Role::kP, Role::kD}) {
        INFO(static_cast<int>(role));
        SchedulerConfig config = MakeValidConfig();
        config.role = role;
        if (role != Role::kFused) {
            config.cache_groups[0].transfer_policy = CacheTransferPolicy::FullSuffix;
        }
        SetTestSnapshotPool(config);
        config.host_allocator.total_pages = 1;
        CHECK_NOTHROW(WithHostPackingFromDevice(config).Validate());
        config.host_allocator.total_pages = 2;
        ExpectRejectedNamingGroup(config, "explicit host_write_policy");
        config.disable_l2_cache = true;
        CHECK_NOTHROW(WithHostPackingFromDevice(config).Validate());
        config.disable_l2_cache = false;
        config.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        CHECK_NOTHROW(WithHostPackingFromDevice(config).Validate());
    }
}

// Write-back runs on every role (which parallel layouts run it is the
// runtime's to decide): it needs a Host tier, takes a sharded group and the
// fused role's snapshot pool, and supports cached and replayable windows.
// It refuses L3 and more groups than the 64 bits that mark a
// hash's written-back groups.
TEST_CASE("SchedulerConfigValidateTest.WriteBackOnEveryRole") {
    const auto prefill = [] {
        SchedulerConfig config = MakeValidConfig();
        config.role = Role::kP;
        config.cache_groups[0].transfer_policy = CacheTransferPolicy::FullSuffix;
        SetTestSnapshotPool(config);
        config.host_allocator.total_pages = 2;
        config.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
        return config;
    };
    CHECK_NOTHROW(WithHostPackingFromDevice(prefill()).Validate());
    SchedulerConfig no_host = prefill();
    no_host.host_allocator.total_pages = 1;
    ExpectRejectedNamingGroup(no_host, "requires a Host L2 cache");
    SchedulerConfig disabled_host = prefill();
    disabled_host.disable_l2_cache = true;
    ExpectRejectedNamingGroup(disabled_host, "requires a Host L2 cache");
    SchedulerConfig fused = prefill();
    fused.role = Role::kFused;
    SetTestSnapshotPool(fused);
    REQUIRE(fused.HasSnapshotPool());
    CHECK_NOTHROW(WithHostPackingFromDevice(fused).Validate());
    CHECK_NOTHROW(Scheduler{WithHostPackingFromDevice(fused)});
    SchedulerConfig decode = prefill();
    decode.role = Role::kD;
    SetTestSnapshotPool(decode);
    CHECK_NOTHROW(WithHostPackingFromDevice(decode).Validate());
    CHECK_NOTHROW(Scheduler{WithHostPackingFromDevice(decode)});
    SchedulerConfig l3 = prefill();
    l3.enable_l3_storage = true;
    l3.storage_config = StorageConfig{4, 16, 1, 16, 32, 2, 100, 100, {8, 1048576, 1000}, {4, 524288, 500}};
    ExpectRejectedNamingGroup(l3, "excludes L3 storage");
    SchedulerConfig sharded = prefill();
    sharded.cache_groups[0].cache_blocks_per_lcm_block = 2;
    sharded.cache_groups[0].shard_count = 2;
    CHECK_NOTHROW(WithHostPackingFromDevice(sharded).Validate());
    CHECK_NOTHROW(Scheduler{WithHostPackingFromDevice(sharded)});

    // Both cached and replayable sliding windows share the write-back path.
    for (const bool replayable : {false, true}) {
        INFO(replayable);
        SchedulerConfig sliding = prefill();
        CacheGroupConfig swa = sliding.cache_groups[0];
        swa.group_id = "swa";
        swa.attn_kind = AttnKind::kSlidingWindow;
        swa.sliding_window_tokens = 128;
        swa.replayable = replayable;
        sliding.cache_groups.push_back(swa);
        sliding.max_scheduled_tokens = 256;
        sliding.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        {
            INFO("write-through takes it");
            CHECK_NOTHROW(WithHostPackingFromDevice(sliding).Validate());
        }
        sliding.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
        CHECK_NOTHROW(Scheduler{WithHostPackingFromDevice(sliding)});
    }

    // 64 groups construct a write-back scheduler; a 65th is refused before
    // any pool or the cache coordinator is built.
    SchedulerConfig wide = prefill();
    for (std::int32_t i = 1; i < 64; ++i) {
        CacheGroupConfig group = wide.cache_groups[0];
        group.group_id = "full" + std::to_string(i);
        wide.cache_groups.push_back(group);
    }
    CHECK_NOTHROW(Scheduler{WithHostPackingFromDevice(wide)});
    CacheGroupConfig last = wide.cache_groups[0];
    last.group_id = "full64";
    wide.cache_groups.push_back(last);
    ExpectRejectedNamingGroup(wide, "at most 64 cache groups");
    CHECK_THROWS_AS(Scheduler{WithHostPackingFromDevice(wide)}, std::invalid_argument);
    wide.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
    {
        INFO("write-through keeps no bit per group");
        CHECK_NOTHROW(WithHostPackingFromDevice(wide).Validate());
    }
}

TEST_CASE("SchedulerConfigValidateTest.CacheGroupConfigRejectsNonPositivePacking") {
    CacheGroupConfig group;
    group.group_id = "full";
    group.block_granularity = 1;
    group.total_pages = 2;

    group.cache_blocks_per_lcm_block = 0;
    CHECK_THROWS_AS(group.Validate(), std::invalid_argument);

    group.cache_blocks_per_lcm_block = -1;
    CHECK_THROWS_AS(group.Validate(), std::invalid_argument);
}

// The page ids a forward batch exports for a request's tables
// (GroupAllocator::BlockTablePageIds): one per slot, in slot order.

TEST_CASE("BlockTablePageIdsExport.EveryLiveSlotGetsAPositiveId") {
    BlockPool pool(/*num_lcm_blocks=*/32, {1, 1});
    CacheCoordinator coordinator = MakeTwoGroup(pool);
    std::vector<BlockTable> tables(coordinator.NumGroups());
    // 6 tokens, prefix_granularity 2 -> 3 pages per group.
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/6));

    for (std::int32_t group = 0; group < coordinator.NumGroups(); ++group) {
        const std::vector<std::int32_t> ids = coordinator.Allocator(group).BlockTablePageIds(tables[group]);
        {
            INFO(group);
            REQUIRE(ids.size() == 3u);
        }
        for (const std::int32_t id : ids) {
            {
                INFO(group);
                CHECK(id > 0);
            }
        }
    }
}

TEST_CASE("BlockTablePageIdsExport.ASlidOutSlotExportsAsANullHole") {
    BlockPool pool(/*num_lcm_blocks=*/32, {1, 1});
    CacheCoordinator coordinator = MakeTwoGroup(pool);
    std::vector<BlockTable> tables(coordinator.NumGroups());
    // Window = 4 tokens = 2 pages, so 8 tokens leave earlier pages out of window.
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/8));  // 4 pages/group
    coordinator.ReclaimExpired(tables, /*num_computed_tokens=*/8);

    for (const std::int32_t id : coordinator.Allocator(0).BlockTablePageIds(tables[0])) {
        CHECK(id > 0);
    }
    const std::vector<std::int32_t> swa = coordinator.Allocator(1).BlockTablePageIds(tables[1]);
    {
        INFO("the table never shrinks");
        REQUIRE(swa.size() == 4u);
    }
    {
        INFO("a reclaimed slot keeps its place as a null hole");
        CHECK(swa.front() == 0);
    }
    CHECK(swa.back() > 0);
}

TEST_CASE("BlockTablePageIdsExport.AFreshTableExportsNothing") {
    BlockPool pool(/*num_lcm_blocks=*/32, {1, 1});
    CacheCoordinator coordinator = MakeTwoGroup(pool);
    std::vector<BlockTable> tables(coordinator.NumGroups());

    CHECK(coordinator.Allocator(0).BlockTablePageIds(tables[0]).empty());
    CHECK(coordinator.Allocator(1).BlockTablePageIds(tables[1]).empty());
}

TEST_CASE("BlockTablePageIdsExport.ChildSlotsWithinOneParentHaveDistinctKernelPageIds") {
    BlockPool pool(/*num_lcm_blocks=*/4, {2});
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 2, .block_granularity = 2},
    };
    CacheCoordinator coordinator = MakeCoordinator(specs, /*prefix_granularity=*/2, pool, /*enable_l3_storage=*/false,
                                                   /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                                                   /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(coordinator.NumGroups());
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/4));

    const std::vector<std::int32_t> parent_ids = BlockTableLcmBlockIds(tables[0]);
    REQUIRE(parent_ids.size() == 2u);
    CHECK(parent_ids[0] == parent_ids[1]);

    const std::vector<std::int32_t> ids = coordinator.Allocator(0).BlockTablePageIds(tables[0]);
    CHECK(ids == (std::vector<std::int32_t>{1, 2}));
    CHECK(ids != parent_ids);
}

// A table resolves a block's page id when the block enters a slot; the
// export copies those ids, so every write must leave them current.

TEST_CASE("BlockTablePageIdsExport.AStateTableExportsTheBlocksOfEachStep") {
    BlockPool pool(/*num_lcm_blocks=*/4, {1});
    GroupAllocator allocator(/*cache_blocks_per_lcm_block=*/1, /*group_id=*/0, /*shard_count=*/1,
                             /*kept_head_blocks=*/0);
    BlockTable table;
    allocator.ShapeStateTable(table, CacheBlockRef{});
    CHECK(allocator.BlockTablePageIds(table) == (std::vector<std::int32_t>{0, 0}));
    CacheBlockRef input = pool.AcquireBlock(0);
    REQUIRE(static_cast<bool>(input));
    allocator.InstallStateInput(table, std::move(input));
    REQUIRE(allocator.AcquireStateLive(pool, table));
    const std::vector<std::int32_t> first = allocator.BlockTablePageIds(table);
    CHECK(first == (std::vector<std::int32_t>{allocator.ResolveCacheBlockId(*table.Blocks()[0]),
                                              allocator.ResolveCacheBlockId(*table.Blocks()[1])}));

    allocator.ReleaseStateInput(table);
    allocator.RotateState(table);
    {
        INFO("the block the last step wrote is the next step's input");
        CHECK(allocator.BlockTablePageIds(table) == (std::vector<std::int32_t>{first[1], 0}));
    }
    REQUIRE(allocator.AcquireStateLive(pool, table));
    CHECK(allocator.BlockTablePageIds(table) ==
          (std::vector<std::int32_t>{first[1], allocator.ResolveCacheBlockId(*table.Blocks()[1])}));
}

TEST_CASE("BlockTablePageIdsExport.ASwappedSlotExportsTheFreshBlock") {
    BlockPool pool(/*num_lcm_blocks=*/4, {1});
    GroupAllocator allocator(/*cache_blocks_per_lcm_block=*/1, /*group_id=*/0, /*shard_count=*/1,
                             /*kept_head_blocks=*/0);
    BlockTable table = BlockTable::FromBlocks(/*group_id=*/0, pool.AcquireBlocks(0, 2), /*available_tokens=*/0);
    const std::vector<std::int32_t> before = allocator.BlockTablePageIds(table);

    const CacheBlockRef replaced =
        allocator.SwapInFreshBlock(pool, table, /*slot=*/1, /*available_tokens=*/0, /*destination=*/std::nullopt);

    REQUIRE(replaced);
    CHECK(allocator.ResolveCacheBlockId(*replaced) == before[1]);
    const std::vector<std::int32_t> after = allocator.BlockTablePageIds(table);
    CHECK(after == (std::vector<std::int32_t>{before[0], allocator.ResolveCacheBlockId(*table.Blocks()[1])}));
    CHECK(after[1] != before[1]);
}

// The decode role's probe leaves a tail inside the first block unclaimed: the
// claimed table opens with a hole, which counts as released until the
// admission fills it with the block the peer writes the tail into.
TEST_CASE("BlockTablePageIdsExport.AFilledLeadingHoleExportsItsBlock") {
    BlockPool pool(/*num_lcm_blocks=*/4, {1});
    GroupAllocator allocator(/*cache_blocks_per_lcm_block=*/1, /*group_id=*/0, /*shard_count=*/1,
                             /*kept_head_blocks=*/0);
    BlockTable table;
    PrefixMatch hit;
    hit.blocks.emplace_back();
    allocator.ClaimHitBlocks(table, std::move(hit));
    REQUIRE(allocator.BlockTablePageIds(table) == (std::vector<std::int32_t>{0}));

    const CacheBlockRef replaced =
        allocator.SwapInFreshBlock(pool, table, /*slot=*/0, /*available_tokens=*/2, /*destination=*/std::nullopt);

    CHECK_FALSE(replaced);
    CHECK(table.ReclaimedPrefixBlocks() == 0);
    CHECK(allocator.BlockTablePageIds(table) ==
          (std::vector<std::int32_t>{allocator.ResolveCacheBlockId(*table.Blocks()[0])}));
}

TEST_CASE("BlockTablePageIdsExport.AHostExtensionExportsItsDeviceDestinations") {
    BlockPool device(/*num_lcm_blocks=*/4, {1});
    BlockPool host(/*num_lcm_blocks=*/4, {1});
    GroupAllocator allocator(/*cache_blocks_per_lcm_block=*/1, /*group_id=*/0, /*shard_count=*/1,
                             /*kept_head_blocks=*/0);
    BlockTable table = BlockTable::FromBlocks(/*group_id=*/0, device.AcquireBlocks(0, 1), /*available_tokens=*/0);
    std::vector<CacheBlockRef> host_blocks;
    host_blocks.push_back(host.AcquireBlock(0));
    host_blocks.emplace_back();
    std::vector<BlockTransfer> loads;

    allocator.AppendHostExtension(device, table, std::move(host_blocks), loads, /*tail_available_tokens=*/0);

    REQUIRE(loads.size() == 1u);
    {
        INFO("a Host hit's slot names its Device destination, a hole stays page 0");
        CHECK(allocator.BlockTablePageIds(table) ==
              (std::vector<std::int32_t>{allocator.ResolveCacheBlockId(*table.Blocks()[0]),
                                         allocator.ResolveCacheBlockId(*loads[0].destination), 0}));
    }
}

TEST_CASE("BlockTablePageIdsExport.ResolvesEachGroupsPackingRecipe") {
    BlockPool pool(/*num_lcm_blocks=*/16, {2, 1});
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 2, .block_granularity = 2},
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
    };
    CacheCoordinator coordinator = MakeCoordinator(specs, /*prefix_granularity=*/2, pool, /*enable_l3_storage=*/false,
                                                   /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                                                   /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(coordinator.NumGroups());
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/4));

    REQUIRE(tables[0].NumBlocks() == 2);
    REQUIRE(tables[1].NumBlocks() == 2);
    CHECK(coordinator.Allocator(0).BlockTablePageIds(tables[0]) ==
          (std::vector<std::int32_t>{
              coordinator.Allocator(0).ResolveDeviceCacheBlockId(tables[0].Blocks()[0]->Location()),
              coordinator.Allocator(0).ResolveDeviceCacheBlockId(tables[0].Blocks()[1]->Location()),
          }));
    CHECK(coordinator.Allocator(1).BlockTablePageIds(tables[1]) ==
          (std::vector<std::int32_t>{
              coordinator.Allocator(1).ResolveDeviceCacheBlockId(tables[1].Blocks()[0]->Location()),
              coordinator.Allocator(1).ResolveDeviceCacheBlockId(tables[1].Blocks()[1]->Location()),
          }));
}

}  // namespace
}  // namespace tokenspeed::test
