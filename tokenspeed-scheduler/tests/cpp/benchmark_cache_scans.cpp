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

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory_resource>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "cache/core/block_placement_demand.h"
#include "cache/core/block_pool.h"
#include "cache/core/block_table.h"
#include "cache/coordinator/cache_coordinator.h"
#include "cache/coordinator/parent_fit_eviction.h"
#include "cache/coordinator/tier_eviction_planner.h"
#include "cache/prefix/prefix_hasher.h"
#include "prefix_hash_text.h"
#include "cache/prefix/prefix_index.h"
#include "cache/tier/transfer_manager.h"
#include "cache_test_access.h"

namespace tokenspeed {
namespace {

constexpr std::int32_t kDemand = 4;
constexpr std::int32_t kPacking = 4;
constexpr std::array<std::int32_t, 3> kPoolSizes{1000, 10000, 100000};
constexpr std::array<std::int32_t, 4> kHostPoolSizes{1000, 10000, 100000, 1000000};
constexpr std::int32_t kRepeats = 5;

std::uint64_t ConsumeLocations(const std::vector<CacheBlockRef>& blocks) {
    std::uint64_t checksum = 0;
    for (const CacheBlockRef& block : blocks) {
        const CacheBlockLocation location = block->Location();
        checksum += static_cast<std::uint64_t>(location.lcm_block_id) * 17U +
                    static_cast<std::uint64_t>(location.slot_index + 1);
    }
    return checksum;
}

std::uint64_t ConsumeLocations(const std::vector<PrefixCacheIndex::EvictionCandidate>& candidates) {
    std::uint64_t checksum = 0;
    for (const PrefixCacheIndex::EvictionCandidate& candidate : candidates) {
        checksum += static_cast<std::uint64_t>(candidate.location.lcm_block_id) * 17U +
                    static_cast<std::uint64_t>(candidate.location.slot_index + 1);
    }
    return checksum;
}

template <typename Operation>
void Measure(const char* workload, std::int32_t pool_size, std::int32_t demand, std::int32_t iterations,
             Operation&& operation) {
    std::array<double, kRepeats> timings{};
    std::uint64_t checksum = 0;
    for (std::int32_t repeat = 0; repeat < kRepeats; ++repeat) {
        std::uint64_t repeat_checksum = 0;
        const auto begin = std::chrono::steady_clock::now();
        for (std::int32_t iteration = 0; iteration < iterations; ++iteration) {
            repeat_checksum += operation();
        }
        const auto end = std::chrono::steady_clock::now();
        timings[static_cast<std::size_t>(repeat)] =
            std::chrono::duration<double, std::nano>(end - begin).count() / iterations;
        checksum += repeat_checksum;
    }
    std::ranges::sort(timings);
    std::cout << workload << ',' << pool_size << ',' << demand << ',' << iterations << ',' << timings[kRepeats / 2]
              << ',' << checksum << '\n';
}

std::int32_t IterationsFor(std::int32_t pool_size) {
    return pool_size <= 1000 ? 10000 : (pool_size <= 10000 ? 3000 : 1000);
}

void MeasureAcquireBlocksPackingOne(std::int32_t pool_size, std::int32_t iterations) {
    BlockPool pool(pool_size, {1});
    Measure("acquire_blocks_packing_1", pool_size, kDemand, iterations, [&] {
        std::vector<CacheBlockRef> blocks = pool.AcquireBlocks(/*group_id=*/0, /*num=*/kDemand);
        const std::uint64_t checksum = ConsumeLocations(blocks);
        blocks.clear();
        return checksum;
    });
}

std::vector<CacheBlockRef> MakeOneHolePerParent(BlockPool& pool, std::int32_t pool_size) {
    std::vector<CacheBlockRef> retained = pool.AcquireBlocks(/*group_id=*/0, /*num=*/pool_size * kPacking);
    if (static_cast<std::int32_t>(retained.size()) != pool_size * kPacking) {
        std::abort();
    }
    for (std::int32_t i = kPacking - 1; i < pool_size * kPacking; i += kPacking) {
        retained[static_cast<std::size_t>(i)].reset();
    }
    return retained;
}

void MeasureFragmentedAllocations(std::int32_t pool_size, std::int32_t iterations) {
    BlockPool pool(pool_size, {kPacking});
    std::vector<CacheBlockRef> retained = MakeOneHolePerParent(pool, pool_size);
    Measure("acquire_blocks_packing_4_one_hole_per_parent", pool_size, kDemand, iterations, [&] {
        std::vector<CacheBlockRef> blocks = pool.AcquireBlocks(/*group_id=*/0, /*num=*/kDemand);
        const std::uint64_t checksum = ConsumeLocations(blocks);
        blocks.clear();
        return checksum;
    });
}

void MeasureFullAllocations(std::int32_t pool_size, std::int32_t iterations) {
    BlockPool pool(pool_size + kDemand, {kPacking});
    std::vector<CacheBlockRef> retained = pool.AcquireBlocks(/*group_id=*/0, /*num=*/pool_size * kPacking);
    Measure("acquire_blocks_packing_4_full_parents", pool_size, kDemand, iterations, [&] {
        std::vector<CacheBlockRef> blocks = pool.AcquireBlocks(/*group_id=*/0, /*num=*/kDemand);
        const std::uint64_t checksum = ConsumeLocations(blocks);
        blocks.clear();
        return checksum;
    });
}

void MeasureLargeBatchControlMaintenance(std::int32_t pool_size, std::int32_t iterations) {
    const std::int32_t demand = std::min<std::int32_t>(512, pool_size);
    BlockPool pool(pool_size, {kPacking});
    std::vector<CacheBlockRef> retained = MakeOneHolePerParent(pool, pool_size);
    Measure("acquire_blocks_packing_4_large_batch_one_hole_per_parent", pool_size, demand, iterations, [&] {
        std::vector<CacheBlockRef> blocks = pool.AcquireBlocks(/*group_id=*/0, /*num=*/demand);
        const std::uint64_t checksum = ConsumeLocations(blocks);
        blocks.clear();
        return checksum;
    });
}

void MeasureHostStyleAcquire(std::int32_t pool_size, std::int32_t iterations) {
    BlockPool pool(pool_size, {kPacking});
    std::vector<CacheBlockRef> retained = MakeOneHolePerParent(pool, pool_size);
    const std::array<std::int32_t, kDemand> buckets{0, 0, 0, 0};
    Measure("acquire_in_buckets_one_hole_per_parent", pool_size, kDemand, iterations, [&] {
        std::vector<CacheBlockRef> blocks = pool.AcquireBlocksInBuckets(/*group_id=*/0, buckets);
        const std::uint64_t checksum = ConsumeLocations(blocks);
        blocks.clear();
        return checksum;
    });
}

void MeasureEvictableCandidates(std::int32_t pool_size, std::int32_t iterations) {
    BlockPool pool(pool_size, {1});
    PrefixCacheIndex index(/*group_id=*/0);
    std::vector<CacheBlockRef> blocks = pool.AcquireBlocks(/*group_id=*/0, /*num=*/pool_size);
    if (static_cast<std::int32_t>(blocks.size()) != pool_size) {
        std::abort();
    }
    for (std::int32_t i = 0; i < pool_size; ++i) {
        index.Register(pool, blocks[static_cast<std::size_t>(i)],
                       CacheKey{.group_id = 0, .content_hash = ContentHash{std::to_string(i)}, .page_offset = 0},
                       /*access_epoch=*/static_cast<std::uint64_t>(i), /*logical_block_index=*/-1,
                       CacheBoundaryKind::kChunk, /*newly_cached=*/nullptr, /*session=*/nullptr);
    }
    blocks.clear();
    Measure("evictable_candidates", pool_size, pool_size, iterations,
            [&] { return ConsumeLocations(index.EvictableCandidates(pool)); });
}

CacheCoordinator MakeAdmissionCoordinator(BlockPool& pool) {
    const std::array specs{
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
    };
    return MakeCoordinator(specs, /*prefix_granularity=*/4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr,
                           /*disk_pool=*/nullptr,
                           /*snapshot_pool=*/nullptr,
                           /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                           /*checkpoint_retention_requests=*/0);
}

void FillAdmissionCache(CacheCoordinator& coordinator, BlockPool& pool, std::int32_t pool_size) {
    for (std::int32_t i = 0; i < pool_size; ++i) {
        CacheBlockRef block = pool.AcquireBlock(/*group_id=*/0);
        if (!block) {
            std::abort();
        }
        coordinator.GroupPrefixIndex(0).Register(
            pool, block,
            CacheKey{
                .group_id = 0, .content_hash = ContentHash{"admission-cache-" + std::to_string(i)}, .page_offset = 0},
            /*access_epoch=*/static_cast<std::uint64_t>(i) + 1, /*logical_block_index=*/-1, CacheBoundaryKind::kChunk,
            /*newly_cached=*/nullptr, /*session=*/nullptr);
    }
}

void MeasureAdmission(std::int32_t pool_size, std::int32_t iterations, bool measure_no_demand,
                      bool measure_evict_and_restore) {
    BlockPool pool(pool_size, {1});
    CacheCoordinator coordinator = MakeAdmissionCoordinator(pool);
    FillAdmissionCache(coordinator, pool, pool_size);
    BlockTable table;
    if (measure_no_demand) {
        std::array<GroupDemand, 1> no_demand{GroupDemand{.table = &table}};
        Measure("admit_no_demand_cached_pool", pool_size, 0, iterations, [&] {
            const AdmissionOutcome outcome = coordinator.Admit(
                coordinator.Prober().ProbePrefix({}), no_demand, RequestProgress{}, /*copy_in_blocks=*/{},
                /*copy_in_point=*/std::nullopt,
                /*request_access_epoch=*/std::nullopt, /*session_id=*/{}, /*cache_group_id=*/{});
            const auto* result = std::get_if<AdmissionResult>(&outcome);
            if (result == nullptr) {
                std::abort();
            }
            return result->access_epoch;
        });
    }

    if (measure_evict_and_restore) {
        std::array<GroupDemand, 1> demand{GroupDemand{.table = &table, .extent = DenseGrowth{4}}};
        std::uint64_t next_key = static_cast<std::uint64_t>(pool_size);
        Measure("admit_small_demand_evict_and_restore", pool_size, 1, iterations, [&] {
            const AdmissionOutcome outcome = coordinator.Admit(
                coordinator.Prober().ProbePrefix({}), demand, RequestProgress{}, /*copy_in_blocks=*/{},
                /*copy_in_point=*/std::nullopt,
                /*request_access_epoch=*/std::nullopt, /*session_id=*/{}, /*cache_group_id=*/{});
            const auto* result = std::get_if<AdmissionResult>(&outcome);
            if (result == nullptr) {
                std::abort();
            }
            std::uint64_t checksum = result->access_epoch;
            for (const std::vector<std::int32_t>& page_ids : result->new_page_ids) {
                for (std::int32_t page_id : page_ids) {
                    checksum += static_cast<std::uint64_t>(page_id);
                }
            }
            coordinator.Free(std::span{&table, std::size_t{1}});
            CacheBlockRef block = pool.AcquireBlock(/*group_id=*/0);
            if (!block) {
                std::abort();
            }
            ++next_key;
            coordinator.GroupPrefixIndex(0).Register(
                pool, block,
                CacheKey{.group_id = 0,
                         .content_hash = ContentHash{"admission-cache-" + std::to_string(next_key)},
                         .page_offset = 0},
                /*access_epoch=*/next_key, /*logical_block_index=*/-1, CacheBoundaryKind::kChunk,
                /*newly_cached=*/nullptr, /*session=*/nullptr);
            return checksum;
        });
    }
}

// Distinct request epochs with pinned cache entries force admission to inspect
// the entire index before rejecting. Setup and pins stay outside the timing.
void MeasurePinnedAdmission(std::int32_t pool_size, std::int32_t iterations) {
    BlockPool pool(pool_size, {1});
    CacheCoordinator coordinator = MakeAdmissionCoordinator(pool);
    std::vector<CacheBlockRef> pins = pool.AcquireBlocks(/*group_id=*/0, /*num=*/pool_size);
    for (std::int32_t i = 0; i < pool_size; ++i) {
        coordinator.GroupPrefixIndex(0).Register(
            pool, pins[static_cast<std::size_t>(i)],
            CacheKey{.group_id = 0, .content_hash = ContentHash{"pinned-" + std::to_string(i)}, .page_offset = 0},
            /*access_epoch=*/static_cast<std::uint64_t>(i) + 1, /*logical_block_index=*/-1, CacheBoundaryKind::kChunk,
            /*newly_cached=*/nullptr, /*session=*/nullptr);
    }
    BlockTable table;
    const std::array demand{GroupDemand{.table = &table, .extent = DenseGrowth{4}}};
    Measure("admit_small_demand_all_pinned", pool_size, 1, iterations, [&] {
        const AdmissionOutcome result =
            coordinator.Admit(coordinator.Prober().ProbePrefix({}), demand, RequestProgress{}, /*copy_in_blocks=*/{},
                              /*copy_in_point=*/std::nullopt, std::nullopt, /*session_id=*/{}, /*cache_group_id=*/{});
        if (std::holds_alternative<AdmissionResult>(result)) {
            std::abort();
        }
        return std::uint64_t{1};
    });
}

void MeasureAvailableLcmBlocks(std::int32_t pool_size, std::int32_t iterations) {
    BlockPool pool(pool_size, {1});
    CacheCoordinator coordinator = MakeAdmissionCoordinator(pool);
    FillAdmissionCache(coordinator, pool, pool_size);
    Measure("num_available_lcm_blocks_cached_pool", pool_size, pool_size, iterations,
            [&] { return static_cast<std::uint64_t>(coordinator.NumAvailableLcmBlocks()); });
}

// Every Host parent is cached, so the batch can only be served by evicting.
// Each iteration drops one cache entry and restores it, keeping the tier full.
void MeasureHostBlockAcquisition(std::int32_t pool_size, std::int32_t iterations) {
    BlockPool pool(/*num_lcm_blocks=*/1, {1});
    BlockPool host_pool(pool_size, {1});
    const std::array specs{
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
    };
    CacheCoordinator coordinator = MakeCoordinator(
        specs, /*prefix_granularity=*/4, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
        /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
        /*checkpoint_retention_requests=*/0);
    for (std::int32_t i = 0; i < pool_size; ++i) {
        CacheBlockRef block = host_pool.AcquireBlock(/*group_id=*/0);
        if (!block) {
            std::abort();
        }
        coordinator.GroupPrefixIndex(0).Register(
            host_pool, block,
            CacheKey{.group_id = 0, .content_hash = ContentHash{"host-cache-" + std::to_string(i)}, .page_offset = 0},
            /*access_epoch=*/static_cast<std::uint64_t>(i) + 1, /*logical_block_index=*/-1, CacheBoundaryKind::kChunk,
            /*newly_cached=*/nullptr, /*session=*/nullptr);
    }

    const std::array<std::uint32_t, 1> group_ids{0};
    const std::array<std::int32_t, 1> buckets{0};
    std::uint64_t next_key = static_cast<std::uint64_t>(pool_size);
    Measure("acquire_host_blocks_full_cache", pool_size, 1, iterations, [&] {
        HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostBlocks(group_ids, buckets);
        if (batch.stats.allocated != 1) {
            std::abort();
        }
        ++next_key;
        coordinator.Host().CacheHostBlock(
            batch.blocks.front(),
            CacheKey{
                .group_id = 0, .content_hash = ContentHash{"host-cache-" + std::to_string(next_key)}, .page_offset = 0},
            std::nullopt);
        return static_cast<std::uint64_t>(batch.stats.allocated);
    });
}

// Most parents are pinned, unpublished transfer destinations, so only one
// cached entry can be replaced. Isolate work unrelated to the candidate count.
void MeasureSparseHostBlockAcquisition(std::int32_t pool_size, std::int32_t iterations) {
    BlockPool pool(1, {1, 1});
    BlockPool host_pool(pool_size, {1, 1});
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/true,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    std::vector<CacheBlockRef> pins = host_pool.AcquireBlocks(0, pool_size - 1);
    CacheBlockRef cached = host_pool.AcquireBlock(1);
    coordinator.Host().CacheHostBlock(
        cached, CacheKey{.group_id = 1, .content_hash = ContentHash{"initial"}, .page_offset = 0}, std::nullopt);
    cached.reset();
    std::uint64_t next_key = 0;
    Measure("acquire_host_blocks_sparse_evictable", pool_size, 1, iterations, [&] {
        CacheBlockRef replacement = coordinator.Host().AcquireHostBlock(1, /*bucket=*/0);
        if (!replacement) {
            std::abort();
        }
        coordinator.Host().CacheHostBlock(
            replacement,
            CacheKey{.group_id = 1, .content_hash = ContentHash{std::to_string(++next_key)}, .page_offset = 0},
            std::nullopt);
        return static_cast<std::uint64_t>(replacement->Location().lcm_block_id);
    });
}

// Both groups replace entries in a full cache, requiring parent aggregation
// even though the single-group case can omit its own parents entirely.
void MeasureMultiGroupHostBlockAcquisition(std::int32_t pool_size, std::int32_t iterations) {
    BlockPool pool(1, {1, 1});
    BlockPool host_pool(pool_size, {1, 1});
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/true,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    for (std::int32_t i = 0; i < pool_size; ++i) {
        const auto group_id = static_cast<std::uint32_t>(i % 2);
        CacheBlockRef block = host_pool.AcquireBlock(group_id);
        coordinator.Host().CacheHostBlock(
            block, CacheKey{.group_id = group_id, .content_hash = ContentHash{std::to_string(i)}, .page_offset = 0},
            std::nullopt);
    }
    const std::array<std::uint32_t, 2> group_ids{0, 1};
    const std::array<std::int32_t, 2> buckets{0, 0};
    std::uint64_t next_key = static_cast<std::uint64_t>(pool_size);
    Measure("acquire_host_blocks_multi_group_full_cache", pool_size, 2, iterations, [&] {
        HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostBlocks(group_ids, buckets);
        if (batch.stats.allocated != group_ids.size()) {
            std::abort();
        }
        for (std::size_t i = 0; i < group_ids.size(); ++i) {
            coordinator.Host().CacheHostBlock(batch.blocks[i],
                                              CacheKey{.group_id = group_ids[i],
                                                       .content_hash = ContentHash{std::to_string(++next_key)},
                                                       .page_offset = 0},
                                              std::nullopt);
        }
        return static_cast<std::uint64_t>(batch.stats.allocated);
    });
}

// The K3 geometry with one session of `pages` pages that the Device holds
// with no checkpoint under it, the whole session on the Host: what a request
// leaves behind that resumed on the session from the Host and was aborted.
// With every free slot held, an admission needs every page. No segment
// climbs, so the pages leave as candidates of their own, deepest first, each
// set taking the one under it over. Only Admit is timed; between iterations
// the pages are published on the Device again.
void MeasureSessionWithoutDeviceCheckpointAdmission(std::int32_t pages, std::int32_t iterations) {
    constexpr std::int32_t kParents = 64;
    constexpr std::int32_t kFullPacking = 89;
    constexpr std::int32_t kP = 4;
    BlockPool pool(kParents, {kFullPacking, 1, 1, 1});
    BlockPool host_pool(kParents, {kFullPacking, 1, 1, 1});
    const std::array specs{
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = kFullPacking, .block_granularity = kP},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1},
    };
    CacheCoordinator coordinator = MakeCoordinator(
        specs, kP, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
    std::vector<std::string> hashes;
    for (std::int32_t page = 0; page < pages; ++page) {
        const std::array<std::int32_t, 2> tokens{0, page};
        hashes.push_back(HashPrefixPage(tokens, hashes.empty() ? std::string{} : hashes.back()));
    }
    const auto publish = [&](bool publish_state) {
        std::vector<BlockTable> tables(4);
        if (!AdmitForTest(coordinator, tables, pages * kP)) {
            std::abort();
        }
        CacheCompletedBlocksForTest(coordinator, tables, hashes,
                                    CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                    /*first_new_prefix_page=*/0, pages * kP, CacheBoundaryKind::kEndpoint,
                                    /*stream_completed_to_host=*/false, publish_state);
        coordinator.Free(tables);
    };
    publish(/*publish_state=*/true);
    // The Host holds every page and the checkpoint; the Device's checkpoint
    // leaves, taking the other State groups' along.
    std::vector<CacheKey> host_keys;
    for (const std::string& hash : hashes) {
        host_keys.push_back(CacheKey{.group_id = 0, .content_hash = ContentHash{hash}});
    }
    for (std::uint32_t group = 1; group < specs.size(); ++group) {
        host_keys.push_back(CacheKey{.group_id = group, .content_hash = ContentHash{hashes.back()}});
    }
    for (const CacheKey& key : host_keys) {
        CacheBlockRef block = host_pool.AcquireBlock(key.group_id);
        coordinator.Host().CacheHostBlock(block, key, std::nullopt);
    }
    const std::optional<CacheBlockLocation> checkpoint = CacheCoordinatorTestAccess::DeviceLocationOf(
        coordinator, 1, CacheKey{.group_id = 1, .content_hash = ContentHash{hashes.back()}});
    if (!checkpoint || !CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, 1, *checkpoint)) {
        std::abort();
    }
    std::vector<double> timings;
    timings.reserve(static_cast<std::size_t>(iterations));
    for (std::int32_t iteration = 0; iteration < iterations; ++iteration) {
        std::vector<CacheBlockRef> held = pool.AcquireBlocks(/*group_id=*/0, pool.NumFreeSlots(0));
        for (CacheBlockRef& block : pool.AcquireBlocks(/*group_id=*/1, pool.NumEmptyLcmBlocks())) {
            held.push_back(std::move(block));
        }
        std::vector<BlockTable> tables(4);
        const auto begin = std::chrono::steady_clock::now();
        const std::optional<AdmissionResult> result = AdmitForTest(
            coordinator, tables, coordinator.Prober().ProbePrefix({}), GroupDemand{.extent = DenseGrowth{pages * kP}},
            RequestProgress{}, StateStep{.kind = StateStep::Kind::kKeep});
        const auto end = std::chrono::steady_clock::now();
        if (!result) {
            std::abort();
        }
        timings.push_back(std::chrono::duration<double, std::nano>(end - begin).count());
        coordinator.Free(tables);
        held.clear();
        // The plan's drain: every page is on the Host already.
        for (CacheEvictor::EvictedSegment& segment : coordinator.TakeEvictedSegments()) {
            coordinator.Host().SettleEvictedSegment(std::move(segment), /*placed_on_host=*/true);
        }
        if (coordinator.GroupPrefixIndex(0).Contains(
                pool, CacheKey{.group_id = 0, .content_hash = ContentHash{hashes.front()}})) {
            std::abort();
        }
        publish(/*publish_state=*/false);
    }
    std::ranges::sort(timings);
    std::cout << "admit_session_without_device_checkpoint_k3_shape," << kParents << ',' << pages << ',' << iterations
              << ',' << timings[timings.size() / 2] << ",p99=" << timings[timings.size() * 99 / 100] << '\n';
}

// The K3 geometry: 532 Device parents, a Full group of 89 blocks per parent
// (one per page) and three State groups (one per parent), filled with
// sessions of 150 pages chained by SHA-256 page hashes (64 hex digits, as in
// production), each ending in its checkpoint and published by its own
// request. An admission whose Full demand needs `segments` sessions'
// worth of capacity beyond six spare parents (its State tables kept) evicts
// that many segments when evicting by segments, or the same demand block by
// block. Only Admit is timed; between iterations the evicted sessions are
// published again, so the oldest ones left go next, and the free capacity but
// the six spare parents is held again.
void MeasureSegmentAdmission(bool write_back_evictions, std::int32_t segments, std::int32_t iterations) {
    constexpr std::int32_t kParents = 532;
    constexpr std::int32_t kFullPacking = 89;
    constexpr std::int32_t kPages = 150;
    constexpr std::int32_t kP = 4;
    constexpr std::int32_t kSpareParents = 6;
    BlockPool pool(kParents, {kFullPacking, 1, 1, 1});
    BlockPool host_pool(/*num_lcm_blocks=*/1, {kFullPacking, 1, 1, 1});
    const std::array specs{
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = kFullPacking, .block_granularity = kP},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1},
    };
    CacheCoordinator coordinator = MakeCoordinator(
        specs, kP, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/false, write_back_evictions, /*checkpoint_retention_requests=*/0);
    std::vector<std::vector<std::string>> sessions;
    const auto publish = [&](const std::vector<std::string>& hashes) {
        std::vector<BlockTable> tables(4);
        if (!AdmitForTest(coordinator, tables, kPages * kP)) {
            std::abort();
        }
        CacheCompletedBlocksForTest(coordinator, tables, hashes,
                                    CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                    /*first_new_prefix_page=*/0, kPages * kP, CacheBoundaryKind::kEndpoint,
                                    /*stream_completed_to_host=*/false, /*publish_state=*/true);
        coordinator.Free(tables);
    };
    // A fresh session takes six State parents and two Full ones while it is
    // admitted.
    while (pool.NumEmptyLcmBlocks() >= kSpareParents + 6) {
        std::vector<std::string> hashes;
        for (std::int32_t page = 0; page < kPages; ++page) {
            const std::array<std::int32_t, 2> tokens{static_cast<std::int32_t>(sessions.size()), page};
            hashes.push_back(HashPrefixPage(tokens, hashes.empty() ? std::string{} : hashes.back()));
        }
        publish(hashes);
        sessions.push_back(std::move(hashes));
    }
    const auto evicted = [&](const std::vector<std::string>& hashes) {
        return !coordinator.GroupPrefixIndex(0).Contains(
                   pool, CacheKey{.group_id = 0, .content_hash = ContentHash{hashes.back()}}) ||
               !coordinator.GroupPrefixIndex(1).Contains(
                   pool, CacheKey{.group_id = 1, .content_hash = ContentHash{hashes.back()}});
    };
    // A segment frees its 150 Full blocks and three State parents.
    const std::int32_t demand_blocks = kSpareParents * kFullPacking + (segments - 1) * (kPages + 3 * kFullPacking) + 1;
    std::vector<double> timings;
    timings.reserve(static_cast<std::size_t>(iterations));
    std::uint64_t evicted_sessions = 0;
    for (std::int32_t iteration = 0; iteration < iterations; ++iteration) {
        std::vector<CacheBlockRef> held = pool.AcquireBlocks(/*group_id=*/0, pool.NumFreeSlots(0));
        for (CacheBlockRef& block : pool.AcquireBlocks(/*group_id=*/1, pool.NumEmptyLcmBlocks() - kSpareParents)) {
            held.push_back(std::move(block));
        }
        std::vector<BlockTable> tables(4);
        const auto begin = std::chrono::steady_clock::now();
        const std::optional<AdmissionResult> result =
            AdmitForTest(coordinator, tables, coordinator.Prober().ProbePrefix({}),
                         GroupDemand{.extent = DenseGrowth{demand_blocks * kP}}, RequestProgress{},
                         StateStep{.kind = StateStep::Kind::kKeep});
        const auto end = std::chrono::steady_clock::now();
        if (!result) {
            std::abort();
        }
        timings.push_back(std::chrono::duration<double, std::nano>(end - begin).count());
        coordinator.Free(tables);
        held.clear();
        // The plan's drain, with no Host room: every segment is dropped.
        for (CacheEvictor::EvictedSegment& segment : coordinator.TakeEvictedSegments()) {
            coordinator.Host().SettleEvictedSegment(std::move(segment), /*placed_on_host=*/false);
        }
        std::int32_t gone = 0;
        for (const std::vector<std::string>& hashes : sessions) {
            if (evicted(hashes)) {
                publish(hashes);
                ++gone;
            }
        }
        if (write_back_evictions && gone != segments) {
            std::abort();
        }
        evicted_sessions += static_cast<std::uint64_t>(gone);
    }
    std::ranges::sort(timings);
    std::cout << (write_back_evictions ? "admit_by_segments_k3_shape" : "admit_by_blocks_k3_shape") << ',' << kParents
              << ',' << segments << ',' << iterations << ',' << timings[timings.size() / 2] << ',' << evicted_sessions
              << '\n';
}

// One write-back plan in the K3 geometry, from the admissions to the
// collection: 532 Device parents and 487 Host parents, a Full group of 89
// blocks per parent and three State groups, sessions of 150 pages chained by
// SHA-256 page hashes, each ending in its checkpoint. With every free slot
// held, `admissions` first chunks are admitted in one plan, each needing six
// fresh State parents (both slots of each State group) and one Full page, so
// each evicts about two sessions; the plan's one drain places all of them on
// a full Host -- evicting the least recently used Host sessions -- and
// issues one copy, the ACK publishes them, and the collection takes what the
// Host evictions left dead. All of it is timed, and the rows the copy
// carries are reported per plan; then new sessions take the evicted ones'
// place on the Device. The Host fills during warm-up rounds that are not
// timed.
void MeasureWriteBackPlan(std::int32_t admissions, std::int32_t iterations) {
    constexpr std::int32_t kParents = 532;
    constexpr std::int32_t kHostParents = 487;
    constexpr std::int32_t kFullPacking = 89;
    constexpr std::int32_t kPages = 150;
    constexpr std::int32_t kP = 4;
    BlockPool pool(kParents, {kFullPacking, 1, 1, 1});
    BlockPool host_pool(kHostParents, {kFullPacking, 1, 1, 1});
    const std::array specs{
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = kFullPacking, .block_granularity = kP},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1},
    };
    CacheCoordinator coordinator = MakeCoordinator(
        specs, kP, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
    TierTransferManager transfers{coordinator};
    std::int32_t next_session = 0;
    std::vector<std::vector<std::string>> sessions;
    const auto publish_new = [&] {
        std::vector<std::string> hashes;
        for (std::int32_t page = 0; page < kPages; ++page) {
            const std::array<std::int32_t, 2> tokens{next_session, page};
            hashes.push_back(HashPrefixPage(tokens, hashes.empty() ? std::string{} : hashes.back()));
        }
        ++next_session;
        std::vector<BlockTable> tables(4);
        if (!AdmitForTest(coordinator, tables, kPages * kP)) {
            std::abort();
        }
        CacheCompletedBlocksForTest(coordinator, tables, hashes,
                                    CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                    /*first_new_prefix_page=*/0, kPages * kP, CacheBoundaryKind::kEndpoint,
                                    /*stream_completed_to_host=*/false, /*publish_state=*/true);
        coordinator.Free(tables);
        sessions.push_back(std::move(hashes));
    };
    // A fresh session takes six State parents and two Full ones while it is
    // admitted.
    while (pool.NumEmptyLcmBlocks() >= 8) {
        publish_new();
    }
    const std::int32_t warm_up = kHostParents / (5 * admissions) + 1;
    std::vector<double> timings;
    timings.reserve(static_cast<std::size_t>(iterations));
    std::uint64_t written_back = 0;
    std::uint64_t copied_rows = 0;
    for (std::int32_t iteration = 0; iteration < warm_up + iterations; ++iteration) {
        std::vector<CacheBlockRef> held = pool.AcquireBlocks(/*group_id=*/0, pool.NumFreeSlots(0));
        for (CacheBlockRef& block : pool.AcquireBlocks(/*group_id=*/1, pool.NumEmptyLcmBlocks())) {
            held.push_back(std::move(block));
        }
        std::vector<std::vector<BlockTable>> tables(static_cast<std::size_t>(admissions), std::vector<BlockTable>(4));
        const auto begin = std::chrono::steady_clock::now();
        for (std::vector<BlockTable>& request_tables : tables) {
            if (!AdmitForTest(coordinator, request_tables, coordinator.Prober().ProbePrefix({}),
                              GroupDemand{.extent = DenseGrowth{kP}}, RequestProgress{},
                              StateStep{.kind = StateStep::Kind::kRotate})) {
                std::abort();
            }
        }
        const std::optional<WriteBackOperation> op = transfers.StartEvictionStores();
        if (!op) {
            std::abort();
        }
        written_back += transfers.CompleteWriteBack(op->op_id).size();
        coordinator.CollectDeadEntries();
        const auto end = std::chrono::steady_clock::now();
        if (iteration >= warm_up) {
            timings.push_back(std::chrono::duration<double, std::nano>(end - begin).count());
            copied_rows += op->transfers.size();
        }
        for (std::vector<BlockTable>& request_tables : tables) {
            coordinator.Free(request_tables);
        }
        held.clear();
        const std::size_t before = sessions.size();
        std::erase_if(sessions, [&](const std::vector<std::string>& hashes) {
            return !coordinator.GroupPrefixIndex(1).Contains(
                pool, CacheKey{.group_id = 1, .content_hash = ContentHash{hashes.back()}});
        });
        if (sessions.size() == before) {
            std::abort();
        }
        for (std::size_t session = sessions.size(); session < before; ++session) {
            publish_new();
        }
    }
    std::ranges::sort(timings);
    std::cout << "write_back_plan_k3_first_chunks," << kParents << ',' << admissions << ',' << iterations << ','
              << timings[timings.size() / 2] << ',' << written_back << ",p99=" << timings[timings.size() * 99 / 100]
              << ",rows_per_plan=" << copied_rows / static_cast<std::uint64_t>(iterations) << '\n';
}

// Measures PlanParentFitEviction over a full packing == 4 pool (16K parents =
// 64K cached blocks) when a replayable group demands `blocks_needed / 4` empty
// parents across `parents_per_epoch` distinct parents per access epoch. Covers
// both small (32-block) and large (2048- and 8192-block) packed evictions.
void MeasurePackedParentFitEviction(std::int32_t pool_parents, std::int32_t blocks_needed,
                                    std::int32_t parents_per_epoch, std::int32_t iterations) {
    if (blocks_needed <= 0 || blocks_needed % kPacking != 0 || parents_per_epoch <= 0) {
        std::abort();
    }
    BlockPool pool(pool_parents, {kPacking, 1});
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = kPacking, .block_granularity = 4},
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = 4,
                       .replayable = true,
                       .cache_blocks_per_lcm_block = 1,
                       .block_granularity = 4},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, /*prefix_granularity=*/4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr,
                        /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    for (std::int32_t p = 0; p < pool_parents; ++p) {
        std::vector<CacheBlockRef> blocks = pool.AcquireBlocks(/*group_id=*/0, kPacking);
        if (static_cast<std::int32_t>(blocks.size()) != kPacking) {
            std::abort();
        }
        const std::uint64_t epoch = static_cast<std::uint64_t>(p / parents_per_epoch) + 1;
        for (std::int32_t s = 0; s < kPacking; ++s) {
            const std::int64_t block_idx = static_cast<std::int64_t>(p) * kPacking + s;
            coordinator.GroupPrefixIndex(0).Register(
                pool, blocks[static_cast<std::size_t>(s)],
                CacheKey{.group_id = 0,
                         .content_hash = ContentHash{"packed-evict-" + std::to_string(block_idx)},
                         .page_offset = 0},
                epoch, static_cast<std::int32_t>(block_idx), CacheBoundaryKind::kEndpoint,
                /*newly_cached=*/nullptr, /*session=*/nullptr);
        }
    }
    const CacheStore& store = CacheCoordinatorTestAccess::Store(coordinator);
    std::vector<BlockPlacementDemand> block_demands = EmptyBlockDemands(store);
    block_demands[1].any_bucket_blocks = blocks_needed / kPacking;
    std::pmr::monotonic_buffer_resource empty_arena;
    const CacheEvictionCandidates::LocationSet empty_locations{&empty_arena};
    const std::string workload = "packed_parent_fit_eviction_ppe_" + std::to_string(parents_per_epoch);
    Measure(workload.c_str(), pool_parents, blocks_needed, iterations, [&] {
        const ParentFitOutcome outcome =
            PlanParentFitEviction(store, pool, block_demands, CheckpointAging{}, empty_locations, {}, empty_locations,
                                  /*expand_state_siblings=*/false);
        if (outcome.status != ParentFitStatus::kFit ||
            outcome.eviction.members.size() != static_cast<std::size_t>(blocks_needed)) {
            std::abort();
        }
        std::uint64_t checksum = outcome.eviction.members.size();
        for (const auto& [group_id, location] : outcome.eviction.members) {
            checksum += static_cast<std::uint64_t>(group_id) + static_cast<std::uint64_t>(location.lcm_block_id) * 17U +
                        static_cast<std::uint64_t>(location.slot_index + 1);
        }
        return checksum;
    });
}

// Measures AcquireMatched hit-path cost on a packing == 4 tracked index (16K
// parents = 64K cached blocks). `stride_blocks == 1` hits all 4 children of
// each touched parent (1 parent-order rekey per 4 blocks, typical prefix hit);
// `stride_blocks == kPacking` hits 1 child per parent (1 rekey per block).
void MeasurePackedHitPath(const char* workload, std::int32_t pool_parents, std::int32_t hit_blocks,
                          std::int32_t stride_blocks, std::int32_t iterations) {
    const std::int64_t total_blocks = static_cast<std::int64_t>(pool_parents) * kPacking;
    if (hit_blocks <= 0 || stride_blocks <= 0 ||
        static_cast<std::int64_t>(hit_blocks - 1) * stride_blocks >= total_blocks) {
        std::abort();
    }
    BlockPool pool(pool_parents, {kPacking});
    PrefixCacheIndex index(/*group_id=*/0);
    index.TrackParentEntries(pool);
    std::vector<CacheKey> hit_keys;
    hit_keys.reserve(static_cast<std::size_t>(hit_blocks));
    GroupPrefixProbe probe;
    probe.hits.assign(static_cast<std::size_t>(hit_blocks), 1);
    probe.location_pool = &pool;
    probe.locations.reserve(static_cast<std::size_t>(hit_blocks));
    for (std::int32_t p = 0; p < pool_parents; ++p) {
        std::vector<CacheBlockRef> blocks = pool.AcquireBlocks(/*group_id=*/0, kPacking);
        if (static_cast<std::int32_t>(blocks.size()) != kPacking) {
            std::abort();
        }
        const std::uint64_t init_epoch = static_cast<std::uint64_t>(p) + 1;
        for (std::int32_t s = 0; s < kPacking; ++s) {
            const std::int64_t block_idx = static_cast<std::int64_t>(p) * kPacking + s;
            CacheKey key{.group_id = 0,
                         .content_hash = ContentHash{"packed-hit-" + std::to_string(block_idx)},
                         .page_offset = 0};
            const CacheBlockLocation loc = blocks[static_cast<std::size_t>(s)]->Location();
            index.Register(pool, blocks[static_cast<std::size_t>(s)], key, init_epoch,
                           static_cast<std::int32_t>(block_idx), CacheBoundaryKind::kChunk,
                           /*newly_cached=*/nullptr, /*session=*/nullptr);
            if (block_idx % stride_blocks == 0 && static_cast<std::int32_t>(hit_keys.size()) < hit_blocks) {
                hit_keys.push_back(std::move(key));
                probe.locations.push_back(loc);
            }
        }
    }
    std::uint64_t access_epoch = static_cast<std::uint64_t>(pool_parents) + 1;
    Measure(workload, pool_parents, hit_blocks, iterations, [&] {
        ++access_epoch;
        PrefixMatch match =
            index.AcquireMatched(pool, hit_keys, /*begin_block=*/0, probe, access_epoch, /*session=*/nullptr);
        if (static_cast<std::int32_t>(match.blocks.size()) != hit_blocks) {
            std::abort();
        }
        const std::uint64_t checksum = ConsumeLocations(match.blocks);
        match.blocks.clear();
        return checksum;
    });
}

// Measures Evict + Register steady-state maintenance cost on a packing == 4
// tracked index (16K parents = 64K cached blocks).
void MeasurePackedRegisterEvict(std::int32_t pool_parents, std::int32_t batch_parents, std::int32_t iterations) {
    if (batch_parents <= 0 || batch_parents > pool_parents) {
        std::abort();
    }
    BlockPool pool(pool_parents, {kPacking});
    PrefixCacheIndex index(/*group_id=*/0);
    index.TrackParentEntries(pool);
    std::vector<CacheBlockLocation> target_locations;
    target_locations.reserve(static_cast<std::size_t>(batch_parents) * kPacking);
    for (std::int32_t p = 0; p < pool_parents; ++p) {
        std::vector<CacheBlockRef> blocks = pool.AcquireBlocks(/*group_id=*/0, kPacking);
        if (static_cast<std::int32_t>(blocks.size()) != kPacking) {
            std::abort();
        }
        const std::uint64_t init_epoch = static_cast<std::uint64_t>(p) + 1;
        for (std::int32_t s = 0; s < kPacking; ++s) {
            const std::int64_t block_idx = static_cast<std::int64_t>(p) * kPacking + s;
            const CacheBlockLocation loc = blocks[static_cast<std::size_t>(s)]->Location();
            index.Register(pool, blocks[static_cast<std::size_t>(s)],
                           CacheKey{.group_id = 0,
                                    .content_hash = ContentHash{"packed-reg-" + std::to_string(block_idx)},
                                    .page_offset = 0},
                           init_epoch, static_cast<std::int32_t>(block_idx), CacheBoundaryKind::kChunk,
                           /*newly_cached=*/nullptr, /*session=*/nullptr);
            if (p < batch_parents) {
                target_locations.push_back(loc);
            }
        }
    }
    const std::int32_t batch_blocks = batch_parents * kPacking;
    std::uint64_t next_epoch = static_cast<std::uint64_t>(pool_parents) + 1;
    std::uint64_t next_id = static_cast<std::uint64_t>(pool_parents) * kPacking;
    Measure("packed_register_evict", pool_parents, batch_blocks, iterations, [&] {
        for (const CacheBlockLocation& loc : target_locations) {
            if (!index.Evict(pool, loc)) {
                std::abort();
            }
        }
        target_locations.clear();
        std::vector<CacheBlockRef> blocks = pool.AcquireBlocks(/*group_id=*/0, batch_blocks);
        if (static_cast<std::int32_t>(blocks.size()) != batch_blocks) {
            std::abort();
        }
        ++next_epoch;
        for (std::int32_t i = 0; i < batch_blocks; ++i) {
            const CacheBlockLocation loc = blocks[static_cast<std::size_t>(i)]->Location();
            target_locations.push_back(loc);
            index.Register(pool, blocks[static_cast<std::size_t>(i)],
                           CacheKey{.group_id = 0,
                                    .content_hash = ContentHash{"packed-reg-" + std::to_string(++next_id)},
                                    .page_offset = 0},
                           next_epoch, i, CacheBoundaryKind::kChunk,
                           /*newly_cached=*/nullptr, /*session=*/nullptr);
        }
        return ConsumeLocations(blocks);
    });
}

}  // namespace
}  // namespace tokenspeed

int main(int argc, char** argv) {
    const std::string_view filter = argc > 1 ? std::string_view{argv[1]} : std::string_view{};
    const auto matches = [&](std::string_view name) {
        return filter.empty() || name.find(filter) != std::string_view::npos;
    };
    std::cout << "workload,pool_size,demand,iterations,ns_per_op_median,checksum\n";
    for (const std::int32_t pool_size : tokenspeed::kPoolSizes) {
        const std::int32_t iterations = tokenspeed::IterationsFor(pool_size);
        if (matches("acquire_blocks_packing_1")) tokenspeed::MeasureAcquireBlocksPackingOne(pool_size, iterations);
        if (matches("acquire_blocks_packing_4_one_hole_per_parent"))
            tokenspeed::MeasureFragmentedAllocations(pool_size, iterations);
        if (matches("acquire_blocks_packing_4_full_parents")) tokenspeed::MeasureFullAllocations(pool_size, iterations);
        if (matches("acquire_blocks_packing_4_large_batch_one_hole_per_parent"))
            tokenspeed::MeasureLargeBatchControlMaintenance(pool_size, iterations);
        if (matches("acquire_in_buckets_one_hole_per_parent"))
            tokenspeed::MeasureHostStyleAcquire(pool_size, iterations);
        if (matches("evictable_candidates")) tokenspeed::MeasureEvictableCandidates(pool_size, iterations);
        const bool match_no_demand = matches("admit_no_demand_cached_pool");
        const bool match_evict_and_restore = matches("admit_small_demand_evict_and_restore");
        if (match_no_demand || match_evict_and_restore)
            tokenspeed::MeasureAdmission(pool_size, iterations, match_no_demand, match_evict_and_restore);
        if (matches("admit_small_demand_all_pinned"))
            tokenspeed::MeasurePinnedAdmission(pool_size, std::min(iterations, 100));
        if (matches("num_available_lcm_blocks_cached_pool"))
            tokenspeed::MeasureAvailableLcmBlocks(pool_size, iterations);
    }
    for (const std::int32_t pool_size : tokenspeed::kHostPoolSizes) {
        const std::int32_t iterations = std::max(3, 1000000 / pool_size);
        if (matches("acquire_host_blocks_full_cache")) tokenspeed::MeasureHostBlockAcquisition(pool_size, iterations);
        if (matches("acquire_host_blocks_sparse_evictable"))
            tokenspeed::MeasureSparseHostBlockAcquisition(pool_size, iterations);
        if (matches("acquire_host_blocks_multi_group_full_cache"))
            tokenspeed::MeasureMultiGroupHostBlockAcquisition(pool_size, iterations);
    }
    // Sessions of 24K and 157K tokens at 128 tokens a page.
    if (matches("admit_session_without_device_checkpoint_k3_shape")) {
        for (const std::int32_t pages : {190, 1227}) {
            tokenspeed::MeasureSessionWithoutDeviceCheckpointAdmission(pages, /*iterations=*/pages < 1000 ? 100 : 20);
        }
    }
    if (matches("admit_by_segments_k3_shape") || matches("admit_by_blocks_k3_shape")) {
        for (const std::int32_t segments : {1, 2, 3}) {
            if (matches("admit_by_segments_k3_shape"))
                tokenspeed::MeasureSegmentAdmission(/*write_back_evictions=*/true, segments, /*iterations=*/200);
            if (matches("admit_by_blocks_k3_shape"))
                tokenspeed::MeasureSegmentAdmission(/*write_back_evictions=*/false, segments, /*iterations=*/200);
        }
    }
    if (matches("write_back_plan_k3_first_chunks")) {
        for (const std::int32_t admissions : {1, 2, 3, 4}) {
            tokenspeed::MeasureWriteBackPlan(admissions, /*iterations=*/200);
        }
    }
    constexpr std::int32_t kPackedPoolParents = 16384;
    if (matches("packed_parent_fit_eviction_ppe_1")) {
        tokenspeed::MeasurePackedParentFitEviction(kPackedPoolParents, /*blocks_needed=*/32, /*parents_per_epoch=*/1,
                                                   /*iterations=*/200);
        tokenspeed::MeasurePackedParentFitEviction(kPackedPoolParents, /*blocks_needed=*/2048, /*parents_per_epoch=*/1,
                                                   /*iterations=*/30);
        tokenspeed::MeasurePackedParentFitEviction(kPackedPoolParents, /*blocks_needed=*/8192, /*parents_per_epoch=*/1,
                                                   /*iterations=*/15);
    }
    if (matches("packed_parent_fit_eviction_ppe_8")) {
        tokenspeed::MeasurePackedParentFitEviction(kPackedPoolParents, /*blocks_needed=*/8192, /*parents_per_epoch=*/8,
                                                   /*iterations=*/15);
    }
    if (matches("packed_hit_path_sequential")) {
        tokenspeed::MeasurePackedHitPath("packed_hit_path_sequential", kPackedPoolParents, /*hit_blocks=*/4096,
                                         /*stride_blocks=*/1, /*iterations=*/200);
    }
    if (matches("packed_hit_path_scattered")) {
        tokenspeed::MeasurePackedHitPath("packed_hit_path_scattered", kPackedPoolParents, /*hit_blocks=*/1024,
                                         /*stride_blocks=*/tokenspeed::kPacking, /*iterations=*/200);
    }
    if (matches("packed_register_evict")) {
        tokenspeed::MeasurePackedRegisterEvict(kPackedPoolParents, /*batch_parents=*/256, /*iterations=*/100);
    }
    return 0;
}
