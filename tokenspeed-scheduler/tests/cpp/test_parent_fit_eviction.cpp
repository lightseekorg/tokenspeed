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
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "cache/coordinator/admission_planner.h"
#include "cache/coordinator/tier_eviction_planner.h"
#include "cache/prefix/prefix_hasher.h"
#include "cache_test_access.h"
#include "integration_test_helper.h"

namespace tokenspeed::test {
namespace {

constexpr std::int32_t kPage = 8;

// The walk alone: what the parent-fit shortcut must reproduce.
class WalkPlanner final : public AdmissionPlanner {
public:
    using AdmissionPlanner::AdmissionPlanner;

protected:
    std::optional<std::vector<VictimCandidate>> candidatesThroughParentFit(
        std::span<const BlockPlacementDemand>, const AdmissionCandidateConstraints&) const override {
        return std::nullopt;
    }
};

// The planner admissions use, counting the plans the shortcut selected.
class CountingPlanner final : public AdmissionPlanner {
public:
    using AdmissionPlanner::AdmissionPlanner;
    static inline std::size_t shortcuts = 0;

protected:
    std::optional<std::vector<VictimCandidate>> candidatesThroughParentFit(
        std::span<const BlockPlacementDemand> block_demands,
        const AdmissionCandidateConstraints& constraints) const override {
        std::optional<std::vector<VictimCandidate>> through_fit =
            AdmissionPlanner::candidatesThroughParentFit(block_demands, constraints);
        shortcuts += through_fit.has_value() ? 1 : 0;
        return through_fit;
    }
};

// DeepSeek V4.1's layout in miniature: two cached full-history groups and two
// replayable windows that never cache, so a prefill needs empty parents.
SchedulerConfig FourGroupConfig(std::int32_t parents, std::int32_t shards) {
    SchedulerConfig config{};
    config.prefix_granularity = kPage;
    config.device_allocator.total_pages = parents + 1;
    config.host_allocator.total_pages = 1;
    config.snapshot_allocator.total_pages = 1;
    config.max_retracted_requests = 0;
    config.max_scheduled_tokens = 64;
    config.max_batch_size = 8;
    config.max_resident_requests = 8;
    config.decode_input_tokens = 1;
    config.overlap_schedule_depth = 0;
    config.disable_l2_cache = true;
    config.enable_l3_storage = false;
    config.enable_kv_cache_events = false;
    config.role = Role::kFused;
    config.disable_prefix_cache = false;
    config.prefix_replay_tokens = kPage;
    config.checkpoint_retention_requests = 0;
    const auto group = [&](const char* id, std::int32_t granularity, std::int32_t packing, std::int32_t group_shards,
                           std::optional<std::int32_t> window) {
        config.cache_groups.push_back(CacheGroupConfig{
            .group_id = id,
            .block_granularity = granularity,
            .total_pages = parents * packing + 1,
            .cache_blocks_per_lcm_block = packing,
            .attn_kind = window ? AttnKind::kSlidingWindow : AttnKind::kFull,
            .sliding_window_tokens = window,
            .replayable = window.has_value(),
            .shard_count = group_shards,
        });
    };
    group("swa", 4, 1, 1, 8);
    group("global_r2", 8, 4, shards, std::nullopt);
    group("global_r1", 4, 6, shards, std::nullopt);
    group("compressor_tail", 2, 5, 1, 2);
    return config;
}

using Member = std::tuple<std::uint32_t, std::int32_t, std::int32_t, bool, bool>;

std::vector<std::vector<std::pair<std::int32_t, std::int32_t>>> CopyInsOf(const AdmissionPlan& plan) {
    std::vector<std::vector<std::pair<std::int32_t, std::int32_t>>> copy_ins;
    for (const std::vector<CopyInReservation>& group : plan.copy_ins) {
        std::vector<std::pair<std::int32_t, std::int32_t>>& reservations = copy_ins.emplace_back();
        for (const CopyInReservation& reservation : group) {
            reservations.emplace_back(reservation.slot, reservation.bucket);
        }
    }
    return copy_ins;
}

std::vector<std::vector<Member>> VictimsOf(const AdmissionPlan& plan) {
    std::vector<std::vector<Member>> victims;
    for (const VictimSet& set : plan.eviction.victims) {
        std::vector<Member>& members = victims.emplace_back();
        for (const VictimSet::Member& member : set.members) {
            members.emplace_back(member.group_id, member.location.lcm_block_id, member.location.slot_index,
                                 member.in_stranded_suffix, member.is_request_reclaim);
        }
    }
    return victims;
}

struct Request {
    std::vector<std::int32_t> tokens;
    std::vector<std::string> hashes;
    std::vector<BlockTable> tables;
    std::int32_t hit_pages{0};
    std::int32_t computed{0};
    std::uint64_t access_epoch{0};
};

class ParentFitEvictionTest : public ::testing::TestWithParam<std::int32_t> {
protected:
    ParentFitEvictionTest() : scheduler_{FourGroupConfig(/*parents=*/40, GetParam())} {}

    CacheCoordinator& Coordinator() { return SchedulerTestAccess::Coordinator(scheduler_); }
    const BlockPool& Pool() { return SchedulerTestAccess::Pool(scheduler_); }

    // Plans one admission with the shortcut and with the walk alone, expects
    // the same plan, and commits it.
    bool Admit(Request& request, std::int32_t tokens) {
        const bool first_chunk = request.computed == 0;
        const std::span<const std::string> probed =
            first_chunk ? std::span<const std::string>{request.hashes}.first(
                              static_cast<std::size_t>(request.tokens.size() - 1) / kPage)
                        : std::span<const std::string>{};
        std::vector<GroupDemand> demands;
        for (BlockTable& table : request.tables) {
            demands.push_back(GroupDemand{.table = &table, .extent = DenseGrowth{tokens}, .reserve_tokens = 0});
        }
        const std::optional<std::int32_t> computed =
            first_chunk ? std::nullopt : std::optional<std::int32_t>{request.computed};
        // Admit plans the demands its replay window reshapes.
        const std::vector<GroupDemand> replayed =
            Coordinator().Store().ReplayedDemands(Coordinator().Prober().ProbePrefix(probed), demands);
        const auto plan = [&]<typename Planner>(std::optional<std::int32_t> copy_in_point) {
            return planAdmissionWith<Planner>(
                Coordinator().Store(), Coordinator().History().CheckpointAgingFor(CacheTier::kDevice),
                Coordinator().Prober().ProbePrefix(probed), replayed.empty() ? demands : replayed, computed,
                copy_in_point, /*shapes=*/{}, /*claimed=*/{}, /*evicts_segments=*/false, nullptr);
        };
        const auto expect_same_plan = [&](std::optional<std::int32_t> copy_in_point) {
            const std::optional<AdmissionPlan> shortcut = plan.template operator()<CountingPlanner>(copy_in_point);
            const std::optional<AdmissionPlan> walk = plan.template operator()<WalkPlanner>(copy_in_point);
            EXPECT_EQ(shortcut.has_value(), walk.has_value());
            if (shortcut && walk) {
                EXPECT_EQ(VictimsOf(*shortcut), VictimsOf(*walk));
                EXPECT_EQ(CopyInsOf(*shortcut), CopyInsOf(*walk));
            }
            return walk.has_value();
        };
        const bool fits = expect_same_plan(std::nullopt);
        // A prompt ending inside a page also reserves copy-in blocks, in
        // pairs whose bucket the fit chooses.
        const auto prompt_tokens = static_cast<std::int32_t>(request.tokens.size());
        if (prompt_tokens % kPage != 0) {
            expect_same_plan(prompt_tokens);
        }

        const std::optional<AdmissionResult> result = Coordinator().Admit(
            Coordinator().Prober().ProbePrefix(probed), demands,
            first_chunk ? RequestProgress{} : RequestProgress{.num_computed_tokens = request.computed}, {},
            std::nullopt, first_chunk ? std::nullopt : std::optional<std::uint64_t>{request.access_epoch},
            /*session_id=*/{}, /*cache_group_id=*/{});
        EXPECT_EQ(result.has_value(), fits);
        if (!result) {
            return false;
        }
        if (first_chunk) {
            request.hit_pages = result->device_prefix_tokens / kPage;
            request.computed = result->device_prefix_tokens;
            request.access_epoch = result->access_epoch;
        }
        request.computed += tokens;
        return true;
    }

    // Publishes the request's pages past its hit, then releases its blocks.
    void Finish(Request& request) {
        const std::int32_t pages = request.computed / kPage;
        if (request.hit_pages < pages) {
            CacheCompletedBlocksForTest(Coordinator(), request.tables,
                                        std::span<const std::string>{request.hashes}.first(pages), request.access_epoch,
                                        request.hit_pages, request.computed, CacheBoundaryKind::kEndpoint,
                                        /*stream_completed_to_host=*/false,
                                        /*publish_state=*/false);
        }
        request.tables.clear();
    }

    Scheduler scheduler_;
};

TEST_P(ParentFitEvictionTest, SelectsWhatTheWalkSelects) {
    std::mt19937 random(20261118 + GetParam());
    std::vector<std::vector<std::int32_t>> histories;
    std::vector<Request> active;
    std::int32_t next_token = 1;
    CountingPlanner::shortcuts = 0;
    for (int step = 0; step < 20000; ++step) {
        const auto pick = [&](std::size_t size) { return static_cast<std::size_t>(random() % size); };
        const std::uint32_t action = random() % 10;
        if (action < 4 && active.size() < 6) {
            // A new prompt, half of them continuing an earlier one.
            Request request;
            if (!histories.empty() && random() % 2 == 0) {
                const std::vector<std::int32_t>& base = histories[pick(histories.size())];
                request.tokens.assign(
                    base.begin(), base.begin() + static_cast<std::ptrdiff_t>((1 + pick(base.size() / kPage)) * kPage));
            }
            request.tokens.push_back(-next_token++);
            const auto length = request.tokens.size() + kPage * (1 + pick(10)) + pick(kPage);
            while (request.tokens.size() < length) {
                request.tokens.push_back(next_token++);
            }
            const TokenContainer container(request.tokens);
            request.hashes = ComputePrefixHashes(container.FullPrefixPages(kPage, false), "");
            request.tables.resize(static_cast<std::size_t>(Coordinator().NumGroups()));
            const std::int32_t chunk = kPage * (1 + static_cast<std::int32_t>(pick(4)));
            const std::int32_t hit = Coordinator()
                                         .Prober()
                                         .ProbePrefix(std::span<const std::string>{request.hashes}.first(
                                             (request.tokens.size() - 1) / kPage))
                                         .device.num_common_tokens;
            if (Admit(request, std::min<std::int32_t>(chunk, static_cast<std::int32_t>(request.tokens.size()) - hit))) {
                active.push_back(std::move(request));
            }
        } else if (action < 8 && !active.empty()) {
            // The next chunk of a request in flight, or its finish.
            const std::size_t index = pick(active.size());
            Request& request = active[index];
            const std::int32_t remaining = static_cast<std::int32_t>(request.tokens.size()) - request.computed;
            if (remaining == 0 || !Admit(request, std::min<std::int32_t>(remaining, kPage * (1 + pick(4))))) {
                if (random() % 4 != 0) {
                    Finish(request);
                    histories.push_back(request.tokens);
                }
                active.erase(active.begin() + static_cast<std::ptrdiff_t>(index));
            }
        } else {
            // Scattered evictions mix the epochs inside parents.
            std::vector<std::pair<std::uint32_t, CacheBlockLocation>> cached;
            for (std::uint32_t g = 0; g < static_cast<std::uint32_t>(Coordinator().NumGroups()); ++g) {
                Coordinator().GroupPrefixIndex(g).ForEachEntry(Pool(), [&](const CacheKey&, const auto& snapshot) {
                    if (!snapshot.pinned) cached.emplace_back(g, snapshot.location);
                });
            }
            for (int i = 0; i < 3 && !cached.empty(); ++i) {
                const auto [g, location] = cached[pick(cached.size())];
                CacheCoordinatorTestAccess::EvictCachedBlock(Coordinator(), g, location);
            }
        }
        if (HasFailure()) {
            FAIL() << "step " << step;
        }
    }
    for (Request& request : active) {
        request.tables.clear();
    }
    // Guards against a vacuous comparison: the shortcut must have run.
    EXPECT_GT(CountingPlanner::shortcuts, 1000u);
}

TEST_P(ParentFitEvictionTest, SkipsPinnedOlderParentsAndMatchesWalk) {
    BlockPool& pool = SchedulerTestAccess::Pool(scheduler_);
    std::vector<CacheBlockRef> pinned_refs;
    std::vector<std::int32_t> pinned_parents;
    // Fill 38 of 40 parents in global_r1 (group 2, packing=6): the older 25
    // each hold one pinned block; the newer 13 have mixed epochs and no pins.
    for (int p = 0; p < 38; ++p) {
        std::vector<CacheBlockRef> refs;
        for (int s = 0; s < 6; ++s) {
            refs.push_back(pool.AcquireBlock(/*group_id=*/2));
            ASSERT_TRUE(refs.back());
        }
        const std::int32_t parent_id = refs.front()->Location().lcm_block_id;
        for (int s = 0; s < 6; ++s) {
            const std::uint64_t epoch = (s == 5) ? static_cast<std::uint64_t>(p < 25 ? 100 + p : 200 + p)
                                                 : static_cast<std::uint64_t>(1 + (p + s) % 50);
            const CacheKey key{
                .group_id = 2,
                .content_hash = ContentHash{"pin_parent_" + std::to_string(p) + "_" + std::to_string(s)},
                .page_offset = 0,
            };
            Coordinator().GroupPrefixIndex(2).Register(pool, refs[s], key, epoch, s, CacheBoundaryKind::kChunk, nullptr,
                                                       nullptr);
            if (p < 25 && s == 4) {
                pinned_refs.push_back(refs[s]);
                pinned_parents.push_back(parent_id);
            }
        }
    }
    const auto parent_entries = Coordinator().GroupPrefixIndex(2).EntriesByParent(pool);
    for (const std::int32_t parent_id : pinned_parents) {
        EXPECT_EQ(parent_entries[static_cast<std::size_t>(parent_id)].pinned_count, 1);
    }

    // Drain remaining empty parents into global_r1.
    int pad = 0;
    while (pool.NumEmptyLcmBlocks() > 0) {
        CacheBlockRef b = pool.AcquireBlock(/*group_id=*/2);
        ASSERT_TRUE(b);
        const CacheKey key{
            .group_id = 2,
            .content_hash = ContentHash{"pin_pad_" + std::to_string(pad++)},
            .page_offset = 0,
        };
        Coordinator().GroupPrefixIndex(2).Register(pool, b, key, 500, 0, CacheBoundaryKind::kChunk, nullptr, nullptr);
    }

    CountingPlanner::shortcuts = 0;
    Request req;
    req.tokens.resize(24);
    std::iota(req.tokens.begin(), req.tokens.end(), 1000);
    const TokenContainer container(req.tokens);
    req.hashes = ComputePrefixHashes(container.FullPrefixPages(kPage, false), "");
    req.tables.resize(static_cast<std::size_t>(Coordinator().NumGroups()));
    EXPECT_TRUE(Admit(req, /*tokens=*/16));
    EXPECT_GT(CountingPlanner::shortcuts, 0u);
    req.tables.clear();

    // Releasing all pinned refs must restore pinned_count to 0 via unique_observer.
    pinned_refs.clear();
    for (const std::int32_t parent_id : pinned_parents) {
        EXPECT_EQ(parent_entries[static_cast<std::size_t>(parent_id)].pinned_count, 0);
    }
}

TEST_P(ParentFitEvictionTest, CachedGroupBorrowingEmptyParentsUsesShortcutAndMatchesWalk) {
    BlockPool& pool = SchedulerTestAccess::Pool(scheduler_);
    // Give compressor_tail (group 3, packing=5) 4 free holes so uncached
    // demands fit without needing empty parents while global_r2 (all pinned)
    // must borrow 3 empty parents from mixed-epoch global_r1.
    CacheBlockRef hold_tail = pool.AcquireBlock(/*group_id=*/3);
    ASSERT_TRUE(hold_tail);
    // 1 held + 4 free holes in compressor_tail (packing=5).

    // Fill 4 global_r2 (group 1, packing=4) parents and pin every block.
    std::vector<CacheBlockRef> pin_r2;
    for (int p = 0; p < 4; ++p) {
        for (int s = 0; s < 4; ++s) {
            CacheBlockRef ref = pool.AcquireBlock(/*group_id=*/1);
            ASSERT_TRUE(ref);
            const CacheKey key{
                .group_id = 1,
                .content_hash = ContentHash{"r2_pinned_" + std::to_string(p) + "_" + std::to_string(s)},
                .page_offset = 0,
            };
            Coordinator().GroupPrefixIndex(1).Register(pool, ref, key, static_cast<std::uint64_t>(50 + p), s,
                                                       CacheBoundaryKind::kChunk, nullptr, nullptr);
            pin_r2.push_back(std::move(ref));
        }
    }
    // Fill all remaining parents with mixed-epoch unpinned global_r1 (group 2, packing=6).
    int p1 = 0;
    while (pool.NumEmptyLcmBlocks() > 0) {
        std::vector<CacheBlockRef> refs;
        for (int s = 0; s < 6; ++s) {
            CacheBlockRef b = pool.AcquireBlock(/*group_id=*/2);
            if (!b) break;
            refs.push_back(std::move(b));
        }
        for (std::size_t s = 0; s < refs.size(); ++s) {
            const std::uint64_t epoch =
                (s + 1 == refs.size()) ? static_cast<std::uint64_t>(200 + p1) : static_cast<std::uint64_t>(1 + s);
            const CacheKey key{
                .group_id = 2,
                .content_hash = ContentHash{"r1_mixed_" + std::to_string(p1) + "_" + std::to_string(s)},
                .page_offset = 0,
            };
            Coordinator().GroupPrefixIndex(2).Register(pool, refs[s], key, epoch, static_cast<std::int32_t>(s),
                                                       CacheBoundaryKind::kChunk, nullptr, nullptr);
        }
        ++p1;
    }
    ASSERT_EQ(pool.NumEmptyLcmBlocks(), 0);
    for (const auto& entry : Coordinator().GroupPrefixIndex(1).EntriesByParent(pool)) {
        ASSERT_EQ(entry.pinned_count, entry.count);
    }

    // Uncached groups fit (swa=0, tail=2 <= 4 holes); global_r2 needs 12 blocks
    // (= 3 empty parents from mixed-epoch global_r1) and global_r1 needs 4 blocks.
    std::vector<BlockTable> tables(4);
    const std::vector<GroupDemand> demands{
        {.table = &tables[0], .extent = DenseGrowth{0}, .reserve_tokens = 0},
        {.table = &tables[1], .extent = DenseGrowth{96}, .reserve_tokens = 0},
        {.table = &tables[2], .extent = DenseGrowth{16}, .reserve_tokens = 0},
        {.table = &tables[3], .extent = DenseGrowth{4}, .reserve_tokens = 0},
    };
    CountingPlanner::shortcuts = 0;
    const auto shortcut = planAdmissionWith<CountingPlanner>(
        Coordinator().Store(), Coordinator().History().CheckpointAgingFor(CacheTier::kDevice),
        Coordinator().Prober().ProbePrefix({}), demands, std::nullopt, std::nullopt, {}, {}, false, nullptr);
    const auto walk = planAdmissionWith<WalkPlanner>(
        Coordinator().Store(), Coordinator().History().CheckpointAgingFor(CacheTier::kDevice),
        Coordinator().Prober().ProbePrefix({}), demands, std::nullopt, std::nullopt, {}, {}, false, nullptr);
    ASSERT_TRUE(shortcut.has_value());
    ASSERT_TRUE(walk.has_value());
    EXPECT_EQ(CountingPlanner::shortcuts, 1u);
    EXPECT_EQ(VictimsOf(*shortcut), VictimsOf(*walk));
    EXPECT_EQ(CopyInsOf(*shortcut), CopyInsOf(*walk));
}

TEST_P(ParentFitEvictionTest, CachedGroupOwnEmptiedParentWithRemainingUnpinnedMatchesWalk) {
    BlockPool& pool = SchedulerTestAccess::Pool(scheduler_);
    // global_r2 (group 1, packing=4) has:
    //   - parent P: 4 unpinned blocks at epochs {1, 1, 1, 30} (empties at 30)
    //   - parent R: 3 pinned blocks + 1 unpinned block X at epoch 20 (< 30)
    // global_r1 (group 2, packing=6) fills the remaining parents at epoch 40+.
    // Requesting 8 blocks of global_r2 requires emptying P (epoch 30) AND a
    // global_r1 parent (epoch 40), where Minimize trades P's epoch-30 block
    // against R's older epoch-20 block X.
    std::vector<CacheBlockRef> pinned;
    {
        std::vector<CacheBlockRef> p_refs;
        for (int s = 0; s < 4; ++s) p_refs.push_back(pool.AcquireBlock(/*group_id=*/1));
        for (int s = 0; s < 4; ++s) {
            const CacheKey key{
                .group_id = 1,
                .content_hash = ContentHash{"own_p_" + std::to_string(s)},
                .page_offset = 0,
            };
            Coordinator().GroupPrefixIndex(1).Register(pool, p_refs[s], key, s == 3 ? 30 : 1, s,
                                                       CacheBoundaryKind::kChunk, nullptr, nullptr);
        }
    }
    {
        std::vector<CacheBlockRef> r_refs;
        for (int s = 0; s < 4; ++s) r_refs.push_back(pool.AcquireBlock(/*group_id=*/1));
        for (int s = 0; s < 4; ++s) {
            const CacheKey key{
                .group_id = 1,
                .content_hash = ContentHash{"own_r_" + std::to_string(s)},
                .page_offset = 0,
            };
            Coordinator().GroupPrefixIndex(1).Register(pool, r_refs[s], key, 20, s, CacheBoundaryKind::kChunk, nullptr,
                                                       nullptr);
            if (s < 3) pinned.push_back(r_refs[s]);
        }
    }
    int p1 = 0;
    while (pool.NumEmptyLcmBlocks() > 0) {
        std::vector<CacheBlockRef> refs;
        for (int s = 0; s < 6; ++s) {
            CacheBlockRef b = pool.AcquireBlock(/*group_id=*/2);
            if (!b) break;
            refs.push_back(std::move(b));
        }
        for (std::size_t s = 0; s < refs.size(); ++s) {
            const CacheKey key{
                .group_id = 2,
                .content_hash = ContentHash{"own_r1_" + std::to_string(p1) + "_" + std::to_string(s)},
                .page_offset = 0,
            };
            Coordinator().GroupPrefixIndex(2).Register(pool, refs[s], key, static_cast<std::uint64_t>(40 + p1),
                                                       static_cast<std::int32_t>(s), CacheBoundaryKind::kChunk, nullptr,
                                                       nullptr);
        }
        ++p1;
    }
    ASSERT_EQ(pool.NumEmptyLcmBlocks(), 0);

    std::vector<BlockTable> tables(4);
    const std::vector<GroupDemand> demands{
        {.table = &tables[0], .extent = DenseGrowth{0}, .reserve_tokens = 0},
        {.table = &tables[1], .extent = DenseGrowth{64}, .reserve_tokens = 0},
        {.table = &tables[2], .extent = DenseGrowth{0}, .reserve_tokens = 0},
        {.table = &tables[3], .extent = DenseGrowth{0}, .reserve_tokens = 0},
    };
    const auto shortcut = planAdmissionWith<CountingPlanner>(
        Coordinator().Store(), Coordinator().History().CheckpointAgingFor(CacheTier::kDevice),
        Coordinator().Prober().ProbePrefix({}), demands, std::nullopt, std::nullopt, {}, {}, false, nullptr);
    const auto walk = planAdmissionWith<WalkPlanner>(
        Coordinator().Store(), Coordinator().History().CheckpointAgingFor(CacheTier::kDevice),
        Coordinator().Prober().ProbePrefix({}), demands, std::nullopt, std::nullopt, {}, {}, false, nullptr);
    ASSERT_TRUE(shortcut.has_value());
    ASSERT_TRUE(walk.has_value());
    EXPECT_EQ(VictimsOf(*shortcut), VictimsOf(*walk));
    EXPECT_EQ(CopyInsOf(*shortcut), CopyInsOf(*walk));
}

INSTANTIATE_TEST_SUITE_P(Shards, ParentFitEvictionTest, ::testing::Values(1, 2));

// Hybrid State + packed-KV + replayable-SWA layout (in miniature) to verify
// that Device parent-fit eviction matches the full candidate walk with
// multiple State groups, checkpoint aging (StaysAged), StateStep::kRelease
// (pure-hole demand), StateStep::kRotate (reclaim + empty parent), and
// mixed-epoch packed parents.
struct HybridDeviceParam {
    std::int32_t shards;
    std::int64_t checkpoint_retention_requests;
};

SchedulerConfig HybridFiveGroupConfig(std::int32_t parents, std::int32_t host_parents, std::int32_t shards,
                                      std::int64_t checkpoint_retention_requests) {
    SchedulerConfig config{};
    config.prefix_granularity = kPage;
    config.device_allocator.total_pages = parents + 1;
    config.host_allocator.total_pages = host_parents + 1;
    config.snapshot_allocator.total_pages = 1;
    config.max_retracted_requests = 0;
    config.max_scheduled_tokens = 64;
    config.max_batch_size = 8;
    config.max_resident_requests = 8;
    config.decode_input_tokens = 1;
    config.overlap_schedule_depth = 0;
    config.disable_l2_cache = host_parents == 0;
    config.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
    config.enable_l3_storage = false;
    config.enable_kv_cache_events = false;
    config.role = Role::kFused;
    config.disable_prefix_cache = false;
    config.prefix_replay_tokens = kPage;
    config.checkpoint_retention_requests = checkpoint_retention_requests;
    config.checkpoint_retention_leaf_distance = 0;
    const auto add_history = [&](const char* id, std::int32_t granularity, std::int32_t packing,
                                 std::int32_t group_shards, std::optional<std::int32_t> window) {
        config.cache_groups.push_back(CacheGroupConfig{
            .group_id = id,
            .block_granularity = granularity,
            .total_pages = parents * packing + 1,
            .cache_blocks_per_lcm_block = packing,
            .attn_kind = window ? AttnKind::kSlidingWindow : AttnKind::kFull,
            .sliding_window_tokens = window,
            .replayable = window.has_value(),
            .shard_count = group_shards,
        });
        if (host_parents > 0) {
            config.host_group_packing.push_back(packing);
        }
    };
    const auto add_state = [&](const char* id) {
        config.cache_groups.push_back(CacheGroupConfig{
            .group_id = id,
            .block_granularity = 0,
            .total_pages = parents + 1,
            .cache_blocks_per_lcm_block = 1,
            .attn_kind = AttnKind::kState,
            .shard_count = 1,
        });
        if (host_parents > 0) {
            config.host_group_packing.push_back(1);
        }
    };
    add_history("swa", 4, 1, 1, 8);
    add_history("full", 8, 4, shards, std::nullopt);
    add_history("packed", 4, 8, shards, std::nullopt);
    add_state("state_0");
    add_state("state_1");
    return config;
}

class HybridParentFitEvictionTest : public ::testing::TestWithParam<HybridDeviceParam> {
protected:
    HybridParentFitEvictionTest()
        : scheduler_{HybridFiveGroupConfig(/*parents=*/48, /*host_parents=*/0, GetParam().shards,
                                           GetParam().checkpoint_retention_requests)} {}

    CacheCoordinator& Coordinator() { return SchedulerTestAccess::Coordinator(scheduler_); }
    const BlockPool& Pool() { return SchedulerTestAccess::Pool(scheduler_); }

    bool Admit(Request& request, std::int32_t tokens, StateStep state_step) {
        const bool first_chunk = request.computed == 0;
        const std::span<const std::string> probed =
            first_chunk ? std::span<const std::string>{request.hashes}.first(
                              static_cast<std::size_t>(request.tokens.size() - 1) / kPage)
                        : std::span<const std::string>{};
        std::vector<GroupDemand> demands;
        demands.reserve(request.tables.size());
        for (std::size_t i = 0; i < request.tables.size(); ++i) {
            if (Coordinator().GroupIsState(i)) {
                demands.push_back(GroupDemand{.table = &request.tables[i], .extent = state_step, .reserve_tokens = 0});
            } else {
                demands.push_back(
                    GroupDemand{.table = &request.tables[i], .extent = DenseGrowth{tokens}, .reserve_tokens = 0});
            }
        }
        const std::optional<std::int32_t> computed =
            first_chunk ? std::nullopt : std::optional<std::int32_t>{request.computed};
        const std::vector<GroupDemand> replayed =
            Coordinator().Store().ReplayedDemands(Coordinator().Prober().ProbePrefix(probed), demands);
        const auto plan = [&]<typename Planner>(std::optional<std::int32_t> copy_in_point) {
            return planAdmissionWith<Planner>(
                Coordinator().Store(), Coordinator().History().CheckpointAgingFor(CacheTier::kDevice),
                Coordinator().Prober().ProbePrefix(probed), replayed.empty() ? demands : replayed, computed,
                copy_in_point, /*shapes=*/{}, /*claimed=*/{}, /*evicts_segments=*/false, nullptr);
        };
        const auto expect_same_plan = [&](std::optional<std::int32_t> copy_in_point) {
            const std::optional<AdmissionPlan> shortcut = plan.template operator()<CountingPlanner>(copy_in_point);
            const std::optional<AdmissionPlan> walk = plan.template operator()<WalkPlanner>(copy_in_point);
            EXPECT_EQ(shortcut.has_value(), walk.has_value());
            if (shortcut && walk) {
                EXPECT_EQ(VictimsOf(*shortcut), VictimsOf(*walk));
                EXPECT_EQ(CopyInsOf(*shortcut), CopyInsOf(*walk));
            }
            return walk.has_value();
        };
        const bool fits = expect_same_plan(std::nullopt);
        const auto prompt_tokens = static_cast<std::int32_t>(request.tokens.size());
        if (prompt_tokens % kPage != 0) {
            expect_same_plan(prompt_tokens);
        }

        const std::optional<AdmissionResult> result = Coordinator().Admit(
            Coordinator().Prober().ProbePrefix(probed), demands,
            first_chunk ? RequestProgress{} : RequestProgress{.num_computed_tokens = request.computed}, {},
            std::nullopt, first_chunk ? std::nullopt : std::optional<std::uint64_t>{request.access_epoch},
            /*session_id=*/{}, /*cache_group_id=*/{});
        EXPECT_EQ(result.has_value(), fits);
        if (!result) {
            return false;
        }
        if (first_chunk) {
            request.hit_pages = result->device_prefix_tokens / kPage;
            request.computed = result->device_prefix_tokens;
            request.access_epoch = result->access_epoch;
        }
        request.computed += tokens;
        return true;
    }

    void Finish(Request& request, bool publish_state) {
        const std::int32_t pages = request.computed / kPage;
        if (request.hit_pages < pages) {
            const std::size_t covered_tokens = static_cast<std::size_t>(pages) * static_cast<std::size_t>(kPage);
            const RequestProgress progress{
                .completed_pages =
                    CompletedPages{
                        .tokens = std::span<const std::int32_t>{request.tokens}.first(covered_tokens),
                        .prefix_hashes = std::span<const std::string>{request.hashes}.first(pages),
                        .first_new_prefix_page = request.hit_pages,
                        .publish_state = publish_state,
                        .boundary_kind = CacheBoundaryKind::kEndpoint,
                        .stream_completed_to_host = false,
                    },
                .num_computed_tokens = request.computed,
            };
            Coordinator().CacheCompletedBlocks(request.tables, progress, request.access_epoch);
        }
        request.tables.clear();
    }

    Scheduler scheduler_;
};

TEST_P(HybridParentFitEvictionTest, SelectsWhatTheWalkSelectsWithStateAndAging) {
    const HybridDeviceParam param = GetParam();
    std::mt19937 random(20261210 +
                        static_cast<std::uint32_t>(param.shards * 100 + param.checkpoint_retention_requests));
    std::vector<std::vector<std::int32_t>> histories;
    std::vector<Request> active;
    std::int32_t next_token = 1;
    CountingPlanner::shortcuts = 0;
    std::size_t aged_device_steps = 0;
    for (int step = 0; step < 12000; ++step) {
        const auto pick = [&](std::size_t size) { return static_cast<std::size_t>(random() % size); };
        const std::uint32_t action = random() % 10;
        if (action < 4 && active.size() < 6) {
            Request request;
            if (!histories.empty() && random() % 2 == 0) {
                const std::size_t recent = std::min<std::size_t>(histories.size(), 8);
                const std::vector<std::int32_t>& base = histories[histories.size() - 1 - pick(recent)];
                const std::size_t prefix_pages =
                    (random() % 2 == 0) ? (base.size() / kPage) : (1 + pick(base.size() / kPage));
                request.tokens.assign(base.begin(), base.begin() + static_cast<std::ptrdiff_t>(prefix_pages * kPage));
            }
            request.tokens.push_back(-next_token++);
            // Half page-aligned (publish full State checkpoints), half mid-page
            // (exercise copy-in pairs too).
            const std::size_t tail = (random() % 2 == 0) ? 0 : pick(kPage);
            const auto length = request.tokens.size() + kPage * (1 + pick(6)) + tail;
            while (request.tokens.size() < length) {
                request.tokens.push_back(next_token++);
            }
            if (tail == 0) {
                request.tokens.resize((request.tokens.size() / kPage) * kPage);
            }
            const TokenContainer container(request.tokens);
            request.hashes = ComputePrefixHashes(container.FullPrefixPages(kPage, false), "");
            request.tables.resize(static_cast<std::size_t>(Coordinator().NumGroups()));
            const std::int32_t chunk = kPage * (1 + static_cast<std::int32_t>(pick(3)));
            const std::int32_t hit = Coordinator()
                                         .Prober()
                                         .ProbePrefix(std::span<const std::string>{request.hashes}.first(
                                             (request.tokens.size() - 1) / kPage))
                                         .device.num_common_tokens;
            if (Admit(request, std::min<std::int32_t>(chunk, static_cast<std::int32_t>(request.tokens.size()) - hit),
                      StateStep{StateStep::Kind::kRotate})) {
                active.push_back(std::move(request));
            }
        } else if (action < 8 && !active.empty()) {
            const std::size_t index = pick(active.size());
            Request& request = active[index];
            const std::int32_t remaining = static_cast<std::int32_t>(request.tokens.size()) - request.computed;
            // Alternate kRotate (allocates a State block and reclaims slot 0)
            // and kRelease (zero State demand: pure-hole admission).
            const StateStep state_step =
                (random() % 2 == 0) ? StateStep{StateStep::Kind::kRelease} : StateStep{StateStep::Kind::kRotate};
            if (remaining == 0 ||
                !Admit(request, std::min<std::int32_t>(remaining, kPage * (1 + pick(3))), state_step)) {
                if (random() % 4 != 0) {
                    const bool publish_state = request.computed >= kPage && request.computed % kPage == 0;
                    Finish(request, publish_state);
                    histories.push_back(request.tokens);
                }
                active.erase(active.begin() + static_cast<std::ptrdiff_t>(index));
            }
        } else {
            std::vector<std::pair<std::uint32_t, CacheBlockLocation>> cached;
            for (std::uint32_t g = 0; g < static_cast<std::uint32_t>(Coordinator().NumGroups()); ++g) {
                Coordinator().GroupPrefixIndex(g).ForEachEntry(Pool(), [&](const CacheKey&, const auto& snapshot) {
                    if (!snapshot.pinned) cached.emplace_back(g, snapshot.location);
                });
            }
            for (int i = 0; i < 3 && !cached.empty(); ++i) {
                const auto [g, location] = cached[pick(cached.size())];
                CacheCoordinatorTestAccess::EvictCachedBlock(Coordinator(), g, location);
            }
        }
        const CheckpointAging dev_aging = Coordinator().History().CheckpointAgingFor(CacheTier::kDevice);
        if (dev_aging.tree != nullptr && dev_aging.cutoff_epoch > 0) {
            bool has_aged = false;
            for (std::int32_t d = dev_aging.tree->LeafDistance() + 1; d <= CheckpointTree::kMaxDistance; ++d) {
                dev_aging.tree->ForEachAged(CacheTier::kDevice, d, [&](const ContentHash&) { has_aged = true; });
            }
            if (has_aged) {
                ++aged_device_steps;
            }
        }
        if (HasFailure()) {
            FAIL() << "step " << step;
        }
    }
    for (Request& request : active) {
        request.tables.clear();
    }
    EXPECT_GT(CountingPlanner::shortcuts, 500u);
    if (param.checkpoint_retention_requests > 0) {
        EXPECT_GT(aged_device_steps, 20u);
    }
}

INSTANTIATE_TEST_SUITE_P(HybridShardsAndAging, HybridParentFitEvictionTest,
                         ::testing::Values(HybridDeviceParam{1, 0}, HybridDeviceParam{2, 0}, HybridDeviceParam{1, 2},
                                           HybridDeviceParam{2, 2}));

// Host-side differential harness: compares TierEvictionPlanner's parent-fit
// FitWhole against the full candidate walk, including State sibling expansion,
// Host checkpoint aging, multi-shard buckets, pinned parents, and partial
// batch placement fallback.
class WalkTierPlanner final : public TierEvictionPlanner {
public:
    using TierEvictionPlanner::TierEvictionPlanner;

protected:
    ParentFitOutcome planParentFit(std::span<const BlockPlacementDemand>) const override {
        return {.status = ParentFitStatus::kIneligible};
    }
};

class CountingTierPlanner final : public TierEvictionPlanner {
public:
    using TierEvictionPlanner::TierEvictionPlanner;
    static inline std::size_t shortcuts = 0;

protected:
    ParentFitOutcome planParentFit(std::span<const BlockPlacementDemand> block_demands) const override {
        ParentFitOutcome outcome = TierEvictionPlanner::planParentFit(block_demands);
        if (outcome.status == ParentFitStatus::kFit) {
            ++shortcuts;
        }
        return outcome;
    }
};

using TierMember = std::tuple<std::uint32_t, std::int32_t, std::int32_t>;

std::vector<std::vector<TierMember>> TierVictimsOf(std::span<const TierEvictionPlanner::VictimSet> victims) {
    std::vector<std::vector<TierMember>> out;
    out.reserve(victims.size());
    for (const TierEvictionPlanner::VictimSet& set : victims) {
        std::vector<TierMember>& members = out.emplace_back();
        for (const TierEvictionPlanner::Member& member : set.members) {
            members.emplace_back(member.group_id, member.location.lcm_block_id, member.location.slot_index);
        }
    }
    return out;
}

class HostParentFitEvictionTest : public ::testing::TestWithParam<std::int32_t> {
protected:
    HostParentFitEvictionTest()
        : scheduler_{HybridFiveGroupConfig(/*parents=*/32, /*host_parents=*/36, GetParam(),
                                           /*checkpoint_retention_requests=*/2)} {}

    CacheCoordinator& Coordinator() { return SchedulerTestAccess::Coordinator(scheduler_); }
    BlockPool& HostPool() { return *CacheCoordinatorTestAccess::Store(Coordinator()).HostPool(); }

    Scheduler scheduler_;
};

TEST_P(HostParentFitEvictionTest, TierPlannerMatchesWalkOnHybridHostPool) {
    const std::int32_t shards = GetParam();
    std::mt19937 random(20261211 + static_cast<std::uint32_t>(shards));
    const auto pick = [&](std::size_t size) { return static_cast<std::size_t>(random() % size); };

    CacheCoordinator& coordinator = Coordinator();
    CacheStore& store = CacheCoordinatorTestAccess::Store(coordinator);
    BlockPool& host_pool = HostPool();

    // Group indices from HybridFiveGroupConfig: 0=swa (replayable), 1=full,
    // 2=packed, 3=state_0, 4=state_1.
    constexpr std::array<std::uint32_t, 4> kHostGroups{1, 2, 3, 4};
    std::vector<std::vector<std::int32_t>> prompt_histories;
    std::int32_t next_token = 1;
    std::vector<CacheBlockRef> pinned_holds;

    // Seed Host with multi-branch checkpoints and packed KV pages across mixed epochs.
    const auto put_host_boundary = [&](const std::string& hash, std::uint64_t epoch, std::int32_t logical_index,
                                       bool include_state, bool pin_some) {
        for (const std::uint32_t g : kHostGroups) {
            if (!include_state && store.GroupIsState(g)) {
                continue;
            }
            const std::int32_t bucket = store.GroupIsState(g) ? 0 : static_cast<std::int32_t>(pick(shards));
            CacheBlockRef ref = coordinator.Host().AcquireHostBlock(g, bucket);
            if (!ref) {
                continue;
            }
            coordinator.GroupPrefixIndex(static_cast<std::int32_t>(g))
                .Register(host_pool, ref, CacheKey{.group_id = g, .content_hash = ContentHash{hash}}, epoch,
                          store.GroupIsState(g) ? -1 : logical_index, CacheBoundaryKind::kEndpoint,
                          /*newly_cached=*/nullptr, /*session=*/nullptr);
            if (pin_some && random() % 10 == 0 && pinned_holds.size() < 4) {
                pinned_holds.push_back(std::move(ref));
            }
        }
    };

    CountingTierPlanner::shortcuts = 0;
    std::size_t aged_host_steps = 0;
    for (int step = 0; step < 600; ++step) {
        if (step < 40 || random() % 3 == 0) {
            // Create or branch a prompt, admit+publish on Device so
            // CheckpointTree observes the chain and AdmissionHistory advances
            // the Host aging cutoff, then mirror the pages and checkpoint onto Host.
            std::vector<std::int32_t> tokens;
            if (!prompt_histories.empty() && random() % 3 != 0) {
                const std::size_t recent = std::min<std::size_t>(prompt_histories.size(), 6);
                const auto& base = prompt_histories[prompt_histories.size() - 1 - pick(recent)];
                const std::size_t prefix_pages = base.size() / kPage;
                tokens.assign(base.begin(), base.begin() + static_cast<std::ptrdiff_t>(prefix_pages * kPage));
            }
            tokens.push_back(-next_token++);
            const std::size_t length = tokens.size() + kPage * (1 + pick(2));
            while (tokens.size() < length) {
                tokens.push_back(next_token++);
            }
            tokens.resize((tokens.size() / kPage) * kPage);
            const TokenContainer container(tokens);
            const std::vector<std::string> hashes = ComputePrefixHashes(container.FullPrefixPages(kPage, false), "");
            std::uint64_t epoch = 0;
            {
                std::vector<BlockTable> tables(static_cast<std::size_t>(coordinator.NumGroups()));
                const auto probed = coordinator.Prober().ProbePrefix(hashes);
                const std::int32_t hit = probed.device.num_common_tokens;
                const std::int32_t remaining = static_cast<std::int32_t>(tokens.size()) - hit;
                if (remaining > 0) {
                    if (const auto admitted =
                            AdmitForTest(coordinator, tables, coordinator.Prober().ProbePrefix(hashes),
                                         GroupDemand{.extent = DenseGrowth{remaining}}, RequestProgress{})) {
                        epoch = admitted->access_epoch;
                        const std::int32_t hit_pages = admitted->device_prefix_tokens / kPage;
                        if (hit_pages < static_cast<std::int32_t>(hashes.size())) {
                            const RequestProgress progress{
                                .completed_pages =
                                    CompletedPages{
                                        .tokens = tokens,
                                        .prefix_hashes = hashes,
                                        .first_new_prefix_page = hit_pages,
                                        .publish_state = true,
                                        .boundary_kind = CacheBoundaryKind::kEndpoint,
                                        .stream_completed_to_host = false,
                                    },
                                .num_computed_tokens = static_cast<std::int32_t>(tokens.size()),
                            };
                            coordinator.CacheCompletedBlocks(tables, progress, epoch);
                        }
                    }
                }
            }
            if (epoch == 0) {
                epoch = CacheCoordinatorTestAccess::NextAccessEpoch(coordinator);
            }
            for (std::size_t p = 0; p < hashes.size(); ++p) {
                const bool is_end = (p + 1 == hashes.size());
                put_host_boundary(hashes[p], epoch, static_cast<std::int32_t>(p), is_end, /*pin_some=*/step >= 30);
            }
            prompt_histories.push_back(std::move(tokens));
        }
        const CheckpointAging host_aging = coordinator.History().CheckpointAgingFor(CacheTier::kHost);
        if (host_aging.tree != nullptr && host_aging.cutoff_epoch > 0) {
            bool has_aged_host = false;
            for (std::int32_t d = host_aging.tree->LeafDistance() + 1; d <= CheckpointTree::kMaxDistance; ++d) {
                host_aging.tree->ForEachAged(CacheTier::kHost, d, [&](const ContentHash&) { has_aged_host = true; });
            }
            if (has_aged_host) {
                ++aged_host_steps;
            }
        }
        if (!pinned_holds.empty() && random() % 4 == 0) {
            pinned_holds.erase(pinned_holds.begin() + static_cast<std::ptrdiff_t>(pick(pinned_holds.size())));
        }

        // Mix epochs inside Host parents by scattering random single-entry evictions.
        if (random() % 3 == 0) {
            std::vector<CacheKey> evictable;
            for (const std::uint32_t g : kHostGroups) {
                coordinator.GroupPrefixIndex(static_cast<std::int32_t>(g))
                    .ForEachEntry(host_pool, [&](const CacheKey& key, const auto& snap) {
                        if (!snap.pinned) evictable.push_back(key);
                    });
            }
            for (int k = 0; k < 2 && !evictable.empty(); ++k) {
                CacheCoordinatorTestAccess::EvictHostCachedBlock(coordinator, evictable[pick(evictable.size())]);
            }
        }

        // Build a random Host placement batch (covering small pure-hole demands,
        // cross-group parent demands, and oversized batches that trigger partial
        // placement fallback).
        const std::size_t batch_size = 1 + pick(20);
        std::vector<std::uint32_t> req_groups;
        std::vector<std::int32_t> req_buckets;
        req_groups.reserve(batch_size);
        req_buckets.reserve(batch_size);
        for (std::size_t r = 0; r < batch_size; ++r) {
            const std::uint32_t g = kHostGroups[pick(kHostGroups.size())];
            const std::int32_t b = store.GroupIsState(g) ? 0 : static_cast<std::int32_t>(pick(shards));
            req_groups.push_back(g);
            req_buckets.push_back(b);
        }

        // 1) Compare single-shot FitWhole (shortcut) vs Fit (walk) on the whole batch.
        std::vector<BlockPlacementDemand> full_demand = EmptyBlockDemands(store);
        for (std::size_t r = 0; r < batch_size; ++r) {
            ++full_demand[req_groups[r]].blocks_by_bucket[req_buckets[r]];
        }
        CountingTierPlanner fast_whole{store, coordinator.History(), host_pool, CacheTier::kHost};
        WalkTierPlanner walk_whole{store, coordinator.History(), host_pool, CacheTier::kHost};
        const bool fast_ok = fast_whole.FitWhole(full_demand);
        const bool walk_ok = walk_whole.Fit(full_demand);
        EXPECT_EQ(fast_ok, walk_ok) << "step " << step;
        if (fast_ok && walk_ok) {
            fast_whole.Minimize(full_demand);
            walk_whole.Minimize(full_demand);
            EXPECT_EQ(TierVictimsOf(fast_whole.Victims()), TierVictimsOf(walk_whole.Victims())) << "step " << step;
        }

        // 2) Compare AcquireHostBlocks's whole-first-then-row-fallback strategy
        //    against pure row-by-row WalkTierPlanner::Fit (exact parity on partial
        //    placements too).
        std::vector<std::size_t> fast_accepted;
        std::vector<std::vector<TierMember>> fast_victims;
        {
            CountingTierPlanner whole{store, coordinator.History(), host_pool, CacheTier::kHost};
            if (whole.FitWhole(full_demand)) {
                fast_accepted.resize(batch_size);
                std::iota(fast_accepted.begin(), fast_accepted.end(), 0);
                whole.Minimize(full_demand);
                fast_victims = TierVictimsOf(whole.Victims());
            } else {
                TierEvictionPlanner rows{store, coordinator.History(), host_pool, CacheTier::kHost};
                std::vector<BlockPlacementDemand> inc = EmptyBlockDemands(store);
                for (std::size_t r = 0; r < batch_size; ++r) {
                    auto& count = inc[req_groups[r]].blocks_by_bucket[req_buckets[r]];
                    ++count;
                    if (rows.Fit(inc))
                        fast_accepted.push_back(r);
                    else
                        --count;
                }
                rows.Minimize(inc);
                fast_victims = TierVictimsOf(rows.Victims());
            }
        }
        std::vector<std::size_t> walk_accepted;
        std::vector<std::vector<TierMember>> walk_victims;
        {
            WalkTierPlanner rows{store, coordinator.History(), host_pool, CacheTier::kHost};
            std::vector<BlockPlacementDemand> inc = EmptyBlockDemands(store);
            for (std::size_t r = 0; r < batch_size; ++r) {
                auto& count = inc[req_groups[r]].blocks_by_bucket[req_buckets[r]];
                ++count;
                if (rows.Fit(inc))
                    walk_accepted.push_back(r);
                else
                    --count;
            }
            rows.Minimize(inc);
            walk_victims = TierVictimsOf(rows.Victims());
        }
        EXPECT_EQ(fast_accepted, walk_accepted) << "step " << step;
        EXPECT_EQ(fast_victims, walk_victims) << "step " << step;

        if (HasFailure()) {
            FAIL() << "step " << step;
        }
    }
    pinned_holds.clear();
    EXPECT_GT(CountingTierPlanner::shortcuts, 100u);
    EXPECT_GT(aged_host_steps, 50u);
}

INSTANTIATE_TEST_SUITE_P(HostShards, HostParentFitEvictionTest, ::testing::Values(1, 2));

TEST(ParentFitEvictionSingleGroupTest, SkipsParentTrackingAndMatchesWalk) {
    SchedulerConfig config{};
    config.prefix_granularity = kPage;
    config.device_allocator.total_pages = 9;
    config.host_allocator.total_pages = 1;
    config.snapshot_allocator.total_pages = 1;
    config.max_retracted_requests = 0;
    config.max_scheduled_tokens = 64;
    config.max_batch_size = 4;
    config.max_resident_requests = 4;
    config.decode_input_tokens = 1;
    config.overlap_schedule_depth = 0;
    config.disable_l2_cache = true;
    config.enable_l3_storage = false;
    config.enable_kv_cache_events = false;
    config.role = Role::kFused;
    config.disable_prefix_cache = false;
    config.prefix_replay_tokens = kPage;
    config.checkpoint_retention_requests = 0;
    config.cache_groups.push_back(CacheGroupConfig{
        .group_id = "full_attention",
        .block_granularity = kPage,
        .total_pages = config.device_allocator.total_pages,
        .attn_kind = AttnKind::kFull,
    });

    Scheduler scheduler{config};
    CacheCoordinator& coordinator = SchedulerTestAccess::Coordinator(scheduler);
    BlockPool& pool = SchedulerTestAccess::Pool(scheduler);
    EXPECT_TRUE(coordinator.GroupPrefixIndex(0).EntriesByParent(pool).empty());

    for (int i = 0; i < 8; ++i) {
        CacheBlockRef block = pool.AcquireBlock(0);
        ASSERT_TRUE(block);
        const CacheKey key{
            .group_id = 0,
            .content_hash = ContentHash{"single_group_" + std::to_string(i)},
            .page_offset = 0,
        };
        coordinator.GroupPrefixIndex(0).Register(pool, block, key, static_cast<std::uint64_t>(i + 1), i,
                                                 CacheBoundaryKind::kChunk, nullptr, nullptr);
    }
    ASSERT_EQ(pool.NumEmptyLcmBlocks(), 0);

    std::vector<BlockTable> tables(1);
    const std::vector<GroupDemand> demands{
        {.table = &tables[0], .extent = DenseGrowth{3 * kPage}, .reserve_tokens = 0},
    };
    CountingPlanner::shortcuts = 0;
    const auto shortcut = planAdmissionWith<CountingPlanner>(
        coordinator.Store(), coordinator.History().CheckpointAgingFor(CacheTier::kDevice),
        coordinator.Prober().ProbePrefix({}), demands, std::nullopt, std::nullopt, {}, {}, false, nullptr);
    const auto walk = planAdmissionWith<WalkPlanner>(
        coordinator.Store(), coordinator.History().CheckpointAgingFor(CacheTier::kDevice),
        coordinator.Prober().ProbePrefix({}), demands, std::nullopt, std::nullopt, {}, {}, false, nullptr);
    ASSERT_TRUE(shortcut.has_value());
    ASSERT_TRUE(walk.has_value());
    EXPECT_EQ(CountingPlanner::shortcuts, 0u);
    EXPECT_EQ(VictimsOf(*shortcut), VictimsOf(*walk));
}

}  // namespace
}  // namespace tokenspeed::test
