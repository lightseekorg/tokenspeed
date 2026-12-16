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
                copy_in_point, /*shapes=*/{}, /*planned_claim_locations=*/{}, /*evicts_segments=*/false, nullptr);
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
                copy_in_point, /*shapes=*/{}, /*planned_claim_locations=*/{}, /*evicts_segments=*/false, nullptr);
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
    ParentFitOutcome planParentFit(std::span<const BlockPlacementDemand>,
                                   const CacheEvictionCandidates::LocationSet&) const override {
        return {.status = ParentFitStatus::kIneligible};
    }
};

class CountingTierPlanner final : public TierEvictionPlanner {
public:
    using TierEvictionPlanner::TierEvictionPlanner;
    static inline std::size_t shortcuts = 0;

protected:
    ParentFitOutcome planParentFit(std::span<const BlockPlacementDemand> block_demands,
                                   const CacheEvictionCandidates::LocationSet& protected_locations) const override {
        ParentFitOutcome outcome = TierEvictionPlanner::planParentFit(block_demands, protected_locations);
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

SchedulerConfig HybridFiveGroupDiskConfig(std::int32_t parents, std::int32_t host_parents, std::int32_t disk_parents,
                                          std::int32_t shards, std::int32_t checkpoint_retention_requests) {
    SchedulerConfig config = HybridFiveGroupConfig(parents, host_parents, shards, checkpoint_retention_requests);
    config.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
    config.disk_allocator.total_pages = disk_parents + 1;
    config.disk_config = DiskConfig{.max_operations = 4,
                                    .max_blocks_per_operation = 64,
                                    .max_host_blocks = 64,
                                    .max_write_host_blocks = 64,
                                    .max_queued_cleanings = 64,
                                    .min_prefetch_tokens = 1,
                                    .wait_timeout_us = 1000,
                                    .ready_timeout_us = 1000};
    return config;
}

class HostDiskParentFitEvictionTest : public ::testing::TestWithParam<std::int32_t> {
protected:
    HostDiskParentFitEvictionTest()
        : scheduler_{HybridFiveGroupDiskConfig(/*parents=*/32, /*host_parents=*/36, /*disk_parents=*/48, GetParam(),
                                               /*checkpoint_retention_requests=*/2)} {}

    CacheCoordinator& Coordinator() { return SchedulerTestAccess::Coordinator(scheduler_); }
    BlockPool& HostPool() { return *CacheCoordinatorTestAccess::Store(Coordinator()).HostPool(); }
    BlockPool& DiskPool() { return *CacheCoordinatorTestAccess::Store(Coordinator()).DiskPool(); }

    Scheduler scheduler_;
};

TEST_P(HostDiskParentFitEvictionTest, CleanFirstHostAndDiskTierParentFit) {
    const std::int32_t shards = GetParam();
    std::mt19937 random(20261215 + static_cast<std::uint32_t>(shards));
    const auto pick = [&](std::size_t size) { return static_cast<std::size_t>(random() % size); };

    CacheCoordinator& coordinator = Coordinator();
    CacheStore& store = CacheCoordinatorTestAccess::Store(coordinator);
    BlockPool& host_pool = HostPool();
    BlockPool& disk_pool = DiskPool();

    constexpr std::array<std::uint32_t, 4> kHostGroups{1, 2, 3, 4};
    std::vector<std::vector<std::int32_t>> prompt_histories;
    std::int32_t next_token = 1;
    std::vector<CacheBlockRef> host_pins;
    std::vector<CacheBlockRef> disk_pins;

    const auto put_host_and_maybe_disk = [&](const std::string& hash, std::uint64_t epoch, std::int32_t logical_index,
                                             bool include_state, bool pin_some, int clean_mode) {
        // clean_mode: 0=dirty, 1=full clean on Disk, 2=partial clean (mix clean+dirty in same parent / multi-State)
        for (const std::uint32_t g : kHostGroups) {
            if (!include_state && store.GroupIsState(g)) {
                continue;
            }
            const std::int32_t bucket = store.GroupIsState(g) ? 0 : static_cast<std::int32_t>(pick(shards));
            CacheBlockRef ref = coordinator.Host().AcquireHostBlock(g, bucket);
            if (!ref) {
                continue;
            }
            const CacheKey key{.group_id = g, .content_hash = ContentHash{hash}};
            coordinator.GroupPrefixIndex(static_cast<std::int32_t>(g))
                .Register(host_pool, ref, key, epoch, store.GroupIsState(g) ? -1 : logical_index,
                          CacheBoundaryKind::kEndpoint, /*newly_cached=*/nullptr, /*session=*/nullptr);
            const bool copy_to_disk = (clean_mode == 1) || (clean_mode == 2 && (g % 2 == 1));
            if (copy_to_disk) {
                const std::array<std::uint32_t, 1> dg{g};
                const std::array<std::int32_t, 1> db{bucket};
                auto disk_alloc = coordinator.Disk().AcquireDiskBlocks(dg, db);
                if (disk_alloc.allocated == 1u) {
                    const auto snap =
                        coordinator.GroupPrefixIndex(static_cast<std::int32_t>(g)).Inspect(host_pool, key);
                    if (snap) {
                        coordinator.Disk().CacheDiskBlock(disk_alloc.blocks[0], key, snap->metadata);
                        if (pin_some && random() % 12 == 0 && disk_pins.size() < 4) {
                            disk_pins.push_back(std::move(disk_alloc.blocks[0]));
                        }
                    }
                }
            }
            if (pin_some && random() % 10 == 0 && host_pins.size() < 4) {
                host_pins.push_back(std::move(ref));
            }
        }
    };

    const auto count_dirty_host_victims = [&](std::span<const TierEvictionPlanner::VictimSet> victims) {
        std::size_t dirty = 0;
        for (const auto& set : victims) {
            for (const auto& m : set.members) {
                const auto key = store.Groups()[m.group_id].Index().KeyOf(host_pool, m.location);
                if (!key || !store.Groups()[m.group_id].Index().Contains(disk_pool, *key)) {
                    ++dirty;
                }
            }
        }
        return dirty;
    };

    CountingTierPlanner::shortcuts = 0;
    std::size_t host_shortcuts = 0;
    std::size_t disk_shortcuts = 0;
    std::size_t clean_only_steps = 0;
    std::size_t mixed_phase_steps = 0;
    std::size_t total_fast_mixed_dirty = 0;
    std::size_t total_walk_mixed_dirty = 0;

    for (int step = 0; step < 600; ++step) {
        if (step < 40 || random() % 3 == 0) {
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
                    // Drain write-back segments so Device evictions do not keep
                    // Host blocks pinned across steps.
                    (void)coordinator.TakeEvictedSegments();
                }
            }
            if (epoch == 0) {
                epoch = CacheCoordinatorTestAccess::NextAccessEpoch(coordinator);
            }
            const int roll = static_cast<int>(pick(4));
            const int clean_mode = (roll == 0) ? 0 : (roll == 3 ? 2 : 1);
            for (std::size_t p = 0; p < hashes.size(); ++p) {
                const bool is_end = (p + 1 == hashes.size());
                put_host_and_maybe_disk(hashes[p], epoch, static_cast<std::int32_t>(p), is_end,
                                        /*pin_some=*/step >= 30, clean_mode);
            }
            prompt_histories.push_back(std::move(tokens));
        }

        if (!host_pins.empty() && random() % 4 == 0) {
            host_pins.erase(host_pins.begin() + static_cast<std::ptrdiff_t>(pick(host_pins.size())));
        }
        if (!disk_pins.empty() && random() % 4 == 0) {
            disk_pins.erase(disk_pins.begin() + static_cast<std::ptrdiff_t>(pick(disk_pins.size())));
        }

        // Scatter single-entry Host evictions (creates dead/gap nodes & mixed-epoch parents).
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

        const std::size_t batch_size = 1 + pick(18);
        std::vector<BlockPlacementDemand> full_demand = EmptyBlockDemands(store);
        for (std::size_t r = 0; r < batch_size; ++r) {
            const std::uint32_t g = kHostGroups[pick(kHostGroups.size())];
            const std::int32_t b = store.GroupIsState(g) ? 0 : static_cast<std::int32_t>(pick(shards));
            ++full_demand[g].blocks_by_bucket[b];
        }

        // 1) Host + Disk Clean-First Parent-Fit vs Clean-First Walk.
        const std::size_t before_host = CountingTierPlanner::shortcuts;
        CountingTierPlanner fast_host{store, coordinator.History(), host_pool, CacheTier::kHost};
        WalkTierPlanner walk_host{store, coordinator.History(), host_pool, CacheTier::kHost};
        const bool fast_host_ok = fast_host.FitWhole(full_demand);
        const bool walk_host_ok = walk_host.Fit(full_demand);
        EXPECT_EQ(fast_host_ok, walk_host_ok) << "host step " << step;
        host_shortcuts += CountingTierPlanner::shortcuts - before_host;
        if (fast_host_ok && walk_host_ok) {
            fast_host.Minimize(full_demand);
            walk_host.Minimize(full_demand);
            const std::size_t fast_dirty = count_dirty_host_victims(fast_host.Victims());
            const std::size_t walk_dirty = count_dirty_host_victims(walk_host.Victims());
            EXPECT_EQ(TierVictimsOf(fast_host.Victims()), TierVictimsOf(walk_host.Victims()))
                << "clean-first fast path and fallback must select identical victims at step " << step;
            if (walk_dirty == 0) {
                EXPECT_EQ(fast_dirty, 0u) << "clean-first parent-fit must not evict dirty entries when clean suffices"
                                          << " at step " << step;
                if (!fast_host.Victims().empty()) {
                    ++clean_only_steps;
                }
            } else {
                total_fast_mixed_dirty += fast_dirty;
                total_walk_mixed_dirty += walk_dirty;
                if (fast_dirty > 0) {
                    ++mixed_phase_steps;
                }
            }
            // Verify minimized fast victims still satisfy the full demand.
            ShadowOccupancy verify_shadow{host_pool, store.Groups()};
            for (const auto& set : fast_host.Victims()) {
                for (const auto& m : set.members) {
                    verify_shadow.Remove(m.group_id, m.location);
                }
            }
            EXPECT_TRUE(verify_shadow.Fits(full_demand)) << "host step " << step;
        }

        // 2) Disk tier Parent-Fit vs Walk (must be bit-exact!).
        const std::size_t before_disk = CountingTierPlanner::shortcuts;
        CountingTierPlanner fast_disk{store, coordinator.History(), disk_pool, CacheTier::kDisk};
        WalkTierPlanner walk_disk{store, coordinator.History(), disk_pool, CacheTier::kDisk};
        const bool fast_disk_ok = fast_disk.FitWhole(full_demand);
        const bool walk_disk_ok = walk_disk.Fit(full_demand);
        EXPECT_EQ(fast_disk_ok, walk_disk_ok) << "disk step " << step;
        disk_shortcuts += CountingTierPlanner::shortcuts - before_disk;
        if (fast_disk_ok && walk_disk_ok) {
            fast_disk.Minimize(full_demand);
            walk_disk.Minimize(full_demand);
            EXPECT_EQ(TierVictimsOf(fast_disk.Victims()), TierVictimsOf(walk_disk.Victims())) << "disk step " << step;
        }

        if (HasFailure()) {
            FAIL() << "step " << step;
        }
    }
    host_pins.clear();
    disk_pins.clear();
    EXPECT_GT(host_shortcuts, 100u);
    EXPECT_GT(disk_shortcuts, 50u);
    EXPECT_GT(clean_only_steps, 20u);
    EXPECT_GT(mixed_phase_steps, 20u);
    // In mixed-phase fallthrough, deferred mixed parents rank by all-slot
    // newest epoch; in aggregate, parent-fit must not lose more dirty entries
    // than the block-by-block walk.
    EXPECT_LE(total_fast_mixed_dirty, total_walk_mixed_dirty);
}

TEST_P(HostDiskParentFitEvictionTest, FallbackCleanOrderMatchesFastPathOnTiedEpoch) {
    CacheCoordinator& coordinator = Coordinator();
    CacheStore& store = CacheCoordinatorTestAccess::Store(coordinator);
    BlockPool& host_pool = HostPool();

    // Group 1 is a packed Full KV group (packing = 4). Fill all Host parents
    // so only one clean packed parent of group 1 exists at a single tied epoch
    // with distinct logical_block_index (0..3) and boundary kinds (kChunk on
    // root/interior, kEndpoint on leaf), plus newer dirty State parents filling
    // the rest of the pool.
    constexpr std::uint32_t kKvGroup = 1;
    const std::uint64_t tied_epoch = CacheCoordinatorTestAccess::NextAccessEpoch(coordinator);
    std::vector<CacheBlockLocation> kv_locations;
    std::vector<std::int32_t> tokens(4 * kPage);
    std::iota(tokens.begin(), tokens.end(), 100);
    const TokenContainer container(tokens);
    const std::vector<std::string> hashes = ComputePrefixHashes(container.FullPrefixPages(kPage, false), "");
    ASSERT_EQ(hashes.size(), 4u);

    for (std::int32_t p = 0; p < 4; ++p) {
        CacheBlockRef hblk = coordinator.Host().AcquireHostBlock(kKvGroup, 0);
        ASSERT_TRUE(hblk);
        const CacheKey key{.group_id = kKvGroup, .content_hash = ContentHash{hashes[static_cast<std::size_t>(p)]}};
        const CacheBoundaryKind kind = (p == 3) ? CacheBoundaryKind::kEndpoint : CacheBoundaryKind::kChunk;
        coordinator.GroupPrefixIndex(kKvGroup).Register(host_pool, hblk, key, tied_epoch, p, kind, nullptr, nullptr);
        const auto snap = coordinator.GroupPrefixIndex(kKvGroup).Inspect(host_pool, key);
        ASSERT_TRUE(snap.has_value());
        kv_locations.push_back(snap->location);

        const std::array<std::uint32_t, 1> dg{kKvGroup};
        const std::array<std::int32_t, 1> db{0};
        auto disk_alloc = coordinator.Disk().AcquireDiskBlocks(dg, db);
        ASSERT_EQ(disk_alloc.allocated, 1u);
        coordinator.Disk().CacheDiskBlock(disk_alloc.blocks[0], key, snap->metadata);
    }
    // Pin slot 0 on Host? No — leave all 4 slots unpinned so the tie-break
    // between slot 0 (logical_index=0, kChunk) and slot 3 (logical_index=3,
    // kEndpoint) is tested directly. Fill remaining Host parents with dirty
    // State entries so the pool is completely full.
    std::int32_t fill_seed = 10000;
    while (host_pool.NumEmptyLcmBlocks() > 0) {
        const std::uint64_t ep = CacheCoordinatorTestAccess::NextAccessEpoch(coordinator);
        std::vector<std::int32_t> fill_tokens(kPage, fill_seed++);
        const TokenContainer fc(fill_tokens);
        const auto fhashes = ComputePrefixHashes(fc.FullPrefixPages(kPage, false), "");
        CacheBlockRef sblk = coordinator.Host().AcquireHostBlock(3, 0);
        ASSERT_TRUE(sblk);
        const CacheKey key{.group_id = 3, .content_hash = ContentHash{fhashes[0]}};
        coordinator.GroupPrefixIndex(3).Register(host_pool, sblk, key, ep, -1, CacheBoundaryKind::kEndpoint, nullptr,
                                                 nullptr);
    }

    // Demand 1 block in group 1 (bucket 0): needs only 1 clean hole from the
    // tied-epoch parent. Both FitWhole (fast path) and Fit (fallback) must pick
    // the exact same victim using CacheEvictionCandidates::Before (not slot 0
    // by physical order).
    std::vector<BlockPlacementDemand> demand = EmptyBlockDemands(store);
    demand[kKvGroup].blocks_by_bucket[0] = 1;

    CountingTierPlanner fast{store, coordinator.History(), host_pool, CacheTier::kHost};
    WalkTierPlanner fallback{store, coordinator.History(), host_pool, CacheTier::kHost};
    ASSERT_TRUE(fast.FitWhole(demand));
    ASSERT_TRUE(fallback.Fit(demand));
    fast.Minimize(demand);
    fallback.Minimize(demand);

    const auto fast_victims = TierVictimsOf(fast.Victims());
    const auto fallback_victims = TierVictimsOf(fallback.Victims());
    ASSERT_EQ(fast_victims.size(), 1u);
    EXPECT_EQ(fallback_victims, fast_victims);
    // Must not evict root page (logical_index = 0) before deeper/higher-tier pages.
    EXPECT_NE(fallback.Victims()[0].members[0].location, kv_locations[0]);
}

TEST_P(HostDiskParentFitEvictionTest, Phase2ReopenedHoleDrainsRemainingCleanHolesBeforeDirty) {
    // Reproduces: Phase 1 pauses Group 1's CleanHoleCursors after taking a
    // clean hole from P1; Phase 2 empties P1 for another group, reopening Group
    // 1's hole shortfall. Phase 2 must resume CleanHoleCursors and take the
    // remaining clean slot in P2 instead of evicting P2's older dirty slot.
    CacheCoordinator& coordinator = Coordinator();
    CacheStore& store = CacheCoordinatorTestAccess::Store(coordinator);
    BlockPool& host_pool = HostPool();

    constexpr std::uint32_t kPackedGroup = 1;  // packing = 4
    constexpr std::uint32_t kStateGroup = 3;   // packing = 1
    std::int32_t seed = 20000;
    const auto make_hash = [&]() {
        std::vector<std::int32_t> tokens(kPage, seed++);
        const TokenContainer tc(tokens);
        return ComputePrefixHashes(tc.FullPrefixPages(kPage, false), "")[0];
    };
    const std::int32_t shards = GetParam();
    const auto put_entry = [&](std::uint32_t g, std::int32_t bucket, std::uint64_t ep, bool copy_disk, bool pin_host,
                               std::vector<CacheBlockRef>& pins) -> CacheBlockLocation {
        CacheBlockRef hblk = coordinator.Host().AcquireHostBlock(g, bucket);
        FatalCheck(static_cast<bool>(hblk), "failed to acquire Host block in setup");
        const CacheKey key{.group_id = g, .content_hash = ContentHash{make_hash()}};
        coordinator.GroupPrefixIndex(static_cast<std::int32_t>(g))
            .Register(host_pool, hblk, key, ep, store.GroupIsState(g) ? -1 : 0, CacheBoundaryKind::kEndpoint, nullptr,
                      nullptr);
        const auto snap = coordinator.GroupPrefixIndex(static_cast<std::int32_t>(g)).Inspect(host_pool, key);
        FatalCheck(snap.has_value(), "registered Host entry missing");
        if (copy_disk) {
            const std::array<std::uint32_t, 1> dg{g};
            const std::array<std::int32_t, 1> db{bucket};
            auto dalloc = coordinator.Disk().AcquireDiskBlocks(dg, db);
            FatalCheck(dalloc.allocated == 1u, "failed to acquire Disk block in setup");
            coordinator.Disk().CacheDiskBlock(dalloc.blocks[0], key, snap->metadata);
        }
        if (pin_host) {
            pins.push_back(std::move(hblk));
        }
        return snap->location;
    };

    std::vector<CacheBlockRef> pins;
    // P1 (kPackedGroup, 4 slots across shards): [clean@3 (b0), dirty@7 (b1%s), dirty@11 (b0), dirty@12 (b1%s)]
    const auto p1_clean = put_entry(kPackedGroup, 0, 3, /*copy_disk=*/true, /*pin_host=*/false, pins);
    const auto p1_d1 = put_entry(kPackedGroup, 1 % shards, 7, /*copy_disk=*/false, /*pin_host=*/false, pins);
    const auto p1_d2 = put_entry(kPackedGroup, 0, 11, /*copy_disk=*/false, /*pin_host=*/false, pins);
    const auto p1_d3 = put_entry(kPackedGroup, 1 % shards, 12, /*copy_disk=*/false, /*pin_host=*/false, pins);
    ASSERT_EQ(p1_clean.lcm_block_id, p1_d1.lcm_block_id);
    ASSERT_EQ(p1_clean.lcm_block_id, p1_d2.lcm_block_id);
    ASSERT_EQ(p1_clean.lcm_block_id, p1_d3.lcm_block_id);

    // P2 (kPackedGroup, 4 slots across shards): [dirty@15 (b0), clean@19 (b0), pinned@23 (b1%s), pinned@24 (b1%s)]
    const auto p2_dirty = put_entry(kPackedGroup, 0, 15, /*copy_disk=*/false, /*pin_host=*/false, pins);
    const auto p2_clean = put_entry(kPackedGroup, 0, 19, /*copy_disk=*/true, /*pin_host=*/false, pins);
    const auto p2_pin1 = put_entry(kPackedGroup, 1 % shards, 23, /*copy_disk=*/false, /*pin_host=*/true, pins);
    const auto p2_pin2 = put_entry(kPackedGroup, 1 % shards, 24, /*copy_disk=*/false, /*pin_host=*/true, pins);
    ASSERT_EQ(p2_dirty.lcm_block_id, p2_clean.lcm_block_id);
    ASSERT_EQ(p2_dirty.lcm_block_id, p2_pin1.lcm_block_id);
    ASSERT_EQ(p2_dirty.lcm_block_id, p2_pin2.lcm_block_id);
    ASSERT_NE(p1_clean.lcm_block_id, p2_dirty.lcm_block_id);

    // Fill all remaining Host parents with pinned State blocks so P1 is the
    // only emptiable parent in the pool.
    std::uint64_t fill_ep = 30;
    while (host_pool.NumEmptyLcmBlocks() > 0) {
        (void)put_entry(kStateGroup, 0, fill_ep++, /*copy_disk=*/false, /*pin_host=*/true, pins);
    }

    // Demand: 1 block in kPackedGroup + 1 block in kStateGroup.
    std::vector<BlockPlacementDemand> demand = EmptyBlockDemands(store);
    demand[kPackedGroup].blocks_by_bucket[0] = 1;
    demand[kStateGroup].blocks_by_bucket[0] = 1;

    CountingTierPlanner fast{store, coordinator.History(), host_pool, CacheTier::kHost};
    WalkTierPlanner walk{store, coordinator.History(), host_pool, CacheTier::kHost};
    ASSERT_TRUE(fast.FitWhole(demand));
    ASSERT_TRUE(walk.Fit(demand));
    fast.Minimize(demand);
    walk.Minimize(demand);

    EXPECT_EQ(TierVictimsOf(fast.Victims()), TierVictimsOf(walk.Victims()));
    bool took_p2_clean = false;
    bool took_p2_dirty = false;
    for (const auto& set : fast.Victims()) {
        for (const auto& m : set.members) {
            if (m.location == p2_clean) took_p2_clean = true;
            if (m.location == p2_dirty) took_p2_dirty = true;
        }
    }
    EXPECT_TRUE(took_p2_clean) << "Phase 2 must take P2's remaining clean hole";
    EXPECT_FALSE(took_p2_dirty) << "P2's older dirty entry must survive";
}

TEST_P(HostDiskParentFitEvictionTest, Phase2MixedDonorParentRanksByNewestDirtyChild) {
    // Reproduces: an untouched mixed donor parent P1=[dirty@3, clean@17, ...]
    // must rank ahead of an all-dirty parent P2=[dirty@11, dirty@15, ...] in
    // Phase 2 so only the older dirty entries + Disk-backed clean entries are
    // evicted, preserving P2's newer dirty entries.
    CacheCoordinator& coordinator = Coordinator();
    CacheStore& store = CacheCoordinatorTestAccess::Store(coordinator);
    BlockPool& host_pool = HostPool();

    constexpr std::uint32_t kPackedGroup = 1;  // packing = 4
    constexpr std::uint32_t kStateGroup = 3;   // packing = 1
    std::int32_t seed = 30000;
    const auto make_hash = [&]() {
        std::vector<std::int32_t> tokens(kPage, seed++);
        const TokenContainer tc(tokens);
        return ComputePrefixHashes(tc.FullPrefixPages(kPage, false), "")[0];
    };
    const std::int32_t shards = GetParam();
    const auto put_entry = [&](std::uint32_t g, std::int32_t bucket, std::uint64_t ep, bool copy_disk, bool pin_host,
                               std::vector<CacheBlockRef>& pins) -> CacheBlockLocation {
        CacheBlockRef hblk = coordinator.Host().AcquireHostBlock(g, bucket);
        FatalCheck(static_cast<bool>(hblk), "failed to acquire Host block in setup");
        const CacheKey key{.group_id = g, .content_hash = ContentHash{make_hash()}};
        coordinator.GroupPrefixIndex(static_cast<std::int32_t>(g))
            .Register(host_pool, hblk, key, ep, store.GroupIsState(g) ? -1 : 0, CacheBoundaryKind::kEndpoint, nullptr,
                      nullptr);
        const auto snap = coordinator.GroupPrefixIndex(static_cast<std::int32_t>(g)).Inspect(host_pool, key);
        FatalCheck(snap.has_value(), "registered Host entry missing");
        if (copy_disk) {
            const std::array<std::uint32_t, 1> dg{g};
            const std::array<std::int32_t, 1> db{bucket};
            auto dalloc = coordinator.Disk().AcquireDiskBlocks(dg, db);
            FatalCheck(dalloc.allocated == 1u, "failed to acquire Disk block in setup");
            coordinator.Disk().CacheDiskBlock(dalloc.blocks[0], key, snap->metadata);
        }
        if (pin_host) {
            pins.push_back(std::move(hblk));
        }
        return snap->location;
    };

    std::vector<CacheBlockRef> pins;
    // P1 (mixed): [dirty@3, clean@17, clean@18, clean@19] -> newest dirty = 3
    const auto p1_dirty = put_entry(kPackedGroup, 0, 3, /*copy_disk=*/false, /*pin_host=*/false, pins);
    const auto p1_c1 = put_entry(kPackedGroup, 1 % shards, 17, /*copy_disk=*/true, /*pin_host=*/false, pins);
    const auto p1_c2 = put_entry(kPackedGroup, 0, 18, /*copy_disk=*/true, /*pin_host=*/false, pins);
    const auto p1_c3 = put_entry(kPackedGroup, 1 % shards, 19, /*copy_disk=*/true, /*pin_host=*/false, pins);
    ASSERT_EQ(p1_dirty.lcm_block_id, p1_c1.lcm_block_id);
    ASSERT_EQ(p1_dirty.lcm_block_id, p1_c2.lcm_block_id);
    ASSERT_EQ(p1_dirty.lcm_block_id, p1_c3.lcm_block_id);

    // P2 (all dirty): [dirty@11, dirty@12, dirty@14, dirty@15] -> newest dirty = 15
    const auto p2_d1 = put_entry(kPackedGroup, 0, 11, /*copy_disk=*/false, /*pin_host=*/false, pins);
    const auto p2_d2 = put_entry(kPackedGroup, 1 % shards, 12, /*copy_disk=*/false, /*pin_host=*/false, pins);
    const auto p2_d3 = put_entry(kPackedGroup, 0, 14, /*copy_disk=*/false, /*pin_host=*/false, pins);
    const auto p2_d4 = put_entry(kPackedGroup, 1 % shards, 15, /*copy_disk=*/false, /*pin_host=*/false, pins);
    ASSERT_EQ(p2_d1.lcm_block_id, p2_d2.lcm_block_id);
    ASSERT_EQ(p2_d1.lcm_block_id, p2_d3.lcm_block_id);
    ASSERT_EQ(p2_d1.lcm_block_id, p2_d4.lcm_block_id);
    ASSERT_NE(p1_dirty.lcm_block_id, p2_d1.lcm_block_id);

    // Fill remaining Host parents with pinned State blocks.
    std::uint64_t fill_ep = 30;
    while (host_pool.NumEmptyLcmBlocks() > 0) {
        (void)put_entry(kStateGroup, 0, fill_ep++, /*copy_disk=*/false, /*pin_host=*/true, pins);
    }

    // Demand: 1 State block (Group 1 has zero demand of its own).
    std::vector<BlockPlacementDemand> demand = EmptyBlockDemands(store);
    demand[kStateGroup].blocks_by_bucket[0] = 1;

    CountingTierPlanner fast{store, coordinator.History(), host_pool, CacheTier::kHost};
    WalkTierPlanner walk{store, coordinator.History(), host_pool, CacheTier::kHost};
    ASSERT_TRUE(fast.FitWhole(demand));
    ASSERT_TRUE(walk.Fit(demand));
    fast.Minimize(demand);
    walk.Minimize(demand);

    EXPECT_EQ(TierVictimsOf(fast.Victims()), TierVictimsOf(walk.Victims()));
    for (const auto& set : fast.Victims()) {
        for (const auto& m : set.members) {
            EXPECT_EQ(m.location.lcm_block_id, p1_dirty.lcm_block_id)
                << "P1 (newest dirty @ 3) must empty before P2 (all dirty @ 15)";
        }
    }
}

TEST(DiskParentFitEscalationTest, SmallUnfragmentedSkipsParentPassAndProtectedFragmentedEscalates) {
    // Pool >= 256 parents with packed non-State group (packing = 4):
    // 1) Small unfragmented 1-page demand finishes in budgeted Fit() without
    //    invoking PlanParentFitEviction().
    // 2) Fragmented demand with protected_locations exceeds budget, escalates
    //    to PlanParentFitEviction(), matches walk, and never evicts protected
    //    locations.
    Scheduler scheduler{HybridFiveGroupDiskConfig(/*parents=*/32, /*host_parents=*/32, /*disk_parents=*/512,
                                                  /*shards=*/1, /*checkpoint_retention_requests=*/0)};
    CacheCoordinator& coordinator = SchedulerTestAccess::Coordinator(scheduler);
    CacheStore& store = CacheCoordinatorTestAccess::Store(coordinator);
    BlockPool& disk_pool = *store.DiskPool();

    constexpr std::uint32_t kPackedGroup = 1;  // packing = 4
    constexpr std::uint32_t kStateGroup = 3;   // packing = 1
    std::int32_t seed = 40000;
    const auto make_hash = [&]() {
        std::vector<std::int32_t> tokens(kPage, seed++);
        const TokenContainer tc(tokens);
        return ComputePrefixHashes(tc.FullPrefixPages(kPage, false), "")[0];
    };

    // Populate 400 packed KV parents (1,600 entries) on Disk at epochs 1..400.
    std::vector<CacheBlockLocation> kv_slot0_locs;
    for (int p = 0; p < 400; ++p) {
        const std::uint64_t ep = static_cast<std::uint64_t>(p + 1);
        for (int s = 0; s < 4; ++s) {
            const std::array<std::uint32_t, 1> g{kPackedGroup};
            const std::array<std::int32_t, 1> b{0};
            auto alloc = coordinator.Disk().AcquireDiskBlocks(g, b);
            ASSERT_EQ(alloc.allocated, 1u);
            const CacheKey key{.group_id = kPackedGroup, .content_hash = ContentHash{make_hash()}};
            PrefixCacheIndex::CachedBlockMetadata meta;
            meta.eviction.last_access_epoch = ep;
            meta.eviction.logical_block_index = s;
            meta.eviction.boundary_kind = CacheBoundaryKind::kEndpoint;
            coordinator.Disk().CacheDiskBlock(alloc.blocks[0], key, meta);
            if (s == 0) {
                const auto loc = store.LocationOf(disk_pool, kPackedGroup, key);
                ASSERT_TRUE(loc.has_value());
                kv_slot0_locs.push_back(*loc);
            }
        }
    }
    // Fill remaining 112 Disk parents with newer State entries (epoch 1000+).
    std::uint64_t state_ep = 1000;
    while (disk_pool.NumEmptyLcmBlocks() > 0) {
        const std::array<std::uint32_t, 1> g{kStateGroup};
        const std::array<std::int32_t, 1> b{0};
        auto alloc = coordinator.Disk().AcquireDiskBlocks(g, b);
        ASSERT_EQ(alloc.allocated, 1u);
        const CacheKey key{.group_id = kStateGroup, .content_hash = ContentHash{make_hash()}};
        PrefixCacheIndex::CachedBlockMetadata meta;
        meta.eviction.last_access_epoch = state_ep++;
        meta.eviction.logical_block_index = -1;
        meta.eviction.boundary_kind = CacheBoundaryKind::kEndpoint;
        coordinator.Disk().CacheDiskBlock(alloc.blocks[0], key, meta);
    }

    // 1) Small 1-block KV demand on unfragmented 512-parent Disk: budgeted Fit()
    //    must satisfy it in 1 step WITHOUT triggering PlanParentFitEviction().
    CountingTierPlanner::shortcuts = 0;
    {
        std::vector<BlockPlacementDemand> one_kv = EmptyBlockDemands(store);
        one_kv[kPackedGroup].blocks_by_bucket[0] = 1;
        CountingTierPlanner planner{store, coordinator.History(), disk_pool, CacheTier::kDisk};
        ASSERT_TRUE(planner.FitWhole(one_kv));
        EXPECT_EQ(CountingTierPlanner::shortcuts, 0u) << "small unfragmented allocation must not pay O(P) parent pass";
    }

    // 2) Fragment the oldest 100 KV parents (touch slot 0 to epoch 5000) and
    //    protect the next unfragmented parent (#100): a 1-block State demand
    //    exceeds the budgeted probe (~32 candidates), escalates to
    //    PlanParentFitEviction(), protects parent #100, and empties parent #101.
    for (int p = 0; p < 100; ++p) {
        const auto key = store.Groups()[kPackedGroup].Index().KeyOf(disk_pool, kv_slot0_locs[p]);
        ASSERT_TRUE(key.has_value());
        auto blk = store.Groups()[kPackedGroup].Index().Find(disk_pool, *key);
        ASSERT_TRUE(blk);
        store.Groups()[kPackedGroup].Index().TouchExisting(disk_pool, std::span{&*key, 1}, std::span{&blk, 1}, 5000,
                                                           nullptr);
    }
    const std::array<CacheBlockLocation, 1> protected_locs{kv_slot0_locs[100]};
    std::vector<BlockPlacementDemand> one_state = EmptyBlockDemands(store);
    one_state[kStateGroup].blocks_by_bucket[0] = 1;

    CountingTierPlanner::shortcuts = 0;
    bool skipped = false;
    CountingTierPlanner fast{store, coordinator.History(), disk_pool, CacheTier::kDisk};
    ASSERT_TRUE(fast.FitWhole(one_state, protected_locs, &skipped));
    fast.Minimize(one_state);
    EXPECT_EQ(CountingTierPlanner::shortcuts, 1u) << "fragmented demand must escalate to PlanParentFitEviction";
    ASSERT_FALSE(fast.Victims().empty());
    for (const auto& set : fast.Victims()) {
        for (const auto& m : set.members) {
            EXPECT_NE(m.location.lcm_block_id, kv_slot0_locs[100].lcm_block_id)
                << "protected Disk parent must not be evicted";
            EXPECT_EQ(m.location.lcm_block_id, kv_slot0_locs[101].lcm_block_id)
                << "earliest unprotected unfragmented parent must be emptied";
        }
    }
}

INSTANTIATE_TEST_SUITE_P(HostDiskShards, HostDiskParentFitEvictionTest, ::testing::Values(1, 2));

}  // namespace
}  // namespace tokenspeed::test
