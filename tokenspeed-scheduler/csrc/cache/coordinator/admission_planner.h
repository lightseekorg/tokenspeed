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

#pragma once

// Request-level capacity and copy-in planning for Admit and Restore.
// Only a placement shortfall requires Device victim selection.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <memory_resource>
#include <optional>
#include <ranges>
#include <span>
#include <utility>
#include <vector>

#include "cache/coordinator/admission_candidates.h"
#include "cache/coordinator/cache_coordinator.h"
#include "cache/coordinator/device_eviction_planner.h"
#include "cache/coordinator/group_geometry.h"
#include "cache/coordinator/planned_eviction.h"
#include "cache/coordinator/shadow_occupancy.h"
#include "cache/coordinator/tier_eviction_planner.h"
#include "cache/core/block_placement_demand.h"
#include "core/profile_span.h"
#include "utils.h"

namespace tokenspeed {

// A copy-in block an admission reserves: the table slot it serves and the
// bucket it takes, the bucket of that slot's block -- for a slot the
// admission's dense growth fills, the bucket the fit chose for the block and
// its copy-in block together (-1 until it has).
struct CopyInReservation {
    std::int32_t slot{0};
    std::int32_t bucket{-1};
};

struct AdmissionPlan {
    PrefixProbe prefix;
    // Own all member storage through commit, after the planner has died.
    // Declared before eviction so its members die before the arena does.
    std::unique_ptr<std::pmr::monotonic_buffer_resource> member_resource;
    PlannedEviction eviction;
    // Per group, the copy-in blocks the admission reserves, in slot order
    // (AdmissionPlanner::copyInReservations). Empty without a copy-in point.
    std::vector<std::vector<CopyInReservation>> copy_ins;
};

// The table shape a restore rebuilds before its dense demand is placed: how
// many blocks each bucket must receive, the block count and the tail capacity
// the rebuilt table then has, and the rebuilt slots among the copy-in slots
// with the buckets they are rebuilt in. An admission plans against the live
// table instead and passes none.
struct PlannedShape {
    std::vector<std::int64_t> blocks_by_bucket;
    std::int32_t num_blocks{0};
    std::int32_t available_tokens{0};
    std::vector<CopyInReservation> rebuilt_copy_ins;
};

// The table slots a tail ending at `tokens` occupies in a token-spanned
// group: the blocks of the page below the boundary, [first, past_end), and
// the capacity the last of them has left.
struct TailSlots {
    std::int32_t first{0};
    std::int32_t past_end{0};
    std::int32_t available_tokens{0};
};

inline TailSlots tailSlots(const GroupGeometry& geometry, std::int32_t prefix_granularity, std::int32_t tokens) {
    const std::int32_t block_granularity = geometry.BlockGranularity();
    const std::int32_t page_tokens = tokens - tokens % prefix_granularity;
    const std::int32_t past_end = CeilDiv(tokens, block_granularity);
    return TailSlots{
        .first = page_tokens / block_granularity,
        .past_end = past_end,
        .available_tokens = static_cast<std::int32_t>(std::int64_t{past_end} * block_granularity - tokens)};
}

struct AdmissionCapacity {
    std::vector<BlockPlacementDemand> block_demands;
    std::vector<std::vector<CopyInReservation>> copy_ins;
};

struct AdmissionDecisions {
    PlannedEviction eviction;
    std::vector<std::vector<CopyInReservation>> copy_ins;
};

struct AdmissionAttempt {
    std::optional<AdmissionDecisions> decisions;
    std::vector<BoundaryTree::DevicePin> discovered_pins;
};

// Immutable request view. Each Plan call owns its working set and returns decisions.
class AdmissionPlanner {
public:
    AdmissionPlanner(const CacheStore& store, const AdmissionHistory& history, std::span<const GroupDemand> demands,
                     std::optional<std::int32_t> num_computed_tokens, std::optional<std::int32_t> copy_in_point,
                     const PrefixProbe& prefix, std::span<const PlannedShape> shapes,
                     std::span<const std::pair<std::uint32_t, CacheBlockLocation>> planned_claim_locations,
                     const CheckpointPublication* publication)
        : store_{store},
          history_{history},
          groups_{store.Groups()},
          pool_{store.DevicePool()},
          geometry_{store.Geometry()},
          prefix_granularity_{store.PrefixGranularity()},
          host_pool_{store.HostPool()},
          demands_{demands},
          num_computed_tokens_{num_computed_tokens},
          copy_in_point_{copy_in_point},
          prefix_{prefix},
          shapes_{shapes},
          planned_claim_locations_{planned_claim_locations},
          publication_{publication} {}

    // The returned victim members use result_resource, which outlives the result.
    AdmissionAttempt Plan(const DeviceEvictionPlanner& evictions, std::pmr::memory_resource* result_resource,
                          CacheCoordinator::AdmissionShortfall* admission_shortfall = nullptr) const {
        AdmissionCapacity capacity = buildCapacity();
        DeviceEvictionSelection selection{store_, result_resource};
        if (!fitWithEviction(capacity.block_demands, evictions, selection, admission_shortfall)) {
            return {.decisions = std::nullopt, .discovered_pins = std::move(selection.discovered_pins)};
        }
        // Assign the pairs against the space left by the final victim set.
        for (std::size_t i = 0; i < groups_.size(); ++i) {
            if (capacity.block_demands[i].same_bucket_pairs == 0) continue;
            const auto holes = store_.IsHostPrimary(i)
                                   ? std::span<const std::int64_t>{selection.host_holes_by_bucket[i]}
                                   : selection.eviction_plan.HolesByBucket(i);
            const auto pair_buckets = AssignPairBuckets(capacity.block_demands[i], holes);
            auto next_pair = pair_buckets.begin();
            for (CopyInReservation& copy_in : capacity.copy_ins[i]) {
                if (copy_in.bucket < 0) copy_in.bucket = *next_pair++;
            }
            _assert(next_pair == pair_buckets.end(), "every pair of the fit has a copy-in slot");
        }
        return {.decisions = AdmissionDecisions{.eviction = std::move(selection.eviction),
                                                .copy_ins = std::move(capacity.copy_ins)},
                .discovered_pins = std::move(selection.discovered_pins)};
    }

protected:
    bool fitWithEviction(std::span<const BlockPlacementDemand> block_demands, const DeviceEvictionPlanner& evictions,
                         DeviceEvictionSelection& selection,
                         CacheCoordinator::AdmissionShortfall* admission_shortfall = nullptr) const {
        ProfileSpan profile_span{"AdmissionPlanner::fitWithEviction"};
        if (store_.HasHostPrimaryGroups()) [[unlikely]] {
            return fitHybridWithEviction(block_demands, evictions, selection, admission_shortfall);
        }
        // Existing local holes plus empty parents are the zero-eviction
        // capacity. Do not discard cache merely to make placement denser: a
        // request's own scattered blocks are gathered by its compaction
        // (LoneRequestAdmission::Compact) once it is alone and nothing
        // else funds it, never here.
        if (selection.eviction_plan.Fits(block_demands)) {
            return true;
        }
        return fitDeviceAfterPrecheck(block_demands, evictions, selection, admission_shortfall);
    }

    [[gnu::noinline]] bool fitHybridWithEviction(
        std::span<const BlockPlacementDemand> block_demands, const DeviceEvictionPlanner& evictions,
        DeviceEvictionSelection& selection, CacheCoordinator::AdmissionShortfall* admission_shortfall = nullptr) const {
        _assert(host_pool_ != nullptr, "host-primary groups require a Host pool");
        std::vector<BlockPlacementDemand> device_demands = EmptyBlockDemands(store_);
        std::vector<BlockPlacementDemand> host_demands = EmptyBlockDemands(store_);
        for (std::size_t i = 0; i < groups_.size(); ++i) {
            if (store_.IsHostPrimary(i)) {
                host_demands[i] = block_demands[i];
            } else {
                device_demands[i] = block_demands[i];
            }
        }
        std::optional<AdmissionCandidateConstraints> constraints;
        const auto get_constraints = [&]() -> const AdmissionCandidateConstraints& {
            if (!constraints) {
                constraints.emplace(BuildAdmissionCandidateConstraints(store_, demands_, num_computed_tokens_, prefix_,
                                                                       planned_claim_locations_, &selection.scratch,
                                                                       publication_));
            }
            return *constraints;
        };
        if (!fitDeviceWithEviction(device_demands, evictions, selection, /*admission_shortfall=*/nullptr,
                                   &get_constraints)) {
            if (admission_shortfall != nullptr) {
                // Fast path: check current HostPool free capacity first; if
                // occupied by evictable prefix cache, run a read-only
                // TierEvictionPlanner check so pure Device OOM never falsely
                // reports a Host shortfall and triggers CapacityAbort.
                bool host_fits = ShadowOccupancy{*host_pool_, groups_}.Fits(host_demands);
                if (!host_fits) {
                    const AdmissionCandidateConstraints& host_constraints = get_constraints();
                    TierEvictionPlanner host_planner{store_, history_, *host_pool_, CacheTier::kHost,
                                                     &host_constraints.host_protected_locations};
                    host_fits = host_planner.FitWhole(host_demands);
                }
                *admission_shortfall = CacheCoordinator::AdmissionShortfall{
                    .device = true,
                    .host = !host_fits,
                };
            }
            return false;
        }
        if (!fitHostWithEviction(host_demands, selection, get_constraints)) {
            if (admission_shortfall != nullptr) {
                *admission_shortfall = CacheCoordinator::AdmissionShortfall{
                    .device = false,
                    .host = true,
                };
            }
            return false;
        }
        return true;
    }

    template <typename GetConstraints>
    bool fitHostWithEviction(std::span<const BlockPlacementDemand> host_demands, DeviceEvictionSelection& selection,
                             const GetConstraints& get_constraints) const {
        _assert(host_pool_ != nullptr, "host-primary groups require a Host pool");
        const auto record_holes = [&](const auto& holes_of) {
            selection.host_holes_by_bucket.resize(groups_.size());
            for (std::size_t i = 0; i < groups_.size(); ++i) {
                if (store_.IsHostPrimary(i) && host_demands[i].same_bucket_pairs > 0) {
                    const auto h = holes_of(i);
                    selection.host_holes_by_bucket[i].assign(h.begin(), h.end());
                }
            }
        };
        if (ShadowOccupancy{*host_pool_, groups_}.Fits(host_demands)) {
            record_holes([&](std::size_t i) { return host_pool_->FreeSlotsByBucket(static_cast<std::uint32_t>(i)); });
            return true;
        }
        const AdmissionCandidateConstraints& constraints = get_constraints();
        TierEvictionPlanner host_planner{store_, history_, *host_pool_, CacheTier::kHost,
                                         &constraints.host_protected_locations};
        if (!host_planner.FitWhole(host_demands)) {
            return false;
        }
        host_planner.Minimize(host_demands);
        record_holes([&](std::size_t i) { return host_planner.HolesByBucket(i); });
        auto host_victims = host_planner.TakeVictims();
        if (selection.eviction.host_victims.empty()) {
            selection.eviction.host_victims.reserve(host_victims.size());
        }
        for (const auto& tier_set : host_victims) {
            VictimSet set{selection.member_resource};
            set.members.reserve(tier_set.members.size());
            for (const auto& [group_id, location] : tier_set.members) {
                set.members.push_back(VictimSet::Member{.group_id = group_id,
                                                        .location = location,
                                                        .in_stranded_suffix = false,
                                                        .is_request_reclaim = false});
            }
            selection.eviction.host_victims.push_back(std::move(set));
        }
        return true;
    }

    std::int64_t removableDeviceBlocks(std::size_t i) const {
        // Only this step's released input or newly expired window slots
        // can fund it. Live history and the State output stay owned by the
        // request. Counting them would hide an otherwise impossible fit.
        std::int64_t request_reclaim = 0;
        if (num_computed_tokens_) {
            const BlockTable& table = *demands_[i].table;
            if (const auto* step = std::get_if<StateStep>(&demands_[i].extent)) {
                request_reclaim = groups_[i].Allocator().ReleasableStateInput(groups_[i].Index(), table, *step) ? 1 : 0;
            } else {
                const std::int32_t expired_block_end =
                    geometry_[i].ExpiredBlockEndAt(groups_[i].Spec(), *num_computed_tokens_);
                request_reclaim = groups_[i].Allocator().ExpiredBlockSlotsAt(table, expired_block_end).size();
            }
        }
        // Peer admissions keep the available-order bound even when a ranked
        // scan can skip a subtree blocked by a live offer.
        const auto& index = groups_[i].Index();
        const std::int64_t cached = store_.UsesDevicePinnedEntryBound()
                                        ? index.NumEntries(pool_) - index.NumPinnedEntries(pool_)
                                        : static_cast<std::int64_t>(index.PotentiallyEvictableEntries(pool_));
        return cached + request_reclaim;
    }

    bool fitDeviceAfterPrecheck(std::span<const BlockPlacementDemand> block_demands,
                                const DeviceEvictionPlanner& evictions, DeviceEvictionSelection& selection,
                                CacheCoordinator::AdmissionShortfall* admission_shortfall) const {
        const auto removable_blocks = [this](std::size_t i) { return removableDeviceBlocks(i); };
        if (!evictions.CouldFitAfterEviction(block_demands, removable_blocks, admission_shortfall)) {
            return false;
        }
        const AdmissionCandidateConstraints constraints =
            BuildAdmissionCandidateConstraints(store_, demands_, num_computed_tokens_, prefix_,
                                               planned_claim_locations_, &selection.scratch, publication_);
        return evictions.Plan(block_demands, constraints, selection, admission_shortfall);
    }

    template <typename GetConstraints>
    bool fitDeviceWithEviction(std::span<const BlockPlacementDemand> block_demands,
                               const DeviceEvictionPlanner& evictions, DeviceEvictionSelection& selection,
                               CacheCoordinator::AdmissionShortfall* admission_shortfall,
                               const GetConstraints* get_constraints) const {
        if (selection.eviction_plan.Fits(block_demands)) {
            return true;
        }
        const auto removable_blocks = [this](std::size_t i) { return removableDeviceBlocks(i); };
        if (!evictions.CouldFitAfterEviction(block_demands, removable_blocks, admission_shortfall)) {
            return false;
        }
        const AdmissionCandidateConstraints& constraints = (*get_constraints)();
        return evictions.Plan(block_demands, constraints, selection, admission_shortfall);
    }

    struct PrefixAllocation {
        // Tail capacity can reduce the blocks charged by the ordinary growth.
        std::int64_t any_bucket_adjustment{0};
        std::vector<std::int64_t> blocks_by_bucket;
        std::vector<CopyInReservation> tail_slots;
    };

    AdmissionCapacity buildCapacity() const {
        _assert(demands_.size() == groups_.size(), "demands/groups size mismatch");
        _assert(shapes_.empty() || shapes_.size() == groups_.size(), "shapes/groups size mismatch");
        AdmissionCapacity capacity{
            .block_demands = std::vector<BlockPlacementDemand>(groups_.size()),
            .copy_ins = std::vector<std::vector<CopyInReservation>>(copy_in_point_ ? groups_.size() : 0)};
        for (std::size_t i = 0; i < groups_.size(); ++i) {
            const GroupDemand& demand = demands_[i];
            _assert(demand.table != nullptr, "group demand requires a block table");
            BlockPlacementDemand& block_demand = capacity.block_demands[i];
            std::vector<CopyInReservation> prefix_tail_slots;
            const auto buckets = static_cast<std::size_t>(groups_[i].Allocator().ShardCount());
            if (shapes_.empty()) {
                std::int32_t growth_blocks = geometry_[i].BlocksNeededFor(*demand.table, demand);
                if (const auto* sparse = std::get_if<SparseSuffix>(&demand.extent); sparse && sparse->head_blocks > 0) {
                    // A matched sink is installed before growth. Host loads
                    // and Device tail copies are charged in their buckets below.
                    const auto prefix_tokens =
                        std::max(prefix_.device.num_common_tokens, prefix_.host.num_common_tokens);
                    const auto grain = geometry_[i].BlockGranularity();
                    const auto prefix_blocks = prefix_tokens / grain + (prefix_tokens % grain != 0);
                    growth_blocks = geometry_[i].BlocksNeededFor(std::max(demand.table->NumBlocks(), prefix_blocks),
                                                                 *sparse, demand.reserve_tokens);
                }
                PrefixAllocation tail = tailAllocation(i);
                block_demand.blocks_by_bucket = std::move(tail.blocks_by_bucket);
                block_demand.any_bucket_blocks = growth_blocks + tail.any_bucket_adjustment;
                prefix_tail_slots = std::move(tail.tail_slots);
                if (!prefix_.host.per_group.empty() && !store_.IsHostPrimary(i)) {
                    const PrefixAllocation host = hostHitAllocation(i);
                    for (std::size_t b = 0; b < buckets; ++b)
                        block_demand.blocks_by_bucket[b] += host.blocks_by_bucket[b];
                    prefix_tail_slots.insert(prefix_tail_slots.end(), host.tail_slots.begin(), host.tail_slots.end());
                }
            } else {
                // Rebuild the recorded buckets before growing from their tail.
                _assert(demand.table->NumBlocks() == 0, "a restore rebuilds into an empty table");
                _assert(shapes_[i].blocks_by_bucket.size() == buckets,
                        "restore shape buckets must match the shard count");
                if (const auto* step = std::get_if<StateStep>(&demand.extent)) {
                    _assert(step->kind == StateStep::Kind::kKeep, "a restore rebuilds a State table as imaged");
                } else {
                    const auto* dense = std::get_if<DenseGrowth>(&demand.extent);
                    _assert(dense != nullptr, "a restore demand grows the rebuilt table densely");
                    block_demand.any_bucket_blocks = geometry_[i].BlocksNeededBeyond(
                        shapes_[i].available_tokens, dense->num_tokens + demand.reserve_tokens);
                }
                block_demand.blocks_by_bucket = shapes_[i].blocks_by_bucket;
            }
            if (copy_in_point_) {
                capacity.copy_ins[i] = copyInReservations(i, prefix_tail_slots);
                for (const CopyInReservation& copy_in : capacity.copy_ins[i]) {
                    if (copy_in.bucket < 0) {
                        // The growing block now belongs to a pair, counted once.
                        ++block_demand.same_bucket_pairs;
                        --block_demand.any_bucket_blocks;
                    } else {
                        ++block_demand.blocks_by_bucket[static_cast<std::size_t>(copy_in.bucket)];
                    }
                }
            }
        }
        return capacity;
    }

    // Blocks a tail costs this group beyond the growth demand. A table never
    // keeps a tail entry's block: the block holds the rows of a page that is
    // later published under the page's own hash, and one block carries one
    // key. So on a first admission every block of a Device tail becomes the
    // hitter's own (a copy of the shared block, or a fresh block where the
    // probe left a hole). A copy takes its fresh block in its source's bucket
    // (SwapInFreshBlock), so it is counted by bucket like a Host hit and
    // recorded for its slot (PrefixAllocation::tail_slots); a hole's fresh block takes
    // any bucket and is returned with the growth. A dense growth starts from
    // the capacity the last tail block leaves, which the live table cannot
    // show yet; a sparse suffix (the D role's landing of a sliding window)
    // starts at an absolute block past the tail and is costed whole by
    // BlocksNeededFor.
    PrefixAllocation tailAllocation(std::size_t i) const {
        PrefixAllocation allocation{.blocks_by_bucket =
                                        std::vector<std::int64_t>(groups_[i].Allocator().ShardCount(), 0)};
        if (!geometry_[i].HasTokenSpan()) {
            return allocation;  // a State group's step is costed by BlocksNeededFor
        }
        const std::int32_t block_granularity = geometry_[i].BlockGranularity();
        const GroupAllocator& allocator = groups_[i].Allocator();
        if (const auto& tail = prefix_.device.tail; tail && !tail->group_keys[i].empty()) {
            const BlockPool& primary_pool = store_.PrimaryPool(i);
            const std::vector<CacheBlockLocation> copied = groups_[i].Index().MatchedLocations(
                primary_pool, tail->group_keys[i], /*begin_block=*/0, tail->per_group[i]);
            // Key j of the tail is the j-th block of its page.
            const std::int32_t tail_boundary_tokens =
                store_.IsHostPrimary(i) ? std::max(prefix_.device.num_common_tokens, prefix_.host.num_common_tokens)
                                        : prefix_.device.num_common_tokens;
            const std::int32_t first_slot = tailSlots(geometry_[i], prefix_granularity_, tail_boundary_tokens).first;
            auto source = copied.begin();
            for (std::size_t j = 0; j < tail->per_group[i].hits.size(); ++j) {
                if (tail->per_group[i].hits[j] == 0) {
                    continue;
                }
                const std::int32_t bucket = allocator.BucketOf(*source++);
                ++allocation.blocks_by_bucket[static_cast<std::size_t>(bucket)];
                allocation.tail_slots.push_back(
                    CopyInReservation{.slot = first_slot + static_cast<std::int32_t>(j), .bucket = bucket});
            }
            allocation.any_bucket_adjustment +=
                static_cast<std::int64_t>(tail->group_keys[i].size()) - static_cast<std::int64_t>(copied.size()) -
                FirstTailBlockNeeded(groups_[i].Spec(), block_granularity, tail->tail_tokens);
            if (const auto* dense = std::get_if<DenseGrowth>(&demands_[i].extent)) {
                const std::int32_t partial_rows = tail->tail_tokens % block_granularity;
                const std::int32_t available = partial_rows == 0 ? 0 : block_granularity - partial_rows;
                const std::int32_t growth = dense->num_tokens + demands_[i].reserve_tokens;
                allocation.any_bucket_adjustment += geometry_[i].BlocksNeededBeyond(available, growth) -
                                                    geometry_[i].BlocksNeededFor(*demands_[i].table, growth);
            } else {
                const auto* sparse = std::get_if<SparseSuffix>(&demands_[i].extent);
                _assert(sparse != nullptr && sparse->first_block * block_granularity >= tail->tail_tokens,
                        "a sparse suffix lands past the hit's tail blocks");
            }
        }
        return allocation;
    }

    // One reservation per newly allocated copy-in slot. Existing or restored
    // blocks fix its bucket; -1 pairs a new block with its copy-in in a bucket
    // chosen during placement. Earlier admissions already reserved their slots.
    std::vector<CopyInReservation> copyInReservations(std::size_t i,
                                                      std::span<const CopyInReservation> prefix_tail_slots) const {
        if (!copy_in_point_) {
            return {};
        }
        const CacheStore::BlockRange slots = store_.CopyInSlots(i, *copy_in_point_);
        if (slots.first == slots.past_end) {
            return {};
        }
        const GroupDemand& demand = demands_[i];
        const auto* dense = std::get_if<DenseGrowth>(&demand.extent);
        const auto* sparse = std::get_if<SparseSuffix>(&demand.extent);
        _assert(dense != nullptr || sparse != nullptr, "the slots of a copy-in point grow densely or land as a suffix");
        const BlockTable& table = *demand.table;
        // The slots before the growth -- the rebuilt shape, the live table, or
        // a first admission's prefix -- and the capacity the last of them
        // leaves. A holder's landing lands a window as a sparse suffix, fresh
        // blocks from its first block through its reserve, the prompt end's
        // included: every copy-in slot lies in it.
        std::int32_t base = 0;
        std::int32_t available = 0;
        std::int32_t growth_end = 0;
        if (sparse != nullptr) {
            _assert(shapes_.empty() && table.NumBlocks() == 0, "a landing's suffix is a first admission's");
            base = sparse->first_block;
            const std::int64_t extent = std::int64_t{sparse->extent_tokens} + demand.reserve_tokens;
            growth_end = CheckedInt32((extent - 1) / geometry_[i].BlockGranularity() + 1);
            _assert(slots.first >= base, "a landing's copy-in slots lie in its suffix");
        } else if (!shapes_.empty()) {
            base = shapes_[i].num_blocks;
            available = shapes_[i].available_tokens;
        } else if (table.NumBlocks() > 0) {
            base = table.NumBlocks();
            available = table.AvailableTokens();
        } else {
            const TailSlots prefix =
                tailSlots(geometry_[i], prefix_granularity_,
                          std::max(prefix_.device.num_common_tokens, prefix_.host.num_common_tokens));
            base = prefix.past_end;
            available = prefix.available_tokens;
        }
        if (dense != nullptr) {
            growth_end = base + geometry_[i].BlocksNeededBeyond(available, dense->num_tokens + demand.reserve_tokens);
        }
        const auto known_bucket = [](std::span<const CopyInReservation> known, std::int32_t slot) {
            const auto it = std::ranges::find(known, slot, &CopyInReservation::slot);
            _assert(it != known.end(), "a copy-in slot below the growth holds a block in a known bucket");
            return it->bucket;
        };
        std::vector<CopyInReservation> reservations;
        for (std::int32_t slot = slots.first; slot < std::min(slots.past_end, growth_end); ++slot) {
            std::int32_t bucket = -1;
            if (slot < base) {
                if (!shapes_.empty()) {
                    bucket = known_bucket(shapes_[i].rebuilt_copy_ins, slot);
                } else if (table.NumBlocks() > 0) {
                    continue;  // an earlier admission already reserved this slot
                } else {
                    bucket = known_bucket(prefix_tail_slots, slot);
                }
            }
            reservations.push_back(CopyInReservation{.slot = slot, .bucket = bucket});
        }
        return reservations;
    }

    // A Host hit's Device destination must share the Host block's bucket, so
    // the copy's two ends have one owner under page-cyclic sharding. A hit
    // with no Host block yet (an L3 prefetch, replicated groups only) takes
    // bucket 0, where its block will be allocated. A Host tail's blocks land
    // the same way, into the hitter's private pages, each recorded for its
    // slot (PrefixAllocation::tail_slots).
    PrefixAllocation hostHitAllocation(std::size_t group_index) const {
        PrefixAllocation allocation{.blocks_by_bucket =
                                        std::vector<std::int64_t>(groups_[group_index].Allocator().ShardCount(), 0)};
        _assert(host_pool_ != nullptr, "Host prefix hits require a Host pool");
        const GroupPrefixProbe& probe = prefix_.host.per_group[group_index];
        const std::span<const CacheKey> keys = (*prefix_.group_keys)[group_index];
        // A State group's hits count from page 0 (PrefixProbe::Tier).
        const std::int32_t begin_block =
            geometry_[group_index].HasTokenSpan()
                ? prefix_.device.full_page_tokens / geometry_[group_index].BlockGranularity()
                : 0;
        const GroupAllocator& allocator = groups_[group_index].Allocator();
        const auto count_hit = [&](const CacheKey& key) {
            // A replicated group has only bucket 0, independent of whether
            // this source is already on Host or is an incoming L3 row.
            if (allocator.ShardCount() == 1) {
                ++allocation.blocks_by_bucket[0];
                return 0;
            }
            const CacheBlockRef host_block = groups_[group_index].Index().Find(*host_pool_, key);
            const std::int32_t bucket = host_block ? allocator.BucketOf(host_block->Location()) : 0;
            ++allocation.blocks_by_bucket[static_cast<std::size_t>(bucket)];
            return bucket;
        };
        for (std::size_t hit_index = 0; hit_index < probe.hits.size(); ++hit_index) {
            if (probe.hits[hit_index] == 0) {
                continue;
            }
            const std::size_t key_index = static_cast<std::size_t>(begin_block) + hit_index;
            _assert(key_index < keys.size(), "host prefix hit is outside the probed key range");
            count_hit(keys[key_index]);
        }
        if (const auto& tail = prefix_.host.tail; tail && !tail->group_keys[group_index].empty()) {
            const GroupPrefixProbe& tail_probe = tail->per_group[group_index];
            // Key j of the tail is the j-th block of its page; a State
            // group's one block has no slot a copy-in could ask about.
            const std::int32_t first_slot =
                geometry_[group_index].HasTokenSpan()
                    ? tailSlots(geometry_[group_index], prefix_granularity_, prefix_.host.num_common_tokens).first
                    : 0;
            for (std::size_t j = 0; j < tail_probe.hits.size(); ++j) {
                if (tail_probe.hits[j] == 0) {
                    continue;
                }
                const std::int32_t bucket = count_hit(tail->group_keys[group_index][j]);
                if (geometry_[group_index].HasTokenSpan()) {
                    allocation.tail_slots.push_back(
                        CopyInReservation{.slot = first_slot + static_cast<std::int32_t>(j), .bucket = bucket});
                }
            }
        }
        return allocation;
    }

    const CacheStore& store_;
    const AdmissionHistory& history_;
    const std::vector<CacheGroup>& groups_;
    const BlockPool& pool_;
    const std::span<const GroupGeometry> geometry_;
    const std::int32_t prefix_granularity_;
    const BlockPool* const host_pool_;
    const std::span<const GroupDemand> demands_;
    const std::optional<std::int32_t> num_computed_tokens_;
    // The point whose copy-in blocks this admission reserves (Admit).
    const std::optional<std::int32_t> copy_in_point_;
    const PrefixProbe& prefix_;
    const std::span<const PlannedShape> shapes_;
    // Device-cached blocks a restore claims instead of copying: protected
    // from eviction like the probe's prefix hits.
    const std::span<const std::pair<std::uint32_t, CacheBlockLocation>> planned_claim_locations_;
    const CheckpointPublication* const publication_;
};

// Ordinary admission and lone-request recovery share the request planner.
// The eviction policy determines which victims can fund a shortfall.
template <typename EvictionPlanner>
std::optional<AdmissionPlan> planAdmissionWith(
    CacheStore& store, GdsRankWorker* gds_ranker, const AdmissionHistory& history, PrefixProbe&& prefix,
    std::span<const GroupDemand> demands, std::optional<std::int32_t> num_computed_tokens,
    std::optional<std::int32_t> copy_in_point, std::span<const PlannedShape> shapes,
    std::span<const std::pair<std::uint32_t, CacheBlockLocation>> planned_claim_locations, bool evicts_segments,
    const CheckpointPublication* publication, CacheCoordinator::AdmissionShortfall* shortfall = nullptr) {
    ProfileSpan profile_span{"planAdmission"};
    _assert(demands.size() == store.Groups().size(), "demands/groups size mismatch");

    auto member_resource = std::make_unique<std::pmr::monotonic_buffer_resource>();
    const AdmissionPlanner planner{store,         history, demands, num_computed_tokens,
                                   copy_in_point, prefix,  shapes,  planned_claim_locations,
                                   publication};
    const EvictionPlanner evictions{store, gds_ranker, history.CheckpointAgingFor(CacheTier::kDevice), evicts_segments};
    auto [decisions, discovered_pins] = planner.Plan(evictions, member_resource.get(), shortfall);
    // Failed attempts can discover the very pins that will block the next retry.
    for (const auto& pin : discovered_pins) store.Boundaries().RememberDevicePin(pin);
    if (!decisions) return std::nullopt;
    return AdmissionPlan{.prefix = std::move(prefix),
                         .member_resource = std::move(member_resource),
                         .eviction = std::move(decisions->eviction),
                         .copy_ins = std::move(decisions->copy_ins)};
}

inline std::optional<AdmissionPlan> planAdmission(
    CacheStore& store, GdsRankWorker* gds_ranker, const AdmissionHistory& history, PrefixProbe&& prefix,
    std::span<const GroupDemand> demands, std::optional<std::int32_t> num_computed_tokens,
    std::optional<std::int32_t> copy_in_point, std::span<const PlannedShape> shapes,
    std::span<const std::pair<std::uint32_t, CacheBlockLocation>> planned_claim_locations, bool evicts_segments,
    CacheCoordinator::AdmissionShortfall* shortfall = nullptr) {
    return planAdmissionWith<DeviceEvictionPlanner>(store, gds_ranker, history, std::move(prefix), demands,
                                                    num_computed_tokens, copy_in_point, shapes, planned_claim_locations,
                                                    evicts_segments, nullptr, shortfall);
}

template <typename EvictionPlanner>
std::optional<AdmissionResult> CacheCoordinator::AdmitWith(PrefixProbe&& prefix, std::span<const GroupDemand> demands,
                                                           const RequestProgress& progress,
                                                           std::span<std::vector<CacheBlockRef>> copy_in_blocks,
                                                           std::optional<CopyInPoint> copy_in_point,
                                                           std::optional<std::uint64_t> request_access_epoch,
                                                           const std::string& session_id,
                                                           const std::string& cache_group_id) {
    last_admission_shortfall_ = {};
    const std::vector<GroupDemand> replayed =
        prepareAdmission(prefix, demands, progress, copy_in_blocks, copy_in_point);
    if (!replayed.empty()) {
        demands = replayed;
    }
    // The publication this admission carries needs no block beyond the plan's:
    // an owner that keeps writing past a tail copies into the blocks it holds
    // for it (copy_in_blocks).
    std::optional<AdmissionPlan> plan = planAdmissionWith<EvictionPlanner>(
        store_, evictor_.GdsRanker(), history_, std::move(prefix), demands, progress.num_computed_tokens,
        copy_in_point ? std::optional<std::int32_t>{copy_in_point->tokens} : std::nullopt,
        /*shapes=*/{},
        /*planned_claim_locations=*/{}, write_back_evictions_,
        progress.completed_pages ? &*progress.completed_pages : nullptr, &last_admission_shortfall_);
    if (!plan) {
        return std::nullopt;
    }
    return commitAdmission(std::move(*plan), demands, progress, copy_in_blocks, copy_in_point, request_access_epoch,
                           session_id, cache_group_id);
}

}  // namespace tokenspeed
