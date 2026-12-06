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

#include "cache/coordinator/gds_tiered.h"

#include "core/profile_span.h"

#include <array>
#include <chrono>
#include <numeric>
#include <limits>
#include <ranges>
#include <set>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <variant>

#include "cache/coordinator/eviction_candidates.h"
#include "cache/coordinator/eviction_plan.h"
#include "cache/coordinator/gds_coverage.h"
#include "cache/coordinator/tier_eviction_planner.h"

namespace tokenspeed {
namespace {
using KeySet = std::unordered_set<CacheKey, CacheKeyHash>;
enum class CandidateScope { kBothTiers, kDeviceWithoutMigration, kHostOnly };
struct Component {
    TieredGdsPlan::Member member;
    std::optional<std::size_t> position;
    bool demoted;
};
struct Coverage;
struct Work {
    RecoveryIndex::View view;
    std::shared_ptr<const Coverage> coverage;
    std::unordered_set<std::size_t> dirty_routes;
    std::array<std::unordered_set<std::size_t>, 2> removed;
    KeySet copies;
    std::unordered_set<std::size_t> dropped;
    GdsEvictionStats stats;
    GdsTrace trace;
    std::vector<ContentHash> fresh_rejections;
    explicit Work(const RecoveryIndex& index) : view{index} {}
    Work(const Work&) = delete;
    Work& operator=(const Work&) = delete;
};
struct CoverageCounts {
    std::array<std::vector<std::int64_t>, 2> users;
    std::array<std::vector<std::size_t>, 2> owners;
};
struct Coverage {
    std::vector<std::shared_ptr<const RecoveryIndex::Entry>> routes;
    std::vector<bool> active;
    std::shared_ptr<const CoverageCounts> counts;
};

// Physical ordering proposes placements. Only Drop() authorizes logical loss.
// Both tiers use the same route overlay, ownership census and GDS decisions.
class Planner {
    struct RemovalUndo {
        std::size_t tier;
        std::size_t component;
    };
    struct CopyUndo {
        CacheKey key;
        std::size_t bucket;
        bool added;
    };
    struct DropUndo {
        std::size_t unit;
    };
    using Undo = std::variant<RemovalUndo, CopyUndo, DropUndo>;
    class Trial {
    public:
        explicit Trial(Planner& planner)
            : planner_{planner},
              view_{planner.work_.view},
              mark_{planner.undo_.size()},
              depth_{planner.trials_.size()},
              stats_{planner.work_.stats},
              coverage_{planner.work_.coverage},
              dirty_routes_{planner.work_.dirty_routes},
              trace_size_{planner.work_.trace.size()},
              rejection_size_{planner.work_.fresh_rejections.size()} {
            planner_.trials_.push_back(mark_);
        }
        ~Trial() {
            _assert(planner_.trials_.size() == depth_ + 1, "placement trials retire in reverse order");
            if (!committed_) {
                planner_.Rollback(mark_);
                planner_.work_.stats = stats_;
                planner_.work_.coverage = std::move(coverage_);
                planner_.work_.dirty_routes = std::move(dirty_routes_);
                planner_.work_.trace.resize(trace_size_);
                planner_.work_.fresh_rejections.resize(rejection_size_);
            }
            planner_.trials_.pop_back();
            if (planner_.trials_.empty()) planner_.undo_.clear();
        }
        Trial(const Trial&) = delete;
        Trial& operator=(const Trial&) = delete;
        void Commit() {
            committed_ = true;
            view_.Commit();
        }

    private:
        Planner& planner_;
        RecoveryIndex::View::Transaction view_;
        std::size_t mark_;
        std::size_t depth_;
        GdsEvictionStats stats_;
        std::shared_ptr<const Coverage> coverage_;
        std::unordered_set<std::size_t> dirty_routes_;
        std::size_t trace_size_;
        std::size_t rejection_size_;
        bool committed_{false};
    };

public:
    Planner(const CacheStore& store, const AdmissionCandidateConstraints* constraints, CandidateScope candidate_scope,
            std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now())
        : store_{store},
          started_{started},
          host_exclusions_{candidate_scope == CandidateScope::kDeviceWithoutMigration ? constraints : nullptr},
          preview_{constraints ? constraints->publication.get() : nullptr},
          layout_{store.RecoveryDependencies().Layout(preview_ ? preview_->Leaves()
                                                               : std::span<const RecoveryIndex::Leaf>{})},
          points_{preview_ ? preview_->Points(store) : store.Checkpoints().RecoveryPoints()},
          by_location_{FlatHashMap<CacheBlockLocation, std::size_t>{&scratch_},
                       FlatHashMap<CacheBlockLocation, std::size_t>{&scratch_}},
          work_{store.RecoveryDependencies()},
          demand_{EmptyBlockDemands(store), EmptyBlockDemands(store)},
          copy_blocks_by_bucket_(store.Groups().size()) {
        by_hash_.reserve(points_.size());
        baseline_.reserve(points_.size());
        held_.reserve(points_.size());
        for (std::size_t group = 0; group < copy_blocks_by_bucket_.size(); ++group)
            copy_blocks_by_bucket_[group].assign(store.Groups()[group].Allocator().ShardCount(), 0);
        if (preview_) preview_->Apply(work_.view);
        work_.stats.watermark = store.Checkpoints().Watermark();
        work_.stats.host_watermark = store.Checkpoints().HostWatermark();
        for (std::size_t u = 0; u < points_.size(); ++u) {
            by_hash_.emplace(points_[u].hash, u);
            const auto& route = Route(points_[u].hash);
            baseline_.push_back(route.Available());
            held_.push_back(route.pending || (preview_ && preview_->Holds(points_[u].hash)));
        }
        // Optional Host replication cannot change Device placement or choose
        // logical loss, so it needs routes but no Device candidate census.
        for (std::size_t tier = candidate_scope == CandidateScope::kHostOnly ? 1 : 0; tier < NumTiers(); ++tier) {
            ProfileSpan candidates_span{"Planner::Candidates"};
            const auto& pool = Pool(tier);
            capacity_[tier] = std::make_unique<CacheEvictionPlan>(pool, store.Groups());
            if (tier == 1 && host_exclusions_) {
                // Device pressure under write-through never requests Host space.
                // Pinned or protected Host State still holds its recovery point.
                for (std::size_t u = 0; u < points_.size(); ++u) {
                    for (std::size_t g = 0; g < store.Groups().size(); ++g) {
                        if (!store.GroupIsState(g)) continue;
                        const CacheKey key{.group_id = static_cast<std::uint32_t>(g), .content_hash = points_[u].hash};
                        const auto location = store.LocationOf(pool, g, key);
                        if (location && !CanRemoveHost(key, *location)) held_[u] = true;
                    }
                }
                continue;
            }
            std::size_t entries = 0;
            for (const auto& group : store.Groups()) entries += group.Index().NumEntries(pool);
            if (tier == 0 && constraints) entries += constraints->request_reclaim_candidates.size();
            components_[tier].reserve(entries);
            by_location_[tier].reserve(entries);
            std::pmr::monotonic_buffer_resource scratch;
            const CacheEvictionCandidates::LocationSet empty{&scratch};
            CacheEvictionCandidates candidates{store.Groups(), pool, CheckpointAging{}};
            while (auto c = candidates.Next(
                       tier == 0 && constraints ? std::span{constraints->request_reclaim_candidates}
                                                : std::span<const CacheEvictionCandidates::Candidate>{},
                       constraints
                           ? (tier == 0 ? constraints->protected_locations : constraints->host_protected_locations)
                           : empty,
                       tier == 0 && constraints ? constraints->request_reclaim_locations : empty,
                       [](CacheBlockLocation) { return false; })) {
                const auto& index = store.Groups()[c->group_id].Index();
                auto key = index.KeyOf(pool, c->location);
                const auto metadata = index.MetadataFor(pool, c->location);
                if (!by_location_[tier].TryEmplace(c->location, components_[tier].size()).second) continue;
                const bool reclaim =
                    tier == 0 && constraints && constraints->request_reclaim_locations.contains(c->location);
                components_[tier].push_back(
                    {{c->group_id, c->location, key, reclaim},
                     key ? layout_->Position(*key) : std::nullopt,
                     metadata && (metadata->demoted || (metadata->session && metadata->session->demoted))});
            }
            for (std::size_t u = 0; u < points_.size(); ++u) {
                for (std::size_t g = 0; g < store.Groups().size(); ++g) {
                    if (!store.GroupIsState(g)) continue;
                    const CacheKey key{.group_id = static_cast<std::uint32_t>(g), .content_hash = points_[u].hash};
                    if (auto loc = store.LocationOf(pool, g, key); loc && !by_location_[tier].contains(*loc))
                        held_[u] = true;
                }
            }
        }
    }

    bool ReleaseDeviceCopy(const CacheKey& key) {
        const auto c = CandidateForKey(0, key);
        if (!c) return false;
        Remove(0, *c);
        return Preserve(false);
    }

    bool FitDevice(std::span<const BlockPlacementDemand> demand, RecoveryIndex::PlacementProtection* protection) {
        ProfileSpan profile_span{"Planner::FitDevice"};
        demand_[0].assign(demand.begin(), demand.end());
        if (Fits(0)) return true;
        // Deep suffixes avoid turning a cheap Device release into a copy of
        // the whole prefix. Existing candidate order resolves equal depths.
        std::vector<std::size_t> order(components_[0].size());
        std::iota(order.begin(), order.end(), 0);
        std::vector<std::tuple<bool, std::int32_t, bool>> ranks;
        ranks.reserve(order.size());
        for (const auto& c : components_[0])
            ranks.emplace_back(!c.demoted, -Depth(c.member.key), !store_.GroupIsState(c.member.group));
        std::ranges::stable_sort(order, [&](auto a, auto b) { return ranks[a] < ranks[b]; });
        const bool can_use_required_device_mask = protection && !preview_ && store_.PendingHostKeys().empty();
        std::vector<std::int32_t> required_device;
        if (can_use_required_device_mask) {
            required_device.assign(layout_->Size() + 1, 0);
            for (const auto interval : layout_->Intervals(protection->RequiredPaths())) {
                ++required_device[interval.first];
                --required_device[interval.past_end];
            }
            std::partial_sum(required_device.begin(), required_device.end(), required_device.begin());
        }
        if (ReleaseSafeDeviceCopies(order, protection, required_device)) return true;
        {
            Trial preservation{*this};
            if (FitDevicePreserving(order, required_device, protection)) {
                preservation.Commit();
                return true;
            }
        }
        return FitDeviceWithoutMigration();
    }

    bool FitDevicePreserving(std::span<const std::size_t> order, std::span<const std::int32_t> required_device,
                             RecoveryIndex::PlacementProtection* protection) {
        while (Drop(0, true))
            if (Fits(0)) return true;
        // A failed placement rolls back the entire trial. A failed ranking
        // therefore stays valid until a placement or logical eviction succeeds.
        std::shared_ptr<const Coverage> no_victim;
        for (auto c : order) {
            if (work_.removed[0].contains(c)) continue;
            if (no_victim && !preview_ && !store_.WritesBackEvictions() && !HasLowerCopy(c)) {
                const auto position = *components_[0][c].position;
                if (no_victim->counts->users[0][position] > 0) continue;
            }
            const auto& component = components_[0][c];
            const bool required =
                component.member.key && (component.position && !required_device.empty()
                                             ? required_device[*component.position] != 0
                                             : protection && protection->Required(*component.member.key));
            if (required) continue;
            // A required key stays on Device. For a positioned key the mask
            // proves that releasing it cannot break an existing recovery path.
            const bool verified_by_mask = component.position && !required_device.empty();
            const bool verify_routes = !verified_by_mask;
            if (TryDevicePlacement(c, verify_routes)) {
                no_victim.reset();
                if (Fits(0)) return true;
                continue;
            }
            if (no_victim) continue;
            if (!Drop(0, false)) {
                no_victim = Cover();
                continue;
            }
            if (Fits(0)) return true;
        }
        while (!Fits(0) && Drop(0, false)) {
        }
        return Fits(0);
    }

    bool AddHostRows(std::span<const std::uint32_t> groups, std::span<const std::int32_t> buckets, bool allow_loss) {
        auto old_demand = demand_[1];
        for (std::size_t i = 0; i < groups.size(); ++i) ++demand_[1][groups[i]].blocks_by_bucket[buckets[i]];
        if (Fits(1)) return true;
        // Coverage depends on residency and survivors, not placement demand.
        // Keep the unchanged coverage in the snapshot so rejection can reuse it.
        Cover();
        Trial trial{*this};
        if (FundHost(allow_loss)) {
            trial.Commit();
            return true;
        }
        demand_[1] = std::move(old_demand);
        return false;
    }

    std::shared_ptr<const TieredGdsPlan> Finish() {
        ProfileSpan profile_span{"Planner::Finish"};
        auto result = std::make_shared<TieredGdsPlan>();
        for (std::size_t tier = 0; tier < 2; ++tier) {
            auto& out = tier == 0 ? result->device_removals : result->host_removals;
            for (auto c : work_.removed[tier]) out.push_back(components_[tier][c].member);
            std::ranges::sort(out, [&](const auto& a, const auto& b) {
                return std::tuple{-Depth(a.key), !store_.GroupIsState(a.group), a.group, a.location.lcm_block_id,
                                  a.location.slot_index} < std::tuple{-Depth(b.key), !store_.GroupIsState(b.group),
                                                                      b.group, b.location.lcm_block_id,
                                                                      b.location.slot_index};
            });
        }
        result->host_copies.assign(work_.copies.begin(), work_.copies.end());
        std::ranges::sort(result->host_copies, [&](const auto& a, const auto& b) {
            return std::tuple{-Depth(a), !store_.GroupIsState(a.group_id), a.group_id, a.content_hash.ToString(),
                              a.page_offset} < std::tuple{-Depth(b), !store_.GroupIsState(b.group_id), b.group_id,
                                                          b.content_hash.ToString(), b.page_offset};
        });
        KeySet kept;
        std::vector<std::size_t> copy_positions;
        for (const auto& key : work_.copies) copy_positions.push_back(*layout_->Position(key));
        std::ranges::sort(copy_positions);
        std::vector<RecoveryIndex::Path> kept_paths;
        for (std::size_t u = 0; u < points_.size(); ++u) {
            if (!baseline_[u] || work_.dropped.contains(u)) continue;
            const auto& route = Route(points_[u].hash);
            FatalCheck(route.Available(), "a joint GDS plan lost an unauthorized recovery point");
            const bool migrating = std::ranges::any_of(layout_->Intervals(route.host_paths), [&](auto range) {
                const auto at = std::ranges::lower_bound(copy_positions, range.first);
                return at != copy_positions.end() && *at < range.past_end;
            });
            if (migrating) kept_paths.insert(kept_paths.end(), route.host_paths.begin(), route.host_paths.end());
        }
        Visit(kept_paths, [&](const CacheKey& key) {
            if (!work_.copies.contains(key) && store_.Groups()[key.group_id].Index().Contains(Pool(1), key))
                kept.insert(key);
        });
        result->host_kept.assign(kept.begin(), kept.end());
        for (auto u : work_.dropped) result->losses.push_back(points_[u].hash);
        result->fresh_rejections = work_.fresh_rejections;
        result->stats = work_.stats;
        result->trace = std::move(work_.trace);
        result->stats.committed_plans = 1;
        result->stats.planning_nanoseconds =
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started_).count();
        result->stats.device_copies_released = result->device_removals.size();
        result->stats.host_copies_reserved = result->host_copies.size();
        return result;
    }

    void VisitCleaningCandidates(const std::function<bool(HostCleaningCandidate)>& visit) {
        ProfileSpan profile_span{"Planner::Cleaning"};
        const auto coverage = Cover();
        struct Ranked {
            std::size_t unit;
            double score;
        };
        std::vector<Ranked> result;
        std::vector<double> sizes(points_.size(), 0);
        for (const auto& component : components_[1]) {
            if (!component.position || coverage->counts->users[1][*component.position] != 1) continue;
            sizes[coverage->counts->owners[1][*component.position] - 1] +=
                1.0 / Pool(1).Packing(component.member.group);
        }
        for (std::size_t u = 0; u < points_.size(); ++u) {
            if (!baseline_[u] || held_[u] || sizes[u] <= 0) continue;
            const auto [benefit, fallback] = Benefit(u, *coverage);
            if (benefit <= 0) continue;
            double extra_read_cost = 0;
            // Intervals may merge adjacent coordinates from different groups.
            // Union paths within each group before applying its block cost.
            std::vector<RecoveryIndex::Path> group_paths;
            for (std::size_t group = 0; group < store_.Groups().size(); ++group) {
                group_paths.clear();
                for (const auto& path : coverage->routes[u]->host_paths)
                    if (path.first.group_id == group) group_paths.push_back(path);
                std::size_t blocks = 0;
                for (const auto range : layout_->Intervals(group_paths)) blocks += range.past_end - range.first;
                if (blocks > 0)
                    extra_read_cost += static_cast<double>(blocks) * store_.EvictionConfig().disk_block_costs.at(group);
            }
            if (extra_read_cost >= benefit || coverage->routes[u]->host_paths.empty()) continue;
            result.push_back({u, points_[u].host_stamp + benefit / sizes[u]});
        }
        std::ranges::sort(result, [&](const auto& a, const auto& b) {
            return std::tuple{a.score, points_[a.unit].sequence} < std::tuple{b.score, points_[b.unit].sequence};
        });
        // Keep dependencies as ranges until this candidate reaches the write
        // budget. A dense checkpoint chain must not expand every prefix first.
        for (const auto& ranked : result) {
            const auto u = ranked.unit;
            HostCleaningCandidate candidate{points_[u].hash, ranked.score, points_[u].sequence, {}};
            Visit(coverage->routes[u]->host_paths, [&](const CacheKey& key) { candidate.keys.push_back(key); });
            Visit(coverage->routes[u]->disk_paths,
                  [&](const CacheKey& key) { candidate.disk_dependencies.push_back(key); });
            if (!visit(std::move(candidate))) break;
        }
    }

private:
    bool CanRemoveHost(const CacheKey& key, CacheBlockLocation location) const {
        return !host_exclusions_->host_protected_locations.contains(location) &&
               store_.Groups()[key.group_id].Index().UnpinnedCandidateAt(Pool(1), location).has_value();
    }
    // Host is read-only until a Device decision drops a point. Gather that
    // point's selected Host ranges and State, instead of enumerating the pool.
    void GatherHostVictims(std::size_t unit, const Coverage& coverage) {
        const auto add = [&](const CacheKey& key) {
            const auto location = store_.LocationOf(Pool(1), key.group_id, key);
            if (!location || !CanRemoveHost(key, *location) ||
                !by_location_[1].TryEmplace(*location, components_[1].size()).second)
                return;
            components_[1].push_back({{key.group_id, *location, key, false}, layout_->Position(key), false});
        };
        for (std::size_t g = 0; g < store_.Groups().size(); ++g)
            if (store_.GroupIsState(g))
                add({.group_id = static_cast<std::uint32_t>(g), .content_hash = points_[unit].hash});
        for (const auto range : layout_->Intervals(coverage.routes[unit]->host_paths))
            for (auto pos = range.first; pos < range.past_end; ++pos)
                if (coverage.counts->users[1][pos] == 1) add(layout_->KeyAt(pos));
    }
    std::optional<std::size_t> CandidateForKey(std::size_t tier, const CacheKey& key) const {
        const auto location = store_.LocationOf(Pool(tier), key.group_id, key);
        if (!location) return std::nullopt;
        const auto* candidate = by_location_[tier].Find(*location);
        return candidate ? std::optional{*candidate} : std::nullopt;
    }
    bool HasLowerCopy(std::size_t c) const {
        const auto& component = components_[0][c];
        const auto& key = component.member.key;
        return !key || !component.position || work_.view.Present(*key, CacheTier::kHost) ||
               work_.view.Present(*key, CacheTier::kDisk) || store_.HasReservedHostKey(*key);
    }
    bool ReleaseSafeDeviceCopies(std::span<const std::size_t> order, RecoveryIndex::PlacementProtection* protection,
                                 std::span<const std::int32_t> required_device) {
        ProfileSpan profile_span{"Planner::ReleaseSafeDeviceCopies"};
        // With no lower-tier residency/promises and no broken point, every
        // indexed key is required on Device. Only unindexed orphans can leave.
        const bool only_device_routes =
            !preview_ && store_.RecoveryDependencies().GetStats().broken == 0 && store_.PendingHostKeys().empty() &&
            std::ranges::all_of(store_.Groups(), [&](const auto& group) {
                return (!store_.HostPool() || group.Index().NumEntries(*store_.HostPool()) == 0) &&
                       (!store_.DiskPool() || group.Index().NumEntries(*store_.DiskPool()) == 0);
            });
        // With only full-history and State groups, no promises or preview,
        // the suffix after the last Host hole is jointly releasable. Keep
        // the normal depth order and apply all safe changes in one overlay.
        const bool batch = protection && !preview_ && store_.PendingHostKeys().empty() &&
                           std::ranges::all_of(store_.MatchOrder(), [&](auto g) {
                               return store_.GroupIsState(g) ||
                                      (store_.Groups()[g].Matcher().IsPrefixClosed() &&
                                       store_.Geometry()[g].BlockGranularity() == store_.PrefixGranularity());
                           });
        std::vector<RecoveryIndex::View::Change> changes;
        std::size_t next = 0;
        const bool fits = capacity_[0]->SelectUntilFits(demand_[0], [&] {
            while (next < order.size()) {
                const auto c = order[next++];
                const auto& component = components_[0][c];
                if (only_device_routes && component.position) continue;
                if (component.member.key) {
                    if (batch ? (component.position && required_device[*component.position] != 0)
                              : !work_.view.TryRemoveDeviceCopy(*component.member.key))
                        continue;
                }
                if (auto change = RecordRemoval(0, c); batch && change) changes.push_back(*change);
                work_.coverage.reset();
                work_.dirty_routes.clear();
                return true;
            }
            return false;
        });
        ApplyChanges(changes);
        return fits;
    }

    void RecordUndo(Undo change) {
        if (!trials_.empty()) undo_.push_back(std::move(change));
    }
    void Rollback(std::size_t mark) {
        while (undo_.size() > mark) {
            const auto& change = undo_.back();
            if (const auto* removal = std::get_if<RemovalUndo>(&change)) {
                const auto& member = components_[removal->tier][removal->component].member;
                work_.removed[removal->tier].erase(removal->component);
                capacity_[removal->tier]->Restore(member.group, member.location);
            } else if (const auto* copy = std::get_if<CopyUndo>(&change)) {
                if (copy->added)
                    work_.copies.erase(copy->key);
                else
                    work_.copies.insert(copy->key);
                copy_blocks_by_bucket_[copy->key.group_id][copy->bucket] += copy->added ? -1 : 1;
            } else {
                work_.dropped.erase(std::get<DropUndo>(change).unit);
            }
            undo_.pop_back();
        }
    }
    bool TryDevicePlacement(std::size_t c, bool verify_routes) {
        Trial trial{*this};
        Remove(0, c);
        if ((verify_routes && !Preserve(store_.WritesBackEvictions())) || (store_.HostPool() && !FundHost(true)))
            return false;
        trial.Commit();
        return true;
    }
    bool FitDeviceWithoutMigration() {
        CacheEvictionPlan capacity{Pool(0), store_.Groups()};
        for (const auto& component : components_[0]) capacity.Remove(component.member.group, component.member.location);
        if (!capacity.Fits(demand_[0])) return false;

        // Ordinary losses still use Device scores and advance only Lambda_D.
        while (!Fits(0) && Drop(0, false)) {
        }
        if (Fits(0)) return true;

        // A held State excludes its unit from ordinary ranking, but cannot
        // reserve unowned KV on its behalf. The candidate census has already
        // excluded all live owners and request-protected locations. Reclaim
        // only those candidates, accounting for every route actually lost.
        // As in the no-Host planner, this exceptional block fallback has no
        // finite exclusive-unit score and does not advance either watermark.
        std::vector<RecoveryIndex::View::Change> changes;
        for (std::size_t c = 0; c < components_[0].size(); ++c) {
            if (work_.removed[0].contains(c)) continue;
            if (auto change = RecordRemoval(0, c)) changes.push_back(*change);
            ++work_.stats.fallback_blocks;
            if (Fits(0)) break;
        }
        FatalCheck(Fits(0), "the complete eligible Device census must satisfy its proven demand");
        // Physical capacity picks this cut independently of route availability.
        // Removing more Device copies cannot restore a lost route. Resolve the
        // union once and account for each lost checkpoint in the final overlay.
        ApplyChanges(changes);
        for (std::size_t u = 0; u < points_.size(); ++u) {
            if (!baseline_[u] || work_.dropped.contains(u) || Resolve(points_[u].hash, false).Available()) continue;
            DropPoint(u);
            ++work_.stats.fallback_units;
            ObserveGdsScore(work_.trace,
                            {points_[u].hash, CacheTier::kDevice, GdsScoreObservation::Cause::kCapacityFallback,
                             points_[u].tokens, 0, points_[u].stamp, 0, 0, work_.stats.watermark});
        }
        return true;
    }

    const RecoveryIndex::Entry& Route(const ContentHash& hash) const {
        return preview_ ? preview_->At(hash, work_.view) : work_.view.At(hash);
    }
    RecoveryIndex::Entry Resolve(const ContentHash& hash, bool allow_copy) const {
        return preview_ ? preview_->Resolve(hash, work_.view, allow_copy) : work_.view.Resolve(hash, allow_copy);
    }
    std::size_t NumTiers() const { return store_.HostPool() ? 2 : 1; }
    const BlockPool& Pool(std::size_t tier) const { return tier == 0 ? store_.DevicePool() : *store_.HostPool(); }
    std::int32_t Depth(const std::optional<CacheKey>& key) const {
        const auto* node = key ? store_.Boundaries().Find(key->content_hash) : nullptr;
        return node ? node->boundary_tokens : 0;
    }
    template <typename F>
    void Visit(std::span<const RecoveryIndex::Path> paths, F&& f) const {
        for (auto interval : layout_->Intervals(paths))
            for (auto p = interval.first; p < interval.past_end; ++p) f(layout_->KeyAt(p));
    }
    void ApplyChanges(std::span<const RecoveryIndex::View::Change> changes) {
        if (changes.empty()) return;
        const auto changed = work_.view.ApplyAndReport(changes);
        if (preview_) {
            work_.coverage.reset();
            work_.dirty_routes.clear();
        } else if (work_.coverage) {
            for (const auto& hash : changed)
                if (auto point = by_hash_.find(hash); point != by_hash_.end()) work_.dirty_routes.insert(point->second);
        }
    }
    std::optional<RecoveryIndex::View::Change> RecordRemoval(std::size_t tier, std::size_t c) {
        if (!work_.removed[tier].insert(c).second) return std::nullopt;
        const auto& member = components_[tier][c].member;
        capacity_[tier]->Remove(member.group, member.location);
        RecordUndo(RemovalUndo{tier, c});
        if (member.key)
            return RecoveryIndex::View::Change{*member.key, tier == 0 ? CacheTier::kDevice : CacheTier::kHost, false};
        return std::nullopt;
    }
    void Remove(std::size_t tier, std::size_t c) {
        if (auto change = RecordRemoval(tier, c)) ApplyChanges(std::span{&*change, 1});
    }
    bool ChangeCopy(const CacheKey& key, bool present) {
        if (present ? !work_.copies.insert(key).second : work_.copies.erase(key) == 0) return false;
        const auto location = store_.LocationOf(Pool(0), key.group_id, key);
        FatalCheck(location.has_value(), "a reserved copy has a Device source before commit");
        const auto bucket = store_.Groups()[key.group_id].Allocator().BucketOf(*location);
        auto& count = copy_blocks_by_bucket_[key.group_id][bucket];
        count += present ? 1 : -1;
        RecordUndo(CopyUndo{key, static_cast<std::size_t>(bucket), present});
        return true;
    }
    void DropPoint(std::size_t u) {
        if (!work_.dropped.insert(u).second) return;
        RecordUndo(DropUndo{u});
        if (work_.coverage) work_.dirty_routes.insert(u);
    }
    bool Fits(std::size_t tier) const {
        if (tier == 0) return capacity_[0]->Fits(demand_[0]);
        auto demands = demand_[tier];
        if (tier == 1) {
            for (std::size_t group = 0; group < demands.size(); ++group) {
                for (std::size_t bucket = 0; bucket < demands[group].blocks_by_bucket.size(); ++bucket) {
                    const auto base = demands[group].blocks_by_bucket[bucket];
                    const auto copies = copy_blocks_by_bucket_[group][bucket];
                    if (base > std::numeric_limits<std::int64_t>::max() - copies) return false;
                    demands[group].blocks_by_bucket[bucket] = base + copies;
                }
            }
        }
        return capacity_[tier]->Fits(demands);
    }
    void AdjustCoverage(CoverageCounts& counts, const RecoveryIndex::Entry& route, std::size_t unit,
                        std::int64_t delta) const {
        for (std::size_t tier = 0; tier < 2; ++tier)
            for (const auto range : layout_->Intervals(tier == 0 ? route.device_paths : route.host_paths))
                for (auto position = range.first; position < range.past_end; ++position) {
                    counts.users[tier][position] += delta;
                    counts.owners[tier][position] ^= unit + 1;
                }
    }
    std::shared_ptr<const Coverage> Cover() {
        ProfileSpan profile_span{"Planner::Cover"};
        if (work_.coverage && work_.dirty_routes.empty()) return work_.coverage;
        if (work_.coverage) {
            auto next = std::make_shared<Coverage>(*work_.coverage);
            std::shared_ptr<CoverageCounts> counts;
            for (auto unit : work_.dirty_routes) {
                const auto& before = *next->routes[unit];
                auto after = Route(points_[unit].hash);
                const bool active = baseline_[unit] && !work_.dropped.contains(unit);
                if (active != next->active[unit] || before.device_paths != after.device_paths ||
                    before.host_paths != after.host_paths) {
                    if (!counts) counts = std::make_shared<CoverageCounts>(*next->counts);
                    if (next->active[unit]) AdjustCoverage(*counts, before, unit, -1);
                    if (active) AdjustCoverage(*counts, after, unit, 1);
                }
                if (before != after) next->routes[unit] = std::make_shared<RecoveryIndex::Entry>(std::move(after));
                next->active[unit] = active;
            }
            if (counts) next->counts = std::move(counts);
            work_.dirty_routes.clear();
            work_.coverage = next;
            return next;
        }
        auto coverage = std::make_shared<Coverage>();
        auto counts = std::make_shared<CoverageCounts>();
        auto& result = *coverage;
        result.routes.reserve(points_.size());
        result.active.reserve(points_.size());
        std::array<std::vector<std::int64_t>, 2> delta{std::vector<std::int64_t>(layout_->Size() + 1),
                                                       std::vector<std::int64_t>(layout_->Size() + 1)};
        std::array<std::vector<std::size_t>, 2> owner_delta{std::vector<std::size_t>(layout_->Size() + 1),
                                                            std::vector<std::size_t>(layout_->Size() + 1)};
        for (std::size_t unit = 0; unit < points_.size(); ++unit) {
            auto route = Route(points_[unit].hash);
            const bool active = baseline_[unit] && !work_.dropped.contains(unit);
            if (active)
                for (std::size_t tier = 0; tier < 2; ++tier)
                    for (const auto range : layout_->Intervals(tier == 0 ? route.device_paths : route.host_paths)) {
                        ++delta[tier][range.first];
                        --delta[tier][range.past_end];
                        owner_delta[tier][range.first] ^= unit + 1;
                        owner_delta[tier][range.past_end] ^= unit + 1;
                    }
            result.routes.push_back(std::make_shared<RecoveryIndex::Entry>(std::move(route)));
            result.active.push_back(active);
        }
        for (std::size_t tier = 0; tier < 2; ++tier) {
            counts->users[tier].resize(layout_->Size());
            counts->owners[tier].resize(layout_->Size());
            std::int64_t users = 0;
            std::size_t owners = 0;
            for (std::size_t position = 0; position < layout_->Size(); ++position) {
                users += delta[tier][position];
                owners ^= owner_delta[tier][position];
                counts->users[tier][position] = users;
                counts->owners[tier][position] = owners;
            }
        }
        result.counts = std::move(counts);
        work_.dirty_routes.clear();
        work_.coverage = coverage;
        return coverage;
    }
    bool Preserve(bool allow_copy) {
        ProfileSpan profile_span{"Planner::Preserve"};
        KeySet needed;
        std::vector<RecoveryIndex::Path> required;
        for (std::size_t u = 0; u < points_.size(); ++u) {
            if (!baseline_[u] || work_.dropped.contains(u)) continue;
            if (Route(points_[u].hash).Available()) continue;
            if (!allow_copy) return false;
            const auto route = Resolve(points_[u].hash, true);
            if (!route.Available()) return false;
            required.insert(required.end(), route.host_paths.begin(), route.host_paths.end());
        }
        bool copyable = true;
        Visit(required, [&](const CacheKey& key) {
            if (work_.view.Present(key, CacheTier::kHost) || store_.HasReservedHostKey(key)) return;
            const auto metadata = store_.Groups()[key.group_id].Index().Inspect(Pool(0), key);
            if (!metadata || metadata->metadata.demoted ||
                (metadata->metadata.session && metadata->metadata.session->demoted) ||
                metadata->metadata.eviction.last_access_epoch == CacheStore::kSupersededAccessEpoch) {
                copyable = false;
                return;
            }
            needed.insert(key);
        });
        if (!copyable) return false;
        std::vector<RecoveryIndex::View::Change> changes;
        for (const auto& key : needed) {
            if (ChangeCopy(key, true)) changes.push_back({key, CacheTier::kHost, true});
        }
        ApplyChanges(changes);
        return true;
    }
    bool FundHost(bool allow_loss) {
        if (Fits(1)) return true;
        auto coverage = Cover();
        // A copy unused by the selected legal routes is a placement victim,
        // irrespective of its old aged rank. Recheck after every logical drop.
        for (;;) {
            for (std::size_t c = 0; c < components_[1].size(); ++c) {
                if (work_.removed[1].contains(c)) continue;
                const auto p = components_[1][c].position;
                if (p && coverage->counts->users[1][*p] != 0) continue;
                Remove(1, c);
                // No selected surviving route uses this copy. Keep its coverage
                // across successful rows while still updating the route overlay.
                work_.coverage = coverage;
                if (Fits(1)) return true;
            }
            // Replacing an eligible Host key with the same published Disk
            // key leaves Host-or-Disk coverage unchanged. Price the added
            // reads on selected routes from their shared consumer counts;
            // do not clone and resolve a full plan for every clean key.
            std::optional<std::size_t> clean;
            double least_cost = std::numeric_limits<double>::infinity();
            if (store_.DiskPool()) {
                for (std::size_t c = 0; c < components_[1].size(); ++c) {
                    const auto& component = components_[1][c];
                    if (work_.removed[1].contains(c) || !component.member.key ||
                        !work_.view.Present(*component.member.key, CacheTier::kDisk))
                        continue;
                    const double rank = store_.UsesGds()
                                            ? store_.EvictionConfig().disk_block_costs[component.member.group] *
                                                  coverage->counts->users[1][*component.position] *
                                                  Pool(1).Packing(component.member.group)
                                            : 0;
                    if (!clean || rank < least_cost) {
                        least_cost = rank;
                        clean = c;
                    }
                }
            }
            if (clean) {
                Remove(1, *clean);
                FatalCheck(Preserve(false), "a same-key Disk copy must preserve the Host route");
                ++work_.stats.host_clean_copies_released;
                if (Fits(1)) return true;
                coverage = Cover();
                continue;
            }
            if (!allow_loss || !Drop(1, false)) return false;
            if (Fits(1)) return true;
            coverage = Cover();
        }
    }
    std::pair<double, std::int32_t> Benefit(std::size_t u, const Coverage& coverage) const {
        const auto& cost = *store_.EvictionConfig().prefill_cost;
        double without = cost.Between(0, points_[u].tokens);
        std::int32_t fallback = 0;
        auto parent = points_[u].parent;
        while (parent) {
            const auto p = by_hash_.find(*parent);
            if (p == by_hash_.end()) break;
            if (!work_.dropped.contains(p->second) && coverage.routes[p->second]->Available()) {
                const double candidate = coverage.routes[p->second]->disk_read_cost +
                                         cost.Between(points_[p->second].tokens, points_[u].tokens);
                if (candidate < without) {
                    without = candidate;
                    fallback = points_[p->second].tokens;
                }
                // A shallower ancestor has nonnegative read cost and more
                // prefill work, so it cannot beat this memory-ready one.
                if (coverage.routes[p->second]->disk_read_cost == 0) break;
            }
            parent = points_[p->second].parent;
        }
        return {std::max(0.0, without - coverage.routes[u]->disk_read_cost), fallback};
    }
    bool Drop(std::size_t tier, bool demoted_only) {
        ProfileSpan profile_span{"Planner::Drop"};
        if (demoted_only && std::ranges::none_of(components_[tier], [](const auto& c) { return c.demoted; }))
            return false;
        const auto coverage = Cover();
        std::vector<double> sizes(points_.size(), 0);
        std::vector<bool> demoted(points_.size(), true);
        for (std::size_t c = 0; c < components_[tier].size(); ++c) {
            if (work_.removed[tier].contains(c)) continue;
            const auto p = components_[tier][c].position;
            if (!p || coverage->counts->users[tier][*p] != 1) continue;
            const auto u = coverage->counts->owners[tier][*p] - 1;
            sizes[u] += 1.0 / Pool(tier).Packing(components_[tier][c].member.group);
            demoted[u] = demoted[u] && components_[tier][c].demoted;
        }
        if (tier == 1)
            for (const auto& key : work_.copies) {
                const auto p = layout_->Position(key);
                if (p && coverage->counts->users[1][*p] == 1) {
                    const auto u = coverage->counts->owners[1][*p] - 1;
                    sizes[u] += 1.0 / Pool(1).Packing(key.group_id);
                    demoted[u] = false;
                }
            }
        struct Choice {
            std::size_t unit;
            double score;
            bool ordinary;
            std::int32_t fallback;
        };
        std::vector<Choice> choices;
        for (std::size_t u = 0; u < points_.size(); ++u) {
            if (!baseline_[u] || held_[u] || work_.dropped.contains(u) || sizes[u] <= 0) continue;
            if (demoted_only && !demoted[u]) continue;
            const auto [gain, fallback] = Benefit(u, *coverage);
            const double stamp = tier == 0 ? points_[u].stamp : points_[u].host_stamp;
            choices.push_back({u, stamp + gain / sizes[u], !demoted[u], fallback});
            ObserveGdsScore(work_.trace,
                            {points_[u].hash, tier == 0 ? CacheTier::kDevice : CacheTier::kHost,
                             GdsScoreObservation::Cause::kJointRoutes, points_[u].tokens, fallback, stamp, sizes[u],
                             choices.back().score, tier == 0 ? work_.stats.watermark : work_.stats.host_watermark});
        }
        if (choices.empty()) return false;
        const auto rank = [&](const Choice& choice) {
            return std::tuple{choice.ordinary, choice.score, points_[choice.unit].fresh, points_[choice.unit].sequence};
        };
        std::ranges::sort(choices, [&](const auto& a, const auto& b) { return rank(a) < rank(b); });
        const auto chosen = choices.front();
        const auto u = chosen.unit;
        const bool rejected = points_[u].fresh && chosen.ordinary && choices.size() > 1 && choices[1].ordinary &&
                              chosen.score < choices[1].score;
        if (rejected) {
            work_.fresh_rejections.push_back(points_[u].hash);
            ++work_.stats.logical_rejections;
            ++work_.stats.retention_rejections;
        } else {
            ++work_.stats.logical_evictions;
            if (chosen.ordinary) {
                ++work_.stats.evicted_units;
                auto& watermark = tier == 0 ? work_.stats.watermark : work_.stats.host_watermark;
                watermark = std::max(watermark, chosen.score);
            } else
                ++work_.stats.demoted_units;
        }
        if (!coverage->routes[u]->device_ready) ++work_.stats.mixed_tier_units;
        using Cause = GdsScoreObservation::Cause;
        ObserveGdsScore(work_.trace,
                        {points_[u].hash, tier == 0 ? CacheTier::kDevice : CacheTier::kHost,
                         rejected          ? Cause::kRejection
                         : chosen.ordinary ? Cause::kEviction
                                           : Cause::kDemotion,
                         points_[u].tokens, chosen.fallback, tier == 0 ? points_[u].stamp : points_[u].host_stamp,
                         sizes[u], chosen.score, tier == 0 ? work_.stats.watermark : work_.stats.host_watermark});
        DropPoint(u);
        if (host_exclusions_) GatherHostVictims(u, *coverage);
        std::vector<RecoveryIndex::View::Change> changes;
        // State copies identify the point. Other points can still use its
        // history, which leaves only when the range has one remaining owner.
        for (std::size_t t = 0; t < 2; ++t) {
            for (std::size_t c = 0; c < components_[t].size(); ++c) {
                if (work_.removed[t].contains(c)) continue;
                const auto& component = components_[t][c];
                const bool own_state = component.member.key && store_.GroupIsState(component.member.group) &&
                                       component.member.key->content_hash == points_[u].hash;
                const bool exclusive = component.position && coverage->counts->users[t][*component.position] == 1 &&
                                       coverage->counts->owners[t][*component.position] == u + 1;
                if (own_state || exclusive)
                    if (auto change = RecordRemoval(t, c)) changes.push_back(*change);
            }
        }
        std::vector<CacheKey> cancelled;
        for (const auto& key : work_.copies) {
            const auto p = layout_->Position(key);
            if ((store_.GroupIsState(key.group_id) && key.content_hash == points_[u].hash) ||
                (p && coverage->counts->users[1][*p] == 1 && coverage->counts->owners[1][*p] == u + 1))
                cancelled.push_back(key);
        }
        for (const auto& key : cancelled) {
            if (ChangeCopy(key, false)) changes.push_back({key, CacheTier::kHost, false});
            if (auto c = CandidateForKey(1, key))
                if (auto change = RecordRemoval(1, *c)) changes.push_back(*change);
        }
        ApplyChanges(changes);
        return true;
    }

    const CacheStore& store_;
    const std::chrono::steady_clock::time_point started_;
    const AdmissionCandidateConstraints* const host_exclusions_;
    const PublicationPreview* const preview_;
    std::shared_ptr<const RecoveryLayout> layout_;
    std::vector<CheckpointTree::RecoveryPoint> points_;
    std::unordered_map<ContentHash, std::size_t> by_hash_;
    std::vector<bool> baseline_, held_;
    std::array<std::vector<Component>, 2> components_;
    std::pmr::monotonic_buffer_resource scratch_{};
    std::array<FlatHashMap<CacheBlockLocation, std::size_t>, 2> by_location_;
    Work work_;
    std::array<std::vector<BlockPlacementDemand>, 2> demand_;
    std::vector<std::vector<std::int64_t>> copy_blocks_by_bucket_;
    std::array<std::unique_ptr<CacheEvictionPlan>, 2> capacity_;
    std::vector<Undo> undo_;
    std::vector<std::size_t> trials_;
};
}  // namespace

PlannedEviction TieredVictims(std::shared_ptr<const TieredGdsPlan> plan, std::pmr::memory_resource* resource) {
    PlannedEviction result;
    auto& set = result.victims.emplace_back(resource);
    set.exact_removal = true;
    for (const auto& member : plan->device_removals)
        set.members.push_back({member.group, member.location, false, member.request_reclaim});
    result.gds = std::make_unique<GdsEvictionCommit>();
    result.gds->tiered = std::move(plan);
    return result;
}

namespace {
// Try the existing physical candidate order before building logical ownership
// for the whole pool. Every removal must preserve the available recovery points.
std::shared_ptr<TieredGdsPlan> TryMirroredPlacement(const CacheStore& store, CacheTier tier,
                                                    const AdmissionCandidateConstraints& constraints,
                                                    std::span<const BlockPlacementDemand> demands,
                                                    std::chrono::steady_clock::time_point started,
                                                    RecoveryIndex::PlacementProtection* protection) {
    ProfileSpan span{"Gds::TryMirroredPlacement"};
    const bool device = tier == CacheTier::kDevice;
    const auto& pool = device ? store.DevicePool() : *store.HostPool();
    const auto& mirror = device ? *store.HostPool() : store.DevicePool();
    CacheEvictionPlan capacity{pool, store.Groups()};
    CacheEvictionCandidates candidates{store.Groups(), pool, CheckpointAging{}};
    auto plan = std::make_shared<TieredGdsPlan>();
    auto& removals = device ? plan->device_removals : plan->host_removals;
    std::vector<RecoveryIndex::View::Change> changes;
    // Host placement supplies empty constraints. The Device exclusion sets
    // include planned hits, preview dependencies and request-owned candidates.
    // A speculative pass should not census the whole pool before the full
    // planner gets its turn. Count only skipped candidates, so a large
    // placement made entirely of eligible keys can still finish here.
    constexpr std::size_t kMaxSkipped = 16384;
    std::size_t skipped = 0;
    const bool fits = capacity.SelectUntilFits(demands, [&] {
        while (auto candidate =
                   candidates.Next(constraints.request_reclaim_candidates, constraints.protected_locations,
                                   constraints.request_reclaim_locations, [](CacheBlockLocation) { return false; })) {
            const auto& index = store.Groups()[candidate->group_id].Index();
            const auto key = index.KeyOf(pool, candidate->location);
            if (key && protection && protection->Required(*key)) {
                if (++skipped >= kMaxSkipped) return false;
                continue;
            }
            if (key && !protection && !index.Contains(mirror, *key)) return false;
            if (key) changes.push_back({*key, tier, false});
            removals.push_back({candidate->group_id, candidate->location, key,
                                constraints.request_reclaim_locations.contains(candidate->location)});
            capacity.Remove(candidate->group_id, candidate->location);
            return true;
        }
        return false;
    });
    if (!fits) return nullptr;
    RecoveryIndex::View view{store.RecoveryDependencies()};
    if (constraints.publication) constraints.publication->Apply(view);
    for (const auto& point : view.ApplyAndReport(changes)) {
        // An optional Host replica can use an unreferenced copy, but cannot
        // displace any chosen route. Device duplicates can move a route to Host.
        if (!device || !view.At(point).Available()) return nullptr;
    }
    plan->stats.watermark = store.Checkpoints().Watermark();
    plan->stats.host_watermark = store.Checkpoints().HostWatermark();
    plan->stats.committed_plans = 1;
    plan->stats.device_copies_released = plan->device_removals.size();
    plan->stats.planning_nanoseconds =
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count();
    return plan;
}
// An optional replica can use only Host capacity outside existing recovery
// paths. Keep a single candidate cursor across rows. A failed bucket can
// leave tentative capacity for a later row in another bucket; minimize the
// final cut against only the accepted rows before committing it.
TieredHostAllocation PlaceOptionalHostCopies(const CacheStore& store, std::span<const std::uint32_t> groups,
                                             std::span<const std::int32_t> buckets,
                                             std::chrono::steady_clock::time_point started) {
    RecoveryIndex::PlacementProtection protection{store.RecoveryDependencies(), CacheTier::kHost};
    const auto& pool = *store.HostPool();
    const auto& cached = store.Groups();
    CacheEvictionPlan capacity{pool, cached};
    CacheEvictionCandidates candidates{cached, pool, CheckpointAging{}};
    std::pmr::monotonic_buffer_resource scratch;
    const CacheEvictionCandidates::LocationSet empty{&scratch};
    auto plan = std::make_shared<TieredGdsPlan>();
    std::vector<bool> accepted(groups.size(), false);
    auto demand = EmptyBlockDemands(store);
    const auto next = [&] {
        while (auto candidate = candidates.Next({}, empty, empty, [](CacheBlockLocation) { return false; })) {
            const auto& index = cached[candidate->group_id].Index();
            const auto key = index.KeyOf(pool, candidate->location);
            if (key && protection.Required(*key)) continue;
            capacity.Remove(candidate->group_id, candidate->location);
            plan->host_removals.push_back({candidate->group_id, candidate->location, key, false});
            return true;
        }
        return false;
    };
    std::size_t placed = 0;
    for (std::size_t row = 0; row < groups.size(); ++row) {
        auto& count = demand[groups[row]].blocks_by_bucket[buckets[row]];
        ++count;
        if (capacity.SelectUntilFits(demand, next)) {
            accepted[row] = true;
            ++placed;
        } else {
            --count;
        }
    }
    if (placed != groups.size()) {
        // Keep old candidates ahead of new ones when either is sufficient.
        auto& victims = plan->host_removals;
        std::vector<bool> keep(victims.size());
        for (auto i = victims.size(); i > 0; --i) {
            const auto& member = victims[i - 1];
            capacity.Restore(member.group, member.location);
            if (!capacity.Fits(demand)) {
                capacity.Remove(member.group, member.location);
                keep[i - 1] = true;
            }
        }
        std::size_t i = 0;
        std::erase_if(victims, [&](const auto&) { return !keep[i++]; });
    }
    plan->stats.watermark = store.Checkpoints().Watermark();
    plan->stats.host_watermark = store.Checkpoints().HostWatermark();
    plan->stats.committed_plans = 1;
    plan->stats.host_copy_rejections = groups.size() - placed;
    plan->stats.planning_nanoseconds =
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count();
    return {std::move(plan), std::move(accepted), placed};
}
}  // namespace

std::optional<PlannedEviction> PlanTieredDeviceEviction(const CacheStore& store,
                                                        const AdmissionCandidateConstraints& constraints,
                                                        std::span<const BlockPlacementDemand> demands,
                                                        std::pmr::memory_resource* resource) {
    ProfileSpan profile_span{"Gds::TieredPlanAttempt"};
    const auto started = std::chrono::steady_clock::now();
    std::optional<RecoveryIndex::PlacementProtection> protection;
    if (!store.WritesBackEvictions() && !store.DiskPool()) {
        if (auto plan = TryMirroredPlacement(store, CacheTier::kDevice, constraints, demands, started, nullptr))
            return TieredVictims(std::move(plan), resource);
        protection.emplace(store.RecoveryDependencies(), CacheTier::kDevice);
        if (auto plan = TryMirroredPlacement(store, CacheTier::kDevice, constraints, demands, started, &*protection))
            return TieredVictims(std::move(plan), resource);
    }
    Planner planner{store, &constraints,
                    protection ? CandidateScope::kDeviceWithoutMigration : CandidateScope::kBothTiers, started};
    if (!planner.FitDevice(demands, protection ? &*protection : nullptr)) return std::nullopt;
    auto result = TieredVictims(planner.Finish(), resource);
    return result;
}

std::optional<PlannedEviction> PlanTieredCompaction(const CacheStore& store,
                                                    const AdmissionCandidateConstraints& constraints,
                                                    const CacheKey& key, std::pmr::memory_resource* resource) {
    ProfileSpan profile_span{"Gds::TieredPlanAttempt"};
    Planner planner{store, &constraints, CandidateScope::kBothTiers};
    if (!planner.ReleaseDeviceCopy(key)) return std::nullopt;
    return TieredVictims(planner.Finish(), resource);
}

TieredHostAllocation PlanTieredHostAllocation(const CacheStore& store, std::span<const std::uint32_t> groups,
                                              std::span<const std::int32_t> buckets,
                                              std::span<const std::size_t> segment_ends, bool allow_logical_loss,
                                              bool prefix) {
    ProfileSpan profile_span{"Gds::HostPlanAttempt"};
    auto demand = EmptyBlockDemands(store);
    for (std::size_t i = 0; i < groups.size(); ++i) ++demand[groups[i]].blocks_by_bucket[buckets[i]];
    CacheEvictionPlan empty{*store.HostPool(), store.Groups()};
    if (empty.Fits(demand)) {
        auto plan = std::make_shared<TieredGdsPlan>();
        plan->stats.watermark = store.Checkpoints().Watermark();
        plan->stats.host_watermark = store.Checkpoints().HostWatermark();
        return {std::move(plan), std::vector<bool>(groups.size(), true), segment_ends.size()};
    }
    const auto started = std::chrono::steady_clock::now();
    if (!store.DiskPool() && !store.WritesBackEvictions()) {
        std::pmr::monotonic_buffer_resource scratch;
        const AdmissionCandidateConstraints empty_constraints{&scratch};
        if (auto plan = TryMirroredPlacement(store, CacheTier::kHost, empty_constraints, demand, started, nullptr))
            return {std::move(plan), std::vector<bool>(groups.size(), true), segment_ends.size()};
        if (!allow_logical_loss && !prefix && segment_ends.size() == groups.size() &&
            std::ranges::equal(segment_ends, std::views::iota(std::size_t{1}, groups.size() + 1)))
            return PlaceOptionalHostCopies(store, groups, buckets, started);
        RecoveryIndex::PlacementProtection protection{store.RecoveryDependencies(), CacheTier::kHost};
        if (auto plan = TryMirroredPlacement(store, CacheTier::kHost, empty_constraints, demand, started, &protection))
            return {std::move(plan), std::vector<bool>(groups.size(), true), segment_ends.size()};
    }
    Planner planner{store, nullptr, allow_logical_loss ? CandidateScope::kBothTiers : CandidateScope::kHostOnly,
                    started};
    std::vector<bool> accepted(groups.size(), false);
    // A failed single-row trial restores exactly the same Work and demand.
    // Reuse that result only until another segment changes the plan.
    std::set<std::pair<std::uint32_t, std::int32_t>> failed_rows;
    std::size_t first = 0, count = 0;
    for (auto end : segment_ends) {
        _assert(end >= first && end <= groups.size(), "Host segments cover rows in order");
        const auto row = end - first == 1 ? std::optional{std::pair{groups[first], buckets[first]}} : std::nullopt;
        const bool rejected = row && failed_rows.contains(*row);
        if (!rejected && planner.AddHostRows(groups.subspan(first, end - first), buckets.subspan(first, end - first),
                                             allow_logical_loss)) {
            std::fill(accepted.begin() + first, accepted.begin() + end, true);
            ++count;
            failed_rows.clear();
        } else {
            if (prefix) break;
            if (row && !rejected) failed_rows.insert(*row);
        }
        first = end;
    }
    auto plan = planner.Finish();
    if (!allow_logical_loss) {
        auto counted = std::make_shared<TieredGdsPlan>(*plan);
        counted->stats.host_copy_rejections = std::ranges::count(accepted, false);
        plan = std::move(counted);
    }
    return {std::move(plan), std::move(accepted), count};
}
void VisitGdsHostCleaningCandidates(const CacheStore& store, const std::function<bool(HostCleaningCandidate)>& visit) {
    ProfileSpan profile_span{"Gds::CleaningAttempt"};
    Planner{store, nullptr, CandidateScope::kBothTiers}.VisitCleaningCandidates(visit);
}

}  // namespace tokenspeed
