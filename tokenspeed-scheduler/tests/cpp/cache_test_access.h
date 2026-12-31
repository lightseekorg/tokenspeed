// Copyright (c) 2026 LightSeek Foundation
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
// of the Software, and to permit persons to whom the Software is furnished to do
// so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include "cache/coordinator/cache_coordinator.h"
#include "cache/tier/transfer_manager.h"
#include "scheduler/kv_cache_events.h"
#include "utils.h"

namespace tokenspeed {

struct CacheCoordinatorTestAccess {
    static CacheStore& Store(CacheCoordinator& coordinator) { return coordinator.store_; }
    static const AdmissionHistory& History(const CacheCoordinator& coordinator) noexcept {
        return coordinator.history_;
    }
    static AdmissionResult CommitAdmission(CacheCoordinator& coordinator, AdmissionPlan&& plan,
                                           std::span<const GroupDemand> demands, const RequestProgress& progress,
                                           std::uint64_t access_epoch) {
        return coordinator.commitAdmission(std::move(plan), demands, progress, /*copy_in_blocks=*/{},
                                           /*copy_in_point=*/std::nullopt, access_epoch,
                                           /*session_id=*/{}, /*cache_group_id=*/{});
    }
    static void CommitVictims(CacheCoordinator& coordinator, const PlannedEviction& victims) {
        const CacheEvictor::VictimReasons reasons{
            .victim = &CacheEvictor::DeviceEvictionStats::admission,
            .stranded_suffix = &CacheEvictor::DeviceEvictionStats::admission,
            .request_reclaim = &CacheEvictor::DeviceEvictionStats::request_reclaim};
        const auto left = coordinator.evictor_.EvictPlanned(victims, coordinator.WritesBackEvictions(), reasons);
        _assert(left.empty(), "test commits only idle victims");
    }

    static std::size_t CacheGroupRegistrySize(const CacheCoordinator& coordinator) {
        return coordinator.sessions_.NumCacheGroupTags();
    }

    static auto MatchPrefix(CacheCoordinator& coordinator, std::span<const std::string> content_hashes) {
        return coordinator.acquirePrefix(coordinator.Prober().ProbePrefix(content_hashes),
                                         coordinator.history_.IssueAccessEpoch());
    }
    // A probe over the prompt's tokens too (tails included), acquired as an
    // admission would.
    static auto MatchPromptPrefix(CacheCoordinator& coordinator, const PromptPrefix& prompt) {
        return coordinator.acquirePrefix(coordinator.Prober().ProbePromptPrefix(prompt),
                                         coordinator.history_.IssueAccessEpoch());
    }

    static std::uint64_t NextAccessEpoch(CacheCoordinator& coordinator) {
        return coordinator.history_.IssueAccessEpoch();
    }

    // The planner's Device eviction of one entry, with its tail cascade,
    // counted as an admission's.
    static bool EvictCachedBlock(CacheCoordinator& coordinator, std::uint32_t group_id, CacheBlockLocation location) {
        return coordinator.evictor_.EvictCachedBlock(group_id, location, &CacheEvictor::DeviceEvictionStats::admission,
                                                     /*write_back_segment=*/nullptr);
    }

    // One Device entry's eviction without its cascade, counted under `reason`
    // and recorded into `segment` as an eviction write-back would (nullptr
    // drops it); false when the entry is pinned or gone.
    static bool EvictAloneInto(CacheCoordinator& coordinator, std::uint32_t group_id, CacheBlockLocation location,
                               CacheEvictor::DeviceEvictionCounts CacheEvictor::DeviceEvictionStats::*reason,
                               CacheEvictor::EvictedSegment* segment) {
        return coordinator.evictor_.EvictCachedBlockAlone(group_id, location, reason, segment).has_value();
    }

    static bool RecordDeviceEviction(CacheCoordinator& coordinator, const CacheKey& key,
                                     CacheEvictor::EvictedSegment& segment) {
        const auto location = coordinator.store_.LocationOf(coordinator.store_.DevicePool(), key.group_id, key);
        return location && coordinator.evictor_.EvictCachedBlock(
                               key.group_id, *location, &CacheEvictor::DeviceEvictionStats::admission, &segment);
    }

    // A Device-cached block, located rather than referenced: a held reference
    // would pin it against eviction.
    static std::optional<CacheBlockLocation> DeviceLocationOf(const CacheCoordinator& coordinator,
                                                              std::size_t group_index, const CacheKey& key) {
        return coordinator.store_.LocationOf(coordinator.store_.DevicePool(), group_index, key);
    }

    // A Host LRU eviction of the entry under `key` (counted under lru), with
    // its State cascade; false when it is pinned or absent.
    static bool EvictHostCachedBlock(CacheCoordinator& coordinator, const CacheKey& key) {
        const std::optional<CacheBlockLocation> location =
            coordinator.store_.LocationOf(*coordinator.store_.HostPool(), key.group_id, key);
        if (!location) {
            return false;
        }
        return coordinator.evictor_.EvictHostCachedBlock(key.group_id, *location,
                                                         &CacheEvictor::HostEvictionStats::lru);
    }

    static const BoundaryTree& BoundaryTreeOf(const CacheCoordinator& coordinator) {
        return coordinator.store_.Boundaries();
    }

    // Drops what BoundaryTree remembers of the Host prefixes that
    // write-through drains walked (verified prefixes and gap jumps).
    static void ForgetHostClosedWalks(CacheCoordinator& coordinator) {
        coordinator.store_.Boundaries().host_closed_walks_.reset();
    }

    // The Host rows of prefix-closed groups at a boundary with no link to the
    // page before it. Host SLRU takes such a boundary for the end of a chain.
    static std::vector<std::string> UnlinkedHostRows(const CacheCoordinator& coordinator) {
        std::vector<std::string> unlinked;
        const CacheStore& store = coordinator.Store();
        for (const CacheGroup& group : store.Groups()) {
            if (!group.Matcher().IsPrefixClosed()) {
                continue;
            }
            group.Index().ForEachEntryWithBoundary(
                *store.HostPool(),
                [&](const CacheKey&, const PrefixCacheIndex::CachedBlockSnapshot&, const BoundaryTree::Node* node) {
                    const std::int32_t span = node->tail_tokens > 0 ? node->tail_tokens : store.PrefixGranularity();
                    if (node->boundary_tokens == 0 || (node->parent == nullptr && node->boundary_tokens > span)) {
                        unlinked.push_back("Host group " + std::to_string(group.Id()) + " holds " +
                                           node->hash.ToString() + ", which has no link to the page before it");
                    }
                });
        }
        return unlinked;
    }

    static std::size_t LastHostUnitPlannerBuilds(const CacheCoordinator& coordinator) noexcept {
        return coordinator.Host().last_unit_planner_builds_;
    }

    static std::size_t LastHostUnitPlannerSeeds(const CacheCoordinator& coordinator) noexcept {
        return coordinator.Host().last_unit_planner_seeds_;
    }

    static std::size_t LastHostUnitAncestorPinWalks(const CacheCoordinator& coordinator) noexcept {
        return coordinator.Host().last_unit_ancestor_pin_walks_;
    }

    static std::size_t LastHostUnitVictimCandidates(const CacheCoordinator& coordinator) noexcept {
        return coordinator.Host().last_unit_victim_candidates_;
    }

    static std::size_t LastHostUnitFitCalls(const CacheCoordinator& coordinator) noexcept {
        return coordinator.Host().last_unit_fit_calls_;
    }

    static std::size_t LastPureKvLeafBuilds(const CacheCoordinator& coordinator) noexcept {
        return coordinator.Host().last_pure_kv_leaf_builds_;
    }

    static std::size_t LastPureKvLeafKeyInspections(const CacheCoordinator& coordinator) noexcept {
        return coordinator.Host().last_pure_kv_leaf_key_inspections_;
    }

    using BoundaryRouteRefreshStats = CacheCoordinator::BoundaryRouteRefreshStats;
    static std::vector<ContentHash> RefreshBoundaryRoutesWithStats(CacheCoordinator& coordinator, bool disk_enabled,
                                                                   BoundaryRouteRefreshStats& stats) {
        stats = {};
        return coordinator.refreshBoundaryRoutesImpl<true>(disk_enabled, &stats);
    }

    static auto NodeEntries(const CacheCoordinator& coordinator, const BlockPool& pool, const ContentHash& hash) {
        return coordinator.Store().NodeEntries(pool, *coordinator.store_.Boundaries().Find(hash));
    }

    // Where the boundary tree disagrees with the indexes, recounted from
    // scratch: every indexed hash has a node whose entry, State, prefix-closed
    // and pair counts match its entries on both tiers, and a node without
    // entries stays only for a child, a write-back on its way to the Host, or
    // an active publication/recovery-metadata hold. The CheckpointTree tracks
    // only checkpoints held by residency or metadata holds, and ranks each by
    // the residency the node's counts give. Empty when they agree. Call it
    // between coordinator operations.
    static std::vector<std::string> BoundaryTreeMismatches(const CacheCoordinator& coordinator) {
        struct Counts {
            std::array<std::int32_t, kNumCacheTiers> entries{};
            std::array<std::int32_t, kNumCacheTiers> state{};
            std::array<std::int32_t, kNumCacheTiers> closed{};
            std::int32_t pairs{0};
            std::uint8_t host_state_slru_tier{0};
            std::uint64_t host_state_epoch{0};
            bool host_state_all_demoted{true};
            bool host_state_all_on_disk{true};
            bool host_state_any_pinned{false};
            std::optional<std::pair<std::uint32_t, CacheBlockLocation>> host_state_first;
        };
        std::unordered_map<ContentHash, Counts> expected;
        const std::array<const BlockPool*, kNumCacheTiers> pools{
            &coordinator.store_.DevicePool(), coordinator.store_.HostPool(), coordinator.store_.DiskPool()};
        for (std::size_t i = 0; i < coordinator.store_.Groups().size(); ++i) {
            const PrefixCacheIndex& index = coordinator.store_.Groups()[i].Index();
            const bool state = coordinator.GroupIsState(i);
            const bool closed = coordinator.store_.Groups()[i].Matcher().IsPrefixClosed();
            for (std::size_t tier = 0; tier < pools.size(); ++tier) {
                if (pools[tier] == nullptr) {
                    continue;
                }
                index.ForEachEntry(
                    *pools[tier], [&](const CacheKey& key, const PrefixCacheIndex::CachedBlockSnapshot& snap) {
                        Counts& counts = expected[key.content_hash];
                        ++counts.entries[tier];
                        counts.state[tier] += state ? 1 : 0;
                        counts.closed[tier] += closed ? 1 : 0;
                        if (tier == BoundaryTree::kDevice && closed && pools[BoundaryTree::kHost] != nullptr &&
                            index.Contains(*pools[BoundaryTree::kHost], key)) {
                            ++counts.pairs;
                        }
                        if (tier == BoundaryTree::kHost && state) {
                            const std::uint8_t entry_tier = snap.metadata.eviction.slru_tier;
                            const std::uint64_t entry_epoch = snap.metadata.eviction.last_access_epoch;
                            if (entry_tier > counts.host_state_slru_tier ||
                                (entry_tier == counts.host_state_slru_tier && entry_epoch > counts.host_state_epoch)) {
                                counts.host_state_slru_tier = entry_tier;
                                counts.host_state_epoch = entry_epoch;
                            }
                            counts.host_state_all_demoted = counts.host_state_all_demoted && snap.metadata.demoted;
                            const bool on_disk = pools[BoundaryTree::kDisk] != nullptr &&
                                                 index.Contains(*pools[BoundaryTree::kDisk], key);
                            counts.host_state_all_on_disk = counts.host_state_all_on_disk && on_disk;
                            counts.host_state_any_pinned = counts.host_state_any_pinned || snap.pinned;
                            if (!counts.host_state_first || key.group_id < counts.host_state_first->first) {
                                counts.host_state_first = {key.group_id, snap.location};
                            }
                        }
                    });
            }
        }
        std::vector<std::string> mismatches;
        const BoundaryTree& tree = coordinator.store_.Boundaries();
        for (const auto& [hash, counts] : expected) {
            const BoundaryTree::Node* node = tree.Find(hash);
            if (node == nullptr) {
                mismatches.push_back("no node for the indexed hash " + hash.ToString());
                continue;
            }
            for (const std::size_t tier : BoundaryTree::kTiers) {
                if (node->Entries(tier) != counts.entries[tier] || node->StateEntries(tier) != counts.state[tier] ||
                    node->ClosedEntries(tier) != counts.closed[tier]) {
                    mismatches.push_back("entry counts of " + hash.ToString() + " on tier " + std::to_string(tier));
                }
            }
            if (node->ClosedPairs() != counts.pairs) {
                mismatches.push_back("pair count of " + hash.ToString());
            }
        }
        // Every node, by the tree's own links: one without entries hangs on
        // for a child or a store; and none is out of reach.
        const CheckpointTree& checkpoints = coordinator.Checkpoints();
        std::size_t reached = 0;
        std::size_t tracked_checkpoints = 0;
        std::vector<const BoundaryTree::Node*> pending;
        for (const BoundaryTree::Node* root = tree.FirstRoot(); root != nullptr; root = root->next_sibling) {
            pending.push_back(root);
        }
        while (!pending.empty()) {
            const BoundaryTree::Node* node = pending.back();
            pending.pop_back();
            ++reached;
            if (!expected.contains(node->hash) && node->first_child == nullptr && node->PendingHostStores() == 0 &&
                node->publications_ == 0) {
                mismatches.push_back("nothing holds the node " + node->hash.ToString());
            }
            if (checkpoints.Contains(node->hash)) {
                ++tracked_checkpoints;
                const CheckpointTree::Residency residency = tree.CheckpointResidency(*node);
                const auto ckpt_it = checkpoints.nodes_.find(node->hash);
                const bool has_metadata_holds =
                    ckpt_it != checkpoints.nodes_.end() && ckpt_it->second.metadata_holds > 0;
                if (!residency.held && !has_metadata_holds) {
                    mismatches.push_back("the checkpoint tree tracks the unheld checkpoint " + node->hash.ToString());
                }
                // Distance is reported for a checkpoint present on any tier.
                const bool present =
                    std::ranges::any_of(residency.complete, std::identity{}) || residency.pending_host_store;
                if (checkpoints.Distance(node->hash).has_value() != present) {
                    mismatches.push_back("checkpoint presence of " + node->hash.ToString());
                }
                for (const CacheTier tier : {CacheTier::kDevice, CacheTier::kHost, CacheTier::kDisk}) {
                    if (checkpoints.AgedDistance(node->hash, tier) != 0 &&
                        !residency.complete[static_cast<std::size_t>(tier)]) {
                        mismatches.push_back("aged checkpoint " + node->hash.ToString() + " incomplete on tier " +
                                             std::to_string(static_cast<int>(tier)));
                    }
                }
            }
            for (const BoundaryTree::Node* child = node->first_child; child != nullptr; child = child->next_sibling) {
                pending.push_back(child);
            }
        }
        if (reached != tree.Size()) {
            mismatches.push_back("nodes out of reach of the roots");
        }
        if (tracked_checkpoints != checkpoints.Size()) {
            mismatches.push_back("the checkpoint tree tracks a checkpoint without a boundary node");
        }
        // Verify checkpointless Host leaves and Host State ranking structures
        // against a brute-force walk of the tree and Host State indexes.
        {
            std::unordered_set<const BoundaryTree::Node*> exp_ckptless_leaves;
            std::unordered_set<const BoundaryTree::Node*> exp_dead_host_states;
            std::unordered_set<const BoundaryTree::Node*> exp_host_dev_ckpts;
            std::unordered_map<std::uint64_t, std::unordered_set<const BoundaryTree::Node*>> exp_host_tails_by_epoch;
            std::unordered_map<std::uint64_t, std::unordered_set<const BoundaryTree::Node*>> exp_dev_ckpts_by_epoch;
            std::array<std::unordered_map<const BoundaryTree::Node*, BoundaryTree::HostStateKey>,
                       BoundaryTree::kNumHostStateBuckets>
                exp_regular_buckets;
            std::vector<const BoundaryTree::Node*> walk;
            for (const BoundaryTree::Node* root = tree.FirstRoot(); root != nullptr; root = root->next_sibling) {
                walk.push_back(root);
            }
            while (!walk.empty()) {
                const BoundaryTree::Node* node = walk.back();
                walk.pop_back();
                if (node->OnHost() && node->children_on_host == 0 &&
                    node->checkpoint_boundaries_in_subtree[BoundaryTree::kHost] == 0) {
                    exp_ckptless_leaves.insert(node);
                } else if (node->prev_checkpointless_host_leaf != nullptr ||
                           node->next_checkpointless_host_leaf != nullptr) {
                    mismatches.push_back("stale checkpointless_host_leaf pointer on " + node->hash.ToString());
                }
                if (tree.RanksHostStateSegments()) {
                    const auto exp_it = expected.find(node->hash);
                    const std::int32_t expected_host_states =
                        exp_it != expected.end() ? exp_it->second.state[BoundaryTree::kHost] : 0;
                    if (static_cast<std::int32_t>(node->HostStateMembers().size()) != expected_host_states) {
                        mismatches.push_back("HostStateMembers count mismatch on " + node->hash.ToString());
                    }
                    if (expected_host_states > 0) {
                        const Counts& counts = exp_it->second;
                        if ((node->tail_tokens > 0 && !tree.Tails().Contains(node->hash)) ||
                            expected_host_states < coordinator.store_.NumStateGroups()) {
                            exp_dead_host_states.insert(node);
                        }
                        if (node->StateEntries(BoundaryTree::kDevice) > 0) {
                            exp_host_dev_ckpts.insert(node);
                        }
                        if (node->tail_tokens > 0 && node->LatestStateAccessEpoch() > 0) {
                            exp_host_tails_by_epoch[node->LatestStateAccessEpoch()].insert(node);
                        }
                        if (node->IsHostStateSuspended()) {
                            if (!counts.host_state_any_pinned) {
                                mismatches.push_back("suspended Host State node has no pinned block on " +
                                                     node->hash.ToString());
                            }
                        } else if (counts.host_state_first.has_value()) {
                            const bool is_tail = node->tail_tokens > 0;
                            BoundaryTree::HostStateBucket exp_bucket = BoundaryTree::HostStateBucket::kAligned;
                            if (counts.host_state_all_demoted) {
                                exp_bucket = counts.host_state_all_on_disk
                                                 ? BoundaryTree::HostStateBucket::kDemotedClean
                                                 : (is_tail ? BoundaryTree::HostStateBucket::kDemotedTail
                                                            : BoundaryTree::HostStateBucket::kDemotedAligned);
                            } else if (counts.host_state_all_on_disk) {
                                exp_bucket = BoundaryTree::HostStateBucket::kClean;
                            } else if (is_tail) {
                                exp_bucket = BoundaryTree::HostStateBucket::kTail;
                            }
                            const CacheBlockLocation& first_loc = counts.host_state_first->second;
                            exp_regular_buckets[static_cast<std::size_t>(exp_bucket)].emplace(
                                node, BoundaryTree::HostStateKey{.state_epoch = counts.host_state_epoch,
                                                                 .boundary_tokens = node->boundary_tokens,
                                                                 .first_lcm_block_id = first_loc.lcm_block_id,
                                                                 .first_slot_index = first_loc.slot_index,
                                                                 .slru_tier = counts.host_state_slru_tier});
                        }
                    } else if (node->IsHostStateSuspended()) {
                        mismatches.push_back("Host State node without members is suspended on " +
                                             node->hash.ToString());
                    }
                    if (node->StateEntries(BoundaryTree::kDevice) > 0 && node->LatestStateAccessEpoch() > 0) {
                        exp_dev_ckpts_by_epoch[node->LatestStateAccessEpoch()].insert(node);
                    }
                } else if (!node->HostStateMembers().empty()) {
                    mismatches.push_back("HostStateMembers populated while Host State ranking is disabled on " +
                                         node->hash.ToString());
                }
                for (const BoundaryTree::Node* child = node->first_child; child != nullptr;
                     child = child->next_sibling) {
                    walk.push_back(child);
                }
            }
            std::unordered_set<const BoundaryTree::Node*> actual_ckptless;
            const BoundaryTree::Node* prev = nullptr;
            for (const BoundaryTree::Node* cur = tree.FirstCheckpointlessHostLeaf(); cur != nullptr;
                 cur = cur->next_checkpointless_host_leaf) {
                if (cur->prev_checkpointless_host_leaf != prev) {
                    mismatches.push_back("broken prev_checkpointless_host_leaf on " + cur->hash.ToString());
                    break;
                }
                if (!actual_ckptless.insert(cur).second || actual_ckptless.size() > tree.Size()) {
                    mismatches.push_back("cycle in checkpointless_host_leaf list");
                    break;
                }
                prev = cur;
            }
            if (actual_ckptless != exp_ckptless_leaves) {
                mismatches.push_back("checkpointless_host_leaf list disagrees with brute-force set");
            }
            if (tree.RanksHostStateSegments()) {
                std::unordered_set<const BoundaryTree::Node*> actual_dead;
                for (const BoundaryTree::Node* cur = tree.FirstDeadHostState(); cur != nullptr;
                     cur = cur->NextDeadHostState()) {
                    if (!actual_dead.insert(cur).second || actual_dead.size() > tree.Size()) {
                        mismatches.push_back("cycle in dead_host_state list");
                        break;
                    }
                }
                if (actual_dead != exp_dead_host_states) {
                    mismatches.push_back("dead_host_state list disagrees with brute-force set");
                }
                std::unordered_set<const BoundaryTree::Node*> actual_hd;
                for (const BoundaryTree::Node* cur = tree.FirstHostDeviceCheckpoint(); cur != nullptr;
                     cur = cur->NextHostDeviceCheckpoint()) {
                    if (!actual_hd.insert(cur).second || actual_hd.size() > tree.Size()) {
                        mismatches.push_back("cycle in host_device_ckpt list");
                        break;
                    }
                }
                if (actual_hd != exp_host_dev_ckpts) {
                    mismatches.push_back("host_device_ckpt list disagrees with brute-force set");
                }
                std::unordered_set<std::uint64_t> exp_active_epochs;
                for (const auto& [ep, tails] : exp_host_tails_by_epoch) {
                    std::unordered_set<const BoundaryTree::Node*> actual_tails;
                    for (const BoundaryTree::Node* cur = tree.FirstHostTailAtStateEpoch(ep); cur != nullptr;
                         cur = cur->NextHostTailInEpoch()) {
                        actual_tails.insert(cur);
                    }
                    if (actual_tails != tails) {
                        mismatches.push_back("host_tails_by_epoch mismatch at epoch " + std::to_string(ep));
                    }
                    if (exp_dev_ckpts_by_epoch.contains(ep)) {
                        exp_active_epochs.insert(ep);
                    }
                }
                if (tree.ActiveSupersededTailEpochs() != exp_active_epochs) {
                    mismatches.push_back("active_superseded_epochs disagrees with brute-force set");
                }
                if (!exp_host_tails_by_epoch.empty()) {
                    for (const auto& [ep, devs] : exp_dev_ckpts_by_epoch) {
                        const auto actual_span = tree.DeviceCheckpointsAtStateEpoch(ep);
                        std::unordered_set<const BoundaryTree::Node*> actual_devs(actual_span.begin(),
                                                                                  actual_span.end());
                        if (actual_devs.size() != actual_span.size() || actual_devs != devs) {
                            mismatches.push_back("device_ckpts_by_epoch mismatch at epoch " + std::to_string(ep));
                        }
                    }
                }
                for (std::size_t b = 0; b < BoundaryTree::kNumHostStateBuckets; ++b) {
                    const auto bucket = static_cast<BoundaryTree::HostStateBucket>(b);
                    const auto& expected_regular = exp_regular_buckets[b];
                    std::unordered_set<const BoundaryTree::Node*> seen_regular;
                    for (const auto& [key, node] : tree.RankedHostStateBucket(bucket)) {
                        const auto it = expected_regular.find(node);
                        if (it == expected_regular.end() || key != it->second || !seen_regular.insert(node).second) {
                            mismatches.push_back("regular Host State bucket mismatch on " + node->hash.ToString() +
                                                 " in bucket " + std::to_string(b));
                            break;
                        }
                    }
                    if (seen_regular.size() != expected_regular.size()) {
                        mismatches.push_back("regular Host State bucket entry count mismatch in bucket " +
                                             std::to_string(b));
                    }
                    if (!tree.TracksAgedHostState()) {
                        if (!tree.RankedAgedHostStateBucket(bucket).empty()) {
                            mismatches.push_back("aged_buckets populated while checkpoint retention is disabled");
                        }
                        continue;
                    }
                    std::unordered_map<const BoundaryTree::Node*, std::pair<std::int32_t, BoundaryTree::HostStateKey>>
                        expected_aged;
                    for (const auto& [node, exp_key] : expected_regular) {
                        const std::int32_t dist =
                            coordinator.store_.Checkpoints().AgedDistance(node->hash, CacheTier::kHost);
                        if (dist > 0) {
                            expected_aged.emplace(node, std::pair{dist, exp_key});
                        }
                    }
                    std::unordered_set<const BoundaryTree::Node*> seen_aged;
                    for (const auto& [akey, node] : tree.RankedAgedHostStateBucket(bucket)) {
                        const auto it = expected_aged.find(node);
                        if (it == expected_aged.end() || akey.slru_tier != it->second.second.slru_tier ||
                            -akey.neg_aged_distance != it->second.first ||
                            akey.state_epoch != it->second.second.state_epoch ||
                            akey.boundary_tokens != it->second.second.boundary_tokens ||
                            akey.first_lcm_block_id != it->second.second.first_lcm_block_id ||
                            akey.first_slot_index != it->second.second.first_slot_index ||
                            !seen_aged.insert(node).second) {
                            mismatches.push_back("aged_buckets mismatch on " + node->hash.ToString());
                            break;
                        }
                    }
                    if (seen_aged.size() != expected_aged.size()) {
                        mismatches.push_back("aged_buckets missing entries in bucket " + std::to_string(b));
                    }
                }
            } else if (tree.GdsEnabled()) {
                for (std::size_t b = 0; b < BoundaryTree::kNumHostStateBuckets; ++b) {
                    const auto bucket = static_cast<BoundaryTree::HostStateBucket>(b);
                    if (!tree.RankedHostStateBucket(bucket).empty() ||
                        !tree.RankedAgedHostStateBucket(bucket).empty()) {
                        mismatches.push_back("Host State ranking bucket non-empty while GDS is enabled");
                    }
                }
            }
        }
        if (!tree.GdsEnabled()) {
            if (tree.FirstDiskOrphan() != nullptr) {
                mismatches.push_back("non-null FirstDiskOrphan while GDS is disabled");
            }
            std::vector<const BoundaryTree::Node*> stack;
            for (const BoundaryTree::Node* root = tree.FirstRoot(); root != nullptr; root = root->next_sibling) {
                stack.push_back(root);
            }
            while (!stack.empty()) {
                const BoundaryTree::Node* node = stack.back();
                stack.pop_back();
                if (node->ChildrenWithAnyCkpt() != 0 || node->ChildrenWithLowerCkpt() != 0 ||
                    node->ChildrenWithHostCkpt() != 0 || node->ChildrenWithDevCkpt() != 0 ||
                    node->prev_disk_orphan != nullptr || node->next_disk_orphan != nullptr) {
                    mismatches.push_back("non-zero GDS field on " + node->hash.ToString() + " while GDS is disabled");
                }
                for (const BoundaryTree::Node* child = node->first_child; child != nullptr;
                     child = child->next_sibling) {
                    stack.push_back(child);
                }
            }
        } else {
            // Post-order brute-force verification of all four OR reachability trackers and the Disk orphan list.
            std::vector<std::pair<const BoundaryTree::Node*, bool>> stack;
            for (const BoundaryTree::Node* root = tree.FirstRoot(); root != nullptr; root = root->next_sibling) {
                stack.emplace_back(root, false);
            }
            std::unordered_map<const BoundaryTree::Node*, bool> exp_any;
            std::unordered_map<const BoundaryTree::Node*, bool> exp_lower;
            std::unordered_map<const BoundaryTree::Node*, bool> exp_host;
            std::unordered_map<const BoundaryTree::Node*, bool> exp_dev;
            std::unordered_set<const BoundaryTree::Node*> exp_orphans;
            while (!stack.empty()) {
                const auto [node, visited] = stack.back();
                stack.pop_back();
                if (!visited) {
                    stack.emplace_back(node, true);
                    for (const BoundaryTree::Node* child = node->first_child; child != nullptr;
                         child = child->next_sibling) {
                        stack.emplace_back(child, false);
                    }
                    continue;
                }
                std::int32_t ch_any = 0;
                std::int32_t ch_lower = 0;
                std::int32_t ch_host = 0;
                std::int32_t ch_dev = 0;
                for (const BoundaryTree::Node* child = node->first_child; child != nullptr;
                     child = child->next_sibling) {
                    if (exp_any.at(child)) ++ch_any;
                    if (exp_lower.at(child)) ++ch_lower;
                    if (exp_host.at(child)) ++ch_host;
                    if (exp_dev.at(child)) ++ch_dev;
                }
                const bool has_any = node->HasAnyCheckpoint() || ch_any > 0;
                const bool has_lower = node->HasLowerCheckpoint() || ch_lower > 0;
                const bool has_host = node->HasHostCheckpoint() || ch_host > 0;
                const bool has_dev = (node->OnDevice() && has_any) || ch_dev > 0;
                exp_any.emplace(node, has_any);
                exp_lower.emplace(node, has_lower);
                exp_host.emplace(node, has_host);
                exp_dev.emplace(node, has_dev);
                if (node->OnDisk() && !has_any) {
                    exp_orphans.insert(node);
                } else if (node->prev_disk_orphan != nullptr || node->next_disk_orphan != nullptr) {
                    mismatches.push_back("non-orphan retains disk_orphan pointers on " + node->hash.ToString());
                }
                if (node->ChildrenWithAnyCkpt() != ch_any || node->HasAnyCkptInSubtree() != has_any) {
                    mismatches.push_back("any-tier OR reachability mismatch on " + node->hash.ToString());
                }
                if (node->ChildrenWithLowerCkpt() != ch_lower || node->HasLowerCkptInSubtree() != has_lower) {
                    mismatches.push_back("lower-tier OR reachability mismatch on " + node->hash.ToString());
                }
                if (node->ChildrenWithHostCkpt() != ch_host || node->HasHostCkptInSubtree() != has_host) {
                    mismatches.push_back("host OR reachability mismatch on " + node->hash.ToString());
                }
                if (node->ChildrenWithDevCkpt() != ch_dev || node->HasDevCkptInSubtree() != has_dev) {
                    mismatches.push_back("device OR reachability mismatch on " + node->hash.ToString());
                }
            }
            std::unordered_set<const BoundaryTree::Node*> seen_orphans;
            const BoundaryTree::Node* prev = nullptr;
            for (const BoundaryTree::Node* cur = tree.FirstDiskOrphan(); cur != nullptr; cur = cur->next_disk_orphan) {
                if (cur->prev_disk_orphan != prev) {
                    mismatches.push_back("broken prev_disk_orphan link on " + cur->hash.ToString());
                    break;
                }
                if (!seen_orphans.insert(cur).second || seen_orphans.size() > tree.Size()) {
                    mismatches.push_back("cycle in disk_orphan list");
                    break;
                }
                prev = cur;
            }
            if (seen_orphans != exp_orphans) {
                mismatches.push_back("disk_orphan list disagrees with brute-force set");
            }
        }
        return mismatches;
    }

    static bool HasRecoveryMetadataHolds(const CacheCoordinator& coordinator) {
        const BoundaryTree& tree = coordinator.store_.Boundaries();
        std::vector<const BoundaryTree::Node*> pending;
        for (const BoundaryTree::Node* root = tree.FirstRoot(); root != nullptr; root = root->next_sibling) {
            pending.push_back(root);
        }
        while (!pending.empty()) {
            const BoundaryTree::Node* node = pending.back();
            pending.pop_back();
            if (node->publications_ > 0) {
                return true;
            }
            for (const BoundaryTree::Node* child = node->first_child; child != nullptr; child = child->next_sibling) {
                pending.push_back(child);
            }
        }
        return std::ranges::any_of(coordinator.Checkpoints().nodes_,
                                   [](const auto& entry) { return entry.second.metadata_holds > 0; });
    }
};

inline auto MatchPrefixForTest(CacheCoordinator& coordinator, std::span<const std::string> content_hashes) {
    return CacheCoordinatorTestAccess::MatchPrefix(coordinator, content_hashes);
}

inline void CacheFullBlocksForTest(CacheCoordinator& coordinator, std::span<BlockTable> tables,
                                   std::span<const std::string> content_hashes, std::int32_t first_prefix_page = 0) {
    coordinator.CacheFullBlocks(tables, content_hashes, CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                first_prefix_page, CacheBoundaryKind::kChunk);
}

// Publishes the newly hashed pages [first_new_prefix_page, prefix_hashes.size())
// at a page-aligned point; publish_state marks it a natural checkpoint of the
// State groups (their slot 1 is registered under the last page's hash).
inline void CacheCompletedBlocksForTest(CacheCoordinator& coordinator, std::span<BlockTable> tables,
                                        std::span<const std::string> prefix_hashes, std::uint64_t access_epoch,
                                        std::int32_t first_new_prefix_page, std::int32_t num_computed_tokens,
                                        CacheBoundaryKind boundary_kind, bool stream_completed_to_host,
                                        bool publish_state) {
    _assert(tables.size() == static_cast<std::size_t>(coordinator.NumGroups()), "tables/groups size mismatch");
    _assert(first_new_prefix_page >= 0 && static_cast<std::size_t>(first_new_prefix_page) < prefix_hashes.size(),
            "completed page range must be non-empty");
    const RequestProgress progress{
        .completed_pages =
            CompletedPages{
                .prefix_hashes = prefix_hashes,
                .first_new_prefix_page = first_new_prefix_page,
                .publish_state = publish_state,
                .boundary_kind = boundary_kind,
                .stream_completed_to_host = stream_completed_to_host,
            },
        .num_computed_tokens = num_computed_tokens,
    };
    coordinator.CacheCompletedBlocks(tables, progress, access_epoch);
}

// Admits every History group with the same demand prototype as a new request;
// a State group takes `state_step` (kRotate: a prefill step, the shape of a
// first admission).
// An admission that spends `copy_in_blocks`, the copy-in blocks the request
// holds for the point its progress publishes (OwnerTail::kCopiedIn), and
// reserves those of `copy_in_point` for the slots whose blocks it allocates
// (AdmissionResult::copy_in_blocks).
inline AdmissionOutcome AdmitOutcomeForTest(CacheCoordinator& coordinator, std::vector<BlockTable>& tables,
                                            PrefixProbe&& prefix, GroupDemand prototype,
                                            const RequestProgress& progress, StateStep state_step,
                                            std::span<std::vector<CacheBlockRef>> copy_in_blocks,
                                            std::optional<CopyInPoint> copy_in_point) {
    std::vector<GroupDemand> demands;
    demands.reserve(tables.size());
    for (std::size_t i = 0; i < tables.size(); ++i) {
        GroupDemand demand = prototype;
        demand.table = &tables[i];
        if (coordinator.GroupIsState(i)) {
            demand.extent = state_step;
            demand.reserve_tokens = 0;
        }
        demands.push_back(demand);
    }
    return coordinator.Admit(std::move(prefix), demands, progress, copy_in_blocks, copy_in_point,
                             /*request_access_epoch=*/std::nullopt, /*session_id=*/{}, /*cache_group_id=*/{});
}

inline AdmissionOutcome AdmitOutcomeForTest(CacheCoordinator& coordinator, std::vector<BlockTable>& tables,
                                            std::int32_t num_tokens) {
    return AdmitOutcomeForTest(coordinator, tables, coordinator.Prober().ProbePrefix({}),
                               GroupDemand{.extent = DenseGrowth{num_tokens}}, RequestProgress{},
                               StateStep{StateStep::Kind::kRotate}, /*copy_in_blocks=*/{},
                               /*copy_in_point=*/std::nullopt);
}

inline std::optional<AdmissionResult> AdmitForTest(CacheCoordinator& coordinator, std::vector<BlockTable>& tables,
                                                   PrefixProbe&& prefix, GroupDemand prototype,
                                                   const RequestProgress& progress, StateStep state_step,
                                                   std::span<std::vector<CacheBlockRef>> copy_in_blocks,
                                                   std::optional<CopyInPoint> copy_in_point) {
    AdmissionOutcome outcome = AdmitOutcomeForTest(coordinator, tables, std::move(prefix), prototype, progress,
                                                   state_step, copy_in_blocks, copy_in_point);
    if (auto* result = std::get_if<AdmissionResult>(&outcome)) {
        return std::move(*result);
    }
    return std::nullopt;
}

inline std::optional<AdmissionResult> AdmitForTest(CacheCoordinator& coordinator, std::vector<BlockTable>& tables,
                                                   PrefixProbe&& prefix, GroupDemand prototype,
                                                   const RequestProgress& progress,
                                                   StateStep state_step = StateStep{StateStep::Kind::kRotate}) {
    return AdmitForTest(coordinator, tables, std::move(prefix), prototype, progress, state_step,
                        /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt);
}

// The overloads without progress admit a request that has computed nothing
// yet: nothing to publish, nothing for retention to reclaim.
inline std::optional<AdmissionResult> AdmitForTest(CacheCoordinator& coordinator, std::vector<BlockTable>& tables,
                                                   PrefixProbe&& prefix, GroupDemand prototype) {
    return AdmitForTest(coordinator, tables, std::move(prefix), prototype, RequestProgress{});
}

inline std::optional<AdmissionResult> AdmitForTest(CacheCoordinator& coordinator, std::vector<BlockTable>& tables,
                                                   GroupDemand prototype, const RequestProgress& progress) {
    return AdmitForTest(coordinator, tables, coordinator.Prober().ProbePrefix({}), prototype, progress);
}

inline std::optional<AdmissionResult> AdmitForTest(CacheCoordinator& coordinator, std::vector<BlockTable>& tables,
                                                   GroupDemand prototype) {
    return AdmitForTest(coordinator, tables, prototype, RequestProgress{});
}

inline std::optional<AdmissionResult> AdmitForTest(CacheCoordinator& coordinator, std::vector<BlockTable>& tables,
                                                   std::int32_t num_tokens) {
    return AdmitForTest(coordinator, tables, GroupDemand{.extent = DenseGrowth{num_tokens}});
}

struct KvEventPrefixViewTestAccess {
    using ApplyStats = KvEventPrefixView::ApplyStats;
    static KvEventBatch ApplyMutationsWithStats(KvEventPrefixView& view, std::span<const KvEventMutation> mutations,
                                                ApplyStats& stats) {
        stats = {};
        return view.applyMutationsImpl<true>(mutations, &stats);
    }
};

struct TierTransferManagerTestAccess {
    static void SetNextOperation(TierTransferManager& manager, std::uint64_t value) { manager.next_op_id_ = value; }
    static std::size_t LastPendingStoreBoundaryVisits(const TierTransferManager& manager) {
        return manager.last_pending_store_boundary_visits_;
    }
    static std::size_t LastPendingStorePinAcquisitions(const TierTransferManager& manager) {
        return manager.last_pending_store_pin_acquisitions_;
    }
};

}  // namespace tokenspeed
