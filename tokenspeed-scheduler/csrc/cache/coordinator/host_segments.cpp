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
#include <cstddef>
#include <cstdint>
#include <memory>
#include <memory_resource>
#include <numeric>
#include <optional>
#include <queue>
#include <span>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "cache/coordinator/clean_host_copies.h"
#include "cache/coordinator/flat_hash_map.h"
#include "cache/coordinator/host_cache.h"
#include "cache/coordinator/shadow_occupancy.h"
#include "cache/core/block_placement_demand.h"
#include "utils.h"

#include "cache/coordinator/gds_tiered.h"

namespace tokenspeed {

namespace {

bool HostCopyOlder(const HostCopyVictim& a, const HostCopyVictim& b) {
    return std::tuple{a.epoch, a.members.front().first, a.members.front().second.lcm_block_id,
                      a.members.front().second.slot_index} < std::tuple{b.epoch, b.members.front().first,
                                                                        b.members.front().second.lcm_block_id,
                                                                        b.members.front().second.slot_index};
}

class HostKvDuplicateCursor {
public:
    explicit HostKvDuplicateCursor(const CacheStore& store) : store_{store} {
        if (!store_.Boundaries().HasHostKvDuplicateCandidate()) {
            done_ = true;
            return;
        }
        for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
            if (store_.Groups()[i].Matcher().IsPrefixClosed()) {
                closed_groups_.push_back(i);
            }
            if (const std::int32_t sink_blocks = store_.Groups()[i].Allocator().KeptHeadBlocks(); sink_blocks > 0) {
                sink_span_tokens_ = std::max(sink_span_tokens_, static_cast<std::int64_t>(sink_blocks) *
                                                                    store_.Geometry()[i].BlockGranularity());
            }
            if (!store_.GroupIsReplayable(static_cast<std::int32_t>(i)) && !store_.GroupIsState(i) &&
                !store_.Groups()[i].Matcher().IsPrefixClosed()) {
                lookback_tokens_ = std::max(
                    lookback_tokens_, static_cast<std::int64_t>(store_.Groups()[i].Matcher().BoundaryLookbackBlocks()) *
                                          store_.Geometry()[i].BlockGranularity());
            }
        }
        cursors_.resize(closed_groups_.size());
        unpinned_.resize(closed_groups_.size());
        next_unpinned_.assign(closed_groups_.size(), 0);
        next_.resize(closed_groups_.size());
        startPhase(/*pinned=*/true);
    }

    std::optional<HostKvDuplicateCandidate> Next() {
        while (!done_) {
            if (batch_index_ < batch_.size()) {
                return batch_[batch_index_++];
            }
            batch_.clear();
            batch_index_ = 0;
            std::optional<std::uint64_t> epoch;
            for (const auto& entry : next_) {
                if (entry) {
                    epoch = std::max(epoch.value_or(0), entry->epoch);
                }
            }
            if (!epoch) {
                if (pinned_phase_) {
                    startPhase(/*pinned=*/false);
                    continue;
                }
                done_ = true;
                return std::nullopt;
            }
            for (std::size_t i = 0; i < closed_groups_.size(); ++i) {
                while (next_[i] && next_[i]->epoch == *epoch) {
                    const Duplicate& duplicate = *next_[i];
                    const bool boundary_key =
                        duplicate.key->namespace_id == kDefaultCacheNamespaceId && duplicate.key->page_offset >= 0 &&
                        duplicate.key->page_offset <
                            store_.BlocksPerBoundary(static_cast<std::int32_t>(closed_groups_[i]));
                    const BoundaryTree::Node* node =
                        boundary_key ? store_.Boundaries().Find(duplicate.key->content_hash) : nullptr;
                    if (node != nullptr && eligible(*node)) {
                        batch_.push_back(HostKvDuplicateCandidate{
                            .group_id = store_.Groups()[closed_groups_[i]].Id(),
                            .location = duplicate.host_location,
                            .boundary_tokens = node->boundary_tokens,
                            .device_in_use = pinned_phase_,
                        });
                    }
                    next_[i] = nextEntry(i, pinned_phase_);
                }
            }
            std::ranges::sort(batch_, [](const HostKvDuplicateCandidate& lhs, const HostKvDuplicateCandidate& rhs) {
                return std::tuple{lhs.boundary_tokens, lhs.group_id, lhs.location.lcm_block_id,
                                  lhs.location.slot_index} < std::tuple{rhs.boundary_tokens, rhs.group_id,
                                                                        rhs.location.lcm_block_id,
                                                                        rhs.location.slot_index};
            });
        }
        return std::nullopt;
    }

private:
    std::int32_t deviceWindowSplit(const BoundaryTree::Node& boundary) {
        if (const auto* found = device_window_splits_.Find(&boundary)) {
            return *found;
        }
        // Match the Host-suffix split: only a missing Device window block
        // below the full-page frontier forces closed KV onto the Host.
        // Several duplicate pages can depend on the same checkpoint window.
        std::int32_t split = boundary.boundary_tokens - boundary.tail_tokens;
        const BoundaryTree::Node* page = boundary.tail_tokens > 0 ? boundary.parent : &boundary;
        const std::int64_t first_window_token = std::max<std::int64_t>(0, boundary.boundary_tokens - lookback_tokens_);
        while (page != nullptr && page->boundary_tokens > first_window_token) {
            const std::int32_t page_start = page->boundary_tokens - store_.PrefixGranularity();
            store_.ForEachBoundaryKey(
                CacheKey{.content_hash = page->hash}, /*tail_tokens=*/0, [&](std::size_t i, const CacheKey& key) {
                    if (store_.GroupIsState(i) || store_.Groups()[i].Matcher().IsPrefixClosed()) {
                        return;
                    }
                    const std::int32_t block = page_start / store_.Geometry()[i].BlockGranularity() + key.page_offset;
                    const CacheStore::BlockRange window =
                        store_.SlidingWindowBlocks(static_cast<std::int32_t>(i), boundary.boundary_tokens);
                    if (block >= window.first && block < window.past_end &&
                        !store_.Groups()[i].Index().Contains(store_.DevicePool(), key)) {
                        split = std::min(split, page_start);
                    }
                });
            page = page->parent;
        }
        device_window_splits_.TryEmplace(&boundary, split);
        return split;
    }

    // Whether the Device holds every sink block keyed under this page. A
    // missing one lowers the Host-suffix split of every boundary above the
    // page to it, so the Host KV from there on is no duplicate.
    bool deviceHoldsSinkBlocks(const BoundaryTree::Node& page) const {
        const std::int32_t page_start = page.boundary_tokens - store_.PrefixGranularity();
        bool held = true;
        store_.ForEachBoundaryKey(
            CacheKey{.content_hash = page.hash}, /*tail_tokens=*/0, [&](std::size_t i, const CacheKey& key) {
                const std::int32_t sink_blocks = store_.Groups()[i].Allocator().KeptHeadBlocks();
                if (sink_blocks == 0) {
                    return;
                }
                const std::int32_t block = page_start / store_.Geometry()[i].BlockGranularity() + key.page_offset;
                held = held && (block >= sink_blocks || store_.Groups()[i].Index().Contains(store_.DevicePool(), key));
            });
        return held;
    }

    // Only a complete Device prefix with no store on its way to the Host at or
    // above it can replace a Host copy: every page from the root down is whole
    // on the Device, sink blocks included, and continues its parent. Candidate
    // chains share ancestors, so each answer is kept for the rest of this
    // scan, while entries, stores and links cannot change.
    bool devicePrefixBacks(const BoundaryTree::Node& node) {
        ancestors_.clear();
        const BoundaryTree::Node* ancestor = &node;
        bool backed = true;
        while (ancestor != nullptr) {
            if (const auto* known = device_prefix_backed_.Find(ancestor)) {
                backed = *known != 0;
                break;
            }
            ancestors_.push_back(ancestor);
            if (ancestor->PendingHostStores() > 0 || !store_.Boundaries().DeviceKvPageExtendsPrefix(*ancestor) ||
                (ancestor->tail_tokens == 0 &&
                 ancestor->boundary_tokens - store_.PrefixGranularity() < sink_span_tokens_ &&
                 !deviceHoldsSinkBlocks(*ancestor))) {
                backed = false;
                break;
            }
            ancestor = ancestor->parent;
        }
        for (const BoundaryTree::Node* visited : ancestors_) {
            device_prefix_backed_.TryEmplace(visited, backed ? 1 : 0);
        }
        return backed;
    }

    bool eligible(const BoundaryTree::Node& node) {
        if (!node.HasHostKvDuplicate()) {
            return false;
        }
        const auto [entry, inserted] = eligible_nodes_.TryEmplace(&node, 0);
        if (!inserted) {
            return *entry != 0;
        }
        if (!devicePrefixBacks(node)) {
            return false;
        }
        // A checkpoint can need this page only within its lookback distance.
        // Inspect that bounded subtree, including pinned and pending states,
        // rather than scanning every checkpoint in the cache for every plan.
        if (lookback_tokens_ > 0) {
            const std::int64_t past_end = node.boundary_tokens + lookback_tokens_;
            pending_.clear();
            pending_.push_back(&node);
            while (!pending_.empty()) {
                const BoundaryTree::Node& boundary = *pending_.back();
                pending_.pop_back();
                if (boundary.PendingHostStores() > 0 ||
                    ((store_.NumStateGroups() == 0 || boundary.HasCheckpoint(BoundaryTree::kDevice) ||
                      boundary.HasCheckpoint(BoundaryTree::kHost)) &&
                     deviceWindowSplit(boundary) < node.boundary_tokens)) {
                    return false;
                }
                for (const BoundaryTree::Node* child = boundary.first_child; child != nullptr;
                     child = child->next_sibling) {
                    if (child->boundary_tokens < past_end) {
                        pending_.push_back(child);
                    }
                }
            }
        }
        *entry = 1;
        return true;
    }

    // The second pass borrows the key within this plan. Keeping the two
    // complete snapshots would also keep both session owners alive.
    struct Duplicate {
        const CacheKey* key{nullptr};
        std::uint64_t epoch{0};
        CacheBlockLocation host_location;
    };

    std::optional<Duplicate> nextEntry(std::size_t i, bool pinned) {
        if (pinned) {
            while (const auto entry = store_.Groups()[closed_groups_[i]].Index().NextCommonRecentEntry(
                       store_.DevicePool(), cursors_[i])) {
                if (entry->peer.pinned) continue;
                const Duplicate copy{entry->key, entry->source.metadata.eviction.last_access_epoch,
                                     entry->peer.location};
                if (entry->source.pinned) return copy;
                unpinned_[i].push_back(copy);
            }
            return std::nullopt;
        }
        // The first pass exhausted the index before reaching this class.
        // The deferred copies remain in Device access order.
        if (next_unpinned_[i] < unpinned_[i].size()) {
            return unpinned_[i][next_unpinned_[i]++];
        }
        return std::nullopt;
    }

    void startPhase(bool pinned) {
        pinned_phase_ = pinned;
        for (std::size_t i = 0; i < closed_groups_.size(); ++i) {
            next_[i] = nextEntry(i, pinned);
        }
    }

    const CacheStore& store_;
    std::pmr::monotonic_buffer_resource scratch_;
    std::int64_t lookback_tokens_{0};
    std::int64_t sink_span_tokens_{0};
    std::vector<std::size_t> closed_groups_;
    std::vector<const BoundaryTree::Node*> ancestors_;
    std::vector<const BoundaryTree::Node*> pending_;
    FlatHashMap<const BoundaryTree::Node*, std::int32_t> device_window_splits_{&scratch_};
    FlatHashMap<const BoundaryTree::Node*, std::uint8_t> device_prefix_backed_{&scratch_};
    FlatHashMap<const BoundaryTree::Node*, std::uint8_t> eligible_nodes_{&scratch_};
    std::vector<PrefixCacheIndex::CommonCursor> cursors_;
    std::vector<std::vector<Duplicate>> unpinned_;
    std::vector<std::size_t> next_unpinned_;
    std::vector<std::optional<Duplicate>> next_;
    std::vector<HostKvDuplicateCandidate> batch_;
    std::size_t batch_index_{0};
    bool pinned_phase_{true};
    bool done_{false};
};

}  // namespace

void VisitHostKvDuplicateCandidates(const CacheStore& store,
                                    const std::function<bool(const HostKvDuplicateCandidate&)>& visit) {
    if (!store.Boundaries().HasHostKvDuplicateCandidate()) {
        return;
    }
    HostKvDuplicateCursor cursor{store};
    while (const auto candidate = cursor.Next()) {
        if (!visit(*candidate)) {
            return;
        }
    }
}

struct HostCopyCursor::State {
    enum class Stage : std::uint8_t { kDead, kDeviceState, kHostKvDuplicate, kDiskClean, kDone };

    State(const CacheStore& store, bool disk_clean_only)
        : store_{store},
          host_pool_{store.HostPool()},
          disk_pool_{store.DiskPool()},
          stage_{disk_clean_only ? Stage::kDiskClean : Stage::kDead} {
        if (!disk_pool_ || !host_pool_) {
            stage_ = Stage::kDone;
        }
    }

    std::optional<HostCopyVictim> Next() {
        while (true) {
            if (buffered_index_ < buffered_.size()) {
                return std::move(buffered_[buffered_index_++]);
            }
            buffered_.clear();
            buffered_index_ = 0;

            switch (stage_) {
                case Stage::kDead:
                    loadDeadStage();
                    stage_ = Stage::kDeviceState;
                    continue;
                case Stage::kDeviceState:
                    loadDeviceStateStage();
                    stage_ = Stage::kHostKvDuplicate;
                    continue;
                case Stage::kHostKvDuplicate: {
                    if (!kv_dup_initialized_) {
                        kv_dup_initialized_ = true;
                        if (store_.Boundaries().HasHostKvDuplicateCandidate()) {
                            kv_dup_cursor_ = std::make_unique<HostKvDuplicateCursor>(store_);
                        }
                    }
                    while (kv_dup_cursor_) {
                        const auto candidate = kv_dup_cursor_->Next();
                        if (!candidate) {
                            kv_dup_cursor_.reset();
                            break;
                        }
                        if (seen_.insert(candidate->location)) {
                            return HostCopyVictim{0, {{candidate->group_id, candidate->location}}};
                        }
                    }
                    stage_ = Stage::kDiskClean;
                    continue;
                }
                case Stage::kDiskClean:
                    if (!loadNextDiskCleanEpoch()) {
                        stage_ = Stage::kDone;
                        return std::nullopt;
                    }
                    continue;
                case Stage::kDone:
                    return std::nullopt;
            }
        }
    }

private:
    void loadDeadStage() {
        // O(1) skip when no node in BoundaryTree is locally dead or a gap.
        if (!store_.Boundaries().HasDeadOrGapNodes()) {
            return;
        }
        struct Boundary {
            const BoundaryTree::Node* node;
            bool gap;
        };
        std::vector<Boundary> pending;
        for (auto* root = store_.Boundaries().FirstRoot(); root != nullptr; root = root->next_sibling) {
            pending.push_back({root, false});
        }
        FlatHashSet<const BoundaryTree::Node*> dead{&scratch_};
        while (!pending.empty()) {
            const auto [node, ancestor_gap] = pending.back();
            pending.pop_back();
            const bool gap =
                ancestor_gap || (node->PendingHostStores() == 0 &&
                                 ((store_.HasPrefixClosedGroups() && !node->HasClosedEntries()) ||
                                  (node->tail_tokens > 0 && !store_.Boundaries().Tails().Contains(node->hash))));
            if (node->PendingHostStores() == 0 &&
                (gap || (store_.NumStateGroups() > 0 && !node->HasCheckpointBoundaryInSubtree()))) {
                dead.insert(node);
            }
            for (auto* child = node->first_child; child != nullptr; child = child->next_sibling) {
                pending.push_back({child, gap});
            }
        }
        if (dead.empty()) {
            return;
        }
        for (const auto& group : store_.Groups()) {
            const bool is_state = store_.GroupIsState(group.Id());
            group.Index().ForEachEntryWithBoundary(
                *host_pool_, [&](const CacheKey& key, const auto& entry, const BoundaryTree::Node* node) {
                    if (entry.pinned || seen_.contains(entry.location) || key.namespace_id != kDefaultCacheNamespaceId)
                        return;
                    const BoundaryTree::Node* resolved =
                        node != nullptr ? node : store_.Boundaries().Find(key.content_hash);
                    if (resolved == nullptr || !dead.contains(resolved)) return;
                    HostCopyVictim copy{entry.metadata.eviction.last_access_epoch, {{group.Id(), entry.location}}};
                    if (is_state) {
                        store_.ForEachBoundaryKey(key, 0, [&](std::size_t g, const CacheKey& sibling) {
                            if (g == group.Id() || !store_.GroupIsState(g)) return;
                            const auto other = store_.Groups()[g].Index().Inspect(*host_pool_, sibling);
                            if (!other || other->pinned) return;
                            copy.members.emplace_back(static_cast<std::uint32_t>(g), other->location);
                            copy.epoch = std::max(copy.epoch, other->metadata.eviction.last_access_epoch);
                        });
                    }
                    for (const auto& [g, location] : copy.members) seen_.insert(location);
                    buffered_.push_back(std::move(copy));
                });
        }
        std::ranges::sort(buffered_, HostCopyOlder);
    }

    void loadDeviceStateStage() {
        if (store_.NumStateGroups() == 0) {
            return;
        }
        for (const auto& group : store_.Groups()) {
            if (!store_.GroupIsState(group.Id())) continue;
            const std::int32_t dev_entries = group.Index().NumEntries(store_.DevicePool());
            const std::int32_t host_entries = group.Index().NumEntries(*host_pool_);
            if (dev_entries == 0 || host_entries == 0) continue;

            const auto try_collect = [&](const CacheKey& key, const PrefixCacheIndex::CachedBlockSnapshot& host_entry) {
                if (host_entry.pinned || seen_.contains(host_entry.location) ||
                    key.namespace_id != kDefaultCacheNamespaceId) {
                    return;
                }
                HostCopyVictim copy{host_entry.metadata.eviction.last_access_epoch,
                                    {{group.Id(), host_entry.location}}};
                bool covered = true;
                // Removing a State takes its unpinned siblings too. Every
                // sibling must be on Device before this is a duplicate loss.
                store_.ForEachBoundaryKey(key, 0, [&](std::size_t g, const CacheKey& sibling) {
                    if (!covered || g == group.Id() || !store_.GroupIsState(g)) return;
                    const auto other = store_.Groups()[g].Index().Inspect(*host_pool_, sibling);
                    if (!other || other->pinned) return;
                    if (!store_.Groups()[g].Index().Contains(store_.DevicePool(), sibling)) {
                        covered = false;
                        return;
                    }
                    copy.members.emplace_back(static_cast<std::uint32_t>(g), other->location);
                    copy.epoch = std::max(copy.epoch, other->metadata.eviction.last_access_epoch);
                });
                if (!covered) return;
                for (const auto& [g, location] : copy.members) seen_.insert(location);
                buffered_.push_back(std::move(copy));
            };

            if (dev_entries < host_entries) {
                group.Index().ForEachEntryWithBoundary(
                    store_.DevicePool(), [&](const CacheKey& key, const auto&, const BoundaryTree::Node* node) {
                        if (key.namespace_id != kDefaultCacheNamespaceId || (node != nullptr && !node->OnHost())) {
                            return;
                        }
                        const auto host_entry = group.Index().Inspect(*host_pool_, key);
                        if (!host_entry) return;
                        try_collect(key, *host_entry);
                    });
            } else {
                group.Index().ForEachEntryWithBoundary(
                    *host_pool_, [&](const CacheKey& key, const auto& entry, const BoundaryTree::Node* node) {
                        if (entry.pinned || seen_.contains(entry.location) ||
                            key.namespace_id != kDefaultCacheNamespaceId || (node != nullptr && !node->OnDevice()) ||
                            !group.Index().Contains(store_.DevicePool(), key)) {
                            return;
                        }
                        try_collect(key, entry);
                    });
            }
        }
        std::ranges::sort(buffered_, HostCopyOlder);
    }

    bool loadNextDiskCleanEpoch() {
        if (!disk_clean_initialized_) {
            disk_clean_initialized_ = true;
            for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
                if (store_.Groups()[i].Index().NumDiskCommonEntries(*host_pool_) > 0) {
                    disk_groups_.push_back(i);
                }
            }
            disk_cursors_.resize(disk_groups_.size());
        }
        while (buffered_.empty()) {
            std::optional<std::uint64_t> min_epoch;
            for (std::size_t i = 0; i < disk_groups_.size(); ++i) {
                if (const auto ep =
                        store_.Groups()[disk_groups_[i]].Index().PeekDiskCommonEpoch(*host_pool_, disk_cursors_[i])) {
                    min_epoch = min_epoch ? std::min(*min_epoch, *ep) : *ep;
                }
            }
            if (!min_epoch) {
                return false;
            }
            for (std::size_t i = 0; i < disk_groups_.size(); ++i) {
                const std::size_t g = disk_groups_[i];
                const auto& group = store_.Groups()[g];
                const auto ep = group.Index().PeekDiskCommonEpoch(*host_pool_, disk_cursors_[i]);
                if (!ep || *ep != *min_epoch) continue;
                raw_disk_entries_.clear();
                group.Index().NextDiskCommonEpoch(*host_pool_, disk_cursors_[i], *min_epoch, raw_disk_entries_);
                const bool is_state = store_.GroupIsState(g);
                for (const PrefixCacheIndex::DiskCommonEntry& entry : raw_disk_entries_) {
                    if (seen_.contains(entry.location)) continue;
                    if (!is_state) {
                        seen_.insert(entry.location);
                        buffered_.push_back(HostCopyVictim{*min_epoch, {{group.Id(), entry.location}}});
                        continue;
                    }
                    // Multi-State boundaries rank by max(unpinned sibling epochs)
                    // with members ordered by ascending group_id. Defer while any
                    // sibling has a strictly newer epoch; visiting that newest
                    // sibling at max_epoch emits the boundary in exact order.
                    HostCopyVictim copy{*min_epoch, {}};
                    bool clean = true;
                    std::uint64_t max_epoch = *min_epoch;
                    store_.ForEachBoundaryKey(*entry.key, 0, [&](std::size_t sg, const CacheKey& sibling) {
                        if (!clean || !store_.GroupIsState(sg)) return;
                        const auto host = store_.Groups()[sg].Index().Inspect(*host_pool_, sibling);
                        if (!host || host->pinned) return;
                        if (!host->has_disk_peer) {
                            clean = false;
                            return;
                        }
                        max_epoch = std::max(max_epoch, host->metadata.eviction.last_access_epoch);
                        copy.members.emplace_back(static_cast<std::uint32_t>(sg), host->location);
                    });
                    if (!clean || max_epoch > *min_epoch) continue;
                    copy.epoch = max_epoch;
                    std::erase_if(copy.members, [&](const auto& member) { return seen_.contains(member.second); });
                    if (copy.members.empty()) continue;
                    for (const auto& [sg, loc] : copy.members) seen_.insert(loc);
                    buffered_.push_back(std::move(copy));
                }
            }
            if (buffered_.size() > 1) {
                std::ranges::sort(buffered_, HostCopyOlder);
            }
        }
        return true;
    }

    const CacheStore& store_;
    const BlockPool* host_pool_;
    const BlockPool* disk_pool_;
    Stage stage_;
    static constexpr std::size_t kInlineScratchBytes = 4 * 1024;
    alignas(std::max_align_t) std::byte scratch_buf_[kInlineScratchBytes];
    std::pmr::monotonic_buffer_resource scratch_{scratch_buf_, sizeof(scratch_buf_)};
    FlatHashSet<CacheBlockLocation> seen_{&scratch_};
    std::vector<HostCopyVictim> buffered_;
    std::size_t buffered_index_{0};
    bool kv_dup_initialized_{false};
    std::unique_ptr<HostKvDuplicateCursor> kv_dup_cursor_;
    bool disk_clean_initialized_{false};
    std::vector<std::size_t> disk_groups_;
    std::vector<PrefixCacheIndex::DiskCommonCursor> disk_cursors_;
    std::vector<PrefixCacheIndex::DiskCommonEntry> raw_disk_entries_;
};

HostCopyCursor::HostCopyCursor(const CacheStore& store, bool disk_clean_only)
    : state_{std::make_unique<State>(store, disk_clean_only)} {}
HostCopyCursor::~HostCopyCursor() = default;
HostCopyCursor::HostCopyCursor(HostCopyCursor&&) noexcept = default;
HostCopyCursor& HostCopyCursor::operator=(HostCopyCursor&&) noexcept = default;

std::optional<HostCopyVictim> HostCopyCursor::Next() {
    return state_ ? state_->Next() : std::nullopt;
}

std::vector<HostCopyVictim> HostCopiesBeforeDirty(const CacheStore& store) {
    if (!store.DiskPool() || !store.HostPool()) return {};
    std::vector<HostCopyVictim> result;
    HostCopyCursor cursor{store, /*disk_clean_only=*/false};
    while (auto copy = cursor.Next()) {
        result.push_back(std::move(*copy));
    }
    return result;
}

std::vector<HostCopyVictim> DiskCleanHostCopies(const CacheStore& store) {
    if (!store.DiskPool() || !store.HostPool()) return {};
    std::vector<HostCopyVictim> result;
    HostCopyCursor cursor{store, /*disk_clean_only=*/true};
    while (auto copy = cursor.Next()) {
        result.push_back(std::move(*copy));
    }
    return result;
}

HostCache::HostPlacementPlan HostCache::planHostSegments(std::span<const std::uint32_t> group_ids,
                                                         std::span<const std::int32_t> buckets,
                                                         std::span<const HostSegmentRows> segments) const {
    _assert(store_.HostPool() != nullptr, "Host placement requires a host pool");
    _assert(group_ids.size() == buckets.size(), "Host allocation needs one bucket per requested block");

    std::size_t next_row = 0;
    for (const HostSegmentRows& segment : segments) {
        _assert(segment.first_row == next_row && segment.past_end_row >= segment.first_row,
                "Host segments cover the rows in order");
        next_row = segment.past_end_row;
    }
    _assert(next_row == group_ids.size(), "Host segments cover every row");
    // The placed segments' rows by group and bucket, the demand the shadow
    // fits: every segment's to begin with.
    std::vector<BlockPlacementDemand> block_demands(store_.Groups().size());
    for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
        block_demands[i].blocks_by_bucket.assign(static_cast<std::size_t>(store_.Groups()[i].Allocator().ShardCount()),
                                                 0);
    }
    for (std::size_t row = 0; row < group_ids.size(); ++row) {
        _assert(group_ids[row] < store_.Groups().size(), "Host block group id out of range");
        _assert(buckets[row] >= 0 && buckets[row] < store_.Groups()[group_ids[row]].Allocator().ShardCount(),
                "Host block bucket is outside the group's shard count");
        ++block_demands[group_ids[row]].blocks_by_bucket[static_cast<std::size_t>(buckets[row])];
    }
    if (store_.UsesGds()) {
        std::vector<std::size_t> ends;
        for (const auto& segment : segments) ends.push_back(segment.past_end_row);
        auto selected = PlanTieredHostAllocation(store_, evictor_.GdsRanker(), group_ids, buckets, ends, true, true);
        HostPlacementPlan plan;
        plan.num_placed = selected.accepted_segments;
        plan.tiered = std::move(selected.plan);
        return plan;
    }
    ShadowOccupancy shadow{*store_.HostPool(), store_.Groups()};
    // Nothing is evicted while free capacity fits every segment.
    std::int64_t removals_until_fit = shadow.RemovalShortfall(block_demands);
    if (removals_until_fit == 0) {
        return HostPlacementPlan{.num_placed = segments.size()};
    }
    // These snapshots and indexes live for one plan only. Allocate their
    // nodes together and release them after producing the owning result.
    static constexpr std::size_t kInlineScratchBytes = 4 * 1024;
    alignas(std::max_align_t) std::byte scratch_buf[kInlineScratchBytes];
    std::pmr::monotonic_buffer_resource scratch{scratch_buf, sizeof(scratch_buf)};
    std::size_t num_placed_segments = segments.size();

    // What one victim takes from the Host: its entries in eviction order
    // (the deepest node first, a node's checkpoints before its other
    // entries), the nodes whose Host page (their KV entries) it takes, the
    // nearest node at or above it whose Host page it leaves
    // (nearest_untaken_page: a page whose checkpoints alone it takes is that
    // page itself), the counters of its class, and whether the placed segments
    // still need it (required: false once the restore pass returns it).
    struct Victim {
        std::vector<std::pair<std::uint32_t, CacheBlockLocation>> members{};
        std::vector<const BoundaryTree::Node*> nodes_with_page_taken{};
        const BoundaryTree::Node* nearest_untaken_page{nullptr};
        CacheEvictor::HostEvictionCounts CacheEvictor::HostEvictionStats::*reason{nullptr};
        bool required{true};
    };
    std::vector<Victim> victims;
    FlatHashSet<CacheBlockLocation> taken{&scratch};
    const CheckpointAging aging = history_.CheckpointAgingFor(CacheTier::kHost);
    // Aged checkpoints a taken descendant turned back into leaves.
    std::pmr::unordered_set<const BoundaryTree::Node*> unaged{&scratch};
    const auto taken_from_host = [&](const ContentHash& hash) {
        for (std::size_t i = 0; i < store_.Groups().size(); ++i) {
            if (!store_.GroupIsState(i)) {
                continue;
            }
            const auto entry = store_.Groups()[i].Index().Inspect(
                *store_.HostPool(), CacheKey{.group_id = store_.Groups()[i].Id(), .content_hash = hash});
            if (entry && taken.contains(entry->location)) {
                return true;
            }
        }
        return false;
    };
    // Per node, how many Host checkpoint boundaries at or under it a victim
    // takes.
    std::pmr::unordered_map<const BoundaryTree::Node*, std::int32_t> taken_checkpoint_boundary_counts{&scratch};
    // The restore pass needs to know whether a parent page is still
    // selected. Taking only a node's checkpoints leaves its page in place.
    FlatHashSet<const BoundaryTree::Node*> pages_taken{&scratch};
    const auto num_remaining_host_checkpoint_boundaries = [&](const BoundaryTree::Node& node) {
        const auto it = taken_checkpoint_boundary_counts.find(&node);
        return node.checkpoint_boundaries_in_subtree[BoundaryTree::kHost] -
               (it == taken_checkpoint_boundary_counts.end() ? 0 : it->second);
    };
    // A plan changes only shadow occupancy. Reuse non-owning Host snapshots
    // while ranking and expanding its victims; the next plan reads them anew.
    struct HostEntry {
        std::uint32_t group_id{0};
        CacheBlockLocation location;
        bool in_use{false};
        std::uint64_t last_access_epoch{0};
        // A checkpoint that counts as demoted (CacheEvictor::IsDemotedEntry); read for State
        // entries only.
        bool demoted{false};
        // The Disk holds its key too: the Host copy is clean, and dropping it
        // loses nothing a prefetch cannot read back (docs/rfcs/0006-disk-tier.md).
        // Keep clean-evictability rules here in sync with `CleanReserveStatus` below.
        bool on_disk{false};
    };
    const BlockPool* disk_pool = store_.DiskPool();
    const bool demotes_checkpoints = evictor_.DemotesCheckpoints();
    struct HostEntries {
        explicit HostEntries(std::pmr::memory_resource* resource) : states{resource}, all{resource} {}
        std::pmr::vector<HostEntry> states;
        std::pmr::vector<HostEntry> all;
        bool states_loaded{false};
        bool all_loaded{false};
    };
    std::pmr::unordered_map<const BoundaryTree::Node*, HostEntries> host_entries{&scratch};
    const auto entries_for = [&](const BoundaryTree::Node& node) -> HostEntries& {
        return host_entries.try_emplace(&node, &scratch).first->second;
    };
    const auto states_of = [&](const BoundaryTree::Node& node) -> const std::pmr::vector<HostEntry>& {
        HostEntries& entries = entries_for(node);
        if (!entries.states_loaded) {
            const std::span<const BoundaryTree::HostStateMember> members = node.HostStateMembers();
            entries.states.reserve(members.size());
            for (const BoundaryTree::HostStateMember& member : members) {
                entries.states.push_back(HostEntry{.group_id = member.group_id,
                                                   .location = (*member.block)->Location(),
                                                   .in_use = !member.block->unique(),
                                                   .last_access_epoch = *member.epoch,
                                                   .demoted = demotes_checkpoints && *member.demoted,
                                                   .on_disk = member.on_disk});
            }
            entries.states_loaded = true;
        }
        return entries.states;
    };
    const auto host_entries_of = [&](const BoundaryTree::Node& node) -> const std::pmr::vector<HostEntry>& {
        HostEntries& entries = entries_for(node);
        if (!entries.all_loaded) {
            const std::pmr::vector<HostEntry>& states = states_of(node);
            // The boundary counts all its indexed Host entries, including State.
            entries.all.reserve(static_cast<std::size_t>(node.Entries(BoundaryTree::kHost)));
            entries.all = states;
            store_.ForEachBoundaryKey(
                CacheKey{.content_hash = node.hash}, node.tail_tokens, [&](std::size_t i, const CacheKey& key) {
                    if (store_.GroupIsState(i)) {
                        return;
                    }
                    if (const auto entry = store_.Groups()[i].Index().Inspect(*store_.HostPool(), key)) {
                        entries.all.push_back(HostEntry{.group_id = store_.Groups()[i].Id(),
                                                        .location = entry->location,
                                                        .in_use = entry->pinned,
                                                        .last_access_epoch = entry->metadata.eviction.last_access_epoch,
                                                        .demoted = false,
                                                        .on_disk = entry->has_disk_peer});
                    }
                });
            entries.all_loaded = true;
        }
        return entries.all;
    };
    // The Host entries of one node no victim takes yet, its checkpoints first.
    const auto untaken_entries_of = [&](const BoundaryTree::Node& node) {
        const auto& snapshot = host_entries_of(node);
        std::vector<HostEntry> entries(snapshot.begin(), snapshot.end());
        std::erase_if(entries, [&](const HostEntry& entry) { return taken.contains(entry.location); });
        return entries;
    };
    // The newest access epoch of a node's entries on one tier (of its KV
    // entries alone when kv_only), nullopt when the tier holds none.
    const auto newest_epoch = [&](const BlockPool& pool, const BoundaryTree::Node& node, bool kv_only) {
        std::optional<std::uint64_t> newest;
        if (&pool == store_.HostPool()) {
            for (const HostEntry& entry : host_entries_of(node)) {
                if (!kv_only || !store_.GroupIsState(entry.group_id)) {
                    newest = std::max(newest.value_or(0), entry.last_access_epoch);
                }
            }
            return newest;
        }
        store_.ForEachBoundaryKey(
            CacheKey{.content_hash = node.hash}, node.tail_tokens, [&](std::size_t i, const CacheKey& key) {
                if (kv_only && store_.GroupIsState(i)) {
                    return;
                }
                if (const auto entry = store_.Groups()[i].Index().Inspect(pool, key)) {
                    newest = std::max(newest.value_or(0), entry->metadata.eviction.last_access_epoch);
                }
            });
        return newest;
    };

    // Keep aligned checkpoints at their State LRU rank: a later prompt can
    // diverge before the deeper frontier even within the same request cohort.
    // A continued tail retains its existing priority so old input tails do
    // not crowd out other sessions after the request has moved on.
    const auto device_continues_checkpoint = [&](const BoundaryTree::Node& checkpoint) {
        const std::uint64_t epoch = checkpoint.LatestStateAccessEpoch();
        if (checkpoint.tail_tokens == 0 || epoch == 0) {
            return false;
        }
        const BoundaryTree::Node* root = checkpoint.parent;
        if (root == nullptr) {
            return false;
        }
        for (const BoundaryTree::Node* node : store_.Boundaries().DeviceCheckpointsAtStateEpoch(epoch)) {
            if (node->boundary_tokens <= checkpoint.boundary_tokens) {
                continue;
            }
            for (const BoundaryTree::Node* ancestor = node; ancestor != nullptr; ancestor = ancestor->parent) {
                if (ancestor == root) {
                    return true;
                }
            }
        }
        return false;
    };

    // A candidate victim's node and its rank, the smallest first: by class
    // (VictimClass: a dead entry, a duplicate or a superseded checkpoint
    // boundary, Host-only cache the Disk holds, the rest of the Host-only
    // cache), then by epoch -- a dead entry's and
    // Host-only checkpoint's newest State entry (a KV-only node's newest
    // Host entry), oldest first; a duplicate's or
    // superseded checkpoint boundary's Device copy, newest first, since the
    // Device keeps that one longest -- then the shallower boundary, keeping
    // the longer frontier as Device eviction does, then the candidate
    // node's first Host entry. An aged Host-only checkpoint ranks as
    // CheckpointAging says: the larger distance first, then the older. A
    // Host-only checkpoint boundary whose every Host checkpoint is demoted
    // (SetCheckpointDemotion) ranks in a class of its own, whatever its pages'
    // dates: the placement below takes it after the Host copies of KV a
    // request holds on the Device and before the copies of unheld Device KV.
    // Clean Host-only cache -- every Host entry its victim takes is on the
    // Disk too -- goes after every Device-covered copy and before any dirty
    // entry (docs/rfcs/0006-disk-tier.md, Invariant 3).
    enum class VictimClass : std::uint8_t { kDead, kCoveredByDevice, kDemoted, kClean, kHostTailCheckpoint, kHostOnly };
    // Nodes ranked clean whose victim turned out to take a dirty Host entry
    // (one under them, or a page above): they rank as dirty Host-only cache.
    std::pmr::unordered_set<const BoundaryTree::Node*> takes_dirty{&scratch};
    struct Candidate {
        const BoundaryTree::Node* candidate_node{nullptr};
        VictimClass victim_class{VictimClass::kDead};
        // The epoch above, complemented for kCoveredByDevice so its newest
        // goes first.
        std::uint64_t epoch_sort_key{0};
        std::int32_t aged_distance{0};
        // An aged checkpoint's own State epoch, which its rank at the cutoff
        // hides; 0 otherwise.
        std::uint64_t aged_epoch{0};
        std::int32_t boundary_tokens{0};
        CacheBlockLocation first_entry_location;
        CacheEvictor::HostEvictionCounts CacheEvictor::HostEvictionStats::*reason{nullptr};
    };
    const auto rank_tuple = [](VictimClass victim_class, std::uint64_t epoch_sort_key, std::int32_t aged_distance,
                               std::uint64_t aged_epoch, std::int32_t boundary_tokens, std::int32_t lcm_block_id,
                               std::int32_t slot_index) {
        return std::tuple{victim_class,    epoch_sort_key, -aged_distance, aged_epoch,
                          boundary_tokens, lcm_block_id,   slot_index};
    };
    const auto candidate_rank = [&](const Candidate& c) {
        return rank_tuple(c.victim_class, c.epoch_sort_key, c.aged_distance, c.aged_epoch, c.boundary_tokens,
                          c.first_entry_location.lcm_block_id, c.first_entry_location.slot_index);
    };
    using RankKey = decltype(candidate_rank(std::declval<const Candidate&>()));
    const auto ranks_after = [&](const Candidate& lhs, const Candidate& rhs) {
        return candidate_rank(lhs) > candidate_rank(rhs);
    };
    std::priority_queue<Candidate, std::pmr::vector<Candidate>, decltype(ranks_after)> candidates{
        ranks_after, std::pmr::vector<Candidate>{&scratch}};
    const auto add_candidate = [&](const BoundaryTree::Node& node) -> std::optional<RankKey> {
        // A Host-only checkpoint's rank and first location come from State.
        // Read its history only when its class needs it or it becomes a victim.
        std::size_t num_checkpoint_entries = 0;
        std::size_t num_demoted_checkpoint_entries = 0;
        std::uint64_t state_epoch = 0;
        std::optional<CacheBlockLocation> first_entry_location;
        for (const HostEntry& entry : states_of(node)) {
            if (!taken.contains(entry.location)) {
                ++num_checkpoint_entries;
                num_demoted_checkpoint_entries += entry.demoted ? 1 : 0;
                state_epoch = std::max(state_epoch, entry.last_access_epoch);
                if (!first_entry_location) {
                    first_entry_location = entry.location;
                }
            }
        }
        if (!first_entry_location) {
            for (const HostEntry& entry : host_entries_of(node)) {
                if (!taken.contains(entry.location)) {
                    first_entry_location = entry.location;
                    break;
                }
            }
        }
        if (!first_entry_location) {
            return std::nullopt;
        }
        Candidate candidate{.candidate_node = &node,
                            .boundary_tokens = node.boundary_tokens,
                            .first_entry_location = *first_entry_location};
        // A Device checkpoint can still need this Host history, especially
        // a window absent on the Device, or other State groups split across
        // tiers. Incomplete Host State alone does not make these entries
        // dead; they keep their ordinary eviction ranking.
        const bool no_device_checkpoint = node.checkpoint_boundaries_in_subtree[BoundaryTree::kDevice] == 0;
        const bool dead = (node.tail_tokens > 0 && !store_.Boundaries().Tails().Contains(node.hash)) ||
                          (no_device_checkpoint &&
                           ((num_checkpoint_entries > 0 &&
                             num_checkpoint_entries < static_cast<std::size_t>(store_.NumStateGroups())) ||
                            (store_.NumStateGroups() > 0 && num_remaining_host_checkpoint_boundaries(node) == 0)));
        const BoundaryTree::Node* page = node.tail_tokens > 0 ? node.parent : &node;
        const std::int32_t num_deeper_device_checkpoint_boundaries =
            page == nullptr ? 0
                            : page->checkpoint_boundaries_in_subtree[BoundaryTree::kDevice] -
                                  (page->HasCheckpoint(BoundaryTree::kDevice) ? 1 : 0);
        if (dead) {
            candidate.victim_class = VictimClass::kDead;
            candidate.epoch_sort_key = *newest_epoch(*store_.HostPool(), node, /*kv_only=*/false);
            candidate.reason = &CacheEvictor::HostEvictionStats::dead_entry;
        } else if ((store_.NumStateGroups() == 0 || node.HasCheckpoint(BoundaryTree::kDevice)) &&
                   store_.DeviceBoundaryResidency(CacheKey{.content_hash = node.hash}, node.tail_tokens) ==
                       CacheStore::BoundaryResidency::kComplete) {
            candidate.victim_class = VictimClass::kCoveredByDevice;
            candidate.epoch_sort_key = ~*newest_epoch(store_.DevicePool(), node, /*kv_only=*/false);
            candidate.reason = &CacheEvictor::HostEvictionStats::duplicate;
        } else if (const std::optional<std::uint64_t> superseding_epoch =
                       num_checkpoint_entries > 0 && num_deeper_device_checkpoint_boundaries >= 1 &&
                               device_continues_checkpoint(node)
                           ? newest_epoch(store_.DevicePool(), *page, /*kv_only=*/true)
                           : std::nullopt) {
            candidate.victim_class = VictimClass::kCoveredByDevice;
            candidate.epoch_sort_key = ~*superseding_epoch;
            candidate.reason = &CacheEvictor::HostEvictionStats::superseded;
        } else {
            candidate.victim_class = VictimClass::kHostOnly;
            if (num_checkpoint_entries > 0) {
                // A longer resume touches this page's KV without using its
                // checkpoint. Rank the State by its own accesses, so that KV
                // traversal does not keep an unused checkpoint young.
                candidate.epoch_sort_key = state_epoch;
                if (aging.tree != nullptr && state_epoch >= aging.cutoff_epoch && !unaged.contains(&node)) {
                    candidate.aged_distance = aging.tree->AgedDistance(node.hash, CacheTier::kHost);
                    if (candidate.aged_distance != 0) {
                        candidate.epoch_sort_key = aging.cutoff_epoch;
                        candidate.aged_epoch = state_epoch;
                    }
                }
                if (num_demoted_checkpoint_entries == num_checkpoint_entries) {
                    candidate.victim_class = VictimClass::kDemoted;
                }
            } else {
                candidate.epoch_sort_key = *newest_epoch(*store_.HostPool(), node, /*kv_only=*/false);
            }
            candidate.reason = &CacheEvictor::HostEvictionStats::lru;
            // A checkpoint is judged by its State here, as it ranks; the
            // victim it becomes is checked whole when it is taken.
            if (candidate.victim_class == VictimClass::kHostOnly && disk_pool != nullptr &&
                !takes_dirty.contains(&node) &&
                std::ranges::all_of(
                    num_checkpoint_entries > 0 ? states_of(node) : host_entries_of(node),
                    [&](const HostEntry& entry) { return taken.contains(entry.location) || entry.on_disk; })) {
                candidate.victim_class = VictimClass::kClean;
                candidate.reason = &CacheEvictor::HostEvictionStats::clean;
            } else if (store_.EvictionConfig().evict_host_tail_checkpoints_first &&
                       candidate.victim_class == VictimClass::kHostOnly && node.tail_tokens > 0 &&
                       num_checkpoint_entries > 0) {
                // An exact tail serves only continuations of its partial page.
                candidate.victim_class = VictimClass::kHostTailCheckpoint;
            }
        }
        const RankKey rank = candidate_rank(candidate);
        candidates.push(candidate);
        return rank;
    };

    const auto find_pinned_host_state = [](const BoundaryTree::Node& node) -> const CacheBlockRef* {
        if (node.PinnedHostEntries() == 0) {
            return nullptr;
        }
        for (const BoundaryTree::HostStateMember& member : node.HostStateMembers()) {
            if (!member.block->unique()) {
                return member.block;
            }
        }
        return nullptr;
    };

    // Nodes already added from initial sources (checkpointless leaves, dead
    // Host states, Device-covered/superseded checkpoints, aged checkpoints, or
    // the ordered Host State buckets), so no node enters twice.
    FlatHashSet<const BoundaryTree::Node*> queued_initial{&scratch};
    std::vector<HostPlacementPlan::DiscoveredHostStatePin> discovered_host_state_pins;

    // Seed every checkpointless Host leaf (every Host leaf without State
    // groups; only Host leaves with no Host checkpoint in their subtree when
    // State groups exist).
    for (const BoundaryTree::Node* leaf = store_.Boundaries().FirstCheckpointlessHostLeaf(); leaf != nullptr;
         leaf = leaf->next_checkpointless_host_leaf) {
        if (queued_initial.insert(leaf)) {
            add_candidate(*leaf);
        }
    }

    // Seed every kDead and kCoveredByDevice (duplicate or superseded) Host
    // State checkpoint from BoundaryTree's targeted lists so the ordered Host
    // State buckets below only need to serve kDemoted..kHostOnly lazily.
    const bool has_host_state_ranking = store_.Boundaries().RanksHostStateSegments();
    if (has_host_state_ranking) {
        for (const BoundaryTree::Node* node = store_.Boundaries().FirstDeadHostState(); node != nullptr;
             node = node->NextDeadHostState()) {
            if (((node->tail_tokens > 0 && !store_.Boundaries().Tails().Contains(node->hash)) ||
                 node->checkpoint_boundaries_in_subtree[BoundaryTree::kDevice] == 0) &&
                find_pinned_host_state(*node) == nullptr && queued_initial.insert(node)) {
                add_candidate(*node);
            }
        }
        for (const BoundaryTree::Node* node = store_.Boundaries().FirstHostDeviceCheckpoint(); node != nullptr;
             node = node->NextHostDeviceCheckpoint()) {
            if (store_.DeviceBoundaryComplete(*node) && find_pinned_host_state(*node) == nullptr &&
                queued_initial.insert(node)) {
                add_candidate(*node);
            }
        }
        for (const std::uint64_t epoch : store_.Boundaries().ActiveSupersededTailEpochs()) {
            for (const BoundaryTree::Node* tail = store_.Boundaries().FirstHostTailAtStateEpoch(epoch); tail != nullptr;
                 tail = tail->NextHostTailInEpoch()) {
                const BoundaryTree::Node* page = tail->parent;
                if (page == nullptr) {
                    continue;
                }
                const std::int32_t deeper_dev = page->checkpoint_boundaries_in_subtree[BoundaryTree::kDevice] -
                                                (page->HasCheckpoint(BoundaryTree::kDevice) ? 1 : 0);
                if (deeper_dev >= 1 && find_pinned_host_state(*tail) == nullptr && device_continues_checkpoint(*tail) &&
                    queued_initial.insert(tail)) {
                    add_candidate(*tail);
                }
            }
        }
    }

    const bool has_disk = disk_pool != nullptr;
    const bool tail_first = store_.EvictionConfig().evict_host_tail_checkpoints_first;
    const std::array<VictimClass, BoundaryTree::kNumHostStateBuckets> bucket_classes{
        demotes_checkpoints ? VictimClass::kDemoted : (has_disk ? VictimClass::kClean : VictimClass::kHostOnly),
        demotes_checkpoints ? VictimClass::kDemoted
                            : (tail_first ? VictimClass::kHostTailCheckpoint : VictimClass::kHostOnly),
        demotes_checkpoints ? VictimClass::kDemoted : VictimClass::kHostOnly,
        VictimClass::kClean,
        tail_first ? VictimClass::kHostTailCheckpoint : VictimClass::kHostOnly,
        VictimClass::kHostOnly,
    };
    std::array<BoundaryTree::HostStateOrder::const_iterator, BoundaryTree::kNumHostStateBuckets> bucket_it{};
    std::array<BoundaryTree::HostStateOrder::const_iterator, BoundaryTree::kNumHostStateBuckets> bucket_end{};
    std::array<BoundaryTree::AgedHostStateOrder::const_iterator, BoundaryTree::kNumHostStateBuckets> aged_it{};
    std::array<BoundaryTree::AgedHostStateOrder::const_iterator, BoundaryTree::kNumHostStateBuckets> aged_end{};
    if (has_host_state_ranking) {
        if (aging.tree != nullptr) {
            _assert(store_.Boundaries().TracksAgedHostState(),
                    "aged Host State orders must be active when checkpoint retention is enabled");
        }
        for (std::size_t b = 0; b < BoundaryTree::kNumHostStateBuckets; ++b) {
            const auto bucket = static_cast<BoundaryTree::HostStateBucket>(b);
            const auto& order = store_.Boundaries().RankedHostStateBucket(bucket);
            bucket_it[b] = order.begin();
            bucket_end[b] = order.end();
            if (aging.tree != nullptr) {
                const auto& aged_order = store_.Boundaries().RankedAgedHostStateBucket(bucket);
                aged_it[b] = aged_order.begin();
                aged_end[b] = aged_order.end();
            }
        }
    }
    const auto advance_bucket = [&](std::size_t b) {
        while (bucket_it[b] != bucket_end[b]) {
            BoundaryTree::Node* node = bucket_it[b]->second;
            if (queued_initial.contains(node)) {
                ++bucket_it[b];
                continue;
            }
            if (const CacheBlockRef* pin = find_pinned_host_state(*node)) {
                discovered_host_state_pins.push_back({node, pin});
                ++bucket_it[b];
                continue;
            }
            break;
        }
    };
    const auto advance_aged_bucket = [&](std::size_t b) {
        while (aged_it[b] != aged_end[b]) {
            BoundaryTree::Node* node = aged_it[b]->second;
            if (queued_initial.contains(node)) {
                ++aged_it[b];
                continue;
            }
            if (const CacheBlockRef* pin = find_pinned_host_state(*node)) {
                discovered_host_state_pins.push_back({node, pin});
                ++aged_it[b];
                continue;
            }
            break;
        }
    };
    // Ensures `candidates.top()` is globally <= every remaining unmaterialized
    // Host State candidate across both unaged and per-bucket aged orders,
    // materializing at most one entry per victim popped.
    const auto ensure_next_candidate = [&] {
        if (!has_host_state_ranking) {
            return;
        }
        while (true) {
            std::size_t best_bucket = BoundaryTree::kNumHostStateBuckets;
            bool best_is_aged = false;
            RankKey best_rank{};
            const auto consider = [&](std::size_t b, bool is_aged, const RankKey& rank) {
                if (best_bucket == BoundaryTree::kNumHostStateBuckets || rank < best_rank) {
                    best_bucket = b;
                    best_is_aged = is_aged;
                    best_rank = rank;
                }
            };
            for (std::size_t b = 0; b < BoundaryTree::kNumHostStateBuckets; ++b) {
                advance_bucket(b);
                if (bucket_it[b] != bucket_end[b]) {
                    const BoundaryTree::HostStateKey& k = bucket_it[b]->first;
                    consider(b, /*is_aged=*/false,
                             rank_tuple(bucket_classes[b], k.state_epoch, /*aged_distance=*/0, /*aged_epoch=*/0,
                                        k.boundary_tokens, k.first_lcm_block_id, k.first_slot_index));
                }
                if (aging.tree != nullptr) {
                    advance_aged_bucket(b);
                    if (aged_it[b] != aged_end[b]) {
                        const BoundaryTree::AgedHostStateKey& k = aged_it[b]->first;
                        consider(b, /*is_aged=*/true,
                                 rank_tuple(bucket_classes[b], aging.cutoff_epoch, -k.neg_aged_distance, k.state_epoch,
                                            k.boundary_tokens, k.first_lcm_block_id, k.first_slot_index));
                    }
                }
            }
            if (best_bucket == BoundaryTree::kNumHostStateBuckets) {
                break;
            }
            if (!candidates.empty() && !(best_rank < candidate_rank(candidates.top()))) {
                break;
            }
            const BoundaryTree::Node* node = nullptr;
            if (best_is_aged) {
                node = aged_it[best_bucket]->second;
                ++aged_it[best_bucket];
            } else {
                node = bucket_it[best_bucket]->second;
                ++bucket_it[best_bucket];
            }
            if (queued_initial.insert(node)) {
                const std::optional<RankKey> materialized = add_candidate(*node);
                _assert(!materialized || !(*materialized < best_rank),
                        "materialized Host State candidate must not rank below its bucket key");
            }
        }
    };

    // One joint fit over every segment: victims leave the shadow until
    // every row fits or no candidate is left.
    FlatHashSet<const BoundaryTree::Node*> parents_added_as_candidates{&scratch};
    // Per page above a taken victim, the first of its children the check
    // has not yet found empty of Host entries. The children before it stay
    // empty for the rest of the plan (walked_by_taken_victims and taken
    // only grow), so each check resumes there instead of walking a wide
    // fork's children again for every branch that leaves.
    FlatHashMap<const BoundaryTree::Node*, const BoundaryTree::Node*> next_child_to_check{&scratch};
    // The nodes a taken victim's walk covered: every Host page under them
    // is taken, so no later walk descends into them again (a chain taken
    // page by page would otherwise be walked once per page).
    FlatHashSet<const BoundaryTree::Node*> walked_by_taken_victims{&scratch};
    bool added_kv_duplicates = false;
    // Demoted checkpoint boundaries (VictimClass::kDemoted) wait for the Host
    // copies of KV a request holds on the Device, and the copies of unheld
    // Device KV wait for them: the first duplicate pass stops at the first
    // unheld copy, and a second one takes those once the Host-only cache is
    // next, skipping the held copies the first one took.
    bool unheld_duplicates_deferred = false;
    const auto fits_after_removals = [&] {
        if (removals_until_fit == 0) {
            removals_until_fit = shadow.RemovalShortfall(block_demands);
        }
        return removals_until_fit == 0;
    };
    const auto take_location = [&](std::uint32_t group_id, CacheBlockLocation location) {
        shadow.Remove(group_id, location);
        if (removals_until_fit > 0) {
            --removals_until_fit;
        }
    };
    while (!fits_after_removals()) {
        ensure_next_candidate();
        // Descendants taken in this plan can bring an aged checkpoint within
        // the leaf distance, where it ranks by its own use.
        while (!candidates.empty() && candidates.top().aged_distance != 0 &&
               !aging.tree->StaysAged(candidates.top().candidate_node->hash, CacheTier::kHost, taken_from_host)) {
            const BoundaryTree::Node* node = candidates.top().candidate_node;
            candidates.pop();
            unaged.insert(node);
            add_candidate(*node);
            ensure_next_candidate();
        }
        // Existing dead and Device-covered segments retain their priority.
        // Reclaim safe duplicates before the only copy of a checkpoint,
        // including when the Device KV is no longer held by a request, and
        // before a copy the Disk holds.
        const bool host_only_next = candidates.empty() || candidates.top().victim_class >= VictimClass::kClean;
        const bool demoted_next = !candidates.empty() && candidates.top().victim_class == VictimClass::kDemoted;
        if ((!added_kv_duplicates && (host_only_next || demoted_next)) ||
            (unheld_duplicates_deferred && host_only_next)) {
            bool deferred = false;
            VisitHostKvDuplicateCandidates(store_, [&](const HostKvDuplicateCandidate& duplicate) {
                if (demoted_next && !duplicate.device_in_use) {
                    deferred = true;
                    return false;
                }
                if (taken.insert(duplicate.location)) {
                    take_location(duplicate.group_id, duplicate.location);
                    Victim victim;
                    victim.members.emplace_back(duplicate.group_id, duplicate.location);
                    victim.reason = &CacheEvictor::HostEvictionStats::duplicate_kv;
                    victims.push_back(std::move(victim));
                }
                return !fits_after_removals();
            });
            added_kv_duplicates = true;
            unheld_duplicates_deferred = deferred;
            continue;
        }
        if (candidates.empty()) {
            break;
        }
        const Candidate candidate = candidates.top();
        candidates.pop();
        const BoundaryTree::Node& candidate_node = *candidate.candidate_node;
        std::vector<HostEntry> candidate_entries = untaken_entries_of(candidate_node);
        if (candidate_entries.empty()) {
            continue;  // taken with an earlier victim
        }
        Victim victim{.reason = candidate.reason};
        // The nodes the victim takes entries of, with those entries and
        // whether they include the node's Host page.
        struct TakenNode {
            const BoundaryTree::Node* node;
            std::vector<HostEntry> entries;
            bool takes_page;
        };
        std::vector<TakenNode> taken_nodes;
        std::vector<const BoundaryTree::Node*> walked;
        const auto num_candidate_checkpoint_entries = static_cast<std::size_t>(std::ranges::count_if(
            candidate_entries, [&](const HostEntry& entry) { return store_.GroupIsState(entry.group_id); }));
        if (num_candidate_checkpoint_entries > 0 &&
            (num_remaining_host_checkpoint_boundaries(candidate_node) >= 2 ||
             candidate_node.checkpoint_boundaries_in_subtree[BoundaryTree::kDevice] > 0)) {
            // Other checkpoints on either tier can still read this history.
            // A Device copy at this same boundary also survives removal of
            // the Host State. Reclaim only the candidate's Host State.
            candidate_entries.resize(num_candidate_checkpoint_entries);
            taken_nodes.push_back(
                TakenNode{.node = &candidate_node, .entries = std::move(candidate_entries), .takes_page = false});
            victim.nearest_untaken_page = &candidate_node;
        } else {
            // The candidate node with the Host pages above it that serve no
            // other checkpoint boundary on either tier and are not in use -- none
            // without State groups, where the chain's Host pages leave leaf
            // by leaf -- and the Host pages under them. The climb keeps the
            // entries it looked up, the candidate node's first.
            const BoundaryTree::Node* top = &candidate_node;
            std::vector<std::pair<const BoundaryTree::Node*, std::vector<HostEntry>>> climbed;
            climbed.emplace_back(&candidate_node, std::move(candidate_entries));
            if (store_.NumStateGroups() > 0) {
                while (top->parent != nullptr && top->parent->OnHost() && top->parent->PendingHostStores() == 0 &&
                       num_remaining_host_checkpoint_boundaries(*top->parent) ==
                           num_remaining_host_checkpoint_boundaries(candidate_node) &&
                       top->parent->checkpoint_boundaries_in_subtree[BoundaryTree::kDevice] ==
                           candidate_node.checkpoint_boundaries_in_subtree[BoundaryTree::kDevice]) {
                    std::vector<HostEntry> entries = untaken_entries_of(*top->parent);
                    if (std::ranges::any_of(entries, &HostEntry::in_use)) {
                        break;
                    }
                    top = top->parent;
                    climbed.emplace_back(top, std::move(entries));
                }
            }
            // A page an eviction write-back is bringing here is judged when
            // it lands by the checkpoint boundaries under it: taking these
            // would leave it to arrive dead, above the victim or in it (a
            // KV page on its way under its Host checkpoints).
            if (top->parent != nullptr && top->parent->PendingHostStores() > 0) {
                continue;
            }
            victim.nearest_untaken_page = top->parent;
            // Post-order over the Host children: a node after the nodes
            // under it, which completes the climbed nodes in climb order.
            // What hangs under a page off the Host continues the Device's
            // prefix, not this one.
            struct Frame {
                const BoundaryTree::Node* node;
                const BoundaryTree::Node* next_child;
            };
            std::vector<Frame> stack{Frame{.node = top, .next_child = top->first_child}};
            std::size_t next_climbed = 0;
            while (!stack.empty()) {
                Frame& frame = stack.back();
                if (const BoundaryTree::Node* child = frame.next_child) {
                    frame.next_child = child->next_sibling;
                    if (child->OnHost() && !walked_by_taken_victims.contains(child)) {
                        stack.push_back(Frame{.node = child, .next_child = child->first_child});
                    }
                    continue;
                }
                walked.push_back(frame.node);
                if (std::vector<HostEntry> entries =
                        next_climbed < climbed.size() && climbed[next_climbed].first == frame.node
                            ? std::move(climbed[next_climbed++].second)
                            : untaken_entries_of(*frame.node);
                    !entries.empty()) {
                    const bool takes_page = std::ranges::any_of(
                        entries, [&](const HostEntry& entry) { return !store_.GroupIsState(entry.group_id); });
                    taken_nodes.push_back(
                        TakenNode{.node = frame.node, .entries = std::move(entries), .takes_page = takes_page});
                }
                stack.pop_back();
            }
            if (std::ranges::any_of(walked,
                                    [](const BoundaryTree::Node* node) { return node->PendingHostStores() > 0; })) {
                continue;
            }
        }
        // A KV load does not hold this boundary's State unless it actually
        // resumes there. If it blocks the segment, reclaim only the unused
        // checkpoint and leave every history block (and its pins) intact.
        if (std::ranges::any_of(taken_nodes, [](const TakenNode& taken_node) {
                return std::ranges::any_of(taken_node.entries, &HostEntry::in_use);
            })) {
            std::vector<HostEntry> checkpoint_entries = untaken_entries_of(candidate_node);
            checkpoint_entries.resize(num_candidate_checkpoint_entries);
            if (checkpoint_entries.empty() || std::ranges::any_of(checkpoint_entries, &HostEntry::in_use)) {
                continue;
            }
            taken_nodes.clear();
            taken_nodes.push_back(
                TakenNode{.node = &candidate_node, .entries = std::move(checkpoint_entries), .takes_page = false});
            walked.clear();
            victim.nearest_untaken_page = &candidate_node;
        }
        if (candidate.victim_class == VictimClass::kClean &&
            !std::ranges::all_of(taken_nodes, [](const TakenNode& taken_node) {
                return std::ranges::all_of(taken_node.entries, &HostEntry::on_disk);
            })) {
            takes_dirty.insert(&candidate_node);
            add_candidate(candidate_node);
            continue;
        }
        for (const auto* node : walked) walked_by_taken_victims.insert(node);
        for (const TakenNode& taken_node : taken_nodes) {
            bool takes_checkpoints = false;
            for (const HostEntry& entry : taken_node.entries) {
                take_location(entry.group_id, entry.location);
                taken.insert(entry.location);
                victim.members.emplace_back(entry.group_id, entry.location);
                takes_checkpoints = takes_checkpoints || store_.GroupIsState(entry.group_id);
            }
            if (takes_checkpoints && taken_node.node->HasCheckpoint(BoundaryTree::kHost)) {
                for (const BoundaryTree::Node* ancestor = taken_node.node; ancestor != nullptr;
                     ancestor = ancestor->parent) {
                    ++taken_checkpoint_boundary_counts[ancestor];
                }
            }
            if (taken_node.takes_page) {
                pages_taken.insert(taken_node.node);
                victim.nodes_with_page_taken.push_back(taken_node.node);
            }
        }
        // The page above is a candidate too once no Host checkpoint
        // boundary depends on it and every Host page under it is gone.
        // Device dependencies keep its ordinary ranking; history can still
        // be selected separately when State alone cannot fund placement.
        const BoundaryTree::Node* nearest_untaken_page = victim.nearest_untaken_page;
        victims.push_back(std::move(victim));
        if (nearest_untaken_page != nullptr && nearest_untaken_page->OnHost() &&
            num_remaining_host_checkpoint_boundaries(*nearest_untaken_page) == 0 &&
            !parents_added_as_candidates.contains(nearest_untaken_page)) {
            const BoundaryTree::Node*& child =
                *next_child_to_check.TryEmplace(nearest_untaken_page, nearest_untaken_page->first_child).first;
            for (; child != nullptr; child = child->next_sibling) {
                if (child->OnHost() && !walked_by_taken_victims.contains(child) &&
                    !untaken_entries_of(*child).empty()) {
                    break;
                }
            }
            if (child == nullptr) {
                parents_added_as_candidates.insert(nearest_untaken_page);
                add_candidate(*nearest_untaken_page);
            }
        }
    }

    // Whole segments go, the last first, while the rest cannot fit.
    while (!shadow.Fits(block_demands)) {
        _assert(num_placed_segments > 0, "a batch without rows always fits");
        --num_placed_segments;
        const HostSegmentRows& dropped = segments[num_placed_segments];
        for (std::size_t row = dropped.first_row; row < dropped.past_end_row; ++row) {
            --block_demands[group_ids[row]].blocks_by_bucket[static_cast<std::size_t>(buckets[row])];
        }
    }

    // Return each victim the placed segments can do without, newest first
    // and whole; one whose nearest untaken page a later victim took stays
    // gone, or the Host would keep a page without its parent.
    for (std::size_t v = victims.size(); v > 0; --v) {
        Victim& victim = victims[v - 1];
        if (victim.nearest_untaken_page != nullptr && pages_taken.contains(victim.nearest_untaken_page)) {
            continue;
        }
        for (const auto& [group_id, location] : victim.members) {
            shadow.Restore(group_id, location);
        }
        if (!shadow.Fits(block_demands)) {
            for (const auto& [group_id, location] : victim.members) {
                shadow.Remove(group_id, location);
            }
            continue;
        }
        victim.required = false;
        for (const BoundaryTree::Node* node : victim.nodes_with_page_taken) {
            pages_taken.Erase(node);
        }
    }

    HostPlacementPlan plan{.num_placed = num_placed_segments,
                           .discovered_host_state_pins = std::move(discovered_host_state_pins)};
    for (const Victim& victim : victims) {
        if (!victim.required) {
            continue;
        }
        for (const auto& [group_id, location] : victim.members) {
            plan.victims.push_back(
                HostPlacementPlan::Victim{.group_id = group_id, .location = location, .reason = victim.reason});
        }
    }
    return plan;
}

HostCache::CleanReserveReport HostCache::CleanReserveStatus(std::int32_t target_parents) const {
    const BlockPool* host_pool = store_.HostPool();
    if (host_pool == nullptr) return {.meets_target = true, .disk_saturated = false};
    const std::int32_t empty_parents = host_pool->NumEmptyLcmBlocks();
    if (empty_parents >= target_parents) return {.meets_target = true, .disk_saturated = false};
    const BlockPool* disk_pool = store_.DiskPool();
    if (disk_pool == nullptr) return {.meets_target = false, .disk_saturated = false};

    // Scan lowest-packing groups first (e.g., packing=1 State before packing=8/16
    // Full KV): whole single-slot State parents satisfy `meets_target` in O(target)
    // without touching tens of thousands of packed KV entries.
    std::vector<std::size_t> group_order(store_.Groups().size());
    std::iota(group_order.begin(), group_order.end(), 0);
    std::ranges::stable_sort(group_order, [&](std::size_t a, std::size_t b) {
        return host_pool->Packing(store_.Groups()[a].Id()) < host_pool->Packing(store_.Groups()[b].Id());
    });

    std::vector<std::size_t> state_groups;
    for (std::size_t g = 0; g < store_.Groups().size(); ++g) {
        if (store_.GroupIsState(g)) state_groups.push_back(g);
    }
    const bool multi_state = state_groups.size() > 1;
    const bool demotes_checkpoints = evictor_.DemotesCheckpoints();

    const auto all_host_state_clean = [&](const ContentHash& hash) {
        for (const std::size_t g : state_groups) {
            const CacheKey skey{.group_id = store_.Groups()[g].Id(), .content_hash = hash, .page_offset = 0};
            const auto host = store_.Groups()[g].Index().InspectResidency(*host_pool, skey);
            if (!host.present) continue;
            if (host.pinned || (!host.has_disk_peer && !(demotes_checkpoints && host.demoted))) {
                return false;
            }
        }
        return true;
    };

    const auto check_disk_saturation =
        [&](std::unordered_set<std::int32_t> counted_disk_clean_parents) -> CleanReserveReport {
        bool disk_has_free = disk_pool->NumEmptyLcmBlocks() > 0;
        if (!disk_has_free) {
            for (const auto& group : store_.Groups()) {
                if (disk_pool->NumFreeSlots(group.Id()) > 0) {
                    disk_has_free = true;
                    break;
                }
            }
        }
        if (disk_has_free || counted_disk_clean_parents.empty()) {
            return {.meets_target = false,
                    .disk_saturated = false,
                    .counted_disk_clean_parents = std::move(counted_disk_clean_parents)};
        }
        bool any_non_reserve_victim = false;
        bool any_unpinned_reserve_disk = false;
        std::int64_t indexed_disk_entries = 0;
        for (const auto& group : store_.Groups()) {
            const bool keep_going =
                group.Index().ForEachEntryUntil(*disk_pool, [&](const CacheKey& key, const auto& dentry) {
                    ++indexed_disk_entries;
                    if (dentry.pinned) return true;
                    const auto hentry = group.Index().Inspect(*host_pool, key);
                    if (!hentry || !counted_disk_clean_parents.contains(hentry->location.lcm_block_id)) {
                        any_non_reserve_victim = true;
                        return false;
                    }
                    any_unpinned_reserve_disk = true;
                    return true;
                });
            if (!keep_going) break;
        }
        const bool saturated = !any_non_reserve_victim && indexed_disk_entries >= disk_pool->NumOccupiedSlots() &&
                               any_unpinned_reserve_disk;
        return {.meets_target = false,
                .disk_saturated = saturated,
                .counted_disk_clean_parents = std::move(counted_disk_clean_parents)};
    };

    // Fast path for GDS: iterate ONLY compact DiskCommonParents per group with O(1)
    // PinnedInParent check — zero O(NumLcmBlocks) scans and zero arena zeroing!
    if (store_.UsesGds()) {
        std::int32_t clean_parents = 0;
        std::vector<std::int32_t> clean_parent_ids;
        for (const std::size_t gi : group_order) {
            const auto& group = store_.Groups()[gi];
            const std::span<const std::int32_t> active_parents = group.Index().DiskCommonParents(*host_pool);
            if (active_parents.empty()) continue;
            const std::span<const std::int32_t> disk_by_parent = group.Index().DiskCommonByParent(*host_pool);
            const bool is_state = store_.GroupIsState(group.Id());
            const bool check_multi_state = is_state && multi_state;
            for (const std::int32_t lcm_id : active_parents) {
                const auto idx = static_cast<std::size_t>(lcm_id);
                const std::int32_t occ = host_pool->OccupiedCount(lcm_id);
                if (occ <= 0 || disk_by_parent[idx] < occ) continue;
                if (group.Index().PinnedInParent(*host_pool, lcm_id) > 0) continue;
                if (check_multi_state) {
                    const bool all_ok = group.Index().ForEachParentEntryWithBoundary(
                        *host_pool, lcm_id,
                        [&](const CacheKey& key, CacheBlockLocation, bool pinned, const BoundaryTree::Node*) {
                            if (pinned) return false;
                            return all_host_state_clean(key.content_hash);
                        });
                    if (!all_ok) continue;
                }
                clean_parent_ids.push_back(lcm_id);
                if (empty_parents + ++clean_parents >= target_parents) {
                    return {.meets_target = true, .disk_saturated = false};
                }
            }
        }
        std::unordered_set<std::int32_t> counted;
        counted.reserve(clean_parent_ids.size());
        for (const std::int32_t lcm_id : clean_parent_ids) counted.insert(lcm_id);
        return check_disk_saturation(std::move(counted));
    }

    // Reuse the monotonic arena backing buffer across LRU CleanReserveStatus calls
    // so large BoundaryTrees avoid repeated glibc mmap/munmap page faults.
    const std::size_t reserve_nodes = std::min<std::size_t>(store_.Boundaries().Size() / 4 + 64, 4096);
    const std::size_t desired_scratch =
        static_cast<std::size_t>(host_pool->NumLcmBlocks() + 1) * 8 + reserve_nodes * 32 + 64 * 1024;
    if (clean_reserve_scratch_.size() < desired_scratch) {
        clean_reserve_scratch_.resize(desired_scratch);
    }
    std::pmr::monotonic_buffer_resource arena{clean_reserve_scratch_.data(), clean_reserve_scratch_.size()};

    const auto parent_slots = static_cast<std::size_t>(host_pool->NumLcmBlocks()) + 1;
    std::pmr::vector<std::int32_t> clean_slots(parent_slots, 0, &arena);
    std::pmr::vector<std::uint8_t> dirty_parent(parent_slots, 0, &arena);
    std::pmr::vector<std::uint8_t> parent_has_disk_entry(parent_slots, 0, &arena);
    std::int32_t clean_parents = 0;
    const auto record_clean_location = [&](CacheBlockLocation loc, bool backed_by_disk) {
        const auto idx = static_cast<std::size_t>(loc.lcm_block_id);
        if (backed_by_disk) parent_has_disk_entry[idx] = 1;
        if (++clean_slots[idx] == host_pool->OccupiedCount(loc.lcm_block_id)) {
            ++clean_parents;
            return empty_parents + clean_parents >= target_parents;
        }
        return false;
    };

    const auto all_host_state_demoted = [&](const ContentHash& hash) {
        bool any = false;
        for (const std::size_t g : state_groups) {
            const CacheKey skey{.group_id = store_.Groups()[g].Id(), .content_hash = hash, .page_offset = 0};
            const auto host = store_.Groups()[g].Index().InspectResidency(*host_pool, skey);
            if (!host.present) continue;
            any = true;
            if (host.pinned || !(demotes_checkpoints && host.demoted)) return false;
        }
        return any;
    };

    {
        // Single arena-backed flat hash map packing subtree/segment clean and
        // evictable states into 1 byte per node (eliminating 4 separate
        // std::unordered_maps and per-node heap churn). BoundaryTree::Node O(1)
        // pin and Disk-pair counts avoid per-group hash lookups on clean chains.
        constexpr std::uint8_t kSubtreeCleanKnown = 1u << 0;
        constexpr std::uint8_t kSubtreeClean = 1u << 1;
        constexpr std::uint8_t kSegmentCleanKnown = 1u << 2;
        constexpr std::uint8_t kSegmentClean = 1u << 3;
        constexpr std::uint8_t kSubtreeEvictKnown = 1u << 4;
        constexpr std::uint8_t kSubtreeEvict = 1u << 5;
        constexpr std::uint8_t kDemotedEvictKnown = 1u << 6;
        constexpr std::uint8_t kDemotedEvict = 1u << 7;

        FlatHashMap<const BoundaryTree::Node*, std::uint8_t> node_cache{&arena};
        if (reserve_nodes > 16) {
            node_cache.reserve(reserve_nodes);
        }
        std::vector<const BoundaryTree::Node*> climb_path;

        const auto set_flag = [&](const BoundaryTree::Node* node, std::uint8_t known_bit, std::uint8_t val_bit,
                                  bool value) {
            std::uint8_t& bits = node_cache[node];
            bits = static_cast<std::uint8_t>((bits & ~val_bit) | known_bit | (value ? val_bit : 0));
        };

        const auto node_covered_by_device = [&](const BoundaryTree::Node& node) {
            return node.OnDevice() && (store_.NumStateGroups() == 0 || node.HasCheckpoint(BoundaryTree::kDevice)) &&
                   store_.DeviceBoundaryComplete(node);
        };
        const auto node_self_clean = [&](const BoundaryTree::Node& node) {
            if (node.PendingHostStores() > 0 || node.PinnedHostEntries() > 0) return false;
            const std::int32_t host_entries = node.Entries(BoundaryTree::kHost);
            if (host_entries == 0 || node.DiskHostPairs() == host_entries) return true;
            const bool dead_tail = node.tail_tokens > 0 && !store_.Boundaries().Tails().Contains(node.hash);
            if (dead_tail) return true;
            const bool device_covered = node_covered_by_device(node);
            if (device_covered && node.StateEntries(BoundaryTree::kHost) == 0) return true;
            if (!device_covered && node.Entries(BoundaryTree::kHost) - node.StateEntries(BoundaryTree::kHost) >
                                       node.Entries(BoundaryTree::kDisk) - node.StateEntries(BoundaryTree::kDisk)) {
                return false;
            }
            bool clean = true;
            std::int32_t found_host = 0;
            store_.ForEachBoundaryKey(
                CacheKey{.content_hash = node.hash}, node.tail_tokens, [&](std::size_t g, const CacheKey& bkey) {
                    if (!clean || found_host == host_entries) return;
                    if (store_.GroupIsState(g) && node.StateEntries(BoundaryTree::kHost) == 0) return;
                    const auto res = store_.Groups()[g].Index().InspectResidency(*host_pool, bkey);
                    if (!res.present) return;
                    ++found_host;
                    if (res.pinned) {
                        clean = false;
                        return;
                    }
                    if (res.has_disk_peer) return;
                    if (store_.GroupIsState(g)) {
                        if (!(demotes_checkpoints && res.demoted)) clean = false;
                    } else if (!device_covered) {
                        clean = false;
                    }
                });
            return clean;
        };
        const auto subtree_clean = [&](const BoundaryTree::Node* root) -> bool {
            if (root == nullptr) return false;
            if (const auto* it = node_cache.Find(root); it != nullptr && (*it & kSubtreeCleanKnown) != 0) {
                return (*it & kSubtreeClean) != 0;
            }
            struct Frame {
                const BoundaryTree::Node* node;
                const BoundaryTree::Node* next_child;
                bool clean;
            };
            std::vector<Frame> stack;
            stack.push_back(Frame{root, root->first_child, node_self_clean(*root)});
            while (!stack.empty()) {
                Frame& top = stack.back();
                if (!top.clean) {
                    set_flag(top.node, kSubtreeCleanKnown, kSubtreeClean, false);
                    stack.pop_back();
                    if (!stack.empty()) stack.back().clean = false;
                    continue;
                }
                if (const BoundaryTree::Node* child = top.next_child) {
                    top.next_child = child->next_sibling;
                    if (!child->OnHost()) continue;
                    if (const auto* it = node_cache.Find(child); it != nullptr && (*it & kSubtreeCleanKnown) != 0) {
                        if ((*it & kSubtreeClean) == 0) top.clean = false;
                        continue;
                    }
                    stack.push_back(Frame{child, child->first_child, node_self_clean(*child)});
                    continue;
                }
                set_flag(top.node, kSubtreeCleanKnown, kSubtreeClean, true);
                stack.pop_back();
            }
            const auto* result = node_cache.Find(root);
            return result != nullptr && (*result & kSubtreeClean) != 0;
        };

        const auto subtree_unpinned_and_settled = [&](const BoundaryTree::Node* root) -> bool {
            if (root == nullptr) return false;
            if (const auto* it = node_cache.Find(root); it != nullptr && (*it & kSubtreeEvictKnown) != 0) {
                return (*it & kSubtreeEvict) != 0;
            }
            struct Frame {
                const BoundaryTree::Node* node;
                const BoundaryTree::Node* next_child;
                bool ok;
            };
            const auto node_ok = [&](const BoundaryTree::Node& n) {
                return n.PendingHostStores() == 0 && n.PinnedHostEntries() == 0;
            };
            std::vector<Frame> stack;
            stack.push_back(Frame{root, root->first_child, node_ok(*root)});
            while (!stack.empty()) {
                Frame& top = stack.back();
                if (!top.ok) {
                    set_flag(top.node, kSubtreeEvictKnown, kSubtreeEvict, false);
                    stack.pop_back();
                    if (!stack.empty()) stack.back().ok = false;
                    continue;
                }
                if (const BoundaryTree::Node* child = top.next_child) {
                    top.next_child = child->next_sibling;
                    if (!child->OnHost()) continue;
                    if (const auto* it = node_cache.Find(child); it != nullptr && (*it & kSubtreeEvictKnown) != 0) {
                        if ((*it & kSubtreeEvict) == 0) top.ok = false;
                        continue;
                    }
                    stack.push_back(Frame{child, child->first_child, node_ok(*child)});
                    continue;
                }
                set_flag(top.node, kSubtreeEvictKnown, kSubtreeEvict, true);
                stack.pop_back();
            }
            const auto* result = node_cache.Find(root);
            return result != nullptr && (*result & kSubtreeEvict) != 0;
        };

        const auto exclusive_unpinned_parent = [&](const BoundaryTree::Node* node) -> bool {
            return node->parent != nullptr && node->parent->OnHost() && node->parent->PendingHostStores() == 0 &&
                   node->parent->checkpoint_boundaries_in_subtree[BoundaryTree::kHost] ==
                       node->checkpoint_boundaries_in_subtree[BoundaryTree::kHost] &&
                   node->parent->checkpoint_boundaries_in_subtree[BoundaryTree::kDevice] ==
                       node->checkpoint_boundaries_in_subtree[BoundaryTree::kDevice] &&
                   node->parent->PinnedHostEntries() == 0;
        };

        const auto segment_clean = [&](const BoundaryTree::Node* node) -> bool {
            // Match planHostSegments' upward climb: with State groups, evicting
            // a segment also sweeps exclusive Host ancestors serving no other
            // Host or Device checkpoint. Abort immediately on the first dirty
            // exclusive ancestor and memoize linear chains on the way up.
            if (const auto* it = node_cache.Find(node); it != nullptr && (*it & kSegmentCleanKnown) != 0) {
                return (*it & kSegmentClean) != 0;
            }
            if (store_.NumStateGroups() == 0) {
                const bool ok =
                    (node->parent == nullptr || node->parent->PendingHostStores() == 0) && subtree_clean(node);
                set_flag(node, kSegmentCleanKnown, kSegmentClean, ok);
                return ok;
            }
            if (!subtree_clean(node)) {
                set_flag(node, kSegmentCleanKnown, kSegmentClean, false);
                return false;
            }
            const BoundaryTree::Node* top = node;
            climb_path.clear();
            while (exclusive_unpinned_parent(top)) {
                const BoundaryTree::Node* parent = top->parent;
                if (parent->children_on_host > 1 || climb_path.size() % 8 == 0) {
                    if (const auto* it = node_cache.Find(parent); it != nullptr && (*it & kSegmentCleanKnown) != 0) {
                        const bool ok = (*it & kSegmentClean) != 0;
                        climb_path.push_back(top);
                        for (std::size_t i = 0; i < climb_path.size(); ++i) {
                            if (i == 0 || i + 1 == climb_path.size() || (i % 8) == 0 ||
                                climb_path[i]->children_on_host > 1) {
                                set_flag(climb_path[i], kSegmentCleanKnown, kSegmentClean, ok);
                            }
                        }
                        return ok;
                    }
                }
                if (!node_self_clean(*parent)) {
                    set_flag(parent, kSubtreeCleanKnown, kSubtreeClean, false);
                    climb_path.push_back(top);
                    for (std::size_t i = 0; i < climb_path.size(); ++i) {
                        if (i == 0 || i + 1 == climb_path.size() || (i % 8) == 0 ||
                            climb_path[i]->children_on_host > 1) {
                            set_flag(climb_path[i], kSegmentCleanKnown, kSegmentClean, false);
                        }
                    }
                    return false;
                }
                if (parent->children_on_host > 1) {
                    // Temporarily mark `top` clean so subtree_clean(parent)
                    // skips the branch we already verified.
                    set_flag(top, kSubtreeCleanKnown, kSubtreeClean, true);
                    if (!subtree_clean(parent)) {
                        climb_path.push_back(top);
                        for (std::size_t i = 0; i < climb_path.size(); ++i) {
                            if (i == 0 || i + 1 == climb_path.size() || (i % 8) == 0 ||
                                climb_path[i]->children_on_host > 1) {
                                set_flag(climb_path[i], kSegmentCleanKnown, kSegmentClean, false);
                            }
                        }
                        return false;
                    }
                }
                climb_path.push_back(top);
                top = parent;
            }
            const bool ok = (top->parent == nullptr || top->parent->PendingHostStores() == 0);
            climb_path.push_back(top);
            for (std::size_t i = 0; i < climb_path.size(); ++i) {
                if (i == 0 || i + 1 == climb_path.size() || (i % 8) == 0 || climb_path[i]->children_on_host > 1) {
                    set_flag(climb_path[i], kSegmentCleanKnown, kSegmentClean, ok);
                }
            }
            return ok;
        };

        // In planHostSegments, a demoted State checkpoint ranks in
        // VictimClass::kDemoted (evicted ahead of VictimClass::kClean without
        // requiring Disk copies of its exclusive segment), provided the swept
        // segment has no pinned entries or pending Host stores.
        const auto demoted_segment_evictable = [&](const BoundaryTree::Node* node) -> bool {
            if (const auto* it = node_cache.Find(node); it != nullptr && (*it & kDemotedEvictKnown) != 0) {
                return (*it & kDemotedEvict) != 0;
            }
            if (store_.NumStateGroups() == 0) {
                const bool ok = (node->parent == nullptr || node->parent->PendingHostStores() == 0) &&
                                subtree_unpinned_and_settled(node);
                set_flag(node, kDemotedEvictKnown, kDemotedEvict, ok);
                return ok;
            }
            if (!subtree_unpinned_and_settled(node)) {
                set_flag(node, kDemotedEvictKnown, kDemotedEvict, false);
                return false;
            }
            const BoundaryTree::Node* top = node;
            climb_path.clear();
            while (exclusive_unpinned_parent(top)) {
                const BoundaryTree::Node* parent = top->parent;
                if (const auto* it = node_cache.Find(parent); it != nullptr && (*it & kDemotedEvictKnown) != 0) {
                    const bool ok = (*it & kDemotedEvict) != 0;
                    climb_path.push_back(top);
                    for (const BoundaryTree::Node* visited : climb_path) {
                        set_flag(visited, kDemotedEvictKnown, kDemotedEvict, ok);
                    }
                    return ok;
                }
                if (parent->children_on_host > 1) {
                    set_flag(top, kSubtreeEvictKnown, kSubtreeEvict, true);
                    if (!subtree_unpinned_and_settled(parent)) {
                        climb_path.push_back(top);
                        for (const BoundaryTree::Node* visited : climb_path) {
                            set_flag(visited, kDemotedEvictKnown, kDemotedEvict, false);
                        }
                        return false;
                    }
                }
                climb_path.push_back(top);
                top = parent;
            }
            const bool ok = (top->parent == nullptr || top->parent->PendingHostStores() == 0);
            set_flag(node, kDemotedEvictKnown, kDemotedEvict, ok);
            set_flag(top, kDemotedEvictKnown, kDemotedEvict, ok);
            return ok;
        };

        const bool has_state = store_.NumStateGroups() > 0;
        const std::int32_t num_parents = host_pool->NumLcmBlocks();
        for (const std::size_t gi : group_order) {
            const auto& group = store_.Groups()[gi];
            const bool is_state = store_.GroupIsState(group.Id());
            if (!is_state) {
                if (group.Index().NumDiskCommonEntries(*host_pool) == 0) continue;
                const std::span<const std::int32_t> disk_by_parent = group.Index().DiskCommonByParent(*host_pool);
                const BoundaryTree::Node* prev_clean_node = nullptr;
                for (std::int32_t lcm_id = 1; lcm_id <= num_parents; ++lcm_id) {
                    const auto idx = static_cast<std::size_t>(lcm_id);
                    const std::int32_t disk_cnt = disk_by_parent[idx];
                    if (disk_cnt == 0) continue;
                    const std::int32_t occ = host_pool->OccupiedCount(lcm_id);
                    if (occ <= 0 || disk_cnt < occ) {
                        dirty_parent[idx] = 1;
                        continue;
                    }
                    const bool all_ok = group.Index().ForEachParentEntryWithBoundary(
                        *host_pool, lcm_id,
                        [&](const CacheKey& key, CacheBlockLocation, bool pinned, const BoundaryTree::Node* node) {
                            if (pinned) return false;
                            const BoundaryTree::Node* resolved =
                                node != nullptr ? node : store_.Boundaries().Find(key.content_hash);
                            if (resolved == nullptr) return false;
                            // Consecutive slots in a packed KV parent usually
                            // belong to the same exclusive chain: if this node
                            // climbs straight through `prev_clean_node` (or
                            // vice versa), it shares the exact same clean top.
                            if (prev_clean_node != nullptr &&
                                (resolved == prev_clean_node ||
                                 (has_state &&
                                  ((resolved->parent == prev_clean_node && exclusive_unpinned_parent(resolved)) ||
                                   (prev_clean_node->parent == resolved &&
                                    exclusive_unpinned_parent(prev_clean_node)))))) {
                                prev_clean_node = resolved;
                                return true;
                            }
                            if (!segment_clean(resolved)) return false;
                            prev_clean_node = resolved;
                            return true;
                        });
                    if (!all_ok) {
                        dirty_parent[idx] = 1;
                        continue;
                    }
                    clean_slots[idx] = occ;
                    parent_has_disk_entry[idx] = 1;
                    if (empty_parents + ++clean_parents >= target_parents) {
                        return {.meets_target = true, .disk_saturated = false};
                    }
                }
            } else {
                bool met = false;
                group.Index().ForEachEntryResidencyWithBoundary(
                    *host_pool, [&](const CacheKey& key, CacheBlockLocation loc,
                                    PrefixCacheIndex::ResidencySnapshot res, const BoundaryTree::Node* node) {
                        const auto idx = static_cast<std::size_t>(loc.lcm_block_id);
                        if (met || dirty_parent[idx]) return;
                        if (res.pinned) {
                            dirty_parent[idx] = 1;
                            return;
                        }
                        const bool on_disk = res.has_disk_peer;
                        const bool demoted_state = !on_disk && demotes_checkpoints && res.demoted;
                        if (!on_disk && !demoted_state) {
                            dirty_parent[idx] = 1;
                            return;
                        }
                        const BoundaryTree::Node* resolved =
                            node != nullptr ? node : store_.Boundaries().Find(key.content_hash);
                        if (resolved == nullptr) {
                            dirty_parent[idx] = 1;
                            return;
                        }
                        const bool independent_ckpt =
                            resolved->checkpoint_boundaries_in_subtree[BoundaryTree::kHost] >= 2 ||
                            resolved->checkpoint_boundaries_in_subtree[BoundaryTree::kDevice] > 0;
                        bool clean = false;
                        if (on_disk) {
                            clean = (!multi_state || all_host_state_clean(key.content_hash)) &&
                                    (independent_ckpt || segment_clean(resolved));
                        } else {
                            clean = (!multi_state || all_host_state_demoted(key.content_hash)) &&
                                    (independent_ckpt || demoted_segment_evictable(resolved));
                        }
                        if (!clean) {
                            dirty_parent[idx] = 1;
                            return;
                        }
                        if (record_clean_location(loc, /*backed_by_disk=*/on_disk)) met = true;
                    });
                if (met) return {.meets_target = true, .disk_saturated = false};
            }
        }
    }

    std::unordered_set<std::int32_t> counted_disk_clean_parents;
    for (std::int32_t lcm_id = 1; lcm_id <= host_pool->NumLcmBlocks(); ++lcm_id) {
        const auto idx = static_cast<std::size_t>(lcm_id);
        const std::int32_t occ = host_pool->OccupiedCount(lcm_id);
        if (!dirty_parent[idx] && parent_has_disk_entry[idx] && occ > 0 && clean_slots[idx] == occ) {
            counted_disk_clean_parents.insert(lcm_id);
        }
    }
    return check_disk_saturation(std::move(counted_disk_clean_parents));
}

HostCache::HostAllocationBatch HostCache::AcquireHostSegments(std::span<const std::uint32_t> group_ids,
                                                              std::span<const std::int32_t> buckets,
                                                              std::span<const HostSegmentRows> segments) {
    return acquireHostPlacement(planHostSegments(group_ids, buckets, segments), group_ids, buckets, segments);
}

HostCache::HostAllocationBatch HostCache::acquireHostPlacement(const HostPlacementPlan& plan,
                                                               std::span<const std::uint32_t> group_ids,
                                                               std::span<const std::int32_t> buckets,
                                                               std::span<const HostSegmentRows> segments) {
    for (const auto& [node, block] : plan.discovered_host_state_pins) {
        store_.Boundaries().SuspendHostStateSegment(*node, *block);
    }
    if (plan.tiered) {
        const auto victims = TieredVictims(plan.tiered, std::pmr::get_default_resource());
        FatalCheck(evictor_
                       .EvictPlanned(victims, false,
                                     CacheEvictor::VictimReasons{
                                         .victim = &CacheEvictor::DeviceEvictionStats::admission,
                                         .stranded_suffix = &CacheEvictor::DeviceEvictionStats::stranded_suffix,
                                         .request_reclaim = &CacheEvictor::DeviceEvictionStats::request_reclaim})
                       .empty(),
                   "a joint Host plan cannot reclaim live Device owners");
    }
    // Evict, then allocate: the fit holds once the victims are gone.
    BlockPool& host = *store_.HostPool();
    constexpr std::size_t kPrefetchDistance = 8;
    for (std::size_t i = 0; i < plan.victims.size(); ++i) {
        const auto& [group_id, location, reason] = plan.victims[i];
        if (plan.victims.size() - i > 2 * kPrefetchDistance) {
            const auto& future = plan.victims[i + 2 * kPrefetchDistance];
            host.PrefetchRelease(future.location);
            store_.Groups()[future.group_id].Index().PrefetchEvictions(host, /*slot=*/&future.location,
                                                                       /*entry=*/nullptr, /*removal=*/nullptr);
        }
        if (plan.victims.size() - i > kPrefetchDistance) {
            const auto& future = plan.victims[i + kPrefetchDistance];
            store_.Groups()[future.group_id].Index().PrefetchEvictions(host, /*slot=*/nullptr,
                                                                       /*entry=*/&future.location,
                                                                       /*removal=*/nullptr);
        }
        if (plan.victims.size() - i > kPrefetchDistance / 2) {
            const auto& future = plan.victims[i + kPrefetchDistance / 2];
            store_.Groups()[future.group_id].Index().PrefetchEvictions(host, /*slot=*/nullptr, /*entry=*/nullptr,
                                                                       /*removal=*/&future.location);
        }
        // A checkpoint takes the other State groups' at its hash along.
        if (store_.Groups()[group_id].Index().Contains(host, location)) {
            FatalCheck(evictor_.EvictHostCachedBlock(group_id, location, reason),
                       "a planned Host victim became pinned");
        }
        FatalCheck(!host.IsOccupied(location), "a planned Host victim's block is still occupied");
    }
    HostAllocationBatch batch;
    batch.blocks.resize(group_ids.size());
    batch.stats.requested = group_ids.size();
    const std::size_t num_placed_rows = plan.num_placed == 0 ? 0 : segments[plan.num_placed - 1].past_end_row;
    for (std::uint32_t group_id = 0; group_id < store_.Groups().size(); ++group_id) {
        std::vector<std::size_t> rows;
        std::vector<std::int32_t> group_buckets;
        for (std::size_t row = 0; row < num_placed_rows; ++row) {
            if (group_ids[row] == group_id) {
                rows.push_back(row);
                group_buckets.push_back(buckets[row]);
            }
        }
        std::vector<CacheBlockRef> blocks = host.AcquireBlocksInBuckets(group_id, group_buckets);
        FatalCheck(blocks.size() == rows.size(), "a planned Host placement did not fit");
        for (std::size_t j = 0; j < rows.size(); ++j) {
            batch.blocks[rows[j]] = std::move(blocks[j]);
        }
    }
    batch.stats.allocated = num_placed_rows;
    batch.stats.unallocated = batch.stats.requested - num_placed_rows;
    return batch;
}

}  // namespace tokenspeed
