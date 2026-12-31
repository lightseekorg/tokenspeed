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

#include <algorithm>
#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <memory_resource>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "cache/core/cache_block_ref.h"
#include "cache/core/cache_types.h"
#include "cache/core/fixed_slot_resource.h"
#include "cache/core/prefetch.h"
#include "cache/prefix/checkpoint_tree.h"
#include "cache/prefix/flat_pointer_index.h"
#include "cache/prefix/prefix_mutation.h"
#include "cache/prefix/subtree_reachability.h"
#include "cache/prefix/tail_table.h"
#include "utils.h"

namespace tokenspeed {

struct CacheCoordinatorTestAccess;

// The tree of published prefix boundaries, shared by every tier: one node per
// content hash some tier indexes or an eviction write-back is bringing to the
// Host, linked to the chain hash of the page before it (a tail to its prior;
// page 0 has none). It answers what the flat per-group indexes cannot: which
// pages a checkpoint boundary (a boundary with a State checkpoint) depends on,
// how many checkpoint boundaries depend on a page, and which Host pages end a
// chain. Walks follow parent pointers and the insertion-ordered child and leaf
// lists, never the map, so mirrored ranks agree. No match reads it.
//
// What a node knows about the indexes comes from what holds it (Hold): every
// entry of a tracked index tier, every eviction write-back on its way to the
// Host and every publication in progress holds the node of its hash. The node
// counts its holders, its presence and checkpoint marks follow from the
// counts, and it leaves the tree with its last holder once no child hangs
// under it, taking its tail hint along. Each change of a State checkpoint's
// residency reaches the checkpoint tree the same way.
class BoundaryTree {
public:
    // Indexes into an array by CacheTier, such as a Node's per-tier fields.
    static constexpr std::size_t kDevice = static_cast<std::size_t>(CacheTier::kDevice);
    static constexpr std::size_t kHost = static_cast<std::size_t>(CacheTier::kHost);
    static constexpr std::size_t kDisk = static_cast<std::size_t>(CacheTier::kDisk);
    static constexpr std::array<std::size_t, kNumCacheTiers> kTiers{kDevice, kHost, kDisk};

    // The coordinator's geometry and policy, fixed for its lifetime.
    struct Config {
        // P: the tokens of one prefix page.
        std::int32_t prefix_granularity;
        // The blocks one page holds across the prefix-closed groups: the
        // Device holds a page whole once it indexes that many of its
        // prefix-closed blocks.
        std::int32_t closed_blocks_per_page;
        // With any State group, a boundary serves a resume only with a
        // checkpoint boundary at or under it; a checkpoint is complete on a
        // tier when every State group holds it there.
        std::int32_t num_state_groups;
        // A prefix-closed group exists: a page no such group holds on either
        // tier is then a gap, at and under which nothing resumes.
        bool has_prefix_closed_groups;
        // A Host tier exists.
        bool has_host_tier;
        // A Disk tier exists (docs/rfcs/0006-disk-tier.md).
        bool has_disk_tier;
        // Queue the nodes that may have died for the coordinator's collection
        // (write_back_evictions).
        bool queue_dead_candidates;
        // Maintain per-bucket aged Host State orders (checkpoint_retention_requests > 0).
        bool checkpoint_retention_enabled;
    };

    // What an index entry stands for in its node: its tier and the kind of its
    // group.
    struct EntryKind {
        CacheTier tier;
        // A State group's checkpoint.
        bool state;
        // A prefix-closed group's block.
        bool closed;
    };

    struct GroupRouteSummary {
        // Residency bits are indexed by CacheTier. Disk recovery also accepts Host.
        std::vector<std::uint8_t> local_mask;
        std::int32_t dev_prefix{0};
        std::array<std::int32_t, kNumCacheTiers> last_missing{-1, -1, -1};
        std::int32_t sink_last_missing_host{-1};
        std::int32_t sink_last_missing_disk{-1};
    };

    // Full-page coverage extends the parent's summaries with the local page.
    // The child counts carry routes that continue through this boundary.
    struct RouteSummary {
        std::vector<GroupRouteSummary> groups;
        std::int32_t boundary_tokens{0};
        // Pack the route flags so the segment iterator fits without growing every node.
        bool full_chain : 1 {false};
        bool history_on_host_or_disk : 1 {false};
        bool endpoint_ram : 1 {false};
        bool endpoint_disk : 1 {false};
        bool ram_route : 1 {false};
        bool disk_route : 1 {false};
        std::size_t ram_children{0};
        std::size_t disk_children{0};

        void ChangeChildRoutes(bool old_ram, bool old_disk, bool new_ram, bool new_disk) noexcept {
            FatalCheck(ram_children >= old_ram && disk_children >= old_disk, "a route child was not counted");
            ram_children = ram_children - old_ram + new_ram;
            disk_children = disk_children - old_disk + new_disk;
        }
    };

    class Hold;

    struct Node;
    // All cached groups are prefix-closed. Without a reclaim, the first
    // block of a boundary in eviction order decides its entire subtree.
    // The rank fields common to all such blocks drop out of evictionKey.
    struct DeviceRank {
        std::uint64_t last_access_epoch{0};
        std::int32_t position_rank{0};
        std::uint32_t group_id{0};
        std::int32_t lcm_block_id{0};
        std::int32_t slot_index{0};

        auto operator<=>(const DeviceRank&) const noexcept = default;
    };
    struct DeviceMember {
        const CacheBlockRef* block{nullptr};
        const std::uint64_t* epoch{nullptr};
        std::int32_t position_rank{0};
        std::uint32_t group_id{0};
        std::int32_t page_offset{0};

        DeviceRank Rank() const noexcept {
            const auto location = (*block)->Location();
            return DeviceRank{
                .last_access_epoch = *epoch,
                .position_rank = position_rank,
                .group_id = group_id,
                .lcm_block_id = location.lcm_block_id,
                .slot_index = location.slot_index,
            };
        }
    };
    // Keep the blocking reference with the rank so skipping a pinned root
    // needs neither a separate allocation nor a lookup through the node.
    struct DeviceSegment {
        const Node* node{nullptr};
        const CacheBlockRef* pinned_block{nullptr};
        std::pmr::vector<DeviceMember> members;

        const CacheBlockRef* LivePin() const noexcept {
            return pinned_block && !pinned_block->unique() ? pinned_block : nullptr;
        }
    };
    using DeviceOrder = std::pmr::map<DeviceRank, DeviceSegment>;

    // Host State checkpoints partitioned by exact Host-segment victim bucket
    // (demoted, Disk-clean, tail, aligned) so `HostCache::planHostSegments`
    // pulls only the lowest-ranked Host checkpoints instead of scanning every
    // Host State entry. Keeping the demoted sub-buckets separate lets a
    // runtime toggle of checkpoint demotion map each bucket to one fixed
    // VictimClass without reindexing.
    enum class HostStateBucket : std::uint8_t {
        kDemotedClean = 0,
        kDemotedTail = 1,
        kDemotedAligned = 2,
        kClean = 3,
        kTail = 4,
        kAligned = 5,
    };
    static constexpr std::size_t kNumHostStateBuckets = 6;

    struct HostStateKey {
        std::uint64_t state_epoch{0};
        std::int32_t boundary_tokens{0};
        std::int32_t first_lcm_block_id{0};
        std::int32_t first_slot_index{0};
        std::uint8_t slru_tier{0};

        [[gnu::always_inline]] constexpr std::strong_ordering operator<=>(const HostStateKey& other) const noexcept {
            if (slru_tier != other.slru_tier) [[unlikely]]
                return slru_tier <=> other.slru_tier;
            if (const auto cmp = state_epoch <=> other.state_epoch; cmp != 0) return cmp;
            if (const auto cmp = boundary_tokens <=> other.boundary_tokens; cmp != 0) return cmp;
            if (const auto cmp = first_lcm_block_id <=> other.first_lcm_block_id; cmp != 0) return cmp;
            return first_slot_index <=> other.first_slot_index;
        }
        [[gnu::always_inline]] constexpr bool operator==(const HostStateKey&) const noexcept = default;
    };
    static_assert(sizeof(HostStateKey) == 24);

    // Cutoff-independent aged rank inside one HostStateBucket: SLRU tier first,
    // then deeper distance (`-aged_distance`), older State epoch, and location
    // tie-breaks.
    struct AgedHostStateKey {
        std::uint64_t state_epoch{0};
        std::int32_t neg_aged_distance{0};
        std::int32_t boundary_tokens{0};
        std::int32_t first_lcm_block_id{0};
        std::int32_t first_slot_index{0};
        std::uint8_t slru_tier{0};

        [[gnu::always_inline]] constexpr std::strong_ordering operator<=>(
            const AgedHostStateKey& other) const noexcept {
            if (slru_tier != other.slru_tier) [[unlikely]]
                return slru_tier <=> other.slru_tier;
            if (const auto cmp = neg_aged_distance <=> other.neg_aged_distance; cmp != 0) return cmp;
            if (const auto cmp = state_epoch <=> other.state_epoch; cmp != 0) return cmp;
            if (const auto cmp = boundary_tokens <=> other.boundary_tokens; cmp != 0) return cmp;
            if (const auto cmp = first_lcm_block_id <=> other.first_lcm_block_id; cmp != 0) return cmp;
            return first_slot_index <=> other.first_slot_index;
        }
        [[gnu::always_inline]] constexpr bool operator==(const AgedHostStateKey&) const noexcept = default;
    };
    static_assert(sizeof(AgedHostStateKey) == 32);

    struct HostStateMember {
        const CacheBlockRef* block{nullptr};
        const std::uint64_t* epoch{nullptr};
        const bool* demoted{nullptr};
        const std::uint8_t* slru_tier{nullptr};
        std::uint32_t group_id{0};
        bool on_disk{false};
    };

    using HostStateOrder = std::pmr::map<HostStateKey, Node*>;
    using AgedHostStateOrder = std::pmr::map<AgedHostStateKey, Node*>;

    struct HostStateState {
        HostStateState(Node& owner, std::pmr::memory_resource* resource) noexcept : node{&owner}, members{resource} {}
        HostStateState(const HostStateState&) = delete;
        HostStateState& operator=(const HostStateState&) = delete;

        Node* node{nullptr};
        std::pmr::vector<HostStateMember> members;
        HostStateBucket bucket{HostStateBucket::kAligned};
        HostStateOrder::iterator position{};
        std::int32_t aged_distance{0};
        AgedHostStateOrder::iterator aged_position{};
        // Wrapped in std::optional so suspending/clearing uses move-construction
        // and destruction (std::pmr::polymorphic_allocator is non-assignable,
        // which disables node_type::operator= on libc++).
        std::optional<HostStateOrder::node_type> suspended_node;
        std::optional<AgedHostStateOrder::node_type> suspended_aged_node;
        const CacheBlockRef* suspended_pin_block{nullptr};
        Node* prev_dead_host_state{nullptr};
        Node* next_dead_host_state{nullptr};
        Node* prev_host_device_ckpt{nullptr};
        Node* next_host_device_ckpt{nullptr};
        std::uint64_t indexed_tail_epoch{0};
        Node* prev_host_tail_in_epoch{nullptr};
        Node* next_host_tail_in_epoch{nullptr};
        std::pmr::list<HostStateState>::iterator storage_it{};
        // Declared last so destruction cancels any unique-owner observation
        // before the order handles or member pointers go away.
        CacheBlockUniqueObserver pin_observer;
    };

    struct Node {
        Node(const ContentHash& hash, BoundaryTree& tree)
            : hash{hash},
              device_segment_{tree.device_ranking_ ? tree.device_ranking_->order.end() : DeviceOrder::iterator{}},
              tree_{&tree} {}

        // Some group indexes this hash on the Device tier.
        bool OnDevice() const noexcept { return entries_[kDevice] > 0; }
        // Some group indexes this hash on the Host tier, or a store is
        // bringing one there.
        bool OnHost() const noexcept { return entries_[kHost] > 0 || pending_stores_ > 0; }
        // Some group indexes this hash on the Disk tier.
        bool OnDisk() const noexcept { return entries_[kDisk] > 0; }
        // Some State group holds this boundary's checkpoint on `tier` (on the
        // Host, also one on its way there).
        bool HasCheckpoint(std::size_t tier) const noexcept {
            return state_entries_[tier] > 0 || (tier == kHost && pending_checkpoint_stores_ > 0);
        }
        // Whether a checkpoint boundary is at or under this node on any tier.
        bool HasCheckpointBoundaryInSubtree() const noexcept {
            return std::ranges::any_of(checkpoint_boundaries_in_subtree, [](std::int32_t count) { return count > 0; });
        }
        // Local checkpoint predicates across tier unions.
        bool HasAnyCheckpoint() const noexcept {
            return HasCheckpoint(kDevice) || HasCheckpoint(kHost) || HasCheckpoint(kDisk);
        }
        bool HasLowerCheckpoint() const noexcept { return HasCheckpoint(kHost) || HasCheckpoint(kDisk); }
        bool HasHostCheckpoint() const noexcept { return HasCheckpoint(kHost); }
        // GDS-only subtree reachability tracked via Boolean OR + direct-child counts
        // (zeroed and unmaintained when BoundaryTree::GdsEnabled() is false):
        //   HasXInSubtree(u) = SelfX(u) || ChildrenWithX(u) > 0.
        std::int32_t ChildrenWithAnyCkpt() const noexcept { return children_with_any_ckpt; }
        std::int32_t ChildrenWithLowerCkpt() const noexcept { return children_with_lower_ckpt; }
        std::int32_t ChildrenWithHostCkpt() const noexcept { return children_with_host_ckpt; }
        std::int32_t ChildrenWithDevCkpt() const noexcept { return children_with_dev_ckpt; }
        bool HasAnyCkptInSubtree() const noexcept { return HasAnyCheckpoint() || children_with_any_ckpt > 0; }
        bool HasLowerCkptInSubtree() const noexcept { return HasLowerCheckpoint() || children_with_lower_ckpt > 0; }
        bool HasHostCkptInSubtree() const noexcept { return HasCheckpoint(kHost) || children_with_host_ckpt > 0; }
        bool IsDeviceCheckpointNode() const noexcept { return OnDevice() && HasAnyCkptInSubtree(); }
        bool HasDevCkptInSubtree() const noexcept { return IsDeviceCheckpointNode() || children_with_dev_ckpt > 0; }
        // Whether every State checkpoint in this node's subtree lives only on
        // Disk (none left on Device or Host). Any resume at or under this node
        // therefore requires Disk I/O even if History blocks remain on RAM.
        bool IsStateDiskOnly() const noexcept {
            return checkpoint_boundaries_in_subtree[kDevice] == 0 && checkpoint_boundaries_in_subtree[kHost] == 0 &&
                   checkpoint_boundaries_in_subtree[kDisk] > 0;
        }
        // Whether a strict descendant holds a Device or Host checkpoint (so a
        // Disk-only superseded checkpoint at this node does not block RAM
        // visibility of deeper hot prefixes).
        bool HasRamCheckpointInProperSubtree() const noexcept {
            const std::int32_t self_ram = (HasCheckpoint(kDevice) ? 1 : 0) + (HasCheckpoint(kHost) ? 1 : 0);
            return checkpoint_boundaries_in_subtree[kDevice] + checkpoint_boundaries_in_subtree[kHost] > self_ram;
        }
        // Coarse checkpoint residency notification for observers.
        bool MaybeStateDiskOnly() const noexcept {
            return IsStateDiskOnly() ||
                   (!HasRamCheckpointInProperSubtree() && pending_checkpoint_stores_ == 0 && state_entries_[kDisk] > 0);
        }
        // Whether some prefix-closed group indexes a block of this hash on any
        // tier.
        bool HasClosedEntries() const noexcept {
            return std::ranges::any_of(closed_entries_, [](std::int32_t count) { return count > 0; });
        }
        // Some prefix-closed group indexes a block of this hash on both tiers.
        bool HasHostKvDuplicate() const noexcept { return closed_pairs_ > 0; }
        // The entries every group indexes under this hash on `tier`, and those
        // of the State and of the prefix-closed groups among them.
        std::int32_t Entries(std::size_t tier) const noexcept { return entries_[tier]; }
        std::int32_t StateEntries(std::size_t tier) const noexcept { return state_entries_[tier]; }
        std::int32_t ClosedEntries(std::size_t tier) const noexcept { return closed_entries_[tier]; }
        // The prefix-closed blocks of this hash indexed on both tiers.
        std::int32_t ClosedPairs() const noexcept { return closed_pairs_; }
        // Entries of this hash indexed on both Host and Disk.
        std::int32_t DiskHostPairs() const noexcept { return disk_host_pairs_; }
        // Host entries of this hash currently held outside the index.
        std::int32_t PinnedHostEntries() const noexcept { return pinned_host_entries_; }
        // The blocks of this hash an eviction write-back has recorded and not
        // settled yet.
        std::int32_t PendingHostStores() const noexcept { return pending_stores_; }
        std::int32_t PendingCheckpointStores() const noexcept { return pending_checkpoint_stores_; }

        std::span<const DeviceMember> DeviceMembers() const noexcept {
            if (!tree_->device_ranking_ || device_segment_ == tree_->device_ranking_->order.end()) return {};
            return device_segment_->second.members;
        }

        std::span<const HostStateMember> HostStateMembers() const noexcept {
            return host_state_ == nullptr ? std::span<const HostStateMember>{}
                                          : std::span<const HostStateMember>{host_state_->members};
        }
        std::uint64_t LatestStateAccessEpoch() const noexcept { return latest_state_access_epoch_; }
        const Node* NextDeadHostState() const noexcept {
            return host_state_ == nullptr ? nullptr : host_state_->next_dead_host_state;
        }
        const Node* NextHostDeviceCheckpoint() const noexcept {
            return host_state_ == nullptr ? nullptr : host_state_->next_host_device_ckpt;
        }
        const Node* NextHostTailInEpoch() const noexcept {
            return host_state_ == nullptr ? nullptr : host_state_->next_host_tail_in_epoch;
        }
        bool IsHostStateSuspended() const noexcept {
            return host_state_ != nullptr && host_state_->suspended_node.has_value();
        }

        void AttachHostStateMember(HostStateMember member) { tree_->attachHostStateMember(*this, member); }
        void DetachHostStateMember(const CacheBlockRef& block) noexcept { tree_->detachHostStateMember(*this, block); }
        void OnHostStateBlockWillChange(const CacheBlockRef& block) noexcept {
            tree_->onHostStateBlockWillChange(*this, block);
        }
        void OnHostStateMemberChange() noexcept { tree_->onHostStateMemberChange(*this); }
        void SetHostStateMemberOnDisk(std::uint32_t group_id, bool on_disk) noexcept {
            tree_->setHostStateMemberOnDisk(*this, group_id, on_disk);
        }

        // A ranked index entry owns its membership. It borrows the entry's
        // block and epoch until that entry detaches, before its hold is dropped.
        void AttachDeviceMember(DeviceMember member) {
            auto& ranking = *tree_->device_ranking_;
            if (device_segment_ == ranking.order.end()) {
                DeviceSegment segment{.node = this, .members = std::pmr::vector<DeviceMember>{&ranking.memory}};
                segment.members.reserve(static_cast<std::size_t>(tree_->config_.closed_blocks_per_page));
                segment.members.push_back(member);
                auto [it, inserted] = ranking.order.emplace(member.Rank(), std::move(segment));
                FatalCheck(inserted, "a Device block ranks only one boundary");
                device_segment_ = it;
                return;
            }
            auto& members = device_segment_->second.members;
            const auto key = [](const DeviceMember& m) { return std::pair{m.group_id, m.page_offset}; };
            members.insert(std::ranges::lower_bound(members, key(member), {}, key), member);
            if (member.Rank() < device_segment_->first) rekeyDeviceSegment();
        }

        void DetachDeviceMember(const CacheBlockRef& block) noexcept {
            tree_->forgetDevicePins(this);
            auto& members = device_segment_->second.members;
            auto member = std::ranges::find(members, &block, &DeviceMember::block);
            FatalCheck(member != members.end(), "a registered Device block has a boundary member");
            const bool was_first = member->Rank() == device_segment_->first;
            members.erase(member);
            if (members.empty()) {
                auto& ranking = *tree_->device_ranking_;
                if (ranking.hint == device_segment_) ranking.hint = ranking.order.end();
                ranking.order.erase(device_segment_);
                device_segment_ = ranking.order.end();
            } else if (was_first) {
                rekeyDeviceSegment();
            }
        }

        // A non-leading member touched past the current minimum cannot
        // change it. Relocation keeps the epoch, so a moving leader always
        // reaches the full check, as do ties and demotions.
        void OnDeviceMemberChange(std::uint64_t epoch, CacheBlockLocation location) noexcept {
            const DeviceRank& first = device_segment_->first;
            if (epoch > first.last_access_epoch &&
                (location.lcm_block_id != first.lcm_block_id || location.slot_index != first.slot_index)) {
                return;
            }
            rekeyDeviceSegment();
        }

        // The node's key in the tree's index, fixed for its lifetime.
        const ContentHash hash;
        // Null for page 0, and for a node started without a known parent until
        // a publication through its hash links it (LinkPublication).
        Node* parent{nullptr};
        // The children in insertion order, linked through the siblings:
        // appending and unlinking take constant time. Roots use the same
        // sibling links in the tree's root list.
        Node* first_child{nullptr};
        Node* last_child{nullptr};
        Node* prev_sibling{nullptr};
        Node* next_sibling{nullptr};
        // The boundary T in tokens and T mod P (0 for a chain hash); both 0
        // for a node started without a known parent until a publication
        // through its hash gives it its boundary (LinkPublication).
        std::int32_t boundary_tokens{0};
        std::int32_t tail_tokens{0};
        // By CacheTier: how many boundaries in the subtree, this node
        // included, have a checkpoint on that tier (a boundary counts once,
        // however many State groups hold one there).
        std::array<std::int32_t, kNumCacheTiers> checkpoint_boundaries_in_subtree{};
        // Direct-child reachability counts for GDS Boolean-OR subtree trackers.
        std::int32_t children_with_any_ckpt{0};
        std::int32_t children_with_lower_ckpt{0};
        std::int32_t children_with_host_ckpt{0};
        std::int32_t children_with_dev_ckpt{0};
        // Host leaf list pointers (OnHost && children_on_host == 0).
        std::int32_t children_on_host{0};
        Node* prev_host_leaf{nullptr};
        Node* next_host_leaf{nullptr};
        // Disk orphan list pointers (OnDisk && !HasAnyCkptInSubtree()).
        Node* prev_disk_orphan{nullptr};
        Node* next_disk_orphan{nullptr};
        // Accounting only, bit i for cache group i: an eviction write-back
        // published this hash's blocks of that group on the Host before, so
        // copying one again is a recopy.
        std::uint64_t written_back_group_bits{0};
        RouteSummary routes;
        // Checkpointless Host leaf list pointers
        // (OnHost && children_on_host == 0 && checkpoint_boundaries_in_subtree[kHost] == 0).
        Node* prev_checkpointless_host_leaf{nullptr};
        Node* next_checkpointless_host_leaf{nullptr};
        // Device checkpoint list pointers (state_entries_[kDevice] > 0, when
        // Host State ranking is active).
        Node* prev_device_checkpoint{nullptr};
        Node* next_device_checkpoint{nullptr};

    private:
        friend class BoundaryTree;
        friend class Hold;
        friend struct CacheCoordinatorTestAccess;

        void rekeyDeviceSegment() noexcept {
            const auto& members = device_segment_->second.members;
            // Compare the epoch and position before loading the physical
            // locations. Usually only the winning member needs that lookup.
            const DeviceMember* first = &members.front();
            for (const auto& member : std::span{members}.subspan(1)) {
                if (*member.epoch > *first->epoch) continue;
                if (*member.epoch < *first->epoch || member.position_rank < first->position_rank ||
                    (member.position_rank == first->position_rank && member.Rank() < first->Rank())) {
                    first = &member;
                }
            }
            const auto rank = first->Rank();
            if (rank == device_segment_->first) return;
            auto& order = tree_->device_ranking_->order;
            auto& hint = tree_->device_ranking_->hint;
            if (hint == device_segment_) hint = order.end();
            auto handle = order.extract(device_segment_);
            handle.key() = rank;
            hint = order.insert(hint, std::move(handle));
            FatalCheck(hint->second.node == this, "a Device boundary has a unique eviction rank");
            device_segment_ = hint;
        }

        DeviceOrder::iterator device_segment_;
        // One request owns each access epoch. Checkpoints acquired or
        // published by that request follow the same token history. Keep the
        // latest State access while either tier still holds this boundary.
        std::uint64_t latest_state_access_epoch_{0};

        // What holds the node, written only through its holds: index entries
        // by tier, and those of State and of prefix-closed groups among them;
        // prefix-closed blocks indexed on both tiers; eviction write-backs, and
        // the State checkpoints among them; publications in progress.
        std::array<std::int32_t, kNumCacheTiers> entries_{};
        std::array<std::int32_t, kNumCacheTiers> state_entries_{};
        std::array<std::int32_t, kNumCacheTiers> closed_entries_{};
        std::int32_t closed_pairs_{0};
        std::int32_t disk_host_pairs_{0};
        std::int32_t pinned_host_entries_{0};
        std::int32_t pending_stores_{0};
        std::int32_t pending_checkpoint_stores_{0};
        std::int32_t publications_{0};
        bool locally_dead_or_gap_{false};
        BoundaryTree* tree_;
        HostStateState* host_state_{nullptr};
    };

    void EnableDeviceSegmentRanking() {
        _assert(node_storage_.empty(), "Device ranking starts before publication");
        _assert(config_.closed_blocks_per_page > 0, "a ranked Device page needs prefix-closed blocks");
        device_ranking_.emplace();
    }
    bool RanksDeviceSegments() const noexcept { return device_ranking_.has_value(); }
    const DeviceOrder& RankedDeviceSegments() const noexcept {
        if (device_ranking_) return device_ranking_->order;
        static const DeviceOrder empty;
        return empty;
    }

    // Borrow one index entry per blocked subtree. Its external owners can
    // change between admissions, so check the live reference on every hit.
    const CacheBlockRef* DeviceSubtreePin(const Node* node) const {
        if (!node || !device_ranking_ || node->device_segment_ == device_ranking_->order.end()) return nullptr;
        return node->device_segment_->second.LivePin();
    }
    bool IsDeviceSubtreePinned(const Node* node) const { return DeviceSubtreePin(node) != nullptr; }

    struct DevicePin {
        const Node* node{nullptr};
        const CacheBlockRef* block{nullptr};
    };

    void RememberDevicePin(DevicePin pin) {
        if (!device_ranking_) return;
        // A sibling's release or removal can leave a live pin below an
        // expired or missing ancestor. Walk past the initial live entries.
        bool updated = false;
        for (const Node* node = pin.node; node && node->device_segment_ != device_ranking_->order.end();
             node = node->parent) {
            auto& segment = node->device_segment_->second;
            if (segment.LivePin()) {
                if (updated) break;
                continue;
            }
            segment.pinned_block = pin.block;
            updated = true;
        }
    }

    // One holder's claim on one node: while it lives the node stays, and what
    // it stands for -- an index entry, an eviction write-back on its way to the
    // Host, a publication in progress -- counts in the node. Move-only; an
    // empty hold claims nothing. The tree must outlive it. Dropping it may take
    // the node out of the tree, and with it each parent left with nothing.
    class Hold {
    public:
        Hold() noexcept = default;
        Hold(const Hold&) = delete;
        Hold& operator=(const Hold&) = delete;
        Hold(Hold&& other) noexcept;
        Hold& operator=(Hold&& other) noexcept;
        ~Hold() { reset(); }

        explicit operator bool() const noexcept { return node_ != nullptr; }
        // The held node; the hold must not be empty.
        Node& node() const noexcept { return *node_; }
        // For a prefix-closed group's entry: whether the other tier indexes
        // the same key too (PrefixCacheIndex's common entries). Ignored by an
        // empty hold.
        void SetPaired(bool paired) noexcept;
        // For a Host entry: whether the Disk tier also indexes the same key.
        void SetDiskPaired(bool paired) noexcept;
        // For a Host entry: pointer to the node's pinned Host entry counter,
        // bound to the entry's CacheBlockControl for the entry's lifetime
        // (null when empty or not a Host entry).
        std::int32_t* HostPinnedCounter() noexcept {
            return (node_ != nullptr && kind_ == Kind::kEntry && tier_ == kHost) ? &node_->pinned_host_entries_
                                                                                 : nullptr;
        }
        // Drops the claim now and leaves the hold empty.
        void reset() noexcept;

    private:
        friend class BoundaryTree;
        enum class Kind : std::uint8_t { kEntry, kPendingStore, kPublication };

        Hold(Node& node, Kind kind, std::size_t tier, bool state, bool closed) noexcept
            : node_{&node}, kind_{kind}, tier_{static_cast<std::uint8_t>(tier)}, state_{state}, closed_{closed} {}

        Node* node_{nullptr};
        Kind kind_{Kind::kEntry};
        std::uint8_t tier_{0};
        // An entry of a State group, or the write-back of a State checkpoint.
        bool state_{false};
        // An entry of a prefix-closed group.
        bool closed_{false};
        // Counted among the node's prefix-closed blocks on both tiers.
        bool paired_{false};
        // Counted among the node's Host entries also indexed on Disk.
        bool disk_paired_{false};
    };

    // `checkpoints` (null: none) receives every change of a State
    // checkpoint's residency; it must outlive every hold.
    BoundaryTree(Config config, CheckpointTree* checkpoints) : config_{config}, checkpoints_{checkpoints} {
        if (config_.has_host_tier && config_.num_state_groups > 0) {
            enableHostStateRanking();
        }
    }
    // `checkpoints_` (if non-null) must outlive `BoundaryTree` (enforced by
    // member declaration order in `CacheStore`).
    ~BoundaryTree() {
        if (checkpoints_ != nullptr) {
            checkpoints_->SetHostAgedDistanceObserver(nullptr, nullptr);
        }
    }

    bool RanksHostStateSegments() const noexcept { return host_state_ranking_.has_value(); }
    bool TracksAgedHostState() const noexcept {
        return host_state_ranking_.has_value() && config_.checkpoint_retention_enabled;
    }
    const HostStateOrder& RankedHostStateBucket(HostStateBucket bucket) const noexcept {
        if (host_state_ranking_) {
            return host_state_ranking_->buckets[static_cast<std::size_t>(bucket)];
        }
        static const HostStateOrder empty;
        return empty;
    }
    const AgedHostStateOrder& RankedAgedHostStateBucket(HostStateBucket bucket) const noexcept {
        if (host_state_ranking_) {
            return host_state_ranking_->aged_buckets[static_cast<std::size_t>(bucket)];
        }
        static const AgedHostStateOrder empty;
        return empty;
    }
    const Node* FirstCheckpointlessHostLeaf() const noexcept { return first_checkpointless_host_leaf_; }
    const Node* FirstDeadHostState() const noexcept {
        return host_state_ranking_ ? host_state_ranking_->first_dead_host_state : nullptr;
    }
    const Node* FirstHostDeviceCheckpoint() const noexcept {
        return host_state_ranking_ ? host_state_ranking_->first_host_device_ckpt : nullptr;
    }
    const std::unordered_set<std::uint64_t>& ActiveSupersededTailEpochs() const noexcept {
        if (host_state_ranking_) {
            return host_state_ranking_->active_superseded_epochs;
        }
        static const std::unordered_set<std::uint64_t> empty;
        return empty;
    }
    const Node* FirstHostTailAtStateEpoch(std::uint64_t epoch) const noexcept {
        if (!host_state_ranking_ || epoch == 0) {
            return nullptr;
        }
        const auto it = host_state_ranking_->host_tails_by_epoch.find(epoch);
        return it == host_state_ranking_->host_tails_by_epoch.end() ? nullptr : it->second;
    }
    std::span<const Node* const> DeviceCheckpointsAtStateEpoch(std::uint64_t epoch) const noexcept {
        if (!host_state_ranking_ || epoch == 0) {
            return {};
        }
        const auto it = host_state_ranking_->device_ckpts_by_epoch.find(epoch);
        return it == host_state_ranking_->device_ckpts_by_epoch.end() ? std::span<const Node* const>{}
                                                                      : std::span<const Node* const>{it->second};
    }

    // Monotonically raises `node`'s latest State access epoch and keeps
    // superseded-tail epoch indexing in sync.
    void RaiseLatestStateAccessEpoch(Node& node, std::uint64_t epoch) {
        if (epoch <= node.latest_state_access_epoch_) {
            return;
        }
        const std::uint64_t old_epoch = node.latest_state_access_epoch_;
        node.latest_state_access_epoch_ = epoch;
        if (!host_state_ranking_) {
            return;
        }
        if (node.state_entries_[kDevice] > 0 && host_state_ranking_->device_ckpts_seeded) {
            if (old_epoch != 0) {
                removeDeviceCheckpointFromEpoch(node, old_epoch);
            }
            addDeviceCheckpointToEpoch(node, epoch);
        }
        if (node.host_state_ != nullptr && node.tail_tokens > 0) {
            syncHostTailEpoch(node);
        }
    }

    // Lazily suspends a pinned Host State boundary out of its ordered bucket
    // (and aged bucket, if aged) until `pin_block` returns to unique ownership
    // (re-inserted without allocating by the unique-owner callback).
    void SuspendHostStateSegment(Node& node, const CacheBlockRef& pin_block) noexcept {
        if (!host_state_ranking_ || node.host_state_ == nullptr || pin_block.unique()) {
            return;
        }
        HostStateState& state = *node.host_state_;
        if (state.suspended_node.has_value()) {
            return;
        }
        auto& ranking = *host_state_ranking_;
        const auto idx = static_cast<std::size_t>(state.bucket);
        auto& order = ranking.buckets[idx];
        auto& hint = ranking.hints[idx];
        if (hint == state.position) {
            hint = (state.position == std::prev(order.end())) ? order.end() : std::next(state.position);
        }
        state.suspended_node.emplace(order.extract(state.position));
        state.position = order.end();
        if (state.aged_distance > 0) {
            auto& aged_order = ranking.aged_buckets[idx];
            auto& aged_hint = ranking.aged_hints[idx];
            if (aged_hint == state.aged_position) {
                aged_hint = (state.aged_position == std::prev(aged_order.end())) ? aged_order.end()
                                                                                 : std::next(state.aged_position);
            }
            state.suspended_aged_node.emplace(aged_order.extract(state.aged_position));
            state.aged_position = aged_order.end();
        }
        state.suspended_pin_block = &pin_block;
        state.pin_observer.Observe(pin_block, resumeHostState, &state);
    }

    void SetGdsEnabled(bool enabled) {
        _assert(!invalidating_disk_entries_, "cannot toggle GDS tracking during bulk Disk invalidation");
        if (gds_enabled_ == enabled) {
            return;
        }
        gds_enabled_ = enabled;
        if (gds_enabled_) {
            disableHostStateRanking();
            rebuildGdsSubtreeState();
        } else {
            clearGdsSubtreeState();
            if (config_.has_host_tier && config_.num_state_groups > 0) {
                enableHostStateRanking();
            }
        }
    }
    bool GdsEnabled() const noexcept { return gds_enabled_; }
    CheckpointTree* GdsCheckpoints() const {
        return checkpoints_ && checkpoints_->GdsEnabled() ? checkpoints_ : nullptr;
    }
    PrefixMutationSink* PrefixMutations() const noexcept {
        return checkpoints_ ? checkpoints_->PrefixMutations() : nullptr;
    }

    // Reports Host and Disk history rows and, with a Disk tier, auxiliary
    // rows on all three tiers. Ancestor checkpoint notifications carry only
    // a residency hint. Route coverage tracks direct mutations separately.
    // The observer runs inside hold release and must not throw.
    using LowerTierEntriesObserver = std::function<void(const ContentHash&)>;
    void SetLowerTierEntriesObserver(LowerTierEntriesObserver observer) {
        lower_tier_entries_observer_ = std::move(observer);
    }
    // Observer notified whenever a Disk checkpoint's GDS eligibility changes:
    // state_removed == true when a node loses its last Disk State entry;
    // state_removed == false when a Disk checkpoint becomes a leaf (any-tier subtree count drops to 1)
    // or gains/loses a Device/Host State copy.
    using DiskGdsObserver = std::function<void(const Node&, bool state_removed)>;
    void SetDiskGdsObserver(DiskGdsObserver observer) { disk_gds_observer_ = std::move(observer); }
    bool HasDiskGdsObserver() const noexcept { return static_cast<bool>(disk_gds_observer_); }
    // Observer notified whenever a node enters or leaves the Host leaf set
    // (`OnHost() && children_on_host == 0`). Empty when Host SLRU is disabled.
    using HostLeafObserver = std::function<void(const Node&, bool is_host_leaf)>;
    void SetHostLeafObserver(HostLeafObserver observer) { host_leaf_observer_ = std::move(observer); }
    bool HasHostLeafObserver() const noexcept { return static_cast<bool>(host_leaf_observer_); }
    const Node* FirstDiskOrphan() const noexcept { return first_disk_orphan_; }
    // Nodes and holds point at the tree, and nodes and the index at each
    // other's storage: a copy or a move would leave them pointing at the
    // original.
    BoundaryTree(const BoundaryTree&) = delete;
    BoundaryTree& operator=(const BoundaryTree&) = delete;
    BoundaryTree(BoundaryTree&&) = delete;
    BoundaryTree& operator=(BoundaryTree&&) = delete;

    // Holds the node of an index entry's hash for as long as the entry lives.
    // A hash no node has yet starts one without a parent, until a publication
    // through it gives it its boundary (and, past page 0, links it).
    Hold HoldEntry(const ContentHash& hash, EntryKind kind) {
        return acquire(findOrAdd(hash, /*parent=*/nullptr, /*boundary_tokens=*/0, /*tail_tokens=*/0),
                       Hold::Kind::kEntry, static_cast<std::size_t>(kind.tier), kind.state, kind.closed);
    }

    // Holds `node` for an eviction write-back of one of its blocks (a State
    // checkpoint when `checkpoint`) until the write-back settles: the node, its
    // tail hint and its Host presence stay meanwhile.
    Hold HoldPendingStore(Node& node, bool checkpoint) {
        return acquire(node, Hold::Kind::kPendingStore, kHost, checkpoint, /*closed=*/false);
    }

    // Adds the nodes of a publication before any group registers under them,
    // so a checkpoint counts in every ancestor as it is published: one per
    // newly hashed page under the page before it, and the tail under the last
    // page. A page below them whose node is gone (a model without a
    // prefix-closed group keeps no entry for some pages) gets one again, so
    // the tree stays whole; a node that exists keeps its links, but one
    // started without a known parent gets its boundary and, past page 0, is
    // linked under the page before it. Returns a hold on the deepest node it
    // links, kept while the groups register: dropping it takes that node away
    // when none registered under it (a chunk end of State groups alone).
    Hold LinkPublication(const CompletedPages& completed) {
        const std::span<const std::string> page_hashes = completed.prefix_hashes;
        // The publisher's table holds the pages below the new ones, so a
        // prefix-closed group keeps their nodes and the first lookup finds the
        // parent. A node an index entry started without a parent (any page
        // but page 0's) is not taken as the anchor: the search goes on upward,
        // and the loop below links it under the page before it.
        Node* parent = nullptr;
        auto first_page_to_link = static_cast<std::size_t>(completed.first_new_prefix_page);
        for (; first_page_to_link > 0; --first_page_to_link) {
            parent = Find(ContentHash{page_hashes[first_page_to_link - 1]});
            if (parent != nullptr && parent->boundary_tokens > 0 &&
                (parent->parent != nullptr || first_page_to_link == 1)) {
                break;
            }
            parent = nullptr;
        }
        for (std::size_t page = first_page_to_link; page < page_hashes.size(); ++page) {
            parent = &findOrAdd(ContentHash{page_hashes[page]}, parent,
                                static_cast<std::int32_t>(page + 1) * config_.prefix_granularity, /*tail_tokens=*/0);
        }
        Node* deepest = parent;
        if (completed.tail) {
            deepest = &findOrAdd(completed.tail->hash, parent,
                                 static_cast<std::int32_t>(page_hashes.size()) * config_.prefix_granularity +
                                     completed.tail->tail_tokens,
                                 completed.tail->tail_tokens);
        }
        _assert(deepest != nullptr, "a publication links at least one boundary");
        return acquire(*deepest, Hold::Kind::kPublication, kDevice, /*state=*/false, /*closed=*/false);
    }

    // Holds `node`, and with it every boundary above it, for a store whose ACK
    // registers Host blocks there: the Device may drop the store's sources
    // meanwhile, and the blocks must land under the pages before them. The node
    // counts no Host presence until they do.
    Hold HoldForStore(Node& node) {
        return acquire(node, Hold::Kind::kPublication, kDevice, /*state=*/false, /*closed=*/false);
    }

    // A hint for dropping `hold`, a hold on this tree's node of `hash`: the
    // holder passes the hash, so neither the node nor an index slot is read
    // here. Prefetches the node and the index slot of its hash, which taking
    // the node out of the tree reads.
    void PrefetchRelease(const Hold& hold, const ContentHash& hash) const noexcept {
        if (hold.node_ == nullptr) return;
        PrefetchObject(*hold.node_);
        nodes_.Prefetch(hash);
    }

    Node* Find(const ContentHash& hash) {
        const auto it = nodes_.Find(hash);
        return it == node_storage_.end() ? nullptr : &*it;
    }
    const Node* Find(const ContentHash& hash) const {
        const auto it = nodes_.Find(hash);
        return it == node_storage_.end() ? nullptr : &*it;
    }

    // What a write-through drain under Host SLRU learned about a node by
    // walking up from it, kept until it stops being true. Either kind reaches
    // up without a hole: a verified node's parent is verified, and every node a
    // jump passes has a jump of its own.
    enum class HostClosedWalk : std::uint8_t {
        // The node and every ancestor hold all their prefix-closed blocks on
        // the Host.
        kVerified,
        // The node holds none, and has a jump to the nearest ancestor that held
        // one when it was cached (null: none did). A jump outlives that block:
        // the ancestor stays while the node does, and a walk goes on from it.
        kGap,
    };
    bool IsHostClosedPrefixVerified(const Node& node) const noexcept {
        return hasHostClosedWalk(node, HostClosedWalk::kVerified);
    }
    void MarkHostClosedPrefixVerified(Node& node) {
        _assert(node.boundary_tokens > 0, "only linked boundaries can be marked host-prefix verified");
        ensureHostClosedWalks()[&node] = HostClosedState{.walk = HostClosedWalk::kVerified};
    }
    bool HasHostClosedGap(const Node& node) const noexcept { return hasHostClosedWalk(node, HostClosedWalk::kGap); }
    Node* HostClosedGapNext(const Node& node) const noexcept {
        _assert(HasHostClosedGap(node), "HostClosedGapNext requires a valid gap mark");
        return host_closed_walks_->find(&node)->second.gap_next;
    }
    void MarkHostClosedGap(Node& node, Node* next_closed_ancestor) {
        _assert(node.closed_entries_[kHost] == 0, "only nodes without Host closed entries can be marked as gaps");
        _assert(next_closed_ancestor != &node, "a gap jump must advance to a strict ancestor");
        ensureHostClosedWalks()[&node] =
            HostClosedState{.walk = HostClosedWalk::kGap, .gap_next = next_closed_ancestor};
    }
    // `node` may gain a Host closed block: no jump may pass it.
    void InvalidateHostClosedGap(Node& node) noexcept { forgetHostClosedWalks(node, HostClosedWalk::kGap); }
    // Drops cached Host SLRU closed-prefix walks (e.g. when leaving SLRU).
    void ClearHostClosedWalks() noexcept { host_closed_walks_.reset(); }

    // The oldest root; next_sibling walks the rest.
    Node* FirstRoot() { return first_root_; }
    const Node* FirstRoot() const { return first_root_; }

    struct RouteChanges {
        std::unordered_set<ContentHash> subtrees;
        std::unordered_set<ContentHash> endpoints;
        std::unordered_set<ContentHash> parents;
    };
    // The first drain enables tracking for subsequent mutations.
    void TakeRouteChanges(RouteChanges& out) noexcept {
        track_routes_ = true;
        if (!out.subtrees.empty()) out.subtrees.clear();
        if (!out.endpoints.empty()) out.endpoints.clear();
        if (!out.parents.empty()) out.parents.clear();
        using std::swap;
        swap(out, route_changes_);
    }
    RouteChanges TakeRouteChanges() {
        RouteChanges out;
        TakeRouteChanges(out);
        return out;
    }
    // The oldest Host leaf; next_host_leaf walks the rest.
    const Node* FirstHostLeaf() const { return first_host_leaf_; }

    // Whether the Device holds `node`'s page whole -- every prefix-closed block
    // of a chain hash -- and the page continues its parent's boundary (page 0:
    // no parent). The Device prefix up to a page is complete when this holds
    // for the page and every page above it.
    bool DeviceKvPageExtendsPrefix(const Node& node) const noexcept {
        return config_.has_prefix_closed_groups && node.tail_tokens == 0 &&
               node.closed_entries_[kDevice] == config_.closed_blocks_per_page &&
               node.boundary_tokens ==
                   (node.parent == nullptr ? 0 : node.parent->boundary_tokens) + config_.prefix_granularity;
    }

    // A State checkpoint's residency as its node's counts give it: complete on
    // a tier when every State group holds it there, held while some State
    // entry or a checkpoint's store on its way to the Host holds it.
    CheckpointTree::Residency CheckpointResidency(const Node& node) const noexcept {
        const bool has_state = config_.num_state_groups > 0;
        return CheckpointTree::Residency{
            .complete = {has_state && node.state_entries_[kDevice] == config_.num_state_groups,
                         has_state && config_.has_host_tier && node.state_entries_[kHost] == config_.num_state_groups,
                         has_state && config_.has_disk_tier && node.state_entries_[kDisk] == config_.num_state_groups},
            .pending_host_store = node.pending_checkpoint_stores_ > 0,
            .held = node.state_entries_[kDevice] > 0 || node.state_entries_[kHost] > 0 ||
                    node.state_entries_[kDisk] > 0 || node.pending_checkpoint_stores_ > 0,
        };
    }

    // Only a complete Device prefix without a pending store at or above it can
    // replace a Host copy. Prune whole blocked subtrees and stop at the first
    // possible duplicate; pins and checkpoint windows are checked by the
    // coordinator. The walk enters a node only under a parent it found
    // covered, so the node's own page decides there.
    bool HasHostKvDuplicateCandidate() const {
        if (host_kv_duplicates_ == 0) {
            return false;
        }
        const Node* node = first_root_;
        while (node != nullptr) {
            if (DeviceKvPageExtendsPrefix(*node) && node->pending_stores_ == 0) {
                if (node->HasHostKvDuplicate()) {
                    return true;
                }
                if (node->first_child != nullptr) {
                    node = node->first_child;
                    continue;
                }
            }
            while (node != nullptr && node->next_sibling == nullptr) {
                node = node->parent;
            }
            if (node != nullptr) {
                node = node->next_sibling;
            }
        }
        return false;
    }

    // Whether any node in the tree is locally a gap, an unhinted tail, or
    // checkpointless (with PendingHostStores() == 0). When false, no node in
    // the tree can be dead under HostCopiesBeforeDirty.
    bool HasDeadOrGapNodes() const noexcept { return locally_dead_or_gap_nodes_ > 0; }

    std::size_t Size() const { return nodes_.size(); }

    // The published tail boundaries. A tail's hint leaves with its node.
    const TailTable& Tails() const noexcept { return tails_; }
    // TailTable::Add: the tail the per-prior cap dropped, if any.
    std::optional<TailTable::Tail> RecordTail(const ContentHash& prior, std::int32_t tail_tokens,
                                              const ContentHash& hash) {
        std::optional<TailTable::Tail> dropped = tails_.Add(prior, tail_tokens, hash);
        if (Node* added = Find(hash)) {
            refreshDeadFlag(*added);
            if (added->host_state_ != nullptr) {
                syncDeadHostState(*added);
            }
        }
        if (dropped) {
            if (Node* evicted = Find(dropped->hash)) {
                refreshDeadFlag(*evicted);
                if (evicted->host_state_ != nullptr) {
                    syncDeadHostState(*evicted);
                }
            }
        }
        return dropped;
    }
    bool TouchTail(const ContentHash& hash) { return tails_.Touch(hash); }

    // Hashes of possibly dead nodes, in the order they were queued, for the
    // coordinator's collection (queue_dead_candidates only). Dropping a holder
    // queues the node its removal stops at once no checkpoint boundary is left
    // under it (the deepest such node left; the collection climbs from it),
    // and a node no prefix-closed group holds on any tier and no store is
    // bringing to the Host (a gap); the coordinator queues others. A queued
    // node may be gone or alive again by the time it is collected. A hash
    // already at the back is not queued twice in a row.
    void QueueDeadCandidate(const ContentHash& hash) {
        if (config_.queue_dead_candidates && nodes_.contains(hash)) {
            queue(hash);
        }
    }
    std::optional<ContentHash> PopDeadCandidate() {
        if (dead_candidates_.empty()) {
            return std::nullopt;
        }
        ContentHash hash = std::move(dead_candidates_.front());
        dead_candidates_.pop_front();
        return hash;
    }
    void ClearDeadCandidates() { dead_candidates_.clear(); }

    // Bulk Disk invalidation drops every Disk checkpoint. Clear the subtree
    // counts once so releasing each hold need not revisit its ancestors.
    template <typename Invalidate>
    void InvalidateDiskEntries(const Invalidate& invalidate) {
        if (config_.num_state_groups == 0) {
            invalidate();
            return;
        }
        if (gds_enabled_) {
            clearGdsSubtreeState();
        }
        for (auto& node : node_storage_) {
            node.checkpoint_boundaries_in_subtree[kDisk] = 0;
            refreshDeadFlag(node);
        }
        struct RestoreCounting {
            bool& invalidating;
            ~RestoreCounting() { invalidating = false; }
        };
        invalidating_disk_entries_ = true;
        {
            const RestoreCounting restore{invalidating_disk_entries_};
            invalidate();
        }
        if (gds_enabled_) {
            rebuildGdsSubtreeState();
        }
    }

    // After a cache clear dropped every holder: no node is left, and the tail
    // hints no node backs (a tail published with nothing registered under it)
    // and the queued candidates go too.
    void ClearAfterCacheClear() {
        _assert(nodes_.empty(), "a cleared cache leaves no boundary node behind");
        _assert(locally_dead_or_gap_nodes_ == 0, "a cleared cache leaves no dead/gap boundary count");
        _assert(first_checkpointless_host_leaf_ == nullptr && last_checkpointless_host_leaf_ == nullptr,
                "a cleared cache leaves no checkpointless host leaf behind");
        _assert(first_device_checkpoint_ == nullptr && last_device_checkpoint_ == nullptr,
                "a cleared cache leaves no device checkpoint behind");
        _assert(first_disk_orphan_ == nullptr && last_disk_orphan_ == nullptr,
                "a cleared cache leaves no disk orphan behind");
        if (host_state_ranking_) {
            _assert(host_state_ranking_->states.empty() && host_state_ranking_->first_dead_host_state == nullptr &&
                        host_state_ranking_->first_host_device_ckpt == nullptr &&
                        host_state_ranking_->host_tails_by_epoch.empty() &&
                        host_state_ranking_->device_ckpts_by_epoch.empty() &&
                        host_state_ranking_->active_superseded_epochs.empty(),
                    "a cleared cache leaves no Host State ranking state behind");
            host_state_ranking_->device_ckpts_seeded = false;
        }
        if (host_closed_walks_ != nullptr) {
            _assert(host_closed_walks_->empty(), "a cleared cache leaves no Host closed-prefix state behind");
        }
        tails_.Clear();
        dead_candidates_.clear();
        if (!route_changes_.subtrees.empty()) route_changes_.subtrees.clear();
        if (!route_changes_.endpoints.empty()) route_changes_.endpoints.clear();
        if (!route_changes_.parents.empty()) route_changes_.parents.clear();
    }

private:
    friend struct CacheCoordinatorTestAccess;

    static bool isHostLeaf(const Node& node) noexcept { return node.OnHost() && node.children_on_host == 0; }
    static bool isDiskOrphan(const Node& node) noexcept { return node.OnDisk() && !node.HasAnyCkptInSubtree(); }
    static bool unheld(const Node& node) noexcept {
        return node.entries_[kDevice] == 0 && node.entries_[kHost] == 0 && node.entries_[kDisk] == 0 &&
               node.pending_stores_ == 0 && node.publications_ == 0;
    }

    Hold acquire(Node& node, Hold::Kind kind, std::size_t tier, bool state, bool closed) {
        Hold hold{node, kind, tier, state, closed};
        apply(hold, 1);
        return hold;
    }

    // Counts `delta` (+1 or -1) of what `hold` stands for in its node and
    // carries every mark that flips on: a checkpoint into each ancestor's
    // count, Host presence into the parent's count and the Host leaf list,
    // duplicate membership into the tree's count. Returns whether a
    // checkpoint mark flipped. Route hash-table insertions follow the
    // scheduler's OOM-abort policy.
    bool apply(const Hold& hold, std::int32_t delta) noexcept {
        Node& node = *hold.node_;
        if (track_routes_ && hold.kind_ != Hold::Kind::kPublication) {
            if (hold.state_) {
                route_changes_.endpoints.insert(node.hash);
            } else {
                route_changes_.subtrees.insert(node.hash);
            }
        }
        if (hold.kind_ == Hold::Kind::kEntry && hold.tier_ == kDevice && !hold.state_ && !hold.paired_) {
            // A Device entry that is no State checkpoint and pairs with no
            // Host copy counts in no checkpoint, Host or duplicate mark: none
            // flips, and only its own counts (and live-Device child tracking
            // when GDS is enabled and OnDevice() flips) change.
            const bool flips_on_device = (delta > 0) ? (node.entries_[kDevice] == 0) : (node.entries_[kDevice] == 1);
            const bool track_dev_ckpt = gds_enabled_ && !invalidating_disk_entries_ && flips_on_device;
            const bool had_dev_ckpt = track_dev_ckpt && node.HasDevCkptInSubtree();
            node.entries_[kDevice] += delta;
            node.closed_entries_[kDevice] += hold.closed_ ? delta : 0;
            FatalCheck(node.entries_[kDevice] >= 0 && node.closed_entries_[kDevice] >= 0,
                       "a boundary node lost a holder it did not have");
            if (track_dev_ckpt) {
                auto trait = devCkptTrait();
                subtree_or::PropagateFlip(trait, &node, had_dev_ckpt);
            }
            refreshDeadFlag(node);
            if (config_.has_disk_tier && !hold.closed_ && lower_tier_entries_observer_) {
                lower_tier_entries_observer_(node.hash);
            }
            return false;
        }
        // Only a State group's entry or a checkpoint's store changes a
        // checkpoint's residency.
        const bool moves_checkpoint = hold.state_ && checkpoints_ != nullptr;
        const CheckpointTree::Residency had_residency =
            moves_checkpoint ? CheckpointResidency(node) : CheckpointTree::Residency{};
        const std::array<bool, kNumCacheTiers> had_checkpoint{node.HasCheckpoint(kDevice), node.HasCheckpoint(kHost),
                                                              node.HasCheckpoint(kDisk)};
        const bool had_device_state = node.state_entries_[kDevice] > 0;
        const bool track_gds = gds_enabled_ && !invalidating_disk_entries_;
        const bool old_has_any = track_gds && node.HasAnyCkptInSubtree();
        const bool old_has_lower = track_gds && node.HasLowerCkptInSubtree();
        const bool old_has_host = track_gds && node.HasHostCkptInSubtree();
        const bool old_has_dev = track_gds && node.HasDevCkptInSubtree();
        const bool was_on_host = node.OnHost();
        const bool was_host_leaf = isHostLeaf(node);
        const bool was_disk_orphan = track_gds && isDiskOrphan(node);
        const bool had_duplicate = node.HasHostKvDuplicate();
        switch (hold.kind_) {
            case Hold::Kind::kEntry:
                node.entries_[hold.tier_] += delta;
                node.state_entries_[hold.tier_] += hold.state_ ? delta : 0;
                node.closed_entries_[hold.tier_] += hold.closed_ ? delta : 0;
                node.closed_pairs_ += hold.paired_ ? delta : 0;
                node.disk_host_pairs_ += hold.disk_paired_ ? delta : 0;
                if (host_closed_walks_ != nullptr && hold.tier_ == kHost && hold.closed_) [[unlikely]] {
                    onHostClosedEntryChanged(node, delta);
                }
                if ((hold.tier_ != kDevice || (hold.state_ && config_.has_disk_tier)) && lower_tier_entries_observer_) {
                    lower_tier_entries_observer_(node.hash);
                }
                break;
            case Hold::Kind::kPendingStore:
                node.pending_stores_ += delta;
                node.pending_checkpoint_stores_ += hold.state_ ? delta : 0;
                if (((config_.has_disk_tier && (hold.state_ || node.entries_[kDisk] > 0)) ||
                     node.OnHost() != was_on_host) &&
                    lower_tier_entries_observer_) {
                    lower_tier_entries_observer_(node.hash);
                }
                break;
            case Hold::Kind::kPublication:
                node.publications_ += delta;
                break;
        }
        FatalCheck(node.entries_[hold.tier_] >= 0 && node.state_entries_[hold.tier_] >= 0 &&
                       node.closed_entries_[hold.tier_] >= 0 && node.closed_pairs_ >= 0 && node.disk_host_pairs_ >= 0 &&
                       node.pinned_host_entries_ >= 0 && node.pending_stores_ >= 0 &&
                       node.pending_checkpoint_stores_ >= 0 && node.publications_ >= 0,
                   "a boundary node lost a holder it did not have");
        bool checkpoint_flipped = false;
        for (const std::size_t tier : kTiers) {
            if (node.HasCheckpoint(tier) != had_checkpoint[tier]) {
                countCheckpointBoundary(node, tier, had_checkpoint[tier] ? -1 : 1);
                checkpoint_flipped = true;
            }
        }
        const bool has_device_state = node.state_entries_[kDevice] > 0;
        if (host_state_ranking_ && has_device_state != had_device_state) {
            onDeviceCheckpointPresenceChanged(node, has_device_state);
        }
        if (track_gds) {
            updateDiskOrphanList(node, was_disk_orphan);
            const std::int32_t any_delta = (node.HasAnyCkptInSubtree() ? 1 : 0) - (old_has_any ? 1 : 0);
            const std::int32_t lower_delta = (node.HasLowerCkptInSubtree() ? 1 : 0) - (old_has_lower ? 1 : 0);
            const std::int32_t host_delta = (node.HasHostCkptInSubtree() ? 1 : 0) - (old_has_host ? 1 : 0);
            const std::int32_t dev_delta = (node.HasDevCkptInSubtree() ? 1 : 0) - (old_has_dev ? 1 : 0);
            if ((any_delta | lower_delta | host_delta) != 0) {
                propagateGdsFromParent(node.parent, any_delta, lower_delta, host_delta, dev_delta,
                                       /*notify_disk_observer=*/true);
            } else if (dev_delta != 0) {
                auto trait = devCkptTrait();
                subtree_or::PropagateFlip(trait, &node, old_has_dev);
            }
        }
        if (node.OnHost() != was_on_host) {
            carryHostPresence(node, was_host_leaf);
        }
        if (node.HasHostKvDuplicate() != had_duplicate) {
            host_kv_duplicates_ += had_duplicate ? -1 : 1;
        }
        refreshDeadFlag(node);
        // A hold's release runs in destructors, so the CheckpointTree's checks
        // on this path are fatal checks, like the ones above.
        if (moves_checkpoint) {
            if (const CheckpointTree::Residency residency = CheckpointResidency(node); residency != had_residency) {
                checkpoints_->Update(node.hash, residency);
            }
        }
        if (gds_enabled_ && disk_gds_observer_ && !invalidating_disk_entries_) {
            if (had_checkpoint[kDisk] && !node.HasCheckpoint(kDisk)) {
                disk_gds_observer_(node, /*state_removed=*/true);
            } else if (node.HasCheckpoint(kDisk) && (had_checkpoint[kDevice] != node.HasCheckpoint(kDevice) ||
                                                     had_checkpoint[kHost] != node.HasCheckpoint(kHost))) {
                disk_gds_observer_(node, /*state_removed=*/false);
            }
        }
        return checkpoint_flipped;
    }

    // Drops what `hold` stands for. A node nothing holds and nothing hangs
    // under leaves, then each parent it leaves so. Under queue_dead_candidates
    // it queues the node the walk stops at when a checkpoint mark flipped or a
    // node left and no checkpoint boundary is under it any more, and the
    // released node when it is a gap. Route hash-table insertions during
    // release and erase follow the scheduler's OOM-abort policy.
    void release(Hold& hold) noexcept {
        Node& node = *hold.node_;
        bool checkpoint_flipped_or_node_removed = apply(hold, -1);
        hold.node_ = nullptr;
        hold.paired_ = false;
        hold.disk_paired_ = false;
        bool is_gap = config_.has_prefix_closed_groups && !node.HasClosedEntries() && node.pending_stores_ == 0;
        Node* current = &node;
        while (unheld(*current) && current->first_child == nullptr) {
            Node* parent = current->parent;
            erase(*current);
            if (parent == nullptr) {
                return;
            }
            current = parent;
            checkpoint_flipped_or_node_removed = true;
            is_gap = false;
        }
        if (config_.queue_dead_candidates && ((checkpoint_flipped_or_node_removed && config_.num_state_groups > 0 &&
                                               !current->HasCheckpointBoundaryInSubtree()) ||
                                              is_gap)) {
            queue(current->hash);
        }
    }

    void changePairs(Node& node, std::int32_t delta) noexcept {
        const bool had_duplicate = node.HasHostKvDuplicate();
        node.closed_pairs_ += delta;
        FatalCheck(node.closed_pairs_ >= 0, "a boundary node lost a duplicate it did not have");
        if (node.HasHostKvDuplicate() != had_duplicate) {
            host_kv_duplicates_ += had_duplicate ? -1 : 1;
        }
    }

    void changeDiskPairs(Node& node, std::int32_t delta) noexcept {
        node.disk_host_pairs_ += delta;
        FatalCheck(node.disk_host_pairs_ >= 0, "a boundary node lost a disk-host pair it did not have");
    }

    bool isLocallyDeadOrGap(const Node& node) const noexcept {
        return node.pending_stores_ == 0 && ((config_.has_prefix_closed_groups && !node.HasClosedEntries()) ||
                                             (node.tail_tokens > 0 && !tails_.Contains(node.hash)) ||
                                             (config_.num_state_groups > 0 && !node.HasCheckpointBoundaryInSubtree()));
    }

    void refreshDeadFlag(Node& node) noexcept {
        const bool now = isLocallyDeadOrGap(node);
        if (now == node.locally_dead_or_gap_) {
            return;
        }
        node.locally_dead_or_gap_ = now;
        locally_dead_or_gap_nodes_ += now ? 1 : -1;
        FatalCheck(locally_dead_or_gap_nodes_ >= 0, "dead/gap boundary node count underflowed");
    }

    // The node of `hash`. A new one is the last child of `parent` (null:
    // none); an existing one keeps its links and boundary, unless it was
    // started without a known parent: a publication through its hash gives
    // it its boundary and, past page 0, a parent, whose last child it becomes,
    // its subtree's checkpoint boundaries counted in every new ancestor.
    Node& findOrAdd(const ContentHash& hash, Node* parent, std::int32_t boundary_tokens, std::int32_t tail_tokens) {
        // A node is created with its hash before the index stores it; a
        // throw on the way leaves neither.
        const auto [it, inserted] =
            nodes_.FindOrInsert(hash, [&] { return node_storage_.emplace(node_storage_.end(), hash, *this); });
        Node& node = *it;
        if (!inserted && (node.parent != nullptr || parent == nullptr)) {
            // Every real boundary is at least 1: only a node started without
            // a known parent has 0, and a registration passes 0.
            if (node.boundary_tokens == 0 && boundary_tokens > 0) {
                node.boundary_tokens = boundary_tokens;
                node.tail_tokens = tail_tokens;
                refreshDeadFlag(node);
                if (node.host_state_ != nullptr) {
                    refreshHostStateNode(node);
                }
                if (track_routes_) route_changes_.subtrees.insert(node.hash);
                if (auto* sink = PrefixMutations()) {
                    sink->Emit(PrefixMutationEvent{
                        .kind = PrefixMutationKind::kBoundaryLink,
                        .hash = node.hash,
                        .parent = node.parent ? node.parent->hash : ContentHash{},
                        .tokens = node.boundary_tokens,
                        .tail_tokens = node.tail_tokens,
                    });
                }
            }
            return node;
        }
        if (!inserted) {
            // An existing root is about to acquire its known parent.
            (node.prev_sibling != nullptr ? node.prev_sibling->next_sibling : first_root_) = node.next_sibling;
            (node.next_sibling != nullptr ? node.next_sibling->prev_sibling : last_root_) = node.prev_sibling;
            node.prev_sibling = nullptr;
            node.next_sibling = nullptr;
            if (host_closed_walks_ != nullptr) [[unlikely]] {
                onHostClosedNodeReparented(node);
            }
        }
        node.parent = parent;
        node.boundary_tokens = boundary_tokens;
        node.tail_tokens = tail_tokens;
        if (track_routes_) route_changes_.subtrees.insert(node.hash);
        if (parent != nullptr) {
            node.prev_sibling = parent->last_child;
            (parent->last_child != nullptr ? parent->last_child->next_sibling : parent->first_child) = &node;
            parent->last_child = &node;
            parent->routes.ChangeChildRoutes(false, false, node.routes.ram_route, node.routes.disk_route);
            if (track_routes_ && (node.routes.ram_route || node.routes.disk_route)) {
                route_changes_.parents.insert(parent->hash);
            }
            // A new node has no checkpoint boundary under it and is not on the
            // Host, so linking it touches its parent alone. A node started
            // without a known parent may have both: its subtree's checkpoint
            // boundaries count in every new ancestor, and its Host presence in
            // the parent. Most carry none: a chain whose blocks arrived before
            // its publication (a shared L2 pool's commit) links one root per
            // page, and walking every ancestor for each would be quadratic.
            if (!inserted) {
                const bool notify = config_.num_state_groups > 0 && config_.has_disk_tier &&
                                    static_cast<bool>(lower_tier_entries_observer_);
                for (Node* ancestor = node.HasCheckpointBoundaryInSubtree() ? parent : nullptr; ancestor != nullptr;
                     ancestor = ancestor->parent) {
                    const bool was_maybe_disk_only = notify && ancestor->MaybeStateDiskOnly();
                    for (const std::size_t tier : kTiers) {
                        ancestor->checkpoint_boundaries_in_subtree[tier] += node.checkpoint_boundaries_in_subtree[tier];
                    }
                    if (node.checkpoint_boundaries_in_subtree[kHost] > 0) {
                        syncCheckpointlessHostLeaf(*ancestor);
                    }
                    refreshDeadFlag(*ancestor);
                    if (notify && ancestor->MaybeStateDiskOnly() != was_maybe_disk_only) {
                        lower_tier_entries_observer_(ancestor->hash);
                    }
                }
                if (gds_enabled_ && !invalidating_disk_entries_) {
                    const std::int32_t any_delta = node.HasAnyCkptInSubtree() ? 1 : 0;
                    const std::int32_t lower_delta = node.HasLowerCkptInSubtree() ? 1 : 0;
                    const std::int32_t host_delta = node.HasHostCkptInSubtree() ? 1 : 0;
                    const std::int32_t dev_delta = node.HasDevCkptInSubtree() ? 1 : 0;
                    if ((any_delta | lower_delta | host_delta | dev_delta) != 0) {
                        propagateGdsFromParent(parent, any_delta, lower_delta, host_delta, dev_delta,
                                               /*notify_disk_observer=*/false);
                    }
                }
                if (node.OnHost()) {
                    const bool parent_was_host_leaf = isHostLeaf(*parent);
                    ++parent->children_on_host;
                    updateHostLeafList(*parent, parent_was_host_leaf);
                }
            }
        } else {
            node.prev_sibling = last_root_;
            (last_root_ != nullptr ? last_root_->next_sibling : first_root_) = &node;
            last_root_ = &node;
        }
        refreshDeadFlag(node);
        if (node.host_state_ != nullptr) {
            refreshHostStateNode(node);
        }
        if (auto* sink = PrefixMutations()) {
            sink->Emit(PrefixMutationEvent{
                .kind = PrefixMutationKind::kBoundaryLink,
                .hash = node.hash,
                .parent = parent ? parent->hash : ContentHash{},
                .tokens = node.boundary_tokens,
                .tail_tokens = node.tail_tokens,
            });
        }
        return node;
    }

    // A checkpoint boundary appeared (+1) or went (-1) at `node` on `tier`.
    void countCheckpointBoundary(Node& node, std::size_t tier, std::int32_t delta) noexcept {
        if (tier == kDisk && invalidating_disk_entries_) {
            FatalCheck(delta == -1, "bulk Disk invalidation only removes checkpoints");
            return;
        }
        const bool notify =
            config_.num_state_groups > 0 && config_.has_disk_tier && static_cast<bool>(lower_tier_entries_observer_);
        // Avoid per-ancestor checkpointless-leaf checks on the deep Device walk
        // and once no checkpointless Host leaves remain on a kHost addition.
        Node* ancestor = &node;
        if (tier == kHost) {
            if (delta > 0) {
                for (; ancestor != nullptr && first_checkpointless_host_leaf_ != nullptr; ancestor = ancestor->parent) {
                    const bool was_maybe_disk_only = notify && ancestor->MaybeStateDiskOnly();
                    ancestor->checkpoint_boundaries_in_subtree[kHost] += delta;
                    FatalCheck(ancestor->checkpoint_boundaries_in_subtree[kHost] >= 0,
                               "a subtree holds a negative number of checkpoint boundaries");
                    if (ancestor->prev_checkpointless_host_leaf != nullptr ||
                        first_checkpointless_host_leaf_ == ancestor) {
                        syncCheckpointlessHostLeaf(*ancestor);
                    }
                    refreshDeadFlag(*ancestor);
                    if (notify && ancestor->MaybeStateDiskOnly() != was_maybe_disk_only) {
                        lower_tier_entries_observer_(ancestor->hash);
                    }
                }
            } else if (first_host_leaf_ != nullptr) {
                for (; ancestor != nullptr; ancestor = ancestor->parent) {
                    const bool was_maybe_disk_only = notify && ancestor->MaybeStateDiskOnly();
                    ancestor->checkpoint_boundaries_in_subtree[kHost] += delta;
                    FatalCheck(ancestor->checkpoint_boundaries_in_subtree[kHost] >= 0,
                               "a subtree holds a negative number of checkpoint boundaries");
                    if (ancestor->checkpoint_boundaries_in_subtree[kHost] == 0) {
                        syncCheckpointlessHostLeaf(*ancestor);
                    }
                    refreshDeadFlag(*ancestor);
                    if (notify && ancestor->MaybeStateDiskOnly() != was_maybe_disk_only) {
                        lower_tier_entries_observer_(ancestor->hash);
                    }
                }
                return;
            }
        }
        for (; ancestor != nullptr; ancestor = ancestor->parent) {
            const bool was_maybe_disk_only = notify && ancestor->MaybeStateDiskOnly();
            ancestor->checkpoint_boundaries_in_subtree[tier] += delta;
            FatalCheck(ancestor->checkpoint_boundaries_in_subtree[tier] >= 0,
                       "a subtree holds a negative number of checkpoint boundaries");
            refreshDeadFlag(*ancestor);
            if (notify && ancestor->MaybeStateDiskOnly() != was_maybe_disk_only) {
                lower_tier_entries_observer_(ancestor->hash);
            }
        }
    }

    // `node`'s Host presence just flipped: it joins or leaves the Host leaf
    // list, and its parent counts it among its children on the Host.
    void carryHostPresence(Node& node, bool was_host_leaf) noexcept {
        updateHostLeafList(node, was_host_leaf);
        if (node.parent != nullptr) {
            Node& parent = *node.parent;
            const bool parent_was_host_leaf = isHostLeaf(parent);
            parent.children_on_host += node.OnHost() ? 1 : -1;
            FatalCheck(parent.children_on_host >= 0, "a node has a negative number of children on the Host");
            updateHostLeafList(parent, parent_was_host_leaf);
        }
    }

    // Appends `node` to the Host leaf list when it just became a Host leaf,
    // unlinks it when it just stopped being one.
    [[gnu::always_inline]] inline void updateHostLeafList(Node& node, bool was_host_leaf) noexcept {
        const bool is_host_leaf = isHostLeaf(node);
        if (is_host_leaf == was_host_leaf) {
            return;
        }
        if (is_host_leaf) {
            node.prev_host_leaf = last_host_leaf_;
            (last_host_leaf_ != nullptr ? last_host_leaf_->next_host_leaf : first_host_leaf_) = &node;
            last_host_leaf_ = &node;
        } else {
            (node.prev_host_leaf != nullptr ? node.prev_host_leaf->next_host_leaf : first_host_leaf_) =
                node.next_host_leaf;
            (node.next_host_leaf != nullptr ? node.next_host_leaf->prev_host_leaf : last_host_leaf_) =
                node.prev_host_leaf;
            node.prev_host_leaf = nullptr;
            node.next_host_leaf = nullptr;
        }
        syncCheckpointlessHostLeaf(node);
        if (host_leaf_observer_) [[unlikely]] {
            notifyHostLeafObserver(node, is_host_leaf);
        }
    }

    [[gnu::noinline]] void notifyHostLeafObserver(const Node& node, bool is_host_leaf) const noexcept {
        host_leaf_observer_(node, is_host_leaf);
    }

    void syncCheckpointlessHostLeaf(Node& node) noexcept {
        const bool was_in = node.prev_checkpointless_host_leaf != nullptr || first_checkpointless_host_leaf_ == &node;
        const bool now_in = isHostLeaf(node) && node.checkpoint_boundaries_in_subtree[kHost] == 0;
        if (now_in == was_in) {
            return;
        }
        if (now_in) {
            node.prev_checkpointless_host_leaf = last_checkpointless_host_leaf_;
            (last_checkpointless_host_leaf_ != nullptr ? last_checkpointless_host_leaf_->next_checkpointless_host_leaf
                                                       : first_checkpointless_host_leaf_) = &node;
            last_checkpointless_host_leaf_ = &node;
            return;
        }
        (node.prev_checkpointless_host_leaf != nullptr
             ? node.prev_checkpointless_host_leaf->next_checkpointless_host_leaf
             : first_checkpointless_host_leaf_) = node.next_checkpointless_host_leaf;
        (node.next_checkpointless_host_leaf != nullptr
             ? node.next_checkpointless_host_leaf->prev_checkpointless_host_leaf
             : last_checkpointless_host_leaf_) = node.prev_checkpointless_host_leaf;
        node.prev_checkpointless_host_leaf = nullptr;
        node.next_checkpointless_host_leaf = nullptr;
    }

    static std::pair<HostStateBucket, HostStateKey> computeHostStateRank(const HostStateState& state) noexcept {
        FatalCheck(!state.members.empty(), "a ranked Host State boundary has at least one member");
        std::uint8_t state_slru_tier = 0;
        std::uint64_t state_epoch = 0;
        bool all_demoted = true;
        bool all_on_disk = true;
        for (const HostStateMember& member : state.members) {
            const std::uint8_t member_tier = *member.slru_tier;
            const std::uint64_t member_epoch = *member.epoch;
            if (member_tier != state_slru_tier) [[unlikely]] {
                if (member_tier > state_slru_tier) {
                    state_slru_tier = member_tier;
                    state_epoch = member_epoch;
                }
            } else {
                state_epoch = std::max(state_epoch, member_epoch);
            }
            all_demoted = all_demoted && *member.demoted;
            all_on_disk = all_on_disk && member.on_disk;
        }
        const bool is_tail = state.node->tail_tokens > 0;
        HostStateBucket bucket = HostStateBucket::kAligned;
        if (all_demoted) {
            bucket = all_on_disk ? HostStateBucket::kDemotedClean
                                 : (is_tail ? HostStateBucket::kDemotedTail : HostStateBucket::kDemotedAligned);
        } else if (all_on_disk) {
            bucket = HostStateBucket::kClean;
        } else if (is_tail) {
            bucket = HostStateBucket::kTail;
        }
        const CacheBlockLocation first_loc = (*state.members.front().block)->Location();
        return {bucket, HostStateKey{.state_epoch = state_epoch,
                                     .boundary_tokens = state.node->boundary_tokens,
                                     .first_lcm_block_id = first_loc.lcm_block_id,
                                     .first_slot_index = first_loc.slot_index,
                                     .slru_tier = state_slru_tier}};
    }

    static AgedHostStateKey makeAgedHostStateKey(std::int32_t aged_distance, const HostStateKey& key) noexcept {
        return AgedHostStateKey{.state_epoch = key.state_epoch,
                                .neg_aged_distance = -aged_distance,
                                .boundary_tokens = key.boundary_tokens,
                                .first_lcm_block_id = key.first_lcm_block_id,
                                .first_slot_index = key.first_slot_index,
                                .slru_tier = key.slru_tier};
    }

    static void onCheckpointHostAgedDistance(void* context, const ContentHash& hash, std::int32_t distance) noexcept {
        static_cast<BoundaryTree*>(context)->onHostAgedDistanceChanged(hash, distance);
    }

    void enableHostStateRanking() {
        if (host_state_ranking_) {
            return;
        }
        host_state_ranking_.emplace();
        if (checkpoints_ != nullptr && config_.checkpoint_retention_enabled) {
            checkpoints_->SetHostAgedDistanceObserver(onCheckpointHostAgedDistance, this);
        }
        for (Node& node : node_storage_) {
            if (node.state_entries_[kDevice] > 0) {
                node.prev_device_checkpoint = last_device_checkpoint_;
                (last_device_checkpoint_ != nullptr ? last_device_checkpoint_->next_device_checkpoint
                                                    : first_device_checkpoint_) = &node;
                last_device_checkpoint_ = &node;
            }
        }
    }

    void disableHostStateRanking() noexcept {
        if (!host_state_ranking_) {
            return;
        }
        FatalCheck(host_state_ranking_->states.empty(),
                   "disable Host State ranking before publishing Host checkpoints");
        if (checkpoints_ != nullptr) {
            checkpoints_->SetHostAgedDistanceObserver(nullptr, nullptr);
        }
        for (Node* cur = first_device_checkpoint_; cur != nullptr;) {
            Node* next = cur->next_device_checkpoint;
            cur->prev_device_checkpoint = nullptr;
            cur->next_device_checkpoint = nullptr;
            cur = next;
        }
        first_device_checkpoint_ = nullptr;
        last_device_checkpoint_ = nullptr;
        host_state_ranking_.reset();
    }

    static void resumeHostState(void* context) noexcept {
        auto& state = *static_cast<HostStateState*>(context);
        state.suspended_pin_block = nullptr;
        if (!state.suspended_node.has_value()) {
            return;
        }
        auto& ranking = *state.node->tree_->host_state_ranking_;
        const auto idx = static_cast<std::size_t>(state.bucket);
        auto& order = ranking.buckets[idx];
        auto& hint = ranking.hints[idx];
        hint = order.insert(hint, std::move(*state.suspended_node));
        state.suspended_node.reset();
        FatalCheck(hint->second == state.node, "a resumed Host State boundary keeps its unique rank");
        state.position = hint;
        if (state.suspended_aged_node.has_value()) {
            auto& aged_order = ranking.aged_buckets[idx];
            auto& aged_hint = ranking.aged_hints[idx];
            aged_hint = aged_order.insert(aged_hint, std::move(*state.suspended_aged_node));
            state.suspended_aged_node.reset();
            FatalCheck(aged_hint->second == state.node, "a resumed aged Host State boundary keeps its unique rank");
            state.aged_position = aged_hint;
        }
    }

    void eraseHostStateOrderNode(HostStateState& state) noexcept {
        auto& ranking = *host_state_ranking_;
        const auto idx = static_cast<std::size_t>(state.bucket);
        auto& order = ranking.buckets[idx];
        auto& hint = ranking.hints[idx];
        if (hint == state.position) {
            hint = (state.position == std::prev(order.end())) ? order.end() : std::next(state.position);
        }
        order.erase(state.position);
        state.position = order.end();
    }

    void eraseAgedHostStateOrderNode(HostStateState& state) noexcept {
        auto& ranking = *host_state_ranking_;
        const auto idx = static_cast<std::size_t>(state.bucket);
        auto& aged_order = ranking.aged_buckets[idx];
        auto& aged_hint = ranking.aged_hints[idx];
        if (aged_hint == state.aged_position) {
            aged_hint = (state.aged_position == std::prev(aged_order.end())) ? aged_order.end()
                                                                             : std::next(state.aged_position);
        }
        aged_order.erase(state.aged_position);
        state.aged_position = aged_order.end();
    }

    void rekeyHostState(HostStateState& state) noexcept {
        const auto [new_bucket, new_key] = computeHostStateRank(state);
        if (state.suspended_node.has_value()) {
            state.bucket = new_bucket;
            state.suspended_node->key() = new_key;
            if (state.suspended_aged_node.has_value()) {
                state.suspended_aged_node->key() = makeAgedHostStateKey(state.aged_distance, new_key);
            }
            return;
        }
        if (new_bucket == state.bucket && new_key == state.position->first) {
            return;
        }
        auto& ranking = *host_state_ranking_;
        const auto old_idx = static_cast<std::size_t>(state.bucket);
        auto& old_order = ranking.buckets[old_idx];
        auto& old_hint = ranking.hints[old_idx];
        if (old_hint == state.position) {
            old_hint = (state.position == std::prev(old_order.end())) ? old_order.end() : std::next(state.position);
        }
        auto handle = old_order.extract(state.position);
        handle.key() = new_key;
        const auto new_idx = static_cast<std::size_t>(new_bucket);
        auto& new_order = ranking.buckets[new_idx];
        auto& new_hint = ranking.hints[new_idx];
        new_hint = new_order.insert(new_hint, std::move(handle));
        FatalCheck(new_hint->second == state.node, "a Host State boundary has a unique eviction rank");
        if (state.aged_distance > 0) {
            auto& old_aged = ranking.aged_buckets[old_idx];
            auto& old_aged_hint = ranking.aged_hints[old_idx];
            if (old_aged_hint == state.aged_position) {
                old_aged_hint = (state.aged_position == std::prev(old_aged.end())) ? old_aged.end()
                                                                                   : std::next(state.aged_position);
            }
            auto aged_handle = old_aged.extract(state.aged_position);
            aged_handle.key() = makeAgedHostStateKey(state.aged_distance, new_key);
            auto& new_aged = ranking.aged_buckets[new_idx];
            auto& new_aged_hint = ranking.aged_hints[new_idx];
            new_aged_hint = new_aged.insert(new_aged_hint, std::move(aged_handle));
            FatalCheck(new_aged_hint->second == state.node, "an aged Host State boundary has a unique eviction rank");
            state.aged_position = new_aged_hint;
        }
        state.bucket = new_bucket;
        state.position = new_hint;
    }

    void onHostAgedDistanceChanged(const ContentHash& hash, std::int32_t new_distance) noexcept {
        if (!host_state_ranking_) {
            return;
        }
        Node* node = Find(hash);
        if (node == nullptr || node->host_state_ == nullptr) {
            return;
        }
        HostStateState& state = *node->host_state_;
        if (state.aged_distance == new_distance) {
            return;
        }
        auto& ranking = *host_state_ranking_;
        const auto idx = static_cast<std::size_t>(state.bucket);
        auto& aged_order = ranking.aged_buckets[idx];
        auto& aged_hint = ranking.aged_hints[idx];
        if (state.suspended_node.has_value()) {
            const HostStateKey& key = state.suspended_node->key();
            if (new_distance == 0) {
                state.suspended_aged_node.reset();
            } else if (state.suspended_aged_node.has_value()) {
                state.suspended_aged_node->key().neg_aged_distance = -new_distance;
            } else {
                const auto pos = aged_order.emplace_hint(aged_hint, makeAgedHostStateKey(new_distance, key), node);
                FatalCheck(pos->second == node, "an aged Host State boundary has a unique eviction rank");
                state.suspended_aged_node.emplace(aged_order.extract(pos));
            }
            state.aged_distance = new_distance;
            return;
        }
        const HostStateKey& key = state.position->first;
        if (state.aged_distance == 0) {
            const auto pos = aged_order.emplace_hint(aged_hint, makeAgedHostStateKey(new_distance, key), node);
            FatalCheck(pos->second == node, "an aged Host State boundary has a unique eviction rank");
            aged_hint = pos;
            state.aged_position = pos;
        } else if (new_distance == 0) {
            eraseAgedHostStateOrderNode(state);
        } else {
            if (aged_hint == state.aged_position) {
                aged_hint = (state.aged_position == std::prev(aged_order.end())) ? aged_order.end()
                                                                                 : std::next(state.aged_position);
            }
            auto handle = aged_order.extract(state.aged_position);
            handle.key().neg_aged_distance = -new_distance;
            aged_hint = aged_order.insert(aged_hint, std::move(handle));
            FatalCheck(aged_hint->second == node, "an aged Host State boundary has a unique eviction rank");
            state.aged_position = aged_hint;
        }
        state.aged_distance = new_distance;
    }

    void syncDeadHostState(Node& node) noexcept {
        auto& ranking = *host_state_ranking_;
        HostStateState& state = *node.host_state_;
        const bool was_in = state.prev_dead_host_state != nullptr || ranking.first_dead_host_state == &node;
        const bool now_in =
            !state.members.empty() && ((node.tail_tokens > 0 && !tails_.Contains(node.hash)) ||
                                       state.members.size() < static_cast<std::size_t>(config_.num_state_groups));
        if (now_in == was_in) {
            return;
        }
        if (now_in) {
            state.prev_dead_host_state = ranking.last_dead_host_state;
            (ranking.last_dead_host_state != nullptr ? ranking.last_dead_host_state->host_state_->next_dead_host_state
                                                     : ranking.first_dead_host_state) = &node;
            ranking.last_dead_host_state = &node;
            return;
        }
        (state.prev_dead_host_state != nullptr ? state.prev_dead_host_state->host_state_->next_dead_host_state
                                               : ranking.first_dead_host_state) = state.next_dead_host_state;
        (state.next_dead_host_state != nullptr ? state.next_dead_host_state->host_state_->prev_dead_host_state
                                               : ranking.last_dead_host_state) = state.prev_dead_host_state;
        state.prev_dead_host_state = nullptr;
        state.next_dead_host_state = nullptr;
    }

    void syncHostDeviceCheckpoint(Node& node) noexcept {
        auto& ranking = *host_state_ranking_;
        HostStateState& state = *node.host_state_;
        const bool was_in = state.prev_host_device_ckpt != nullptr || ranking.first_host_device_ckpt == &node;
        const bool now_in = !state.members.empty() && node.state_entries_[kDevice] > 0;
        if (now_in == was_in) {
            return;
        }
        if (now_in) {
            state.prev_host_device_ckpt = ranking.last_host_device_ckpt;
            (ranking.last_host_device_ckpt != nullptr
                 ? ranking.last_host_device_ckpt->host_state_->next_host_device_ckpt
                 : ranking.first_host_device_ckpt) = &node;
            ranking.last_host_device_ckpt = &node;
            return;
        }
        (state.prev_host_device_ckpt != nullptr ? state.prev_host_device_ckpt->host_state_->next_host_device_ckpt
                                                : ranking.first_host_device_ckpt) = state.next_host_device_ckpt;
        (state.next_host_device_ckpt != nullptr ? state.next_host_device_ckpt->host_state_->prev_host_device_ckpt
                                                : ranking.last_host_device_ckpt) = state.prev_host_device_ckpt;
        state.prev_host_device_ckpt = nullptr;
        state.next_host_device_ckpt = nullptr;
    }

    void addDeviceCheckpointToEpoch(const Node& node, std::uint64_t epoch) {
        auto& ranking = *host_state_ranking_;
        auto& vec = ranking.device_ckpts_by_epoch[epoch];
        vec.push_back(&node);
        if (ranking.host_tails_by_epoch.contains(epoch)) {
            ranking.active_superseded_epochs.insert(epoch);
        }
    }

    void removeDeviceCheckpointFromEpoch(const Node& node, std::uint64_t epoch) noexcept {
        auto& ranking = *host_state_ranking_;
        const auto it = ranking.device_ckpts_by_epoch.find(epoch);
        FatalCheck(it != ranking.device_ckpts_by_epoch.end(), "a seeded Device checkpoint has an epoch bucket");
        auto& vec = it->second;
        const auto pos = std::ranges::find(vec, &node);
        FatalCheck(pos != vec.end(), "a seeded Device checkpoint is registered in its epoch bucket");
        *pos = vec.back();
        vec.pop_back();
        if (vec.empty()) {
            ranking.device_ckpts_by_epoch.erase(it);
            ranking.active_superseded_epochs.erase(epoch);
        }
    }

    void syncHostTailEpoch(Node& node) {
        auto& ranking = *host_state_ranking_;
        HostStateState& state = *node.host_state_;
        const std::uint64_t wanted =
            (!state.members.empty() && node.tail_tokens > 0) ? node.latest_state_access_epoch_ : 0;
        const std::uint64_t current = state.indexed_tail_epoch;
        if (wanted == current) {
            return;
        }
        if (current != 0) {
            const auto it = ranking.host_tails_by_epoch.find(current);
            FatalCheck(it != ranking.host_tails_by_epoch.end(), "an indexed Host tail has an epoch bucket");
            if (state.prev_host_tail_in_epoch != nullptr) {
                state.prev_host_tail_in_epoch->host_state_->next_host_tail_in_epoch = state.next_host_tail_in_epoch;
            } else {
                it->second = state.next_host_tail_in_epoch;
            }
            if (state.next_host_tail_in_epoch != nullptr) {
                state.next_host_tail_in_epoch->host_state_->prev_host_tail_in_epoch = state.prev_host_tail_in_epoch;
            }
            state.prev_host_tail_in_epoch = nullptr;
            state.next_host_tail_in_epoch = nullptr;
            state.indexed_tail_epoch = 0;
            if (it->second == nullptr) {
                ranking.host_tails_by_epoch.erase(it);
                ranking.active_superseded_epochs.erase(current);
            }
        }
        if (wanted != 0) {
            Node*& head = ranking.host_tails_by_epoch[wanted];
            state.prev_host_tail_in_epoch = nullptr;
            state.next_host_tail_in_epoch = head;
            if (head != nullptr) {
                head->host_state_->prev_host_tail_in_epoch = &node;
            }
            head = &node;
            state.indexed_tail_epoch = wanted;
            if (!ranking.device_ckpts_seeded) {
                ranking.device_ckpts_seeded = true;
                for (const Node* dev = first_device_checkpoint_; dev != nullptr; dev = dev->next_device_checkpoint) {
                    if (dev->latest_state_access_epoch_ != 0) {
                        addDeviceCheckpointToEpoch(*dev, dev->latest_state_access_epoch_);
                    }
                }
            } else if (ranking.device_ckpts_by_epoch.contains(wanted)) {
                ranking.active_superseded_epochs.insert(wanted);
            }
        }
    }

    void onDeviceCheckpointPresenceChanged(Node& node, bool present) noexcept {
        if (present) {
            node.prev_device_checkpoint = last_device_checkpoint_;
            (last_device_checkpoint_ != nullptr ? last_device_checkpoint_->next_device_checkpoint
                                                : first_device_checkpoint_) = &node;
            last_device_checkpoint_ = &node;
        } else {
            (node.prev_device_checkpoint != nullptr ? node.prev_device_checkpoint->next_device_checkpoint
                                                    : first_device_checkpoint_) = node.next_device_checkpoint;
            (node.next_device_checkpoint != nullptr ? node.next_device_checkpoint->prev_device_checkpoint
                                                    : last_device_checkpoint_) = node.prev_device_checkpoint;
            node.prev_device_checkpoint = nullptr;
            node.next_device_checkpoint = nullptr;
        }
        if (node.host_state_ != nullptr) {
            syncHostDeviceCheckpoint(node);
        }
        if (host_state_ranking_->device_ckpts_seeded && node.latest_state_access_epoch_ != 0) {
            if (present) {
                addDeviceCheckpointToEpoch(node, node.latest_state_access_epoch_);
            } else {
                removeDeviceCheckpointFromEpoch(node, node.latest_state_access_epoch_);
            }
        }
    }

    void refreshHostStateNode(Node& node) {
        syncDeadHostState(node);
        syncHostTailEpoch(node);
        rekeyHostState(*node.host_state_);
    }

    void attachHostStateMember(Node& node, HostStateMember member) {
        auto& ranking = *host_state_ranking_;
        if (node.host_state_ == nullptr) {
            const auto storage_it = ranking.states.emplace(ranking.states.end(), node, &ranking.memory);
            HostStateState& state = *storage_it;
            state.storage_it = storage_it;
            state.members.reserve(static_cast<std::size_t>(config_.num_state_groups));
            state.members.push_back(member);
            const auto [bucket, key] = computeHostStateRank(state);
            const auto idx = static_cast<std::size_t>(bucket);
            auto& order = ranking.buckets[idx];
            auto& hint = ranking.hints[idx];
            const auto pos = order.emplace_hint(hint, key, &node);
            FatalCheck(pos->second == &node, "a Host State boundary has a unique eviction rank");
            hint = pos;
            state.bucket = bucket;
            state.position = pos;
            const std::int32_t aged_distance = (checkpoints_ != nullptr && config_.checkpoint_retention_enabled)
                                                   ? checkpoints_->AgedDistance(node.hash, CacheTier::kHost)
                                                   : 0;
            if (aged_distance > 0) {
                auto& aged_order = ranking.aged_buckets[idx];
                auto& aged_hint = ranking.aged_hints[idx];
                const auto aged_pos =
                    aged_order.emplace_hint(aged_hint, makeAgedHostStateKey(aged_distance, key), &node);
                FatalCheck(aged_pos->second == &node, "an aged Host State boundary has a unique eviction rank");
                aged_hint = aged_pos;
                state.aged_distance = aged_distance;
                state.aged_position = aged_pos;
            }
            node.host_state_ = &state;
            syncDeadHostState(node);
            syncHostDeviceCheckpoint(node);
            syncHostTailEpoch(node);
            return;
        }
        HostStateState& state = *node.host_state_;
        auto& members = state.members;
        members.insert(std::ranges::lower_bound(members, member.group_id, {}, &HostStateMember::group_id), member);
        syncDeadHostState(node);
        rekeyHostState(state);
    }

    void detachHostStateMember(Node& node, const CacheBlockRef& block) noexcept {
        FatalCheck(host_state_ranking_.has_value() && node.host_state_ != nullptr,
                   "a registered Host State block has active Host State ranking");
        auto& ranking = *host_state_ranking_;
        HostStateState& state = *node.host_state_;
        auto& members = state.members;
        const auto it = std::ranges::find(members, &block, &HostStateMember::block);
        FatalCheck(it != members.end(), "a registered Host State block has a boundary member");
        if (members.size() == 1) {
            state.pin_observer.Reset();
            state.suspended_pin_block = nullptr;
            if (!state.suspended_node.has_value()) {
                eraseHostStateOrderNode(state);
                if (state.aged_distance > 0) {
                    eraseAgedHostStateOrderNode(state);
                }
            } else {
                state.suspended_node.reset();
                state.suspended_aged_node.reset();
            }
            state.aged_distance = 0;
            members.clear();
            syncDeadHostState(node);
            syncHostDeviceCheckpoint(node);
            syncHostTailEpoch(node);
            const auto storage_it = state.storage_it;
            node.host_state_ = nullptr;
            ranking.states.erase(storage_it);
            return;
        }
        if (state.suspended_pin_block == &block) {
            state.pin_observer.Reset();
            resumeHostState(&state);
        }
        members.erase(it);
        syncDeadHostState(node);
        rekeyHostState(state);
    }

    void onHostStateBlockWillChange(Node& node, const CacheBlockRef& block) noexcept {
        FatalCheck(node.host_state_ != nullptr, "a registered Host State member has boundary Host State state");
        HostStateState& state = *node.host_state_;
        if (state.suspended_pin_block == &block) {
            state.pin_observer.Reset();
            resumeHostState(&state);
        }
    }

    void onHostStateMemberChange(Node& node) noexcept {
        FatalCheck(node.host_state_ != nullptr, "a registered Host State member has boundary Host State state");
        rekeyHostState(*node.host_state_);
    }

    void setHostStateMemberOnDisk(Node& node, std::uint32_t group_id, bool on_disk) noexcept {
        FatalCheck(node.host_state_ != nullptr, "a registered Host State member has boundary Host State state");
        HostStateState& state = *node.host_state_;
        const auto it = std::ranges::find(state.members, group_id, &HostStateMember::group_id);
        FatalCheck(it != state.members.end(), "a Disk-paired Host State block has a boundary member");
        if (it->on_disk == on_disk) {
            return;
        }
        it->on_disk = on_disk;
        rekeyHostState(state);
    }

    void updateDiskOrphanList(Node& node, bool was_disk_orphan) noexcept {
        const bool now_disk_orphan = isDiskOrphan(node);
        if (now_disk_orphan == was_disk_orphan) {
            return;
        }
        if (now_disk_orphan) {
            node.prev_disk_orphan = last_disk_orphan_;
            (last_disk_orphan_ != nullptr ? last_disk_orphan_->next_disk_orphan : first_disk_orphan_) = &node;
            last_disk_orphan_ = &node;
            return;
        }
        (node.prev_disk_orphan != nullptr ? node.prev_disk_orphan->next_disk_orphan : first_disk_orphan_) =
            node.next_disk_orphan;
        (node.next_disk_orphan != nullptr ? node.next_disk_orphan->prev_disk_orphan : last_disk_orphan_) =
            node.prev_disk_orphan;
        node.prev_disk_orphan = nullptr;
        node.next_disk_orphan = nullptr;
    }

    void clearGdsSubtreeState() noexcept {
        first_disk_orphan_ = nullptr;
        last_disk_orphan_ = nullptr;
        for (auto& node : node_storage_) {
            node.children_with_any_ckpt = 0;
            node.children_with_lower_ckpt = 0;
            node.children_with_host_ckpt = 0;
            node.children_with_dev_ckpt = 0;
            node.prev_disk_orphan = nullptr;
            node.next_disk_orphan = nullptr;
        }
    }

    // Generic field-adapter trait for independent OR reachability fields on BoundaryTree::Node.
    template <auto SelfMethod, std::int32_t Node::*ChildField>
    struct NodeOrTrait {
        const char* underflow_msg;

        Node* Parent(Node* n) const noexcept { return n->parent; }
        bool Valid(Node* n) const noexcept { return n != nullptr; }
        bool Self(Node* n) const noexcept { return (n->*SelfMethod)(); }
        std::int32_t ChildCount(Node* n) const noexcept { return n->*ChildField; }
        subtree_or::ChildCountChange AddChildDelta(Node* n, std::int32_t delta) const noexcept {
            const std::int32_t old_count = n->*ChildField;
            const std::int32_t new_count = old_count + delta;
            FatalCheck(new_count >= 0, underflow_msg);
            n->*ChildField = new_count;
            return {old_count, new_count};
        }
    };

    using LowerCkptTrait = NodeOrTrait<&Node::HasLowerCheckpoint, &Node::children_with_lower_ckpt>;
    using HostCkptTrait = NodeOrTrait<&Node::HasHostCheckpoint, &Node::children_with_host_ckpt>;
    using DevCkptTrait = NodeOrTrait<&Node::IsDeviceCheckpointNode, &Node::children_with_dev_ckpt>;

    static LowerCkptTrait lowerCkptTrait() noexcept {
        return LowerCkptTrait{"a boundary node has a negative count of children with lower-tier checkpoints"};
    }
    static HostCkptTrait hostCkptTrait() noexcept {
        return HostCkptTrait{"a boundary node has a negative count of children with host checkpoints"};
    }
    static DevCkptTrait devCkptTrait() noexcept {
        return DevCkptTrait{"a boundary node has a negative count of children with device checkpoints"};
    }

    // Fused single-pass lockstep upward propagation for all four GDS OR reachability
    // dimensions (`any`, `lower`, `host`, `dev`). Keeping them in one ancestor walk
    // handles the coupling `IsDeviceCheckpointNode(u) = OnDevice(u) && HasAnyCkptInSubtree(u)`
    // while touching each ancestor's cache line once even on unbranched worst-case flips.
    void propagateGdsFromParent(Node* start_parent, std::int32_t any_delta, std::int32_t lower_delta,
                                std::int32_t host_delta, std::int32_t dev_delta, bool notify_disk_observer) noexcept {
        auto lower_trait = lowerCkptTrait();
        auto host_trait = hostCkptTrait();
        Node* disk_leaf_promoted = nullptr;
        for (Node* anc = start_parent; anc != nullptr && (any_delta | lower_delta | host_delta | dev_delta) != 0;
             anc = anc->parent) {
            if ((any_delta | dev_delta) != 0) {
                const bool had_any = anc->HasAnyCkptInSubtree();
                const bool had_dev = anc->HasDevCkptInSubtree();
                const bool was_disk_orphan = isDiskOrphan(*anc);
                if (any_delta != 0) {
                    const std::int32_t old_any_children = anc->children_with_any_ckpt;
                    anc->children_with_any_ckpt += any_delta;
                    FatalCheck(anc->children_with_any_ckpt >= 0,
                               "a boundary node has a negative count of children with any-tier checkpoints");
                    if (notify_disk_observer && disk_gds_observer_ && old_any_children == 1 &&
                        anc->children_with_any_ckpt == 0 && anc->state_entries_[kDisk] > 0) {
                        disk_leaf_promoted = anc;
                    }
                }
                if (dev_delta != 0) {
                    anc->children_with_dev_ckpt += dev_delta;
                    FatalCheck(anc->children_with_dev_ckpt >= 0,
                               "a boundary node has a negative count of children with device checkpoints");
                }
                const bool now_any = anc->HasAnyCkptInSubtree();
                if (now_any != had_any) {
                    updateDiskOrphanList(*anc, was_disk_orphan);
                }
                const bool now_dev = anc->HasDevCkptInSubtree();
                any_delta = (now_any ? 1 : 0) - (had_any ? 1 : 0);
                dev_delta = (now_dev ? 1 : 0) - (had_dev ? 1 : 0);
            }
            if (lower_delta != 0) {
                lower_delta = subtree_or::ApplyParentStep(lower_trait, anc, lower_delta);
            }
            if (host_delta != 0) {
                host_delta = subtree_or::ApplyParentStep(host_trait, anc, host_delta);
            }
        }
        if (disk_leaf_promoted != nullptr) {
            disk_gds_observer_(*disk_leaf_promoted, /*state_removed=*/false);
        }
    }

    // Recomputes all four OR subtree reachability counters and the Disk orphan list
    // via a stackless O(N) post-order traversal with O(1) extra space.
    void rebuildGdsSubtreeState() noexcept {
        clearGdsSubtreeState();
        for (Node* root = first_root_; root != nullptr; root = root->next_sibling) {
            Node* cur = root;
            Node* prev = nullptr;
            while (cur != nullptr) {
                if (prev == cur->parent) {
                    if (cur->first_child != nullptr) {
                        prev = cur;
                        cur = cur->first_child;
                        continue;
                    }
                } else if (prev != nullptr && prev->next_sibling != nullptr) {
                    Node* next = prev->next_sibling;
                    prev = cur;
                    cur = next;
                    continue;
                }
                if (isDiskOrphan(*cur)) {
                    updateDiskOrphanList(*cur, /*was_disk_orphan=*/false);
                }
                if (cur->parent != nullptr) {
                    Node& parent = *cur->parent;
                    if (cur->HasAnyCkptInSubtree()) ++parent.children_with_any_ckpt;
                    if (cur->HasLowerCkptInSubtree()) ++parent.children_with_lower_ckpt;
                    if (cur->HasHostCkptInSubtree()) ++parent.children_with_host_ckpt;
                    if (cur->HasDevCkptInSubtree()) ++parent.children_with_dev_ckpt;
                }
                prev = cur;
                cur = (cur == root) ? nullptr : cur->parent;
            }
        }
    }

    // Takes a childless node nothing holds out of the tree, with its tail hint.
    void erase(Node& node) noexcept {
        FatalCheck(unheld(node) && node.first_child == nullptr && node.closed_pairs_ == 0 &&
                       node.disk_host_pairs_ == 0 && node.pinned_host_entries_ == 0 && node.host_state_ == nullptr &&
                       !node.HasCheckpointBoundaryInSubtree() && node.children_with_any_ckpt == 0 &&
                       node.children_with_lower_ckpt == 0 && node.children_with_host_ckpt == 0 &&
                       node.children_with_dev_ckpt == 0 && node.prev_checkpointless_host_leaf == nullptr &&
                       node.next_checkpointless_host_leaf == nullptr && first_checkpointless_host_leaf_ != &node &&
                       last_checkpointless_host_leaf_ != &node && node.prev_device_checkpoint == nullptr &&
                       node.next_device_checkpoint == nullptr && first_device_checkpoint_ != &node &&
                       last_device_checkpoint_ != &node && node.prev_disk_orphan == nullptr &&
                       node.next_disk_orphan == nullptr && first_disk_orphan_ != &node && last_disk_orphan_ != &node,
                   "only a childless node nothing holds leaves the tree");
        if (node.locally_dead_or_gap_) {
            node.locally_dead_or_gap_ = false;
            --locally_dead_or_gap_nodes_;
            FatalCheck(locally_dead_or_gap_nodes_ >= 0, "dead/gap boundary node count underflowed");
        }
        // Nothing hangs under a tail, so a tail hash leaves the tail table
        // exactly when nothing holds its node.
        tails_.Remove(node.hash);
        // A candidate the last release queued for this node leaves with it
        // (the walk queues what is left above), so taking a chain from below
        // queues one node, not one per page.
        if (!dead_candidates_.empty() && dead_candidates_.back() == node.hash) {
            dead_candidates_.pop_back();
        }
        if (node.parent != nullptr) {
            Node& parent = *node.parent;
            if (node.routes.ram_route || node.routes.disk_route) {
                parent.routes.ChangeChildRoutes(node.routes.ram_route, node.routes.disk_route, false, false);
                if (track_routes_) route_changes_.parents.insert(parent.hash);
            }
            (node.prev_sibling != nullptr ? node.prev_sibling->next_sibling : parent.first_child) = node.next_sibling;
            (node.next_sibling != nullptr ? node.next_sibling->prev_sibling : parent.last_child) = node.prev_sibling;
        } else {
            (node.prev_sibling != nullptr ? node.prev_sibling->next_sibling : first_root_) = node.next_sibling;
            (node.next_sibling != nullptr ? node.next_sibling->prev_sibling : last_root_) = node.prev_sibling;
        }
        if (auto* sink = PrefixMutations()) {
            sink->Emit(PrefixMutationEvent{.kind = PrefixMutationKind::kBoundaryErase, .hash = node.hash});
        }
        if (host_closed_walks_ != nullptr) [[unlikely]] {
            host_closed_walks_->erase(&node);
        }
        // Erase by iterator: the node's own key must not be read after the
        // node is gone.
        const auto entry = nodes_.ExtractObject(node.hash, node);
        FatalCheck(entry != node_storage_.end(), "a removed boundary keeps its index entry");
        node_storage_.erase(entry);
    }

    void queue(const ContentHash& hash) {
        if (dead_candidates_.empty() || dead_candidates_.back() != hash) {
            dead_candidates_.push_back(hash);
        }
    }

    // Every path to a borrowed pin is contiguous, even after the pin is
    // released. On detach, clear ancestors up to the first unmarked node
    // before the path breaks or the index entry goes away.
    void forgetDevicePins(const Node* node) noexcept {
        while (node && node->device_segment_ != device_ranking_->order.end() &&
               node->device_segment_->second.pinned_block) {
            node->device_segment_->second.pinned_block = nullptr;
            node = node->parent;
        }
    }

    Config config_;
    // One control-thread pool per ranked tree. Each segment reserves the
    // configured page width, so nodes and member arrays reuse two size classes.
    // The order and all its segments must die before the backing resource.
    struct DeviceRanking {
        // Clang 18 needs a user-provided constructor for optional::emplace
        // to recognize this nested type while BoundaryTree is incomplete.
        DeviceRanking() {}

        std::pmr::unsynchronized_pool_resource memory;
        DeviceOrder order{&memory};
        // A hit refreshes consecutive boundaries in the same access epoch.
        DeviceOrder::iterator hint{order.end()};
    };
    struct HostStateRanking {
        HostStateRanking() {
            for (std::size_t i = 0; i < kNumHostStateBuckets; ++i) {
                hints[i] = buckets[i].end();
                aged_hints[i] = aged_buckets[i].end();
            }
        }

        std::pmr::unsynchronized_pool_resource memory;
        std::array<HostStateOrder, kNumHostStateBuckets> buckets{
            HostStateOrder{&memory}, HostStateOrder{&memory}, HostStateOrder{&memory},
            HostStateOrder{&memory}, HostStateOrder{&memory}, HostStateOrder{&memory},
        };
        std::array<HostStateOrder::iterator, kNumHostStateBuckets> hints{};
        std::array<AgedHostStateOrder, kNumHostStateBuckets> aged_buckets{
            AgedHostStateOrder{&memory}, AgedHostStateOrder{&memory}, AgedHostStateOrder{&memory},
            AgedHostStateOrder{&memory}, AgedHostStateOrder{&memory}, AgedHostStateOrder{&memory},
        };
        std::array<AgedHostStateOrder::iterator, kNumHostStateBuckets> aged_hints{};
        Node* first_dead_host_state{nullptr};
        Node* last_dead_host_state{nullptr};
        Node* first_host_device_ckpt{nullptr};
        Node* last_host_device_ckpt{nullptr};
        std::unordered_map<std::uint64_t, Node*> host_tails_by_epoch;
        std::unordered_map<std::uint64_t, std::vector<const Node*>> device_ckpts_by_epoch;
        std::unordered_set<std::uint64_t> active_superseded_epochs;
        bool device_ckpts_seeded{false};
        // Declared last so every HostStateState (and its pin_observer) is
        // destroyed before `buckets`, `aged_buckets`, and `memory`.
        std::pmr::list<HostStateState> states{&memory};
    };
    std::optional<DeviceRanking> device_ranking_;
    std::optional<HostStateRanking> host_state_ranking_;
    CheckpointTree* checkpoints_;
    LowerTierEntriesObserver lower_tier_entries_observer_;
    DiskGdsObserver disk_gds_observer_;
    HostLeafObserver host_leaf_observer_;
    bool gds_enabled_{false};
    bool invalidating_disk_entries_{false};
    bool track_routes_{false};
    RouteChanges route_changes_;
    // Node-based, so nodes, with the keys they own, keep their addresses
    // across rehashes.
    using NodeList = std::pmr::list<Node>;
    using NodeIterator = NodeList::iterator;
    struct NodeKey {
        const ContentHash& operator()(NodeIterator node) const noexcept { return node->hash; }
    };
    // Each node and its key live in stable pooled list storage. Index rehash and
    // backward-shift erase move handles only; Holds and traversal links stay
    // valid until their own node's ordinary last-holder removal.
    FixedSlotResource node_memory_{SlotShape::ListNodeOf<Node>(), 256, std::pmr::new_delete_resource()};
    NodeList node_storage_{&node_memory_};
    // Answers node_storage_.end() for an absent hash.
    FlatPointerIndex<NodeIterator, ContentHash, NodeKey, std::hash<ContentHash>> nodes_{node_storage_.end()};
    Node* first_root_{nullptr};
    Node* last_root_{nullptr};
    Node* first_host_leaf_{nullptr};
    Node* last_host_leaf_{nullptr};
    Node* first_checkpointless_host_leaf_{nullptr};
    Node* last_checkpointless_host_leaf_{nullptr};
    Node* first_device_checkpoint_{nullptr};
    Node* last_device_checkpoint_{nullptr};
    Node* first_disk_orphan_{nullptr};
    Node* last_disk_orphan_{nullptr};
    // How many nodes have HasHostKvDuplicate.
    std::int32_t host_kv_duplicates_{0};
    // How many nodes currently satisfy isLocallyDeadOrGap.
    std::int32_t locally_dead_or_gap_nodes_{0};
    // What Host SLRU's write-through drains learned (HostClosedWalk). Kept out
    // of the nodes and allocated by the first Mark, so that default LRU keeps
    // BoundaryTree::Node identical in size and avoids per-entry work.
    struct HostClosedState {
        HostClosedWalk walk{HostClosedWalk::kVerified};
        Node* gap_next{nullptr};
    };
    using HostClosedWalks = std::unordered_map<const Node*, HostClosedState>;
    HostClosedWalks& ensureHostClosedWalks() {
        if (host_closed_walks_ == nullptr) {
            host_closed_walks_ = std::make_unique<HostClosedWalks>();
        }
        return *host_closed_walks_;
    }
    bool hasHostClosedWalk(const Node& node, HostClosedWalk walk) const noexcept {
        if (host_closed_walks_ == nullptr) {
            return false;
        }
        const auto it = host_closed_walks_->find(&node);
        return it != host_closed_walks_->end() && it->second.walk == walk;
    }
    // Forgets what `node` knows of this kind, and what the nodes under it
    // learned through it: as neither kind has a hole, the search ends at the
    // first node without one. Other branches keep theirs, and whatever a drain
    // learned is forgotten at most once.
    void forgetHostClosedWalks(Node& node, HostClosedWalk walk) noexcept {
        const auto forget = [&](const Node& known) {
            if (!hasHostClosedWalk(known, walk)) {
                return false;
            }
            host_closed_walks_->erase(&known);
            return true;
        };
        if (!forget(node)) {
            return;
        }
        Node* current = node.first_child;
        while (current != nullptr) {
            if (forget(*current) && current->first_child != nullptr) {
                current = current->first_child;
                continue;
            }
            while (current != &node && current->next_sibling == nullptr) {
                current = current->parent;
            }
            current = current == &node ? nullptr : current->next_sibling;
        }
    }
    [[gnu::noinline]] void onHostClosedEntryChanged(Node& node, std::int32_t delta) noexcept {
        forgetHostClosedWalks(node, delta > 0 ? HostClosedWalk::kGap : HostClosedWalk::kVerified);
    }
    [[gnu::noinline]] void onHostClosedNodeReparented(Node& node) noexcept {
        forgetHostClosedWalks(node, HostClosedWalk::kVerified);
        forgetHostClosedWalks(node, HostClosedWalk::kGap);
    }

    std::unique_ptr<HostClosedWalks> host_closed_walks_;
    TailTable tails_;
    std::deque<ContentHash> dead_candidates_;
};

inline BoundaryTree::Hold::Hold(Hold&& other) noexcept
    : node_{std::exchange(other.node_, nullptr)},
      kind_{other.kind_},
      tier_{other.tier_},
      state_{other.state_},
      closed_{other.closed_},
      paired_{std::exchange(other.paired_, false)},
      disk_paired_{std::exchange(other.disk_paired_, false)} {}

inline BoundaryTree::Hold& BoundaryTree::Hold::operator=(Hold&& other) noexcept {
    if (this != &other) {
        reset();
        node_ = std::exchange(other.node_, nullptr);
        kind_ = other.kind_;
        tier_ = other.tier_;
        state_ = other.state_;
        closed_ = other.closed_;
        paired_ = std::exchange(other.paired_, false);
        disk_paired_ = std::exchange(other.disk_paired_, false);
    }
    return *this;
}

inline void BoundaryTree::Hold::SetPaired(bool paired) noexcept {
    if (node_ == nullptr || paired == paired_) {
        return;
    }
    FatalCheck(kind_ == Kind::kEntry && closed_, "only a prefix-closed group's entry pairs across tiers");
    paired_ = paired;
    node_->tree_->changePairs(*node_, paired ? 1 : -1);
}

inline void BoundaryTree::Hold::SetDiskPaired(bool paired) noexcept {
    if (node_ == nullptr || paired == disk_paired_) {
        return;
    }
    FatalCheck(kind_ == Kind::kEntry && tier_ == kHost, "only a Host entry pairs with Disk");
    disk_paired_ = paired;
    node_->tree_->changeDiskPairs(*node_, paired ? 1 : -1);
}

inline void BoundaryTree::Hold::reset() noexcept {
    if (node_ != nullptr) {
        node_->tree_->release(*this);
    }
}

}  // namespace tokenspeed
