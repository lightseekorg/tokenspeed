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

#include "cache/coordinator/recovery_index.h"

#include "cache/coordinator/gds_coverage.h"

#include "cache/prefix/flat_pointer_index.h"

#include "core/profile_span.h"

#include <algorithm>
#include <array>
#include <bit>
#include <limits>
#include <list>
#include <unordered_map>
#include <unordered_set>
#include <variant>
#include <utility>

#include "cache/coordinator/cache_store.h"
#include "cache/coordinator/recovery_route.h"

namespace tokenspeed {
namespace {
enum Column : std::size_t { kDevice, kHost, kHostPending, kDisk, kHostDisk, kHostDiskPending, kColumns };
using Counts = std::array<std::int32_t, kColumns>;
std::size_t PhysicalColumn(CacheTier tier) {
    switch (tier) {
        case CacheTier::kDevice:
            return kDevice;
        case CacheTier::kHost:
            return kHost;
        case CacheTier::kDisk:
            return kDisk;
    }
    FatalCheck(false, "unknown recovery tier");
    return kDevice;
}
void UpdateUnions(Counts& values, bool pending) {
    values[kHostPending] = values[kHost] || pending;
    values[kHostDisk] = values[kHost] || values[kDisk];
    values[kHostDiskPending] = values[kHostPending] || values[kDisk];
}
}  // namespace
struct RecoveryIndex::Impl {
    struct RangeKey {
        CacheKey last;
        unsigned level;
        bool operator==(const RangeKey&) const = default;
    };
    struct RangeHash {
        std::size_t operator()(const RangeKey& key) const {
            return CacheKeyHash{}(key.last) ^ (std::size_t{key.level} * 0x9e3779b9U);
        }
    };
    struct Record;
    struct Node : std::enable_shared_from_this<Node> {
        Impl& owner;
        std::size_t slot;
        RangeKey key;
        std::int32_t first;
        std::int32_t past_end;
        std::shared_ptr<Node> left;
        std::shared_ptr<Node> right;
        std::optional<CacheKey> previous;
        Counts counts{};
        bool pending{false};
        std::vector<Node*> parents;
        std::vector<Record*> watchers;
        std::list<Node*>::iterator leaf_position{};
        bool listed{false};
        std::uint64_t visited{0};
        Node(Impl& owner, RangeKey key, std::int32_t first, std::int32_t end)
            : owner{owner}, slot{owner.AcquireNodeSlot()}, key{key}, first{first}, past_end{end} {}
        ~Node() {
            if (left) {
                std::erase(left->parents, this);
                if (right) std::erase(right->parents, this);
            } else if (listed) {
                owner.layout.reset();
                owner.leaves.erase(leaf_position);
            }
            owner.ranges.ExtractObject(key, *this);
            owner.ReleaseNodeSlot(slot);
        }
    };
    struct Record {
        ContentHash hash;
        std::int32_t tokens;
        std::vector<std::vector<std::shared_ptr<Node>>> roots;
        Entry entry;
        std::int32_t split_tokens{0};
        bool device_tail{false};
        bool counted{false};
        bool queued{false};
        std::uint64_t visited{0};
        Record(ContentHash hash, std::int32_t tokens, std::size_t groups) : hash{hash}, tokens{tokens}, roots(groups) {}
        ~Record() {
            for (const auto& group : roots)
                for (const auto& root : group) std::erase(root->watchers, this);
        }
    };

    const CacheStore& store;
    // Declared before records: registration roots are destroyed while both
    // node registries still exist. Parents are non-owning; children own ranges.
    struct NodeKey {
        const RangeKey& operator()(const Node* node) const { return node->key; }
    };
    FlatPointerIndex<Node*, RangeKey, NodeKey, RangeHash> ranges{nullptr};
    std::list<Node*> leaves;
    // Coordinates depend on leaf keys and their parents. Residency changes only affect routes.
    std::shared_ptr<const RecoveryLayout> layout;
    // Records own the range DAG. An index slot stays with each live range;
    // a retired slot links to the next one without allocating at destruction.
    static constexpr auto kNoSlot = std::numeric_limits<std::size_t>::max();
    std::vector<std::size_t> next_free_slot;
    std::size_t first_free_slot{kNoSlot};
    std::size_t AcquireNodeSlot() {
        if (first_free_slot == kNoSlot) {
            next_free_slot.push_back(kNoSlot);
            return next_free_slot.size() - 1;
        }
        const auto slot = first_free_slot;
        first_free_slot = next_free_slot[slot];
        return slot;
    }
    void ReleaseNodeSlot(std::size_t slot) {
        next_free_slot[slot] = first_free_slot;
        first_free_slot = slot;
    }
    std::unordered_map<ContentHash, std::unique_ptr<Record>> records;
    std::size_t batch_depth{0};
    std::vector<Record*> queued;
    std::uint64_t epoch{0};
    std::uint64_t route_updates{0};
    std::uint64_t range_visits{0};
    std::uint64_t disk_route_losses{0};
    std::size_t ready{0}, device_ready{0}, pending{0}, disk_recoverable{0}, broken{0};
    explicit Impl(const CacheStore& store) : store{store} {}

    CacheKey KeyAt(const Record& record, std::size_t group, std::int32_t block) const {
        if (store.GroupIsState(group))
            return CacheKey{.group_id = static_cast<std::uint32_t>(group), .content_hash = record.hash};
        const auto per_page = store.BlocksPerBoundary(static_cast<std::int32_t>(group));
        const auto page = block / per_page;
        return CacheKey{.group_id = static_cast<std::uint32_t>(group),
                        .content_hash = page < record.tokens / store.PrefixGranularity()
                                            ? store.Checkpoints().PrefixHashAt(record.hash, page)
                                            : record.hash,
                        .page_offset = block % per_page};
    }

    std::shared_ptr<Node> Intern(const Record& record, std::size_t group, std::int32_t first, unsigned level) {
        const auto count = std::int32_t{1} << level;
        const auto end = first + count;  // bounded by the validated interval's exclusive end
        const RangeKey key{KeyAt(record, group, end - 1), level};
        if (auto* node = ranges.Find(key)) {
            FatalCheck(node->first == first, "one recovery range has one logical interval");
            return node->shared_from_this();
        }
        auto node = std::make_shared<Node>(*this, key, first, end);
        if (level > 0) {
            node->left = Intern(record, group, first, level - 1);
            node->right = Intern(record, group, first + count / 2, level - 1);
            node->left->parents.push_back(node.get());
            node->right->parents.push_back(node.get());
            for (std::size_t i = 0; i < node->counts.size(); ++i)
                node->counts[i] = node->left->counts[i] + node->right->counts[i];
        } else {
            if (!store.GroupIsState(group) && first > 0) node->previous = KeyAt(record, group, first - 1);
            node->counts[0] = store.Groups()[group].Index().Contains(store.DevicePool(), key.last);
            node->counts[1] = store.HostPool() && store.Groups()[group].Index().Contains(*store.HostPool(), key.last);
            node->pending = store.HasReservedHostKey(key.last);
            node->counts[kDisk] =
                store.DiskPool() && store.Groups()[group].Index().Contains(*store.DiskPool(), key.last);
            UpdateUnions(node->counts, node->pending);
            node->leaf_position = leaves.insert(leaves.end(), node.get());
            layout.reset();
            node->listed = true;
        }
        ranges.FindOrInsert(key, [&] { return node.get(); });
        return node;
    }

    void AddRange(Record& record, std::size_t group, std::int32_t first, std::int32_t end) {
        while (first < end) {
            auto count = std::bit_floor(static_cast<std::uint32_t>(end - first));
            while (static_cast<std::uint32_t>(first) % count != 0) count >>= 1;
            record.roots[group].push_back(Intern(record, group, first, std::countr_zero(count)));
            first += static_cast<std::int32_t>(count);
        }
    }

    std::int32_t Missing(const Node& node, std::int32_t first, std::int32_t end, std::size_t tier) {
        ++range_visits;
        if (node.past_end <= first || node.first >= end || node.counts[tier] == node.past_end - node.first) return end;
        if (!node.left) return node.first;
        const auto at = Missing(*node.left, first, end, tier);
        return at != end ? at : Missing(*node.right, first, end, tier);
    }

    template <typename MissingRange, typename ReadCounts>
    Entry Resolve(const Record& record, bool allow_copy, const MissingRange& missing, const ReadCounts& counts,
                  Record* resident = nullptr) const {
        const auto resolve = [&](std::size_t host_column, bool copy) {
            return ResolveRecoveryRanges(store, record.tokens, store.HostPool() != nullptr, true,
                                         [&](std::size_t group, std::int32_t first, std::int32_t end, CacheTier tier) {
                                             const auto column = tier == CacheTier::kDevice ? kDevice : host_column;
                                             for (const auto& root : record.roots[group]) {
                                                 const auto at = missing(*root, first, end, column, copy);
                                                 if (at != end) return at;
                                             }
                                             return end;
                                         });
        };
        Entry result;
        if (resident) {
            result.device_paths.swap(resident->entry.device_paths);
            result.host_paths.swap(resident->entry.host_paths);
            result.disk_paths.swap(resident->entry.disk_paths);
            result.device_paths.clear();
            result.host_paths.clear();
            result.disk_paths.clear();
        }
        auto route = resolve(kHost, false);
        result.ready = route.has_value();
        result.device_ready = route && route->device_only;
        bool include_pending = false;
        if (!route) {
            route = resolve(kHostPending, false);
            include_pending = route.has_value();
        }
        if (!route && store.DiskPool()) route = resolve(kHostDisk, false);
        if (!route && store.DiskPool()) {
            route = resolve(kHostDiskPending, false);
            include_pending = route.has_value();
        }
        if (!route && allow_copy) {
            route = resolve(store.DiskPool() ? kHostDiskPending : kHostPending, true);
            include_pending = route.has_value();
        }
        result.pending = !result.ready && include_pending;
        if (!route) return result;
        if (resident) {
            resident->split_tokens = route->split_tokens;
            resident->device_tail = route->device_tail;
        }
        const auto add = [&](std::size_t group, std::int32_t first, std::int32_t end, CacheTier tier) {
            if (first >= end) return;
            auto& paths = tier == CacheTier::kDevice ? result.device_paths
                          : tier == CacheTier::kHost ? result.host_paths
                                                     : result.disk_paths;
            paths.push_back({KeyAt(record, group, first), KeyAt(record, group, end - 1)});
            if (tier == CacheTier::kDisk) {
                result.disk_recoverable = true;
                if (store.UsesGds())
                    result.disk_read_cost +=
                        static_cast<double>(end - first) * store.EvictionConfig().disk_block_costs.at(group);
            }
        };
        // Split only at residency changes in shared ranges, not once per
        // history key. Disk is a source for the logical Host suffix.
        const auto host_paths = [&](auto&& self, const Node& node, std::size_t group, std::int32_t first,
                                    std::int32_t end) -> void {
            first = std::max(first, node.first);
            end = std::min(end, node.past_end);
            if (first >= end) return;
            const auto& values = counts(node);
            const auto host = values[include_pending ? kHostPending : kHost];
            const auto length = node.past_end - node.first;
            if (host == length || values[kDisk] == 0) {
                add(group, first, end, CacheTier::kHost);
            } else if (host == 0 && values[kDisk] == length) {
                add(group, first, end, CacheTier::kDisk);
            } else {
                self(self, *node.left, group, first, end);
                self(self, *node.right, group, first, end);
            }
        };
        for (const auto& range : route->dependencies) {
            if (range.tier == CacheTier::kDevice) {
                add(range.group, range.first, range.past_end, range.tier);
            } else if (!store.DiskPool()) {
                add(range.group, range.first, range.past_end, CacheTier::kHost);
            } else {
                for (const auto& root : record.roots[range.group])
                    host_paths(host_paths, *root, range.group, range.first, range.past_end);
            }
        }
        return result;
    }

    void Count(const Entry& entry, bool adding) {
        const auto update = [&](std::size_t& total, bool value) {
            if (adding)
                total += value;
            else
                total -= value;
        };
        update(ready, entry.ready);
        update(device_ready, entry.device_ready);
        update(pending, entry.pending);
        update(disk_recoverable, entry.disk_recoverable);
        update(broken, !entry.Available());
    }

    void Refresh(Record& record) {
        ++route_updates;
        if (record.counted) Count(record.entry, false);
        record.entry = Resolve(
            record, false,
            [&](const Node& node, auto first, auto end, auto column, bool) {
                return Missing(node, first, end, column);
            },
            [](const Node& node) -> const Counts& { return node.counts; }, &record);
        Count(record.entry, true);
        record.counted = true;
    }

    void FlushRoutes() {
        for (Record* record : queued) {
            Refresh(*record);
            record->queued = false;
        }
        queued.clear();
    }

    void AdvanceEpoch() {
        ++epoch;
        FatalCheck(epoch != 0, "recovery mutation epoch overflow");
    }

    // A ready diskless route reads one Device prefix, one Host suffix and
    // the exact tail on a single tier. A new Device page beyond the first
    // hole cannot extend that prefix. Removing a copy on the unused tier
    // cannot change the chosen source. State has independent placement.
    bool NeedsRefresh(const Record& record, const Node& leaf, std::size_t column, bool present) const {
        const auto& route = record.entry;
        if (column != kDevice && route.device_ready) return false;
        if (store.DiskPool() || !route.ready) return true;
        if (column != kDevice && (present || column == kHostPending)) return false;
        if (present && route.device_ready) return false;
        const auto group = leaf.key.last.group_id;
        if (store.GroupIsState(group)) return true;
        const auto position = std::int64_t{leaf.first} * store.Geometry()[group].BlockGranularity();
        const auto page = store.PrefixGranularity();
        const auto full = record.tokens - record.tokens % page;
        if (!present) {
            const bool reads_device = position < record.split_tokens || (position >= full && record.device_tail);
            return (column == kDevice) == reads_device;
        }
        return position >= record.split_tokens && position < std::int64_t{record.split_tokens} + page;
    }

    void Changed(Node& leaf, std::size_t column, bool present) {
        const bool disk_loss = column == kDisk && !present;
        // One event visits each shared ancestor and affected point once, in
        // increasing range height. No work depends on unrelated checkpoints.
        AdvanceEpoch();
        std::array<std::vector<Node*>, 32> levels;
        std::vector<Record*> dirty;
        levels[0].push_back(&leaf);
        leaf.visited = epoch;
        for (auto& level : levels) {
            for (Node* node : level) {
                if (node->left)
                    for (std::size_t i = 0; i < node->counts.size(); ++i)
                        node->counts[i] = node->left->counts[i] + node->right->counts[i];
                for (Record* record : node->watchers) {
                    if (record->visited == epoch || record->queued) continue;
                    record->visited = epoch;
                    if (!NeedsRefresh(*record, leaf, column, present)) continue;
                    if (batch_depth && !disk_loss) {
                        if (!record->queued) {
                            record->queued = true;
                            queued.push_back(record);
                        }
                    } else {
                        dirty.push_back(record);
                    }
                }
                for (Node* parent : node->parents) {
                    if (parent->visited == epoch) continue;
                    parent->visited = epoch;
                    levels[parent->key.level].push_back(parent);
                }
            }
        }
        for (Record* record : dirty) {
            const bool available = record->entry.Available();
            Refresh(*record);
            if (disk_loss && available && !record->entry.Available()) ++disk_route_losses;
        }
    }

    void Set(const CacheKey& key, std::size_t column, bool present) {
        auto* leaf = ranges.Find({key, 0});
        if (!leaf) return;
        // Attribute Disk loss against the immediately preceding resident state.
        if (column == kDisk && !present && !queued.empty()) FlushRoutes();
        const auto previous = leaf->counts;
        if (column == kHostPending)
            leaf->pending = present;
        else
            leaf->counts[column] = present;
        UpdateUnions(leaf->counts, leaf->pending);
        if (leaf->counts != previous) Changed(*leaf, column, present);
    }
};

struct RecoveryIndex::PlacementProtection::State {
    const Impl& index;
    enum class Coverage : std::uint8_t { kUnknown, kUnused, kRequired };
    std::vector<Coverage> coverage;

    std::vector<Path> paths;
    explicit State(const Impl& index) : index{index}, coverage(index.next_free_slot.size(), Coverage::kUnknown) {}
    void AddRoot(const Impl::Node& node) {
        if (coverage[node.slot] == Coverage::kRequired) return;
        coverage[node.slot] = Coverage::kRequired;
        const auto* first = &node;
        while (first->left) first = first->left.get();
        paths.push_back({first->key.last, node.key.last});
    }
    void Protect(const Impl::Node& node, std::int32_t first, std::int32_t end) {
        if (first >= node.past_end || end <= node.first) return;
        if (first <= node.first && node.past_end <= end) {
            AddRoot(node);
            return;
        }
        Protect(*node.left, first, end);
        Protect(*node.right, first, end);
    }
    bool IsRequired(const Impl::Node& node) {
        auto& value = coverage[node.slot];
        if (value != Coverage::kUnknown) return value == Coverage::kRequired;
        const bool result = std::ranges::any_of(node.parents, [&](const auto* parent) { return IsRequired(*parent); });
        value = result ? Coverage::kRequired : Coverage::kUnused;
        return result;
    }
    // Node bounds represent required blocks only, including sliding windows
    // and sinks. A complete Host subtree needs no descent.
    template <typename ReadCounts>
    static std::int32_t LastMissing(const Impl::Node& node, std::size_t column, const ReadCounts& counts) {
        const auto count = counts(node)[column];
        if (count == node.past_end - node.first) return -1;
        if (!count) return node.past_end - 1;
        const auto right = LastMissing(*node.right, column, counts);
        return right >= 0 ? right : LastMissing(*node.left, column, counts);
    }
    template <typename ReadCounts>
    void ProtectDevice(const Impl::Record& record, std::size_t column, const ReadCounts& counts) {
        const auto& store = index.store;
        const auto page = store.PrefixGranularity();
        const auto full = record.tokens - record.tokens % page;
        auto split = std::int64_t{0};
        bool needs_device_tail = false;
        for (std::size_t group = 0; group < record.roots.size(); ++group) {
            const auto& roots = record.roots[group];
            if (store.GroupIsState(group)) {
                for (const auto& root : roots)
                    if (!counts(*root)[column]) AddRoot(*root);
                continue;
            }
            const auto grain = store.Geometry()[group].BlockGranularity();
            for (auto it = roots.rbegin(); it != roots.rend(); ++it) {
                const auto last = LastMissing(**it, column, counts);
                if (last < 0) continue;
                const auto end = (std::int64_t{last} + 1) * grain;
                needs_device_tail |= end > full;
                split = std::max(split, (end + page - 1) / page * page);
                break;
            }
        }
        // All groups share one page-aligned split. A missing Host block in
        // the exact tail forces every group to retain its tail on Device.
        for (std::size_t group = 0; group < record.roots.size(); ++group) {
            if (store.GroupIsState(group)) continue;
            const auto end = needs_device_tail
                                 ? std::numeric_limits<std::int32_t>::max()
                                 : static_cast<std::int32_t>(split / store.Geometry()[group].BlockGranularity());
            for (const auto& root : record.roots[group]) Protect(*root, 0, end);
        }
    }
    void ProtectHost(const Impl::Record& record) {
        for (const auto& path : record.entry.host_paths) {
            const auto first = index.ranges.Find({path.first, 0})->first;
            const auto end = index.ranges.Find({path.last, 0})->past_end;
            for (const auto& root : record.roots[path.first.group_id]) Protect(*root, first, end);
        }
    }
};
RecoveryIndex::PlacementProtection::PlacementProtection(const RecoveryIndex& index, CacheTier tier)
    : state_{std::make_unique<State>(*index.impl_)} {
    index.impl_->FlushRoutes();
    _assert(!index.impl_->store.DiskPool() && (tier == CacheTier::kHost || tier == CacheTier::kDevice),
            "placement protection requires a diskless Device or Host pool");
    for (const auto& [hash, record] : index.impl_->records) {
        if (!record->entry.Available()) continue;
        if (tier == CacheTier::kHost)
            state_->ProtectHost(*record);
        else
            state_->ProtectDevice(*record, record->entry.ready ? kHost : kHostPending,
                                  [](const Impl::Node& node) -> const Counts& { return node.counts; });
    }
}
RecoveryIndex::PlacementProtection::~PlacementProtection() = default;
std::span<const RecoveryIndex::Path> RecoveryIndex::PlacementProtection::RequiredPaths() const {
    return state_->paths;
}
bool RecoveryIndex::PlacementProtection::Required(const CacheKey& key) {
    const auto* leaf = state_->index.ranges.Find({key, 0});
    return leaf && state_->IsRequired(*leaf);
}

struct RecoveryIndex::View::State {
    Impl* index;
    std::unordered_map<const Impl::Node*, tokenspeed::Counts> counts;
    std::unordered_map<ContentHash, Entry> routes;
    std::unordered_set<CacheKey, CacheKeyHash> required_device_keys;
    std::uint64_t rejection_epoch{0};
    struct CountUndo {
        const Impl::Node* node;
        std::optional<tokenspeed::Counts> previous;
    };
    struct RouteUndo {
        ContentHash hash;
        std::optional<Entry> previous;
    };
    std::vector<std::variant<CountUndo, RouteUndo>> undo;
    std::vector<std::size_t> transactions;

    explicit State(Impl& index) : index{&index} {}
    State(const State& other) : index{other.index}, counts{other.counts}, routes{other.routes} {}
    void RefreshRejections() {
        index->FlushRoutes();
        if (rejection_epoch == index->epoch) return;
        required_device_keys.clear();
        rejection_epoch = index->epoch;
    }
    void RequireDevicePrefix(const Impl::Record& record, const Impl::Node& leaf) {
        const auto group = leaf.key.last.group_id;
        if (index->store.GroupIsState(group) || !index->store.Groups()[group].Matcher().IsPrefixClosed()) return;
        // An earlier missing full-history key forces an at-least-as-long Host
        // suffix. Failure at this key therefore proves the earlier required
        // keys cannot leave either, until residency or the survivor set changes.
        if (required_device_keys.empty()) required_device_keys.reserve(index->leaves.size());
        std::vector<const Impl::Node*> pending;
        pending.reserve(record.roots[group].size() + 32);
        for (const auto& root : record.roots[group]) pending.push_back(root.get());
        while (!pending.empty()) {
            const auto* node = pending.back();
            pending.pop_back();
            if (node->first > leaf.first) continue;
            if (node->left) {
                pending.push_back(node->left.get());
                pending.push_back(node->right.get());
            } else {
                required_device_keys.insert(node->key.last);
            }
        }
    }
    const tokenspeed::Counts& Counts(const Impl::Node& node) const {
        const auto found = counts.find(&node);
        return found == counts.end() ? node.counts : found->second;
    }
    void SetCounts(const Impl::Node& node, const tokenspeed::Counts& value) {
        const auto previous = counts.find(&node);
        if ((previous == counts.end() ? node.counts : previous->second) == value) return;
        if (!transactions.empty()) {
            undo.emplace_back(
                CountUndo{&node, previous == counts.end() ? std::nullopt : std::optional{previous->second}});
        }
        if (previous == counts.end())
            counts.emplace(&node, value);
        else
            previous->second = value;
    }
    void SetRoute(const ContentHash& hash, Entry value) {
        const auto previous = routes.find(hash);
        if (!transactions.empty()) {
            undo.emplace_back(
                RouteUndo{hash, previous == routes.end() ? std::nullopt : std::optional{previous->second}});
        }
        if (previous == routes.end())
            routes.emplace(hash, std::move(value));
        else
            previous->second = std::move(value);
    }
    void Rollback(std::size_t mark) {
        while (undo.size() > mark) {
            auto& change = undo.back();
            if (auto* count = std::get_if<CountUndo>(&change)) {
                if (count->previous)
                    counts.insert_or_assign(count->node, *count->previous);
                else
                    counts.erase(count->node);
            } else {
                auto& route = std::get<RouteUndo>(change);
                if (route.previous)
                    routes.insert_or_assign(route.hash, std::move(*route.previous));
                else
                    routes.erase(route.hash);
            }
            undo.pop_back();
        }
    }
    std::int32_t Missing(const Impl::Node& node, std::int32_t first, std::int32_t end, std::size_t column,
                         bool allow_device_copy) const {
        if (node.past_end <= first || node.first >= end || Counts(node)[column] == node.past_end - node.first ||
            (column != 0 && allow_device_copy && node.counts[0] == node.past_end - node.first))
            return end;
        if (!node.left) return node.first;
        const auto at = Missing(*node.left, first, end, column, allow_device_copy);
        return at != end ? at : Missing(*node.right, first, end, column, allow_device_copy);
    }
};

RecoveryIndex::PlacementProtection::PlacementProtection(const View& view)
    : state_{std::make_unique<State>(*view.state_->index)} {
    _assert(!state_->index.store.DiskPool(), "Device availability protection uses a diskless view");
    for (const auto& [hash, record] : state_->index.records)
        if (view.At(hash).Available())
            state_->ProtectDevice(*record, kHostPending,
                                  [&](const Impl::Node& node) -> const Counts& { return view.state_->Counts(node); });
}

RecoveryIndex::View::View(const RecoveryIndex& index) : state_{std::make_unique<State>(*index.impl_)} {
    index.impl_->FlushRoutes();
}
RecoveryIndex::View::~View() = default;
RecoveryIndex::View::View(const View& other) : state_{std::make_unique<State>(*other.state_)} {}
RecoveryIndex::View& RecoveryIndex::View::operator=(const View& other) {
    if (this != &other) state_ = std::make_unique<State>(*other.state_);
    return *this;
}
RecoveryIndex::View::View(View&&) noexcept = default;
RecoveryIndex::View& RecoveryIndex::View::operator=(View&&) noexcept = default;

RecoveryIndex::View::Transaction::Transaction(View& view)
    : state_{view.state_.get()}, mark_{state_->undo.size()}, depth_{state_->transactions.size()} {
    state_->transactions.push_back(mark_);
}
RecoveryIndex::View::Transaction::~Transaction() {
    _assert(state_->transactions.size() == depth_ + 1, "recovery trials retire in reverse order");
    if (!committed_) state_->Rollback(mark_);
    state_->required_device_keys.clear();
    state_->transactions.pop_back();
    if (state_->transactions.empty()) state_->undo.clear();
}
void RecoveryIndex::View::Transaction::Commit() {
    committed_ = true;
}

bool RecoveryIndex::View::Present(const CacheKey& key, CacheTier tier) const {
    const auto* node = state_->index->ranges.Find({key, 0});
    return node && state_->Counts(*node)[PhysicalColumn(tier)] != 0;
}

void RecoveryIndex::View::Apply(std::span<const Change> changes) {
    ApplyAndReport(changes);
}

std::vector<ContentHash> RecoveryIndex::View::ApplyAndReport(std::span<const Change> changes) {
    ProfileSpan profile_span{"RecoveryIndex::View::Apply"};
    state_->index->FlushRoutes();
    state_->required_device_keys.clear();
    std::array<std::unordered_set<const Impl::Node*>, 32> levels;
    std::unordered_set<const Impl::Record*> affected;
    for (const auto& change : changes) {
        const auto* node = state_->index->ranges.Find({change.key, 0});
        if (!node) continue;
        auto values = state_->Counts(*node);
        if (values[PhysicalColumn(change.tier)] == change.present) continue;
        values[PhysicalColumn(change.tier)] = change.present;
        UpdateUnions(values, node->pending);
        state_->SetCounts(*node, values);
        levels[0].insert(node);
    }
    for (auto& level : levels) {
        for (const auto* node : level) {
            affected.insert(node->watchers.begin(), node->watchers.end());
            if (node->left) {
                const auto& left = state_->Counts(*node->left);
                const auto& right = state_->Counts(*node->right);
                tokenspeed::Counts values;
                for (std::size_t c = 0; c < values.size(); ++c) values[c] = left[c] + right[c];
                state_->SetCounts(*node, values);
            }
            for (const auto* parent : node->parents) levels[parent->key.level].insert(parent);
        }
    }
    std::vector<ContentHash> changed;
    for (const auto* record : affected) {
        auto route = state_->index->Resolve(
            *record, false,
            [&](const Impl::Node& node, auto first, auto end, auto column, bool copy) {
                return state_->Missing(node, first, end, column, copy);
            },
            [&](const Impl::Node& node) -> const tokenspeed::Counts& { return state_->Counts(node); });
        if (route == At(record->hash)) continue;
        state_->SetRoute(record->hash, std::move(route));
        changed.push_back(record->hash);
    }
    return changed;
}

bool RecoveryIndex::View::TryRemoveDeviceCopy(const CacheKey& key) {
    ProfileSpan profile_span{"RecoveryIndex::View::TryRemoveDeviceCopy"};
    state_->RefreshRejections();
    const auto* leaf = state_->index->ranges.Find({key, 0});
    if (!leaf) return true;
    const auto& counts = state_->Counts(*leaf);
    if (counts[kDevice] == 0) return true;
    if (state_->required_device_keys.contains(key)) return false;
    const bool backed = counts[kHostDiskPending] != 0;
    // Most pressure candidates have no backup. Follow a single parent chain
    // to the first live consumer without allocating a trial's working sets.
    if (!backed)
        for (const auto* node = leaf; node; node = node->parents.size() == 1 ? node->parents.front() : nullptr)
            for (const auto* record : node->watchers)
                if (At(record->hash).Available()) {
                    state_->RequireDevicePrefix(*record, *leaf);
                    return false;
                }

    std::vector<const Impl::Node*> nodes{leaf};
    std::unordered_set<const Impl::Node*> ancestors{leaf};
    for (std::size_t i = 0; i < nodes.size(); ++i)
        for (const auto* parent : nodes[i]->parents)
            if (ancestors.insert(parent).second) nodes.push_back(parent);

    std::vector<const Impl::Record*> affected;
    std::unordered_set<const Impl::Record*> seen;
    std::vector<Entry> routes;
    // Broad shared ranges and recent consumers are more likely to expose an
    // incomplete suffix. Check them first; a successful release still checks
    // every affected route before any overlay mutation.
    for (auto node_it = nodes.rbegin(); node_it != nodes.rend(); ++node_it) {
        const auto* node = *node_it;
        for (auto record_it = node->watchers.rbegin(); record_it != node->watchers.rend(); ++record_it) {
            const auto* record = *record_it;
            if (!At(record->hash).Available()) continue;
            // Every watching point requires this key. No backup means a
            // definite loss; stop before walking the rest of its consumers.
            if (!backed) {
                state_->RequireDevicePrefix(*record, *leaf);
                return false;
            }
            if (!seen.insert(record).second) continue;
            auto route = state_->index->Resolve(
                *record, false,
                [&](const Impl::Node& node, auto first, auto end, auto column, bool copy) {
                    const auto missing = state_->Missing(node, first, end, column, copy);
                    // Pretend just this leaf is absent, without modifying counts.
                    // A same-key Host copy can still fail the legal suffix split.
                    return column == kDevice && first <= leaf->first && leaf->first < end && ancestors.contains(&node)
                               ? std::min(missing, leaf->first)
                               : missing;
                },
                [&](const Impl::Node& node) -> const tokenspeed::Counts& { return state_->Counts(node); });
            if (!route.Available()) {
                state_->RequireDevicePrefix(*record, *leaf);
                return false;
            }
            affected.push_back(record);
            routes.push_back(std::move(route));
        }
    }
    // Device removal changes only its own count column. Each shared ancestor
    // contains this leaf once; Host/Disk unions and unrelated routes stay put.
    for (const auto* node : nodes) {
        auto values = state_->Counts(*node);
        --values[kDevice];
        state_->SetCounts(*node, values);
    }
    for (std::size_t i = 0; i < affected.size(); ++i) state_->SetRoute(affected[i]->hash, std::move(routes[i]));
    return true;
}

const RecoveryIndex::Entry& RecoveryIndex::View::At(const ContentHash& hash) const {
    state_->index->FlushRoutes();
    const auto found = state_->routes.find(hash);
    return found == state_->routes.end() ? state_->index->records.at(hash)->entry : found->second;
}

RecoveryIndex::Entry RecoveryIndex::View::Resolve(const ContentHash& hash, bool allow_device_copy) const {
    if (!allow_device_copy) return At(hash);
    const auto& record = *state_->index->records.at(hash);
    return state_->index->Resolve(
        record, allow_device_copy,
        [&](const Impl::Node& node, auto first, auto end, auto column, bool copy) {
            return state_->Missing(node, first, end, column, copy);
        },
        [&](const Impl::Node& node) -> const tokenspeed::Counts& { return state_->Counts(node); });
}

RecoveryIndex::RecoveryIndex(const CacheStore& store) : impl_{std::make_unique<Impl>(store)} {}
RecoveryIndex::~RecoveryIndex() = default;
RecoveryIndex::MutationBatch::MutationBatch(const RecoveryIndex& index) : index_{index} {
    ++index_.impl_->batch_depth;
}
RecoveryIndex::MutationBatch::~MutationBatch() {
    if (--index_.impl_->batch_depth == 0) index_.impl_->FlushRoutes();
}
RecoveryIndex::Residency::Residency(RecoveryIndex& index, const CacheKey& key, CacheTier tier)
    : index_{&index}, key_{key}, tier_{tier} {
    index.Apply(RecoveryResidencyEvent{key, tier, true});
}
RecoveryIndex::Residency::Residency(Residency&& other) noexcept
    : index_{std::exchange(other.index_, nullptr)}, key_{other.key_}, tier_{other.tier_} {}
RecoveryIndex::Residency& RecoveryIndex::Residency::operator=(Residency&& other) noexcept {
    if (this != &other) {
        Reset();
        index_ = std::exchange(other.index_, nullptr);
        key_ = other.key_;
        tier_ = other.tier_;
    }
    return *this;
}
RecoveryIndex::Residency::~Residency() {
    Reset();
}
void RecoveryIndex::Residency::Reset() noexcept {
    if (index_) {
        index_->Apply(RecoveryResidencyEvent{key_, tier_, false});
        index_ = nullptr;
    }
}
RecoveryIndex::Registration::Registration(RecoveryIndex& index, const ContentHash& hash)
    : index_{&index}, hash_{hash} {}
RecoveryIndex::Registration::Registration(Registration&& other) noexcept
    : index_{std::exchange(other.index_, nullptr)}, hash_{other.hash_} {}
RecoveryIndex::Registration& RecoveryIndex::Registration::operator=(Registration&& other) noexcept {
    if (this != &other) {
        Reset();
        index_ = std::exchange(other.index_, nullptr);
        hash_ = other.hash_;
    }
    return *this;
}
RecoveryIndex::Registration::~Registration() {
    Reset();
}
void RecoveryIndex::Registration::Reset() noexcept {
    if (index_) {
        index_->Remove(hash_);
        index_ = nullptr;
    }
}
RecoveryIndex::Registration RecoveryIndex::Register(const ContentHash& hash, std::int32_t tokens) {
    ProfileSpan profile_span{"RecoveryIndex::Register"};
    auto& impl = *impl_;
    impl.FlushRoutes();
    auto record = std::make_unique<Impl::Record>(hash, tokens, impl.store.Groups().size());
    for (auto i : impl.store.MatchOrder()) {
        if (impl.store.GroupIsState(i)) {
            impl.AddRange(*record, i, 0, 1);
            continue;
        }
        const auto grain = impl.store.Geometry()[i].BlockGranularity();
        const auto window = impl.store.Groups()[i].Matcher().IsPrefixClosed()
                                ? CacheStore::BlockRange{0, tokens / grain + (tokens % grain != 0)}
                                : impl.store.SlidingWindowBlocks(static_cast<std::int32_t>(i), tokens);
        std::vector<CacheStore::BlockRange> required{impl.store.SinkBlocksBelow(static_cast<std::int32_t>(i), window),
                                                     window};
        const auto tail = tokens % impl.store.PrefixGranularity();
        if (tail > 0) {
            const auto base = (tokens - tail) / grain;
            required.push_back({base + impl.store.FirstTailBlockNeeded(static_cast<std::int32_t>(i), tail),
                                base + impl.store.TailBlocksFor(static_cast<std::int32_t>(i), tail)});
        }
        std::ranges::sort(required, {}, &CacheStore::BlockRange::first);
        std::int32_t first = 0, end = 0;
        for (auto range : required) {
            if (range.first >= range.past_end) continue;
            if (range.first > end) {
                impl.AddRange(*record, i, first, end);
                first = range.first;
            }
            end = std::max(end, range.past_end);
        }
        impl.AddRange(*record, i, first, end);
    }
    for (const auto& group : record->roots)
        for (const auto& root : group) root->watchers.push_back(record.get());
    impl.Refresh(*record);
    const auto [it, inserted] = impl.records.emplace(hash, std::move(record));
    FatalCheck(inserted, "one recovery registration per checkpoint");
    impl.AdvanceEpoch();
    return Registration{*this, hash};
}
void RecoveryIndex::Remove(const ContentHash& hash) noexcept {
    ProfileSpan profile_span{"RecoveryIndex::Remove"};
    impl_->FlushRoutes();
    const auto& entry = impl_->records.at(hash)->entry;
    impl_->Count(entry, false);
    impl_->records.erase(hash);
    impl_->AdvanceEpoch();
}
void RecoveryIndex::Apply(const RecoveryResidencyEvent& event) {
    ProfileSpan profile_span{"RecoveryIndex::Residency"};
    impl_->Set(event.key, PhysicalColumn(event.tier), event.present);
}
void RecoveryIndex::Apply(const RecoveryPromiseEvent& event) {
    ProfileSpan profile_span{"RecoveryIndex::Promise"};
    impl_->Set(event.key, kHostPending, event.reserved);
}
const RecoveryIndex::Entry& RecoveryIndex::At(const ContentHash& hash) const {
    impl_->FlushRoutes();
    return impl_->records.at(hash)->entry;
}
std::vector<RecoveryIndex::Leaf> RecoveryIndex::Leaves() const {
    std::vector<Leaf> result;
    result.reserve(impl_->leaves.size());
    for (const auto* node : impl_->leaves) result.push_back({node->key.last, node->previous});
    return result;
}
std::shared_ptr<const RecoveryLayout> RecoveryIndex::Layout(std::span<const Leaf> publication_leaves) const {
    std::vector<Leaf> added;
    std::unordered_set<CacheKey, CacheKeyHash> seen;
    for (const auto& leaf : publication_leaves) {
        if (!impl_->ranges.Find({leaf.key, 0}) && seen.insert(leaf.key).second) added.push_back(leaf);
    }
    if (added.empty() && impl_->layout) return impl_->layout;
    auto leaves = Leaves();
    leaves.insert(leaves.end(), added.begin(), added.end());
    auto layout = std::make_shared<RecoveryLayout>(std::move(leaves));
    // A preview may introduce keys that never reach the committed index.
    if (added.empty()) impl_->layout = layout;
    return layout;
}
RecoveryIndex::Stats RecoveryIndex::GetStats() const {
    impl_->FlushRoutes();
    return {impl_->records.size(),   impl_->ranges.size(),    impl_->leaves.size(),
            impl_->route_updates,    impl_->range_visits,     impl_->ready,
            impl_->device_ready,     impl_->pending,          impl_->broken,
            impl_->disk_recoverable, impl_->disk_route_losses};
}
}  // namespace tokenspeed
