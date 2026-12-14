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

#include "cache/coordinator/gds_rank_worker.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "utils.h"

namespace tokenspeed {
namespace {

constexpr std::uint32_t kInvalidId = 0;

// Compact bitflags per (bnode_id, group_id, page_offset) in the mirror.
constexpr std::uint8_t kBitDevice = 1u << 0;
constexpr std::uint8_t kBitHost = 1u << 1;
constexpr std::uint8_t kBitDisk = 1u << 2;
constexpr std::uint8_t kBitPromise = 1u << 3;
constexpr std::uint8_t kBitDevDemoted = 1u << 4;
constexpr std::uint8_t kBitHostDemoted = 1u << 5;

struct PackedBlockKey {
    std::uint32_t bnode_id{0};
    std::uint16_t group_id{0};
    std::uint16_t page_offset{0};
    bool operator==(const PackedBlockKey&) const = default;
};

struct PackedBlockKeyHash {
    std::size_t operator()(const PackedBlockKey& k) const noexcept {
        std::uint64_t v = (static_cast<std::uint64_t>(k.bnode_id) << 32) |
                          (static_cast<std::uint64_t>(k.group_id) << 16) | static_cast<std::uint64_t>(k.page_offset);
        v ^= v >> 33;
        v *= 0xff51afd7ed558ccdULL;
        v ^= v >> 33;
        v *= 0xc4ceb9fe1a85ec53ULL;
        v ^= v >> 33;
        return static_cast<std::size_t>(v);
    }
};

struct BNode {
    ContentHash hash{};
    std::uint32_t id{kInvalidId};
    std::uint32_t parent_id{kInvalidId};
    std::int32_t boundary_tokens{0};
    std::int32_t tail_tokens{0};
    bool alive{false};
    bool linked{false};

    // Per-tier block counts & exact integer capacity units on this boundary.
    std::int32_t dev_kv_blocks{0};
    std::int32_t dev_state_blocks{0};
    std::int32_t host_kv_blocks{0};
    std::int32_t host_state_blocks{0};
    std::int32_t disk_kv_blocks{0};
    std::int32_t disk_state_blocks{0};
    std::int32_t promise_kv_blocks{0};
    std::int32_t promise_state_blocks{0};

    // Prefix-closed group block counts on this boundary (for exact route availability).
    std::int32_t dev_closed_blocks{0};
    std::int32_t ram_closed_blocks{0};   // Host or Promise
    std::int32_t disk_closed_blocks{0};  // Host or Promise or Disk
    std::int32_t host_or_promise_state_blocks{0};
    std::int32_t any_lower_state_blocks{0};  // Host or Promise or Disk
    std::int32_t ram_union_state_blocks{0};  // Device or Host or Promise
    std::int32_t any_union_state_blocks{0};  // Device or Host or Promise or Disk

    // Device blocks that ALSO have a lower-tier replica.
    std::int32_t dev_kv_backed_host{0};  // backed by Host or Promise
    std::int32_t dev_kv_backed_disk{0};  // backed by Host or Promise or Disk
    std::int32_t dev_state_backed_host{0};
    std::int32_t dev_state_backed_disk{0};

    // Clean Host blocks (present on Host AND Disk).
    std::int32_t host_disk_clean_blocks{0};

    // Demotion tracking.
    std::int32_t dev_kv_demoted{0};
    std::int32_t dev_state_demoted{0};
    std::int32_t host_kv_demoted{0};
    std::int32_t host_state_demoted{0};

    // Exact LCM-scaled capacity units.
    std::int64_t dev_kv_units{0};
    std::int64_t dev_state_units{0};
    std::int64_t host_kv_units{0};
    std::int64_t host_state_units{0};

    // Disk read costs for blocks on this node:
    // - disk_only_*_cost: blocks present on Disk but NOT on Host/Promise
    // - host_*_disk_cost: blocks currently present on Host (extra Disk read cost if cleaned to Disk)
    double disk_only_kv_cost{0.0};
    double disk_only_state_cost{0.0};
    double host_kv_disk_cost{0.0};
    double host_state_disk_cost{0.0};

    // Checkpoint link & subtree checkpoint counts.
    std::uint32_t ckpt_id{kInvalidId};
    std::int32_t child_count{0};
    std::int32_t ckpts_in_subtree{0};
    std::int32_t lower_ckpts_in_subtree{0};  // Host / Promise / Disk checkpoints in subtree
};

struct CkptNode {
    ContentHash hash{};
    std::uint32_t id{kInvalidId};
    std::uint32_t bnode_id{kInvalidId};
    std::uint32_t parent_ckpt_id{kInvalidId};
    std::int32_t tokens{0};
    double stamp{0.0};
    double host_stamp{0.0};
    bool fresh{true};
    bool alive{false};
    std::uint64_t sequence{0};
};

}  // namespace

struct GdsRankWorker::MirrorState {
    GdsRankConfig cfg;
    std::vector<BNode> bnodes;  // 1-based; index 0 is sentinel
    std::vector<std::uint32_t> free_bnodes;
    std::unordered_map<ContentHash, std::uint32_t> bnode_by_hash;

    std::vector<CkptNode> ckpts;  // 1-based; index 0 is sentinel
    std::vector<std::uint32_t> free_ckpts;
    std::unordered_map<ContentHash, std::uint32_t> ckpt_by_hash;

    std::unordered_map<PackedBlockKey, std::uint8_t, PackedBlockKeyHash> block_flags;
    // Track exact Disk-backed clean Host keys only when Disk tier is enabled (fast O(clean) listing).
    std::unordered_set<PackedBlockKey, PackedBlockKeyHash> host_disk_clean_keys;

    struct OrphanEntry {
        bool demoted;
        std::int32_t depth;
        ContentHash hash;
    };

    // Worker-thread-exclusive scratch buffers reused across buildSnapshot() calls.
    struct SnapshotScratch {
        std::vector<std::uint8_t> visited;
        std::vector<std::uint8_t> dev_prefix_ok;
        std::vector<std::uint8_t> ram_prefix_ok;
        std::vector<std::uint8_t> disk_prefix_ok;
        std::vector<double> disk_prefix_cost;
        std::vector<double> host_suffix_disk_cost;
        std::vector<std::uint32_t> chain;

        std::vector<std::int32_t> closed_dev_split;
        std::vector<std::int32_t> closed_last_missing_ram;
        std::vector<std::int32_t> closed_last_missing_disk;
        std::vector<std::vector<std::int32_t>> swa_last_missing_dev;
        std::vector<std::vector<std::int32_t>> swa_last_missing_ram;
        std::vector<std::vector<std::int32_t>> swa_last_missing_disk;
        std::vector<std::vector<std::int32_t>> swa_sink_first_missing_dev;
        std::vector<std::vector<std::int32_t>> swa_sink_last_missing_ram;
        std::vector<std::vector<std::int32_t>> swa_sink_last_missing_disk;

        std::vector<std::uint8_t> ckpt_available;
        std::vector<std::uint8_t> ckpt_dev_ready;
        std::vector<std::uint8_t> ckpt_ram_ready;
        std::vector<double> ckpt_disk_cost;
        std::vector<std::int32_t> ckpt_split_tokens;
        std::vector<std::uint8_t> ckpt_device_tail;

        std::vector<std::int32_t> avail_ckpts_in_subtree;
        std::vector<std::int32_t> host_state_users;
        std::vector<std::int32_t> host_kv_users;
        std::vector<std::uint32_t> host_kv_single_owner;

        std::vector<std::uint8_t> is_live_dev_node;
        std::vector<std::int32_t> live_dev_nodes_in_subtree;
        std::vector<std::int32_t> remaining_children;
        std::vector<std::uint32_t> bfs_queue;

        std::vector<OrphanEntry> dev_orphans;
    };

    std::uint64_t device_indexed_blocks{0};
    std::uint64_t host_indexed_blocks{0};
    std::int32_t closed_blocks_per_page{0};
    std::vector<std::uint32_t> active_swa_groups;  // non-replayable kSlidingWindow groups
    double device_watermark{0.0};
    double host_watermark{0.0};
    SnapshotScratch scratch;

    explicit MirrorState(const GdsRankConfig& config) : cfg{config} {
        _assert(cfg.group_is_state.size() == cfg.num_groups, "GdsRankConfig::group_is_state size mismatch");
        _assert(cfg.group_is_prefix_closed.size() == cfg.num_groups,
                "GdsRankConfig::group_is_prefix_closed size mismatch");
        _assert(cfg.group_is_sliding.size() == cfg.num_groups, "GdsRankConfig::group_is_sliding size mismatch");
        _assert(cfg.group_is_replayable.size() == cfg.num_groups, "GdsRankConfig::group_is_replayable size mismatch");
        _assert(cfg.group_sliding_window.size() == cfg.num_groups, "GdsRankConfig::group_sliding_window size mismatch");
        _assert(cfg.group_sink_blocks.size() == cfg.num_groups, "GdsRankConfig::group_sink_blocks size mismatch");
        _assert(cfg.group_blocks_per_boundary.size() == cfg.num_groups,
                "GdsRankConfig::group_blocks_per_boundary size mismatch");
        _assert(cfg.group_block_granularity.size() == cfg.num_groups,
                "GdsRankConfig::group_block_granularity size mismatch");
        _assert(cfg.device_group_weights.size() == cfg.num_groups, "GdsRankConfig::device_group_weights size mismatch");
        if (cfg.has_host_tier) {
            _assert(cfg.host_group_weights.size() == cfg.num_groups, "GdsRankConfig::host_group_weights size mismatch");
            _assert(cfg.host_group_packing.size() == cfg.num_groups, "GdsRankConfig::host_group_packing size mismatch");
        }
        bnodes.emplace_back();  // sentinel 0
        ckpts.emplace_back();   // sentinel 0
        for (std::size_t g = 0; g < cfg.num_groups; ++g) {
            if (cfg.group_is_prefix_closed[g]) {
                closed_blocks_per_page += cfg.group_blocks_per_boundary[g];
            }
            if (cfg.group_is_sliding[g] && !cfg.group_is_replayable[g]) {
                _assert(cfg.group_sliding_window[g] > 0,
                        "non-replayable sliding-window group requires positive sliding_window");
                active_swa_groups.push_back(static_cast<std::uint32_t>(g));
            }
        }
    }

    std::uint8_t blockMask(std::uint32_t bnode_id, std::uint32_t group_id, std::int32_t page_offset) const noexcept {
        const auto it = block_flags.find(
            PackedBlockKey{bnode_id, static_cast<std::uint16_t>(group_id), static_cast<std::uint16_t>(page_offset)});
        return it == block_flags.end() ? 0u : it->second;
    }

    std::int32_t expectedClosedBlocks(std::int32_t tail_tokens) const noexcept {
        if (tail_tokens <= 0) return closed_blocks_per_page;
        std::int32_t total = 0;
        for (std::size_t g = 0; g < cfg.num_groups; ++g) {
            if (!cfg.group_is_prefix_closed[g]) continue;
            const std::int32_t bg = cfg.group_block_granularity[g];
            total += CeilDiv(tail_tokens, bg);
        }
        return total;
    }

    std::uint32_t findOrCreateBNode(const ContentHash& hash) {
        if (auto it = bnode_by_hash.find(hash); it != bnode_by_hash.end()) {
            return it->second;
        }
        std::uint32_t id = kInvalidId;
        if (!free_bnodes.empty()) {
            id = free_bnodes.back();
            free_bnodes.pop_back();
            bnodes[id] = BNode{};
        } else {
            id = static_cast<std::uint32_t>(bnodes.size());
            bnodes.emplace_back();
        }
        BNode& node = bnodes[id];
        node.hash = hash;
        node.id = id;
        node.alive = true;
        bnode_by_hash.emplace(hash, id);
        return id;
    }

    void addSubtreeCkpts(std::uint32_t start_bnode, std::int32_t ckpt_delta, std::int32_t lower_delta) noexcept {
        if (ckpt_delta == 0 && lower_delta == 0) return;
        std::uint32_t cur = start_bnode;
        std::size_t guard = 0;
        while (cur != kInvalidId && guard++ < bnodes.size()) {
            BNode& n = bnodes[cur];
            n.ckpts_in_subtree += ckpt_delta;
            n.lower_ckpts_in_subtree += lower_delta;
            if (n.ckpts_in_subtree < 0) n.ckpts_in_subtree = 0;
            if (n.lower_ckpts_in_subtree < 0) n.lower_ckpts_in_subtree = 0;
            cur = n.parent_id;
        }
    }

    bool bnodeHasLowerState(const BNode& n) const noexcept {
        return n.ckpt_id != kInvalidId &&
               (n.host_state_blocks > 0 || n.promise_state_blocks > 0 || n.disk_state_blocks > 0);
    }

    void applyBoundaryLink(const ContentHash& hash, const ContentHash& parent_hash, std::int32_t boundary_tokens,
                           std::int32_t tail_tokens) {
        const std::uint32_t id = findOrCreateBNode(hash);
        const std::uint32_t new_parent = parent_hash.empty() ? kInvalidId : findOrCreateBNode(parent_hash);
        BNode& node = bnodes[id];
        const std::uint32_t old_parent = node.parent_id;
        if (boundary_tokens > 0) {
            node.boundary_tokens = boundary_tokens;
            node.tail_tokens = tail_tokens;
        }
        if (new_parent != old_parent && new_parent != id) {
            // Prevent accidental cycle if out-of-order. A node without children is no one's
            // ancestor, which spares the walk to the root for each newly published page.
            bool creates_cycle = false;
            for (std::uint32_t p = node.child_count > 0 ? new_parent : kInvalidId, steps = 0;
                 p != kInvalidId && steps < 65536; p = bnodes[p].parent_id, ++steps) {
                if (p == id) {
                    creates_cycle = true;
                    break;
                }
            }
            if (!creates_cycle) {
                const std::int32_t sub_ckpts = node.ckpts_in_subtree;
                const std::int32_t sub_lower = node.lower_ckpts_in_subtree;
                if (old_parent != kInvalidId) {
                    --bnodes[old_parent].child_count;
                    addSubtreeCkpts(old_parent, -sub_ckpts, -sub_lower);
                }
                node.parent_id = new_parent;
                if (new_parent != kInvalidId) {
                    ++bnodes[new_parent].child_count;
                    addSubtreeCkpts(new_parent, sub_ckpts, sub_lower);
                }
            }
        }
        node.linked = true;
    }

    void applyBoundaryErase(const ContentHash& hash) {
        const auto it = bnode_by_hash.find(hash);
        if (it == bnode_by_hash.end()) return;
        const std::uint32_t id = it->second;
        BNode& n = bnodes[id];
        if (!n.alive || n.child_count > 0 || n.ckpt_id != kInvalidId || n.ckpts_in_subtree > 0 || n.dev_kv_blocks > 0 ||
            n.dev_state_blocks > 0 || n.host_kv_blocks > 0 || n.host_state_blocks > 0 || n.disk_kv_blocks > 0 ||
            n.disk_state_blocks > 0 || n.promise_kv_blocks > 0 || n.promise_state_blocks > 0) {
            return;
        }
        if (n.parent_id != kInvalidId) {
            if (bnodes[n.parent_id].child_count > 0) --bnodes[n.parent_id].child_count;
            n.parent_id = kInvalidId;
        }
        n.alive = false;
        bnode_by_hash.erase(it);
        free_bnodes.push_back(id);
    }

    void compactIfNeeded() {
        if (bnodes.size() > 1024 && free_bnodes.size() * 2 > bnodes.size()) {
            std::vector<std::uint32_t> remap(bnodes.size(), kInvalidId);
            std::vector<BNode> new_bnodes;
            new_bnodes.reserve(bnode_by_hash.size() + 1);
            new_bnodes.emplace_back();  // sentinel 0
            for (std::uint32_t old_id = 1; old_id < bnodes.size(); ++old_id) {
                if (!bnodes[old_id].alive) continue;
                const auto new_id = static_cast<std::uint32_t>(new_bnodes.size());
                remap[old_id] = new_id;
                new_bnodes.push_back(std::move(bnodes[old_id]));
                new_bnodes[new_id].id = new_id;
            }
            for (std::uint32_t id = 1; id < new_bnodes.size(); ++id) {
                const std::uint32_t old_p = new_bnodes[id].parent_id;
                new_bnodes[id].parent_id = (old_p != kInvalidId && old_p < remap.size()) ? remap[old_p] : kInvalidId;
            }
            for (auto& [h, id] : bnode_by_hash) {
                id = remap[id];
            }
            for (std::uint32_t cid = 1; cid < ckpts.size(); ++cid) {
                if (!ckpts[cid].alive) continue;
                const std::uint32_t old_b = ckpts[cid].bnode_id;
                ckpts[cid].bnode_id = (old_b != kInvalidId && old_b < remap.size()) ? remap[old_b] : kInvalidId;
            }
            std::unordered_map<PackedBlockKey, std::uint8_t, PackedBlockKeyHash> new_flags;
            new_flags.reserve(block_flags.size());
            for (const auto& [pk, mask] : block_flags) {
                const std::uint32_t nb_id = pk.bnode_id < remap.size() ? remap[pk.bnode_id] : kInvalidId;
                if (nb_id == kInvalidId) continue;
                new_flags.emplace(PackedBlockKey{nb_id, pk.group_id, pk.page_offset}, mask);
            }
            block_flags.swap(new_flags);
            if (!host_disk_clean_keys.empty()) {
                std::unordered_set<PackedBlockKey, PackedBlockKeyHash> new_clean;
                new_clean.reserve(host_disk_clean_keys.size());
                for (const auto& pk : host_disk_clean_keys) {
                    const std::uint32_t nb_id = pk.bnode_id < remap.size() ? remap[pk.bnode_id] : kInvalidId;
                    if (nb_id == kInvalidId) continue;
                    new_clean.insert(PackedBlockKey{nb_id, pk.group_id, pk.page_offset});
                }
                host_disk_clean_keys.swap(new_clean);
            }
            bnodes.swap(new_bnodes);
            free_bnodes.clear();
        }
        if (ckpts.size() > 1024 && free_ckpts.size() * 2 > ckpts.size()) {
            std::vector<std::uint32_t> remap(ckpts.size(), kInvalidId);
            std::vector<CkptNode> new_ckpts;
            new_ckpts.reserve(ckpt_by_hash.size() + 1);
            new_ckpts.emplace_back();  // sentinel 0
            for (std::uint32_t old_cid = 1; old_cid < ckpts.size(); ++old_cid) {
                if (!ckpts[old_cid].alive) continue;
                const auto new_cid = static_cast<std::uint32_t>(new_ckpts.size());
                remap[old_cid] = new_cid;
                new_ckpts.push_back(std::move(ckpts[old_cid]));
                new_ckpts[new_cid].id = new_cid;
            }
            for (std::uint32_t cid = 1; cid < new_ckpts.size(); ++cid) {
                const std::uint32_t old_p = new_ckpts[cid].parent_ckpt_id;
                new_ckpts[cid].parent_ckpt_id =
                    (old_p != kInvalidId && old_p < remap.size()) ? remap[old_p] : kInvalidId;
            }
            for (auto& [h, cid] : ckpt_by_hash) {
                cid = remap[cid];
            }
            for (std::uint32_t id = 1; id < bnodes.size(); ++id) {
                if (!bnodes[id].alive) continue;
                const std::uint32_t old_c = bnodes[id].ckpt_id;
                bnodes[id].ckpt_id = (old_c != kInvalidId && old_c < remap.size()) ? remap[old_c] : kInvalidId;
            }
            ckpts.swap(new_ckpts);
            free_ckpts.clear();
        }
    }

    void updateBlockMask(const CacheKey& key, std::uint8_t set_bits, std::uint8_t clear_bits) {
        const std::uint32_t g = key.group_id;
        if (g >= cfg.num_groups) return;
        const std::uint32_t bnode_id = findOrCreateBNode(key.content_hash);
        const PackedBlockKey pk{bnode_id, static_cast<std::uint16_t>(g), static_cast<std::uint16_t>(key.page_offset)};
        auto it = block_flags.find(pk);
        const std::uint8_t old_mask = it == block_flags.end() ? 0u : it->second;
        const std::uint8_t new_mask = static_cast<std::uint8_t>((old_mask | set_bits) & ~clear_bits);
        if (old_mask == new_mask) return;

        if (new_mask == 0) {
            if (it != block_flags.end()) block_flags.erase(it);
        } else if (it == block_flags.end()) {
            block_flags.emplace(pk, new_mask);
        } else {
            it->second = new_mask;
        }

        BNode& n = bnodes[bnode_id];
        const bool was_lower_ckpt = bnodeHasLowerState(n);

        const bool is_state = cfg.group_is_state[g] != 0;
        const bool is_closed = cfg.group_is_prefix_closed[g] != 0;
        const std::int64_t dev_w = cfg.device_group_weights[g];
        const std::int64_t host_w = cfg.has_host_tier ? cfg.host_group_weights[g] : 0;
        const double disk_c = (cfg.has_disk_tier && g < cfg.disk_block_costs.size()) ? cfg.disk_block_costs[g] : 0.0;

        auto bit = [](std::uint8_t m, std::uint8_t b) -> int { return (m & b) ? 1 : 0; };
        const int old_dev = bit(old_mask, kBitDevice);
        const int new_dev = bit(new_mask, kBitDevice);
        const int old_host = bit(old_mask, kBitHost);
        const int new_host = bit(new_mask, kBitHost);
        const int old_disk = bit(old_mask, kBitDisk);
        const int new_disk = bit(new_mask, kBitDisk);
        const int old_prom = bit(old_mask, kBitPromise);
        const int new_prom = bit(new_mask, kBitPromise);
        const int old_ram = (old_host || old_prom) ? 1 : 0;
        const int new_ram = (new_host || new_prom) ? 1 : 0;
        const int old_any_lower = (old_ram || old_disk) ? 1 : 0;
        const int new_any_lower = (new_ram || new_disk) ? 1 : 0;
        const int old_ram_union = (old_dev || old_ram) ? 1 : 0;
        const int new_ram_union = (new_dev || new_ram) ? 1 : 0;
        const int old_any_union = (old_dev || old_any_lower) ? 1 : 0;
        const int new_any_union = (new_dev || new_any_lower) ? 1 : 0;
        const int old_dev_hb = (old_dev && old_ram) ? 1 : 0;
        const int new_dev_hb = (new_dev && new_ram) ? 1 : 0;
        const int old_dev_db = (old_dev && old_any_lower) ? 1 : 0;
        const int new_dev_db = (new_dev && new_any_lower) ? 1 : 0;
        const int old_clean = (old_host && old_disk) ? 1 : 0;
        const int new_clean = (new_host && new_disk) ? 1 : 0;
        const int old_disk_only = (old_disk && !old_ram) ? 1 : 0;
        const int new_disk_only = (new_disk && !new_ram) ? 1 : 0;
        const int old_dev_dem = (old_dev && (old_mask & kBitDevDemoted)) ? 1 : 0;
        const int new_dev_dem = (new_dev && (new_mask & kBitDevDemoted)) ? 1 : 0;
        const int old_host_dem = (old_host && (old_mask & kBitHostDemoted)) ? 1 : 0;
        const int new_host_dem = (new_host && (new_mask & kBitHostDemoted)) ? 1 : 0;

        const int d_dev = new_dev - old_dev;
        const int d_host = new_host - old_host;
        const int d_disk = new_disk - old_disk;
        const int d_prom = new_prom - old_prom;
        const int d_ram = new_ram - old_ram;
        const int d_any_lower = new_any_lower - old_any_lower;
        const int d_ram_union = new_ram_union - old_ram_union;
        const int d_any_union = new_any_union - old_any_union;
        const int d_dev_hb = new_dev_hb - old_dev_hb;
        const int d_dev_db = new_dev_db - old_dev_db;
        const int d_clean = new_clean - old_clean;
        const int d_disk_only = new_disk_only - old_disk_only;
        const int d_dev_dem = new_dev_dem - old_dev_dem;
        const int d_host_dem = new_host_dem - old_host_dem;

        if (d_dev > 0)
            device_indexed_blocks += static_cast<std::uint64_t>(d_dev);
        else if (d_dev < 0 && device_indexed_blocks >= static_cast<std::uint64_t>(-d_dev))
            device_indexed_blocks -= static_cast<std::uint64_t>(-d_dev);

        if (d_host > 0)
            host_indexed_blocks += static_cast<std::uint64_t>(d_host);
        else if (d_host < 0 && host_indexed_blocks >= static_cast<std::uint64_t>(-d_host))
            host_indexed_blocks -= static_cast<std::uint64_t>(-d_host);

        if (is_state) {
            n.dev_state_blocks += d_dev;
            n.host_state_blocks += d_host;
            n.disk_state_blocks += d_disk;
            n.promise_state_blocks += d_prom;
            n.host_or_promise_state_blocks += d_ram;
            n.any_lower_state_blocks += d_any_lower;
            n.ram_union_state_blocks += d_ram_union;
            n.any_union_state_blocks += d_any_union;
            n.dev_state_backed_host += d_dev_hb;
            n.dev_state_backed_disk += d_dev_db;
            n.dev_state_demoted += d_dev_dem;
            n.host_state_demoted += d_host_dem;
            n.dev_state_units += static_cast<std::int64_t>(d_dev) * dev_w;
            n.host_state_units += static_cast<std::int64_t>(d_host) * host_w;
            if (disk_c > 0.0) {
                n.disk_only_state_cost += static_cast<double>(d_disk_only) * disk_c;
                n.host_state_disk_cost += static_cast<double>(d_host) * disk_c;
                if (n.disk_only_state_cost < 1e-12) n.disk_only_state_cost = 0.0;
                if (n.host_state_disk_cost < 1e-12) n.host_state_disk_cost = 0.0;
            }
        } else {
            n.dev_kv_blocks += d_dev;
            n.host_kv_blocks += d_host;
            n.disk_kv_blocks += d_disk;
            n.promise_kv_blocks += d_prom;
            if (is_closed) {
                n.dev_closed_blocks += d_dev;
                n.ram_closed_blocks += d_ram;
                n.disk_closed_blocks += d_any_lower;
            }
            n.dev_kv_backed_host += d_dev_hb;
            n.dev_kv_backed_disk += d_dev_db;
            n.dev_kv_demoted += d_dev_dem;
            n.host_kv_demoted += d_host_dem;
            n.dev_kv_units += static_cast<std::int64_t>(d_dev) * dev_w;
            n.host_kv_units += static_cast<std::int64_t>(d_host) * host_w;
            if (disk_c > 0.0) {
                n.disk_only_kv_cost += static_cast<double>(d_disk_only) * disk_c;
                n.host_kv_disk_cost += static_cast<double>(d_host) * disk_c;
                if (n.disk_only_kv_cost < 1e-12) n.disk_only_kv_cost = 0.0;
                if (n.host_kv_disk_cost < 1e-12) n.host_kv_disk_cost = 0.0;
            }
        }

        if (d_clean != 0) {
            n.host_disk_clean_blocks += d_clean;
            if (cfg.has_disk_tier) {
                if (d_clean > 0)
                    host_disk_clean_keys.insert(pk);
                else
                    host_disk_clean_keys.erase(pk);
            }
        }

        const bool now_lower_ckpt = bnodeHasLowerState(n);
        if (was_lower_ckpt != now_lower_ckpt) {
            addSubtreeCkpts(bnode_id, 0, now_lower_ckpt ? 1 : -1);
        }
    }

    void applyCheckpointObserve(const GdsMutationEvent& ev) {
        if (ckpt_by_hash.contains(ev.hash)) return;
        const std::uint32_t bnode_id = findOrCreateBNode(ev.hash);
        std::uint32_t cid = kInvalidId;
        if (!free_ckpts.empty()) {
            cid = free_ckpts.back();
            free_ckpts.pop_back();
            ckpts[cid] = CkptNode{};
        } else {
            cid = static_cast<std::uint32_t>(ckpts.size());
            ckpts.emplace_back();
        }
        CkptNode& c = ckpts[cid];
        c.hash = ev.hash;
        c.id = cid;
        c.bnode_id = bnode_id;
        c.tokens = ev.tokens;
        c.stamp = ev.value1;
        c.host_stamp = ev.value2;
        c.fresh = ev.flag;
        c.sequence = ev.sequence;
        c.alive = true;
        if (!ev.parent.empty()) {
            if (auto pit = ckpt_by_hash.find(ev.parent); pit != ckpt_by_hash.end()) {
                c.parent_ckpt_id = pit->second;
            }
        }
        ckpt_by_hash.emplace(ev.hash, cid);

        BNode& bn = bnodes[bnode_id];
        const bool was_lower = bnodeHasLowerState(bn);
        bn.ckpt_id = cid;
        if (bn.boundary_tokens == 0 && ev.tokens > 0) {
            bn.boundary_tokens = ev.tokens;
            bn.tail_tokens = ev.tokens % cfg.prefix_granularity;
        }
        const bool now_lower = bnodeHasLowerState(bn);
        addSubtreeCkpts(bnode_id, 1, (now_lower ? 1 : 0) - (was_lower ? 1 : 0));
    }

    void applyCheckpointReparent(const ContentHash& hash, const ContentHash& new_parent) {
        auto it = ckpt_by_hash.find(hash);
        if (it == ckpt_by_hash.end()) return;
        std::uint32_t parent_id = kInvalidId;
        if (!new_parent.empty()) {
            if (auto pit = ckpt_by_hash.find(new_parent); pit != ckpt_by_hash.end()) {
                parent_id = pit->second;
            }
        }
        ckpts[it->second].parent_ckpt_id = parent_id;
    }

    void applyCheckpointRemove(const ContentHash& hash) {
        auto it = ckpt_by_hash.find(hash);
        if (it == ckpt_by_hash.end()) return;
        const std::uint32_t cid = it->second;
        CkptNode& c = ckpts[cid];
        const std::uint32_t bnode_id = c.bnode_id;
        const std::uint32_t parent_cid = c.parent_ckpt_id;
        // Reattach any children pointing to cid (CheckpointTree also emits reparent events,
        // but guarding here keeps mirror invariant even across batch boundaries).
        for (std::uint32_t i = 1; i < ckpts.size(); ++i) {
            if (ckpts[i].alive && ckpts[i].parent_ckpt_id == cid) {
                ckpts[i].parent_ckpt_id = parent_cid;
            }
        }
        if (bnode_id != kInvalidId && bnodes[bnode_id].ckpt_id == cid) {
            BNode& bn = bnodes[bnode_id];
            const bool was_lower = bnodeHasLowerState(bn);
            bn.ckpt_id = kInvalidId;
            addSubtreeCkpts(bnode_id, -1, was_lower ? -1 : 0);
        }
        c.alive = false;
        ckpt_by_hash.erase(it);
        free_ckpts.push_back(cid);
    }

    void applyCheckpointStamp(const GdsMutationEvent& ev) {
        auto it = ckpt_by_hash.find(ev.hash);
        if (it == ckpt_by_hash.end()) return;
        CkptNode& c = ckpts[it->second];
        c.stamp = ev.value1;
        c.host_stamp = ev.value2;
        c.fresh = ev.flag;
    }

    void applyClear() {
        bnodes.clear();
        bnodes.emplace_back();
        free_bnodes.clear();
        bnode_by_hash.clear();
        ckpts.clear();
        ckpts.emplace_back();
        free_ckpts.clear();
        ckpt_by_hash.clear();
        block_flags.clear();
        host_disk_clean_keys.clear();
        device_indexed_blocks = 0;
        host_indexed_blocks = 0;
        device_watermark = 0.0;
        host_watermark = 0.0;
    }
};

GdsRankWorker::GdsRankWorker(GdsRankConfig config)
    : config_{std::move(config)}, mirror_{std::make_unique<MirrorState>(config_)} {
    latest_snapshot_ = std::make_shared<GdsRankSnapshot>();
    snapshot_ring_.push_back(latest_snapshot_);
    worker_ = std::thread([this] { workerLoop(); });
}

GdsRankWorker::~GdsRankWorker() {
    Shutdown();
}

void GdsRankWorker::Shutdown() noexcept {
    accepting_ = false;
    pending_events_.clear();
    {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    worker_cv_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }
}

void GdsRankWorker::BeginRound() noexcept {
    if (round_depth_++ == 0) {
        // Pin to the deterministic epoch submitted at the end of the previous round.
        round_target_epoch_ = submitted_epoch_;
    }
}

void GdsRankWorker::EndRound() noexcept {
    if (round_depth_ == 0) return;
    if (--round_depth_ == 0) {
        round_target_epoch_.reset();
        FlushAsync();
    }
}

std::uint64_t GdsRankWorker::FlushAsync() noexcept {
    if (pending_events_.empty()) {
        return submitted_epoch_;
    }
    const std::uint64_t epoch = ++submitted_epoch_;
    PendingBatch batch;
    batch.epoch = epoch;
    batch.events.swap(pending_events_);
    {
        std::lock_guard<std::mutex> lock(mutex_);
        queue_.push_back(std::move(batch));
    }
    worker_cv_.notify_one();
    return epoch;
}

std::shared_ptr<const GdsRankSnapshot> GdsRankWorker::SyncAndSnapshot() {
    const std::uint64_t target = FlushAsync();
    if (round_target_epoch_.has_value() && target > *round_target_epoch_) {
        round_target_epoch_ = target;
    }
    return SnapshotAt(target);
}

std::shared_ptr<const GdsRankSnapshot> GdsRankWorker::CurrentSnapshot() {
    if (round_target_epoch_.has_value()) {
        return SnapshotAt(*round_target_epoch_);
    }
    return SyncAndSnapshot();
}

std::shared_ptr<const GdsRankSnapshot> GdsRankWorker::SnapshotAt(std::uint64_t target_epoch) {
    std::unique_lock<std::mutex> lock(mutex_);
    ready_cv_.wait(lock, [&] { return completed_epoch_ >= target_epoch || stop_; });
    // Search ring buffer for exact target_epoch (guarantees TP8 determinism even if newer
    // batches have since completed).
    for (auto it = snapshot_ring_.crbegin(); it != snapshot_ring_.crend(); ++it) {
        if ((*it)->epoch == target_epoch) {
            return *it;
        }
    }
    return latest_snapshot_;
}

void GdsRankWorker::workerLoop() {
    for (;;) {
        PendingBatch batch;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            worker_cv_.wait(lock, [&] { return stop_ || !queue_.empty(); });
            if (stop_ && queue_.empty()) return;
            batch = std::move(queue_.front());
            queue_.pop_front();
        }
        applyBatch(batch);
        auto snap = buildSnapshot(batch.epoch);
        // Usually the last reference to a whole snapshot: free it after unlocking and waking the
        // scheduler thread, not while that thread waits for the mutex.
        std::shared_ptr<const GdsRankSnapshot> retired;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            completed_epoch_ = batch.epoch;
            latest_snapshot_ = snap;
            snapshot_ring_.push_back(std::move(snap));
            if (snapshot_ring_.size() > kRingSize) {
                retired = std::move(snapshot_ring_.front());
                snapshot_ring_.pop_front();
            }
        }
        ready_cv_.notify_all();
    }
}

void GdsRankWorker::applyBatch(const PendingBatch& batch) {
    MirrorState& m = *mirror_;
    for (const auto& ev : batch.events) {
        switch (ev.kind) {
            case GdsMutationKind::kBoundaryLink:
                m.applyBoundaryLink(ev.hash, ev.parent, ev.tokens, ev.tail_tokens);
                break;
            case GdsMutationKind::kBoundaryErase:
                m.applyBoundaryErase(ev.hash);
                break;
            case GdsMutationKind::kEntryRegister: {
                std::uint8_t set_bits = 0;
                std::uint8_t clear_bits = 0;
                if (ev.tier == CacheTier::kDevice) {
                    set_bits |= kBitDevice;
                    if (ev.flag)
                        set_bits |= kBitDevDemoted;
                    else
                        clear_bits |= kBitDevDemoted;
                } else if (ev.tier == CacheTier::kHost) {
                    set_bits |= kBitHost;
                    if (ev.flag)
                        set_bits |= kBitHostDemoted;
                    else
                        clear_bits |= kBitHostDemoted;
                } else {
                    set_bits |= kBitDisk;
                }
                m.updateBlockMask(ev.key, set_bits, clear_bits);
                break;
            }
            case GdsMutationKind::kEntryErase: {
                std::uint8_t clear_bits = 0;
                if (ev.tier == CacheTier::kDevice)
                    clear_bits = kBitDevice | kBitDevDemoted;
                else if (ev.tier == CacheTier::kHost)
                    clear_bits = kBitHost | kBitHostDemoted;
                else
                    clear_bits = kBitDisk;
                m.updateBlockMask(ev.key, 0, clear_bits);
                break;
            }
            case GdsMutationKind::kEntryDemote: {
                if (ev.tier == CacheTier::kDevice) {
                    m.updateBlockMask(ev.key, ev.flag ? kBitDevDemoted : 0, ev.flag ? 0 : kBitDevDemoted);
                } else if (ev.tier == CacheTier::kHost) {
                    m.updateBlockMask(ev.key, ev.flag ? kBitHostDemoted : 0, ev.flag ? 0 : kBitHostDemoted);
                }
                break;
            }
            case GdsMutationKind::kHostPromise:
                m.updateBlockMask(ev.key, ev.flag ? kBitPromise : 0, ev.flag ? 0 : kBitPromise);
                break;
            case GdsMutationKind::kCheckpointObserve:
                m.applyCheckpointObserve(ev);
                break;
            case GdsMutationKind::kCheckpointReparent:
                m.applyCheckpointReparent(ev.hash, ev.parent);
                break;
            case GdsMutationKind::kCheckpointRemove:
                m.applyCheckpointRemove(ev.hash);
                break;
            case GdsMutationKind::kCheckpointStamp:
                m.applyCheckpointStamp(ev);
                break;
            case GdsMutationKind::kWatermarkUpdate:
                m.device_watermark = std::max(m.device_watermark, ev.value1);
                m.host_watermark = std::max(m.host_watermark, ev.value2);
                break;
            case GdsMutationKind::kCheckpointClear:
                m.applyClear();
                break;
        }
    }
    m.compactIfNeeded();
}

std::shared_ptr<const GdsRankSnapshot> GdsRankWorker::buildSnapshot(std::uint64_t epoch) {
    MirrorState& m = *mirror_;
    const GdsRankConfig& cfg = m.cfg;
    auto& scratch = m.scratch;
    auto snap = std::make_shared<GdsRankSnapshot>();
    snap->epoch = epoch;
    snap->total_checkpoints = m.ckpt_by_hash.size();
    snap->total_boundary_nodes = m.bnode_by_hash.size();
    snap->bnode_table_size = m.bnodes.size();
    snap->device_indexed_blocks = m.device_indexed_blocks;
    snap->host_indexed_blocks = m.host_indexed_blocks;

    const std::size_t nb = m.bnodes.size();
    const std::size_t nc = m.ckpts.size();
    const std::int32_t page = cfg.prefix_granularity;
    const bool has_swa = !m.active_swa_groups.empty();
    const std::size_t num_swa = m.active_swa_groups.size();

    // Pass 1: Memoized top-down route availability & Disk read cost along BoundaryTree.
    auto& visited = scratch.visited;
    auto& dev_prefix_ok = scratch.dev_prefix_ok;
    auto& ram_prefix_ok = scratch.ram_prefix_ok;
    auto& disk_prefix_ok = scratch.disk_prefix_ok;
    auto& disk_prefix_cost = scratch.disk_prefix_cost;
    auto& host_suffix_disk_cost = scratch.host_suffix_disk_cost;
    auto& chain = scratch.chain;
    visited.assign(nb, 0);
    dev_prefix_ok.assign(nb, 0);
    ram_prefix_ok.assign(nb, 0);
    disk_prefix_ok.assign(nb, 0);
    disk_prefix_cost.assign(nb, 0.0);
    host_suffix_disk_cost.assign(nb, 0.0);
    chain.clear();

    // Additional per-node summaries allocated ONLY when the model has non-replayable SWA groups.
    auto& closed_dev_split = scratch.closed_dev_split;
    auto& closed_last_missing_ram = scratch.closed_last_missing_ram;
    auto& closed_last_missing_disk = scratch.closed_last_missing_disk;
    auto& swa_last_missing_dev = scratch.swa_last_missing_dev;
    auto& swa_last_missing_ram = scratch.swa_last_missing_ram;
    auto& swa_last_missing_disk = scratch.swa_last_missing_disk;
    auto& swa_sink_first_missing_dev = scratch.swa_sink_first_missing_dev;
    auto& swa_sink_last_missing_ram = scratch.swa_sink_last_missing_ram;
    auto& swa_sink_last_missing_disk = scratch.swa_sink_last_missing_disk;
    if (has_swa) {
        closed_dev_split.assign(nb, 0);
        closed_last_missing_ram.assign(nb, -1);
        closed_last_missing_disk.assign(nb, -1);
        swa_last_missing_dev.resize(num_swa);
        swa_last_missing_ram.resize(num_swa);
        swa_last_missing_disk.resize(num_swa);
        swa_sink_first_missing_dev.resize(num_swa);
        swa_sink_last_missing_ram.resize(num_swa);
        swa_sink_last_missing_disk.resize(num_swa);
        for (std::size_t si = 0; si < num_swa; ++si) {
            const std::uint32_t g = m.active_swa_groups[si];
            const std::int32_t sink_blocks = cfg.group_sink_blocks[g];
            swa_last_missing_dev[si].assign(nb, -1);
            swa_last_missing_ram[si].assign(nb, -1);
            swa_last_missing_disk[si].assign(nb, -1);
            swa_sink_first_missing_dev[si].assign(nb, sink_blocks);
            swa_sink_last_missing_ram[si].assign(nb, -1);
            swa_sink_last_missing_disk[si].assign(nb, -1);
        }
    }

    for (std::uint32_t id = 1; id < nb; ++id) {
        if (!m.bnodes[id].alive || visited[id]) continue;
        chain.clear();
        std::uint32_t cur = id;
        while (cur != kInvalidId && !visited[cur]) {
            visited[cur] = 1;
            chain.push_back(cur);
            cur = m.bnodes[cur].parent_id;
        }
        for (auto it = chain.crbegin(); it != chain.crend(); ++it) {
            const std::uint32_t b = *it;
            const BNode& n = m.bnodes[b];
            const std::uint32_t p = n.parent_id;
            const std::int32_t exp_closed = m.expectedClosedBlocks(n.tail_tokens);
            const bool parent_dev = (p == kInvalidId) ? true : (dev_prefix_ok[p] != 0);
            const bool parent_ram = (p == kInvalidId) ? true : (ram_prefix_ok[p] != 0);
            const bool parent_disk = (p == kInvalidId) ? true : (disk_prefix_ok[p] != 0);

            const bool dev_here = (exp_closed == 0) || (n.dev_closed_blocks >= exp_closed);
            const bool ram_here = (exp_closed == 0) || (n.ram_closed_blocks >= exp_closed);
            const bool disk_here = (exp_closed == 0) || (n.disk_closed_blocks >= exp_closed);

            dev_prefix_ok[b] = (parent_dev && dev_here) ? 1 : 0;
            ram_prefix_ok[b] = (dev_prefix_ok[b] || (parent_ram && ram_here)) ? 1 : 0;
            disk_prefix_ok[b] = (ram_prefix_ok[b] || (parent_disk && disk_here)) ? 1 : 0;

            if (ram_prefix_ok[b]) {
                disk_prefix_cost[b] = 0.0;
            } else if (disk_prefix_ok[b]) {
                const double parent_cost = (p == kInvalidId) ? 0.0 : disk_prefix_cost[p];
                disk_prefix_cost[b] = parent_cost + n.disk_only_kv_cost;
            } else {
                disk_prefix_cost[b] = std::numeric_limits<double>::infinity();
            }

            if (cfg.has_disk_tier) {
                const double parent_host_disk = (p == kInvalidId) ? 0.0 : host_suffix_disk_cost[p];
                host_suffix_disk_cost[b] = dev_prefix_ok[b] ? 0.0 : (parent_host_disk + n.host_kv_disk_cost);
            }

            if (has_swa) {
                if (n.tail_tokens == 0 && n.boundary_tokens >= page) {
                    const std::int32_t page_start = n.boundary_tokens - page;
                    const bool disconnected_root = (p == kInvalidId && page_start > 0);
                    closed_dev_split[b] = (!disconnected_root && dev_prefix_ok[b])
                                              ? n.boundary_tokens
                                              : ((p == kInvalidId || disconnected_root) ? 0 : closed_dev_split[p]);
                    closed_last_missing_ram[b] =
                        disconnected_root
                            ? page_start
                            : (ram_here ? (p == kInvalidId ? -1 : closed_last_missing_ram[p]) : page_start);
                    closed_last_missing_disk[b] =
                        disconnected_root
                            ? page_start
                            : (disk_here ? (p == kInvalidId ? -1 : closed_last_missing_disk[p]) : page_start);

                    for (std::size_t s = 0; s < num_swa; ++s) {
                        const std::uint32_t g = m.active_swa_groups[s];
                        const std::int32_t grain = cfg.group_block_granularity[g];
                        const std::int32_t per_page = cfg.group_blocks_per_boundary[g];
                        const std::int32_t sink_blocks = cfg.group_sink_blocks[g];
                        const std::int32_t base_block = page_start / grain;

                        std::int32_t last_dev = (p == kInvalidId) ? -1 : swa_last_missing_dev[s][p];
                        std::int32_t last_ram = (p == kInvalidId) ? -1 : swa_last_missing_ram[s][p];
                        std::int32_t last_disk = (p == kInvalidId) ? -1 : swa_last_missing_disk[s][p];
                        std::int32_t sink_dev = (p == kInvalidId) ? sink_blocks : swa_sink_first_missing_dev[s][p];
                        std::int32_t sink_ram = (p == kInvalidId) ? -1 : swa_sink_last_missing_ram[s][p];
                        std::int32_t sink_disk = (p == kInvalidId) ? -1 : swa_sink_last_missing_disk[s][p];

                        if (disconnected_root) {
                            last_dev = base_block - 1;
                            last_ram = base_block - 1;
                            last_disk = base_block - 1;
                            if (sink_blocks > 0) {
                                sink_dev = 0;
                                sink_ram = std::min(sink_blocks, base_block) - 1;
                                sink_disk = std::min(sink_blocks, base_block) - 1;
                            }
                        }

                        for (std::int32_t off = 0; off < per_page; ++off) {
                            const std::int32_t blk = base_block + off;
                            const std::uint8_t mask = m.blockMask(b, g, off);
                            const bool has_dev = (mask & kBitDevice) != 0;
                            const bool has_ram = (mask & (kBitHost | kBitPromise)) != 0;
                            const bool has_disk = has_ram || ((mask & kBitDisk) != 0);
                            if (!has_dev) {
                                last_dev = blk;
                                if (blk < sink_blocks) sink_dev = std::min(sink_dev, blk);
                            }
                            if (!has_ram) {
                                last_ram = blk;
                                if (blk < sink_blocks) sink_ram = blk;
                            }
                            if (!has_disk) {
                                last_disk = blk;
                                if (blk < sink_blocks) sink_disk = blk;
                            }
                        }
                        swa_last_missing_dev[s][b] = last_dev;
                        swa_last_missing_ram[s][b] = last_ram;
                        swa_last_missing_disk[s][b] = last_disk;
                        swa_sink_first_missing_dev[s][b] = sink_dev;
                        swa_sink_last_missing_ram[s][b] = sink_ram;
                        swa_sink_last_missing_disk[s][b] = sink_disk;
                    }
                } else if (p != kInvalidId) {
                    closed_dev_split[b] = closed_dev_split[p];
                    closed_last_missing_ram[b] = closed_last_missing_ram[p];
                    closed_last_missing_disk[b] = closed_last_missing_disk[p];
                    for (std::size_t s = 0; s < num_swa; ++s) {
                        swa_last_missing_dev[s][b] = swa_last_missing_dev[s][p];
                        swa_last_missing_ram[s][b] = swa_last_missing_ram[s][p];
                        swa_last_missing_disk[s][b] = swa_last_missing_disk[s][p];
                        swa_sink_first_missing_dev[s][b] = swa_sink_first_missing_dev[s][p];
                        swa_sink_last_missing_ram[s][b] = swa_sink_last_missing_ram[s][p];
                        swa_sink_last_missing_disk[s][b] = swa_sink_last_missing_disk[s][p];
                    }
                }
            }
        }
    }

    // Pass 2: Evaluate each checkpoint's route status & Disk read cost.
    auto& ckpt_available = scratch.ckpt_available;
    auto& ckpt_dev_ready = scratch.ckpt_dev_ready;
    auto& ckpt_ram_ready = scratch.ckpt_ram_ready;
    auto& ckpt_disk_cost = scratch.ckpt_disk_cost;
    auto& ckpt_split_tokens = scratch.ckpt_split_tokens;
    auto& ckpt_device_tail = scratch.ckpt_device_tail;
    ckpt_available.assign(nc, 0);
    ckpt_dev_ready.assign(nc, 0);
    ckpt_ram_ready.assign(nc, 0);
    ckpt_disk_cost.assign(nc, 0.0);
    if (has_swa) {
        ckpt_split_tokens.assign(nc, 0);
        ckpt_device_tail.assign(nc, 0);
    }

    for (std::uint32_t cid = 1; cid < nc; ++cid) {
        const CkptNode& c = m.ckpts[cid];
        if (!c.alive || c.bnode_id == kInvalidId) continue;
        const BNode& bn = m.bnodes[c.bnode_id];
        const bool dev_state_ok = bn.dev_state_blocks >= cfg.num_state_groups;
        const bool ram_state_ok = bn.ram_union_state_blocks >= cfg.num_state_groups;
        const bool disk_state_ok = bn.any_union_state_blocks >= cfg.num_state_groups;

        bool dev_ok = false;
        bool ram_ok = false;
        bool disk_ok = false;

        if (!has_swa) {
            dev_ok = dev_state_ok && (dev_prefix_ok[c.bnode_id] != 0);
            ram_ok = dev_ok || (ram_state_ok && (ram_prefix_ok[c.bnode_id] != 0));
            disk_ok = !ram_ok && cfg.has_disk_tier && disk_state_ok && (disk_prefix_ok[c.bnode_id] != 0);
        } else {
            // Exact route evaluation matching ResolveRecoveryRanges() across prefix-closed and
            // non-replayable kSlidingWindow (window + sink) groups.
            const std::int32_t tokens = c.tokens;
            const std::int32_t tail = tokens % page;
            const std::int32_t full = tokens - tail;
            const std::uint32_t full_bnode = (tail == 0) ? c.bnode_id : bn.parent_id;

            std::int32_t split = (full_bnode == kInvalidId) ? 0 : closed_dev_split[full_bnode];
            if (full == 0) split = 0;

            for (std::size_t s = 0; s < num_swa; ++s) {
                const std::uint32_t g = m.active_swa_groups[s];
                const std::int32_t grain = cfg.group_block_granularity[g];
                const std::int32_t per_page = cfg.group_blocks_per_boundary[g];
                const std::int32_t W = cfg.group_sliding_window[g];
                const std::int32_t sink_blocks = cfg.group_sink_blocks[g];
                const std::int32_t past_end = CeilDiv(tokens, grain);
                const std::int32_t first_row = std::max(0, tokens - W + 1);
                const std::int32_t win_first = (first_row >= tokens) ? past_end : (first_row / grain);
                const std::int32_t win_end = past_end;
                const std::int32_t sink_end = std::min(sink_blocks, win_first);

                if (full_bnode != kInvalidId) {
                    const std::int32_t s_end = std::min(sink_end, split / grain);
                    if (s_end > 0) {
                        const std::int32_t m_sink = swa_sink_first_missing_dev[s][full_bnode];
                        if (m_sink < s_end) {
                            const std::int64_t at = std::int64_t{m_sink} * grain;
                            split = static_cast<std::int32_t>(at - at % page);
                        }
                    }
                    const std::int32_t w_end = std::min(win_end, split / grain);
                    if (win_first < w_end && swa_last_missing_dev[s][full_bnode] >= win_first) {
                        std::int32_t first_miss = w_end;
                        std::uint32_t cur = full_bnode;
                        std::size_t guard = 0;
                        while (cur != kInvalidId && guard++ < nb) {
                            const BNode& pn = m.bnodes[cur];
                            if (pn.tail_tokens != 0 || pn.boundary_tokens < page) break;
                            const std::int32_t p_base = (pn.boundary_tokens - page) / grain;
                            const std::int32_t p_end = p_base + per_page;
                            if (p_end <= win_first) break;
                            if (p_base < w_end) {
                                const std::int32_t lo = std::max(win_first, p_base);
                                const std::int32_t hi = std::min(w_end, p_end);
                                for (std::int32_t blk = lo; blk < hi; ++blk) {
                                    if ((m.blockMask(cur, g, blk - p_base) & kBitDevice) == 0) {
                                        first_miss = std::min(first_miss, blk);
                                        break;
                                    }
                                }
                            }
                            cur = pn.parent_id;
                        }
                        if (first_miss < w_end) {
                            const std::int64_t at = std::int64_t{first_miss} * grain;
                            split = static_cast<std::int32_t>(at - at % page);
                        }
                    }
                }
            }

            auto tail_swa_has = [&](std::uint8_t tier_mask) -> bool {
                for (std::size_t s = 0; s < num_swa; ++s) {
                    const std::uint32_t g = m.active_swa_groups[s];
                    const std::int32_t grain = cfg.group_block_granularity[g];
                    const std::int32_t W = cfg.group_sliding_window[g];
                    const std::int32_t first_off = std::max(0, tail - W + 1) / grain;
                    const std::int32_t end_off = CeilDiv(tail, grain);
                    for (std::int32_t off = first_off; off < end_off; ++off) {
                        if ((m.blockMask(c.bnode_id, g, off) & tier_mask) == 0) return false;
                    }
                }
                return true;
            };

            bool device_tail = (split == full);
            if (tail > 0 && device_tail) {
                const std::int32_t exp_tail_closed = m.expectedClosedBlocks(tail);
                if ((exp_tail_closed > 0 && bn.dev_closed_blocks < exp_tail_closed) || !tail_swa_has(kBitDevice)) {
                    device_tail = false;
                }
            }

            ckpt_split_tokens[cid] = split;
            ckpt_device_tail[cid] = device_tail ? 1 : 0;

            dev_ok = dev_state_ok && (split == full) && device_tail;

            auto suffix_covered = [&](bool allow_disk) -> bool {
                if (full > split) {
                    if (full_bnode == kInvalidId) return false;
                    const std::int32_t closed_miss =
                        allow_disk ? closed_last_missing_disk[full_bnode] : closed_last_missing_ram[full_bnode];
                    if (closed_miss >= split) return false;
                    for (std::size_t s = 0; s < num_swa; ++s) {
                        const std::uint32_t g = m.active_swa_groups[s];
                        const std::int32_t grain = cfg.group_block_granularity[g];
                        const std::int32_t W = cfg.group_sliding_window[g];
                        const std::int32_t sink_blocks = cfg.group_sink_blocks[g];
                        const std::int32_t past_end = CeilDiv(tokens, grain);
                        const std::int32_t first_row = std::max(0, tokens - W + 1);
                        const std::int32_t win_first = (first_row >= tokens) ? past_end : (first_row / grain);
                        const std::int32_t win_end = past_end;
                        const std::int32_t sink_end = std::min(sink_blocks, win_first);
                        const std::int32_t split_blk = split / grain;
                        const std::int32_t full_blk = full / grain;

                        const std::int32_t s_lo = split_blk;
                        const std::int32_t s_hi = std::min(sink_end, full_blk);
                        if (s_lo < s_hi) {
                            const std::int32_t s_miss = allow_disk ? swa_sink_last_missing_disk[s][full_bnode]
                                                                   : swa_sink_last_missing_ram[s][full_bnode];
                            if (s_miss >= s_lo) return false;
                        }
                        const std::int32_t w_lo = std::max(win_first, split_blk);
                        const std::int32_t w_hi = std::min(win_end, full_blk);
                        if (w_lo < w_hi) {
                            const std::int32_t w_miss =
                                allow_disk ? swa_last_missing_disk[s][full_bnode] : swa_last_missing_ram[s][full_bnode];
                            if (w_miss >= w_lo) return false;
                        }
                    }
                }
                if (tail > 0 && !device_tail) {
                    const std::int32_t exp_tail_closed = m.expectedClosedBlocks(tail);
                    const std::int32_t have_closed = allow_disk ? bn.disk_closed_blocks : bn.ram_closed_blocks;
                    if (exp_tail_closed > 0 && have_closed < exp_tail_closed) return false;
                    const std::uint8_t tier_mask =
                        allow_disk ? (kBitHost | kBitPromise | kBitDisk) : (kBitHost | kBitPromise);
                    if (!tail_swa_has(tier_mask)) return false;
                }
                return true;
            };

            ram_ok = dev_ok || (ram_state_ok && suffix_covered(/*allow_disk=*/false));
            disk_ok = !ram_ok && cfg.has_disk_tier && disk_state_ok && suffix_covered(/*allow_disk=*/true);
        }

        ckpt_dev_ready[cid] = dev_ok ? 1 : 0;
        ckpt_ram_ready[cid] = ram_ok ? 1 : 0;
        ckpt_available[cid] = (ram_ok || disk_ok) ? 1 : 0;
        if (ram_ok) {
            ckpt_disk_cost[cid] = 0.0;
        } else if (disk_ok) {
            if (!has_swa) {
                ckpt_disk_cost[cid] = disk_prefix_cost[c.bnode_id] + bn.disk_only_state_cost;
            } else {
                double cost = bn.disk_only_state_cost;
                std::uint32_t cur = c.bnode_id;
                std::size_t guard = 0;
                if (bn.tail_tokens > 0) {
                    if (!ckpt_device_tail[cid]) cost += bn.disk_only_kv_cost;
                    cur = bn.parent_id;
                }
                while (cur != kInvalidId && guard++ < nb) {
                    const BNode& pn = m.bnodes[cur];
                    if (pn.boundary_tokens <= ckpt_split_tokens[cid]) break;
                    cost += pn.disk_only_kv_cost;
                    cur = pn.parent_id;
                }
                ckpt_disk_cost[cid] = cost;
            }
        } else {
            ckpt_disk_cost[cid] = std::numeric_limits<double>::infinity();
        }
    }

    // Pass 2b: Compute exact Host-route usage and available-checkpoint subtree counts per BNode!
    // A checkpoint that is already device_ready uses ZERO Host blocks (all its Host copies are
    // redundant Device duplicates!). A broken checkpoint (!ckpt_available) has 0 live route users
    // and its blocks are dead orphans (reclaimed before Disk clean copies!).
    auto& avail_ckpts_in_subtree = scratch.avail_ckpts_in_subtree;
    auto& host_state_users = scratch.host_state_users;
    auto& host_kv_users = scratch.host_kv_users;
    auto& host_kv_single_owner = scratch.host_kv_single_owner;
    avail_ckpts_in_subtree.assign(nb, 0);
    host_state_users.assign(nb, 0);
    host_kv_users.assign(nb, 0);
    host_kv_single_owner.assign(nb, 0);
    for (std::uint32_t cid = 1; cid < nc; ++cid) {
        const CkptNode& c = m.ckpts[cid];
        if (!c.alive || c.bnode_id == kInvalidId || !ckpt_available[cid]) continue;
        // Count available checkpoints in subtree (for dead-orphan detection).
        for (std::uint32_t cur = c.bnode_id, guard = 0; cur != kInvalidId && guard < nb;
             cur = m.bnodes[cur].parent_id, ++guard) {
            ++avail_ckpts_in_subtree[cur];
        }
        if (!cfg.has_host_tier || ckpt_dev_ready[cid]) continue;
        const std::uint32_t b = c.bnode_id;
        const BNode& bn = m.bnodes[b];
        if (bn.dev_state_blocks < cfg.num_state_groups) {
            ++host_state_users[b];
        }
        // Walk upwards along the Host suffix (pages above split_tokens when SWA present,
        // or pages where dev_prefix_ok == 0 otherwise).
        std::uint32_t cur = b;
        std::size_t guard = 0;
        if (!has_swa) {
            while (cur != kInvalidId && guard++ < nb) {
                if (dev_prefix_ok[cur]) break;
                ++host_kv_users[cur];
                host_kv_single_owner[cur] ^= cid;
                cur = m.bnodes[cur].parent_id;
            }
        } else {
            if (bn.tail_tokens > 0) {
                if (!ckpt_device_tail[cid]) {
                    ++host_kv_users[cur];
                    host_kv_single_owner[cur] ^= cid;
                }
                cur = bn.parent_id;
            }
            while (cur != kInvalidId && guard++ < nb) {
                if (m.bnodes[cur].boundary_tokens <= ckpt_split_tokens[cid]) break;
                ++host_kv_users[cur];
                host_kv_single_owner[cur] ^= cid;
                cur = m.bnodes[cur].parent_id;
            }
        }
    }

    // Pass 2c: Bottom-up O(nb) count of live Device-bearing checkpoint nodes in each subtree.
    // A checkpoint is a "Device leaf" iff no strict descendant still holds any live Device block
    // needed by any checkpoint — even when descendants already live on Host/Disk from earlier plans!
    auto& is_live_dev_node = scratch.is_live_dev_node;
    auto& live_dev_nodes_in_subtree = scratch.live_dev_nodes_in_subtree;
    is_live_dev_node.assign(nb, 0);
    live_dev_nodes_in_subtree.assign(nb, 0);
    {
        auto& remaining_children = scratch.remaining_children;
        remaining_children.assign(nb, 0);
        for (std::uint32_t id = 1; id < nb; ++id) {
            const BNode& n = m.bnodes[id];
            if (!n.alive) continue;
            if (n.ckpts_in_subtree > 0 && (n.dev_kv_blocks + n.dev_state_blocks) > 0) {
                is_live_dev_node[id] = 1;
                live_dev_nodes_in_subtree[id] = 1;
            }
            if (n.parent_id != kInvalidId && m.bnodes[n.parent_id].alive) {
                ++remaining_children[n.parent_id];
            }
        }
        auto& q = scratch.bfs_queue;
        q.clear();
        q.reserve(nb);
        for (std::uint32_t id = 1; id < nb; ++id) {
            if (m.bnodes[id].alive && remaining_children[id] == 0) {
                q.push_back(id);
            }
        }
        for (std::size_t head = 0; head < q.size(); ++head) {
            const std::uint32_t id = q[head];
            const std::uint32_t p = m.bnodes[id].parent_id;
            if (p != kInvalidId && m.bnodes[p].alive) {
                live_dev_nodes_in_subtree[p] += live_dev_nodes_in_subtree[id];
                if (--remaining_children[p] == 0) {
                    q.push_back(p);
                }
            }
        }
    }

    const double dev_scale = static_cast<double>(cfg.device_scale);
    const double host_scale = static_cast<double>(cfg.host_scale);
    const double k_host = cfg.host_cost_divisor;
    const double k_disk = cfg.disk_cost_divisor;

    snap->device_ranked.reserve(snap->total_checkpoints * 2);
    if (cfg.has_host_tier) {
        snap->host_ranked.reserve(snap->total_checkpoints);
    }
    snap->ckpt_meta.reserve(snap->total_checkpoints);

    // Pass 3: Score every live checkpoint on Device (unified kHostBacked / kDiskBacked / kUnbacked)
    // and on Host (kHostLogical + cleaning_ranked).
    for (std::uint32_t cid = 1; cid < nc; ++cid) {
        const CkptNode& c = m.ckpts[cid];
        if (!c.alive || c.bnode_id == kInvalidId) continue;
        const BNode& bn = m.bnodes[c.bnode_id];

        // Compute benefit vs cheapest surviving ancestor (same exact formula as origin/main Benefit()).
        double without = cfg.prefill_cost.Between(0.0, static_cast<double>(c.tokens));
        std::int32_t fallback_tokens = 0;
        std::int32_t dev_fallback_tokens = 0;
        {
            std::uint32_t p = c.parent_ckpt_id;
            std::size_t guard = 0;
            while (p != kInvalidId && guard++ < nc) {
                const CkptNode& pc = m.ckpts[p];
                if (pc.alive && ckpt_available[p]) {
                    if (dev_fallback_tokens == 0 && ckpt_dev_ready[p]) {
                        dev_fallback_tokens = pc.tokens;
                    }
                    const double cand = ckpt_disk_cost[p] + cfg.prefill_cost.Between(static_cast<double>(pc.tokens),
                                                                                     static_cast<double>(c.tokens));
                    if (cand < without) {
                        without = cand;
                        fallback_tokens = pc.tokens;
                    }
                    if (ckpt_disk_cost[p] == 0.0 && dev_fallback_tokens > 0) break;
                    if (!cfg.has_host_tier && ckpt_dev_ready[p]) break;
                    if (cfg.has_host_tier && ckpt_disk_cost[p] == 0.0) break;
                }
                p = pc.parent_ckpt_id;
            }
        }
        const double self_disk_cost = ckpt_available[cid] ? ckpt_disk_cost[cid] : 0.0;
        const double benefit = std::max(0.0, without - self_disk_cost);
        const std::optional<ContentHash> parent_hash =
            (c.parent_ckpt_id != kInvalidId && m.ckpts[c.parent_ckpt_id].alive)
                ? std::optional<ContentHash>{m.ckpts[c.parent_ckpt_id].hash}
                : std::nullopt;

        const bool state_host_backed = cfg.has_host_tier && bn.dev_state_blocks > 0 &&
                                       bn.dev_state_backed_host == bn.dev_state_blocks &&
                                       bn.host_or_promise_state_blocks >= cfg.num_state_groups;
        const bool state_disk_backed = cfg.has_disk_tier && !state_host_backed && bn.dev_state_blocks > 0 &&
                                       bn.dev_state_backed_disk == bn.dev_state_blocks &&
                                       bn.any_lower_state_blocks >= cfg.num_state_groups;

        snap->ckpt_meta.try_emplace(c.hash, GdsRankSnapshot::CkptMeta{
                                                .hash = c.hash,
                                                .parent_hash = parent_hash,
                                                .tokens = c.tokens,
                                                .fallback_tokens = fallback_tokens,
                                                .dev_fallback_tokens = dev_fallback_tokens,
                                                .stamp = c.stamp,
                                                .host_stamp = c.host_stamp,
                                                .benefit = benefit,
                                                .disk_read_cost = self_disk_cost,
                                                .sequence = c.sequence,
                                                .fresh = c.fresh,
                                                .available = ckpt_available[cid] != 0,
                                                .device_ready = ckpt_dev_ready[cid] != 0,
                                                .host_backed_state = state_host_backed,
                                                .disk_backed_state = state_disk_backed,
                                            });

        // --- Device-tier exclusive segment & unified replica-aware scoring ---
        std::int64_t hb_kv_units = 0;
        std::int32_t hb_kv_blocks = 0;
        std::int32_t hb_kv_demoted = 0;
        std::int64_t db_kv_units = 0;
        std::int32_t db_kv_blocks = 0;
        std::int32_t db_kv_demoted = 0;
        std::int64_t unbacked_elig_units = (!state_host_backed && !state_disk_backed) ? bn.dev_state_units : 0;
        std::int32_t unbacked_elig_blocks = (!state_host_backed && !state_disk_backed) ? bn.dev_state_blocks : 0;
        std::int32_t unbacked_elig_demoted = (!state_host_backed && !state_disk_backed) ? bn.dev_state_demoted : 0;

        const bool is_dev_leaf = (live_dev_nodes_in_subtree[c.bnode_id] - is_live_dev_node[c.bnode_id]) == 0;
        if (is_dev_leaf) {
            bool hb_suffix_open = cfg.has_host_tier && (bn.dev_state_blocks == 0 || state_host_backed);
            bool db_suffix_open =
                cfg.has_disk_tier && (bn.dev_state_blocks == 0 || state_host_backed || state_disk_backed);
            std::uint32_t cur = c.bnode_id;
            std::uint32_t prev = kInvalidId;
            std::size_t guard = 0;
            while (cur != kInvalidId && guard++ < nb) {
                const BNode& pn = m.bnodes[cur];
                if (cur != c.bnode_id) {
                    if (pn.ckpt_id != kInvalidId) break;
                    const std::int32_t other_dev =
                        live_dev_nodes_in_subtree[cur] - is_live_dev_node[cur] - live_dev_nodes_in_subtree[prev];
                    if (other_dev > 0) break;
                }

                bool page_backed = false;
                if (hb_suffix_open) {
                    if (pn.dev_kv_blocks == 0) {
                        // Already off Device; suffix stays contiguous.
                    } else if (pn.dev_kv_backed_host == pn.dev_kv_blocks) {
                        hb_kv_units += pn.dev_kv_units;
                        hb_kv_blocks += pn.dev_kv_blocks;
                        hb_kv_demoted += pn.dev_kv_demoted;
                        page_backed = true;
                    } else {
                        hb_suffix_open = false;
                    }
                }
                if (db_suffix_open) {
                    if (pn.dev_kv_blocks == 0) {
                        // Already off Device; suffix stays contiguous.
                    } else if (pn.dev_kv_backed_disk == pn.dev_kv_blocks) {
                        db_kv_units += pn.dev_kv_units;
                        db_kv_blocks += pn.dev_kv_blocks;
                        db_kv_demoted += pn.dev_kv_demoted;
                        page_backed = true;
                    } else {
                        db_suffix_open = false;
                    }
                }
                if (!page_backed && pn.dev_kv_blocks > 0 && (cfg.write_back_evictions || pn.ckpts_in_subtree == 1)) {
                    unbacked_elig_units += pn.dev_kv_units;
                    unbacked_elig_blocks += pn.dev_kv_blocks;
                    unbacked_elig_demoted += pn.dev_kv_demoted;
                }
                prev = cur;
                cur = pn.parent_id;
            }
        }

        const std::int64_t hb_units = (state_host_backed ? bn.dev_state_units : 0) + hb_kv_units;
        const std::int32_t hb_blocks = (state_host_backed ? bn.dev_state_blocks : 0) + hb_kv_blocks;
        const std::int32_t hb_demoted = (state_host_backed ? bn.dev_state_demoted : 0) + hb_kv_demoted;

        const std::int64_t db_total_units =
            ((state_host_backed || state_disk_backed) ? bn.dev_state_units : 0) + db_kv_units;
        const std::int64_t db_extra_units = std::max<std::int64_t>(0, db_total_units - hb_units);
        const std::int32_t db_total_blocks =
            ((state_host_backed || state_disk_backed) ? bn.dev_state_blocks : 0) + db_kv_blocks;
        const std::int32_t db_total_demoted =
            ((state_host_backed || state_disk_backed) ? bn.dev_state_demoted : 0) + db_kv_demoted;

        if (hb_units > 0) {
            const double size_blocks = static_cast<double>(hb_units) / dev_scale;
            const bool ordinary = (hb_blocks == 0) || (hb_demoted < hb_blocks);
            const double eff_benefit = ckpt_available[cid] ? (benefit / k_host) : 0.0;
            const double score = ckpt_available[cid] ? (c.stamp + eff_benefit / size_blocks) : 0.0;
            snap->device_ranked.push_back(GdsRankedUnit{
                .kind = GdsActionKind::kHostBacked,
                .hash = c.hash,
                .parent_hash = parent_hash,
                .ordinary = ordinary,
                .fresh = c.fresh,
                .device_ready = ckpt_dev_ready[cid] != 0,
                .mixed_tier = !ckpt_dev_ready[cid],
                .tokens = c.tokens,
                .fallback_tokens = fallback_tokens,
                .sequence = c.sequence,
                .stamp = c.stamp,
                .host_stamp = c.host_stamp,
                .benefit = eff_benefit,
                .size_blocks = size_blocks,
                .score = score,
                .disk_read_cost = self_disk_cost,
                .depth_tokens = bn.boundary_tokens,
            });
        }

        if (cfg.has_disk_tier && db_extra_units > 0) {
            const double size_blocks = static_cast<double>(db_extra_units) / dev_scale;
            const bool ordinary = (db_total_blocks == 0) || (db_total_demoted < db_total_blocks);
            const double eff_benefit = ckpt_available[cid] ? (benefit / k_disk) : 0.0;
            const double score = ckpt_available[cid] ? (c.stamp + eff_benefit / size_blocks) : 0.0;
            snap->device_ranked.push_back(GdsRankedUnit{
                .kind = GdsActionKind::kDiskBacked,
                .hash = c.hash,
                .parent_hash = parent_hash,
                .ordinary = ordinary,
                .fresh = c.fresh,
                .device_ready = ckpt_dev_ready[cid] != 0,
                .mixed_tier = !ckpt_dev_ready[cid],
                .tokens = c.tokens,
                .fallback_tokens = fallback_tokens,
                .sequence = c.sequence,
                .stamp = c.stamp,
                .host_stamp = c.host_stamp,
                .benefit = eff_benefit,
                .size_blocks = size_blocks,
                .score = score,
                .disk_read_cost = self_disk_cost,
                .depth_tokens = bn.boundary_tokens,
            });
        }

        if (unbacked_elig_units > 0) {
            const double size_blocks = static_cast<double>(unbacked_elig_units) / dev_scale;
            const bool ordinary = (unbacked_elig_blocks == 0) || (unbacked_elig_demoted < unbacked_elig_blocks);
            const double score = ckpt_available[cid] ? (c.stamp + benefit / size_blocks) : 0.0;
            snap->device_ranked.push_back(GdsRankedUnit{
                .kind = GdsActionKind::kUnbacked,
                .hash = c.hash,
                .parent_hash = parent_hash,
                .ordinary = ordinary,
                .fresh = c.fresh,
                .device_ready = ckpt_dev_ready[cid] != 0,
                .mixed_tier = !ckpt_dev_ready[cid],
                .tokens = c.tokens,
                .fallback_tokens = fallback_tokens,
                .sequence = c.sequence,
                .stamp = c.stamp,
                .host_stamp = c.host_stamp,
                .benefit = benefit,
                .size_blocks = size_blocks,
                .score = score,
                .disk_read_cost = self_disk_cost,
                .depth_tokens = bn.boundary_tokens,
            });
        }

        // --- Host-tier exclusive segment & scoring ---
        if (cfg.has_host_tier && ckpt_available[cid] && !ckpt_dev_ready[cid]) {
            std::int64_t total_host_units = 0;
            std::int32_t total_host_blocks = 0;
            std::int32_t total_host_demoted = 0;
            if (host_state_users[c.bnode_id] > 0) {
                total_host_units += bn.host_state_units;
                total_host_blocks += bn.host_state_blocks;
                total_host_demoted += bn.host_state_demoted;
            }
            // Walk upwards along Host suffix pages exclusively owned by this checkpoint.
            double extra_host_kv_disk_cost = 0.0;
            {
                std::uint32_t cur = c.bnode_id;
                std::size_t guard = 0;
                if (!has_swa) {
                    while (cur != kInvalidId && guard++ < nb) {
                        if (dev_prefix_ok[cur]) break;
                        if (host_kv_users[cur] == 1 && host_kv_single_owner[cur] == cid) {
                            const BNode& pn = m.bnodes[cur];
                            total_host_units += pn.host_kv_units;
                            total_host_blocks += pn.host_kv_blocks;
                            total_host_demoted += pn.host_kv_demoted;
                        }
                        cur = m.bnodes[cur].parent_id;
                    }
                    extra_host_kv_disk_cost = host_suffix_disk_cost[c.bnode_id];
                } else {
                    if (bn.tail_tokens > 0) {
                        if (!ckpt_device_tail[cid]) {
                            extra_host_kv_disk_cost += bn.host_kv_disk_cost;
                            if (host_kv_users[cur] == 1 && host_kv_single_owner[cur] == cid) {
                                total_host_units += bn.host_kv_units;
                                total_host_blocks += bn.host_kv_blocks;
                                total_host_demoted += bn.host_kv_demoted;
                            }
                        }
                        cur = bn.parent_id;
                    }
                    while (cur != kInvalidId && guard++ < nb) {
                        const BNode& pn = m.bnodes[cur];
                        if (pn.boundary_tokens <= ckpt_split_tokens[cid]) break;
                        extra_host_kv_disk_cost += pn.host_kv_disk_cost;
                        if (host_kv_users[cur] == 1 && host_kv_single_owner[cur] == cid) {
                            total_host_units += pn.host_kv_units;
                            total_host_blocks += pn.host_kv_blocks;
                            total_host_demoted += pn.host_kv_demoted;
                        }
                        cur = pn.parent_id;
                    }
                }
            }
            if (total_host_units > 0) {
                const double size_blocks = static_cast<double>(total_host_units) / host_scale;
                const bool ordinary = (total_host_blocks == 0) || (total_host_demoted < total_host_blocks);
                const double score = c.host_stamp + benefit / size_blocks;
                snap->host_ranked.push_back(GdsRankedUnit{
                    .kind = GdsActionKind::kHostLogical,
                    .hash = c.hash,
                    .parent_hash = parent_hash,
                    .ordinary = ordinary,
                    .fresh = c.fresh,
                    .device_ready = ckpt_dev_ready[cid] != 0,
                    .mixed_tier = !ckpt_dev_ready[cid],
                    .tokens = c.tokens,
                    .fallback_tokens = fallback_tokens,
                    .sequence = c.sequence,
                    .stamp = c.stamp,
                    .host_stamp = c.host_stamp,
                    .benefit = benefit,
                    .size_blocks = size_blocks,
                    .score = score,
                    .disk_read_cost = self_disk_cost,
                    .depth_tokens = bn.boundary_tokens,
                    .host_blocks_on_node = total_host_blocks,
                });

                if (cfg.has_disk_tier && benefit > 0.0) {
                    const double extra_read_cost = bn.host_state_disk_cost + extra_host_kv_disk_cost;
                    if (extra_read_cost > 0.0 && extra_read_cost < benefit) {
                        snap->cleaning_ranked.push_back(GdsCleaningUnit{
                            .hash = c.hash,
                            .score = score,
                            .sequence = c.sequence,
                            .tokens = c.tokens,
                            .disk_read_cost = extra_read_cost,
                        });
                    }
                }
            }
        }
    }

    // Pass 4: Orphans (Device and Host), redundant Device-backed Host duplicates, and Disk clean keys.
    auto& dev_orphans = scratch.dev_orphans;
    dev_orphans.clear();
    for (std::uint32_t id = 1; id < nb; ++id) {
        const BNode& n = m.bnodes[id];
        if (!n.alive) continue;
        if (n.ckpts_in_subtree == 0 && (n.dev_kv_blocks + n.dev_state_blocks) > 0) {
            const bool dem = (n.dev_kv_demoted + n.dev_state_demoted) > 0;
            dev_orphans.push_back(MirrorState::OrphanEntry{dem, n.boundary_tokens, n.hash});
        }
        if (cfg.has_host_tier) {
            const bool dead_node = (avail_ckpts_in_subtree[id] == 0);
            // Host KV blocks on `n` are unused if host_kv_users[id] == 0.
            if (n.host_kv_blocks > 0 && host_kv_users[id] == 0) {
                snap->host_unused.push_back(GdsRankSnapshot::HostUnusedEntry{
                    .hash = n.hash,
                    .group_id = GdsRankSnapshot::kAllGroups,  // sentinel: KV groups on node
                    .page_offset = 0,
                    .depth_tokens = n.boundary_tokens,
                    .dead_orphan = dead_node,
                });
            }
            // Host State blocks on `n` are unused if host_state_users[id] == 0.
            if (n.host_state_blocks > 0 && host_state_users[id] == 0) {
                snap->host_unused.push_back(GdsRankSnapshot::HostUnusedEntry{
                    .hash = n.hash,
                    .group_id = GdsRankSnapshot::kAllGroups - 1,  // sentinel: State groups on node
                    .page_offset = 0,
                    .depth_tokens = n.boundary_tokens,
                    .dead_orphan = dead_node,
                });
            }
        }
    }
    auto orphan_cmp = [](const MirrorState::OrphanEntry& a, const MirrorState::OrphanEntry& b) {
        if (a.demoted != b.demoted) return a.demoted > b.demoted;
        if (a.depth != b.depth) return a.depth > b.depth;
        return ContentHashLess(a.hash, b.hash);
    };
    std::sort(dev_orphans.begin(), dev_orphans.end(), orphan_cmp);
    snap->device_orphans.reserve(dev_orphans.size());
    for (auto& o : dev_orphans) snap->device_orphans.push_back(std::move(o.hash));

    // Dead orphans FIRST (dead_orphan == true), then redundant Device duplicates, deepest-first.
    std::sort(snap->host_unused.begin(), snap->host_unused.end(),
              [](const GdsRankSnapshot::HostUnusedEntry& a, const GdsRankSnapshot::HostUnusedEntry& b) {
                  if (a.dead_orphan != b.dead_orphan) return a.dead_orphan > b.dead_orphan;
                  if (a.depth_tokens != b.depth_tokens) return a.depth_tokens > b.depth_tokens;
                  if (a.group_id != b.group_id) return a.group_id < b.group_id;
                  return ContentHashLess(a.hash, b.hash);
              });

    if (cfg.has_disk_tier && !m.host_disk_clean_keys.empty()) {
        snap->host_clean.reserve(m.host_disk_clean_keys.size());
        for (const auto& pk : m.host_disk_clean_keys) {
            if (pk.bnode_id == kInvalidId || pk.bnode_id >= nb || !m.bnodes[pk.bnode_id].alive) continue;
            const BNode& n = m.bnodes[pk.bnode_id];
            const std::uint32_t g = pk.group_id;
            const std::int32_t u_cnt =
                cfg.group_is_state[g] ? host_state_users[pk.bnode_id] : host_kv_users[pk.bnode_id];
            if (u_cnt <= 0) continue;  // Already covered by host_unused (reclaimed before Disk clean)!
            const double users = static_cast<double>(u_cnt);
            const double cost = (g < cfg.disk_block_costs.size()) ? cfg.disk_block_costs[g] : 0.0;
            const double packing =
                (g < cfg.host_group_packing.size()) ? static_cast<double>(cfg.host_group_packing[g]) : 1.0;
            snap->host_clean.push_back(GdsHostCleanCandidate{
                .hash = n.hash,
                .group_id = g,
                .page_offset = static_cast<std::int32_t>(pk.page_offset),
                .rank = cost * users * packing,
                .depth_tokens = n.boundary_tokens,
            });
        }
        std::sort(snap->host_clean.begin(), snap->host_clean.end(), [](const auto& a, const auto& b) {
            const auto ta = std::tie(a.rank, a.depth_tokens, a.group_id, a.page_offset);
            const auto tb = std::tie(b.rank, b.depth_tokens, b.group_id, b.page_offset);
            if (ta != tb) return ta < tb;
            return ContentHashLess(a.hash, b.hash);
        });
    }

    // Unified deterministic sort for Device and Host ranked queues.
    auto ranked_cmp = [](const GdsRankedUnit& a, const GdsRankedUnit& b) {
        const auto ka = std::tuple{a.ordinary, a.score, a.fresh, a.sequence, static_cast<int>(a.kind)};
        const auto kb = std::tuple{b.ordinary, b.score, b.fresh, b.sequence, static_cast<int>(b.kind)};
        if (ka != kb) return ka < kb;
        return ContentHashLess(a.hash, b.hash);
    };
    std::sort(snap->device_ranked.begin(), snap->device_ranked.end(), ranked_cmp);
    std::sort(snap->host_ranked.begin(), snap->host_ranked.end(), ranked_cmp);
    std::sort(snap->cleaning_ranked.begin(), snap->cleaning_ranked.end(), [](const auto& a, const auto& b) {
        const auto ka = std::tuple{a.score, a.sequence};
        const auto kb = std::tuple{b.score, b.sequence};
        if (ka != kb) return ka < kb;
        return ContentHashLess(a.hash, b.hash);
    });

    return snap;
}

}  // namespace tokenspeed
