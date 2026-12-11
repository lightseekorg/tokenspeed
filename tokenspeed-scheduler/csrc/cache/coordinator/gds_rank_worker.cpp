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

    std::uint64_t device_indexed_blocks{0};
    std::uint64_t host_indexed_blocks{0};
    std::int32_t closed_blocks_per_page{0};
    double device_watermark{0.0};
    double host_watermark{0.0};

    explicit MirrorState(const GdsRankConfig& config) : cfg{config} {
        bnodes.emplace_back();  // sentinel 0
        ckpts.emplace_back();   // sentinel 0
        for (std::size_t g = 0; g < cfg.num_groups; ++g) {
            if (cfg.group_is_prefix_closed[g]) {
                closed_blocks_per_page += cfg.group_blocks_per_boundary[g];
            }
        }
    }

    std::int32_t expectedClosedBlocks(std::int32_t tail_tokens) const noexcept {
        if (tail_tokens <= 0) return closed_blocks_per_page;
        std::int32_t total = 0;
        for (std::size_t g = 0; g < cfg.num_groups; ++g) {
            if (!cfg.group_is_prefix_closed[g]) continue;
            const std::int32_t bg = cfg.group_block_granularity[g];
            total += (tail_tokens + bg - 1) / bg;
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
            // Prevent accidental cycle if out-of-order.
            bool creates_cycle = false;
            for (std::uint32_t p = new_parent, steps = 0; p != kInvalidId && steps < 65536;
                 p = bnodes[p].parent_id, ++steps) {
                if (p == id) {
                    creates_cycle = true;
                    break;
                }
            }
            if (!creates_cycle) {
                const std::int32_t sub_ckpts = node.ckpts_in_subtree;
                const std::int32_t sub_lower = node.lower_ckpts_in_subtree;
                if (old_parent != kInvalidId) {
                    addSubtreeCkpts(old_parent, -sub_ckpts, -sub_lower);
                }
                node.parent_id = new_parent;
                if (new_parent != kInvalidId) {
                    addSubtreeCkpts(new_parent, sub_ckpts, sub_lower);
                }
            }
        }
        node.linked = true;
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

        const bool is_state = cfg.group_is_state[g];
        const bool is_closed = cfg.group_is_prefix_closed[g];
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
    for (auto it = snapshot_ring_.rbegin(); it != snapshot_ring_.rend(); ++it) {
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
        {
            std::lock_guard<std::mutex> lock(mutex_);
            completed_epoch_ = batch.epoch;
            latest_snapshot_ = snap;
            snapshot_ring_.push_back(std::move(snap));
            while (snapshot_ring_.size() > kRingSize) {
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
}

std::shared_ptr<const GdsRankSnapshot> GdsRankWorker::buildSnapshot(std::uint64_t epoch) {
    const MirrorState& m = *mirror_;
    const GdsRankConfig& cfg = m.cfg;
    auto snap = std::make_shared<GdsRankSnapshot>();
    snap->epoch = epoch;
    snap->total_checkpoints = m.ckpt_by_hash.size();
    snap->total_boundary_nodes = m.bnode_by_hash.size();
    snap->device_indexed_blocks = m.device_indexed_blocks;
    snap->host_indexed_blocks = m.host_indexed_blocks;

    const std::size_t nb = m.bnodes.size();
    const std::size_t nc = m.ckpts.size();

    // Pass 1: Memoized top-down route availability & Disk read cost along BoundaryTree.
    std::vector<std::uint8_t> visited(nb, 0);
    std::vector<std::uint8_t> dev_prefix_ok(nb, 0);
    std::vector<std::uint8_t> ram_prefix_ok(nb, 0);
    std::vector<std::uint8_t> disk_prefix_ok(nb, 0);
    std::vector<double> disk_prefix_cost(nb, 0.0);
    std::vector<double> host_suffix_disk_cost(nb, 0.0);
    std::vector<std::uint32_t> chain;

    for (std::uint32_t id = 1; id < nb; ++id) {
        if (!m.bnodes[id].alive || visited[id]) continue;
        chain.clear();
        std::uint32_t cur = id;
        while (cur != kInvalidId && !visited[cur]) {
            visited[cur] = 1;
            chain.push_back(cur);
            cur = m.bnodes[cur].parent_id;
        }
        for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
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
        }
    }

    // Pass 2: Evaluate each checkpoint's route status & Disk read cost.
    std::vector<std::uint8_t> ckpt_available(nc, 0);
    std::vector<std::uint8_t> ckpt_dev_ready(nc, 0);
    std::vector<std::uint8_t> ckpt_ram_ready(nc, 0);
    std::vector<double> ckpt_disk_cost(nc, 0.0);

    for (std::uint32_t cid = 1; cid < nc; ++cid) {
        const CkptNode& c = m.ckpts[cid];
        if (!c.alive || c.bnode_id == kInvalidId) continue;
        const BNode& bn = m.bnodes[c.bnode_id];
        const bool dev_state_ok = bn.dev_state_blocks >= cfg.num_state_groups;
        const bool ram_state_ok = bn.ram_union_state_blocks >= cfg.num_state_groups;
        const bool disk_state_ok = bn.any_union_state_blocks >= cfg.num_state_groups;

        const bool dev_ok = dev_state_ok && (dev_prefix_ok[c.bnode_id] != 0);
        const bool ram_ok = dev_ok || (ram_state_ok && (ram_prefix_ok[c.bnode_id] != 0));
        const bool disk_ok = !ram_ok && cfg.has_disk_tier && disk_state_ok && (disk_prefix_ok[c.bnode_id] != 0);

        ckpt_dev_ready[cid] = dev_ok ? 1 : 0;
        ckpt_ram_ready[cid] = ram_ok ? 1 : 0;
        ckpt_available[cid] = (ram_ok || disk_ok) ? 1 : 0;
        if (ram_ok) {
            ckpt_disk_cost[cid] = 0.0;
        } else if (disk_ok) {
            ckpt_disk_cost[cid] = disk_prefix_cost[c.bnode_id] + bn.disk_only_state_cost;
        } else {
            ckpt_disk_cost[cid] = std::numeric_limits<double>::infinity();
        }
    }

    // Pass 2b: Compute exact Host-route usage and available-checkpoint subtree counts per BNode!
    // A checkpoint that is already device_ready uses ZERO Host blocks (all its Host copies are
    // redundant Device duplicates!). A broken checkpoint (!ckpt_available) has 0 live route users
    // and its blocks are dead orphans (reclaimed before Disk clean copies!).
    std::vector<std::int32_t> avail_ckpts_in_subtree(nb, 0);
    std::vector<std::int32_t> host_state_users(nb, 0);
    std::vector<std::int32_t> host_kv_users(nb, 0);
    std::vector<std::uint32_t> host_kv_single_owner(nb, 0);  // XOR of cid when host_kv_users == 1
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
        // Walk upwards along the Host suffix (pages where dev_prefix_ok == 0).
        std::uint32_t cur = b;
        std::size_t guard = 0;
        while (cur != kInvalidId && guard++ < nb) {
            if (dev_prefix_ok[cur]) break;
            ++host_kv_users[cur];
            host_kv_single_owner[cur] ^= cid;
            cur = m.bnodes[cur].parent_id;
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

        snap->ckpt_meta.emplace(c.hash, GdsRankSnapshot::CkptMeta{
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
        std::int64_t total_dev_units = bn.dev_state_units;
        std::int32_t total_dev_blocks = bn.dev_state_blocks;
        std::int32_t total_dev_demoted = bn.dev_state_demoted;

        std::int64_t hb_kv_units = 0;
        std::int32_t hb_kv_blocks = 0;
        std::int32_t hb_kv_demoted = 0;
        std::int64_t db_kv_units = 0;
        std::int32_t db_kv_blocks = 0;
        std::int32_t db_kv_demoted = 0;

        if (bn.ckpts_in_subtree == 1) {
            bool hb_suffix_open = cfg.has_host_tier && (bn.dev_state_blocks == 0 || state_host_backed);
            bool db_suffix_open =
                cfg.has_disk_tier && (bn.dev_state_blocks == 0 || state_host_backed || state_disk_backed);
            std::uint32_t cur = c.bnode_id;
            std::size_t guard = 0;
            while (cur != kInvalidId && guard++ < nb) {
                const BNode& pn = m.bnodes[cur];
                if (pn.ckpts_in_subtree != 1) break;
                total_dev_units += pn.dev_kv_units;
                total_dev_blocks += pn.dev_kv_blocks;
                total_dev_demoted += pn.dev_kv_demoted;

                if (hb_suffix_open) {
                    if (pn.dev_kv_blocks == 0) {
                        // Already off Device; suffix stays contiguous.
                    } else if (pn.dev_kv_backed_host == pn.dev_kv_blocks) {
                        hb_kv_units += pn.dev_kv_units;
                        hb_kv_blocks += pn.dev_kv_blocks;
                        hb_kv_demoted += pn.dev_kv_demoted;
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
                    } else {
                        db_suffix_open = false;
                    }
                }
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

        const std::int64_t backed_units = std::max(hb_units, db_total_units);
        const std::int64_t unbacked_units = total_dev_units - backed_units;
        if (unbacked_units > 0) {
            const double size_blocks = static_cast<double>(unbacked_units) / dev_scale;
            const bool ordinary = (total_dev_blocks == 0) || (total_dev_demoted < total_dev_blocks);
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
            {
                std::uint32_t cur = c.bnode_id;
                std::size_t guard = 0;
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
                    const double extra_read_cost = bn.host_state_disk_cost + host_suffix_disk_cost[c.bnode_id];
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
    struct OrphanEntry {
        bool demoted;
        std::int32_t depth;
        ContentHash hash;
    };
    std::vector<OrphanEntry> dev_orphans;
    for (std::uint32_t id = 1; id < nb; ++id) {
        const BNode& n = m.bnodes[id];
        if (!n.alive) continue;
        if (n.ckpts_in_subtree == 0 && (n.dev_kv_blocks + n.dev_state_blocks) > 0) {
            const bool dem = (n.dev_kv_demoted + n.dev_state_demoted) > 0;
            dev_orphans.push_back({dem, n.boundary_tokens, n.hash});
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
    auto orphan_cmp = [](const OrphanEntry& a, const OrphanEntry& b) {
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
