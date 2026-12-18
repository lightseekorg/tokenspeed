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
#include <bit>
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
constexpr std::uint32_t kNotInActive = std::numeric_limits<std::uint32_t>::max();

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

// Hot <=64-byte (single cache line) boundary node layout for Pass 1 / Pass 2b / Pre-Pass 3 / Pass 4.
// 64-bit KV capacity units live in parallel `bnode_kv_units`, cold metadata (ContentHash,
// checkpoint-only State counts, intrusive child list, mutation-only bookkeeping) lives in
// parallel `bnode_cold`, and Disk KV costs live in `bnode_kv_costs` (allocated only with Disk).
struct BNode {
    std::uint32_t parent_id{kInvalidId};
    std::int32_t boundary_tokens{0};
    std::int32_t tail_tokens{0};
    std::uint32_t ckpt_id{kInvalidId};
    std::int32_t ckpts_in_subtree{0};
    std::int16_t dev_kv_blocks{0};
    std::int16_t dev_state_blocks{0};
    std::int16_t host_kv_blocks{0};
    std::int16_t host_state_blocks{0};
    std::int16_t promise_kv_blocks{0};
    std::int16_t promise_state_blocks{0};
    std::int16_t dev_closed_blocks{0};
    std::int16_t host_closed_blocks{0};
    std::int16_t ram_closed_blocks{0};
    std::int16_t disk_closed_blocks{0};
    std::int16_t disk_only_closed_blocks{0};
    std::int16_t mem_only_kv_blocks{0};
    std::int16_t dev_kv_backed_host{0};
    std::int16_t dev_kv_backed_disk{0};
    std::int16_t host_kv_backed_disk{0};
    std::int16_t host_kv_dirty_blocks{0};
    std::int16_t dev_kv_demoted{0};
    std::int16_t host_kv_demoted{0};
    std::uint8_t alive{0};
};
static_assert(sizeof(BNode) <= 64, "BNode hot struct must fit in one 64-byte cache line");

struct BNodeKvUnits {
    std::int64_t dev_kv_units{0};
    std::int64_t host_kv_units{0};
};

struct BNodeKvCost {
    double disk_only_kv_cost{0.0};
    double host_kv_disk_cost{0.0};
};

struct BNodeCold {
    ContentHash hash{};
    std::uint32_t mem_active_pos{kNotInActive};
    std::uint32_t first_child_bnode{kInvalidId};
    std::uint32_t prev_sibling_bnode{kInvalidId};
    std::uint32_t next_sibling_bnode{kInvalidId};
    std::int32_t child_count{0};
    std::int32_t disk_only_broken_in_subtree{0};
    std::int64_t dev_state_units{0};
    std::int64_t host_state_units{0};
    std::int16_t disk_kv_blocks{0};
    std::int16_t disk_state_blocks{0};
    std::int16_t host_or_promise_state_blocks{0};
    std::int16_t any_lower_state_blocks{0};
    std::int16_t dev_host_state_blocks{0};
    std::int16_t ram_union_state_blocks{0};
    std::int16_t any_union_state_blocks{0};
    std::int16_t dev_state_backed_host{0};
    std::int16_t dev_state_backed_disk{0};
    std::int16_t dev_state_demoted{0};
    std::int16_t host_state_backed_disk{0};
    std::int16_t host_state_dirty_blocks{0};
    std::int16_t host_state_demoted{0};
    double disk_only_state_cost{0.0};
    double host_state_disk_cost{0.0};
};

struct CkptNode {
    ContentHash hash{};
    std::uint32_t id{kInvalidId};
    std::uint32_t bnode_id{kInvalidId};
    std::uint32_t parent_ckpt_id{kInvalidId};
    std::uint32_t first_child_ckpt{kInvalidId};
    std::uint32_t prev_sibling_ckpt{kInvalidId};
    std::uint32_t next_sibling_ckpt{kInvalidId};
    std::uint32_t mem_active_pos{kNotInActive};
    std::int32_t tokens{0};
    double stamp{0.0};
    double host_stamp{0.0};
    bool fresh{true};
    bool alive{false};
    bool disk_only_ok{false};
    std::uint64_t sequence{0};
    std::uint64_t last_touch_seq{0};
};

inline bool HasMemBlocks(const BNode& n) noexcept {
    return (n.dev_kv_blocks + n.dev_state_blocks + n.host_kv_blocks + n.host_state_blocks + n.promise_kv_blocks +
            n.promise_state_blocks) > 0;
}

}  // namespace

struct GdsRankWorker::MirrorState {
    GdsRankConfig cfg;
    std::vector<BNode> bnodes;                 // 1-based hot <=64B nodes; index 0 is sentinel
    std::vector<BNodeKvUnits> bnode_kv_units;  // parallel 64-bit KV capacity units
    std::vector<BNodeCold> bnode_cold;         // parallel cold metadata & State counts
    std::vector<BNodeKvCost> bnode_kv_costs;   // parallel Disk KV costs (allocated only when has_disk_tier)
    std::vector<std::uint32_t> free_bnodes;
    std::unordered_map<ContentHash, std::uint32_t> bnode_by_hash;

    std::vector<CkptNode> ckpts;  // 1-based; index 0 is sentinel
    std::vector<std::uint32_t> free_ckpts;
    std::unordered_map<ContentHash, std::uint32_t> ckpt_by_hash;

    // Compact active memory sets (BNode / CkptNode holding Device, Host, or Promise blocks).
    // Keeps buildSnapshot() strictly O(N_mem) independent of TB-scale Disk-only nodes.
    std::vector<std::uint32_t> active_mem_bnodes;
    std::vector<std::uint32_t> active_mem_ckpts;

    // Reusable generation-stamped scratch buffers for zero-allocation steady-state snapshots.
    struct NodeScratch {
        std::uint32_t vis_gen{0};
        std::uint8_t dev_prefix_ok{0};
        std::uint8_t has_dev_in_ancestors{0};
        std::uint8_t host_ready_prefix_ok{0};
        std::uint8_t ram_prefix_ok{0};
        std::uint8_t disk_prefix_ok{0};
        std::uint8_t is_live_dev_node{0};
        std::uint8_t in_init_forest{0};
        std::uint8_t anc_mem_only_kv{0};
        std::uint8_t unblocked_dev_anc{0};
        std::uint8_t has_host_kv_anc{0};
        std::int32_t init_live_dev_desc{0};
        std::int32_t avail_ckpts_in_subtree{0};
        std::int32_t non_dev_ready_ckpts_in_subtree{0};
        std::int32_t mem_ckpts_in_subtree{0};
        std::int32_t eval_disk_only_broken_in_subtree{0};
        std::int32_t host_state_users{0};
        std::int32_t host_kv_users{0};
        std::uint32_t host_kv_single_owner{0};
        std::int32_t live_dev_nodes_in_subtree{0};
        std::int32_t remaining_children{0};
        std::int32_t host_kv_diff_users{0};
        std::uint32_t host_kv_diff_owner{0};
        std::int32_t closed_dev_split{0};
        std::uint32_t closed_dev_split_node{kInvalidId};
        std::int32_t closed_last_missing_ram{-1};
        std::int32_t closed_last_missing_disk{-1};
    };

    struct DiskPrefixScratch {
        double disk_cost{0.0};
        double host_disk_cost{0.0};
        std::int32_t dirty_blocks{0};
    };

    struct SwaNodeScratch {
        std::int32_t last_missing_dev{-1};
        std::int32_t last_missing_ram{-1};
        std::int32_t last_missing_disk{-1};
        std::int32_t sink_first_missing_dev{0};
        std::int32_t sink_last_missing_ram{-1};
        std::int32_t sink_last_missing_disk{-1};
    };

    struct SnapshotScratch {
        std::uint32_t gen{0};
        std::vector<NodeScratch> nodes;
        std::vector<DiskPrefixScratch> disk_prefix;
        std::vector<std::vector<SwaNodeScratch>> swa;

        std::vector<std::uint32_t> ckpt_eval_gen;
        std::vector<std::uint32_t> visited_bnodes;
        std::vector<std::uint32_t> eval_ckpts;
        std::vector<std::uint32_t> chain;
        std::vector<std::uint32_t> bfs_q;
        std::vector<std::uint8_t> ckpt_available;
        std::vector<std::uint8_t> ckpt_dev_ready;
        std::vector<std::uint8_t> ckpt_ram_ready;
        std::vector<double> ckpt_disk_cost;
        std::vector<std::int64_t> ckpt_hdb_units;
        std::vector<std::int32_t> ckpt_hdb_blocks;
        std::vector<std::int32_t> ckpt_hdb_demoted;
        std::vector<std::int64_t> ckpt_hub_units;
        std::vector<std::int32_t> ckpt_hub_blocks;
        std::vector<std::int32_t> ckpt_hub_demoted;
        std::vector<std::uint8_t> ckpt_hdb_open;
        std::vector<std::int32_t> ckpt_split_tokens;
        std::vector<std::uint32_t> ckpt_split_stop_node;
        std::vector<std::uint8_t> ckpt_device_tail;

        void Prepare(std::size_t nb, std::size_t nc, std::size_t num_swa, bool has_disk) {
            if (++gen == 0) {
                for (auto& ns : nodes) ns.vis_gen = 0u;
                std::fill(ckpt_eval_gen.begin(), ckpt_eval_gen.end(), 0u);
                gen = 1;
            }
            if (nodes.size() < nb) {
                nodes.resize(nb);
            }
            if (has_disk && disk_prefix.size() < nb) {
                disk_prefix.resize(nb);
            }
            if (ckpt_eval_gen.size() < nc) {
                ckpt_eval_gen.resize(nc, 0u);
                ckpt_available.resize(nc, 0);
                ckpt_dev_ready.resize(nc, 0);
                ckpt_ram_ready.resize(nc, 0);
                ckpt_disk_cost.resize(nc, 0.0);
                ckpt_hdb_units.resize(nc, 0);
                ckpt_hdb_blocks.resize(nc, 0);
                ckpt_hdb_demoted.resize(nc, 0);
                ckpt_hub_units.resize(nc, 0);
                ckpt_hub_blocks.resize(nc, 0);
                ckpt_hub_demoted.resize(nc, 0);
                ckpt_hdb_open.resize(nc, 0);
            }
            if (num_swa > 0) {
                if (swa.size() != num_swa) {
                    swa.resize(num_swa);
                }
                for (std::size_t s = 0; s < num_swa; ++s) {
                    if (swa[s].size() < nb) {
                        swa[s].resize(nb);
                    }
                }
                if (ckpt_split_tokens.size() < nc) {
                    ckpt_split_tokens.resize(nc, 0);
                    ckpt_split_stop_node.resize(nc, kInvalidId);
                    ckpt_device_tail.resize(nc, 0);
                }
            }
            visited_bnodes.clear();
            eval_ckpts.clear();
            chain.clear();
            bfs_q.clear();
        }
    };
    mutable SnapshotScratch scratch;

    std::unordered_map<PackedBlockKey, std::uint8_t, PackedBlockKeyHash> block_flags;

    std::uint64_t device_indexed_blocks{0};
    std::uint64_t host_indexed_blocks{0};
    std::int32_t closed_blocks_per_page{0};
    std::vector<std::uint32_t> active_swa_groups;  // non-replayable kSlidingWindow groups
    std::vector<std::int32_t> group_to_swa_slot;   // group_id -> index into active_swa_groups (-1 if none)
    std::vector<std::uint8_t> swa_slot_use_bitmask;
    // Flat per-BNode bitmasks for fast O(1) SWA residency checks without block_flags hash lookups.
    std::vector<std::vector<std::uint64_t>> swa_dev_mask;
    std::vector<std::vector<std::uint64_t>> swa_ram_mask;
    std::vector<std::vector<std::uint64_t>> swa_disk_mask;       // host || promise || disk
    std::vector<std::vector<std::uint64_t>> swa_disk_only_mask;  // strict kBitDisk
    double device_watermark{0.0};
    double host_watermark{0.0};
    std::uint64_t disk_route_losses{0};
    std::size_t disk_only_broken_count{0};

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
        bnodes.emplace_back();          // sentinel 0
        bnode_kv_units.emplace_back();  // sentinel 0
        bnode_cold.emplace_back();      // sentinel 0
        if (cfg.has_disk_tier) bnode_kv_costs.emplace_back();
        ckpts.emplace_back();  // sentinel 0
        group_to_swa_slot.assign(cfg.num_groups, -1);
        std::int64_t total_kv_blocks_per_boundary = 0;
        for (std::size_t g = 0; g < cfg.num_groups; ++g) {
            if (!cfg.group_is_state[g]) {
                total_kv_blocks_per_boundary += cfg.group_blocks_per_boundary[g];
            }
            if (cfg.group_is_prefix_closed[g]) {
                closed_blocks_per_page += cfg.group_blocks_per_boundary[g];
            }
            if (cfg.group_is_sliding[g] && !cfg.group_is_replayable[g]) {
                _assert(cfg.group_sliding_window[g] > 0,
                        "non-replayable sliding-window group requires positive sliding_window");
                const auto slot = static_cast<std::int32_t>(active_swa_groups.size());
                group_to_swa_slot[g] = slot;
                active_swa_groups.push_back(static_cast<std::uint32_t>(g));
                swa_slot_use_bitmask.push_back(cfg.group_blocks_per_boundary[g] <= 64 ? 1 : 0);
            }
        }
        _assert(total_kv_blocks_per_boundary <= std::numeric_limits<std::int16_t>::max(),
                "GdsRankWorker per-boundary KV block count exceeds int16_t");
        _assert(cfg.num_state_groups <= std::numeric_limits<std::int16_t>::max(),
                "GdsRankWorker per-boundary State block count exceeds int16_t");
        const std::size_t n_swa = active_swa_groups.size();
        swa_dev_mask.assign(n_swa, std::vector<std::uint64_t>(1, 0u));
        swa_ram_mask.assign(n_swa, std::vector<std::uint64_t>(1, 0u));
        swa_disk_mask.assign(n_swa, std::vector<std::uint64_t>(1, 0u));
        swa_disk_only_mask.assign(n_swa, std::vector<std::uint64_t>(1, 0u));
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
            bnode_kv_units[id] = BNodeKvUnits{};
            bnode_cold[id] = BNodeCold{};
            if (cfg.has_disk_tier) bnode_kv_costs[id] = BNodeKvCost{};
            for (std::size_t s = 0; s < swa_dev_mask.size(); ++s) {
                swa_dev_mask[s][id] = 0u;
                swa_ram_mask[s][id] = 0u;
                swa_disk_mask[s][id] = 0u;
                swa_disk_only_mask[s][id] = 0u;
            }
        } else {
            id = static_cast<std::uint32_t>(bnodes.size());
            bnodes.emplace_back();
            bnode_kv_units.emplace_back();
            bnode_cold.emplace_back();
            if (cfg.has_disk_tier) bnode_kv_costs.emplace_back();
            for (std::size_t s = 0; s < swa_dev_mask.size(); ++s) {
                swa_dev_mask[s].push_back(0u);
                swa_ram_mask[s].push_back(0u);
                swa_disk_mask[s].push_back(0u);
                swa_disk_only_mask[s].push_back(0u);
            }
        }
        bnodes[id].alive = 1;
        bnode_cold[id].hash = hash;
        bnode_by_hash.emplace(hash, id);
        return id;
    }

    void addSubtreeCkpts(std::uint32_t start_bnode, std::int32_t ckpt_delta) noexcept {
        if (ckpt_delta == 0) return;
        std::uint32_t cur = start_bnode;
        std::size_t guard = 0;
        while (cur != kInvalidId && guard++ < bnodes.size()) {
            BNode& n = bnodes[cur];
            n.ckpts_in_subtree += ckpt_delta;
            if (n.ckpts_in_subtree < 0) n.ckpts_in_subtree = 0;
            cur = n.parent_id;
        }
    }

    void addSubtreeDiskBroken(std::uint32_t start_bnode, std::int32_t broken_delta) noexcept {
        if (broken_delta == 0) return;
        std::uint32_t cur = start_bnode;
        std::size_t guard = 0;
        while (cur != kInvalidId && guard++ < bnodes.size()) {
            BNodeCold& nc = bnode_cold[cur];
            nc.disk_only_broken_in_subtree += broken_delta;
            if (nc.disk_only_broken_in_subtree < 0) nc.disk_only_broken_in_subtree = 0;
            cur = bnodes[cur].parent_id;
        }
    }

    void attachBNodeParent(std::uint32_t id, std::uint32_t parent_id) noexcept {
        BNode& n = bnodes[id];
        BNodeCold& nc = bnode_cold[id];
        n.parent_id = parent_id;
        nc.prev_sibling_bnode = kInvalidId;
        nc.next_sibling_bnode = kInvalidId;
        if (parent_id != kInvalidId && parent_id < bnodes.size()) {
            BNodeCold& pc = bnode_cold[parent_id];
            const std::uint32_t old_head = pc.first_child_bnode;
            nc.next_sibling_bnode = old_head;
            if (old_head != kInvalidId) {
                bnode_cold[old_head].prev_sibling_bnode = id;
            }
            pc.first_child_bnode = id;
            ++pc.child_count;
        }
    }

    void detachBNodeParent(std::uint32_t id) noexcept {
        BNode& n = bnodes[id];
        BNodeCold& nc = bnode_cold[id];
        const std::uint32_t parent_id = n.parent_id;
        if (parent_id != kInvalidId && parent_id < bnodes.size()) {
            BNodeCold& pc = bnode_cold[parent_id];
            if (nc.prev_sibling_bnode != kInvalidId) {
                bnode_cold[nc.prev_sibling_bnode].next_sibling_bnode = nc.next_sibling_bnode;
            } else if (pc.first_child_bnode == id) {
                pc.first_child_bnode = nc.next_sibling_bnode;
            }
            if (nc.next_sibling_bnode != kInvalidId) {
                bnode_cold[nc.next_sibling_bnode].prev_sibling_bnode = nc.prev_sibling_bnode;
            }
            if (pc.child_count > 0) --pc.child_count;
        }
        n.parent_id = kInvalidId;
        nc.prev_sibling_bnode = kInvalidId;
        nc.next_sibling_bnode = kInvalidId;
    }

    void setCkptDiskOnlyOk(std::uint32_t cid, bool ok) noexcept {
        CkptNode& c = ckpts[cid];
        if (!c.alive || c.disk_only_ok == ok) return;
        c.disk_only_ok = ok;
        const std::int32_t broken_delta = ok ? -1 : 1;
        if (broken_delta > 0) {
            ++disk_only_broken_count;
        } else if (disk_only_broken_count > 0) {
            --disk_only_broken_count;
        }
        if (c.bnode_id != kInvalidId) {
            addSubtreeDiskBroken(c.bnode_id, broken_delta);
        }
    }

    void collectSubtreeCkpts(std::uint32_t root_bnode, bool only_disk_broken, bool only_disk_ok,
                             std::vector<std::uint32_t>& out) const {
        out.clear();
        if (root_bnode == kInvalidId || root_bnode >= bnodes.size()) return;
        if (!bnodes[root_bnode].alive || bnodes[root_bnode].ckpts_in_subtree <= 0) return;
        if (only_disk_broken && bnode_cold[root_bnode].disk_only_broken_in_subtree <= 0) return;
        if (only_disk_ok && bnodes[root_bnode].ckpts_in_subtree <= bnode_cold[root_bnode].disk_only_broken_in_subtree) {
            return;
        }
        std::vector<std::uint32_t> stack;
        stack.push_back(root_bnode);
        std::size_t guard = 0;
        const std::size_t max_steps = bnodes.size();
        while (!stack.empty() && guard++ < max_steps) {
            const std::uint32_t u = stack.back();
            stack.pop_back();
            const BNode& un = bnodes[u];
            if (!un.alive || un.ckpts_in_subtree <= 0) continue;
            if (only_disk_broken && bnode_cold[u].disk_only_broken_in_subtree <= 0) continue;
            if (only_disk_ok && un.ckpts_in_subtree <= bnode_cold[u].disk_only_broken_in_subtree) continue;
            if (un.ckpt_id != kInvalidId) {
                const CkptNode& c = ckpts[un.ckpt_id];
                if (c.alive) {
                    if ((!only_disk_broken || !c.disk_only_ok) && (!only_disk_ok || c.disk_only_ok)) {
                        out.push_back(un.ckpt_id);
                    }
                }
            }
            for (std::uint32_t ch = bnode_cold[u].first_child_bnode; ch != kInvalidId;
                 ch = bnode_cold[ch].next_sibling_bnode) {
                if (bnodes[ch].alive && bnodes[ch].ckpts_in_subtree > 0) {
                    stack.push_back(ch);
                }
            }
        }
    }

    bool evaluateCkptAvailable(std::uint32_t cid, bool disk_only) const {
        if (cid == kInvalidId || cid >= ckpts.size()) return false;
        const CkptNode& c = ckpts[cid];
        if (!c.alive || c.bnode_id == kInvalidId) return false;
        const std::uint32_t b = c.bnode_id;
        const BNode& bn = bnodes[b];
        const BNodeCold& bc = bnode_cold[b];
        const bool has_swa = !active_swa_groups.empty();
        const std::int32_t page = cfg.prefix_granularity;

        if (disk_only) {
            if (!cfg.has_disk_tier) return false;
            if (bc.disk_state_blocks < cfg.num_state_groups) return false;
            if (!has_swa) {
                std::uint32_t cur = b;
                std::size_t guard = 0;
                while (cur != kInvalidId && guard++ < bnodes.size()) {
                    const BNode& n = bnodes[cur];
                    const std::int32_t exp = expectedClosedBlocks(n.tail_tokens);
                    if (exp > 0 && n.disk_only_closed_blocks < exp) return false;
                    cur = n.parent_id;
                }
                return true;
            }
            const std::int32_t tokens = c.tokens;
            const std::int32_t tail = tokens % page;
            const std::int32_t full = tokens - tail;
            const std::uint32_t full_bnode = (tail == 0) ? b : bn.parent_id;
            if (tail > 0) {
                const std::int32_t exp_tail = expectedClosedBlocks(tail);
                if (exp_tail > 0 && bn.disk_only_closed_blocks < exp_tail) return false;
                for (std::size_t s = 0; s < active_swa_groups.size(); ++s) {
                    const std::uint32_t g = active_swa_groups[s];
                    const std::int32_t grain = cfg.group_block_granularity[g];
                    const std::int32_t W = cfg.group_sliding_window[g];
                    const std::int32_t first_off = std::max(0, tail - W + 1) / grain;
                    const std::int32_t end_off = CeilDiv(tail, grain);
                    if (swa_slot_use_bitmask[s] && end_off <= 64) {
                        if (first_off < end_off) {
                            const std::uint32_t width = static_cast<std::uint32_t>(end_off - first_off);
                            const std::uint64_t req =
                                ((width == 64) ? ~std::uint64_t{0} : ((std::uint64_t{1} << width) - 1))
                                << static_cast<unsigned>(first_off);
                            if ((swa_disk_only_mask[s][b] & req) != req) return false;
                        }
                    } else {
                        for (std::int32_t off = first_off; off < end_off; ++off) {
                            if ((blockMask(b, g, off) & kBitDisk) == 0) return false;
                        }
                    }
                }
            }
            if (full > 0) {
                if (full_bnode == kInvalidId) return false;
                std::uint32_t cur = full_bnode;
                std::size_t guard = 0;
                while (cur != kInvalidId && guard++ < bnodes.size()) {
                    const BNode& n = bnodes[cur];
                    if (n.tail_tokens != 0 || n.boundary_tokens < page) return false;
                    const std::int32_t page_start = n.boundary_tokens - page;
                    if (n.parent_id == kInvalidId && page_start > 0) return false;
                    if (closed_blocks_per_page > 0 && n.disk_only_closed_blocks < closed_blocks_per_page) return false;
                    for (std::size_t s = 0; s < active_swa_groups.size(); ++s) {
                        const std::uint32_t g = active_swa_groups[s];
                        const std::int32_t grain = cfg.group_block_granularity[g];
                        const std::int32_t per_page = cfg.group_blocks_per_boundary[g];
                        const std::int32_t W = cfg.group_sliding_window[g];
                        const std::int32_t sink_blocks = cfg.group_sink_blocks[g];
                        const std::int32_t past_end = CeilDiv(tokens, grain);
                        const std::int32_t first_row = std::max(0, tokens - W + 1);
                        const std::int32_t win_first = (first_row >= tokens) ? past_end : (first_row / grain);
                        const std::int32_t sink_end = std::min(sink_blocks, win_first);
                        const std::int32_t p_base = page_start / grain;
                        const std::int32_t p_end = p_base + per_page;
                        auto check_range = [&](std::int32_t lo, std::int32_t hi) -> bool {
                            if (lo >= hi) return true;
                            if (swa_slot_use_bitmask[s]) {
                                const std::uint32_t off_lo = static_cast<std::uint32_t>(lo - p_base);
                                const std::uint32_t width = static_cast<std::uint32_t>(hi - lo);
                                const std::uint64_t req =
                                    ((width == 64) ? ~std::uint64_t{0} : ((std::uint64_t{1} << width) - 1)) << off_lo;
                                return (swa_disk_only_mask[s][cur] & req) == req;
                            }
                            for (std::int32_t blk = lo; blk < hi; ++blk) {
                                if ((blockMask(cur, g, blk - p_base) & kBitDisk) == 0) return false;
                            }
                            return true;
                        };
                        if (!check_range(std::max(0, p_base), std::min(sink_end, p_end))) return false;
                        if (!check_range(std::max(win_first, p_base), std::min(past_end, p_end))) return false;
                    }
                    cur = n.parent_id;
                }
            }
            return true;
        }

        // Full multi-tier availability (Device + Host/Promise + Disk).
        const bool dev_state_ok = bn.dev_state_blocks >= cfg.num_state_groups;
        const bool ram_state_ok = bc.ram_union_state_blocks >= cfg.num_state_groups;
        const bool disk_state_ok = bc.any_union_state_blocks >= cfg.num_state_groups;
        if (!ram_state_ok && !(cfg.has_disk_tier && disk_state_ok)) return false;

        if (!has_swa) {
            std::vector<std::uint32_t> path;
            for (std::uint32_t cur = b; cur != kInvalidId && path.size() < bnodes.size(); cur = bnodes[cur].parent_id) {
                path.push_back(cur);
            }
            bool dev_p = true;
            bool ram_p = true;
            bool disk_p = true;
            for (auto it = path.rbegin(); it != path.rend(); ++it) {
                const BNode& n = bnodes[*it];
                const std::int32_t exp = expectedClosedBlocks(n.tail_tokens);
                dev_p = dev_p && (exp == 0 || n.dev_closed_blocks >= exp);
                ram_p = dev_p || (ram_p && (exp == 0 || n.ram_closed_blocks >= exp));
                disk_p = ram_p || (disk_p && (exp == 0 || n.disk_closed_blocks >= exp));
            }
            return (dev_state_ok && dev_p) || (ram_state_ok && ram_p) || (cfg.has_disk_tier && disk_state_ok && disk_p);
        }

        // Exact SWA multi-tier availability matching Pass 2.
        const std::int32_t tokens = c.tokens;
        const std::int32_t tail = tokens % page;
        const std::int32_t full = tokens - tail;
        const std::uint32_t full_bnode = (tail == 0) ? b : bn.parent_id;
        std::vector<std::uint32_t> path;
        if (full > 0 && full_bnode != kInvalidId) {
            for (std::uint32_t cur = full_bnode; cur != kInvalidId && path.size() < bnodes.size();
                 cur = bnodes[cur].parent_id) {
                path.push_back(cur);
            }
        }
        std::int32_t split = 0;
        if (full > 0 && !path.empty()) {
            bool dev_p = true;
            for (auto it = path.rbegin(); it != path.rend(); ++it) {
                const BNode& n = bnodes[*it];
                if (n.tail_tokens != 0 || n.boundary_tokens < page) {
                    dev_p = false;
                    continue;
                }
                const std::int32_t page_start = n.boundary_tokens - page;
                const bool disc = (n.parent_id == kInvalidId && page_start > 0);
                const bool dev_here = (closed_blocks_per_page == 0) || (n.dev_closed_blocks >= closed_blocks_per_page);
                dev_p = !disc && dev_p && dev_here;
                if (dev_p) split = n.boundary_tokens;
            }
            for (std::size_t s = 0; s < active_swa_groups.size(); ++s) {
                const std::uint32_t g = active_swa_groups[s];
                const std::int32_t grain = cfg.group_block_granularity[g];
                const std::int32_t per_page = cfg.group_blocks_per_boundary[g];
                const std::int32_t W = cfg.group_sliding_window[g];
                const std::int32_t sink_blocks = cfg.group_sink_blocks[g];
                const std::int32_t past_end = CeilDiv(tokens, grain);
                const std::int32_t first_row = std::max(0, tokens - W + 1);
                const std::int32_t win_first = (first_row >= tokens) ? past_end : (first_row / grain);
                const std::int32_t sink_end = std::min(sink_blocks, win_first);
                std::int32_t first_miss = split / grain;
                for (auto it = path.rbegin(); it != path.rend(); ++it) {
                    const BNode& n = bnodes[*it];
                    if (n.tail_tokens != 0 || n.boundary_tokens < page) continue;
                    const std::int32_t page_start = n.boundary_tokens - page;
                    if (page_start >= split) break;
                    const std::int32_t p_base = page_start / grain;
                    const std::int32_t p_end = p_base + per_page;
                    auto scan_dev = [&](std::int32_t lo, std::int32_t hi) {
                        if (lo >= hi) return;
                        if (swa_slot_use_bitmask[s]) {
                            const std::uint32_t off_lo = static_cast<std::uint32_t>(lo - p_base);
                            const std::uint32_t width = static_cast<std::uint32_t>(hi - lo);
                            const std::uint64_t range =
                                ((width == 64) ? ~std::uint64_t{0} : ((std::uint64_t{1} << width) - 1)) << off_lo;
                            const std::uint64_t miss = range & ~swa_dev_mask[s][*it];
                            if (miss != 0) first_miss = std::min(first_miss, p_base + std::countr_zero(miss));
                        } else {
                            for (std::int32_t blk = lo; blk < hi; ++blk) {
                                if ((blockMask(*it, g, blk - p_base) & kBitDevice) == 0) {
                                    first_miss = std::min(first_miss, blk);
                                    break;
                                }
                            }
                        }
                    };
                    scan_dev(std::max(0, p_base), std::min(sink_end, std::min(p_end, first_miss)));
                    scan_dev(std::max(win_first, p_base), std::min(past_end, std::min(p_end, first_miss)));
                }
                if (first_miss < split / grain) {
                    const std::int64_t at = std::int64_t{first_miss} * grain;
                    split = static_cast<std::int32_t>(at - at % page);
                }
            }
        }
        auto tail_swa_has = [&](std::uint8_t tier_mask) -> bool {
            for (std::size_t s = 0; s < active_swa_groups.size(); ++s) {
                const std::uint32_t g = active_swa_groups[s];
                const std::int32_t grain = cfg.group_block_granularity[g];
                const std::int32_t W = cfg.group_sliding_window[g];
                const std::int32_t first_off = std::max(0, tail - W + 1) / grain;
                const std::int32_t end_off = CeilDiv(tail, grain);
                if (swa_slot_use_bitmask[s] && end_off <= 64) {
                    if (first_off < end_off) {
                        const std::uint32_t width = static_cast<std::uint32_t>(end_off - first_off);
                        const std::uint64_t req =
                            ((width == 64) ? ~std::uint64_t{0} : ((std::uint64_t{1} << width) - 1))
                            << static_cast<unsigned>(first_off);
                        const std::uint64_t have =
                            (tier_mask == kBitDevice)
                                ? swa_dev_mask[s][b]
                                : ((tier_mask & kBitDisk) ? swa_disk_mask[s][b] : swa_ram_mask[s][b]);
                        if ((have & req) != req) return false;
                    }
                } else {
                    for (std::int32_t off = first_off; off < end_off; ++off) {
                        if ((blockMask(b, g, off) & tier_mask) == 0) return false;
                    }
                }
            }
            return true;
        };
        bool device_tail = (split == full);
        if (tail > 0 && device_tail) {
            const std::int32_t exp_tail = expectedClosedBlocks(tail);
            if ((exp_tail > 0 && bn.dev_closed_blocks < exp_tail) || !tail_swa_has(kBitDevice)) {
                device_tail = false;
            }
        }
        if (dev_state_ok && split == full && device_tail) return true;
        auto suffix_covered = [&](bool allow_disk) -> bool {
            if (full > split) {
                if (path.empty()) return false;
                for (auto it = path.rbegin(); it != path.rend(); ++it) {
                    const BNode& n = bnodes[*it];
                    if (n.tail_tokens != 0 || n.boundary_tokens < page) return false;
                    const std::int32_t page_start = n.boundary_tokens - page;
                    if (n.parent_id == kInvalidId && page_start > 0 && page_start >= split) return false;
                    if (page_start < split) continue;
                    const std::int32_t have_closed = allow_disk ? n.disk_closed_blocks : n.ram_closed_blocks;
                    if (closed_blocks_per_page > 0 && have_closed < closed_blocks_per_page) return false;
                    for (std::size_t s = 0; s < active_swa_groups.size(); ++s) {
                        const std::uint32_t g = active_swa_groups[s];
                        const std::int32_t grain = cfg.group_block_granularity[g];
                        const std::int32_t per_page = cfg.group_blocks_per_boundary[g];
                        const std::int32_t W = cfg.group_sliding_window[g];
                        const std::int32_t sink_blocks = cfg.group_sink_blocks[g];
                        const std::int32_t past_end = CeilDiv(tokens, grain);
                        const std::int32_t first_row = std::max(0, tokens - W + 1);
                        const std::int32_t win_first = (first_row >= tokens) ? past_end : (first_row / grain);
                        const std::int32_t sink_end = std::min(sink_blocks, win_first);
                        const std::int32_t p_base = page_start / grain;
                        const std::int32_t p_end = p_base + per_page;
                        const std::uint8_t tier_mask =
                            allow_disk ? (kBitHost | kBitPromise | kBitDisk) : (kBitHost | kBitPromise);
                        auto check_range = [&](std::int32_t lo, std::int32_t hi) -> bool {
                            if (lo >= hi) return true;
                            if (swa_slot_use_bitmask[s]) {
                                const std::uint32_t off_lo = static_cast<std::uint32_t>(lo - p_base);
                                const std::uint32_t width = static_cast<std::uint32_t>(hi - lo);
                                const std::uint64_t req =
                                    ((width == 64) ? ~std::uint64_t{0} : ((std::uint64_t{1} << width) - 1)) << off_lo;
                                const std::uint64_t have = allow_disk ? swa_disk_mask[s][*it] : swa_ram_mask[s][*it];
                                return (have & req) == req;
                            }
                            for (std::int32_t blk = lo; blk < hi; ++blk) {
                                if ((blockMask(*it, g, blk - p_base) & tier_mask) == 0) return false;
                            }
                            return true;
                        };
                        if (!check_range(std::max(0, p_base), std::min(sink_end, p_end))) return false;
                        if (!check_range(std::max(win_first, p_base), std::min(past_end, p_end))) return false;
                    }
                }
            }
            if (tail > 0 && !device_tail) {
                const std::int32_t exp_tail = expectedClosedBlocks(tail);
                const std::int32_t have_closed = allow_disk ? bn.disk_closed_blocks : bn.ram_closed_blocks;
                if (exp_tail > 0 && have_closed < exp_tail) return false;
                const std::uint8_t tier_mask =
                    allow_disk ? (kBitHost | kBitPromise | kBitDisk) : (kBitHost | kBitPromise);
                if (!tail_swa_has(tier_mask)) return false;
            }
            return true;
        };
        if (ram_state_ok && suffix_covered(/*allow_disk=*/false)) return true;
        if (cfg.has_disk_tier && disk_state_ok && suffix_covered(/*allow_disk=*/true)) return true;
        return false;
    }

    void setActiveBNode(std::uint32_t bnode_id, bool active) {
        BNodeCold& nc = bnode_cold[bnode_id];
        if (active) {
            if (nc.mem_active_pos == kNotInActive) {
                nc.mem_active_pos = static_cast<std::uint32_t>(active_mem_bnodes.size());
                active_mem_bnodes.push_back(bnode_id);
            }
        } else if (nc.mem_active_pos != kNotInActive) {
            const std::uint32_t pos = nc.mem_active_pos;
            const std::uint32_t last = active_mem_bnodes.back();
            active_mem_bnodes[pos] = last;
            bnode_cold[last].mem_active_pos = pos;
            active_mem_bnodes.pop_back();
            nc.mem_active_pos = kNotInActive;
        }
    }

    void setActiveCkpt(std::uint32_t cid, bool active) {
        CkptNode& c = ckpts[cid];
        if (active) {
            if (c.mem_active_pos == kNotInActive) {
                c.mem_active_pos = static_cast<std::uint32_t>(active_mem_ckpts.size());
                active_mem_ckpts.push_back(cid);
            }
        } else if (c.mem_active_pos != kNotInActive) {
            const std::uint32_t pos = c.mem_active_pos;
            const std::uint32_t last = active_mem_ckpts.back();
            active_mem_ckpts[pos] = last;
            ckpts[last].mem_active_pos = pos;
            active_mem_ckpts.pop_back();
            c.mem_active_pos = kNotInActive;
        }
    }

    void syncMemActive(std::uint32_t bnode_id) {
        const BNode& n = bnodes[bnode_id];
        const bool active = n.alive && HasMemBlocks(n);
        setActiveBNode(bnode_id, active);
        if (n.ckpt_id != kInvalidId && ckpts[n.ckpt_id].alive) {
            setActiveCkpt(n.ckpt_id, active);
        }
    }

    void attachCkptParent(std::uint32_t cid, std::uint32_t parent_cid) noexcept {
        CkptNode& c = ckpts[cid];
        c.parent_ckpt_id = parent_cid;
        c.prev_sibling_ckpt = kInvalidId;
        c.next_sibling_ckpt = kInvalidId;
        if (parent_cid != kInvalidId && ckpts[parent_cid].alive) {
            const std::uint32_t old_head = ckpts[parent_cid].first_child_ckpt;
            c.next_sibling_ckpt = old_head;
            if (old_head != kInvalidId) {
                ckpts[old_head].prev_sibling_ckpt = cid;
            }
            ckpts[parent_cid].first_child_ckpt = cid;
        }
    }

    void detachCkptParent(std::uint32_t cid) noexcept {
        CkptNode& c = ckpts[cid];
        const std::uint32_t parent_cid = c.parent_ckpt_id;
        if (parent_cid != kInvalidId && parent_cid < ckpts.size()) {
            if (c.prev_sibling_ckpt != kInvalidId) {
                ckpts[c.prev_sibling_ckpt].next_sibling_ckpt = c.next_sibling_ckpt;
            } else if (ckpts[parent_cid].first_child_ckpt == cid) {
                ckpts[parent_cid].first_child_ckpt = c.next_sibling_ckpt;
            }
            if (c.next_sibling_ckpt != kInvalidId) {
                ckpts[c.next_sibling_ckpt].prev_sibling_ckpt = c.prev_sibling_ckpt;
            }
        }
        c.parent_ckpt_id = kInvalidId;
        c.prev_sibling_ckpt = kInvalidId;
        c.next_sibling_ckpt = kInvalidId;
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
            for (std::uint32_t p = bnode_cold[id].child_count > 0 ? new_parent : kInvalidId, steps = 0;
                 p != kInvalidId && steps < 65536; p = bnodes[p].parent_id, ++steps) {
                if (p == id) {
                    creates_cycle = true;
                    break;
                }
            }
            if (!creates_cycle) {
                const std::int32_t sub_ckpts = node.ckpts_in_subtree;
                const std::int32_t sub_broken = bnode_cold[id].disk_only_broken_in_subtree;
                if (old_parent != kInvalidId) {
                    addSubtreeCkpts(old_parent, -sub_ckpts);
                    addSubtreeDiskBroken(old_parent, -sub_broken);
                    detachBNodeParent(id);
                }
                if (new_parent != kInvalidId) {
                    attachBNodeParent(id, new_parent);
                    addSubtreeCkpts(new_parent, sub_ckpts);
                    addSubtreeDiskBroken(new_parent, sub_broken);
                }
                if (sub_ckpts > 0 && cfg.has_disk_tier) {
                    std::vector<std::uint32_t> sub_list;
                    collectSubtreeCkpts(id, /*only_disk_broken=*/false, /*only_disk_ok=*/false, sub_list);
                    for (const std::uint32_t cid : sub_list) {
                        setCkptDiskOnlyOk(cid, evaluateCkptAvailable(cid, /*disk_only=*/true));
                    }
                }
            }
        }
    }

    void applyBoundaryErase(const ContentHash& hash) {
        const auto it = bnode_by_hash.find(hash);
        if (it == bnode_by_hash.end()) return;
        const std::uint32_t id = it->second;
        BNode& n = bnodes[id];
        BNodeCold& nc = bnode_cold[id];
        if (!n.alive || nc.child_count > 0 || n.ckpt_id != kInvalidId || n.ckpts_in_subtree > 0 ||
            n.dev_kv_blocks > 0 || n.dev_state_blocks > 0 || n.host_kv_blocks > 0 || n.host_state_blocks > 0 ||
            nc.disk_kv_blocks > 0 || nc.disk_state_blocks > 0 || n.promise_kv_blocks > 0 ||
            n.promise_state_blocks > 0) {
            return;
        }
        detachBNodeParent(id);
        setActiveBNode(id, false);
        n.alive = 0;
        bnode_by_hash.erase(it);
        free_bnodes.push_back(id);
    }

    void compactIfNeeded() {
        if (bnodes.size() > 1024 && free_bnodes.size() * 2 > bnodes.size()) {
            std::vector<std::uint32_t> remap(bnodes.size(), kInvalidId);
            std::vector<BNode> new_bnodes;
            std::vector<BNodeKvUnits> new_kv_units;
            std::vector<BNodeCold> new_cold;
            std::vector<BNodeKvCost> new_kv_costs;
            new_bnodes.reserve(bnode_by_hash.size() + 1);
            new_kv_units.reserve(bnode_by_hash.size() + 1);
            new_cold.reserve(bnode_by_hash.size() + 1);
            new_bnodes.emplace_back();    // sentinel 0
            new_kv_units.emplace_back();  // sentinel 0
            new_cold.emplace_back();      // sentinel 0
            if (cfg.has_disk_tier) {
                new_kv_costs.reserve(bnode_by_hash.size() + 1);
                new_kv_costs.emplace_back();
            }
            for (std::uint32_t old_id = 1; old_id < bnodes.size(); ++old_id) {
                if (!bnodes[old_id].alive) continue;
                const auto new_id = static_cast<std::uint32_t>(new_bnodes.size());
                remap[old_id] = new_id;
                new_bnodes.push_back(bnodes[old_id]);
                new_kv_units.push_back(bnode_kv_units[old_id]);
                new_cold.push_back(std::move(bnode_cold[old_id]));
                new_cold[new_id].first_child_bnode = kInvalidId;
                new_cold[new_id].prev_sibling_bnode = kInvalidId;
                new_cold[new_id].next_sibling_bnode = kInvalidId;
                new_cold[new_id].child_count = 0;
                new_cold[new_id].mem_active_pos = kNotInActive;
                if (cfg.has_disk_tier) {
                    new_kv_costs.push_back(bnode_kv_costs[old_id]);
                }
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
            if (!swa_dev_mask.empty()) {
                for (std::size_t s = 0; s < swa_dev_mask.size(); ++s) {
                    std::vector<std::uint64_t> nd(new_bnodes.size(), 0u);
                    std::vector<std::uint64_t> nr(new_bnodes.size(), 0u);
                    std::vector<std::uint64_t> nk(new_bnodes.size(), 0u);
                    std::vector<std::uint64_t> ndo(new_bnodes.size(), 0u);
                    for (std::uint32_t old_id = 1; old_id < bnodes.size(); ++old_id) {
                        const std::uint32_t new_id = remap[old_id];
                        if (new_id == kInvalidId) continue;
                        nd[new_id] = swa_dev_mask[s][old_id];
                        nr[new_id] = swa_ram_mask[s][old_id];
                        nk[new_id] = swa_disk_mask[s][old_id];
                        ndo[new_id] = swa_disk_only_mask[s][old_id];
                    }
                    swa_dev_mask[s].swap(nd);
                    swa_ram_mask[s].swap(nr);
                    swa_disk_mask[s].swap(nk);
                    swa_disk_only_mask[s].swap(ndo);
                }
            }
            bnodes.swap(new_bnodes);
            bnode_kv_units.swap(new_kv_units);
            bnode_cold.swap(new_cold);
            if (cfg.has_disk_tier) bnode_kv_costs.swap(new_kv_costs);
            free_bnodes.clear();
            active_mem_bnodes.clear();
            for (std::uint32_t id = 1; id < bnodes.size(); ++id) {
                const std::uint32_t p = bnodes[id].parent_id;
                bnodes[id].parent_id = kInvalidId;
                if (p != kInvalidId) {
                    attachBNodeParent(id, p);
                }
                if (bnodes[id].alive && HasMemBlocks(bnodes[id])) {
                    setActiveBNode(id, true);
                }
            }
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
                new_ckpts[new_cid].first_child_ckpt = kInvalidId;
                new_ckpts[new_cid].prev_sibling_ckpt = kInvalidId;
                new_ckpts[new_cid].next_sibling_ckpt = kInvalidId;
                new_ckpts[new_cid].mem_active_pos = kNotInActive;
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
            active_mem_ckpts.clear();
            for (std::uint32_t cid = 1; cid < ckpts.size(); ++cid) {
                const std::uint32_t p = ckpts[cid].parent_ckpt_id;
                ckpts[cid].parent_ckpt_id = kInvalidId;
                attachCkptParent(cid, p);
                const std::uint32_t b = ckpts[cid].bnode_id;
                if (b != kInvalidId && b < bnodes.size() && bnodes[b].alive && HasMemBlocks(bnodes[b])) {
                    setActiveCkpt(cid, true);
                }
            }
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
        BNodeCold& nc = bnode_cold[bnode_id];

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
        const std::int32_t swa_slot = group_to_swa_slot[g];
        if (swa_slot >= 0 && swa_slot_use_bitmask[static_cast<std::size_t>(swa_slot)] && key.page_offset >= 0 &&
            key.page_offset < 64) {
            const auto s = static_cast<std::size_t>(swa_slot);
            const std::uint64_t bit_mask = std::uint64_t{1} << static_cast<unsigned>(key.page_offset);
            if (new_dev)
                swa_dev_mask[s][bnode_id] |= bit_mask;
            else
                swa_dev_mask[s][bnode_id] &= ~bit_mask;
            if (new_ram)
                swa_ram_mask[s][bnode_id] |= bit_mask;
            else
                swa_ram_mask[s][bnode_id] &= ~bit_mask;
            if (new_any_lower)
                swa_disk_mask[s][bnode_id] |= bit_mask;
            else
                swa_disk_mask[s][bnode_id] &= ~bit_mask;
            if (new_disk)
                swa_disk_only_mask[s][bnode_id] |= bit_mask;
            else
                swa_disk_only_mask[s][bnode_id] &= ~bit_mask;
        }
        const int old_ram_union = (old_dev || old_ram) ? 1 : 0;
        const int new_ram_union = (new_dev || new_ram) ? 1 : 0;
        const int old_dev_host_union = (old_dev || old_host) ? 1 : 0;
        const int new_dev_host_union = (new_dev || new_host) ? 1 : 0;
        const int old_any_union = (old_dev || old_any_lower) ? 1 : 0;
        const int new_any_union = (new_dev || new_any_lower) ? 1 : 0;
        const int old_dev_hb = (old_dev && old_ram) ? 1 : 0;
        const int new_dev_hb = (new_dev && new_ram) ? 1 : 0;
        const int old_dev_db = (old_dev && old_any_lower) ? 1 : 0;
        const int new_dev_db = (new_dev && new_any_lower) ? 1 : 0;
        const int old_clean = (old_host && old_disk) ? 1 : 0;
        const int new_clean = (new_host && new_disk) ? 1 : 0;
        const int old_host_dirty = (old_host && !old_disk) ? 1 : 0;
        const int new_host_dirty = (new_host && !new_disk) ? 1 : 0;
        const int old_mem_only = ((old_dev || old_ram) && !old_disk) ? 1 : 0;
        const int new_mem_only = ((new_dev || new_ram) && !new_disk) ? 1 : 0;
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
        const int d_dev_host_union = new_dev_host_union - old_dev_host_union;
        const int d_any_union = new_any_union - old_any_union;
        const int d_dev_hb = new_dev_hb - old_dev_hb;
        const int d_dev_db = new_dev_db - old_dev_db;
        const int d_clean = new_clean - old_clean;
        const int d_host_dirty = new_host_dirty - old_host_dirty;
        const int d_mem_only = new_mem_only - old_mem_only;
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
            n.dev_state_blocks = static_cast<std::int16_t>(n.dev_state_blocks + d_dev);
            n.host_state_blocks = static_cast<std::int16_t>(n.host_state_blocks + d_host);
            nc.disk_state_blocks = static_cast<std::int16_t>(nc.disk_state_blocks + d_disk);
            n.promise_state_blocks = static_cast<std::int16_t>(n.promise_state_blocks + d_prom);
            nc.host_or_promise_state_blocks = static_cast<std::int16_t>(nc.host_or_promise_state_blocks + d_ram);
            nc.any_lower_state_blocks = static_cast<std::int16_t>(nc.any_lower_state_blocks + d_any_lower);
            nc.dev_host_state_blocks = static_cast<std::int16_t>(nc.dev_host_state_blocks + d_dev_host_union);
            nc.ram_union_state_blocks = static_cast<std::int16_t>(nc.ram_union_state_blocks + d_ram_union);
            nc.any_union_state_blocks = static_cast<std::int16_t>(nc.any_union_state_blocks + d_any_union);
            nc.dev_state_backed_host = static_cast<std::int16_t>(nc.dev_state_backed_host + d_dev_hb);
            nc.dev_state_backed_disk = static_cast<std::int16_t>(nc.dev_state_backed_disk + d_dev_db);
            nc.host_state_backed_disk = static_cast<std::int16_t>(nc.host_state_backed_disk + d_clean);
            nc.host_state_dirty_blocks = static_cast<std::int16_t>(nc.host_state_dirty_blocks + d_host_dirty);
            nc.dev_state_demoted = static_cast<std::int16_t>(nc.dev_state_demoted + d_dev_dem);
            nc.host_state_demoted = static_cast<std::int16_t>(nc.host_state_demoted + d_host_dem);
            nc.dev_state_units += static_cast<std::int64_t>(d_dev) * dev_w;
            nc.host_state_units += static_cast<std::int64_t>(d_host) * host_w;
            if (disk_c > 0.0) {
                nc.disk_only_state_cost += static_cast<double>(d_disk_only) * disk_c;
                nc.host_state_disk_cost += static_cast<double>(d_host) * disk_c;
                if (nc.disk_only_state_cost < 1e-12) nc.disk_only_state_cost = 0.0;
                if (nc.host_state_disk_cost < 1e-12) nc.host_state_disk_cost = 0.0;
            }
        } else {
            n.dev_kv_blocks = static_cast<std::int16_t>(n.dev_kv_blocks + d_dev);
            n.host_kv_blocks = static_cast<std::int16_t>(n.host_kv_blocks + d_host);
            nc.disk_kv_blocks = static_cast<std::int16_t>(nc.disk_kv_blocks + d_disk);
            n.promise_kv_blocks = static_cast<std::int16_t>(n.promise_kv_blocks + d_prom);
            if (is_closed) {
                n.dev_closed_blocks = static_cast<std::int16_t>(n.dev_closed_blocks + d_dev);
                n.host_closed_blocks = static_cast<std::int16_t>(n.host_closed_blocks + d_host);
                n.ram_closed_blocks = static_cast<std::int16_t>(n.ram_closed_blocks + d_ram);
                n.disk_closed_blocks = static_cast<std::int16_t>(n.disk_closed_blocks + d_any_lower);
                n.disk_only_closed_blocks = static_cast<std::int16_t>(n.disk_only_closed_blocks + d_disk);
            }
            n.mem_only_kv_blocks = static_cast<std::int16_t>(n.mem_only_kv_blocks + d_mem_only);
            n.dev_kv_backed_host = static_cast<std::int16_t>(n.dev_kv_backed_host + d_dev_hb);
            n.dev_kv_backed_disk = static_cast<std::int16_t>(n.dev_kv_backed_disk + d_dev_db);
            n.host_kv_backed_disk = static_cast<std::int16_t>(n.host_kv_backed_disk + d_clean);
            n.host_kv_dirty_blocks = static_cast<std::int16_t>(n.host_kv_dirty_blocks + d_host_dirty);
            n.dev_kv_demoted = static_cast<std::int16_t>(n.dev_kv_demoted + d_dev_dem);
            n.host_kv_demoted = static_cast<std::int16_t>(n.host_kv_demoted + d_host_dem);
            bnode_kv_units[bnode_id].dev_kv_units += static_cast<std::int64_t>(d_dev) * dev_w;
            bnode_kv_units[bnode_id].host_kv_units += static_cast<std::int64_t>(d_host) * host_w;
            if (disk_c > 0.0) {
                auto& kc = bnode_kv_costs[bnode_id];
                kc.disk_only_kv_cost += static_cast<double>(d_disk_only) * disk_c;
                kc.host_kv_disk_cost += static_cast<double>(d_host) * disk_c;
                if (kc.disk_only_kv_cost < 1e-12) kc.disk_only_kv_cost = 0.0;
                if (kc.host_kv_disk_cost < 1e-12) kc.host_kv_disk_cost = 0.0;
            }
        }

        syncMemActive(bnode_id);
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
        c.last_touch_seq = ev.touch_seq;
        c.alive = true;
        std::uint32_t parent_id = kInvalidId;
        if (!ev.parent.empty()) {
            if (auto pit = ckpt_by_hash.find(ev.parent); pit != ckpt_by_hash.end()) {
                parent_id = pit->second;
            }
        }
        attachCkptParent(cid, parent_id);
        ckpt_by_hash.emplace(ev.hash, cid);

        BNode& bn = bnodes[bnode_id];
        bn.ckpt_id = cid;
        if (bn.boundary_tokens == 0 && ev.tokens > 0) {
            bn.boundary_tokens = ev.tokens;
            bn.tail_tokens = ev.tokens % cfg.prefix_granularity;
        }
        addSubtreeCkpts(bnode_id, 1);
        c.disk_only_ok = evaluateCkptAvailable(cid, /*disk_only=*/true);
        if (!c.disk_only_ok) {
            ++disk_only_broken_count;
            addSubtreeDiskBroken(bnode_id, 1);
        }
        syncMemActive(bnode_id);
    }

    void applyCheckpointReparent(const ContentHash& hash, const ContentHash& new_parent) {
        auto it = ckpt_by_hash.find(hash);
        if (it == ckpt_by_hash.end()) return;
        const std::uint32_t cid = it->second;
        std::uint32_t parent_id = kInvalidId;
        if (!new_parent.empty()) {
            if (auto pit = ckpt_by_hash.find(new_parent); pit != ckpt_by_hash.end()) {
                parent_id = pit->second;
            }
        }
        if (ckpts[cid].parent_ckpt_id != parent_id && parent_id != cid) {
            detachCkptParent(cid);
            attachCkptParent(cid, parent_id);
        }
    }

    void applyCheckpointRemove(const ContentHash& hash) {
        auto it = ckpt_by_hash.find(hash);
        if (it == ckpt_by_hash.end()) return;
        const std::uint32_t cid = it->second;
        CkptNode& c = ckpts[cid];
        const std::uint32_t bnode_id = c.bnode_id;
        const std::uint32_t parent_cid = c.parent_ckpt_id;
        // Reattach direct children in O(deg(cid)) via the intrusive child list.
        detachCkptParent(cid);
        while (c.first_child_ckpt != kInvalidId) {
            const std::uint32_t child = c.first_child_ckpt;
            detachCkptParent(child);
            if (child != parent_cid) {
                attachCkptParent(child, parent_cid);
            }
        }
        setActiveCkpt(cid, false);
        if (!c.disk_only_ok) {
            if (disk_only_broken_count > 0) --disk_only_broken_count;
            if (bnode_id != kInvalidId) addSubtreeDiskBroken(bnode_id, -1);
        }
        if (bnode_id != kInvalidId && bnodes[bnode_id].ckpt_id == cid) {
            BNode& bn = bnodes[bnode_id];
            bn.ckpt_id = kInvalidId;
            addSubtreeCkpts(bnode_id, -1);
        }
        c.alive = false;
        c.disk_only_ok = false;
        ckpt_by_hash.erase(it);
        free_ckpts.push_back(cid);
    }

    void applyCheckpointStamp(const GdsMutationEvent& ev) {
        auto it = ckpt_by_hash.find(ev.hash);
        if (it == ckpt_by_hash.end()) return;
        CkptNode& c = ckpts[it->second];
        c.stamp = ev.value1;
        c.host_stamp = ev.value2;
        c.last_touch_seq = std::max(c.last_touch_seq, ev.touch_seq);
        c.fresh = ev.flag;
    }

    void applyClear() {
        bnodes.clear();
        bnodes.emplace_back();
        bnode_kv_units.clear();
        bnode_kv_units.emplace_back();
        bnode_cold.clear();
        bnode_cold.emplace_back();
        bnode_kv_costs.clear();
        if (cfg.has_disk_tier) bnode_kv_costs.emplace_back();
        free_bnodes.clear();
        bnode_by_hash.clear();
        ckpts.clear();
        ckpts.emplace_back();
        free_ckpts.clear();
        ckpt_by_hash.clear();
        active_mem_bnodes.clear();
        active_mem_ckpts.clear();
        for (std::size_t s = 0; s < swa_dev_mask.size(); ++s) {
            swa_dev_mask[s].assign(1, 0u);
            swa_ram_mask[s].assign(1, 0u);
            swa_disk_mask[s].assign(1, 0u);
            swa_disk_only_mask[s].assign(1, 0u);
        }
        block_flags.clear();
        device_indexed_blocks = 0;
        host_indexed_blocks = 0;
        device_watermark = 0.0;
        host_watermark = 0.0;
        disk_route_losses = 0;
        disk_only_broken_count = 0;
    }
};

GdsRankWorker::GdsRankWorker(GdsRankConfig config)
    : config_{std::move(config)}, mirror_{std::make_unique<MirrorState>(config_)} {
    empty_snapshot_ = std::make_shared<GdsRankSnapshot>();
    latest_snapshot_ = empty_snapshot_;
    snapshot_ring_.push_back(empty_snapshot_);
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
        if (submitted_epoch_ == 0 && !pending_events_.empty()) {
            FlushAsync();
        }
        // Pin to the deterministic epoch submitted at the end of the previous round.
        round_target_epoch_ = submitted_epoch_;
        std::lock_guard<std::mutex> lock(mutex_);
        pinned_epoch_ = submitted_epoch_;
    }
}

void GdsRankWorker::EndRound(bool flush_on_end) noexcept {
    if (round_depth_ == 0) return;
    if (--round_depth_ == 0) {
        round_target_epoch_.reset();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            pinned_epoch_.reset();
        }
        if (flush_on_end) {
            FlushAsync();
        }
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
        std::lock_guard<std::mutex> lock(mutex_);
        pinned_epoch_ = target;
    }
    return SnapshotAt(target);
}

std::shared_ptr<const GdsRankSnapshot> GdsRankWorker::CurrentSnapshot() {
    if (round_target_epoch_.has_value()) {
        return SnapshotAt(*round_target_epoch_);
    }
    return SyncAndSnapshot();
}

std::shared_ptr<const GdsRankSnapshot> GdsRankWorker::LatestSnapshot() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return latest_snapshot_;
}

std::shared_ptr<const GdsRankSnapshot> GdsRankWorker::SnapshotAt(std::uint64_t target_epoch) {
    if (target_epoch == 0) {
        return empty_snapshot_;
    }
    std::unique_lock<std::mutex> lock(mutex_);
    if (completed_epoch_ < target_epoch && !stop_) {
        waiting_epoch_ = target_epoch;
        ready_cv_.wait(lock, [&] { return completed_epoch_ >= target_epoch || stop_; });
        waiting_epoch_.reset();
    }
    // Search ring buffer for exact target_epoch (guarantees TP8 determinism even if newer
    // batches have since completed).
    for (auto it = snapshot_ring_.rbegin(); it != snapshot_ring_.rend(); ++it) {
        if ((*it)->epoch == target_epoch) {
            return *it;
        }
    }
    if (stop_) {
        return latest_snapshot_;
    }
    _assert(false, "GdsRankWorker::SnapshotAt: exact target_epoch missing from snapshot_ring_");
    return latest_snapshot_;
}

std::shared_ptr<const GdsRankSnapshot> GdsRankWorker::SnapshotFullTreeForTest() {
    const std::uint64_t target = FlushAsync();
    (void)SnapshotAt(target);
    std::lock_guard<std::mutex> lock(mutex_);
    _assert(queue_.empty() && completed_epoch_ == target,
            "SnapshotFullTreeForTest requires quiescent worker at target epoch");
    return buildSnapshot(target, /*force_full_tree=*/true);
}

void GdsRankWorker::workerLoop() {
    for (;;) {
        PendingBatch batch;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            worker_cv_.wait(lock, [&] { return stop_ || !queue_.empty(); });
            if (stop_ && queue_.empty()) return;
            // Process exactly one submitted logical epoch per iteration so every FlushAsync()
            // epoch produces an exact snapshot in snapshot_ring_ with zero coalescing dependence.
            batch = std::move(queue_.front());
            queue_.pop_front();
        }
        applyBatch(batch);
        auto snap = buildSnapshot(batch.epoch, /*force_full_tree=*/false);
        // Usually the last reference to a whole snapshot: free it after unlocking and waking the
        // scheduler thread, not while that thread waits for the mutex.
        std::vector<std::shared_ptr<const GdsRankSnapshot>> retired;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            completed_epoch_ = batch.epoch;
            latest_snapshot_ = snap;
            snapshot_ring_.push_back(std::move(snap));
            while (snapshot_ring_.size() > kRingSize) {
                const std::uint64_t front_epoch = snapshot_ring_.front()->epoch;
                if (pinned_epoch_.has_value() && front_epoch >= *pinned_epoch_) break;
                if (waiting_epoch_.has_value() && front_epoch >= *waiting_epoch_) break;
                retired.push_back(std::move(snapshot_ring_.front()));
                snapshot_ring_.pop_front();
            }
        }
        ready_cv_.notify_all();
    }
}

void GdsRankWorker::applyBatch(const PendingBatch& batch) {
    MirrorState& m = *mirror_;
    std::vector<std::uint32_t> affected_ckpts;
    std::vector<std::uint8_t> was_avail;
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
                if (ev.tier == CacheTier::kDisk && m.cfg.has_disk_tier && ev.key.group_id < m.cfg.num_groups) {
                    const auto bit = m.bnode_by_hash.find(ev.key.content_hash);
                    if (bit != m.bnode_by_hash.end()) {
                        const std::uint32_t bnode_id = bit->second;
                        const std::uint32_t g = ev.key.group_id;
                        if (m.cfg.group_is_state[g]) {
                            const std::uint32_t cid = m.bnodes[bnode_id].ckpt_id;
                            if (cid != kInvalidId && m.ckpts[cid].alive && !m.ckpts[cid].disk_only_ok &&
                                m.bnode_cold[bnode_id].disk_state_blocks >= m.cfg.num_state_groups) {
                                m.setCkptDiskOnlyOk(cid, m.evaluateCkptAvailable(cid, /*disk_only=*/true));
                            }
                        } else if ((m.cfg.group_is_prefix_closed[g] || m.group_to_swa_slot[g] >= 0) &&
                                   m.bnode_cold[bnode_id].disk_only_broken_in_subtree > 0) {
                            const BNode& bn = m.bnodes[bnode_id];
                            const bool closed_ready =
                                !m.cfg.group_is_prefix_closed[g] ||
                                bn.disk_only_closed_blocks >= m.expectedClosedBlocks(bn.tail_tokens);
                            if (closed_ready) {
                                m.collectSubtreeCkpts(bnode_id, /*only_disk_broken=*/true, /*only_disk_ok=*/false,
                                                      affected_ckpts);
                                for (const std::uint32_t cid : affected_ckpts) {
                                    const std::uint32_t cb = m.ckpts[cid].bnode_id;
                                    if (cb != kInvalidId &&
                                        m.bnode_cold[cb].disk_state_blocks >= m.cfg.num_state_groups) {
                                        m.setCkptDiskOnlyOk(cid, m.evaluateCkptAvailable(cid, /*disk_only=*/true));
                                    }
                                }
                            }
                        }
                    }
                }
                break;
            }
            case GdsMutationKind::kEntryErase: {
                if (ev.tier == CacheTier::kDevice) {
                    m.updateBlockMask(ev.key, 0, kBitDevice | kBitDevDemoted);
                } else if (ev.tier == CacheTier::kHost) {
                    m.updateBlockMask(ev.key, 0, kBitHost | kBitHostDemoted);
                } else {
                    const bool check_disk = m.cfg.has_disk_tier && ev.key.group_id < m.cfg.num_groups;
                    std::uint32_t bnode_id = kInvalidId;
                    std::uint8_t old_mask = 0;
                    if (check_disk) {
                        if (auto bit = m.bnode_by_hash.find(ev.key.content_hash); bit != m.bnode_by_hash.end()) {
                            bnode_id = bit->second;
                            old_mask = m.blockMask(bnode_id, ev.key.group_id, ev.key.page_offset);
                        }
                    }
                    const std::uint32_t g = ev.key.group_id;
                    const bool impacts_routes =
                        check_disk && bnode_id != kInvalidId && (old_mask & kBitDisk) != 0 &&
                        m.bnodes[bnode_id].ckpts_in_subtree > 0 &&
                        (m.cfg.group_is_state[g] || m.cfg.group_is_prefix_closed[g] || m.group_to_swa_slot[g] >= 0);
                    if (!impacts_routes) {
                        m.updateBlockMask(ev.key, 0, kBitDisk);
                        break;
                    }
                    const bool has_mem_copy = (old_mask & (kBitDevice | kBitHost | kBitPromise)) != 0;
                    affected_ckpts.clear();
                    if (m.cfg.group_is_state[g]) {
                        const std::uint32_t cid = m.bnodes[bnode_id].ckpt_id;
                        if (cid != kInvalidId && m.ckpts[cid].alive) {
                            affected_ckpts.push_back(cid);
                        }
                    } else if (!has_mem_copy) {
                        m.collectSubtreeCkpts(bnode_id, /*only_disk_broken=*/false, /*only_disk_ok=*/false,
                                              affected_ckpts);
                    } else {
                        m.collectSubtreeCkpts(bnode_id, /*only_disk_broken=*/false, /*only_disk_ok=*/true,
                                              affected_ckpts);
                    }
                    if (!has_mem_copy) {
                        was_avail.resize(affected_ckpts.size());
                        for (std::size_t i = 0; i < affected_ckpts.size(); ++i) {
                            was_avail[i] = m.evaluateCkptAvailable(affected_ckpts[i], /*disk_only=*/false) ? 1 : 0;
                        }
                    }
                    m.updateBlockMask(ev.key, 0, kBitDisk);
                    for (std::size_t i = 0; i < affected_ckpts.size(); ++i) {
                        const std::uint32_t cid = affected_ckpts[i];
                        if (!has_mem_copy && was_avail[i] != 0 && !m.evaluateCkptAvailable(cid, /*disk_only=*/false)) {
                            ++m.disk_route_losses;
                        }
                        if (m.ckpts[cid].disk_only_ok) {
                            m.setCkptDiskOnlyOk(cid, m.evaluateCkptAvailable(cid, /*disk_only=*/true));
                        }
                    }
                }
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

std::shared_ptr<const GdsRankSnapshot> GdsRankWorker::buildSnapshot(std::uint64_t epoch, bool force_full_tree) const {
    const MirrorState& m = *mirror_;
    const GdsRankConfig& cfg = m.cfg;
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

    auto& sc = m.scratch;
    sc.Prepare(nb, nc, num_swa, cfg.has_disk_tier);
    const std::uint32_t cur_gen = sc.gen;

    // Pass 1: Memoized top-down route availability & Disk read cost along BoundaryTree,
    // packed into cache-friendly NodeScratch/DiskPrefixScratch/SwaNodeScratch structs.
    using SwaNodeScratch = MirrorState::SwaNodeScratch;
    auto& ns = sc.nodes;
    auto& dp = sc.disk_prefix;
    auto& swa_sc = sc.swa;
    auto& chain = sc.chain;

    auto visit_bnode_chain = [&](std::uint32_t start_id) {
        if (!m.bnodes[start_id].alive || ns[start_id].vis_gen == cur_gen) return;
        chain.clear();
        std::uint32_t cur = start_id;
        while (cur != kInvalidId && ns[cur].vis_gen != cur_gen) {
            ns[cur].vis_gen = cur_gen;
            chain.push_back(cur);
            cur = m.bnodes[cur].parent_id;
        }
        for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
            const std::uint32_t b = *it;
            sc.visited_bnodes.push_back(b);
            const BNode& n = m.bnodes[b];
            auto& nb_sc = ns[b];
            const std::uint32_t p = n.parent_id;
            const std::int32_t exp_closed = m.expectedClosedBlocks(n.tail_tokens);
            const bool parent_dev = (p == kInvalidId) ? true : (ns[p].dev_prefix_ok != 0);
            const bool parent_host_ready = (p == kInvalidId) ? true : (ns[p].host_ready_prefix_ok != 0);
            const bool parent_ram = (p == kInvalidId) ? true : (ns[p].ram_prefix_ok != 0);
            const bool parent_disk = (p == kInvalidId) ? true : (ns[p].disk_prefix_ok != 0);

            const bool dev_here = (exp_closed == 0) || (n.dev_closed_blocks >= exp_closed);
            const bool host_ready_here = (exp_closed == 0) || (n.host_closed_blocks >= exp_closed);
            const bool ram_here = (exp_closed == 0) || (n.ram_closed_blocks >= exp_closed);
            const bool disk_here = (exp_closed == 0) || (n.disk_closed_blocks >= exp_closed);

            nb_sc.dev_prefix_ok = (parent_dev && dev_here) ? 1 : 0;
            nb_sc.has_dev_in_ancestors =
                (n.dev_kv_blocks > 0 || (p != kInvalidId && ns[p].has_dev_in_ancestors != 0)) ? 1 : 0;
            nb_sc.host_ready_prefix_ok = (nb_sc.dev_prefix_ok || (parent_host_ready && host_ready_here)) ? 1 : 0;
            nb_sc.ram_prefix_ok = (nb_sc.dev_prefix_ok || (parent_ram && ram_here)) ? 1 : 0;
            nb_sc.disk_prefix_ok = (nb_sc.ram_prefix_ok || (parent_disk && disk_here)) ? 1 : 0;

            // Fused Pass 2b initialization while `nb_sc` and `n` are hot in L1 cache.
            const std::uint8_t live_dev =
                (n.ckpts_in_subtree > 0 && (n.dev_kv_blocks + n.dev_state_blocks) > 0) ? 1 : 0;
            nb_sc.is_live_dev_node = live_dev;
            nb_sc.in_init_forest = 0;
            nb_sc.anc_mem_only_kv = 0;
            nb_sc.unblocked_dev_anc = 0;
            nb_sc.has_host_kv_anc = 0;
            nb_sc.init_live_dev_desc = 0;
            nb_sc.live_dev_nodes_in_subtree = live_dev;
            nb_sc.avail_ckpts_in_subtree = 0;
            nb_sc.non_dev_ready_ckpts_in_subtree = 0;
            nb_sc.mem_ckpts_in_subtree = 0;
            nb_sc.eval_disk_only_broken_in_subtree = 0;
            nb_sc.host_state_users = 0;
            nb_sc.host_kv_users = 0;
            nb_sc.host_kv_single_owner = 0;
            nb_sc.remaining_children = 0;
            nb_sc.host_kv_diff_users = 0;
            nb_sc.host_kv_diff_owner = 0;
            if (p != kInvalidId) {
                ++ns[p].remaining_children;
            }

            if (!has_swa) {
                if (cfg.has_disk_tier) {
                    auto& dp_b = dp[b];
                    const BNodeKvCost& kc = m.bnode_kv_costs[b];
                    if (nb_sc.ram_prefix_ok) {
                        dp_b.disk_cost = 0.0;
                    } else if (nb_sc.disk_prefix_ok) {
                        dp_b.disk_cost = ((p == kInvalidId) ? 0.0 : dp[p].disk_cost) + kc.disk_only_kv_cost;
                    } else {
                        dp_b.disk_cost = std::numeric_limits<double>::infinity();
                    }
                    dp_b.host_disk_cost =
                        nb_sc.dev_prefix_ok ? 0.0
                                            : (((p == kInvalidId) ? 0.0 : dp[p].host_disk_cost) + kc.host_kv_disk_cost);
                    dp_b.dirty_blocks = nb_sc.dev_prefix_ok
                                            ? 0
                                            : (((p == kInvalidId) ? 0 : dp[p].dirty_blocks) + n.host_kv_dirty_blocks);
                }
            } else {
                if (cfg.has_disk_tier) {
                    auto& dp_b = dp[b];
                    const BNodeKvCost& kc = m.bnode_kv_costs[b];
                    const bool full_page = (n.tail_tokens == 0);
                    dp_b.host_disk_cost =
                        (p == kInvalidId ? 0.0 : dp[p].host_disk_cost) + (full_page ? kc.host_kv_disk_cost : 0.0);
                    dp_b.disk_cost =
                        (p == kInvalidId ? 0.0 : dp[p].disk_cost) + (full_page ? kc.disk_only_kv_cost : 0.0);
                    dp_b.dirty_blocks =
                        (p == kInvalidId ? 0 : dp[p].dirty_blocks) + (full_page ? n.host_kv_dirty_blocks : 0);
                }
                if (n.tail_tokens == 0 && n.boundary_tokens >= page) {
                    const std::int32_t page_start = n.boundary_tokens - page;
                    const bool disconnected_root = (p == kInvalidId && page_start > 0);
                    nb_sc.closed_dev_split =
                        (!disconnected_root && nb_sc.dev_prefix_ok)
                            ? n.boundary_tokens
                            : ((p == kInvalidId || disconnected_root) ? 0 : ns[p].closed_dev_split);
                    nb_sc.closed_dev_split_node =
                        (!disconnected_root && nb_sc.dev_prefix_ok)
                            ? b
                            : ((p == kInvalidId || disconnected_root) ? kInvalidId : ns[p].closed_dev_split_node);
                    nb_sc.closed_last_missing_ram =
                        disconnected_root
                            ? page_start
                            : (ram_here ? (p == kInvalidId ? -1 : ns[p].closed_last_missing_ram) : page_start);
                    nb_sc.closed_last_missing_disk =
                        disconnected_root
                            ? page_start
                            : (disk_here ? (p == kInvalidId ? -1 : ns[p].closed_last_missing_disk) : page_start);

                    for (std::size_t s = 0; s < num_swa; ++s) {
                        const std::uint32_t g = m.active_swa_groups[s];
                        const std::int32_t grain = cfg.group_block_granularity[g];
                        const std::int32_t per_page = cfg.group_blocks_per_boundary[g];
                        const std::int32_t sink_blocks = cfg.group_sink_blocks[g];
                        const std::int32_t base_block = page_start / grain;

                        SwaNodeScratch st;
                        if (p == kInvalidId) {
                            st.last_missing_dev = -1;
                            st.last_missing_ram = -1;
                            st.last_missing_disk = -1;
                            st.sink_first_missing_dev = sink_blocks;
                            st.sink_last_missing_ram = -1;
                            st.sink_last_missing_disk = -1;
                        } else {
                            st = swa_sc[s][p];
                        }

                        if (disconnected_root) {
                            st.last_missing_dev = base_block - 1;
                            st.last_missing_ram = base_block - 1;
                            st.last_missing_disk = base_block - 1;
                            if (sink_blocks > 0) {
                                st.sink_first_missing_dev = 0;
                                st.sink_last_missing_ram = std::min(sink_blocks, base_block) - 1;
                                st.sink_last_missing_disk = std::min(sink_blocks, base_block) - 1;
                            }
                        }

                        if (m.swa_slot_use_bitmask[s]) {
                            const std::uint64_t full_mask =
                                (per_page == 64) ? ~std::uint64_t{0} : ((std::uint64_t{1} << per_page) - 1);
                            const std::uint64_t miss_dev = full_mask & ~m.swa_dev_mask[s][b];
                            const std::uint64_t miss_ram = full_mask & ~m.swa_ram_mask[s][b];
                            const std::uint64_t miss_disk = full_mask & ~m.swa_disk_mask[s][b];
                            if (miss_dev != 0) {
                                st.last_missing_dev = base_block + (63 - std::countl_zero(miss_dev));
                                if (base_block < sink_blocks) {
                                    const std::int32_t first_blk = base_block + std::countr_zero(miss_dev);
                                    if (first_blk < sink_blocks) {
                                        st.sink_first_missing_dev = std::min(st.sink_first_missing_dev, first_blk);
                                    }
                                }
                            }
                            if (miss_ram != 0) {
                                st.last_missing_ram = base_block + (63 - std::countl_zero(miss_ram));
                                if (base_block < sink_blocks) {
                                    const std::int32_t cap = std::min(per_page, sink_blocks - base_block);
                                    const std::uint64_t s_mask =
                                        (cap == 64) ? ~std::uint64_t{0} : ((std::uint64_t{1} << cap) - 1);
                                    const std::uint64_t m_sink = miss_ram & s_mask;
                                    if (m_sink != 0)
                                        st.sink_last_missing_ram = base_block + (63 - std::countl_zero(m_sink));
                                }
                            }
                            if (miss_disk != 0) {
                                st.last_missing_disk = base_block + (63 - std::countl_zero(miss_disk));
                                if (base_block < sink_blocks) {
                                    const std::int32_t cap = std::min(per_page, sink_blocks - base_block);
                                    const std::uint64_t s_mask =
                                        (cap == 64) ? ~std::uint64_t{0} : ((std::uint64_t{1} << cap) - 1);
                                    const std::uint64_t m_sink = miss_disk & s_mask;
                                    if (m_sink != 0)
                                        st.sink_last_missing_disk = base_block + (63 - std::countl_zero(m_sink));
                                }
                            }
                        } else {
                            for (std::int32_t off = 0; off < per_page; ++off) {
                                const std::int32_t blk = base_block + off;
                                const std::uint8_t mask = m.blockMask(b, g, off);
                                const bool has_dev = (mask & kBitDevice) != 0;
                                const bool has_ram = (mask & (kBitHost | kBitPromise)) != 0;
                                const bool has_disk = has_ram || ((mask & kBitDisk) != 0);
                                if (!has_dev) {
                                    st.last_missing_dev = blk;
                                    if (blk < sink_blocks) {
                                        st.sink_first_missing_dev = std::min(st.sink_first_missing_dev, blk);
                                    }
                                }
                                if (!has_ram) {
                                    st.last_missing_ram = blk;
                                    if (blk < sink_blocks) st.sink_last_missing_ram = blk;
                                }
                                if (!has_disk) {
                                    st.last_missing_disk = blk;
                                    if (blk < sink_blocks) st.sink_last_missing_disk = blk;
                                }
                            }
                        }
                        swa_sc[s][b] = st;
                    }
                } else if (p != kInvalidId) {
                    nb_sc.closed_dev_split = ns[p].closed_dev_split;
                    nb_sc.closed_dev_split_node = ns[p].closed_dev_split_node;
                    nb_sc.closed_last_missing_ram = ns[p].closed_last_missing_ram;
                    nb_sc.closed_last_missing_disk = ns[p].closed_last_missing_disk;
                    for (std::size_t s = 0; s < num_swa; ++s) {
                        swa_sc[s][b] = swa_sc[s][p];
                    }
                } else {
                    nb_sc.closed_dev_split = 0;
                    nb_sc.closed_dev_split_node = kInvalidId;
                    nb_sc.closed_last_missing_ram = -1;
                    nb_sc.closed_last_missing_disk = -1;
                    for (std::size_t s = 0; s < num_swa; ++s) {
                        const std::uint32_t g = m.active_swa_groups[s];
                        swa_sc[s][b] = SwaNodeScratch{-1, -1, -1, cfg.group_sink_blocks[g], -1, -1};
                    }
                }
            }
        }
    };

    if (force_full_tree) {
        for (std::uint32_t id = 1; id < nb; ++id) {
            visit_bnode_chain(id);
        }
    } else {
        for (const std::uint32_t id : m.active_mem_bnodes) {
            visit_bnode_chain(id);
        }
        // Unified O(N_mem) Disk-frontier expansion: include pure-Disk checkpoints directly
        // coupled to memory-bearing ancestors so production ranking matches full-tree evaluation
        // without scanning TB-scale clean Disk archives:
        //   (A) Ancestor has memory-only KV (dirty Host / Device-only / Promise not yet on Disk)
        //       or ambiguous SWA missing-Device window -> expand all unvisited pure-Disk subtrees.
        //   (B1) Ancestor has unblocked Device KV (no checkpoint and no live Device descendants
        //        below it) -> expand to the first checkpoint on each pure-Disk branch for device_ranked.
        //   (B2) Ancestor has clean Host KV and exactly 1 available pure-Disk descendant -> follow
        //        the unique branch to that sole owner for host_backed_ranked / host_ranked.
        const std::size_t init_visited_n = sc.visited_bnodes.size();
        for (std::size_t i = init_visited_n; i > 0; --i) {
            const std::uint32_t b = sc.visited_bnodes[i - 1];
            ns[b].in_init_forest = 1;
            const std::uint32_t p = m.bnodes[b].parent_id;
            if (p != kInvalidId && ns[p].vis_gen == cur_gen) {
                ns[p].init_live_dev_desc += ns[b].is_live_dev_node + ns[b].init_live_dev_desc;
            }
        }
        for (std::size_t i = 0; i < init_visited_n; ++i) {
            const std::uint32_t b = sc.visited_bnodes[i];
            const BNode& bn = m.bnodes[b];
            auto& nb_sc = ns[b];
            const std::uint32_t p = bn.parent_id;
            bool swa_ambig_host = false;
            if (has_swa && cfg.has_host_tier && bn.host_kv_blocks > 0 && nb_sc.dev_prefix_ok) {
                for (std::size_t s = 0; s < num_swa; ++s) {
                    const std::uint32_t g = m.active_swa_groups[s];
                    const std::int32_t sink_blocks = cfg.group_sink_blocks[g];
                    const auto& st = swa_sc[s][b];
                    if (st.sink_first_missing_dev < sink_blocks) {
                        continue;
                    }
                    if (st.last_missing_dev >= 0) {
                        const std::int64_t end_tok =
                            std::int64_t{st.last_missing_dev + 1} * cfg.group_block_granularity[g] +
                            cfg.group_sliding_window[g] - 1;
                        if (bn.boundary_tokens < end_tok) {
                            swa_ambig_host = true;
                            break;
                        }
                    }
                }
            }
            nb_sc.anc_mem_only_kv =
                (bn.mem_only_kv_blocks > 0 || swa_ambig_host || (p != kInvalidId && ns[p].anc_mem_only_kv != 0)) ? 1
                                                                                                                 : 0;
            nb_sc.unblocked_dev_anc = (bn.ckpt_id == kInvalidId && nb_sc.init_live_dev_desc == 0 &&
                                       (bn.dev_kv_blocks > 0 || (p != kInvalidId && ns[p].unblocked_dev_anc != 0)))
                                          ? 1
                                          : 0;
            nb_sc.has_host_kv_anc =
                (cfg.has_host_tier && (bn.host_kv_blocks > 0 || (p != kInvalidId && ns[p].has_host_kv_anc != 0))) ? 1
                                                                                                                  : 0;
        }
        auto is_in_init_forest = [&](std::uint32_t id) -> bool {
            return ns[id].vis_gen == cur_gen && ns[id].in_init_forest != 0;
        };
        auto& q = sc.bfs_q;
        for (std::size_t i = 0; i < init_visited_n; ++i) {
            const std::uint32_t b = sc.visited_bnodes[i];
            if (m.bnodes[b].ckpts_in_subtree <= 0) continue;
            if (ns[b].anc_mem_only_kv != 0) {
                q.clear();
                for (std::uint32_t ch = m.bnode_cold[b].first_child_bnode; ch != kInvalidId;
                     ch = m.bnode_cold[ch].next_sibling_bnode) {
                    if (m.bnodes[ch].alive && m.bnodes[ch].ckpts_in_subtree > 0 && ns[ch].vis_gen != cur_gen) {
                        q.push_back(ch);
                    }
                }
                for (std::size_t head = 0; head < q.size(); ++head) {
                    const std::uint32_t u = q[head];
                    if (m.bnodes[u].ckpt_id != kInvalidId) {
                        visit_bnode_chain(u);
                    }
                    for (std::uint32_t ch = m.bnode_cold[u].first_child_bnode; ch != kInvalidId;
                         ch = m.bnode_cold[ch].next_sibling_bnode) {
                        if (m.bnodes[ch].alive && m.bnodes[ch].ckpts_in_subtree > 0 && ns[ch].vis_gen != cur_gen) {
                            q.push_back(ch);
                        }
                    }
                }
                continue;
            }
            if (ns[b].unblocked_dev_anc != 0) {
                q.clear();
                for (std::uint32_t ch = m.bnode_cold[b].first_child_bnode; ch != kInvalidId;
                     ch = m.bnode_cold[ch].next_sibling_bnode) {
                    if (m.bnodes[ch].alive && m.bnodes[ch].ckpts_in_subtree > 0 && !is_in_init_forest(ch) &&
                        ns[ch].vis_gen != cur_gen) {
                        q.push_back(ch);
                    }
                }
                for (std::size_t head = 0; head < q.size(); ++head) {
                    const std::uint32_t u = q[head];
                    if (m.bnodes[u].ckpt_id != kInvalidId) {
                        visit_bnode_chain(u);
                        continue;  // Pass 3 stops at first checkpoint ancestor; no need to descend further.
                    }
                    for (std::uint32_t ch = m.bnode_cold[u].first_child_bnode; ch != kInvalidId;
                         ch = m.bnode_cold[ch].next_sibling_bnode) {
                        if (m.bnodes[ch].alive && m.bnodes[ch].ckpts_in_subtree > 0 && ns[ch].vis_gen != cur_gen) {
                            q.push_back(ch);
                        }
                    }
                }
            }
            if (ns[b].has_host_kv_anc != 0) {
                std::int32_t unvis_avail = 0;
                std::uint32_t ch_only = kInvalidId;
                for (std::uint32_t ch = m.bnode_cold[b].first_child_bnode; ch != kInvalidId;
                     ch = m.bnode_cold[ch].next_sibling_bnode) {
                    if (!m.bnodes[ch].alive || is_in_init_forest(ch)) continue;
                    const std::int32_t avail =
                        m.bnodes[ch].ckpts_in_subtree - m.bnode_cold[ch].disk_only_broken_in_subtree;
                    if (avail > 0) {
                        unvis_avail += avail;
                        ch_only = ch;
                        if (unvis_avail > 1) break;
                    }
                }
                if (unvis_avail == 1 && ch_only != kInvalidId) {
                    std::uint32_t u = ch_only;
                    std::size_t guard = 0;
                    while (u != kInvalidId && guard++ < nb) {
                        const std::uint32_t cid = m.bnodes[u].ckpt_id;
                        if (cid != kInvalidId && m.ckpts[cid].alive && m.ckpts[cid].disk_only_ok) {
                            visit_bnode_chain(u);
                            break;
                        }
                        std::uint32_t next = kInvalidId;
                        for (std::uint32_t ch = m.bnode_cold[u].first_child_bnode; ch != kInvalidId;
                             ch = m.bnode_cold[ch].next_sibling_bnode) {
                            if (m.bnodes[ch].alive &&
                                (m.bnodes[ch].ckpts_in_subtree - m.bnode_cold[ch].disk_only_broken_in_subtree) > 0) {
                                next = ch;
                                break;
                            }
                        }
                        u = next;
                    }
                }
            }
        }
    }

    // Pass 2: Evaluate each checkpoint's route status & Disk read cost.
    auto& ckpt_available = sc.ckpt_available;
    auto& ckpt_dev_ready = sc.ckpt_dev_ready;
    auto& ckpt_ram_ready = sc.ckpt_ram_ready;
    auto& ckpt_disk_cost = sc.ckpt_disk_cost;
    auto& ckpt_split_tokens = sc.ckpt_split_tokens;
    auto& ckpt_split_stop_node = sc.ckpt_split_stop_node;
    auto& ckpt_device_tail = sc.ckpt_device_tail;

    if (force_full_tree) {
        for (std::uint32_t cid = 1; cid < nc; ++cid) {
            if (m.ckpts[cid].alive && m.ckpts[cid].bnode_id != kInvalidId) {
                sc.ckpt_eval_gen[cid] = cur_gen;
                sc.eval_ckpts.push_back(cid);
            }
        }
    } else {
        for (const std::uint32_t b : sc.visited_bnodes) {
            const std::uint32_t cid = m.bnodes[b].ckpt_id;
            if (cid != kInvalidId && m.ckpts[cid].alive && sc.ckpt_eval_gen[cid] != cur_gen) {
                sc.ckpt_eval_gen[cid] = cur_gen;
                sc.eval_ckpts.push_back(cid);
            }
        }
    }

    std::size_t eval_disk_only_broken = 0;
    for (const std::uint32_t cid : sc.eval_ckpts) {
        const CkptNode& c = m.ckpts[cid];
        if (!c.disk_only_ok) ++eval_disk_only_broken;
        const BNode& bn = m.bnodes[c.bnode_id];
        const BNodeCold& bc = m.bnode_cold[c.bnode_id];
        const bool dev_state_ok = bn.dev_state_blocks >= cfg.num_state_groups;
        const bool ready_state_ok = bc.dev_host_state_blocks >= cfg.num_state_groups;
        const bool ram_state_ok = bc.ram_union_state_blocks >= cfg.num_state_groups;
        const bool disk_state_ok = bc.any_union_state_blocks >= cfg.num_state_groups;

        bool dev_ok = false;
        bool ready_ok = false;
        bool ram_ok = false;
        bool disk_ok = false;

        if (!has_swa) {
            dev_ok = dev_state_ok && (ns[c.bnode_id].dev_prefix_ok != 0);
            ready_ok = dev_ok || (ready_state_ok && (ns[c.bnode_id].host_ready_prefix_ok != 0));
            ram_ok = ready_ok || (ram_state_ok && (ns[c.bnode_id].ram_prefix_ok != 0));
            disk_ok = !ram_ok && cfg.has_disk_tier && disk_state_ok && (ns[c.bnode_id].disk_prefix_ok != 0);
        } else {
            // Exact route evaluation matching ResolveRecoveryRanges() across prefix-closed and
            // non-replayable kSlidingWindow (window + sink) groups.
            const std::int32_t tokens = c.tokens;
            const std::int32_t tail = tokens % page;
            const std::int32_t full = tokens - tail;
            const std::uint32_t full_bnode = (tail == 0) ? c.bnode_id : bn.parent_id;

            std::int32_t split = (full_bnode == kInvalidId) ? 0 : ns[full_bnode].closed_dev_split;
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
                    const SwaNodeScratch& full_swa = swa_sc[s][full_bnode];
                    const std::int32_t s_end = std::min(sink_end, split / grain);
                    if (s_end > 0) {
                        const std::int32_t m_sink = full_swa.sink_first_missing_dev;
                        if (m_sink < s_end) {
                            const std::int64_t at = std::int64_t{m_sink} * grain;
                            split = static_cast<std::int32_t>(at - at % page);
                        }
                    }
                    const std::int32_t w_end = std::min(win_end, split / grain);
                    if (win_first < w_end && full_swa.last_missing_dev >= win_first) {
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
                                if (m.swa_slot_use_bitmask[s]) {
                                    const std::uint32_t off_lo = static_cast<std::uint32_t>(lo - p_base);
                                    const std::uint32_t width = static_cast<std::uint32_t>(hi - lo);
                                    const std::uint64_t range_mask =
                                        ((width == 64) ? ~std::uint64_t{0} : ((std::uint64_t{1} << width) - 1))
                                        << off_lo;
                                    const std::uint64_t miss = range_mask & ~m.swa_dev_mask[s][cur];
                                    if (miss != 0) {
                                        first_miss = std::min(first_miss, p_base + std::countr_zero(miss));
                                    }
                                } else {
                                    for (std::int32_t blk = lo; blk < hi; ++blk) {
                                        if ((m.blockMask(cur, g, blk - p_base) & kBitDevice) == 0) {
                                            first_miss = std::min(first_miss, blk);
                                            break;
                                        }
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
                    if (m.swa_slot_use_bitmask[s] && end_off <= 64) {
                        if (first_off < end_off) {
                            const std::uint32_t width = static_cast<std::uint32_t>(end_off - first_off);
                            const std::uint64_t req =
                                ((width == 64) ? ~std::uint64_t{0} : ((std::uint64_t{1} << width) - 1))
                                << static_cast<unsigned>(first_off);
                            const std::uint64_t have = (tier_mask == kBitDevice)
                                                           ? m.swa_dev_mask[s][c.bnode_id]
                                                           : ((tier_mask & kBitDisk) ? m.swa_disk_mask[s][c.bnode_id]
                                                                                     : m.swa_ram_mask[s][c.bnode_id]);
                            if ((have & req) != req) return false;
                        }
                    } else {
                        for (std::int32_t off = first_off; off < end_off; ++off) {
                            if ((m.blockMask(c.bnode_id, g, off) & tier_mask) == 0) return false;
                        }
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
            // Resolve exact ancestor BNode at boundary_tokens == split in O(1) for the common case
            // (closed_dev_split_node[full_bnode]) or bounded walk from closed_dev_split_node if SWA lowered split.
            std::uint32_t stop_node = kInvalidId;
            if (split > 0 && full_bnode != kInvalidId) {
                stop_node = ns[full_bnode].closed_dev_split_node;
                std::size_t sguard = 0;
                while (stop_node != kInvalidId && m.bnodes[stop_node].boundary_tokens > split && sguard++ < nb) {
                    stop_node = m.bnodes[stop_node].parent_id;
                }
            }
            ckpt_split_stop_node[cid] = stop_node;

            dev_ok = dev_state_ok && (split == full) && device_tail;

            auto suffix_covered = [&](bool allow_disk) -> bool {
                if (full > split) {
                    if (full_bnode == kInvalidId) return false;
                    const std::int32_t closed_miss =
                        allow_disk ? ns[full_bnode].closed_last_missing_disk : ns[full_bnode].closed_last_missing_ram;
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
                        const SwaNodeScratch& full_swa = swa_sc[s][full_bnode];

                        const std::int32_t s_lo = split_blk;
                        const std::int32_t s_hi = std::min(sink_end, full_blk);
                        if (s_lo < s_hi) {
                            const std::int32_t s_miss =
                                allow_disk ? full_swa.sink_last_missing_disk : full_swa.sink_last_missing_ram;
                            if (s_miss >= s_lo) return false;
                        }
                        const std::int32_t w_lo = std::max(win_first, split_blk);
                        const std::int32_t w_hi = std::min(win_end, full_blk);
                        if (w_lo < w_hi) {
                            const std::int32_t w_miss =
                                allow_disk ? full_swa.last_missing_disk : full_swa.last_missing_ram;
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
            ready_ok = dev_ok || (ready_state_ok && ram_ok && bn.promise_state_blocks == 0 &&
                                  (ns[c.bnode_id].host_ready_prefix_ok != 0));
            disk_ok = !ram_ok && cfg.has_disk_tier && disk_state_ok && suffix_covered(/*allow_disk=*/true);
        }

        const bool avail_now = (ram_ok || disk_ok);

        if (ready_ok) ++snap->ready_units;
        if (dev_ok) ++snap->device_ready_units;
        if (!ready_ok && ram_ok) ++snap->pending_units;
        if (disk_ok) ++snap->disk_recoverable_units;
        if (!avail_now) ++snap->broken_units;

        ckpt_dev_ready[cid] = dev_ok ? 1 : 0;
        ckpt_ram_ready[cid] = ram_ok ? 1 : 0;
        ckpt_available[cid] = avail_now ? 1 : 0;
        if (ram_ok) {
            ckpt_disk_cost[cid] = 0.0;
        } else if (disk_ok) {
            if (!has_swa) {
                ckpt_disk_cost[cid] = dp[c.bnode_id].disk_cost + bc.disk_only_state_cost;
            } else {
                // O(1) exact Disk-only read cost over (split, full] using Pass 1 prefix sums!
                double cost = bc.disk_only_state_cost;
                std::uint32_t full_b = c.bnode_id;
                if (bn.tail_tokens > 0) {
                    if (!ckpt_device_tail[cid]) cost += m.bnode_kv_costs[c.bnode_id].disk_only_kv_cost;
                    full_b = bn.parent_id;
                }
                const std::int32_t full_tok = c.tokens - (c.tokens % page);
                if (full_tok > ckpt_split_tokens[cid] && full_b != kInvalidId) {
                    const std::uint32_t stop_b = ckpt_split_stop_node[cid];
                    cost += dp[full_b].disk_cost - (stop_b != kInvalidId ? dp[stop_b].disk_cost : 0.0);
                    if (cost < 0.0) cost = 0.0;
                }
                ckpt_disk_cost[cid] = cost;
            }
        } else {
            ckpt_disk_cost[cid] = std::numeric_limits<double>::infinity();
        }
    }

    if (!force_full_tree && snap->total_checkpoints > sc.eval_ckpts.size()) {
        // Every unevaluated checkpoint has no memory blocks at itself and no memory-only KV
        // ancestor, so its exact availability equals its incrementally maintained `disk_only_ok`.
        const std::size_t uneval_total = snap->total_checkpoints - sc.eval_ckpts.size();
        const std::size_t uneval_broken = (m.disk_only_broken_count >= eval_disk_only_broken)
                                              ? std::min(uneval_total, m.disk_only_broken_count - eval_disk_only_broken)
                                              : 0;
        snap->broken_units += uneval_broken;
        snap->disk_recoverable_units += (uneval_total - uneval_broken);
    }

    snap->disk_route_losses = m.disk_route_losses;

    // Pass 2b + 2c: Compute exact Host-route usage, available-checkpoint subtree counts,
    // and live Device-bearing checkpoint subtree counts in a SINGLE O(|visited_bnodes|)
    // bottom-up topological pass (avoiding O(|eval_ckpts| * depth) upward walks on 256K+ chains).
    for (const std::uint32_t cid : sc.eval_ckpts) {
        const CkptNode& c = m.ckpts[cid];
        const std::uint32_t b = c.bnode_id;
        auto& nb_sc = ns[b];
        ++nb_sc.mem_ckpts_in_subtree;
        if (!c.disk_only_ok) {
            ++nb_sc.eval_disk_only_broken_in_subtree;
        }
        if (!ckpt_available[cid]) continue;
        ++nb_sc.avail_ckpts_in_subtree;
        if (!ckpt_dev_ready[cid]) {
            ++nb_sc.non_dev_ready_ckpts_in_subtree;
        }
        if (!cfg.has_host_tier || ckpt_dev_ready[cid]) continue;
        const BNode& bn = m.bnodes[b];
        if (bn.dev_state_blocks < cfg.num_state_groups) {
            ++nb_sc.host_state_users;
        }
        if (!has_swa) {
            if (!nb_sc.dev_prefix_ok) {
                ++nb_sc.host_kv_users;
                nb_sc.host_kv_single_owner ^= cid;
            }
        } else {
            // Exact O(1) tree-difference update for arbitrary split >= 0 (propagated bottom-up in O(|V|)!).
            std::uint32_t full_b = b;
            if (bn.tail_tokens > 0) {
                if (!ckpt_device_tail[cid]) {
                    ++nb_sc.host_kv_users;
                    nb_sc.host_kv_single_owner ^= cid;
                }
                full_b = bn.parent_id;
            }
            const std::int32_t full_tok = c.tokens - (c.tokens % page);
            if (full_tok > ckpt_split_tokens[cid] && full_b != kInvalidId && ns[full_b].vis_gen == cur_gen) {
                ++ns[full_b].host_kv_diff_users;
                ns[full_b].host_kv_diff_owner ^= cid;
                const std::uint32_t stop_b = ckpt_split_stop_node[cid];
                if (stop_b != kInvalidId && ns[stop_b].vis_gen == cur_gen) {
                    --ns[stop_b].host_kv_diff_users;
                    ns[stop_b].host_kv_diff_owner ^= cid;
                }
            }
        }
    }
    {
        auto& q = sc.bfs_q;
        q.clear();
        for (const std::uint32_t id : sc.visited_bnodes) {
            if (ns[id].remaining_children == 0) {
                q.push_back(id);
            }
        }
        for (std::size_t head = 0; head < q.size(); ++head) {
            const std::uint32_t id = q[head];
            const std::uint32_t p = m.bnodes[id].parent_id;
            if (p != kInvalidId && ns[p].vis_gen == cur_gen) {
                const auto& c_sc = ns[id];
                auto& p_sc = ns[p];
                p_sc.mem_ckpts_in_subtree += c_sc.mem_ckpts_in_subtree;
                p_sc.eval_disk_only_broken_in_subtree += c_sc.eval_disk_only_broken_in_subtree;
                p_sc.avail_ckpts_in_subtree += c_sc.avail_ckpts_in_subtree;
                p_sc.non_dev_ready_ckpts_in_subtree += c_sc.non_dev_ready_ckpts_in_subtree;
                p_sc.live_dev_nodes_in_subtree += c_sc.live_dev_nodes_in_subtree;
                if (!has_swa) {
                    if (cfg.has_host_tier && !p_sc.dev_prefix_ok) {
                        p_sc.host_kv_users += c_sc.host_kv_users;
                        p_sc.host_kv_single_owner ^= c_sc.host_kv_single_owner;
                    }
                } else if (cfg.has_host_tier) {
                    p_sc.host_kv_diff_users += c_sc.host_kv_diff_users;
                    p_sc.host_kv_diff_owner ^= c_sc.host_kv_diff_owner;
                }
                if (--p_sc.remaining_children == 0) {
                    q.push_back(p);
                }
            }
        }
        if ((has_swa && cfg.has_host_tier) || !force_full_tree) {
            for (const std::uint32_t b : sc.visited_bnodes) {
                auto& nb_sc = ns[b];
                if (has_swa && cfg.has_host_tier && nb_sc.host_kv_diff_users > 0) {
                    nb_sc.host_kv_users += nb_sc.host_kv_diff_users;
                    nb_sc.host_kv_single_owner ^= nb_sc.host_kv_diff_owner;
                }
                if (!force_full_tree) {
                    const BNode& bn = m.bnodes[b];
                    const std::int32_t uneval_ckpts = bn.ckpts_in_subtree - nb_sc.mem_ckpts_in_subtree;
                    const std::int32_t uneval_broken_sub = std::max<std::int32_t>(
                        0, m.bnode_cold[b].disk_only_broken_in_subtree - nb_sc.eval_disk_only_broken_in_subtree);
                    const std::int32_t uneval_avail = std::max<std::int32_t>(0, uneval_ckpts - uneval_broken_sub);
                    if (uneval_avail > 0) {
                        nb_sc.avail_ckpts_in_subtree += uneval_avail;
                        nb_sc.non_dev_ready_ckpts_in_subtree += uneval_avail;
                        if (cfg.has_host_tier) {
                            bool missing_dev = !nb_sc.dev_prefix_ok;
                            if (!missing_dev && has_swa) {
                                for (std::size_t s = 0; s < num_swa; ++s) {
                                    const std::uint32_t g = m.active_swa_groups[s];
                                    if (swa_sc[s][b].sink_first_missing_dev < cfg.group_sink_blocks[g]) {
                                        missing_dev = true;
                                        break;
                                    }
                                }
                            }
                            if (missing_dev) {
                                nb_sc.host_kv_users += uneval_avail;
                            }
                        }
                    }
                }
            }
        }
    }

    // Pre-Pass 3: Accumulate exclusive Host KV blocks (kHostDiskBacked vs kHostLogical) for ALL
    // evaluated checkpoints in ONE O(|visited_bnodes|) bottom-up sweep over sc.bfs_q (strictly
    // deepest-to-shallowest along every checkpoint chain), eliminating all O(C * D) ancestor walks!
    auto& ckpt_hdb_units = sc.ckpt_hdb_units;
    auto& ckpt_hdb_blocks = sc.ckpt_hdb_blocks;
    auto& ckpt_hdb_demoted = sc.ckpt_hdb_demoted;
    auto& ckpt_hub_units = sc.ckpt_hub_units;
    auto& ckpt_hub_blocks = sc.ckpt_hub_blocks;
    auto& ckpt_hub_demoted = sc.ckpt_hub_demoted;
    auto& ckpt_hdb_open = sc.ckpt_hdb_open;
    if (cfg.has_host_tier) {
        for (const std::uint32_t cid : sc.eval_ckpts) {
            const CkptNode& c = m.ckpts[cid];
            const BNode& bn = m.bnodes[c.bnode_id];
            const BNodeCold& bc = m.bnode_cold[c.bnode_id];
            if (ckpt_available[cid] && !ckpt_dev_ready[cid]) {
                const bool has_host_state_user = (ns[c.bnode_id].host_state_users > 0 && bn.host_state_blocks > 0);
                const bool host_state_disk_backed = cfg.has_disk_tier && has_host_state_user &&
                                                    bc.host_state_backed_disk == bn.host_state_blocks &&
                                                    bc.disk_state_blocks >= cfg.num_state_groups;
                ckpt_hdb_units[cid] = host_state_disk_backed ? bc.host_state_units : 0;
                ckpt_hdb_blocks[cid] = host_state_disk_backed ? bn.host_state_blocks : 0;
                ckpt_hdb_demoted[cid] = host_state_disk_backed ? bc.host_state_demoted : 0;
                ckpt_hub_units[cid] = (has_host_state_user && !host_state_disk_backed) ? bc.host_state_units : 0;
                ckpt_hub_blocks[cid] = (has_host_state_user && !host_state_disk_backed) ? bn.host_state_blocks : 0;
                ckpt_hub_demoted[cid] = (has_host_state_user && !host_state_disk_backed) ? bc.host_state_demoted : 0;
                ckpt_hdb_open[cid] = (cfg.has_disk_tier && (!has_host_state_user || host_state_disk_backed)) ? 1 : 0;
            } else {
                ckpt_hdb_units[cid] = 0;
                ckpt_hdb_blocks[cid] = 0;
                ckpt_hdb_demoted[cid] = 0;
                ckpt_hub_units[cid] = 0;
                ckpt_hub_blocks[cid] = 0;
                ckpt_hub_demoted[cid] = 0;
                ckpt_hdb_open[cid] = 0;
            }
        }
        for (const std::uint32_t b : sc.bfs_q) {
            if (ns[b].host_kv_users != 1) continue;
            const BNode& pn = m.bnodes[b];
            if (pn.host_kv_blocks == 0) continue;
            const std::uint32_t owner = ns[b].host_kv_single_owner;
            if (owner == 0 || owner >= nc || sc.ckpt_eval_gen[owner] != cur_gen || !ckpt_available[owner] ||
                ckpt_dev_ready[owner]) {
                continue;
            }
            const std::int64_t host_kv_units = m.bnode_kv_units[b].host_kv_units;
            if (ckpt_hdb_open[owner] && pn.host_kv_backed_disk == pn.host_kv_blocks) {
                ckpt_hdb_units[owner] += host_kv_units;
                ckpt_hdb_blocks[owner] += pn.host_kv_blocks;
                ckpt_hdb_demoted[owner] += pn.host_kv_demoted;
            } else {
                ckpt_hdb_open[owner] = 0;
                ckpt_hub_units[owner] += host_kv_units;
                ckpt_hub_blocks[owner] += pn.host_kv_blocks;
                ckpt_hub_demoted[owner] += pn.host_kv_demoted;
            }
        }
    }

    const double dev_scale = static_cast<double>(cfg.device_scale);
    const double host_scale = static_cast<double>(cfg.host_scale);
    const double k_host = cfg.host_cost_divisor;
    const double k_disk = cfg.disk_cost_divisor;

    const auto& score_ckpts = sc.eval_ckpts;
    snap->device_ranked.reserve(score_ckpts.size() * 2);
    if (cfg.has_host_tier) {
        snap->host_backed_ranked.reserve(score_ckpts.size());
        snap->host_ranked.reserve(score_ckpts.size());
    }
    snap->ckpt_meta.reserve(score_ckpts.size());

    // Pass 3: Score every memory-active checkpoint on Device (unified kHostBacked / kDiskBacked / kUnbacked)
    // and on Host (kHostDiskBacked + kHostLogical + cleaning_ranked).
    for (const std::uint32_t cid : score_ckpts) {
        const CkptNode& c = m.ckpts[cid];
        if (!c.alive || c.bnode_id == kInvalidId) continue;
        const BNode& bn = m.bnodes[c.bnode_id];
        const BNodeCold& bc = m.bnode_cold[c.bnode_id];

        // Compute benefit vs cheapest surviving ancestor (same exact formula as origin/main Benefit()).
        double without = cfg.prefill_cost.Between(0.0, static_cast<double>(c.tokens));
        std::int32_t fallback_tokens = 0;
        std::int32_t dev_fallback_tokens = 0;
        {
            std::uint32_t p = c.parent_ckpt_id;
            std::size_t guard = 0;
            while (p != kInvalidId && guard++ < nc) {
                const CkptNode& pc = m.ckpts[p];
                if (pc.alive && sc.ckpt_eval_gen[p] == cur_gen && ckpt_available[p]) {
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
                                       bc.dev_state_backed_host == bn.dev_state_blocks &&
                                       bc.host_or_promise_state_blocks >= cfg.num_state_groups;
        const bool state_disk_backed = cfg.has_disk_tier && !state_host_backed && bn.dev_state_blocks > 0 &&
                                       bc.dev_state_backed_disk == bn.dev_state_blocks &&
                                       bc.any_lower_state_blocks >= cfg.num_state_groups;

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
                                            .touch_seq = c.last_touch_seq,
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
        std::int64_t unbacked_elig_units = (!state_host_backed && !state_disk_backed) ? bc.dev_state_units : 0;
        std::int32_t unbacked_elig_blocks = (!state_host_backed && !state_disk_backed) ? bn.dev_state_blocks : 0;
        std::int32_t unbacked_elig_demoted = (!state_host_backed && !state_disk_backed) ? bc.dev_state_demoted : 0;

        const bool is_dev_leaf = (ns[c.bnode_id].live_dev_nodes_in_subtree - ns[c.bnode_id].is_live_dev_node) == 0;
        if (is_dev_leaf && (bn.dev_state_blocks > 0 || ns[c.bnode_id].has_dev_in_ancestors != 0)) {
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
                    const std::int32_t other_dev = ns[cur].live_dev_nodes_in_subtree - ns[cur].is_live_dev_node -
                                                   ns[prev].live_dev_nodes_in_subtree;
                    if (other_dev > 0) break;
                }

                bool page_backed = false;
                const std::int64_t dev_kv_units = m.bnode_kv_units[cur].dev_kv_units;
                if (hb_suffix_open) {
                    if (pn.dev_kv_blocks == 0) {
                        // Already off Device; suffix stays contiguous.
                    } else if (pn.dev_kv_backed_host == pn.dev_kv_blocks) {
                        hb_kv_units += dev_kv_units;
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
                        db_kv_units += dev_kv_units;
                        db_kv_blocks += pn.dev_kv_blocks;
                        db_kv_demoted += pn.dev_kv_demoted;
                        page_backed = true;
                    } else {
                        db_suffix_open = false;
                    }
                }
                if (!page_backed && pn.dev_kv_blocks > 0 && (cfg.write_back_evictions || pn.ckpts_in_subtree == 1)) {
                    unbacked_elig_units += dev_kv_units;
                    unbacked_elig_blocks += pn.dev_kv_blocks;
                    unbacked_elig_demoted += pn.dev_kv_demoted;
                }
                prev = cur;
                cur = pn.parent_id;
            }
        }

        const std::int64_t hb_units = (state_host_backed ? bc.dev_state_units : 0) + hb_kv_units;
        const std::int32_t hb_blocks = (state_host_backed ? bn.dev_state_blocks : 0) + hb_kv_blocks;
        const std::int32_t hb_demoted = (state_host_backed ? bc.dev_state_demoted : 0) + hb_kv_demoted;

        const std::int64_t db_total_units =
            ((state_host_backed || state_disk_backed) ? bc.dev_state_units : 0) + db_kv_units;
        const std::int64_t db_extra_units = std::max<std::int64_t>(0, db_total_units - hb_units);
        const std::int32_t db_total_blocks =
            ((state_host_backed || state_disk_backed) ? bn.dev_state_blocks : 0) + db_kv_blocks;
        const std::int32_t db_total_demoted =
            ((state_host_backed || state_disk_backed) ? bc.dev_state_demoted : 0) + db_kv_demoted;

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

        // --- Host-tier exclusive segment & replica-aware scoring (kHostDiskBacked vs kHostLogical) ---
        if (cfg.has_host_tier && ckpt_available[cid] && !ckpt_dev_ready[cid]) {
            const bool has_host_state_user = (ns[c.bnode_id].host_state_users > 0 && bn.host_state_blocks > 0);
            const std::int64_t hdb_units = ckpt_hdb_units[cid];
            const std::int32_t hdb_blocks = ckpt_hdb_blocks[cid];
            const std::int32_t hdb_demoted = ckpt_hdb_demoted[cid];
            const std::int64_t hub_units = ckpt_hub_units[cid];
            const std::int32_t hub_blocks = ckpt_hub_blocks[cid];
            const std::int32_t hub_demoted = ckpt_hub_demoted[cid];

            double extra_host_kv_disk_cost = 0.0;
            std::int32_t route_dirty_blocks = has_host_state_user ? bc.host_state_dirty_blocks : 0;
            if (cfg.has_disk_tier) {
                if (!has_swa) {
                    extra_host_kv_disk_cost = dp[c.bnode_id].host_disk_cost;
                    route_dirty_blocks += dp[c.bnode_id].dirty_blocks;
                } else {
                    std::uint32_t full_b = c.bnode_id;
                    if (bn.tail_tokens > 0) {
                        if (!ckpt_device_tail[cid]) {
                            extra_host_kv_disk_cost += m.bnode_kv_costs[c.bnode_id].host_kv_disk_cost;
                            route_dirty_blocks += bn.host_kv_dirty_blocks;
                        }
                        full_b = bn.parent_id;
                    }
                    const std::int32_t full_tok = c.tokens - (c.tokens % page);
                    if (full_tok > ckpt_split_tokens[cid] && full_b != kInvalidId) {
                        const std::uint32_t stop_b = ckpt_split_stop_node[cid];
                        extra_host_kv_disk_cost +=
                            dp[full_b].host_disk_cost - (stop_b != kInvalidId ? dp[stop_b].host_disk_cost : 0.0);
                        if (extra_host_kv_disk_cost < 0.0) extra_host_kv_disk_cost = 0.0;
                        route_dirty_blocks +=
                            dp[full_b].dirty_blocks - (stop_b != kInvalidId ? dp[stop_b].dirty_blocks : 0);
                    }
                }
            }

            if (hdb_units > 0) {
                const double size_blocks = static_cast<double>(hdb_units) / host_scale;
                const bool ordinary = (hdb_blocks == 0) || (hdb_demoted < hdb_blocks);
                const double score = c.host_stamp + benefit / size_blocks;
                snap->host_backed_ranked.push_back(GdsRankedUnit{
                    .kind = GdsActionKind::kHostDiskBacked,
                    .hash = c.hash,
                    .parent_hash = parent_hash,
                    .ordinary = ordinary,
                    .fresh = c.fresh,
                    .device_ready = ckpt_dev_ready[cid] != 0,
                    .mixed_tier = !ckpt_dev_ready[cid],
                    .is_host_leaf = (ns[c.bnode_id].avail_ckpts_in_subtree <= 1),
                    .tokens = c.tokens,
                    .fallback_tokens = fallback_tokens,
                    .sequence = c.sequence,
                    .touch_seq = c.last_touch_seq,
                    .stamp = c.stamp,
                    .host_stamp = c.host_stamp,
                    .benefit = benefit,
                    .size_blocks = size_blocks,
                    .score = score,
                    .disk_read_cost = self_disk_cost,
                    .depth_tokens = bn.boundary_tokens,
                    .host_blocks_on_node = hdb_blocks,
                });
            }

            if (hub_units > 0) {
                const double size_blocks = static_cast<double>(hub_units) / host_scale;
                const bool ordinary = (hub_blocks == 0) || (hub_demoted < hub_blocks);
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
                    .touch_seq = c.last_touch_seq,
                    .stamp = c.stamp,
                    .host_stamp = c.host_stamp,
                    .benefit = benefit,
                    .size_blocks = size_blocks,
                    .score = score,
                    .disk_read_cost = self_disk_cost,
                    .depth_tokens = bn.boundary_tokens,
                    .host_blocks_on_node = hub_blocks,
                });
            }

            // Enqueue into cleaning_ranked whenever the full recovery suffix (including shared dirty
            // ancestors) has any dirty Host block and positive prefill benefit; skip 100%-clean routes.
            if (cfg.has_disk_tier && benefit > 0.0 && route_dirty_blocks > 0) {
                const std::int64_t total_excl_units = hdb_units + hub_units;
                const double denom = total_excl_units > 0 ? (static_cast<double>(total_excl_units) / host_scale)
                                                          : static_cast<double>(route_dirty_blocks);
                const double clean_score = c.host_stamp + benefit / denom;
                const double extra_read_cost = bc.host_state_disk_cost + extra_host_kv_disk_cost;
                snap->cleaning_ranked.push_back(GdsCleaningUnit{
                    .hash = c.hash,
                    .score = clean_score,
                    .sequence = c.sequence,
                    .touch_seq = c.last_touch_seq,
                    .tokens = c.tokens,
                    .disk_read_cost = extra_read_cost,
                });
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
    const auto& orphan_bnodes = force_full_tree ? sc.visited_bnodes : m.active_mem_bnodes;
    for (const std::uint32_t id : orphan_bnodes) {
        const BNode& n = m.bnodes[id];
        if (!n.alive) continue;
        if (n.ckpts_in_subtree == 0 && (n.dev_kv_blocks + n.dev_state_blocks) > 0) {
            const bool dem = (n.dev_kv_demoted + m.bnode_cold[id].dev_state_demoted) > 0;
            dev_orphans.push_back({dem, n.boundary_tokens, m.bnode_cold[id].hash});
        }
        if (cfg.has_host_tier) {
            const bool dead_node = (ns[id].avail_ckpts_in_subtree == 0);
            // Host KV blocks on `n` are unused if `dead_node` (no live checkpoint in subtree), OR
            // if `host_kv_users == 0` AND (in write-back mode) every live checkpoint in `n`'s subtree
            // is completely Device-ready (`non_dev_ready_ckpts_in_subtree == 0`). Under write-back,
            // never strip shared Host KV prefixes while any Host-only or Disk-only checkpoint in `n`'s
            // subtree still depends on them!
            const bool kv_redundant_on_dev = (ns[id].host_kv_users == 0) &&
                                             (!cfg.write_back_evictions || ns[id].non_dev_ready_ckpts_in_subtree == 0);
            if (n.host_kv_blocks > 0 && (dead_node || kv_redundant_on_dev)) {
                snap->host_unused.push_back(GdsRankSnapshot::HostUnusedEntry{
                    .hash = m.bnode_cold[id].hash,
                    .group_id = GdsRankSnapshot::kAllGroups,  // sentinel: KV groups on node
                    .page_offset = 0,
                    .depth_tokens = n.boundary_tokens,
                    .dead_orphan = dead_node,
                });
            }
            // Host State blocks on `n` are unused if host_state_users == 0.
            if (n.host_state_blocks > 0 && ns[id].host_state_users == 0) {
                snap->host_unused.push_back(GdsRankSnapshot::HostUnusedEntry{
                    .hash = m.bnode_cold[id].hash,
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

    // Note: Disk-backed clean Host copies are streamed on demand via HostCopyCursor
    // inside fundHost() in exact LRU order with CacheEvictionPlan minimization, avoiding
    // O(N_host) full-table clean-key scanning and sorting on every snapshot.

    // Unified deterministic sort for Device and Host ranked queues.
    auto ranked_cmp = [](const GdsRankedUnit& a, const GdsRankedUnit& b) {
        const auto ka = std::tuple{a.ordinary, a.score, a.fresh, a.sequence, static_cast<int>(a.kind)};
        const auto kb = std::tuple{b.ordinary, b.score, b.fresh, b.sequence, static_cast<int>(b.kind)};
        if (ka != kb) return ka < kb;
        return ContentHashLess(a.hash, b.hash);
    };
    std::sort(snap->device_ranked.begin(), snap->device_ranked.end(), ranked_cmp);
    // Lossless Disk-backed Host offloading loses zero prefill work (recovery remains intact on Disk);
    // rank demoted-first, then coldest (oldest touch_seq) first (breaking ties with interior superseded
    // checkpoints before frontier leaves) so both cold sessions and obsolete intermediate turns
    // (T0..T_{k-1}) offload to Disk before active session frontiers (T_k).
    std::sort(snap->host_backed_ranked.begin(), snap->host_backed_ranked.end(),
              [](const GdsRankedUnit& a, const GdsRankedUnit& b) {
                  const auto ka = std::tuple{a.ordinary, a.touch_seq, a.is_host_leaf, a.score, a.fresh, a.sequence};
                  const auto kb = std::tuple{b.ordinary, b.touch_seq, b.is_host_leaf, b.score, b.fresh, b.sequence};
                  if (ka != kb) return ka < kb;
                  return ContentHashLess(a.hash, b.hash);
              });
    std::sort(snap->host_ranked.begin(), snap->host_ranked.end(), ranked_cmp);
    std::sort(snap->cleaning_ranked.begin(), snap->cleaning_ranked.end(), [](const auto& a, const auto& b) {
        if (a.score != b.score) return a.score < b.score;
        if (a.sequence != b.sequence) return a.sequence < b.sequence;
        return ContentHashLess(a.hash, b.hash);
    });

    return snap;
}

}  // namespace tokenspeed
