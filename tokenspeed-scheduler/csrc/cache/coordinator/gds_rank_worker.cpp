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

#include "cache/prefix/subtree_reachability.h"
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

// Key for `MirrorState::block_flags` matching `CacheKey`'s full 32-bit
// `(group_id, page_offset)` range without narrowing casts. `updateBlockMask()`
// enforces `0 <= page_offset < group_blocks_per_boundary[group_id]` against
// the constructor's `int16_t` per-boundary totals so `BNode` / `BNodeCold`
// counters stay provably in range, while `group_id` may exceed `UINT16_MAX`.
// On 64-bit platforms `std::pair<const PackedBlockKey, std::uint8_t>` grows
// from 12 to 16 bytes, filling alignment padding inside `std::unordered_map`
// nodes without increasing per-node size.
struct PackedBlockKey {
    std::uint32_t bnode_id{0};
    std::uint32_t group_id{0};
    std::int32_t page_offset{0};
    bool operator==(const PackedBlockKey&) const = default;
};
static_assert(sizeof(PackedBlockKey) == 12, "PackedBlockKey stays 12 bytes (three 32-bit fields)");

struct PackedBlockKeyHash {
    std::size_t operator()(const PackedBlockKey& k) const noexcept {
        std::uint64_t v = (static_cast<std::uint64_t>(k.bnode_id) << 32U) | static_cast<std::uint64_t>(k.group_id);
        v ^= static_cast<std::uint64_t>(static_cast<std::uint32_t>(k.page_offset)) * 0x9e3779b97f4a7c15ULL;
        return detail::MixHashBits(v);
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
    std::int16_t pub_disk_closed_blocks{0};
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
};

struct BNodeCold {
    ContentHash hash{};
    std::uint32_t mem_active_pos{kNotInActive};
    std::uint32_t first_child_bnode{kInvalidId};
    std::uint32_t prev_sibling_bnode{kInvalidId};
    std::uint32_t next_sibling_bnode{kInvalidId};
    std::int32_t child_count{0};
    std::int32_t disk_only_broken_in_subtree{0};
    // Direct children whose subtree contains at least one alive checkpoint with disk_state_broken.
    std::int32_t children_with_disk_state_broken{0};
    std::int64_t dev_state_units{0};
    std::int64_t host_state_units{0};
    std::int16_t disk_kv_blocks{0};
    std::int16_t disk_state_blocks{0};
    std::int16_t host_or_promise_state_blocks{0};
    std::int16_t any_lower_state_blocks{0};
    std::int16_t dev_host_state_blocks{0};
    std::int16_t dev_host_disk_state_blocks{0};
    std::int16_t ram_union_state_blocks{0};
    std::int16_t any_union_state_blocks{0};
    std::int16_t dev_state_backed_host{0};
    std::int16_t dev_state_backed_disk{0};
    std::int16_t dev_state_demoted{0};
    std::int16_t host_state_backed_disk{0};
    std::int16_t host_state_dirty_blocks{0};
    std::int16_t host_state_demoted{0};
    double disk_only_state_cost{0.0};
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
    bool disk_state_broken{false};
    std::uint64_t sequence{0};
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
        std::uint8_t pub_disk_prefix_ok{0};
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
        std::int32_t closed_last_missing_host{-1};
        std::int32_t closed_last_missing_ram{-1};
        std::int32_t closed_last_missing_pub_disk{-1};
        std::int32_t closed_last_missing_disk{-1};
    };

    struct DiskPrefixScratch {
        double disk_cost{0.0};
        std::int32_t dirty_blocks{0};
    };

    struct SwaNodeScratch {
        std::int32_t last_missing_dev{-1};
        std::int32_t last_missing_host{-1};
        std::int32_t last_missing_ram{-1};
        std::int32_t last_missing_pub_disk{-1};
        std::int32_t last_missing_disk{-1};
        std::int32_t sink_first_missing_dev{0};
        std::int32_t sink_last_missing_host{-1};
        std::int32_t sink_last_missing_ram{-1};
        std::int32_t sink_last_missing_pub_disk{-1};
        std::int32_t sink_last_missing_disk{-1};
    };

    struct SegmentAccum {
        std::int64_t units{0};
        std::int32_t blocks{0};
        std::int32_t demoted{0};

        void add(std::int64_t u, std::int32_t b, std::int32_t d) noexcept {
            units += u;
            blocks += b;
            demoted += d;
        }
        bool ordinary() const noexcept { return blocks == 0 || demoted < blocks; }
    };

    struct CkptEval {
        double disk_cost{0.0};
        bool available{false};
        bool dev_ready{false};
        bool ram_ready{false};
    };

    struct HostCkptAccum {
        SegmentAccum backed;
        SegmentAccum unbacked;
        std::uint8_t backed_open{0};
    };

    struct SwaCkptRoute {
        std::int32_t split_tokens{0};
        std::uint32_t split_stop_node{kInvalidId};
        bool device_tail{false};
    };

    struct SnapshotScratch {
        std::uint32_t gen{0};
        std::vector<NodeScratch> nodes;
        std::vector<DiskPrefixScratch> disk_prefix;
        std::vector<std::vector<SwaNodeScratch>> swa;

        std::vector<std::uint32_t> ckpt_eval_gen;
        std::vector<CkptEval> ckpt_eval;
        std::vector<HostCkptAccum> ckpt_host_accum;
        std::vector<SwaCkptRoute> ckpt_swa_route;

        std::vector<std::uint32_t> visited_bnodes;
        std::vector<std::uint32_t> eval_ckpts;
        std::vector<std::uint32_t> chain;
        std::vector<std::uint32_t> bfs_q;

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
                ckpt_eval.resize(nc);
                ckpt_host_accum.resize(nc);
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
                if (ckpt_swa_route.size() < nc) {
                    ckpt_swa_route.resize(nc);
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
    std::vector<std::vector<std::uint64_t>> swa_host_mask;       // strict published kBitHost (excludes promise)
    std::vector<std::vector<std::uint64_t>> swa_ram_mask;        // host || promise
    std::vector<std::vector<std::uint64_t>> swa_pub_disk_mask;   // host || disk (excludes promise)
    std::vector<std::vector<std::uint64_t>> swa_disk_mask;       // host || promise || disk
    std::vector<std::vector<std::uint64_t>> swa_disk_only_mask;  // strict kBitDisk
    double device_watermark{0.0};
    double host_watermark{0.0};
    std::uint64_t disk_route_losses{0};
    std::size_t disk_only_broken_count{0};

    explicit MirrorState(const GdsRankConfig& config) : cfg{config} {
        _assert(std::in_range<std::int32_t>(cfg.num_groups), "GdsRankConfig::num_groups exceeds int32_t");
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
        std::int64_t total_state_blocks_per_boundary = 0;
        std::int64_t total_closed_blocks_per_page = 0;
        for (std::size_t g = 0; g < cfg.num_groups; ++g) {
            _assert(cfg.group_blocks_per_boundary[g] >= 0,
                    "GdsRankConfig::group_blocks_per_boundary must be non-negative");
            if (cfg.group_is_state[g]) {
                total_state_blocks_per_boundary += cfg.group_blocks_per_boundary[g];
            } else {
                total_kv_blocks_per_boundary += cfg.group_blocks_per_boundary[g];
            }
            if (cfg.group_is_prefix_closed[g]) {
                total_closed_blocks_per_page += cfg.group_blocks_per_boundary[g];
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
        _assert(total_state_blocks_per_boundary <= std::numeric_limits<std::int16_t>::max(),
                "GdsRankWorker per-boundary State block count exceeds int16_t");
        _assert(total_closed_blocks_per_page <= std::numeric_limits<std::int16_t>::max(),
                "GdsRankWorker per-boundary closed block count exceeds int16_t");
        _assert(cfg.num_state_groups >= 0 && cfg.num_state_groups <= std::numeric_limits<std::int16_t>::max(),
                "GdsRankWorker per-boundary State block count out of int16_t range");
        closed_blocks_per_page = static_cast<std::int32_t>(total_closed_blocks_per_page);
        const std::size_t n_swa = active_swa_groups.size();
        swa_dev_mask.assign(n_swa, std::vector<std::uint64_t>(1, 0u));
        swa_host_mask.assign(n_swa, std::vector<std::uint64_t>(1, 0u));
        swa_ram_mask.assign(n_swa, std::vector<std::uint64_t>(1, 0u));
        swa_pub_disk_mask.assign(n_swa, std::vector<std::uint64_t>(1, 0u));
        swa_disk_mask.assign(n_swa, std::vector<std::uint64_t>(1, 0u));
        swa_disk_only_mask.assign(n_swa, std::vector<std::uint64_t>(1, 0u));
    }

    std::uint8_t blockMask(std::uint32_t bnode_id, std::uint32_t group_id, std::int32_t page_offset) const noexcept {
        const auto it = block_flags.find(PackedBlockKey{bnode_id, group_id, page_offset});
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
                swa_host_mask[s][id] = 0u;
                swa_ram_mask[s][id] = 0u;
                swa_pub_disk_mask[s][id] = 0u;
                swa_disk_mask[s][id] = 0u;
                swa_disk_only_mask[s][id] = 0u;
            }
        } else {
            FatalCheck(bnodes.size() < kNotInActive, "GdsRankWorker boundary node table exceeds uint32_t capacity");
            id = static_cast<std::uint32_t>(bnodes.size());
            bnodes.emplace_back();
            bnode_kv_units.emplace_back();
            bnode_cold.emplace_back();
            if (cfg.has_disk_tier) bnode_kv_costs.emplace_back();
            for (std::size_t s = 0; s < swa_dev_mask.size(); ++s) {
                swa_dev_mask[s].push_back(0u);
                swa_host_mask[s].push_back(0u);
                swa_ram_mask[s].push_back(0u);
                swa_pub_disk_mask[s].push_back(0u);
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

    bool isDiskStateBrokenSelf(std::uint32_t id) const noexcept {
        const std::uint32_t cid = bnodes[id].ckpt_id;
        return cid != kInvalidId && ckpts[cid].alive && ckpts[cid].disk_state_broken;
    }

    // Index-based OR reachability trait for `children_with_disk_state_broken`.
    struct DiskStateBrokenTrait {
        MirrorState* self;

        std::uint32_t Parent(std::uint32_t id) const noexcept { return self->bnodes[id].parent_id; }
        bool Valid(std::uint32_t id) const noexcept { return id != kInvalidId && id < self->bnodes.size(); }
        bool Self(std::uint32_t id) const noexcept { return self->isDiskStateBrokenSelf(id); }
        std::int32_t ChildCount(std::uint32_t id) const noexcept {
            return self->bnode_cold[id].children_with_disk_state_broken;
        }
        subtree_or::ChildCountChange AddChildDelta(std::uint32_t id, std::int32_t delta) const noexcept {
            std::int32_t& count = self->bnode_cold[id].children_with_disk_state_broken;
            const std::int32_t old_count = count;
            count = std::max<std::int32_t>(0, count + delta);
            return {old_count, count};
        }
    };

    bool hasDiskStateBrokenInSubtree(std::uint32_t id) const noexcept {
        if (id == kInvalidId || id >= bnodes.size()) return false;
        return isDiskStateBrokenSelf(id) || bnode_cold[id].children_with_disk_state_broken > 0;
    }

    void syncCkptDiskStateBroken(std::uint32_t cid) noexcept {
        if (cid == kInvalidId || cid >= ckpts.size()) return;
        CkptNode& c = ckpts[cid];
        const bool want = cfg.has_disk_tier && c.alive && !c.disk_only_ok && c.bnode_id != kInvalidId &&
                          bnode_cold[c.bnode_id].disk_state_blocks >= cfg.num_state_groups;
        if (c.disk_state_broken == want) return;
        const bool old_has = c.bnode_id != kInvalidId && hasDiskStateBrokenInSubtree(c.bnode_id);
        c.disk_state_broken = want;
        if (c.bnode_id != kInvalidId) {
            DiskStateBrokenTrait trait{this};
            subtree_or::PropagateFlip(trait, c.bnode_id, old_has, bnodes.size());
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
        syncCkptDiskStateBroken(cid);
    }

    void collectSubtreeCkpts(std::uint32_t root_bnode, bool only_disk_state_broken, bool only_disk_ok,
                             std::vector<std::uint32_t>& out) const {
        out.clear();
        if (root_bnode == kInvalidId || root_bnode >= bnodes.size()) return;
        if (!bnodes[root_bnode].alive || bnodes[root_bnode].ckpts_in_subtree <= 0) return;
        if (only_disk_state_broken && !hasDiskStateBrokenInSubtree(root_bnode)) return;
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
            if (only_disk_state_broken && !hasDiskStateBrokenInSubtree(u)) continue;
            if (only_disk_ok && un.ckpts_in_subtree <= bnode_cold[u].disk_only_broken_in_subtree) continue;
            if (un.ckpt_id != kInvalidId) {
                const CkptNode& c = ckpts[un.ckpt_id];
                if (c.alive) {
                    if ((!only_disk_state_broken || c.disk_state_broken) && (!only_disk_ok || c.disk_only_ok)) {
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

    struct SwaWindow {
        std::uint32_t group{0};
        std::int32_t grain{1};
        std::int32_t per_page{1};
        std::int32_t win_first{0};
        std::int32_t win_end{0};
        std::int32_t sink_end{0};
    };

    static std::uint64_t bitRangeMask(std::uint32_t off_lo, std::uint32_t width) noexcept {
        return ((width == 64) ? ~std::uint64_t{0} : ((std::uint64_t{1} << width) - 1)) << off_lo;
    }

    SwaWindow swaWindowFor(std::size_t slot, std::int32_t tokens) const noexcept {
        const std::uint32_t g = active_swa_groups[slot];
        const std::int32_t grain = cfg.group_block_granularity[g];
        const std::int32_t per_page = cfg.group_blocks_per_boundary[g];
        const std::int32_t W = cfg.group_sliding_window[g];
        const std::int32_t sink_blocks = cfg.group_sink_blocks[g];
        const std::int32_t past_end = CeilDiv(tokens, grain);
        const std::int32_t first_row = std::max(0, tokens - W + 1);
        const std::int32_t win_first = (first_row >= tokens) ? past_end : (first_row / grain);
        return SwaWindow{
            .group = g,
            .grain = grain,
            .per_page = per_page,
            .win_first = win_first,
            .win_end = past_end,
            .sink_end = std::min(sink_blocks, win_first),
        };
    }

    std::uint64_t swaMaskFor(std::size_t slot, std::uint32_t bnode_id, std::uint8_t tier_mask) const noexcept {
        if (tier_mask == kBitDevice) return swa_dev_mask[slot][bnode_id];
        if (tier_mask == kBitHost) return swa_host_mask[slot][bnode_id];
        if (tier_mask == kBitDisk) return swa_disk_only_mask[slot][bnode_id];
        if (tier_mask == (kBitHost | kBitDisk)) return swa_pub_disk_mask[slot][bnode_id];
        return (tier_mask & kBitDisk) ? swa_disk_mask[slot][bnode_id] : swa_ram_mask[slot][bnode_id];
    }

    // Returns the first missing block index in [lo, hi) on `bnode_id` (whose base block is
    // `p_base`), or `hi` if the entire range is covered by `tier_mask`.
    std::int32_t swaFirstMissingInPage(std::uint32_t bnode_id, std::size_t slot, std::int32_t p_base, std::int32_t lo,
                                       std::int32_t hi, std::uint8_t tier_mask) const noexcept {
        if (lo >= hi) return hi;
        if (swa_slot_use_bitmask[slot]) {
            const std::uint64_t req =
                bitRangeMask(static_cast<std::uint32_t>(lo - p_base), static_cast<std::uint32_t>(hi - lo));
            const std::uint64_t miss = req & ~swaMaskFor(slot, bnode_id, tier_mask);
            return (miss == 0) ? hi : (p_base + std::countr_zero(miss));
        }
        const std::uint32_t g = active_swa_groups[slot];
        for (std::int32_t blk = lo; blk < hi; ++blk) {
            if ((blockMask(bnode_id, g, blk - p_base) & tier_mask) == 0) return blk;
        }
        return hi;
    }

    bool swaTailCovered(std::uint32_t bnode_id, std::int32_t tail, std::uint8_t tier_mask) const noexcept {
        for (std::size_t s = 0; s < active_swa_groups.size(); ++s) {
            const std::uint32_t g = active_swa_groups[s];
            const std::int32_t grain = cfg.group_block_granularity[g];
            const std::int32_t W = cfg.group_sliding_window[g];
            const std::int32_t first_off = std::max(0, tail - W + 1) / grain;
            const std::int32_t end_off = CeilDiv(tail, grain);
            if (first_off >= end_off) continue;
            if (swa_slot_use_bitmask[s] && end_off <= 64) {
                const std::uint64_t req = bitRangeMask(static_cast<std::uint32_t>(first_off),
                                                       static_cast<std::uint32_t>(end_off - first_off));
                if ((swaMaskFor(s, bnode_id, tier_mask) & req) != req) return false;
            } else {
                for (std::int32_t off = first_off; off < end_off; ++off) {
                    if ((blockMask(bnode_id, g, off) & tier_mask) == 0) return false;
                }
            }
        }
        return true;
    }

    bool swaPageCovered(std::uint32_t bnode_id, std::int32_t page_start, std::int32_t tokens,
                        std::uint8_t tier_mask) const noexcept {
        for (std::size_t s = 0; s < active_swa_groups.size(); ++s) {
            const SwaWindow w = swaWindowFor(s, tokens);
            const std::int32_t p_base = page_start / w.grain;
            const std::int32_t p_end = p_base + w.per_page;
            const std::int32_t s_lo = std::max(0, p_base);
            const std::int32_t s_hi = std::min(w.sink_end, p_end);
            if (swaFirstMissingInPage(bnode_id, s, p_base, s_lo, s_hi, tier_mask) < s_hi) return false;
            const std::int32_t w_lo = std::max(w.win_first, p_base);
            const std::int32_t w_hi = std::min(w.win_end, p_end);
            if (swaFirstMissingInPage(bnode_id, s, p_base, w_lo, w_hi, tier_mask) < w_hi) return false;
        }
        return true;
    }

    bool evaluateCkptAvailable(std::uint32_t cid, bool disk_only) const {
        if (cid == kInvalidId || cid >= ckpts.size()) return false;
        const CkptNode& c = ckpts[cid];
        if (!c.alive || c.bnode_id == kInvalidId) return false;
        const std::uint32_t b = c.bnode_id;
        const BNode& bn = bnodes[b];
        const BNodeCold& bc = bnode_cold[b];

        const bool dev_state_ok = bn.dev_state_blocks >= cfg.num_state_groups;
        const bool ram_state_ok = bc.ram_union_state_blocks >= cfg.num_state_groups;
        const bool disk_state_ok = bc.any_union_state_blocks >= cfg.num_state_groups;
        if (disk_only) {
            if (!cfg.has_disk_tier || bc.disk_state_blocks < cfg.num_state_groups) return false;
        } else if (!ram_state_ok && !(cfg.has_disk_tier && disk_state_ok)) {
            return false;
        }

        const std::int32_t page = cfg.prefix_granularity;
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

        auto closed_for = [](const BNode& n, std::uint8_t tier_mask) noexcept -> std::int32_t {
            if (tier_mask == kBitDisk) return n.disk_only_closed_blocks;
            return (tier_mask & kBitDisk) ? n.disk_closed_blocks : n.ram_closed_blocks;
        };
        auto suffix_covered = [&](std::uint8_t tier_mask, std::int32_t split_tok, bool dev_tail) -> bool {
            if (full > split_tok) {
                if (path.empty()) return false;
                for (auto it = path.rbegin(); it != path.rend(); ++it) {
                    const BNode& n = bnodes[*it];
                    if (n.tail_tokens != 0 || n.boundary_tokens < page) return false;
                    const std::int32_t page_start = n.boundary_tokens - page;
                    if (n.parent_id == kInvalidId && page_start > 0 && page_start >= split_tok) return false;
                    if (page_start < split_tok) continue;
                    if (closed_blocks_per_page > 0 && closed_for(n, tier_mask) < closed_blocks_per_page) return false;
                    if (!active_swa_groups.empty() && !swaPageCovered(*it, page_start, tokens, tier_mask)) return false;
                }
            }
            if (tail > 0 && !dev_tail) {
                const std::int32_t exp_tail = expectedClosedBlocks(tail);
                if (exp_tail > 0 && closed_for(bn, tier_mask) < exp_tail) return false;
                if (!active_swa_groups.empty() && !swaTailCovered(b, tail, tier_mask)) return false;
            }
            return true;
        };

        if (disk_only) {
            return suffix_covered(kBitDisk, /*split_tok=*/0, /*dev_tail=*/false);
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
                dev_p =
                    !disc && dev_p && (closed_blocks_per_page == 0 || n.dev_closed_blocks >= closed_blocks_per_page);
                if (dev_p) split = n.boundary_tokens;
            }
            for (std::size_t s = 0; s < active_swa_groups.size(); ++s) {
                const SwaWindow w = swaWindowFor(s, tokens);
                std::int32_t first_miss = split / w.grain;
                for (auto it = path.rbegin(); it != path.rend(); ++it) {
                    const BNode& n = bnodes[*it];
                    if (n.tail_tokens != 0 || n.boundary_tokens < page) continue;
                    const std::int32_t page_start = n.boundary_tokens - page;
                    if (page_start >= split) break;
                    const std::int32_t p_base = page_start / w.grain;
                    const std::int32_t p_end = p_base + w.per_page;
                    const std::int32_t s_lo = std::max(0, p_base);
                    const std::int32_t s_hi = std::min(w.sink_end, std::min(p_end, first_miss));
                    if (s_lo < s_hi) {
                        const std::int32_t m_idx = swaFirstMissingInPage(*it, s, p_base, s_lo, s_hi, kBitDevice);
                        if (m_idx < s_hi) first_miss = std::min(first_miss, m_idx);
                    }
                    const std::int32_t w_lo = std::max(w.win_first, p_base);
                    const std::int32_t w_hi = std::min(w.win_end, std::min(p_end, first_miss));
                    if (w_lo < w_hi) {
                        const std::int32_t m_idx = swaFirstMissingInPage(*it, s, p_base, w_lo, w_hi, kBitDevice);
                        if (m_idx < w_hi) first_miss = std::min(first_miss, m_idx);
                    }
                }
                if (first_miss < split / w.grain) {
                    const std::int64_t at = std::int64_t{first_miss} * w.grain;
                    split = static_cast<std::int32_t>(at - at % page);
                }
            }
        }
        bool device_tail = (split == full);
        if (tail > 0 && device_tail) {
            const std::int32_t exp_tail = expectedClosedBlocks(tail);
            if ((exp_tail > 0 && bn.dev_closed_blocks < exp_tail) ||
                (!active_swa_groups.empty() && !swaTailCovered(b, tail, kBitDevice))) {
                device_tail = false;
            }
        }
        if (dev_state_ok && split == full && device_tail) return true;
        if (ram_state_ok && suffix_covered(kBitHost | kBitPromise, split, device_tail)) return true;
        return cfg.has_disk_tier && disk_state_ok &&
               suffix_covered(kBitHost | kBitPromise | kBitDisk, split, device_tail);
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
                const bool sub_has_state_broken = hasDiskStateBrokenInSubtree(id);
                if (old_parent != kInvalidId) {
                    addSubtreeCkpts(old_parent, -sub_ckpts);
                    addSubtreeDiskBroken(old_parent, -sub_broken);
                    if (sub_has_state_broken) {
                        DiskStateBrokenTrait trait{this};
                        subtree_or::PropagateChildLinkChange(trait, old_parent, -1, bnodes.size());
                    }
                    detachBNodeParent(id);
                }
                if (new_parent != kInvalidId) {
                    attachBNodeParent(id, new_parent);
                    addSubtreeCkpts(new_parent, sub_ckpts);
                    addSubtreeDiskBroken(new_parent, sub_broken);
                    if (sub_has_state_broken) {
                        DiskStateBrokenTrait trait{this};
                        subtree_or::PropagateChildLinkChange(trait, new_parent, 1, bnodes.size());
                    }
                }
                if (sub_ckpts > 0 && cfg.has_disk_tier) {
                    std::vector<std::uint32_t> sub_list;
                    collectSubtreeCkpts(id, /*only_disk_state_broken=*/false, /*only_disk_ok=*/false, sub_list);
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
                    std::vector<std::uint64_t> nh(new_bnodes.size(), 0u);
                    std::vector<std::uint64_t> nr(new_bnodes.size(), 0u);
                    std::vector<std::uint64_t> npk(new_bnodes.size(), 0u);
                    std::vector<std::uint64_t> nk(new_bnodes.size(), 0u);
                    std::vector<std::uint64_t> ndo(new_bnodes.size(), 0u);
                    for (std::uint32_t old_id = 1; old_id < bnodes.size(); ++old_id) {
                        const std::uint32_t new_id = remap[old_id];
                        if (new_id == kInvalidId) continue;
                        nd[new_id] = swa_dev_mask[s][old_id];
                        nh[new_id] = swa_host_mask[s][old_id];
                        nr[new_id] = swa_ram_mask[s][old_id];
                        npk[new_id] = swa_pub_disk_mask[s][old_id];
                        nk[new_id] = swa_disk_mask[s][old_id];
                        ndo[new_id] = swa_disk_only_mask[s][old_id];
                    }
                    swa_dev_mask[s].swap(nd);
                    swa_host_mask[s].swap(nh);
                    swa_ram_mask[s].swap(nr);
                    swa_pub_disk_mask[s].swap(npk);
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
        FatalCheck(key.page_offset >= 0 && key.page_offset < cfg.group_blocks_per_boundary[g],
                   "GdsRankWorker page_offset out of group_blocks_per_boundary range");
        const std::uint32_t bnode_id = findOrCreateBNode(key.content_hash);
        const PackedBlockKey pk{bnode_id, g, key.page_offset};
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
        const int old_pub_disk = (old_host || old_disk) ? 1 : 0;
        const int new_pub_disk = (new_host || new_disk) ? 1 : 0;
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
            if (new_host)
                swa_host_mask[s][bnode_id] |= bit_mask;
            else
                swa_host_mask[s][bnode_id] &= ~bit_mask;
            if (new_ram)
                swa_ram_mask[s][bnode_id] |= bit_mask;
            else
                swa_ram_mask[s][bnode_id] &= ~bit_mask;
            if (new_pub_disk)
                swa_pub_disk_mask[s][bnode_id] |= bit_mask;
            else
                swa_pub_disk_mask[s][bnode_id] &= ~bit_mask;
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
        const int old_dev_host_disk_union = (old_dev || old_pub_disk) ? 1 : 0;
        const int new_dev_host_disk_union = (new_dev || new_pub_disk) ? 1 : 0;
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
        const int d_pub_disk = new_pub_disk - old_pub_disk;
        const int d_any_lower = new_any_lower - old_any_lower;
        const int d_ram_union = new_ram_union - old_ram_union;
        const int d_dev_host_union = new_dev_host_union - old_dev_host_union;
        const int d_dev_host_disk_union = new_dev_host_disk_union - old_dev_host_disk_union;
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
            nc.dev_host_disk_state_blocks =
                static_cast<std::int16_t>(nc.dev_host_disk_state_blocks + d_dev_host_disk_union);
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
                if (nc.disk_only_state_cost < 1e-12) nc.disk_only_state_cost = 0.0;
            }
            if (d_disk < 0 && n.ckpt_id != kInvalidId) {
                syncCkptDiskStateBroken(n.ckpt_id);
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
                n.pub_disk_closed_blocks = static_cast<std::int16_t>(n.pub_disk_closed_blocks + d_pub_disk);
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
                if (kc.disk_only_kv_cost < 1e-12) kc.disk_only_kv_cost = 0.0;
            }
        }

        syncMemActive(bnode_id);
    }

    void applyCheckpointObserve(const PrefixMutationEvent& ev) {
        if (ckpt_by_hash.contains(ev.hash)) return;
        const std::uint32_t bnode_id = findOrCreateBNode(ev.hash);
        std::uint32_t cid = kInvalidId;
        if (!free_ckpts.empty()) {
            cid = free_ckpts.back();
            free_ckpts.pop_back();
            ckpts[cid] = CkptNode{};
        } else {
            FatalCheck(ckpts.size() < kNotInActive, "GdsRankWorker checkpoint table exceeds uint32_t capacity");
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
        syncCkptDiskStateBroken(cid);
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
        const bool had_state_broken_sub =
            c.disk_state_broken && bnode_id != kInvalidId && hasDiskStateBrokenInSubtree(bnode_id);
        c.disk_state_broken = false;
        if (had_state_broken_sub) {
            DiskStateBrokenTrait trait{this};
            subtree_or::PropagateFlip(trait, bnode_id, /*old_has=*/true, bnodes.size());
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

    void applyCheckpointStamp(const PrefixMutationEvent& ev) {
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
            swa_host_mask[s].assign(1, 0u);
            swa_ram_mask[s].assign(1, 0u);
            swa_pub_disk_mask[s].assign(1, 0u);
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
    // Self-contained snapshot pipeline operating on MirrorState's reusable scratch buffers.
    class SnapshotBuilder {
    public:
        SnapshotBuilder(const MirrorState& m, std::uint64_t epoch, bool force_full_tree)
            : m_{m},
              cfg_{m.cfg},
              sc_{m.scratch},
              snap_{std::make_shared<GdsRankSnapshot>()},
              nb_{m.bnodes.size()},
              nc_{m.ckpts.size()},
              page_{cfg_.prefix_granularity},
              num_swa_{m.active_swa_groups.size()},
              has_swa_{num_swa_ > 0},
              force_full_tree_{force_full_tree} {
            snap_->epoch = epoch;
            snap_->total_checkpoints = m_.ckpt_by_hash.size();
            snap_->total_boundary_nodes = m_.bnode_by_hash.size();
            snap_->bnode_table_size = nb_;
            snap_->device_indexed_blocks = m_.device_indexed_blocks;
            snap_->host_indexed_blocks = m_.host_indexed_blocks;
            sc_.Prepare(nb_, nc_, num_swa_, cfg_.has_disk_tier);
            cur_gen_ = sc_.gen;
        }

        std::shared_ptr<GdsRankSnapshot> Build() {
            collectActiveNodes();
            collectEvalCheckpoints();
            evaluateCheckpoints();
            propagateSubtreeUsage();
            accumulateHostSegments();
            scoreCheckpoints();
            collectOrphansAndUnused();
            sortSnapshotQueues();
            return std::move(snap_);
        }

    private:
        using NodeScratch = MirrorState::NodeScratch;
        using SwaNodeScratch = MirrorState::SwaNodeScratch;
        using SegmentAccum = MirrorState::SegmentAccum;
        using CkptEval = MirrorState::CkptEval;
        using HostCkptAccum = MirrorState::HostCkptAccum;
        using SwaCkptRoute = MirrorState::SwaCkptRoute;

        struct OrphanEntry {
            bool demoted;
            std::int32_t depth;
            ContentHash hash;
        };

        static void updateSwaMissingBits(std::uint64_t miss, std::int32_t base_block, std::int32_t per_page,
                                         std::int32_t sink_blocks, std::int32_t& last_missing,
                                         std::int32_t& sink_last_missing) noexcept {
            if (miss == 0) return;
            last_missing = base_block + (63 - std::countl_zero(miss));
            if (base_block < sink_blocks) {
                const std::int32_t cap = std::min(per_page, sink_blocks - base_block);
                const std::uint64_t m_sink = miss & MirrorState::bitRangeMask(0, static_cast<std::uint32_t>(cap));
                if (m_sink != 0) {
                    sink_last_missing = base_block + (63 - std::countl_zero(m_sink));
                }
            }
        }

        template <typename T, typename GetPrefix>
        T sumSwaSuffix(std::uint32_t cid, const CkptNode& c, const BNode& bn, T tail_val,
                       GetPrefix&& get_prefix) const noexcept {
            T total{0};
            std::uint32_t full_b = c.bnode_id;
            if (bn.tail_tokens > 0) {
                if (!sc_.ckpt_swa_route[cid].device_tail) total += tail_val;
                full_b = bn.parent_id;
            }
            const std::int32_t full_tok = c.tokens - (c.tokens % page_);
            if (full_tok > sc_.ckpt_swa_route[cid].split_tokens && full_b != kInvalidId) {
                const std::uint32_t stop_b = sc_.ckpt_swa_route[cid].split_stop_node;
                total += get_prefix(sc_.disk_prefix[full_b]) -
                         (stop_b != kInvalidId ? get_prefix(sc_.disk_prefix[stop_b]) : T{0});
            }
            return total;
        }

        // --- Pass 1: Top-down route prefix & SWA state along BoundaryTree ---
        void updateSwaNodeScratch(std::uint32_t b, std::uint32_t p, const BNode& n, NodeScratch& nb_sc,
                                  bool host_ready_here, bool ram_here, bool pub_disk_here, bool disk_here) {
            auto& ns = sc_.nodes;
            auto& swa_sc = sc_.swa;
            if (cfg_.has_disk_tier) {
                auto& dp_b = sc_.disk_prefix[b];
                const bool full_page = (n.tail_tokens == 0);
                dp_b.disk_cost = (p == kInvalidId ? 0.0 : sc_.disk_prefix[p].disk_cost) +
                                 (full_page ? m_.bnode_kv_costs[b].disk_only_kv_cost : 0.0);
                dp_b.dirty_blocks =
                    (p == kInvalidId ? 0 : sc_.disk_prefix[p].dirty_blocks) + (full_page ? n.host_kv_dirty_blocks : 0);
            }
            if (n.tail_tokens != 0 || n.boundary_tokens < page_) {
                if (p != kInvalidId) {
                    nb_sc.closed_dev_split = ns[p].closed_dev_split;
                    nb_sc.closed_dev_split_node = ns[p].closed_dev_split_node;
                    nb_sc.closed_last_missing_host = ns[p].closed_last_missing_host;
                    nb_sc.closed_last_missing_ram = ns[p].closed_last_missing_ram;
                    nb_sc.closed_last_missing_pub_disk = ns[p].closed_last_missing_pub_disk;
                    nb_sc.closed_last_missing_disk = ns[p].closed_last_missing_disk;
                    for (std::size_t s = 0; s < num_swa_; ++s) swa_sc[s][b] = swa_sc[s][p];
                } else {
                    nb_sc.closed_dev_split = 0;
                    nb_sc.closed_dev_split_node = kInvalidId;
                    nb_sc.closed_last_missing_host = -1;
                    nb_sc.closed_last_missing_ram = -1;
                    nb_sc.closed_last_missing_pub_disk = -1;
                    nb_sc.closed_last_missing_disk = -1;
                    for (std::size_t s = 0; s < num_swa_; ++s) {
                        swa_sc[s][b] = SwaNodeScratch{
                            -1, -1, -1, -1, -1, cfg_.group_sink_blocks[m_.active_swa_groups[s]], -1, -1, -1, -1};
                    }
                }
                return;
            }

            const std::int32_t page_start = n.boundary_tokens - page_;
            const bool disconnected_root = (p == kInvalidId && page_start > 0);
            nb_sc.closed_dev_split = (!disconnected_root && nb_sc.dev_prefix_ok)
                                         ? n.boundary_tokens
                                         : ((p == kInvalidId || disconnected_root) ? 0 : ns[p].closed_dev_split);
            nb_sc.closed_dev_split_node =
                (!disconnected_root && nb_sc.dev_prefix_ok)
                    ? b
                    : ((p == kInvalidId || disconnected_root) ? kInvalidId : ns[p].closed_dev_split_node);
            nb_sc.closed_last_missing_host =
                disconnected_root
                    ? page_start
                    : (host_ready_here ? (p == kInvalidId ? -1 : ns[p].closed_last_missing_host) : page_start);
            nb_sc.closed_last_missing_ram =
                disconnected_root ? page_start
                                  : (ram_here ? (p == kInvalidId ? -1 : ns[p].closed_last_missing_ram) : page_start);
            nb_sc.closed_last_missing_pub_disk =
                disconnected_root
                    ? page_start
                    : (pub_disk_here ? (p == kInvalidId ? -1 : ns[p].closed_last_missing_pub_disk) : page_start);
            nb_sc.closed_last_missing_disk =
                disconnected_root ? page_start
                                  : (disk_here ? (p == kInvalidId ? -1 : ns[p].closed_last_missing_disk) : page_start);

            for (std::size_t s = 0; s < num_swa_; ++s) {
                const std::uint32_t g = m_.active_swa_groups[s];
                const std::int32_t grain = cfg_.group_block_granularity[g];
                const std::int32_t per_page = cfg_.group_blocks_per_boundary[g];
                const std::int32_t sink_blocks = cfg_.group_sink_blocks[g];
                const std::int32_t base_block = page_start / grain;

                SwaNodeScratch st =
                    (p == kInvalidId) ? SwaNodeScratch{-1, -1, -1, -1, -1, sink_blocks, -1, -1, -1, -1} : swa_sc[s][p];
                if (disconnected_root) {
                    st.last_missing_dev = base_block - 1;
                    st.last_missing_host = base_block - 1;
                    st.last_missing_ram = base_block - 1;
                    st.last_missing_pub_disk = base_block - 1;
                    st.last_missing_disk = base_block - 1;
                    if (sink_blocks > 0) {
                        st.sink_first_missing_dev = 0;
                        const std::int32_t sink_miss = std::min(sink_blocks, base_block) - 1;
                        st.sink_last_missing_host = sink_miss;
                        st.sink_last_missing_ram = sink_miss;
                        st.sink_last_missing_pub_disk = sink_miss;
                        st.sink_last_missing_disk = sink_miss;
                    }
                }

                if (m_.swa_slot_use_bitmask[s]) {
                    const std::uint64_t full_mask = MirrorState::bitRangeMask(0, static_cast<std::uint32_t>(per_page));
                    const std::uint64_t miss_dev = full_mask & ~m_.swa_dev_mask[s][b];
                    if (miss_dev != 0) {
                        st.last_missing_dev = base_block + (63 - std::countl_zero(miss_dev));
                        if (base_block < sink_blocks) {
                            const std::int32_t first_blk = base_block + std::countr_zero(miss_dev);
                            if (first_blk < sink_blocks) {
                                st.sink_first_missing_dev = std::min(st.sink_first_missing_dev, first_blk);
                            }
                        }
                    }
                    updateSwaMissingBits(full_mask & ~m_.swa_host_mask[s][b], base_block, per_page, sink_blocks,
                                         st.last_missing_host, st.sink_last_missing_host);
                    updateSwaMissingBits(full_mask & ~m_.swa_ram_mask[s][b], base_block, per_page, sink_blocks,
                                         st.last_missing_ram, st.sink_last_missing_ram);
                    updateSwaMissingBits(full_mask & ~m_.swa_pub_disk_mask[s][b], base_block, per_page, sink_blocks,
                                         st.last_missing_pub_disk, st.sink_last_missing_pub_disk);
                    updateSwaMissingBits(full_mask & ~m_.swa_disk_mask[s][b], base_block, per_page, sink_blocks,
                                         st.last_missing_disk, st.sink_last_missing_disk);
                } else {
                    for (std::int32_t off = 0; off < per_page; ++off) {
                        const std::int32_t blk = base_block + off;
                        const std::uint8_t mask = m_.blockMask(b, g, off);
                        if ((mask & kBitDevice) == 0) {
                            st.last_missing_dev = blk;
                            if (blk < sink_blocks) st.sink_first_missing_dev = std::min(st.sink_first_missing_dev, blk);
                        }
                        if ((mask & kBitHost) == 0) {
                            st.last_missing_host = blk;
                            if (blk < sink_blocks) st.sink_last_missing_host = blk;
                        }
                        if ((mask & (kBitHost | kBitPromise)) == 0) {
                            st.last_missing_ram = blk;
                            if (blk < sink_blocks) st.sink_last_missing_ram = blk;
                        }
                        if ((mask & (kBitHost | kBitDisk)) == 0) {
                            st.last_missing_pub_disk = blk;
                            if (blk < sink_blocks) st.sink_last_missing_pub_disk = blk;
                        }
                        if ((mask & (kBitHost | kBitPromise | kBitDisk)) == 0) {
                            st.last_missing_disk = blk;
                            if (blk < sink_blocks) st.sink_last_missing_disk = blk;
                        }
                    }
                }
                swa_sc[s][b] = st;
            }
        }

        void visitBNodeChain(std::uint32_t start_id) {
            auto& ns = sc_.nodes;
            if (!m_.bnodes[start_id].alive || ns[start_id].vis_gen == cur_gen_) return;
            auto& chain = sc_.chain;
            chain.clear();
            for (std::uint32_t cur = start_id; cur != kInvalidId && ns[cur].vis_gen != cur_gen_;
                 cur = m_.bnodes[cur].parent_id) {
                ns[cur].vis_gen = cur_gen_;
                chain.push_back(cur);
            }
            for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
                const std::uint32_t b = *it;
                sc_.visited_bnodes.push_back(b);
                const BNode& n = m_.bnodes[b];
                auto& nb_sc = ns[b];
                const std::uint32_t p = n.parent_id;
                const std::int32_t exp_closed = m_.expectedClosedBlocks(n.tail_tokens);
                const bool parent_dev = (p == kInvalidId) || (ns[p].dev_prefix_ok != 0);
                const bool parent_host_ready = (p == kInvalidId) || (ns[p].host_ready_prefix_ok != 0);
                const bool parent_ram = (p == kInvalidId) || (ns[p].ram_prefix_ok != 0);
                const bool parent_pub_disk = (p == kInvalidId) || (ns[p].pub_disk_prefix_ok != 0);
                const bool parent_disk = (p == kInvalidId) || (ns[p].disk_prefix_ok != 0);

                const bool dev_here = (exp_closed == 0) || (n.dev_closed_blocks >= exp_closed);
                const bool host_ready_here = (exp_closed == 0) || (n.host_closed_blocks >= exp_closed);
                const bool ram_here = (exp_closed == 0) || (n.ram_closed_blocks >= exp_closed);
                const bool pub_disk_here = (exp_closed == 0) || (n.pub_disk_closed_blocks >= exp_closed);
                const bool disk_here = (exp_closed == 0) || (n.disk_closed_blocks >= exp_closed);

                nb_sc.dev_prefix_ok = (parent_dev && dev_here) ? 1 : 0;
                nb_sc.has_dev_in_ancestors =
                    (n.dev_kv_blocks > 0 || (p != kInvalidId && ns[p].has_dev_in_ancestors != 0)) ? 1 : 0;
                nb_sc.host_ready_prefix_ok = (nb_sc.dev_prefix_ok || (parent_host_ready && host_ready_here)) ? 1 : 0;
                nb_sc.ram_prefix_ok = (nb_sc.dev_prefix_ok || (parent_ram && ram_here)) ? 1 : 0;
                nb_sc.pub_disk_prefix_ok = (nb_sc.host_ready_prefix_ok || (parent_pub_disk && pub_disk_here)) ? 1 : 0;
                nb_sc.disk_prefix_ok = (nb_sc.ram_prefix_ok || (parent_disk && disk_here)) ? 1 : 0;

                // Fused Pass 2c initialization while `nb_sc` and `n` are hot in L1 cache.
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
                if (p != kInvalidId) ++ns[p].remaining_children;

                if (!has_swa_) {
                    if (cfg_.has_disk_tier) {
                        auto& dp_b = sc_.disk_prefix[b];
                        if (nb_sc.ram_prefix_ok) {
                            dp_b.disk_cost = 0.0;
                        } else if (nb_sc.disk_prefix_ok) {
                            dp_b.disk_cost = ((p == kInvalidId) ? 0.0 : sc_.disk_prefix[p].disk_cost) +
                                             m_.bnode_kv_costs[b].disk_only_kv_cost;
                        } else {
                            dp_b.disk_cost = std::numeric_limits<double>::infinity();
                        }
                        dp_b.dirty_blocks =
                            nb_sc.dev_prefix_ok
                                ? 0
                                : (((p == kInvalidId) ? 0 : sc_.disk_prefix[p].dirty_blocks) + n.host_kv_dirty_blocks);
                    }
                } else {
                    updateSwaNodeScratch(b, p, n, nb_sc, host_ready_here, ram_here, pub_disk_here, disk_here);
                }
            }
        }

        bool isInInitForest(std::uint32_t id) const noexcept {
            return sc_.nodes[id].vis_gen == cur_gen_ && sc_.nodes[id].in_init_forest != 0;
        }

        bool hasSwaAmbigHost(std::uint32_t b, const BNode& bn, const NodeScratch& nb_sc) const noexcept {
            if (!has_swa_ || !cfg_.has_host_tier || bn.host_kv_blocks == 0 || !nb_sc.dev_prefix_ok) return false;
            for (std::size_t s = 0; s < num_swa_; ++s) {
                const std::uint32_t g = m_.active_swa_groups[s];
                const auto& st = sc_.swa[s][b];
                if (st.sink_first_missing_dev < cfg_.group_sink_blocks[g]) continue;
                if (st.last_missing_dev >= 0) {
                    const std::int64_t end_tok =
                        std::int64_t{st.last_missing_dev + 1} * cfg_.group_block_granularity[g] +
                        cfg_.group_sliding_window[g] - 1;
                    if (bn.boundary_tokens < end_tok) return true;
                }
            }
            return false;
        }

        void expandSubtreeBfs(std::uint32_t root_b, bool stop_at_first_ckpt) {
            auto& q = sc_.bfs_q;
            q.clear();
            auto enqueue_children = [&](std::uint32_t parent_b) {
                for (std::uint32_t ch = m_.bnode_cold[parent_b].first_child_bnode; ch != kInvalidId;
                     ch = m_.bnode_cold[ch].next_sibling_bnode) {
                    if (m_.bnodes[ch].alive && m_.bnodes[ch].ckpts_in_subtree > 0 &&
                        sc_.nodes[ch].vis_gen != cur_gen_) {
                        q.push_back(ch);
                    }
                }
            };
            enqueue_children(root_b);
            for (std::size_t head = 0; head < q.size(); ++head) {
                const std::uint32_t u = q[head];
                if (m_.bnodes[u].ckpt_id != kInvalidId) {
                    visitBNodeChain(u);
                    if (stop_at_first_ckpt) continue;
                }
                enqueue_children(u);
            }
        }

        void expandSoleDiskOwner(std::uint32_t b) {
            std::int32_t unvis_avail = 0;
            std::uint32_t ch_only = kInvalidId;
            for (std::uint32_t ch = m_.bnode_cold[b].first_child_bnode; ch != kInvalidId;
                 ch = m_.bnode_cold[ch].next_sibling_bnode) {
                if (!m_.bnodes[ch].alive || isInInitForest(ch)) continue;
                const std::int32_t avail =
                    m_.bnodes[ch].ckpts_in_subtree - m_.bnode_cold[ch].disk_only_broken_in_subtree;
                if (avail > 0) {
                    unvis_avail += avail;
                    ch_only = ch;
                    if (unvis_avail > 1) return;
                }
            }
            if (unvis_avail != 1 || ch_only == kInvalidId) return;
            std::uint32_t u = ch_only;
            std::size_t guard = 0;
            while (u != kInvalidId && guard++ < nb_) {
                const std::uint32_t cid = m_.bnodes[u].ckpt_id;
                if (cid != kInvalidId && m_.ckpts[cid].alive && m_.ckpts[cid].disk_only_ok) {
                    visitBNodeChain(u);
                    return;
                }
                std::uint32_t next = kInvalidId;
                for (std::uint32_t ch = m_.bnode_cold[u].first_child_bnode; ch != kInvalidId;
                     ch = m_.bnode_cold[ch].next_sibling_bnode) {
                    if (m_.bnodes[ch].alive &&
                        (m_.bnodes[ch].ckpts_in_subtree - m_.bnode_cold[ch].disk_only_broken_in_subtree) > 0) {
                        next = ch;
                        break;
                    }
                }
                u = next;
            }
        }

        // Unified O(N_mem) Disk-frontier expansion: pull in pure-Disk checkpoints directly coupled
        // to memory-bearing ancestors (memory-only KV, unblocked Device KV, or sole Disk owner of
        // clean Host KV) so production ranking matches full-tree evaluation without scanning TB Disk.
        void expandDiskFrontier() {
            auto& ns = sc_.nodes;
            const std::size_t init_visited_n = sc_.visited_bnodes.size();
            for (std::size_t i = init_visited_n; i > 0; --i) {
                const std::uint32_t b = sc_.visited_bnodes[i - 1];
                ns[b].in_init_forest = 1;
                const std::uint32_t p = m_.bnodes[b].parent_id;
                if (p != kInvalidId && ns[p].vis_gen == cur_gen_) {
                    ns[p].init_live_dev_desc += ns[b].is_live_dev_node + ns[b].init_live_dev_desc;
                }
            }
            for (std::size_t i = 0; i < init_visited_n; ++i) {
                const std::uint32_t b = sc_.visited_bnodes[i];
                const BNode& bn = m_.bnodes[b];
                auto& nb_sc = ns[b];
                const std::uint32_t p = bn.parent_id;
                nb_sc.anc_mem_only_kv = (bn.mem_only_kv_blocks > 0 || hasSwaAmbigHost(b, bn, nb_sc) ||
                                         (p != kInvalidId && ns[p].anc_mem_only_kv != 0))
                                            ? 1
                                            : 0;
                nb_sc.unblocked_dev_anc = (bn.ckpt_id == kInvalidId && nb_sc.init_live_dev_desc == 0 &&
                                           (bn.dev_kv_blocks > 0 || (p != kInvalidId && ns[p].unblocked_dev_anc != 0)))
                                              ? 1
                                              : 0;
                nb_sc.has_host_kv_anc =
                    (cfg_.has_host_tier && (bn.host_kv_blocks > 0 || (p != kInvalidId && ns[p].has_host_kv_anc != 0)))
                        ? 1
                        : 0;
            }
            for (std::size_t i = 0; i < init_visited_n; ++i) {
                const std::uint32_t b = sc_.visited_bnodes[i];
                if (m_.bnodes[b].ckpts_in_subtree <= 0) continue;
                if (ns[b].anc_mem_only_kv != 0) {
                    expandSubtreeBfs(b, /*stop_at_first_ckpt=*/false);
                    continue;
                }
                if (ns[b].unblocked_dev_anc != 0) {
                    expandSubtreeBfs(b, /*stop_at_first_ckpt=*/true);
                }
                if (ns[b].has_host_kv_anc != 0) {
                    expandSoleDiskOwner(b);
                }
            }
        }

        void collectActiveNodes() {
            if (force_full_tree_) {
                for (std::uint32_t id = 1; id < nb_; ++id) visitBNodeChain(id);
                return;
            }
            for (const std::uint32_t id : m_.active_mem_bnodes) visitBNodeChain(id);
            expandDiskFrontier();
        }

        // --- Pass 2a & 2b: Gather evaluated checkpoints & resolve route availability / Disk cost ---
        void collectEvalCheckpoints() {
            if (force_full_tree_) {
                for (std::uint32_t cid = 1; cid < nc_; ++cid) {
                    if (m_.ckpts[cid].alive && m_.ckpts[cid].bnode_id != kInvalidId) {
                        sc_.ckpt_eval_gen[cid] = cur_gen_;
                        sc_.eval_ckpts.push_back(cid);
                    }
                }
                return;
            }
            for (const std::uint32_t b : sc_.visited_bnodes) {
                const std::uint32_t cid = m_.bnodes[b].ckpt_id;
                if (cid != kInvalidId && m_.ckpts[cid].alive && sc_.ckpt_eval_gen[cid] != cur_gen_) {
                    sc_.ckpt_eval_gen[cid] = cur_gen_;
                    sc_.eval_ckpts.push_back(cid);
                }
            }
            // Pull in logical parent checkpoints along CheckpointTree (e.g., Disk-only tail
            // ancestors that are siblings in BoundaryTree) for exact fallback_tokens & benefit.
            for (std::size_t idx = 0; idx < sc_.eval_ckpts.size(); ++idx) {
                std::uint32_t p = m_.ckpts[sc_.eval_ckpts[idx]].parent_ckpt_id;
                std::size_t guard = 0;
                while (p != kInvalidId && guard++ < nc_) {
                    const CkptNode& pc = m_.ckpts[p];
                    if (!pc.alive || pc.bnode_id == kInvalidId) {
                        p = pc.parent_ckpt_id;
                        continue;
                    }
                    if (sc_.ckpt_eval_gen[p] == cur_gen_) break;
                    visitBNodeChain(pc.bnode_id);
                    sc_.ckpt_eval_gen[p] = cur_gen_;
                    sc_.eval_ckpts.push_back(p);
                    break;
                }
            }
        }

        // mode: 0 = published Host only (ready), 1 = Host|Promise (ram), 2 = Host|Promise|Disk,
        //       3 = published Host|Disk (excludes Promise)
        bool swaSuffixCovered(const CkptNode& c, const BNode& bn, std::uint32_t full_bnode, std::int32_t full,
                              std::int32_t tail, std::int32_t split, bool device_tail, int mode) const noexcept {
            if (full > split) {
                if (full_bnode == kInvalidId) return false;
                const auto& full_ns = sc_.nodes[full_bnode];
                const std::int32_t closed_miss = (mode == 0)   ? full_ns.closed_last_missing_host
                                                 : (mode == 1) ? full_ns.closed_last_missing_ram
                                                 : (mode == 3) ? full_ns.closed_last_missing_pub_disk
                                                               : full_ns.closed_last_missing_disk;
                if (closed_miss >= split) return false;
                for (std::size_t s = 0; s < num_swa_; ++s) {
                    const MirrorState::SwaWindow w = m_.swaWindowFor(s, c.tokens);
                    const std::int32_t split_blk = split / w.grain;
                    const std::int32_t full_blk = full / w.grain;
                    const SwaNodeScratch& full_swa = sc_.swa[s][full_bnode];

                    if (split_blk < std::min(w.sink_end, full_blk)) {
                        const std::int32_t s_miss = (mode == 0)   ? full_swa.sink_last_missing_host
                                                    : (mode == 1) ? full_swa.sink_last_missing_ram
                                                    : (mode == 3) ? full_swa.sink_last_missing_pub_disk
                                                                  : full_swa.sink_last_missing_disk;
                        if (s_miss >= split_blk) return false;
                    }
                    const std::int32_t w_lo = std::max(w.win_first, split_blk);
                    if (w_lo < std::min(w.win_end, full_blk)) {
                        const std::int32_t w_miss = (mode == 0)   ? full_swa.last_missing_host
                                                    : (mode == 1) ? full_swa.last_missing_ram
                                                    : (mode == 3) ? full_swa.last_missing_pub_disk
                                                                  : full_swa.last_missing_disk;
                        if (w_miss >= w_lo) return false;
                    }
                }
            }
            if (tail > 0 && !device_tail) {
                const std::int32_t exp_tail_closed = m_.expectedClosedBlocks(tail);
                const std::int32_t have_closed = (mode == 0)   ? bn.host_closed_blocks
                                                 : (mode == 1) ? bn.ram_closed_blocks
                                                 : (mode == 3) ? bn.pub_disk_closed_blocks
                                                               : bn.disk_closed_blocks;
                if (exp_tail_closed > 0 && have_closed < exp_tail_closed) return false;
                const std::uint8_t tier_mask =
                    (mode == 0)
                        ? kBitHost
                        : ((mode == 1) ? (kBitHost | kBitPromise)
                                       : ((mode == 3) ? (kBitHost | kBitDisk) : (kBitHost | kBitPromise | kBitDisk)));
                if (!m_.swaTailCovered(c.bnode_id, tail, tier_mask)) return false;
            }
            return true;
        }

        void evaluateSwaRoute(std::uint32_t cid, const CkptNode& c, const BNode& bn, bool dev_state_ok,
                              bool ready_state_ok, bool ram_state_ok, bool pub_disk_state_ok, bool disk_state_ok,
                              bool& dev_ok, bool& ready_ok, bool& ram_ok, bool& pub_disk_ok, bool& disk_ok) {
            const std::int32_t tail = c.tokens % page_;
            const std::int32_t full = c.tokens - tail;
            const std::uint32_t full_bnode = (tail == 0) ? c.bnode_id : bn.parent_id;

            std::int32_t split = (full == 0 || full_bnode == kInvalidId) ? 0 : sc_.nodes[full_bnode].closed_dev_split;
            for (std::size_t s = 0; s < num_swa_; ++s) {
                if (full_bnode == kInvalidId) continue;
                const MirrorState::SwaWindow w = m_.swaWindowFor(s, c.tokens);
                const SwaNodeScratch& full_swa = sc_.swa[s][full_bnode];
                const std::int32_t s_end = std::min(w.sink_end, split / w.grain);
                if (s_end > 0 && full_swa.sink_first_missing_dev < s_end) {
                    const std::int64_t at = std::int64_t{full_swa.sink_first_missing_dev} * w.grain;
                    split = static_cast<std::int32_t>(at - at % page_);
                }
                const std::int32_t w_end = std::min(w.win_end, split / w.grain);
                if (w.win_first < w_end && full_swa.last_missing_dev >= w.win_first) {
                    std::int32_t first_miss = w_end;
                    std::size_t guard = 0;
                    for (std::uint32_t cur = full_bnode; cur != kInvalidId && guard++ < nb_;
                         cur = m_.bnodes[cur].parent_id) {
                        const BNode& pn = m_.bnodes[cur];
                        if (pn.tail_tokens != 0 || pn.boundary_tokens < page_) break;
                        const std::int32_t p_base = (pn.boundary_tokens - page_) / w.grain;
                        const std::int32_t p_end = p_base + w.per_page;
                        if (p_end <= w.win_first) break;
                        if (p_base < w_end) {
                            const std::int32_t lo = std::max(w.win_first, p_base);
                            const std::int32_t hi = std::min(w_end, p_end);
                            if (lo < hi) {
                                const std::int32_t m_idx = m_.swaFirstMissingInPage(cur, s, p_base, lo, hi, kBitDevice);
                                if (m_idx < hi) first_miss = std::min(first_miss, m_idx);
                            }
                        }
                    }
                    if (first_miss < w_end) {
                        const std::int64_t at = std::int64_t{first_miss} * w.grain;
                        split = static_cast<std::int32_t>(at - at % page_);
                    }
                }
            }

            bool device_tail = (split == full);
            if (tail > 0 && device_tail) {
                const std::int32_t exp_tail_closed = m_.expectedClosedBlocks(tail);
                if ((exp_tail_closed > 0 && bn.dev_closed_blocks < exp_tail_closed) ||
                    !m_.swaTailCovered(c.bnode_id, tail, kBitDevice)) {
                    device_tail = false;
                }
            }

            std::uint32_t stop_node = kInvalidId;
            if (split > 0 && full_bnode != kInvalidId) {
                stop_node = sc_.nodes[full_bnode].closed_dev_split_node;
                std::size_t guard = 0;
                while (stop_node != kInvalidId && m_.bnodes[stop_node].boundary_tokens > split && guard++ < nb_) {
                    stop_node = m_.bnodes[stop_node].parent_id;
                }
            }
            sc_.ckpt_swa_route[cid] =
                SwaCkptRoute{.split_tokens = split, .split_stop_node = stop_node, .device_tail = device_tail};

            dev_ok = dev_state_ok && (split == full) && device_tail;
            ready_ok = dev_ok || (ready_state_ok && swaSuffixCovered(c, bn, full_bnode, full, tail, split, device_tail,
                                                                     /*mode=*/0));
            ram_ok = ready_ok ||
                     (ram_state_ok && swaSuffixCovered(c, bn, full_bnode, full, tail, split, device_tail, /*mode=*/1));
            pub_disk_ok = !ram_ok && cfg_.has_disk_tier && pub_disk_state_ok &&
                          swaSuffixCovered(c, bn, full_bnode, full, tail, split, device_tail, /*mode=*/3);
            disk_ok = pub_disk_ok || (!ram_ok && cfg_.has_disk_tier && disk_state_ok &&
                                      swaSuffixCovered(c, bn, full_bnode, full, tail, split, device_tail, /*mode=*/2));
        }

        void evaluateCheckpoints() {
            std::size_t eval_disk_only_broken = 0;
            for (const std::uint32_t cid : sc_.eval_ckpts) {
                const CkptNode& c = m_.ckpts[cid];
                if (!c.disk_only_ok) ++eval_disk_only_broken;
                const BNode& bn = m_.bnodes[c.bnode_id];
                const BNodeCold& bc = m_.bnode_cold[c.bnode_id];
                const bool dev_state_ok = bn.dev_state_blocks >= cfg_.num_state_groups;
                const bool ready_state_ok = bc.dev_host_state_blocks >= cfg_.num_state_groups;
                const bool ram_state_ok = bc.ram_union_state_blocks >= cfg_.num_state_groups;
                const bool pub_disk_state_ok = bc.dev_host_disk_state_blocks >= cfg_.num_state_groups;
                const bool disk_state_ok = bc.any_union_state_blocks >= cfg_.num_state_groups;

                bool dev_ok = false;
                bool ready_ok = false;
                bool ram_ok = false;
                bool pub_disk_ok = false;
                bool disk_ok = false;
                if (!has_swa_) {
                    const auto& b_ns = sc_.nodes[c.bnode_id];
                    dev_ok = dev_state_ok && (b_ns.dev_prefix_ok != 0);
                    ready_ok = dev_ok || (ready_state_ok && (b_ns.host_ready_prefix_ok != 0));
                    ram_ok = ready_ok || (ram_state_ok && (b_ns.ram_prefix_ok != 0));
                    pub_disk_ok = !ram_ok && cfg_.has_disk_tier && pub_disk_state_ok && (b_ns.pub_disk_prefix_ok != 0);
                    disk_ok =
                        pub_disk_ok || (!ram_ok && cfg_.has_disk_tier && disk_state_ok && (b_ns.disk_prefix_ok != 0));
                } else {
                    evaluateSwaRoute(cid, c, bn, dev_state_ok, ready_state_ok, ram_state_ok, pub_disk_state_ok,
                                     disk_state_ok, dev_ok, ready_ok, ram_ok, pub_disk_ok, disk_ok);
                }

                const bool avail_now = (ram_ok || disk_ok);
                const bool pending_now = (!ready_ok && ram_ok) || (disk_ok && !pub_disk_ok);
                if (ready_ok) ++snap_->ready_units;
                if (dev_ok) ++snap_->device_ready_units;
                if (pending_now) ++snap_->pending_units;
                if (disk_ok) ++snap_->disk_recoverable_units;
                if (!avail_now) ++snap_->broken_units;

                double disk_cost = std::numeric_limits<double>::infinity();
                if (ram_ok) {
                    disk_cost = 0.0;
                } else if (disk_ok) {
                    if (!has_swa_) {
                        disk_cost = sc_.disk_prefix[c.bnode_id].disk_cost + bc.disk_only_state_cost;
                    } else {
                        const double kv_cost =
                            sumSwaSuffix(cid, c, bn, m_.bnode_kv_costs[c.bnode_id].disk_only_kv_cost,
                                         [](const MirrorState::DiskPrefixScratch& d) noexcept { return d.disk_cost; });
                        disk_cost = std::max(0.0, bc.disk_only_state_cost + kv_cost);
                    }
                }
                sc_.ckpt_eval[cid] = CkptEval{
                    .disk_cost = disk_cost,
                    .available = avail_now,
                    .dev_ready = dev_ok,
                    .ram_ready = ram_ok,
                };
            }

            if (!force_full_tree_ && snap_->total_checkpoints > sc_.eval_ckpts.size()) {
                const std::size_t uneval_total = snap_->total_checkpoints - sc_.eval_ckpts.size();
                const std::size_t uneval_broken =
                    (m_.disk_only_broken_count >= eval_disk_only_broken)
                        ? std::min(uneval_total, m_.disk_only_broken_count - eval_disk_only_broken)
                        : 0;
                snap_->broken_units += uneval_broken;
                snap_->disk_recoverable_units += (uneval_total - uneval_broken);
            }
            snap_->disk_route_losses = m_.disk_route_losses;
        }

        // --- Pass 2c: Single O(|visited_bnodes|) bottom-up pass for subtree counts & Host usage ---
        void propagateSubtreeUsage() {
            auto& ns = sc_.nodes;
            for (const std::uint32_t cid : sc_.eval_ckpts) {
                const CkptNode& c = m_.ckpts[cid];
                const std::uint32_t b = c.bnode_id;
                auto& nb_sc = ns[b];
                ++nb_sc.mem_ckpts_in_subtree;
                if (!c.disk_only_ok) ++nb_sc.eval_disk_only_broken_in_subtree;
                const CkptEval& ev = sc_.ckpt_eval[cid];
                if (!ev.available) continue;
                ++nb_sc.avail_ckpts_in_subtree;
                if (!ev.dev_ready) ++nb_sc.non_dev_ready_ckpts_in_subtree;
                if (!cfg_.has_host_tier || ev.dev_ready) continue;

                const BNode& bn = m_.bnodes[b];
                if (bn.dev_state_blocks < cfg_.num_state_groups) ++nb_sc.host_state_users;
                if (!has_swa_) {
                    if (!nb_sc.dev_prefix_ok) {
                        ++nb_sc.host_kv_users;
                        nb_sc.host_kv_single_owner ^= cid;
                    }
                } else {
                    std::uint32_t full_b = b;
                    if (bn.tail_tokens > 0) {
                        if (!sc_.ckpt_swa_route[cid].device_tail) {
                            ++nb_sc.host_kv_users;
                            nb_sc.host_kv_single_owner ^= cid;
                        }
                        full_b = bn.parent_id;
                    }
                    const std::int32_t full_tok = c.tokens - (c.tokens % page_);
                    const auto& swa_r = sc_.ckpt_swa_route[cid];
                    if (full_tok > swa_r.split_tokens && full_b != kInvalidId && ns[full_b].vis_gen == cur_gen_) {
                        ++ns[full_b].host_kv_diff_users;
                        ns[full_b].host_kv_diff_owner ^= cid;
                        if (swa_r.split_stop_node != kInvalidId && ns[swa_r.split_stop_node].vis_gen == cur_gen_) {
                            --ns[swa_r.split_stop_node].host_kv_diff_users;
                            ns[swa_r.split_stop_node].host_kv_diff_owner ^= cid;
                        }
                    }
                }
            }

            auto& q = sc_.bfs_q;
            q.clear();
            for (const std::uint32_t id : sc_.visited_bnodes) {
                if (ns[id].remaining_children == 0) q.push_back(id);
            }
            for (std::size_t head = 0; head < q.size(); ++head) {
                const std::uint32_t id = q[head];
                const std::uint32_t p = m_.bnodes[id].parent_id;
                if (p == kInvalidId || ns[p].vis_gen != cur_gen_) continue;
                const auto& c_sc = ns[id];
                auto& p_sc = ns[p];
                p_sc.mem_ckpts_in_subtree += c_sc.mem_ckpts_in_subtree;
                p_sc.eval_disk_only_broken_in_subtree += c_sc.eval_disk_only_broken_in_subtree;
                p_sc.avail_ckpts_in_subtree += c_sc.avail_ckpts_in_subtree;
                p_sc.non_dev_ready_ckpts_in_subtree += c_sc.non_dev_ready_ckpts_in_subtree;
                p_sc.live_dev_nodes_in_subtree += c_sc.live_dev_nodes_in_subtree;
                if (!has_swa_) {
                    if (cfg_.has_host_tier && !p_sc.dev_prefix_ok) {
                        p_sc.host_kv_users += c_sc.host_kv_users;
                        p_sc.host_kv_single_owner ^= c_sc.host_kv_single_owner;
                    }
                } else if (cfg_.has_host_tier) {
                    p_sc.host_kv_diff_users += c_sc.host_kv_diff_users;
                    p_sc.host_kv_diff_owner ^= c_sc.host_kv_diff_owner;
                }
                if (--p_sc.remaining_children == 0) q.push_back(p);
            }

            if (!(has_swa_ && cfg_.has_host_tier) && force_full_tree_) return;
            for (const std::uint32_t b : sc_.visited_bnodes) {
                auto& nb_sc = ns[b];
                if (has_swa_ && cfg_.has_host_tier && nb_sc.host_kv_diff_users > 0) {
                    nb_sc.host_kv_users += nb_sc.host_kv_diff_users;
                    nb_sc.host_kv_single_owner ^= nb_sc.host_kv_diff_owner;
                }
                if (!force_full_tree_) {
                    const std::int32_t uneval_ckpts = m_.bnodes[b].ckpts_in_subtree - nb_sc.mem_ckpts_in_subtree;
                    const std::int32_t uneval_broken_sub = std::max<std::int32_t>(
                        0, m_.bnode_cold[b].disk_only_broken_in_subtree - nb_sc.eval_disk_only_broken_in_subtree);
                    const std::int32_t uneval_avail = std::max<std::int32_t>(0, uneval_ckpts - uneval_broken_sub);
                    if (uneval_avail > 0) {
                        nb_sc.avail_ckpts_in_subtree += uneval_avail;
                        nb_sc.non_dev_ready_ckpts_in_subtree += uneval_avail;
                        if (cfg_.has_host_tier) {
                            bool missing_dev = !nb_sc.dev_prefix_ok;
                            if (!missing_dev && has_swa_) {
                                for (std::size_t s = 0; s < num_swa_; ++s) {
                                    if (sc_.swa[s][b].sink_first_missing_dev <
                                        cfg_.group_sink_blocks[m_.active_swa_groups[s]]) {
                                        missing_dev = true;
                                        break;
                                    }
                                }
                            }
                            if (missing_dev) nb_sc.host_kv_users += uneval_avail;
                        }
                    }
                }
            }
        }

        // --- Pre-Pass 3: Single bottom-up sweep over bfs_q for exclusive Host KV segments ---
        void accumulateHostSegments() {
            if (!cfg_.has_host_tier) return;
            for (const std::uint32_t cid : sc_.eval_ckpts) {
                auto& acc = sc_.ckpt_host_accum[cid];
                acc = HostCkptAccum{};
                const CkptEval& ev = sc_.ckpt_eval[cid];
                if (!ev.available || ev.dev_ready) continue;
                const CkptNode& c = m_.ckpts[cid];
                const BNode& bn = m_.bnodes[c.bnode_id];
                const BNodeCold& bc = m_.bnode_cold[c.bnode_id];
                const bool has_host_state_user =
                    (sc_.nodes[c.bnode_id].host_state_users > 0 && bn.host_state_blocks > 0);
                const bool host_state_disk_backed = cfg_.has_disk_tier && has_host_state_user &&
                                                    bc.host_state_backed_disk == bn.host_state_blocks &&
                                                    bc.disk_state_blocks >= cfg_.num_state_groups;
                if (host_state_disk_backed) {
                    acc.backed.add(bc.host_state_units, bn.host_state_blocks, bc.host_state_demoted);
                } else if (has_host_state_user) {
                    acc.unbacked.add(bc.host_state_units, bn.host_state_blocks, bc.host_state_demoted);
                }
                acc.backed_open = (cfg_.has_disk_tier && (!has_host_state_user || host_state_disk_backed)) ? 1 : 0;
            }
            for (const std::uint32_t b : sc_.bfs_q) {
                if (sc_.nodes[b].host_kv_users != 1) continue;
                const BNode& pn = m_.bnodes[b];
                if (pn.host_kv_blocks == 0) continue;
                const std::uint32_t owner = sc_.nodes[b].host_kv_single_owner;
                if (owner == 0 || owner >= nc_ || sc_.ckpt_eval_gen[owner] != cur_gen_ ||
                    !sc_.ckpt_eval[owner].available || sc_.ckpt_eval[owner].dev_ready) {
                    continue;
                }
                auto& acc = sc_.ckpt_host_accum[owner];
                const std::int64_t host_kv_units = m_.bnode_kv_units[b].host_kv_units;
                if (acc.backed_open && pn.host_kv_backed_disk == pn.host_kv_blocks) {
                    acc.backed.add(host_kv_units, pn.host_kv_blocks, pn.host_kv_demoted);
                } else {
                    acc.backed_open = 0;
                    acc.unbacked.add(host_kv_units, pn.host_kv_blocks, pn.host_kv_demoted);
                }
            }
        }

        // --- Pass 3: Unified replica-aware GDS scoring for Device & Host ---
        std::pair<double, std::int32_t> computeBenefit(std::uint32_t cid, const CkptNode& c) const noexcept {
            double without = cfg_.prefill_cost.Between(0.0, static_cast<double>(c.tokens));
            std::int32_t fallback_tokens = 0;
            std::uint32_t p = c.parent_ckpt_id;
            std::size_t guard = 0;
            while (p != kInvalidId && guard++ < nc_) {
                const CkptNode& pc = m_.ckpts[p];
                if (pc.alive && sc_.ckpt_eval_gen[p] == cur_gen_ && sc_.ckpt_eval[p].available) {
                    const double p_cost = sc_.ckpt_eval[p].disk_cost;
                    const double cand = p_cost + cfg_.prefill_cost.Between(static_cast<double>(pc.tokens),
                                                                           static_cast<double>(c.tokens));
                    if (cand < without) {
                        without = cand;
                        fallback_tokens = pc.tokens;
                    }
                    if (p_cost == 0.0 || (!cfg_.has_host_tier && sc_.ckpt_eval[p].dev_ready)) break;
                }
                p = pc.parent_ckpt_id;
            }
            const double self_disk_cost = sc_.ckpt_eval[cid].available ? sc_.ckpt_eval[cid].disk_cost : 0.0;
            return {std::max(0.0, without - self_disk_cost), fallback_tokens};
        }

        GdsRankedUnit makeUnit(std::uint32_t cid, const CkptNode& c, const BNode& bn,
                               const std::optional<ContentHash>& parent_hash, std::int32_t fallback_tokens,
                               GdsActionKind kind, bool ordinary, double unit_benefit, double size_blocks, double score,
                               bool is_host_leaf = true) const {
            const bool dev_ready = sc_.ckpt_eval[cid].dev_ready;
            return GdsRankedUnit{
                .kind = kind,
                .hash = c.hash,
                .parent_hash = parent_hash,
                .ordinary = ordinary,
                .fresh = c.fresh,
                .device_ready = dev_ready,
                .mixed_tier = !dev_ready,
                .is_host_leaf = is_host_leaf,
                .tokens = c.tokens,
                .fallback_tokens = fallback_tokens,
                .sequence = c.sequence,
                .stamp = c.stamp,
                .host_stamp = c.host_stamp,
                .benefit = unit_benefit,
                .size_blocks = size_blocks,
                .score = score,
                .depth_tokens = bn.boundary_tokens,
            };
        }

        void scoreDeviceCheckpoint(std::uint32_t cid, const CkptNode& c, const BNode& bn, const BNodeCold& bc,
                                   const std::optional<ContentHash>& parent_hash, std::int32_t fallback_tokens,
                                   double benefit) {
            const bool state_host_backed = cfg_.has_host_tier && bn.dev_state_blocks > 0 &&
                                           bc.dev_state_backed_host == bn.dev_state_blocks &&
                                           bc.host_or_promise_state_blocks >= cfg_.num_state_groups;
            const bool state_disk_backed = cfg_.has_disk_tier && !state_host_backed && bn.dev_state_blocks > 0 &&
                                           bc.dev_state_backed_disk == bn.dev_state_blocks &&
                                           bc.any_lower_state_blocks >= cfg_.num_state_groups;

            SegmentAccum hb;
            SegmentAccum db;
            SegmentAccum unbacked;
            if (state_host_backed) {
                hb.add(bc.dev_state_units, bn.dev_state_blocks, bc.dev_state_demoted);
                db.add(bc.dev_state_units, bn.dev_state_blocks, bc.dev_state_demoted);
            } else if (state_disk_backed) {
                db.add(bc.dev_state_units, bn.dev_state_blocks, bc.dev_state_demoted);
            } else {
                unbacked.add(bc.dev_state_units, bn.dev_state_blocks, bc.dev_state_demoted);
            }

            const auto& ns = sc_.nodes;
            const bool is_dev_leaf = (ns[c.bnode_id].live_dev_nodes_in_subtree - ns[c.bnode_id].is_live_dev_node) == 0;
            if (is_dev_leaf && (bn.dev_state_blocks > 0 || ns[c.bnode_id].has_dev_in_ancestors != 0)) {
                bool hb_suffix_open = cfg_.has_host_tier && (bn.dev_state_blocks == 0 || state_host_backed);
                bool db_suffix_open =
                    cfg_.has_disk_tier && (bn.dev_state_blocks == 0 || state_host_backed || state_disk_backed);
                std::uint32_t cur = c.bnode_id;
                std::uint32_t prev = kInvalidId;
                std::size_t guard = 0;
                while (cur != kInvalidId && guard++ < nb_) {
                    const BNode& pn = m_.bnodes[cur];
                    if (cur != c.bnode_id) {
                        if (pn.ckpt_id != kInvalidId) break;
                        const std::int32_t other_dev = ns[cur].live_dev_nodes_in_subtree - ns[cur].is_live_dev_node -
                                                       ns[prev].live_dev_nodes_in_subtree;
                        if (other_dev > 0) break;
                    }
                    bool page_backed = false;
                    const std::int64_t dev_kv_units = m_.bnode_kv_units[cur].dev_kv_units;
                    if (hb_suffix_open && pn.dev_kv_blocks > 0) {
                        if (pn.dev_kv_backed_host == pn.dev_kv_blocks) {
                            hb.add(dev_kv_units, pn.dev_kv_blocks, pn.dev_kv_demoted);
                            page_backed = true;
                        } else {
                            hb_suffix_open = false;
                        }
                    }
                    if (db_suffix_open && pn.dev_kv_blocks > 0) {
                        if (pn.dev_kv_backed_disk == pn.dev_kv_blocks) {
                            db.add(dev_kv_units, pn.dev_kv_blocks, pn.dev_kv_demoted);
                            page_backed = true;
                        } else {
                            db_suffix_open = false;
                        }
                    }
                    if (!page_backed && pn.dev_kv_blocks > 0 &&
                        (cfg_.write_back_evictions || pn.ckpts_in_subtree == 1)) {
                        unbacked.add(dev_kv_units, pn.dev_kv_blocks, pn.dev_kv_demoted);
                    }
                    prev = cur;
                    cur = pn.parent_id;
                }
            }

            const double dev_scale = static_cast<double>(cfg_.device_scale);
            const bool avail = sc_.ckpt_eval[cid].available;
            if (hb.units > 0) {
                const double size_blocks = static_cast<double>(hb.units) / dev_scale;
                const double eff_benefit = avail ? (benefit / cfg_.host_cost_divisor) : 0.0;
                const double score = avail ? (c.stamp + eff_benefit / size_blocks) : 0.0;
                snap_->device_ranked.push_back(makeUnit(cid, c, bn, parent_hash, fallback_tokens,
                                                        GdsActionKind::kHostBacked, hb.ordinary(), eff_benefit,
                                                        size_blocks, score));
            }
            const std::int64_t db_extra_units = std::max<std::int64_t>(0, db.units - hb.units);
            if (cfg_.has_disk_tier && db_extra_units > 0) {
                const double size_blocks = static_cast<double>(db_extra_units) / dev_scale;
                const double eff_benefit = avail ? (benefit / cfg_.disk_cost_divisor) : 0.0;
                const double score = avail ? (c.stamp + eff_benefit / size_blocks) : 0.0;
                snap_->device_ranked.push_back(makeUnit(cid, c, bn, parent_hash, fallback_tokens,
                                                        GdsActionKind::kDiskBacked, db.ordinary(), eff_benefit,
                                                        size_blocks, score));
            }
            if (unbacked.units > 0) {
                const double size_blocks = static_cast<double>(unbacked.units) / dev_scale;
                const double score = avail ? (c.stamp + benefit / size_blocks) : 0.0;
                snap_->device_ranked.push_back(makeUnit(cid, c, bn, parent_hash, fallback_tokens,
                                                        GdsActionKind::kUnbacked, unbacked.ordinary(), benefit,
                                                        size_blocks, score));
            }
        }

        void scoreHostCheckpoint(std::uint32_t cid, const CkptNode& c, const BNode& bn, const BNodeCold& bc,
                                 const std::optional<ContentHash>& parent_hash, std::int32_t fallback_tokens,
                                 double benefit) {
            if (!cfg_.has_host_tier || !sc_.ckpt_eval[cid].available || sc_.ckpt_eval[cid].dev_ready) return;
            const auto& acc = sc_.ckpt_host_accum[cid];
            const double host_scale = static_cast<double>(cfg_.host_scale);

            if (acc.backed.units > 0) {
                const double size_blocks = static_cast<double>(acc.backed.units) / host_scale;
                snap_->host_backed_ranked.push_back(
                    makeUnit(cid, c, bn, parent_hash, fallback_tokens, GdsActionKind::kHostDiskBacked,
                             acc.backed.ordinary(), benefit, size_blocks, c.host_stamp + benefit / size_blocks,
                             /*is_host_leaf=*/sc_.nodes[c.bnode_id].avail_ckpts_in_subtree <= 1));
            }
            if (acc.unbacked.units > 0) {
                const double size_blocks = static_cast<double>(acc.unbacked.units) / host_scale;
                snap_->host_ranked.push_back(makeUnit(cid, c, bn, parent_hash, fallback_tokens,
                                                      GdsActionKind::kHostLogical, acc.unbacked.ordinary(), benefit,
                                                      size_blocks, c.host_stamp + benefit / size_blocks));
            }

            if (!cfg_.has_disk_tier || benefit <= 0.0) return;
            const bool has_host_state_user = (sc_.nodes[c.bnode_id].host_state_users > 0 && bn.host_state_blocks > 0);
            std::int32_t route_dirty_blocks = has_host_state_user ? bc.host_state_dirty_blocks : 0;
            if (!has_swa_) {
                route_dirty_blocks += sc_.disk_prefix[c.bnode_id].dirty_blocks;
            } else {
                route_dirty_blocks +=
                    sumSwaSuffix(cid, c, bn, bn.host_kv_dirty_blocks,
                                 [](const MirrorState::DiskPrefixScratch& d) noexcept { return d.dirty_blocks; });
            }
            if (route_dirty_blocks > 0) {
                const std::int64_t total_excl_units = acc.backed.units + acc.unbacked.units;
                const double denom = total_excl_units > 0 ? (static_cast<double>(total_excl_units) / host_scale)
                                                          : static_cast<double>(route_dirty_blocks);
                snap_->cleaning_ranked.push_back(GdsCleaningUnit{
                    .hash = c.hash,
                    .score = c.host_stamp + benefit / denom,
                    .sequence = c.sequence,
                    .tokens = c.tokens,
                });
            }
        }

        void scoreCheckpoints() {
            const auto& score_ckpts = sc_.eval_ckpts;
            snap_->device_ranked.reserve(score_ckpts.size() * 2);
            if (cfg_.has_host_tier) {
                snap_->host_backed_ranked.reserve(score_ckpts.size());
                snap_->host_ranked.reserve(score_ckpts.size());
            }
            snap_->ckpt_meta.reserve(score_ckpts.size());

            for (const std::uint32_t cid : score_ckpts) {
                const CkptNode& c = m_.ckpts[cid];
                if (!c.alive || c.bnode_id == kInvalidId) continue;
                const BNode& bn = m_.bnodes[c.bnode_id];
                const BNodeCold& bc = m_.bnode_cold[c.bnode_id];
                const auto [benefit, fallback_tokens] = computeBenefit(cid, c);
                const std::optional<ContentHash> parent_hash =
                    (c.parent_ckpt_id != kInvalidId && m_.ckpts[c.parent_ckpt_id].alive)
                        ? std::optional<ContentHash>{m_.ckpts[c.parent_ckpt_id].hash}
                        : std::nullopt;

                snap_->ckpt_meta.emplace(c.hash, GdsRankSnapshot::CkptMeta{
                                                     .hash = c.hash,
                                                     .parent_hash = parent_hash,
                                                     .tokens = c.tokens,
                                                     .fallback_tokens = fallback_tokens,
                                                     .stamp = c.stamp,
                                                     .host_stamp = c.host_stamp,
                                                     .benefit = benefit,
                                                     .sequence = c.sequence,
                                                     .fresh = c.fresh,
                                                     .available = sc_.ckpt_eval[cid].available,
                                                     .device_ready = sc_.ckpt_eval[cid].dev_ready,
                                                 });
                scoreDeviceCheckpoint(cid, c, bn, bc, parent_hash, fallback_tokens, benefit);
                scoreHostCheckpoint(cid, c, bn, bc, parent_hash, fallback_tokens, benefit);
            }
        }

        // --- Pass 4: Device orphans & unused/redundant Host blocks ---
        void collectOrphansAndUnused() {
            std::vector<OrphanEntry> dev_orphans;
            const auto& orphan_bnodes = force_full_tree_ ? sc_.visited_bnodes : m_.active_mem_bnodes;
            for (const std::uint32_t id : orphan_bnodes) {
                const BNode& n = m_.bnodes[id];
                if (!n.alive) continue;
                if (n.ckpts_in_subtree == 0 && (n.dev_kv_blocks + n.dev_state_blocks) > 0) {
                    const bool dem = (n.dev_kv_demoted + m_.bnode_cold[id].dev_state_demoted) > 0;
                    dev_orphans.push_back({dem, n.boundary_tokens, m_.bnode_cold[id].hash});
                }
                if (!cfg_.has_host_tier) continue;
                const auto& nb_sc = sc_.nodes[id];
                const bool dead_node = (nb_sc.avail_ckpts_in_subtree == 0);
                // Under write-back, never strip shared Host KV prefixes while any non-Device-ready
                // checkpoint in the subtree still depends on them.
                const bool kv_redundant_on_dev =
                    (nb_sc.host_kv_users == 0) &&
                    (!cfg_.write_back_evictions || nb_sc.non_dev_ready_ckpts_in_subtree == 0);
                if (n.host_kv_blocks > 0 && (dead_node || kv_redundant_on_dev)) {
                    snap_->host_unused.push_back(GdsRankSnapshot::HostUnusedEntry{
                        .hash = m_.bnode_cold[id].hash,
                        .group_id = GdsRankSnapshot::kAllGroups,  // sentinel: KV groups on node
                        .depth_tokens = n.boundary_tokens,
                        .dead_orphan = dead_node,
                    });
                }
                if (n.host_state_blocks > 0 && nb_sc.host_state_users == 0) {
                    snap_->host_unused.push_back(GdsRankSnapshot::HostUnusedEntry{
                        .hash = m_.bnode_cold[id].hash,
                        .group_id = GdsRankSnapshot::kAllGroups - 1,  // sentinel: State groups on node
                        .depth_tokens = n.boundary_tokens,
                        .dead_orphan = dead_node,
                    });
                }
            }

            std::sort(dev_orphans.begin(), dev_orphans.end(), [](const OrphanEntry& a, const OrphanEntry& b) {
                if (a.demoted != b.demoted) return a.demoted > b.demoted;
                if (a.depth != b.depth) return a.depth > b.depth;
                return ContentHashLess(a.hash, b.hash);
            });
            snap_->device_orphans.reserve(dev_orphans.size());
            for (auto& o : dev_orphans) snap_->device_orphans.push_back(std::move(o.hash));
        }

        // --- Final deterministic TP8 sorting of all ranked queues ---
        void sortSnapshotQueues() {
            // Dead orphans FIRST (dead_orphan == true), then redundant Device duplicates, deepest-first.
            std::sort(snap_->host_unused.begin(), snap_->host_unused.end(),
                      [](const GdsRankSnapshot::HostUnusedEntry& a, const GdsRankSnapshot::HostUnusedEntry& b) {
                          if (a.dead_orphan != b.dead_orphan) return a.dead_orphan > b.dead_orphan;
                          if (a.depth_tokens != b.depth_tokens) return a.depth_tokens > b.depth_tokens;
                          if (a.group_id != b.group_id) return a.group_id < b.group_id;
                          return ContentHashLess(a.hash, b.hash);
                      });

            auto ranked_cmp = [](const GdsRankedUnit& a, const GdsRankedUnit& b) {
                const auto ka = std::tuple{a.ordinary, a.score, a.fresh, a.sequence, static_cast<int>(a.kind)};
                const auto kb = std::tuple{b.ordinary, b.score, b.fresh, b.sequence, static_cast<int>(b.kind)};
                if (ka != kb) return ka < kb;
                return ContentHashLess(a.hash, b.hash);
            };
            std::sort(snap_->device_ranked.begin(), snap_->device_ranked.end(), ranked_cmp);
            // Lossless Disk-backed Host offloading loses zero prefill work: rank demoted-first,
            // then superseded interior checkpoints (is_host_leaf == false) before active leaves,
            // and within each class by ascending GDS score.
            std::sort(snap_->host_backed_ranked.begin(), snap_->host_backed_ranked.end(),
                      [](const GdsRankedUnit& a, const GdsRankedUnit& b) {
                          const auto ka = std::tuple{a.ordinary, a.is_host_leaf, a.score, a.fresh, a.sequence};
                          const auto kb = std::tuple{b.ordinary, b.is_host_leaf, b.score, b.fresh, b.sequence};
                          if (ka != kb) return ka < kb;
                          return ContentHashLess(a.hash, b.hash);
                      });
            std::sort(snap_->host_ranked.begin(), snap_->host_ranked.end(), ranked_cmp);
            std::sort(snap_->cleaning_ranked.begin(), snap_->cleaning_ranked.end(), [](const auto& a, const auto& b) {
                if (a.score != b.score) return a.score < b.score;
                if (a.sequence != b.sequence) return a.sequence < b.sequence;
                return ContentHashLess(a.hash, b.hash);
            });
        }

        const MirrorState& m_;
        const GdsRankConfig& cfg_;
        MirrorState::SnapshotScratch& sc_;
        std::shared_ptr<GdsRankSnapshot> snap_;
        std::size_t nb_{0};
        std::size_t nc_{0};
        std::int32_t page_{1};
        std::size_t num_swa_{0};
        bool has_swa_{false};
        bool force_full_tree_{false};
        std::uint32_t cur_gen_{0};
    };

    std::shared_ptr<const GdsRankSnapshot> buildSnapshot(std::uint64_t epoch, bool force_full_tree) const {
        SnapshotBuilder builder{*this, epoch, force_full_tree};
        return builder.Build();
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
    std::vector<std::uint32_t> pending_disk_repair_bnodes;

    // Coalesces consecutive Disk KV registrations that may repair broken checkpoints holding
    // complete Disk State into a single deduplicated O(|touched subtree|) pass before any
    // Disk erase or BoundaryTree/checkpoint membership mutation (kCheckpointReparent only
    // updates CheckpointTree parent links and needs no barrier) so loss accounting stays
    // strictly ordered.
    auto flush_pending_disk_repairs = [&]() {
        if (pending_disk_repair_bnodes.empty()) return;
        std::unordered_set<std::uint32_t> repair_visited;
        std::vector<std::uint32_t> repair_stack;
        repair_visited.reserve(pending_disk_repair_bnodes.size() * 2);
        repair_stack.reserve(pending_disk_repair_bnodes.size());
        for (const std::uint32_t root : pending_disk_repair_bnodes) {
            if (root == kInvalidId || root >= m.bnodes.size()) continue;
            if (!m.bnodes[root].alive || !m.hasDiskStateBrokenInSubtree(root)) continue;
            if (repair_visited.insert(root).second) repair_stack.push_back(root);
        }
        pending_disk_repair_bnodes.clear();
        affected_ckpts.clear();
        std::size_t guard = 0;
        const std::size_t max_steps = m.bnodes.size();
        while (!repair_stack.empty() && guard++ < max_steps) {
            const std::uint32_t u = repair_stack.back();
            repair_stack.pop_back();
            const BNode& un = m.bnodes[u];
            if (!un.alive || !m.hasDiskStateBrokenInSubtree(u)) continue;
            if (un.ckpt_id != kInvalidId && m.ckpts[un.ckpt_id].disk_state_broken) {
                affected_ckpts.push_back(un.ckpt_id);
            }
            for (std::uint32_t ch = m.bnode_cold[u].first_child_bnode; ch != kInvalidId;
                 ch = m.bnode_cold[ch].next_sibling_bnode) {
                if (m.bnodes[ch].alive && m.hasDiskStateBrokenInSubtree(ch) && repair_visited.insert(ch).second) {
                    repair_stack.push_back(ch);
                }
            }
        }
        for (const std::uint32_t cid : affected_ckpts) {
            if (m.ckpts[cid].disk_state_broken) {
                m.setCkptDiskOnlyOk(cid, m.evaluateCkptAvailable(cid, /*disk_only=*/true));
            }
        }
    };

    for (const auto& ev : batch.events) {
        switch (ev.kind) {
            case PrefixMutationKind::kBoundaryLink:
                flush_pending_disk_repairs();
                m.applyBoundaryLink(ev.hash, ev.parent, ev.tokens, ev.tail_tokens);
                break;
            case PrefixMutationKind::kBoundaryErase:
                flush_pending_disk_repairs();
                m.applyBoundaryErase(ev.hash);
                break;
            case PrefixMutationKind::kEntryRegister: {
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
                                m.syncCkptDiskStateBroken(cid);
                            }
                        } else if ((m.cfg.group_is_prefix_closed[g] || m.group_to_swa_slot[g] >= 0) &&
                                   m.hasDiskStateBrokenInSubtree(bnode_id)) {
                            const BNode& bn = m.bnodes[bnode_id];
                            const bool closed_ready =
                                !m.cfg.group_is_prefix_closed[g] ||
                                bn.disk_only_closed_blocks >= m.expectedClosedBlocks(bn.tail_tokens);
                            if (closed_ready) {
                                pending_disk_repair_bnodes.push_back(bnode_id);
                            }
                        }
                    }
                }
                break;
            }
            case PrefixMutationKind::kEntryErase: {
                if (ev.tier == CacheTier::kDevice) {
                    m.updateBlockMask(ev.key, 0, kBitDevice | kBitDevDemoted);
                } else if (ev.tier == CacheTier::kHost) {
                    m.updateBlockMask(ev.key, 0, kBitHost | kBitHostDemoted);
                } else {
                    flush_pending_disk_repairs();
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
                    // Host / Promise strictly dominate Disk at every block, so erasing Disk while
                    // Host or Promise holds the key cannot break any route. A Device copy alone
                    // does NOT dominate Disk unless [0, page] is a valid Device prefix.
                    const bool has_host_or_promise = (old_mask & (kBitHost | kBitPromise)) != 0;
                    affected_ckpts.clear();
                    if (m.cfg.group_is_state[g]) {
                        const std::uint32_t cid = m.bnodes[bnode_id].ckpt_id;
                        if (cid != kInvalidId && m.ckpts[cid].alive) {
                            affected_ckpts.push_back(cid);
                        }
                    } else if (!has_host_or_promise) {
                        m.collectSubtreeCkpts(bnode_id, /*only_disk_state_broken=*/false, /*only_disk_ok=*/false,
                                              affected_ckpts);
                    } else {
                        m.collectSubtreeCkpts(bnode_id, /*only_disk_state_broken=*/false, /*only_disk_ok=*/true,
                                              affected_ckpts);
                    }
                    if (!has_host_or_promise) {
                        was_avail.resize(affected_ckpts.size());
                        for (std::size_t i = 0; i < affected_ckpts.size(); ++i) {
                            was_avail[i] = m.evaluateCkptAvailable(affected_ckpts[i], /*disk_only=*/false) ? 1 : 0;
                        }
                    }
                    m.updateBlockMask(ev.key, 0, kBitDisk);
                    for (std::size_t i = 0; i < affected_ckpts.size(); ++i) {
                        const std::uint32_t cid = affected_ckpts[i];
                        if (!has_host_or_promise && was_avail[i] != 0 &&
                            !m.evaluateCkptAvailable(cid, /*disk_only=*/false)) {
                            ++m.disk_route_losses;
                        }
                        if (m.ckpts[cid].disk_only_ok) {
                            m.setCkptDiskOnlyOk(cid, m.evaluateCkptAvailable(cid, /*disk_only=*/true));
                        }
                    }
                }
                break;
            }
            case PrefixMutationKind::kEntryDemote: {
                if (ev.tier == CacheTier::kDevice) {
                    m.updateBlockMask(ev.key, ev.flag ? kBitDevDemoted : 0, ev.flag ? 0 : kBitDevDemoted);
                } else if (ev.tier == CacheTier::kHost) {
                    m.updateBlockMask(ev.key, ev.flag ? kBitHostDemoted : 0, ev.flag ? 0 : kBitHostDemoted);
                }
                break;
            }
            case PrefixMutationKind::kHostPromise:
                m.updateBlockMask(ev.key, ev.flag ? kBitPromise : 0, ev.flag ? 0 : kBitPromise);
                break;
            case PrefixMutationKind::kCheckpointObserve:
                flush_pending_disk_repairs();
                m.applyCheckpointObserve(ev);
                break;
            case PrefixMutationKind::kCheckpointReparent:
                m.applyCheckpointReparent(ev.hash, ev.parent);
                break;
            case PrefixMutationKind::kCheckpointRemove:
                flush_pending_disk_repairs();
                m.applyCheckpointRemove(ev.hash);
                break;
            case PrefixMutationKind::kCheckpointStamp:
                m.applyCheckpointStamp(ev);
                break;
            case PrefixMutationKind::kWatermarkUpdate:
                m.device_watermark = std::max(m.device_watermark, ev.value1);
                m.host_watermark = std::max(m.host_watermark, ev.value2);
                break;
            case PrefixMutationKind::kCheckpointClear:
                pending_disk_repair_bnodes.clear();
                m.applyClear();
                break;
        }
    }
    flush_pending_disk_repairs();
    m.compactIfNeeded();
}

std::shared_ptr<const GdsRankSnapshot> GdsRankWorker::buildSnapshot(std::uint64_t epoch, bool force_full_tree) const {
    return mirror_->buildSnapshot(epoch, force_full_tree);
}

}  // namespace tokenspeed
