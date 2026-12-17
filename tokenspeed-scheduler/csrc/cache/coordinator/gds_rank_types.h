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

#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>

#include "cache/core/cache_types.h"

namespace tokenspeed {

inline bool ContentHashLess(const ContentHash& a, const ContentHash& b) {
    const auto* da = a.digest();
    const auto* db = b.digest();
    if (da && db) return std::memcmp(da->data(), db->data(), da->size()) < 0;
    if (da != db) return da != nullptr;
    return a.ToString() < b.ToString();
}

enum class GdsMutationKind : std::uint8_t {
    kBoundaryLink,
    kBoundaryErase,
    kEntryRegister,
    kEntryErase,
    kEntryDemote,
    kHostPromise,
    kCheckpointObserve,
    kCheckpointReparent,
    kCheckpointRemove,
    kCheckpointStamp,
    kWatermarkUpdate,
    kCheckpointClear,
};

struct GdsMutationEvent {
    GdsMutationKind kind{GdsMutationKind::kBoundaryLink};
    CacheTier tier{CacheTier::kDevice};
    bool flag{false};      // demoted / reserved / fresh
    bool flag2{false};     // extra flag (e.g. clear fresh)
    CacheKey key{};        // for Entry* / HostPromise
    ContentHash hash{};    // for BoundaryLink / Checkpoint*
    ContentHash parent{};  // for BoundaryLink / CheckpointObserve / CheckpointReparent
    std::int32_t tokens{0};
    std::int32_t tail_tokens{0};
    std::uint64_t sequence{0};
    std::uint64_t touch_seq{0};
    double value1{0.0};  // stamp / device_watermark
    double value2{0.0};  // host_stamp / host_watermark
};

enum class GdsActionKind : std::uint8_t {
    kOrphanSegment,
    kHostBacked,
    kDiskBacked,
    kUnbacked,
    kHostOrphan,
    kHostClean,
    kHostDiskBacked,
    kHostLogical,
};

struct GdsRankedUnit {
    GdsActionKind kind{GdsActionKind::kUnbacked};
    ContentHash hash{};
    std::optional<ContentHash> parent_hash{};
    bool ordinary{true};  // false = demoted (evicted before ordinary)
    bool fresh{false};
    bool device_ready{false};
    bool mixed_tier{false};
    bool is_host_leaf{
        true};  // false = interior superseded checkpoint (evicted before frontier leaves on clean Host offload)
    std::int32_t tokens{0};
    std::int32_t fallback_tokens{0};
    std::uint64_t sequence{0};
    std::uint64_t touch_seq{0};
    double stamp{0.0};
    double host_stamp{0.0};
    double benefit{0.0};
    double size_blocks{0.0};
    double score{0.0};
    double disk_read_cost{0.0};
    std::int32_t depth_tokens{0};
    std::int32_t host_blocks_on_node{0};
};

struct GdsHostCleanCandidate {
    ContentHash hash{};
    std::uint32_t group_id{0};
    std::int32_t page_offset{0};
    double rank{0.0};
    std::int32_t depth_tokens{0};
};

struct GdsCleaningUnit {
    ContentHash hash{};
    double score{0.0};
    std::uint64_t sequence{0};
    std::uint64_t touch_seq{0};
    std::int32_t tokens{0};
    double disk_read_cost{0.0};
};

// Immutable snapshot published by the background ranker for an exact commit_epoch.
// Consumed lock-free by GdsAdmissionConsumer on the critical path.
struct GdsRankSnapshot {
    std::uint64_t epoch{0};
    std::uint64_t total_checkpoints{0};
    std::uint64_t total_boundary_nodes{0};
    std::uint64_t bnode_table_size{0};
    std::uint64_t device_indexed_blocks{0};
    std::uint64_t host_indexed_blocks{0};
    std::uint64_t ready_units{0};
    std::uint64_t device_ready_units{0};
    std::uint64_t pending_units{0};
    std::uint64_t disk_recoverable_units{0};
    std::uint64_t broken_units{0};
    std::uint64_t disk_route_losses{0};

    // Device-tier orphans (boundary nodes with Device blocks and 0 checkpoints in subtree),
    // sorted demoted-first, deepest-first.
    std::vector<ContentHash> device_orphans;
    // Unified Device-tier priority list: kHostBacked, kDiskBacked, kUnbacked sorted together
    // by (ordinary, score, fresh, sequence, kind).
    std::vector<GdsRankedUnit> device_ranked;

    // Host-tier unused blocks (dead orphans first, then redundant Device-backed Host duplicates),
    // sorted deepest-first. Each entry identifies a specific Host key (or whole boundary node when group_id ==
    // kAllGroups).
    static constexpr std::uint32_t kAllGroups = 0xFFFFFFFFu;
    struct HostUnusedEntry {
        ContentHash hash{};
        std::uint32_t group_id{kAllGroups};
        std::int32_t page_offset{0};
        std::int32_t depth_tokens{0};
        bool dead_orphan{false};  // true = dead (0 ckpts), false = Device duplicate
    };
    std::vector<HostUnusedEntry> host_unused;
    // Disk-backed clean Host keys sorted by lowest Disk read penalty, deepest-first (shared ancestor fallback).
    std::vector<GdsHostCleanCandidate> host_clean;
    // Host-tier Disk-backed exclusive leaf suffixes sorted by (ordinary, score, fresh, sequence).
    // Consumed strictly before host_ranked (kHostUnbacked) so lossless offload never loses to logical eviction.
    std::vector<GdsRankedUnit> host_backed_ranked;
    // Host-tier unbacked logical eviction units sorted by (ordinary, score, fresh, sequence).
    std::vector<GdsRankedUnit> host_ranked;

    // Host -> Disk cleaning candidates sorted by (score, sequence).
    std::vector<GdsCleaningUnit> cleaning_ranked;

    // Lightweight metadata per checkpoint for O(1) parent promotion when a leaf is dropped.
    struct CkptMeta {
        ContentHash hash{};
        std::optional<ContentHash> parent_hash{};
        std::int32_t tokens{0};
        std::int32_t fallback_tokens{0};
        std::int32_t dev_fallback_tokens{0};
        double stamp{0.0};
        double host_stamp{0.0};
        double benefit{0.0};
        double disk_read_cost{0.0};
        std::uint64_t sequence{0};
        std::uint64_t touch_seq{0};
        bool fresh{false};
        bool available{false};
        bool device_ready{false};
        bool host_backed_state{false};
        bool disk_backed_state{false};
    };
    std::unordered_map<ContentHash, CkptMeta> ckpt_meta;
};

}  // namespace tokenspeed
