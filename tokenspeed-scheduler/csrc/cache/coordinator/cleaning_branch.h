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

// Policy-neutral Host-to-Disk cleaning branch representation and visitor
// interface between cache/coordinator eviction planning and cache/tier Disk
// transfer ownership.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <unordered_set>
#include <vector>

#include "cache/core/cache_types.h"
#include "cache/prefix/prefix_index.h"

namespace tokenspeed {

struct PlannedCleaningBranch {
    struct Row {
        std::int32_t boundary_tokens{0};
        CacheKey key;
    };

    std::optional<ContentHash> tip_hash;
    std::int32_t tip_boundary_tokens{0};
    std::int32_t tip_tail_tokens{0};
    // True when repairing lost ancestor rows beneath a published Disk/Device
    // tip whose prerequisites must stay pinned and validated through ACK.
    bool is_repair{false};
    bool tip_has_existing_state{false};
    // Must be ordered by (boundary_tokens, is_state, group_id, page_offset)
    // ascending: sinks may commit only a prefix (credit truncation or prefix
    // Disk allocation) and trim prerequisites by the largest kept boundary.
    std::vector<Row> rows;
    // Pre-existing Disk and Device prerequisites for this branch; each row's
    // `boundary_tokens` is the boundary requiring it so sinks retain only
    // prerequisites covered by the committed prefix (or repair tip).
    std::vector<Row> disk_deps;
    std::vector<Row> device_deps;
};

struct CleaningGates {
    std::int32_t min_clean_tokens{0};
    bool require_reuse_for_cleaning{false};
};

// Resume position for bounded multi-tick repair fallback scans.
// When `within_rank_after` is empty, the previous scan finished at least one
// full rank and resumes strictly after `rank`. When present, the previous scan
// exhausted its budget inside its first rank and resumes within `rank`
// strictly after the recorded `CacheEvictionCandidates::Before()` tie-breakers.
struct RepairScanResumeCursor {
    struct CandidateTieBreaker {
        std::uint8_t boundary_tier{0};
        std::int64_t position_rank{0};
        std::uint32_t group_id{0};
        CacheBlockLocation location;
        // On a non-SLRU repair scan, the first group switched to
        // `StreamMode::kIndexOrder` at `rank` (if any), preserved across ticks
        // even when a tick ends on a normally sorted candidate in a lower group.
        std::optional<std::uint32_t> index_order_start_group;
    };

    PrefixCacheIndex::EvictionRank rank;
    std::optional<CandidateTieBreaker> within_rank_after;
};

struct CleaningCandidateQuery {
    CleaningGates gates;
    // Positive collection bounds for GDS upfront gathering.
    std::size_t max_blocks_hint{0};
    std::size_t max_branches_hint{0};
    std::optional<RepairScanResumeCursor> repair_scan_resume_cursor;
};

struct CleaningScanResult {
    std::optional<RepairScanResumeCursor> next_repair_scan_resume_cursor;
    // Raw index entries visited by the bounded repair fallback scan on this
    // tick (0 when the repair fallback did not run).
    std::size_t repair_fallback_entries_visited{0};
};

struct CleaningFeedStatus {
    bool keep_scanning;
    bool placed;
};

class CleaningBranchSink {
public:
    virtual ~CleaningBranchSink() = default;
    // Attempt to place `branch`; `placed` reports whether this call placed rows.
    // Host and Device entries are never added or removed; sinks may pin Host
    // cleaning sources and evict Disk entries (updating Disk counts and Host
    // Disk pairing, and potentially unlinking/destroying Disk-only BoundaryTree
    // nodes). Callers must not dereference nodes without Host or Device
    // residency after FeedBranch returns.
    virtual CleaningFeedStatus FeedBranch(const PlannedCleaningBranch& branch) = 0;
    virtual bool IsChosen(const CacheKey& key) const = 0;
    virtual const std::unordered_set<CacheKey, CacheKeyHash>& InFlightWrites() const = 0;
};

}  // namespace tokenspeed
