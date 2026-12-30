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
#include <vector>

#include "cache/core/cache_types.h"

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
    std::vector<Row> rows;
    std::vector<Row> disk_deps;
    std::vector<Row> device_deps;
};

struct CleaningCandidateQuery {
    std::int32_t min_clean_tokens{0};
    bool require_reuse_for_cleaning{false};
    // Collection bounds for GDS upfront gathering (0 disables early stop).
    std::size_t max_blocks_hint{0};
    std::size_t max_branches_hint{0};
    std::optional<std::uint64_t> repair_scan_resume_epoch;
};

struct CleaningScanResult {
    std::optional<std::uint64_t> next_repair_scan_resume_epoch;
};

class CleaningBranchSink {
public:
    virtual ~CleaningBranchSink() = default;
    // Attempt to place `branch`. Returns true to keep scanning candidates.
    virtual bool FeedBranch(const PlannedCleaningBranch& branch) = 0;
    // True once at least one branch has been placed into the current ticket.
    virtual bool HasPlaced() const = 0;
    // True when `key` has already been placed into the current ticket.
    virtual bool IsChosen(const CacheKey& key) const = 0;
};

}  // namespace tokenspeed
