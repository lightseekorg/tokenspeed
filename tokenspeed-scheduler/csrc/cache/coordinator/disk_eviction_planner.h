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

// Synchronous Disk eviction planner facade behind a PIMPL so DiskCache and its
// callers do not include the GDS Disk eviction implementation header.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <vector>

#include "cache/core/cache_types.h"
#include "cache/prefix/boundary_tree.h"

namespace tokenspeed {

class BlockPool;
class CacheStore;

class DiskEvictionPlanner {
public:
    struct VictimMember {
        std::uint32_t group_id{0};
        CacheBlockLocation location{};
    };
    using VictimAvoidPredicate = std::function<bool(std::uint32_t group_id, CacheBlockLocation location)>;

    explicit DiskEvictionPlanner(const CacheStore& store);
    ~DiskEvictionPlanner();
    DiskEvictionPlanner(const DiskEvictionPlanner&) = delete;
    DiskEvictionPlanner& operator=(const DiskEvictionPlanner&) = delete;
    DiskEvictionPlanner(DiskEvictionPlanner&&) = delete;
    DiskEvictionPlanner& operator=(DiskEvictionPlanner&&) = delete;

    void Clear();
    void ObserveDiskCheckpoint(const BoundaryTree::Node& node);
    void OnDiskStateRemoved(const ContentHash& hash);
    void PlanPrefix(const BlockPool& pool, std::span<const std::uint32_t> group_ids,
                    std::span<const std::int32_t> buckets, std::size_t first_miss,
                    const VictimAvoidPredicate& avoid_victim, std::vector<VictimMember>& out_victims,
                    std::vector<std::size_t>& accepted_rows, bool& skipped_any);

    std::size_t HeapSize() const noexcept;
    std::size_t TrackedLeaves() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace tokenspeed
