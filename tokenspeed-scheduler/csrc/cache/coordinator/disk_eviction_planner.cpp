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

#include "cache/coordinator/disk_eviction_planner.h"

#include <memory>
#include <vector>

#include "cache/coordinator/gds_disk_eviction.h"

namespace tokenspeed {

struct DiskEvictionPlanner::Impl {
    explicit Impl(const CacheStore& store) : index{store} {}
    GdsDiskEvictionIndex index;
};

DiskEvictionPlanner::DiskEvictionPlanner(const CacheStore& store) : impl_{std::make_unique<Impl>(store)} {}

DiskEvictionPlanner::~DiskEvictionPlanner() = default;

void DiskEvictionPlanner::Clear() {
    impl_->index.Clear();
}

void DiskEvictionPlanner::ObserveDiskCheckpoint(const BoundaryTree::Node& node) {
    impl_->index.ObserveDiskCheckpoint(node);
}

void DiskEvictionPlanner::OnDiskStateRemoved(const ContentHash& hash) {
    impl_->index.OnDiskStateRemoved(hash);
}

void DiskEvictionPlanner::PlanPrefix(const BlockPool& pool, std::span<const std::uint32_t> group_ids,
                                     std::span<const std::int32_t> buckets, std::size_t first_miss,
                                     const VictimAvoidPredicate& avoid_victim, std::vector<VictimMember>& out_victims,
                                     std::vector<std::size_t>& accepted_rows, bool& skipped_any) {
    std::vector<GdsDiskEvictionIndex::VictimMember> raw_victims;
    impl_->index.PlanPrefix(pool, group_ids, buckets, first_miss, avoid_victim, raw_victims, accepted_rows,
                            skipped_any);
    out_victims.reserve(out_victims.size() + raw_victims.size());
    for (const auto& member : raw_victims) {
        out_victims.push_back(VictimMember{.group_id = member.group_id, .location = member.location});
    }
}

std::size_t DiskEvictionPlanner::HeapSize() const noexcept {
    return impl_->index.HeapSize();
}

std::size_t DiskEvictionPlanner::TrackedLeaves() const noexcept {
    return impl_->index.TrackedLeaves();
}

}  // namespace tokenspeed
