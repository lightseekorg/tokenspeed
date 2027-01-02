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

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "cache/core/cache_block_ref.h"
#include "cache/core/prefetch.h"
#include "utils.h"

namespace tokenspeed {

// A pool/group-scoped, sparse direct index. Packing is fixed for this group
// in this pool; parent rebinding cannot alias another group's child slots.
// Two directory levels lead to segments of kSegmentSize values, allocated when
// first touched and released when their last entry leaves: N dense slots cost
// about N values (8N bytes for a list iterator on a 64-bit host) plus one
// directory pointer per segment and small counters, and a sparse tier
// allocates nothing for an untouched segment. `empty`, given at construction,
// denotes an absent entry; for list iterators, the owning list's end() (see
// FlatPointerIndex).
template <typename T>
class SegmentedLocationIndex {
public:
    SegmentedLocationIndex(std::int32_t packing, std::int32_t parents, T empty, std::int32_t first_parent)
        : packing_{packing}, parents_{parents}, first_parent_{first_parent}, empty_{empty} {
        _assert(packing > 0 && parents >= 0 && first_parent > 0, "invalid segmented location index bounds");
    }

    // Locations per LCM parent.
    std::int32_t Packing() const noexcept { return packing_; }
    std::size_t DirectoryCount() const noexcept { return directories_.size(); }

    // The entry at `location`, or the empty value.
    T Find(CacheBlockLocation location) const noexcept {
        if (!valid(location)) return empty_;
        const auto id = offset(location);
        const auto outer = id / (kSegmentSize * kDirectorySize);
        if (outer >= directories_.size() || !directories_[outer]) return empty_;
        const auto& segment = directories_[outer]->segments[id / kSegmentSize % kDirectorySize];
        return segment ? segment->values[id % kSegmentSize] : empty_;
    }

    // The live entry at `location` for an in-place update, or nullptr when
    // absent. The update must leave a live value: only Set and Erase change
    // whether an entry is there.
    T* FindLive(CacheBlockLocation location) noexcept {
        if (!valid(location)) return nullptr;
        const auto id = offset(location);
        const auto outer = id / (kSegmentSize * kDirectorySize);
        if (outer >= directories_.size() || !directories_[outer]) return nullptr;
        auto& segment = directories_[outer]->segments[id / kSegmentSize % kDirectorySize];
        if (!segment) return nullptr;
        T& value = segment->values[id % kSegmentSize];
        return value == empty_ ? nullptr : &value;
    }

    // A hint for a later Find or Erase of `location`: prefetches its value,
    // when its segment exists.
    void Prefetch(CacheBlockLocation location) const noexcept {
        if (!valid(location)) return;
        const auto id = offset(location);
        const auto outer = id / (kSegmentSize * kDirectorySize);
        if (outer >= directories_.size() || !directories_[outer]) return;
        const auto& segment = directories_[outer]->segments[id / kSegmentSize % kDirectorySize];
        if (!segment) return;
        PrefetchObject(segment->values[id % kSegmentSize]);
    }

    // Visits contiguous non-null segment slices belonging to `lcm_block_id`,
    // passing `(base_slot, slice_ptr, count)`. Stops early when `visit` returns
    // false.
    template <typename Visit>
    bool ForEachParentSlice(std::int32_t lcm_block_id, const Visit& visit) const {
        if (lcm_block_id < first_parent_ || lcm_block_id - first_parent_ >= parents_ || packing_ <= 0) return true;
        const std::size_t base =
            static_cast<std::size_t>(lcm_block_id - first_parent_) * static_cast<std::size_t>(packing_);
        std::int32_t slot = 0;
        while (slot < packing_) {
            const std::size_t id = base + static_cast<std::size_t>(slot);
            const std::size_t outer = id / (kSegmentSize * kDirectorySize);
            const std::size_t seg_idx = (id / kSegmentSize) % kDirectorySize;
            const std::size_t in_seg = id % kSegmentSize;
            const std::int32_t chunk =
                std::min<std::int32_t>(packing_ - slot, static_cast<std::int32_t>(kSegmentSize - in_seg));
            if (outer < directories_.size() && directories_[outer] && directories_[outer]->segments[seg_idx]) {
                const auto& values = directories_[outer]->segments[seg_idx]->values;
                if (!visit(slot, values.data() + in_seg, chunk)) return false;
            }
            slot += chunk;
        }
        return true;
    }

    void Set(CacheBlockLocation location, T value) {
        _assert(valid(location) && value != empty_, "a location index stores a live entry at a valid slot");
        const auto id = offset(location);
        const auto outer = id / (kSegmentSize * kDirectorySize);
        if (outer >= directories_.size()) directories_.resize(outer + 1);
        auto& directory = directories_[outer];
        if (!directory) directory = std::make_unique<Directory>();
        auto& segment = directory->segments[id / kSegmentSize % kDirectorySize];
        if (!segment) {
            segment = std::make_unique<Segment>(empty_);
            ++directory->size;
        }
        auto& entry = segment->values[id % kSegmentSize];
        if (entry == empty_) ++segment->size;
        entry = value;
    }

    void Erase(CacheBlockLocation location) noexcept {
        if (!valid(location)) return;
        const auto id = offset(location);
        const auto outer = id / (kSegmentSize * kDirectorySize);
        if (outer >= directories_.size()) return;
        auto& directory = directories_[outer];
        if (!directory) return;
        auto& segment = directory->segments[id / kSegmentSize % kDirectorySize];
        if (!segment || segment->values[id % kSegmentSize] == empty_) return;
        segment->values[id % kSegmentSize] = empty_;
        if (--segment->size == 0) {
            segment.reset();
            if (--directory->size == 0) directory.reset();
        }
    }

private:
    static constexpr std::size_t kSegmentSize = 1024;
    static constexpr std::size_t kDirectorySize = 256;
    struct Segment {
        explicit Segment(T empty) { values.fill(empty); }
        std::array<T, kSegmentSize> values;
        std::size_t size{0};
    };
    struct Directory {
        std::array<std::unique_ptr<Segment>, kDirectorySize> segments{};
        std::size_t size{0};
    };
    bool valid(CacheBlockLocation location) const noexcept {
        return location.lcm_block_id >= first_parent_ && location.lcm_block_id - first_parent_ < parents_ &&
               location.slot_index >= 0 && location.slot_index < packing_;
    }
    std::size_t offset(CacheBlockLocation location) const noexcept {
        return static_cast<std::size_t>(location.lcm_block_id - first_parent_) * static_cast<std::size_t>(packing_) +
               static_cast<std::size_t>(location.slot_index);
    }

    std::int32_t packing_;
    std::int32_t parents_;
    std::int32_t first_parent_;
    T empty_;
    std::vector<std::unique_ptr<Directory>> directories_;
};

}  // namespace tokenspeed
