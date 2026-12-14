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

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include "cache/core/block_pool.h"
#include "cache/core/cache_block_ref.h"
#include "utils.h"

namespace tokenspeed {

// The Device LCM parents and L1 mapped host blocks that request block tables
// hold, counted as the tables change so the active-block gauges read them
// without walking tables. Each slot of a table bound to it
// (BlockTable::CountActiveParentsIn) owns a ParentRef to its block's parent or
// L1 mapped host slot; an entry is active while any ParentRef to it lives,
// however many tables or slots share it. The coordinator owns it; the BlockPool
// never sees it.
class ActiveParents {
public:
    explicit ActiveParents(const BlockPool& pool)
        : pool_{&pool}, refs_(static_cast<std::size_t>(pool.NumLcmBlocks()) + 1, 0) {
        SyncL1MappedHostGroups();
    }
    ActiveParents(const ActiveParents&) = delete;
    ActiveParents& operator=(const ActiveParents&) = delete;
    ActiveParents(ActiveParents&&) = delete;
    ActiveParents& operator=(ActiveParents&&) = delete;

    // Sizes L1 mapped host refcount tables to match L1 mapped host groups
    // registered on `pool_`. Must be called before any table holds an
    // L1 mapped host block.
    void SyncL1MappedHostGroups() {
        const auto groups = pool_->L1MappedHostGroups();
        if (l1_mapped_host_refs_.size() == groups.size()) {
            return;
        }
        FatalCheck(l1_mapped_host_refs_.size() < groups.size(), "L1 mapped host groups cannot shrink");
        const std::size_t prev = l1_mapped_host_refs_.size();
        l1_mapped_host_refs_.resize(groups.size());
        active_l1_mapped_host_.resize(groups.size(), 0);
        for (std::size_t idx = prev; idx < groups.size(); ++idx) {
            const std::int32_t capacity = pool_->L1MappedHostBlockCount(groups[idx]);
            l1_mapped_host_refs_[idx].assign(static_cast<std::size_t>(capacity), 0);
        }
    }

    // Distinct shared LCM parents with at least one live ParentRef.
    std::int32_t Count() const noexcept { return num_active_; }

    // Distinct blocks held by live tables in one L1 mapped host group.
    std::int32_t L1MappedHostCount(std::uint32_t group_id) const {
        const std::size_t idx = pool_->L1MappedHostGroupIndex(group_id);
        FatalCheck(idx < active_l1_mapped_host_.size(), "ActiveParents is missing an L1 mapped host group");
        return active_l1_mapped_host_[idx];
    }

    bool AnyActive() const noexcept {
        if (num_active_ != 0) {
            return true;
        }
        for (const std::int32_t active : active_l1_mapped_host_) {
            if (active != 0) {
                return true;
            }
        }
        return false;
    }

private:
    friend class ParentRef;

    std::uint32_t& l1MappedHostRefs(std::size_t group_index, std::int32_t slot_index) noexcept {
        FatalCheck(group_index < l1_mapped_host_refs_.size(), "L1 mapped host group is outside the counted pool");
        auto& slots = l1_mapped_host_refs_[group_index];
        FatalCheck(slot_index >= 0 && static_cast<std::size_t>(slot_index) < slots.size(),
                   "L1 mapped host slot is outside the counted pool");
        return slots[static_cast<std::size_t>(slot_index)];
    }

    // The pool whose parents are counted; a bound table holds its blocks only.
    const BlockPool* pool_;
    // refs_[id]: live ParentRefs to shared LCM parent `id`.
    std::vector<std::uint32_t> refs_;
    std::int32_t num_active_{0};
    // l1_mapped_host_refs_[idx][slot]: live ParentRefs to L1 mapped host `slot`.
    std::vector<std::vector<std::uint32_t>> l1_mapped_host_refs_;
    std::vector<std::int32_t> active_l1_mapped_host_;
};

// One table slot's share in its block's LCM parent or L1 mapped host slot: the
// parent or slot counts as active in `parents` while this lives. Empty for a
// null slot or an unbound table.
class ParentRef {
public:
    ParentRef() noexcept = default;
    ParentRef(ActiveParents* parents, const CacheBlockRef& block) noexcept {
        if (parents != nullptr && block) {
            FatalCheck(&block->OwnerPool() == parents->pool_, "a bound table holds a block of another pool");
            parents_ = parents;
            location_ = block->Location();
            retain();
        }
    }
    ParentRef(const ParentRef& other) noexcept : parents_{other.parents_}, location_{other.location_} { retain(); }
    ParentRef(ParentRef&& other) noexcept
        : parents_{std::exchange(other.parents_, nullptr)}, location_{std::exchange(other.location_, {})} {}
    ParentRef& operator=(const ParentRef& other) noexcept {
        if (this == &other || (parents_ == other.parents_ && location_ == other.location_)) {
            return *this;
        }
        release();
        parents_ = other.parents_;
        location_ = other.location_;
        retain();
        return *this;
    }
    ParentRef& operator=(ParentRef&& other) noexcept {
        if (this != &other) {
            release();
            parents_ = std::exchange(other.parents_, nullptr);
            location_ = std::exchange(other.location_, {});
        }
        return *this;
    }
    ~ParentRef() noexcept { release(); }

private:
    void retain() noexcept {
        if (parents_ == nullptr) {
            return;
        }
        if (location_.lcm_block_id > 0 && static_cast<std::size_t>(location_.lcm_block_id) < parents_->refs_.size())
            [[likely]] {
            if (parents_->refs_[static_cast<std::size_t>(location_.lcm_block_id)]++ == 0) {
                ++parents_->num_active_;
            }
            return;
        }
        retainCold();
    }

    void release() noexcept {
        if (parents_ == nullptr) {
            return;
        }
        if (location_.lcm_block_id > 0 && static_cast<std::size_t>(location_.lcm_block_id) < parents_->refs_.size())
            [[likely]] {
            std::uint32_t& count = parents_->refs_[static_cast<std::size_t>(location_.lcm_block_id)];
            FatalCheck(count > 0, "a ParentRef outlived its parent's count");
            if (--count == 0) {
                --parents_->num_active_;
            }
            return;
        }
        releaseCold();
    }

    [[gnu::cold, gnu::noinline]] void retainCold() noexcept {
        FatalCheck(parents_->pool_->IsL1MappedHostParent(location_.lcm_block_id),
                   "LCM block id is outside the counted pool");
        const std::size_t idx = parents_->pool_->L1MappedHostParentIndex(location_.lcm_block_id);
        if (parents_->l1MappedHostRefs(idx, location_.slot_index)++ == 0) {
            ++parents_->active_l1_mapped_host_[idx];
        }
    }

    [[gnu::cold, gnu::noinline]] void releaseCold() noexcept {
        FatalCheck(parents_->pool_->IsL1MappedHostParent(location_.lcm_block_id),
                   "LCM block id is outside the counted pool");
        const std::size_t idx = parents_->pool_->L1MappedHostParentIndex(location_.lcm_block_id);
        std::uint32_t& count = parents_->l1MappedHostRefs(idx, location_.slot_index);
        FatalCheck(count > 0, "a ParentRef outlived its L1 mapped host slot's count");
        if (--count == 0) {
            --parents_->active_l1_mapped_host_[idx];
        }
    }

    ActiveParents* parents_{nullptr};
    CacheBlockLocation location_{};
};

static_assert(std::is_nothrow_move_constructible_v<ParentRef>);
static_assert(std::is_nothrow_move_assignable_v<ParentRef>);

}  // namespace tokenspeed
