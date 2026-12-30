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

#include "scheduler/operations/admission.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "fsm/forward_states.h"
#include "fsm/pd_events.h"
#include "utils.h"

namespace tokenspeed {

namespace {

void recordDeviceGroupPages(ExecutionPlan& plan, const std::string& group_name,
                            std::span<const std::int32_t> new_page_ids,
                            std::span<const std::pair<std::int32_t, std::int32_t>> page_copies) {
    auto& pending = plan.pages_to_zero[group_name];
    auto& copies = plan.pages_to_copy[group_name];
    // The runtime copies before it zeroes: a page both copied into and zeroed
    // in one plan would lose the copy.
    for (const std::int32_t page : new_page_ids) {
        _assert(std::ranges::find(copies, page, &std::pair<std::int32_t, std::int32_t>::second) == copies.end(),
                "a copy destination is never zeroed");
    }
    pending.insert(pending.end(), new_page_ids.begin(), new_page_ids.end());
    // The runtime reads every copy's source as the plan found it, so a copy
    // from a block an earlier copy of the plan fills reads that copy's source
    // instead; composed back onto its own source, the block holds those bytes
    // already (the arena refuses a self copy).
    for (auto [source, destination] : page_copies) {
        _assert(std::ranges::find(copies, destination, &std::pair<std::int32_t, std::int32_t>::second) == copies.end(),
                "a plan writes each copy destination once");
        _assert(std::ranges::find(pending, destination) == pending.end(), "a copy destination is never zeroed");
        if (const auto earlier = std::ranges::find(copies, source, &std::pair<std::int32_t, std::int32_t>::second);
            earlier != copies.end()) {
            source = earlier->first;
            if (source == destination) {
                continue;
            }
        }
        copies.emplace_back(source, destination);
    }
}

}  // namespace

void PendingHostCopies::CopyEntry::OnRelease(void* context) noexcept {
    auto* self = static_cast<CopyEntry*>(context);
    if (self->alive) {
        self->alive = false;
        --self->owner->live_copies_;
    }
}

void PendingHostCopies::ZeroEntry::OnRelease(void* context) noexcept {
    static_cast<ZeroEntry*>(context)->alive = false;
}

PendingHostCopies::PendingHostCopies(std::size_t num_groups) : groups_(num_groups) {}

void PendingHostCopies::recordZero(GroupState& group, std::int32_t page, const CacheBlockRef& block) {
    _assert(static_cast<bool>(block) && block->Generation() != 0, "Host zero requires a live CacheBlockRef");
    ZeroEntry& entry = group.zeroes.emplace_back();
    entry.page = page;
    entry.observer.Observe(block, &ZeroEntry::OnRelease, &entry);
    group.zero_by_gen.emplace(block->Generation(), &entry);
}

bool PendingHostCopies::RecordCopy(std::size_t group_index, std::int32_t source_page, std::int32_t destination_page,
                                   std::uint64_t source_generation, const CacheBlockRef& destination) {
    _assert(group_index < groups_.size(), "Host copy group index out of bounds");
    _assert(static_cast<bool>(destination) && destination->Generation() != 0,
            "Host copy requires a live destination CacheBlockRef");
    _assert(!IsLiveDestination(group_index, *destination), "a plan writes each copy destination once");
    _assert(!IsLiveZero(group_index, *destination), "a copy destination is never zeroed");
    GroupState& group = groups_[group_index];
    // If the source itself was freshly allocated (to be zeroed) in this plan,
    // zero the destination instead of copying uninitialized bytes.
    if (source_generation != 0 && group.zero_by_gen.contains(source_generation)) {
        recordZero(group, destination_page, destination);
        return false;
    }
    if (source_generation != 0) {
        if (const auto earlier = group.copy_by_dst_gen.find(source_generation);
            earlier != group.copy_by_dst_gen.end()) {
            source_page = earlier->second->source_page;
            if (source_page == destination_page) {
                return false;
            }
        }
    }
    CopyEntry& entry = group.copies.emplace_back();
    entry.owner = this;
    entry.source_page = source_page;
    entry.destination_page = destination_page;
    entry.observer.Observe(destination, &CopyEntry::OnRelease, &entry);
    group.copy_by_dst_gen.emplace(destination->Generation(), &entry);
    ++live_copies_;
    return true;
}

void PendingHostCopies::RecordZero(std::size_t group_index, std::int32_t page, const CacheBlockRef& block) {
    _assert(group_index < groups_.size(), "Host zero group index out of bounds");
    _assert(static_cast<bool>(block), "Host zero requires a live CacheBlockRef");
    _assert(!IsLiveDestination(group_index, *block), "a copy destination is never zeroed");
    recordZero(groups_[group_index], page, block);
}

bool PendingHostCopies::IsLiveDestination(std::size_t group_index, const CacheBlock& block) const {
    if (group_index >= groups_.size()) {
        return false;
    }
    const auto& by_gen = groups_[group_index].copy_by_dst_gen;
    const auto it = by_gen.find(block.Generation());
    return it != by_gen.end() && it->second->alive;
}

bool PendingHostCopies::IsLiveZero(std::size_t group_index, const CacheBlock& block) const {
    if (group_index >= groups_.size()) {
        return false;
    }
    const auto& by_gen = groups_[group_index].zero_by_gen;
    const auto it = by_gen.find(block.Generation());
    return it != by_gen.end() && it->second->alive;
}

bool PendingHostCopies::Flush(ExecutionPlan& plan, std::span<const std::string> cache_group_ids) {
    bool emitted_copy = false;
    for (std::size_t i = 0; i < groups_.size(); ++i) {
        GroupState& group = groups_[i];
        if (!group.copies.empty()) {
            auto& out_copies = plan.pages_to_copy[cache_group_ids[i]];
            for (const CopyEntry& entry : group.copies) {
                if (entry.alive) {
                    out_copies.emplace_back(entry.source_page, entry.destination_page);
                    emitted_copy = true;
                }
            }
        }
        if (!group.zeroes.empty()) {
            auto& out_zeroes = plan.pages_to_zero[cache_group_ids[i]];
            for (const ZeroEntry& entry : group.zeroes) {
                if (entry.alive) {
                    out_zeroes.push_back(entry.page);
                }
            }
        }
        group.copy_by_dst_gen.clear();
        group.zero_by_gen.clear();
        group.copies.clear();
        group.zeroes.clear();
    }
    live_copies_ = 0;
    return emitted_copy;
}

namespace {

template <typename TableAt>
void recordAdmittedPagesImpl(ExecutionPlan& plan, PendingHostCopies& host_copies,
                             std::span<const std::string> cache_group_ids, const CacheStore& store, TableAt table_at,
                             const AdmissionResult& result) {
    _assert(
        result.new_page_ids.size() == cache_group_ids.size() && result.pages_to_copy.size() == cache_group_ids.size(),
        "admission page groups must match scheduler config");
    if (!store.HasHostPrimaryGroups()) [[likely]] {
        for (std::size_t i = 0; i < cache_group_ids.size(); ++i) {
            recordDeviceGroupPages(plan, cache_group_ids[i], result.new_page_ids[i], result.pages_to_copy[i]);
        }
        return;
    }
    for (std::size_t i = 0; i < cache_group_ids.size(); ++i) {
        if (store.IsHostPrimary(i)) {
            _assert(result.pages_to_copy[i].empty(), "Host-primary copies travel via AdmissionResult::host_copies");
            const std::span<const CacheBlockRef> blocks = table_at(i).Blocks();
            if (!result.new_page_ids[i].empty()) {
                _assert(i < result.host_new_block_slots.size() &&
                            result.host_new_block_slots[i].size() == result.new_page_ids[i].size(),
                        "Host-primary zeroes require aligned table slots");
                for (std::size_t k = 0; k < result.new_page_ids[i].size(); ++k) {
                    host_copies.RecordZero(i, result.new_page_ids[i][k],
                                           blocks[static_cast<std::size_t>(result.host_new_block_slots[i][k])]);
                }
            }
            if (i < result.host_copies.size()) {
                for (const HostBlockCopy& copy : result.host_copies[i]) {
                    (void)host_copies.RecordCopy(i, copy.source_page, copy.destination_page, copy.source_generation,
                                                 blocks[static_cast<std::size_t>(copy.table_slot)]);
                }
            }
        } else {
            recordDeviceGroupPages(plan, cache_group_ids[i], result.new_page_ids[i], result.pages_to_copy[i]);
        }
    }
}

}  // namespace

void RecordAdmittedPages(ExecutionPlan& plan, PendingHostCopies& host_copies,
                         std::span<const std::string> cache_group_ids, const CacheStore& store,
                         std::span<const BlockTable> tables, const AdmissionResult& result) {
    recordAdmittedPagesImpl(
        plan, host_copies, cache_group_ids, store, [tables](std::size_t i) -> const BlockTable& { return tables[i]; },
        result);
}

void RecordAdmittedPages(ExecutionPlan& plan, PendingHostCopies& host_copies,
                         std::span<const std::string> cache_group_ids, const CacheStore& store,
                         std::span<const GroupDemand> demands, const AdmissionResult& result) {
    recordAdmittedPagesImpl(
        plan, host_copies, cache_group_ids, store,
        [demands](std::size_t i) -> const BlockTable& { return *demands[i].table; }, result);
}

StepCopyIns StepCopyInsOf(Request& request, const RequestProgress& progress, std::optional<CopyInPoint> copy_in_point) {
    // The publication of a prompt end the owner keeps writing past spends the
    // copy-in blocks the request holds for it; no other admission does. The
    // request holds them from the admission that reserves for the point
    // (copy_in_point) to the one that spends them, and a compaction in
    // between moves them with their slots.
    const bool copies_in = progress.completed_pages && progress.completed_pages->tail &&
                           progress.completed_pages->owner_tail == OwnerTail::kCopiedIn;
    const std::span<std::vector<CacheBlockRef>> held =
        copies_in || copy_in_point ? std::span<std::vector<CacheBlockRef>>(request.CopyInBlocksRef())
                                   : std::span<std::vector<CacheBlockRef>>{};
    return StepCopyIns{.held = held, .spent = copies_in ? held : std::span<std::vector<CacheBlockRef>>{}};
}

bool OthersHoldPages(std::span<const std::unique_ptr<Request>> requests, const Request& request) {
    return std::ranges::any_of(requests, [&request](const std::unique_ptr<Request>& other) {
        return other.get() != &request && other->HoldsPages();
    });
}

bool PdTransferInFlight(Role role, const Request& request) {
    switch (role) {
        case Role::kD:
            return request.IsAnyOf<fsm::RemotePrefilling, fsm::PdTransferring>();
        case Role::kP:
            // Every page-holding state but Finishing, PdTransferring
            // included: SucceededEvent moves a request to Finishing once the
            // peer has read its pages.
            return request.HoldsPages() && !request.Is<fsm::Finishing>();
        case Role::kFused:
            return request.Is<fsm::PdTransferring>();
    }
    return false;
}

}  // namespace tokenspeed
