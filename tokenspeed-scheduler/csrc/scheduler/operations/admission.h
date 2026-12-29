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

// Admission helpers the scheduler and its lone-request recovery
// (LoneRequestRecovery) share.

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "cache/coordinator/cache_coordinator.h"
#include "scheduler/execution_plan.h"
#include "scheduler/request.h"
#include "scheduler/types.h"

namespace tokenspeed {

// Plan-build-scoped tracker for Host-primary block copies (CoW and
// HostCompact) and fresh Host-primary zeroes. Attaches a non-owning RAII
// CacheBlockReleaseObserver to each destination block so any entry whose block
// is released later in the same plan (abort, eviction, deduplication, reclaim,
// or follow-up compaction) marks itself dead automatically before the slot
// returns to HostPool. Live entries are flushed into ExecutionPlan::pages_to_copy
// and ExecutionPlan::pages_to_zero once at the end of plan construction.
class PendingHostCopies {
public:
    explicit PendingHostCopies(std::size_t num_groups);
    PendingHostCopies(const PendingHostCopies&) = delete;
    PendingHostCopies& operator=(const PendingHostCopies&) = delete;
    ~PendingHostCopies() = default;

    // Records one Host-primary block copy for `group_index`, composing chains
    // from earlier copies in this plan onto their original source, converting
    // copies from freshly-zeroed blocks into zeroes, and skipping round-trip
    // self-copies. Returns true iff a copy entry was emitted.
    bool RecordCopy(std::size_t group_index, std::int32_t source_page, std::int32_t destination_page,
                    std::uint64_t source_generation, const CacheBlockRef& destination);
    // Records one freshly allocated Host-primary block to zero for `group_index`.
    void RecordZero(std::size_t group_index, std::int32_t page, const CacheBlockRef& block);

    bool AnyLiveCopies() const noexcept { return live_copies_ > 0; }
    bool IsLiveDestination(std::size_t group_index, const CacheBlock& block) const;
    bool IsLiveZero(std::size_t group_index, const CacheBlock& block) const;
    bool IsFilledByPlan(std::size_t group_index, const CacheBlock& block) const {
        return IsLiveDestination(group_index, block) || IsLiveZero(group_index, block);
    }

    // Appends all surviving Host copies to `plan.pages_to_copy` and surviving
    // Host zeroes to `plan.pages_to_zero`, detaching observers. Returns true
    // iff at least one live Host copy was emitted.
    bool Flush(ExecutionPlan& plan, std::span<const std::string> cache_group_ids);

private:
    struct CopyEntry {
        PendingHostCopies* owner{nullptr};
        std::int32_t source_page{0};
        std::int32_t destination_page{0};
        bool alive{true};
        CacheBlockReleaseObserver observer;

        static void OnRelease(void* context) noexcept;
    };

    struct ZeroEntry {
        std::int32_t page{0};
        bool alive{true};
        CacheBlockReleaseObserver observer;

        static void OnRelease(void* context) noexcept;
    };

    struct GroupState {
        std::deque<CopyEntry> copies;
        std::deque<ZeroEntry> zeroes;
        // Indexed by destination CacheBlock::Generation(); retained even after
        // an intermediate block dies so chained moves compose onto the
        // pre-plan source.
        std::unordered_map<std::uint64_t, CopyEntry*> copy_by_dst_gen;
        std::unordered_map<std::uint64_t, ZeroEntry*> zero_by_gen;
    };

    void recordZero(GroupState& group, std::int32_t page, const CacheBlockRef& block);

    std::vector<GroupState> groups_;
    std::size_t live_copies_{0};
};

// Records an admission's fresh pages (to zero) and copies on the plan (or into
// `host_copies` for Host-primary groups), a copy from a block an earlier copy
// of the plan fills reading that copy's source. Asserts that each copy
// destination is written once and never zeroed in the plan. cache_group_ids
// names the plan's groups in coordinator order.
void RecordAdmittedPages(ExecutionPlan& plan, PendingHostCopies& host_copies,
                         std::span<const std::string> cache_group_ids, const CacheStore& store,
                         std::span<const BlockTable> tables, const AdmissionResult& result);
void RecordAdmittedPages(ExecutionPlan& plan, PendingHostCopies& host_copies,
                         std::span<const std::string> cache_group_ids, const CacheStore& store,
                         std::span<const GroupDemand> demands, const AdmissionResult& result);

// The copy-in blocks a step's admission deals with: every one the request
// holds (held: for a step that reserves for a copy-in point or publishes the
// one it holds them for), and the ones its publication spends.
struct StepCopyIns {
    std::span<std::vector<CacheBlockRef>> held;
    std::span<std::vector<CacheBlockRef>> spent;
};
StepCopyIns StepCopyInsOf(Request& request, const RequestProgress& progress, std::optional<CopyInPoint> copy_in_point);

// Whether a request other than `request` holds pages.
bool OthersHoldPages(std::span<const std::unique_ptr<Request>> requests, const Request& request);

// Whether a PD transfer is out against the request's pages on this role.
bool PdTransferInFlight(Role role, const Request& request);

}  // namespace tokenspeed
