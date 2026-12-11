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
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "cache/coordinator/cache_store.h"

namespace tokenspeed {

enum class GdsProfileStage {
    Attempt,
    PublishedMirrors,
    MirroredPlacement,
    PlannerInit,
    FitDevice,
    Finish,
    GatherCandidates,
    GatherDeviceCandidates,
    GatherHostCandidates,
    BuildDeviceBatches,
    FractionalBlocks,
    LogicalRecoveryCost,
    ReferenceRecoveryCost,
    AllEligibleDeviceFits,
    ReleaseSafeDeviceCopies,
    DevicePagesInReleaseOrder,
    ReleaseDevicePressure,
    ReleaseDeviceByCapacity,
    ReleaseSharedDevicePages,
    ReleaseCoveredDevicePages,
    ReleaseDevicePages,
    SharedCutCannotPreserve,
    CutCannotPreserve,
    FinishPhysicalFallback,
    EnsureLayout,
    Cover,
    Preserve,
    FundHost,
    BuildDropIndex,
    DropIndexEligible,
    DropIndexAuthoring,
    DropIndexRanks,
    RefreshDropPrologue,
    RefreshDropRoute,
    RefreshRank,
    Drop,
    ReleaseDroppedPoint,
    ApplyChanges,
    Rollback,
    ReservedDemand,
    Fits,
    RecordRemoval,
    ChangeCopy,
    Resolve,
    AddHostRows,
    OptionalHostCopies,
    BuildVictims,
    PlannerCleanup,
    Count
};

// These are plan-local sizes, not extra queries of the live recovery index.
struct GdsProfileState {
    std::uint64_t layout_keys{0};
    std::uint64_t points{0};
    std::array<std::uint64_t, 2> candidates{};
    std::array<std::uint64_t, 2> removed{};
    std::uint64_t copies{0};
    std::uint64_t dropped{0};
    std::uint64_t dirty_routes{0};
    std::uint64_t undo_entries{0};
    bool preview{false};
    bool dense_device_view{false};
    bool coverage{false};
};

struct GdsProfileLayout {
    int tier;
    std::uint32_t group;
    AttnKind attn_kind;
    std::int32_t block_tokens;
    std::int32_t packing;
    std::int32_t shards;
    std::int64_t occupied_slots{0};
    std::int64_t bound_parents{0};
    std::int64_t partial_parents{0};
    std::int64_t indexed_entries;
    std::int64_t potentially_evictable_entries;
    // Occupied child slots -> number of physical parents with that occupancy.
    std::map<std::int32_t, std::uint64_t> parent_occupancy;
    std::vector<std::int64_t> free_slots_by_bucket;
    BlockPlacementDemand demand;
};

struct GdsProfileStageStats {
    GdsProfileStage stage{};
    int tier{-1};
    std::uint64_t calls{0};
    std::uint64_t successful_returns{0};
    std::uint64_t failed_returns{0};
    std::int64_t cpu_ns{0};
    std::int64_t self_cpu_ns{0};
    std::int64_t wall_ns{0};
    std::int64_t self_wall_ns{0};
    std::int64_t max_cpu_ns{0};
    std::int64_t max_wall_ns{0};
    bool cpu_available{true};
    GdsProfileState before;
    GdsProfileState after;
    GdsProfileState max_cpu_before;
    GdsProfileState max_cpu_after;
};

struct GdsProfileReport {
    std::uint64_t attempt;
    std::uint64_t process;
    std::uintptr_t store;
    bool write_back;
    bool disk;
    CacheTier demand_tier;
    bool success{false};
    const char* path{"unfinished"};
    std::array<std::int32_t, 2> free_parents{};
    std::array<std::int32_t, 2> total_parents{};
    std::int64_t layout_cpu_ns{0};
    std::int64_t layout_wall_ns{0};
    bool layout_cpu_available{true};
    std::vector<GdsProfileLayout> layout;
    // Three slots per stage: no tier, Device, Host. No per-call allocation.
    std::array<GdsProfileStageStats, static_cast<std::size_t>(GdsProfileStage::Count) * 3> stages{};
};

class GdsProfileSink {
public:
    virtual ~GdsProfileSink() = default;
    virtual void Publish(const GdsProfileReport& report) = 0;
};

// An optional embedding sink replaces text logging on this thread. Its lifetime
// must cover the planning attempts it records. Returns the previous sink.
GdsProfileSink* SetGdsProfileSinkForThread(GdsProfileSink* sink);
const char* GdsProfileStageName(GdsProfileStage stage);

class GdsProfileScope;

class GdsPlanDiagnostics {
public:
    // With no sink, TOKENSPEED_GDS_CPU_PROFILE_EVERY=N samples one in N calls.
    // Unset means disabled: no clocks, layout census, or report allocation.
    static std::unique_ptr<GdsPlanDiagnostics> Start(const CacheStore& store,
                                                     std::span<const BlockPlacementDemand> demand,
                                                     CacheTier demand_tier);
    ~GdsPlanDiagnostics();
    GdsPlanDiagnostics(const GdsPlanDiagnostics&) = delete;
    GdsPlanDiagnostics& operator=(const GdsPlanDiagnostics&) = delete;
    void Outcome(bool success, const char* path) {
        report_.success = success;
        report_.path = path;
    }

private:
    friend class GdsProfileScope;
    GdsPlanDiagnostics(const CacheStore& store, std::span<const BlockPlacementDemand> demand, std::uint64_t attempt,
                       GdsProfileSink* sink, CacheTier demand_tier);
    GdsProfileReport report_;
    GdsProfileSink* sink_;
    GdsProfileScope* active_{nullptr};
};

class GdsProfileScope {
public:
    using StateReader = GdsProfileState (*)(const void*);
    GdsProfileScope(GdsPlanDiagnostics* diagnostics, GdsProfileStage stage, int tier, StateReader reader,
                    const void* state)
        : diagnostics_{diagnostics}, reader_{reader}, state_{state} {
        if (diagnostics_) Begin(stage, tier);
    }
    ~GdsProfileScope() {
        if (diagnostics_) End();
    }
    GdsProfileScope(const GdsProfileScope&) = delete;
    GdsProfileScope& operator=(const GdsProfileScope&) = delete;
    bool Return(bool result) {
        result_ = result;
        return result;
    }

private:
    void Begin(GdsProfileStage stage, int tier);
    void End();
    GdsPlanDiagnostics* diagnostics_;
    GdsProfileStageStats* stats_{nullptr};
    GdsProfileScope* parent_{nullptr};
    StateReader reader_;
    const void* state_;
    std::optional<bool> result_;
    std::optional<std::int64_t> cpu_begin_;
    std::int64_t wall_begin_{0};
    std::int64_t children_cpu_ns_{0};
    std::int64_t children_wall_ns_{0};
    bool children_cpu_available_{true};
    std::optional<GdsProfileState> begin_state_;
};

}  // namespace tokenspeed
