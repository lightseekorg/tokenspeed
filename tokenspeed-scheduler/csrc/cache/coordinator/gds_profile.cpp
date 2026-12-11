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

#include "cache/coordinator/gds_profile.h"
#include "cache/coordinator/gds_admission_profile.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>
#include <time.h>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

#include <spdlog/spdlog.h>
#include <spdlog/fmt/ranges.h>

namespace tokenspeed {
namespace {
thread_local GdsProfileSink* thread_sink = nullptr;
std::atomic<std::uint64_t> attempts{0};
std::array<std::atomic<std::uint64_t>, 2> domain_attempts{};

std::uint64_t ProcessId() {
#ifdef _WIN32
    return static_cast<std::uint64_t>(_getpid());
#else
    return static_cast<std::uint64_t>(getpid());
#endif
}

std::int64_t WallNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

std::optional<std::int64_t> CpuNs() {
#ifdef CLOCK_THREAD_CPUTIME_ID
    timespec value{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &value) == 0)
        return static_cast<std::int64_t>(value.tv_sec) * 1000000000 + value.tv_nsec;
#endif
    return std::nullopt;
}

std::uint64_t SampleEvery() {
    const char* text = std::getenv("TOKENSPEED_GDS_CPU_PROFILE_EVERY");
    if (text == nullptr) return 0;
    const std::string_view value{text};
    std::uint64_t result{};
    const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), result);
    if (error != std::errc{} || end != value.data() + value.size() || result == 0)
        throw std::invalid_argument("TOKENSPEED_GDS_CPU_PROFILE_EVERY must be a positive integer or unset");
    return result;
}

std::string StateText(const GdsProfileState& s) {
    return fmt::format(
        "{{\"layout_keys\":{},\"points\":{},\"candidates\":[{},{}],\"removed\":[{},{}],"
        "\"copies\":{},\"dropped\":{},\"dirty_routes\":{},\"undo_entries\":{},"
        "\"preview\":{},\"dense_device_view\":{},\"coverage\":{}}}",
        s.layout_keys, s.points, s.candidates[0], s.candidates[1], s.removed[0], s.removed[1], s.copies, s.dropped,
        s.dirty_routes, s.undo_entries, s.preview, s.dense_device_view, s.coverage);
}

void Print(const GdsProfileReport& report) {
    const auto cpu = CpuNs();
    const auto wall = WallNs();
    const auto thread = std::hash<std::thread::id>{}(std::this_thread::get_id());
    spdlog::info(
        "event=gds_cpu_attempt attempt={} pid={} store={} thread={} success={} path={} write_back={} disk={} "
        "demand_tier={} "
        "total_parents=[{},{}] free_parents=[{},{}] layout_cpu_ns={} layout_wall_ns={}",
        report.attempt, report.process, report.store, thread, report.success, report.path, report.write_back,
        report.disk, static_cast<int>(report.demand_tier), report.total_parents[0], report.total_parents[1],
        report.free_parents[0], report.free_parents[1], report.layout_cpu_available ? report.layout_cpu_ns : -1,
        report.layout_wall_ns);
    for (const auto& group : report.layout) {
        std::string histogram;
        for (const auto& [occupancy, count] : group.parent_occupancy) {
            if (!histogram.empty()) histogram += ',';
            histogram += fmt::format("{}:{}", occupancy, count);
        }
        spdlog::info(
            "event=gds_cpu_layout attempt={} pid={} store={} thread={} tier={} group={} attn_kind={} block_tokens={} "
            "packing={} shards={} bound_parents={} partial_parents={} occupied_slots={} indexed_entries={} "
            "potentially_evictable_entries={} parent_occupancy=[{}] free_slots_by_bucket=[{}] "
            "demand_by_bucket=[{}] any_bucket_demand={} same_bucket_pairs={}",
            report.attempt, report.process, report.store, thread, group.tier, group.group,
            static_cast<int>(group.attn_kind), group.block_tokens, group.packing, group.shards, group.bound_parents,
            group.partial_parents, group.occupied_slots, group.indexed_entries, group.potentially_evictable_entries,
            histogram, fmt::join(group.free_slots_by_bucket, ","), fmt::join(group.demand.blocks_by_bucket, ","),
            group.demand.any_bucket_blocks, group.demand.same_bucket_pairs);
    }
    for (const auto& s : report.stages) {
        if (!s.calls) continue;
        spdlog::info(
            "event=gds_cpu_stage attempt={} pid={} store={} thread={} stage={} tier={} calls={} "
            "successful_returns={} failed_returns={} cpu_ns={} self_cpu_ns={} wall_ns={} self_wall_ns={} "
            "max_cpu_ns={} max_wall_ns={} before={} after={} max_cpu_before={} max_cpu_after={}",
            report.attempt, report.process, report.store, thread, GdsProfileStageName(s.stage), s.tier, s.calls,
            s.successful_returns, s.failed_returns, s.cpu_available ? s.cpu_ns : -1,
            s.cpu_available ? s.self_cpu_ns : -1, s.wall_ns, s.self_wall_ns, s.cpu_available ? s.max_cpu_ns : -1,
            s.max_wall_ns, StateText(s.before), StateText(s.after), StateText(s.max_cpu_before),
            StateText(s.max_cpu_after));
    }
    const auto cpu_end = CpuNs();
    spdlog::info("event=gds_cpu_output attempt={} pid={} store={} thread={} cpu_ns={} wall_ns={}", report.attempt,
                 report.process, report.store, thread, cpu && cpu_end ? *cpu_end - *cpu : -1, WallNs() - wall);
}
}  // namespace

GdsAdmissionProfile::GdsAdmissionProfile(const CacheStore& store) {
    if (store.EvictionConfig().policy != PrefixCacheEvictionConfig::Policy::kGds) return;
    const auto every = SampleEvery();
    if (!every) return;
    static std::atomic<std::uint64_t> admissions{};
    attempt_ = ++admissions;
    if (attempt_ % every != 0) return;
    sampled_ = true;
    store_ = reinterpret_cast<std::uintptr_t>(&store);
    cpu_begin_ = CpuNs();
    wall_begin_ = WallNs();
}
GdsAdmissionProfile::~GdsAdmissionProfile() {
    if (!sampled_) return;
    const auto cpu_end = CpuNs();
    const auto wall_ns = WallNs() - wall_begin_;
    const auto cpu_ns = cpu_begin_ && cpu_end ? *cpu_end - *cpu_begin_ : -1;
    spdlog::info("event=gds_admission_cpu attempt={} pid={} store={} thread={} cpu_ns={} wall_ns={}", attempt_,
                 ProcessId(), store_, std::hash<std::thread::id>{}(std::this_thread::get_id()), cpu_ns, wall_ns);
}

GdsProfileSink* SetGdsProfileSinkForThread(GdsProfileSink* sink) {
    return std::exchange(thread_sink, sink);
}

const char* GdsProfileStageName(GdsProfileStage stage) {
    static constexpr std::array names{"Attempt",
                                      "PublishedMirrors",
                                      "MirroredPlacement",
                                      "PlannerInit",
                                      "FitDevice",
                                      "Finish",
                                      "GatherCandidates",
                                      "GatherDeviceCandidates",
                                      "GatherHostCandidates",
                                      "BuildDeviceBatches",
                                      "FractionalBlocks",
                                      "LogicalRecoveryCost",
                                      "ReferenceRecoveryCost",
                                      "AllEligibleDeviceFits",
                                      "ReleaseSafeDeviceCopies",
                                      "DevicePagesInReleaseOrder",
                                      "ReleaseDevicePressure",
                                      "ReleaseDeviceByCapacity",
                                      "ReleaseSharedDevicePages",
                                      "ReleaseCoveredDevicePages",
                                      "ReleaseDevicePages",
                                      "SharedCutCannotPreserve",
                                      "CutCannotPreserve",
                                      "FinishPhysicalFallback",
                                      "EnsureLayout",
                                      "Cover",
                                      "Preserve",
                                      "FundHost",
                                      "BuildDropIndex",
                                      "DropIndexEligible",
                                      "DropIndexAuthoring",
                                      "DropIndexRanks",
                                      "RefreshDropPrologue",
                                      "RefreshDropRoute",
                                      "RefreshRank",
                                      "Drop",
                                      "ReleaseDroppedPoint",
                                      "ApplyChanges",
                                      "Rollback",
                                      "ReservedDemand",
                                      "Fits",
                                      "RecordRemoval",
                                      "ChangeCopy",
                                      "Resolve",
                                      "AddHostRows",
                                      "OptionalHostCopies",
                                      "BuildVictims",
                                      "PlannerCleanup"};
    static_assert(names.size() == static_cast<std::size_t>(GdsProfileStage::Count));
    return names[static_cast<std::size_t>(stage)];
}

std::unique_ptr<GdsPlanDiagnostics> GdsPlanDiagnostics::Start(const CacheStore& store,
                                                              std::span<const BlockPlacementDemand> demand,
                                                              CacheTier demand_tier) {
    if (demand_tier != CacheTier::kDevice && demand_tier != CacheTier::kHost)
        throw std::invalid_argument("GDS CPU profiling supports Device and Host demand only");
    if (demand.size() != store.Groups().size())
        throw std::invalid_argument("GDS CPU profiling demand must cover every cache group");
    static const auto every = SampleEvery();
    if (thread_sink == nullptr && every == 0) return nullptr;
    const auto attempt = attempts.fetch_add(1, std::memory_order_relaxed) + 1;
    const auto ordinal =
        domain_attempts[demand_tier == CacheTier::kDevice ? 0 : 1].fetch_add(1, std::memory_order_relaxed);
    if (thread_sink == nullptr && ordinal % every != 0) return nullptr;
    return std::unique_ptr<GdsPlanDiagnostics>{
        new GdsPlanDiagnostics(store, demand, attempt, thread_sink, demand_tier)};
}

GdsPlanDiagnostics::GdsPlanDiagnostics(const CacheStore& store, std::span<const BlockPlacementDemand> demand,
                                       std::uint64_t attempt, GdsProfileSink* sink, CacheTier demand_tier)
    : report_{.attempt = attempt,
              .process = ProcessId(),
              .store = reinterpret_cast<std::uintptr_t>(&store),
              .write_back = store.WritesBackEvictions(),
              .disk = store.DiskPool() != nullptr,
              .demand_tier = demand_tier},
      sink_{sink} {
    const auto cpu = CpuNs();
    const auto wall = WallNs();
    for (int tier = 0; tier < (store.HostPool() ? 2 : 1); ++tier) {
        const auto& pool = tier == 0 ? store.DevicePool() : *store.HostPool();
        report_.free_parents[tier] = pool.NumEmptyLcmBlocks();
        report_.total_parents[tier] = pool.NumLcmBlocks();
        const auto first = report_.layout.size();
        for (const auto& group : store.Groups()) {
            const auto holes = pool.FreeSlotsByBucket(group.Id());
            report_.layout.push_back({.tier = tier,
                                      .group = group.Id(),
                                      .attn_kind = group.Spec().attn_kind,
                                      .block_tokens = group.Spec().block_granularity,
                                      .packing = pool.Packing(group.Id()),
                                      .shards = group.Allocator().ShardCount(),
                                      .indexed_entries = group.Index().NumEntries(pool),
                                      .potentially_evictable_entries =
                                          static_cast<std::int64_t>(group.Index().PotentiallyEvictableEntries(pool)),
                                      .free_slots_by_bucket = {holes.begin(), holes.end()},
                                      .demand = ((tier == 0) == (demand_tier == CacheTier::kDevice))
                                                    ? demand[group.Id()]
                                                    : BlockPlacementDemand{}});
        }
        // A sampled read-only census. It does not build a recovery layout,
        // acquire references, or affect the candidate enumeration.
        for (std::int32_t parent = 0; parent < pool.NumLcmBlocks(); ++parent) {
            const auto occupied = pool.OccupiedCount(parent + 1);
            if (!occupied) continue;
            const auto group = pool.BoundGroup(parent + 1);
            auto& layout = report_.layout[first + *group];
            ++layout.bound_parents;
            layout.occupied_slots += occupied;
            layout.partial_parents += occupied < layout.packing;
            ++layout.parent_occupancy[occupied];
        }
    }
    const auto cpu_end = CpuNs();
    report_.layout_cpu_available = cpu && cpu_end;
    if (cpu && cpu_end) report_.layout_cpu_ns = *cpu_end - *cpu;
    report_.layout_wall_ns = WallNs() - wall;
}

GdsPlanDiagnostics::~GdsPlanDiagnostics() {
    // Diagnostic output is best effort, including during a failed trial's
    // unwinding. A sink failure cannot change admission or resource ownership.
    try {
        if (sink_)
            sink_->Publish(report_);
        else
            Print(report_);
    } catch (...) {
    }
}

void GdsProfileScope::Begin(GdsProfileStage stage, int tier) {
    stats_ = &diagnostics_->report_.stages[static_cast<std::size_t>(stage) * 3 + static_cast<std::size_t>(tier + 1)];
    begin_state_.emplace(reader_ ? reader_(state_) : GdsProfileState{});
    if (stats_->calls == 0) stats_->before = *begin_state_;
    ++stats_->calls;
    stats_->stage = stage;
    stats_->tier = tier;
    parent_ = std::exchange(diagnostics_->active_, this);
    wall_begin_ = WallNs();
    cpu_begin_ = CpuNs();
}

void GdsProfileScope::End() {
    const auto cpu_end = CpuNs();
    const auto wall = WallNs() - wall_begin_;
    const bool cpu_available = cpu_begin_ && cpu_end;
    const auto cpu = cpu_available ? *cpu_end - *cpu_begin_ : 0;
    stats_->cpu_available &= cpu_available && children_cpu_available_;
    stats_->cpu_ns += cpu;
    stats_->self_cpu_ns += cpu - children_cpu_ns_;
    stats_->wall_ns += wall;
    stats_->self_wall_ns += wall - children_wall_ns_;
    stats_->max_wall_ns = std::max(stats_->max_wall_ns, wall);
    if (result_) {
        stats_->successful_returns += *result_;
        stats_->failed_returns += !*result_;
    }
    if (reader_) stats_->after = reader_(state_);
    if (cpu > stats_->max_cpu_ns) {
        stats_->max_cpu_ns = cpu;
        stats_->max_cpu_before = *begin_state_;
        stats_->max_cpu_after = stats_->after;
    }
    diagnostics_->active_ = parent_;
    if (parent_) {
        parent_->children_cpu_ns_ += cpu;
        parent_->children_wall_ns_ += wall;
        parent_->children_cpu_available_ &= cpu_available && children_cpu_available_;
    }
}

}  // namespace tokenspeed
