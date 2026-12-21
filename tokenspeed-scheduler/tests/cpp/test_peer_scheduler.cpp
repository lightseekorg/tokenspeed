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

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "cache/coordinator/admission_planner.h"
#include "cache/prefix/prefix_hasher.h"
#include "cache/tier/peer_exports.h"
#include "cache_test_access.h"
#include "integration_test_helper.h"
#include "cache_event_test_sink.h"
#include "unit_test_helper.h"

namespace tokenspeed::test {
namespace {

constexpr std::int32_t kP = 2;
constexpr std::int64_t kLookupTimeoutUs = 100;

// One full-history group, and with `hybrid` a sliding window and a State
// group too.
SchedulerConfig PeerConfigFor(const std::string& name, bool hybrid = false) {
    SchedulerConfig cfg{};
    cfg.prefix_granularity = kP;
    cfg.device_allocator.total_pages = 32;
    cfg.host_allocator.total_pages = 32;
    cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
    cfg.max_scheduled_tokens = 64;
    cfg.max_batch_size = 8;
    cfg.max_resident_requests = cfg.max_batch_size;
    cfg.cache_groups.push_back(CacheGroupConfig{
        .group_id = "full_attention",
        .block_granularity = kP,
        .total_pages = cfg.device_allocator.total_pages,
        .attn_kind = AttnKind::kFull,
    });
    if (hybrid) {
        cfg.cache_groups.push_back(CacheGroupConfig{
            .group_id = "sliding_attention",
            .block_granularity = kP,
            .total_pages = cfg.device_allocator.total_pages,
            .attn_kind = AttnKind::kSlidingWindow,
            .sliding_window_tokens = 2 * kP,
        });
        cfg.cache_groups.push_back(CacheGroupConfig{
            .group_id = "linear_attention",
            .block_granularity = 0,
            .total_pages = cfg.device_allocator.total_pages,
            .attn_kind = AttnKind::kState,
        });
    }
    cfg.peer_config = PeerConfig{.name = name,
                                 .incarnation = 7,
                                 .max_leases = 8,
                                 .soft_pin_us = 1000,
                                 .hard_pin_us = 1000,
                                 .lookup_timeout_us = kLookupTimeoutUs,
                                 .min_fetch_tokens = kP,
                                 .landing_tier = PeerLandingTier::kHost,
                                 .max_host_landing_bytes = 24,
                                 .host_ready_timeout_us = 1000,
                                 .host_block_bytes = std::vector<std::int64_t>(cfg.cache_groups.size(), 1),
                                 .host_rank_count = 1};
    SetTestSnapshotPool(cfg);
    return WithHostPackingFromDevice(cfg);
}

ExecutionPlan Plan(Scheduler& scheduler) {
    return scheduler.NextExecutionPlan(Scheduler::PlanOptions{.allow_prefill = true, .apply_prefill_watermark = false});
}

template <typename Batch>
std::vector<std::uint32_t> CacheOpIds(const ExecutionPlan& plan) {
    std::vector<std::uint32_t> ids;
    for (const Operation& op : plan.Operations()) {
        if (const auto* cache = std::get_if<CacheOperation>(&op)) {
            if (const auto* batch = std::get_if<Batch>(cache)) {
                ids.insert(ids.end(), batch->op_ids.begin(), batch->op_ids.end());
            }
        }
    }
    return ids;
}

template <typename Event>
void Send(Scheduler& scheduler, Event event) {
    ExecutionEvent execution_event;
    execution_event.With(std::move(event));
    scheduler.Advance(std::move(execution_event));
}

// The prefill rows of `plan`'s batch, as (request id, prefix it extends).
std::vector<std::pair<std::string, std::int32_t>> PrefillRows(const ExecutionPlan& plan) {
    std::vector<std::pair<std::string, std::int32_t>> rows;
    if (const ForwardBatch* batch = FindForwardBatch(plan)) {
        for (std::size_t i = 0; i < batch->request_ids.size(); ++i) {
            if (i < batch->extend_prefix_lens.size()) {
                rows.emplace_back(batch->request_ids[i], batch->extend_prefix_lens[i]);
            }
        }
    }
    return rows;
}

// The holder's runtime half, as the engine host runs it: every message is
// answered at once from the scheduler's reads, and what it changes is queued
// for the next round's head, ahead of every other event.
class HolderServicer {
public:
    explicit HolderServicer(Scheduler& holder) : holder_{holder} {}

    PeerAnswer Lookup(const PeerLookupRequest& request) {
        const cache::PeerLookup lookup{.lease = request.lease,
                                       .prefix_hashes = request.prefix_hashes,
                                       .tokens = request.tokens,
                                       .max_tokens = request.max_tokens};
        const std::size_t pending_new =
            unsynced_new_leases_.size() - (unsynced_new_leases_.contains(request.lease) ? 1u : 0u);
        const PeerAnswer answer = holder_.AnswerPeerLookup(lookup, pending_new, /*include_disk=*/true);
        if (answer.num_tokens > 0 && !holder_.PeerLeaseCanPin(request.lease) && !holder_.PeerLeaseHeld(request.lease)) {
            unsynced_new_leases_.insert(request.lease);
        }
        lookups_.insert_or_assign(request.lease.id, Record{.lookup = lookup, .answer = answer, .lookup_synced = false});
        pinned_at_.erase(request.lease.id);
        if (answer.num_tokens > 0 || holder_.PeerLeaseCanPin(request.lease)) {
            pending_.With(lookup);
        }
        return answer;
    }
    PeerAnswer Pin(const PeerLeaseId& lease) {
        const auto& record = lookups_.at(lease.id);
        const bool can_pin =
            record.answer.num_tokens > 0 &&
            (!record.lookup_synced || holder_.PeerLeaseCanPin(lease) || holder_.PeerLeaseHeld(lease)) &&
            holder_.PeerPagesMatch(record.lookup, record.answer.num_tokens, record.answer.pages);
        if (can_pin && pinned_at_.try_emplace(lease.id, holder_.PlanCalls()).second) {
            pending_.With(
                cache::PeerPin{.lease = lease, .num_tokens = record.answer.num_tokens, .pages = record.answer.pages});
        }
        return PeerAnswer{.lease = lease,
                          .kind = PeerAnswerKind::kPin,
                          .num_tokens = record.answer.num_tokens,
                          .pages = record.answer.pages,
                          .held = can_pin};
    }
    PeerAnswer Release(const PeerLeaseId& lease, bool demote) {
        // Untouched from the pin: no plan or cache clear ran since it, or its pin held.
        const auto pinned = pinned_at_.find(lease.id);
        const bool held =
            pinned != pinned_at_.end() && (holder_.PlanCalls() == pinned->second || holder_.PeerLeaseHeld(lease));
        lookups_.erase(lease.id);
        pinned_at_.erase(lease.id);
        pending_.With(cache::PeerRelease{.lease = lease, .demote = demote && held});
        return PeerAnswer{.lease = lease, .kind = PeerAnswerKind::kRelease, .held = held};
    }
    // The next round's head: the clock, then the queued changes in order.
    void Head(std::int64_t now_us = 0) {
        ExecutionEvent event;
        event.With(cache::PeerTick{.now_us = now_us});
        for (auto& queued : pending_.Events()) {
            std::visit([&](auto& inner) { event.With(std::move(inner)); }, queued);
        }
        pending_ = ExecutionEvent{};
        for (auto& [id, record] : lookups_) {
            record.lookup_synced = true;
        }
        unsynced_new_leases_.clear();
        holder_.Advance(std::move(event));
    }
    const PeerAnswer& Answer(const PeerLeaseId& lease) const { return lookups_.at(lease.id).answer; }

private:
    struct Record {
        cache::PeerLookup lookup;
        PeerAnswer answer;
        bool lookup_synced{false};
    };
    Scheduler& holder_;
    ExecutionEvent pending_;
    std::map<std::uint64_t, Record> lookups_;
    std::map<std::uint64_t, std::int64_t> pinned_at_;
    std::unordered_set<PeerLeaseId, PeerLeaseIdHash> unsynced_new_leases_;
};

class PeerPrefillProgressTest : public ::testing::TestWithParam<PrefillSchedulingPolicyKind> {
protected:
    SchedulerConfig Config(int pages) const {
        SchedulerConfig cfg = PeerConfigFor("reader");
        cfg.role = Role::kP;
        cfg.prefill_scheduling_policy = GetParam();
        cfg.device_allocator.total_pages = pages;
        cfg.max_scheduled_tokens = 4;
        cfg.cache_groups = {
            {.group_id = "kv",
             .block_granularity = 2,
             .total_pages = pages,
             .attn_kind = AttnKind::kFull,
             .transfer_policy = CacheTransferPolicy::FullSuffix},
            {.group_id = "state",
             .block_granularity = 0,
             .total_pages = pages,
             .attn_kind = AttnKind::kState,
             .transfer_policy = CacheTransferPolicy::LatestSnapshot},
        };
        cfg.peer_config->versioned_shards = true;
        cfg.peer_config->host_block_bytes = {1, 1};
        cfg.prefix_cache_evict_policy = "gds";
        cfg.prefix_cache_gds_prefill_cost = std::array{1.0, 0.5};
        SetTestSnapshotPool(cfg);
        return WithHostPackingFromDevice(cfg);
    }
};

TEST_P(PeerPrefillProgressTest, HostFetchOverlapsResidentWithoutConsumingItsDevicePages) {
    Scheduler scheduler{Config(14)};
    Scheduler control{Config(14)};
    for (auto* instance : {&scheduler, &control}) {
        instance->SubmitRequests({{.request_id = "A", .tokens = MakeAlignedTokens(7, 2)}});
        Send(*instance, pd::BootstrappedEvent{"A"});
    }
    scheduler.SubmitRequests({{.request_id = "B", .peer_holder = "holder", .tokens = MakeAlignedTokens(7, 2, 100)}});
    Send(scheduler, pd::BootstrappedEvent{"B"});

    PeerLeaseId landing;
    for (int chunk = 0; chunk < 3; ++chunk) {
        SCOPED_TRACE(chunk);
        const auto plan = Plan(scheduler);
        const auto alone = Plan(control);
        ASSERT_NE(FindForwardBatch(plan), nullptr);
        EXPECT_EQ(PrefillRows(plan), PrefillRows(alone));
        EXPECT_EQ(PrefillRows(plan), (std::vector<std::pair<std::string, std::int32_t>>{{"A", chunk * 4}}));
        EXPECT_EQ(scheduler.EmptyLcmBlocks(), control.EmptyLcmBlocks());
        EXPECT_EQ(scheduler.ActiveLcmBlocks(), control.ActiveLcmBlocks());
        if (chunk == 0) {
            const auto lookups = scheduler.TakePeerLookups();
            ASSERT_EQ(lookups.size(), 1u);
            Send(scheduler, cache::PeerLookupAnswered{.lease = lookups.front().lease, .num_tokens = 12});
        } else if (chunk == 1) {
            ASSERT_EQ(plan.peer_fetches.size(), 1u);
            const auto& fetch = plan.peer_fetches.front();
            landing = fetch.lease;
            EXPECT_EQ(fetch.request_id, "B");
            ASSERT_FALSE(fetch.destinations.empty());
            EXPECT_TRUE(std::ranges::all_of(fetch.destinations,
                                            [](const auto& page) { return page.tier == CacheTier::kHost; }));
        } else {
            EXPECT_EQ(scheduler.GetPeerStats().landing_requests, 1u);
            EXPECT_TRUE(plan.peer_fetches.empty());
        }
        Send(scheduler, forward::ExtendResult{"A", {}});
        Send(control, forward::ExtendResult{"A", {}});
        for (const auto op : CacheOpIds<WriteBackBatch>(plan)) Send(scheduler, cache::WriteBackDone{.op_id = op});
        for (const auto op : CacheOpIds<WriteBackBatch>(alone)) Send(control, cache::WriteBackDone{.op_id = op});
    }
    Send(scheduler, cache::PeerFetchDone{.request_id = "B", .num_tokens = 12, .lease = landing});
    std::vector<std::string> completed;
    for (int round = 0; round < 12 && completed.size() < 2; ++round) {
        const auto plan = Plan(scheduler);
        for (const auto& [id, prefix] : PrefillRows(plan)) {
            if (id == "B") {
                EXPECT_EQ(prefix, 12);
                EXPECT_FALSE(CacheOpIds<LoadBackBatch>(plan).empty());
            }
            Send(scheduler, forward::ExtendResult{id, {17}});
        }
        for (auto op : CacheOpIds<LoadBackBatch>(plan)) Send(scheduler, cache::LoadBackDone{.op_id = op});
        for (auto op : CacheOpIds<WriteBackBatch>(plan)) Send(scheduler, cache::WriteBackDone{.op_id = op});
        if (plan.remote_decode) {
            for (const auto& id : plan.remote_decode->request_ids) {
                completed.push_back(id);
                Send(scheduler, pd::SucceededEvent{id});
            }
        }
    }
    EXPECT_EQ(completed, (std::vector<std::string>{"A", "B"}));
}

void LandPeerPrefixBesideResident(Scheduler& reader, std::vector<std::int32_t> peer_tokens) {
    reader.SubmitRequests({{.request_id = "resident", .tokens = MakeAlignedTokens(24, kP)},
                           {.request_id = "peer", .peer_holder = "holder", .tokens = std::move(peer_tokens)}});
    Send(reader, pd::BootstrappedEvent{"resident"});
    Send(reader, pd::BootstrappedEvent{"peer"});

    Plan(reader);
    const auto lookups = reader.TakePeerLookups();
    ASSERT_EQ(lookups.size(), 1u);
    Send(reader, forward::ExtendResult{"resident", {}});
    Send(reader, cache::PeerLookupAnswered{.lease = lookups.front().lease, .num_tokens = 12});
    const auto fetching = Plan(reader);
    ASSERT_EQ(fetching.peer_fetches.size(), 1u);
    Send(reader, forward::ExtendResult{"resident", {}});
    Send(reader, cache::PeerFetchDone{.request_id = "peer", .num_tokens = 12, .lease = fetching.peer_fetches[0].lease});
}

TEST_P(PeerPrefillProgressTest, AConfirmedHostSuffixCompletesBesideTheYieldingResident) {
    auto cfg = Config(64);
    cfg.max_scheduled_tokens = 8;
    cfg.prefill_chunk_yield_tokens = 4;
    Scheduler reader{WithNoStoreHold(cfg)};
    ASSERT_NO_FATAL_FAILURE(LandPeerPrefixBesideResident(reader, MakeAlignedTokens(7, kP, 100)));

    const auto carried = Plan(reader);
    const auto* batch = FindForwardBatch(carried);
    ASSERT_NE(batch, nullptr);
    EXPECT_EQ(batch->request_ids, (std::vector<std::string>{"peer", "resident"}));
    EXPECT_EQ(batch->input_lengths, (std::vector<std::int32_t>{2, 6}));
    EXPECT_EQ(batch->extend_prefix_lens.front(), 12);
    EXPECT_FALSE(CacheOpIds<LoadBackBatch>(carried).empty());
}

TEST_P(PeerPrefillProgressTest, AConfirmedHostPrefixYieldsBudgetBeforeAdmissionChecksTheJunction) {
    auto cfg = Config(64);
    cfg.max_scheduled_tokens = 8;
    cfg.prefill_chunk_yield_tokens = 4;
    Scheduler reader{WithNoStoreHold(cfg)};

    // Publish 14 shared KV tokens. The seed's final State belongs to its own last page.
    auto peer_tokens = MakeAlignedTokens(8, kP, 100);
    auto seed_tokens = peer_tokens;
    seed_tokens[14] += 1000;
    reader.SubmitRequests({{.request_id = "seed", .tokens = std::move(seed_tokens)}});
    Send(reader, pd::BootstrappedEvent{"seed"});
    Plan(reader);
    Send(reader, forward::ExtendResult{"seed", {}});
    Plan(reader);
    Send(reader, forward::ExtendResult{"seed", {17}});
    const auto handoff = Plan(reader);
    ASSERT_TRUE(handoff.remote_decode);
    Send(reader, pd::SucceededEvent{"seed"});

    // The landing at 12 leaves four tokens. Exact admission sees the KV junction at 14.
    ASSERT_NO_FATAL_FAILURE(LandPeerPrefixBesideResident(reader, std::move(peer_tokens)));
    const auto plan = Plan(reader);
    const auto* batch = FindForwardBatch(plan);
    ASSERT_NE(batch, nullptr);
    EXPECT_EQ(batch->request_ids, (std::vector<std::string>{"resident"}));
    EXPECT_EQ(batch->input_lengths, (std::vector<std::int32_t>{4}));
}

INSTANTIATE_TEST_SUITE_P(SerialPolicies, PeerPrefillProgressTest,
                         ::testing::Values(PrefillSchedulingPolicyKind::kFifo,
                                           PrefillSchedulingPolicyKind::kShortPrefillFirst));

// Two replicas of one deployment: a holder that holds a prefix and a reader
// that is asked to continue it; the test relays their messages as the
// runtime would.
class PeerPair {
protected:
    PeerPair(const SchedulerConfig& holder, const SchedulerConfig& reader)
        : holder_{holder}, reader_{reader}, servicer_{holder_} {}

    // Relays the reader's lookups to the holder and the answers back.
    void RelayLookups() {
        for (const PeerLookupRequest& lookup : reader_.TakePeerLookups()) {
            EXPECT_EQ(lookup.holder, "holder");
            const PeerAnswer answer = servicer_.Lookup(lookup);
            Send(reader_, cache::PeerLookupAnswered{.lease = answer.lease, .num_tokens = answer.num_tokens});
        }
    }

    // Runs a landing as the runtime does: pins it at the holder, (reads,)
    // releases it and reports the boundary confirmed. The holder's head runs
    // between the pin and the release when `head_between` is set.
    std::int32_t Fetch(const PeerFetchOperation& fetch, bool read_succeeds, bool head_between = false) {
        const PeerAnswer pinned = servicer_.Pin(fetch.lease);
        // Every destination has a holder page at its slot.
        const PeerAnswer& looked_up = servicer_.Answer(fetch.lease);
        const std::int32_t looked_up_tokens = looked_up.num_tokens;
        for (const PeerPage& destination : fetch.destinations) {
            EXPECT_TRUE(std::ranges::any_of(looked_up.pages,
                                            [&](const PeerPage& page) {
                                                return page.group_id == destination.group_id &&
                                                       page.slot == destination.slot;
                                            }))
                << "slot " << destination.slot;
        }
        if (head_between) {
            servicer_.Head();
            Plan(holder_);
        }
        // Release erases the lookup entry that `looked_up` references.
        const PeerAnswer released = servicer_.Release(fetch.lease, read_succeeds && pinned.held);
        const std::int32_t confirmed =
            read_succeeds && pinned.held && released.held && looked_up_tokens == fetch.end_tokens ? fetch.end_tokens
                                                                                                  : fetch.begin_tokens;
        Send(reader_, cache::PeerFetchDone{.request_id = fetch.request_id, .num_tokens = confirmed});
        servicer_.Head();
        return confirmed;
    }

    Scheduler holder_;
    Scheduler reader_;
    HolderServicer servicer_;
};

// A holder that computed the prompt itself, on full-history and hybrid group
// sets.
struct PeerCacheScenario {
    const char* name;
    bool hybrid;
    bool gds;
    SchedulerConfig::HostWritePolicy reader_write_policy;
};

constexpr PeerCacheScenario kPeerCacheScenarios[] = {
    {"Full", false, false, SchedulerConfig::HostWritePolicy::kWriteThrough},
    {"Hybrid", true, false, SchedulerConfig::HostWritePolicy::kWriteThrough},
    {"HybridGdsWriteThrough", true, true, SchedulerConfig::HostWritePolicy::kWriteThrough},
    {"HybridGdsWriteBackReader", true, true, SchedulerConfig::HostWritePolicy::kWriteBack},
};

SchedulerConfig PeerPolicyConfig(SchedulerConfig config, const PeerCacheScenario& scenario,
                                 SchedulerConfig::HostWritePolicy write_policy) {
    config.host_write_policy = write_policy;
    if (scenario.gds) {
        config.prefix_cache_evict_policy = "gds";
        config.prefix_cache_gds_prefill_cost = std::array{1.0, 0.5};
    }
    return WithNoStoreHold(std::move(config));
}

// The holder writes through so the H2D-before-PIN case has completed Host
// copies. The reader exercises both policies and both landing tiers.
class PeerSchedulerTest : public ::testing::TestWithParam<PeerCacheScenario>, protected PeerPair {
protected:
    PeerSchedulerTest()
        : PeerPair(PeerPolicyConfig(PeerConfigFor("holder", GetParam().hybrid), GetParam(),
                                    SchedulerConfig::HostWritePolicy::kWriteThrough),
                   PeerPolicyConfig(PeerConfigFor("reader", GetParam().hybrid), GetParam(),
                                    GetParam().reader_write_policy)) {}

    // The holder prefills `tokens` and finishes, publishing them.
    ExecutionPlan HolderComputes(const std::vector<std::int32_t>& tokens) {
        holder_.SubmitRequests({RequestSpec{.request_id = "h", .tokens = tokens, .max_new_tokens = 1}});
        const ExecutionPlan plan = Plan(holder_);
        EXPECT_EQ(PrefillRows(plan).size(), 1u);
        Send(holder_, forward::ExtendResult{.request_id = "h", .tokens = {7}});
        Send(holder_, forward::Finish{.request_id = "h"});
        return Plan(holder_);
    }
};

INSTANTIATE_TEST_SUITE_P(Groups, PeerSchedulerTest, ::testing::ValuesIn(kPeerCacheScenarios),
                         [](const ::testing::TestParamInfo<PeerCacheScenario>& info) { return info.param.name; });

TEST_P(PeerSchedulerTest, RenewedPinRequiresExactCheckpointAndEveryOriginalBlock) {
    const auto tokens = MakeAlignedTokens(8, kP);
    HolderComputes(tokens);
    auto longer = tokens;
    longer.push_back(666);
    reader_.SubmitRequests({RequestSpec{.request_id = "read", .peer_holder = "holder", .tokens = longer}});
    Plan(reader_);
    const auto lookups = reader_.TakePeerLookups();
    ASSERT_EQ(lookups.size(), 1u);
    const auto& request = lookups.front();
    cache::PeerLookup checkpoint{.lease = request.lease,
                                 .prefix_hashes = request.prefix_hashes,
                                 .tokens = request.tokens,
                                 .max_tokens = request.max_tokens};
    const auto answer = holder_.AnswerPeerLookup(checkpoint, /*pending_new_leases=*/0, /*include_disk=*/true);
    ASSERT_GT(answer.num_tokens, 0);
    checkpoint.max_tokens = answer.num_tokens;
    checkpoint.prefix_hashes.resize(answer.num_tokens / kP);
    checkpoint.tokens.resize(answer.num_tokens);
    ASSERT_TRUE(holder_.ApplyPeerExport(checkpoint, 1));
    cache::PeerPin pin{.lease = request.lease, .num_tokens = answer.num_tokens, .pages = answer.pages};
    const auto mapping = pin.pages;
    ASSERT_FALSE(mapping.empty());
    pin.pages.back().block_id += 1;
    holder_.ApplyPeerExport(pin, 4'000'001, &checkpoint);
    EXPECT_FALSE(holder_.PeerLeaseHeld(pin.lease));
    EXPECT_EQ(holder_.GetPeerStats().pinned_blocks, 0u);
    pin.pages = mapping;
    --pin.num_tokens;
    holder_.ApplyPeerExport(pin, 4'000'002, &checkpoint);
    EXPECT_FALSE(holder_.PeerLeaseHeld(pin.lease));
    ++pin.num_tokens;
    holder_.ApplyPeerExport(pin, 4'000'003, &checkpoint);
    EXPECT_TRUE(holder_.PeerLeaseHeld(pin.lease));
    holder_.ApplyPeerExport(cache::PeerRelease{.lease = pin.lease}, 4'000'004);
    EXPECT_EQ(holder_.GetPeerStats().pinned_blocks, 0u);

    pin.pages.back().block_id += 1;
    EXPECT_FALSE(holder_.PinPeerOffer(checkpoint, pin, 4'000'005));
    pin.pages = mapping;
    ASSERT_TRUE(holder_.PinPeerOffer(checkpoint, pin, 4'000'006));
    EXPECT_FALSE(holder_.PinPeerOffer(checkpoint, pin, 4'000'007));
    const auto held = holder_.GetPeerStats().pinned_blocks;
    ASSERT_GT(held, 0u);
    holder_.ApplyPeerExport(cache::PeerRelease{.lease = pin.lease}, 4'000'008);
    Send(holder_, cache::PeerTick{.now_us = 100'000'000});
    EXPECT_EQ(holder_.GetPeerStats().pinned_blocks, held);
    EXPECT_TRUE(holder_.ClosePeerOffer(pin.lease, 100'000'001));
    EXPECT_TRUE(holder_.ClosePeerOffer(pin.lease, 100'000'002));
    EXPECT_EQ(holder_.GetPeerStats().pinned_blocks, 0u);
}

TEST_P(PeerSchedulerTest, LookupBoundCanExcludeAPublishedTailCheckpoint) {
    auto tokens = MakeAlignedTokens(8, kP);
    auto published = tokens;
    published.resize(6 * kP + 1);
    HolderComputes(published);
    reader_.SubmitRequests({RequestSpec{.request_id = "continued", .peer_holder = "holder", .tokens = tokens}});
    Plan(reader_);
    auto lookups = reader_.TakePeerLookups();
    ASSERT_EQ(lookups.size(), 1u);
    auto query = lookups.front();
    const auto wide = servicer_.Lookup(query).num_tokens;
    query.max_tokens = 6 * kP;
    query.tokens.resize(query.max_tokens);
    query.prefix_hashes.resize(query.max_tokens / kP);
    const auto bounded = servicer_.Lookup(query).num_tokens;
    EXPECT_EQ(wide, static_cast<int>(published.size()));
    EXPECT_LT(bounded, wide);
}

TEST(VersionedPeerLanding, MatchingRetirementReturnsFrozenPagesToTheHostPool) {
    for (const bool frozen : {false, true}) {
        auto cfg = PeerConfigFor("reader");
        cfg.peer_config->versioned_shards = true;
        Scheduler reader{WithNoStoreHold(cfg)};
        const auto available = reader.HostPoolFreeBlocks();
        reader.SubmitRequests(
            {RequestSpec{.request_id = "r", .peer_holder = "holder", .tokens = MakeAlignedTokens(8, kP)}});
        Plan(reader);
        auto lookups = reader.TakePeerLookups();
        ASSERT_EQ(lookups.size(), 1u);
        const auto lease = lookups.front().lease;
        Send(reader, cache::PeerLookupAnswered{.lease = lease, .num_tokens = 4 * kP});
        ASSERT_EQ(Plan(reader).peer_fetches.size(), 1u);
        auto other = lease;
        ++other.id;
        Send(reader, cache::PeerFetchDone{.request_id = "r", .lease = other});
        EXPECT_EQ(reader.GetPeerStats().landing_requests, 1u);
        Send(reader, cache::PeerFetchDone{.request_id = "r", .lease = lease, .frozen = frozen});
        EXPECT_EQ(reader.GetPeerStats().landing_requests, 0u);
        if (frozen) {
            reader.RetirePeerTarget(other);
            EXPECT_LT(reader.HostPoolFreeBlocks(), available);
            reader.RetirePeerTarget(lease);
        }
        EXPECT_EQ(reader.HostPoolFreeBlocks(), available);
    }
}

// A Decode cancellation and the stop of its PD room can both arrive before
// the independent prefix read reports its outcome.
TEST(PeerSchedulerCancellation, PdStopDoesNotRetireACancelledHostLanding) {
    // A legacy completion is synchronous; a versioned completion can also freeze its target.
    for (const auto& [versioned, frozen] : {std::pair{false, false}, std::pair{true, false}, std::pair{true, true}}) {
        SCOPED_TRACE(::testing::Message() << "versioned=" << versioned << " frozen=" << frozen);
        auto cfg = PeerConfigFor("reader");
        cfg.role = Role::kP;
        SetTestSnapshotPool(cfg);
        cfg.cache_groups.front().transfer_policy = CacheTransferPolicy::FullSuffix;
        cfg.peer_config->versioned_shards = versioned;
        Scheduler reader{WithNoStoreHold(cfg)};
        const auto available = reader.HostPoolFreeBlocks();
        reader.SubmitRequests(
            {RequestSpec{.request_id = "r", .peer_holder = "holder", .tokens = MakeAlignedTokens(8, kP)}});
        Send(reader, pd::BootstrappedEvent{"r"});
        Plan(reader);
        const auto lookups = reader.TakePeerLookups();
        ASSERT_EQ(lookups.size(), 1u);
        const auto lease = lookups.front().lease;
        Send(reader, cache::PeerLookupAnswered{.lease = lease, .num_tokens = 4 * kP});
        ASSERT_EQ(Plan(reader).peer_fetches.size(), 1u);
        const auto landing_available = reader.HostPoolFreeBlocks();
        ASSERT_LT(landing_available, available);

        Send(reader, pd::FailedEvent{"r"});
        Send(reader, pd::TransferStoppedEvent{"r"});
        EXPECT_EQ(reader.HostPoolFreeBlocks(), landing_available);
        EXPECT_NO_THROW(
            Send(reader, cache::PeerFetchDone{
                             .request_id = "r", .num_tokens = frozen ? 0 : 4 * kP, .lease = lease, .frozen = frozen}));
        if (frozen) {
            EXPECT_EQ(reader.HostPoolFreeBlocks(), landing_available);
            Send(reader, cache::PeerTargetRetired{.lease = lease});
        }
        EXPECT_EQ(reader.HostPoolFreeBlocks(), available);
        EXPECT_EQ(reader.GetHostCacheStats().prefix_hits.peer_hit_tokens, 0u);

        reader.SubmitRequests({RequestSpec{.request_id = "next", .tokens = MakeAlignedTokens(8, kP)}});
        Send(reader, pd::BootstrappedEvent{"next"});
        EXPECT_EQ(PrefillRows(Plan(reader)), (std::vector<std::pair<std::string, std::int32_t>>{{"next", 0}}));
    }
}

TEST(VersionedPeerLanding, FrozenTransfersStopNewReadsUntilEveryTargetRetires) {
    for (const bool hybrid : {false, true}) {
        auto cfg = PeerConfigFor("reader", hybrid);
        cfg.peer_config->versioned_shards = true;
        Scheduler reader{WithNoStoreHold(cfg)};
        const auto available = reader.HostPoolFreeBlocks();
        reader.SubmitRequests({
            RequestSpec{.request_id = "frozen-a", .peer_holder = "holder-a", .tokens = MakeAlignedTokens(8, kP)},
            RequestSpec{.request_id = "frozen-b", .peer_holder = "holder-b", .tokens = MakeAlignedTokens(8, kP, 100)},
        });
        Plan(reader);
        const auto lookups = reader.TakePeerLookups();
        ASSERT_EQ(lookups.size(), 2u);
        for (const auto& lookup : lookups) {
            Send(reader, cache::PeerLookupAnswered{.lease = lookup.lease, .num_tokens = 4 * kP});
        }
        ASSERT_EQ(Plan(reader).peer_fetches.size(), 2u);
        for (const auto& lookup : lookups) {
            Send(reader, cache::PeerFetchDone{.request_id = lookup.request_id, .lease = lookup.lease, .frozen = true});
            Send(reader, forward::Abort{.request_id = lookup.request_id});
        }
        Plan(reader);
        const auto held_available = reader.HostPoolFreeBlocks();
        ASSERT_LT(held_available, available);
        ASSERT_EQ(reader.GetPeerStats().frozen_targets, 2u);
        ASSERT_EQ(reader.GetPeerStats().landing_requests, 0u);

        // A business timeout, request abort, or an unrelated retirement cannot
        // free DMA destinations or let new reads consume the remaining pool.
        Send(reader, cache::PeerTick{.now_us = 1'000'000'000});
        auto unrelated = lookups.front().lease;
        unrelated.id += 100;
        Send(reader, cache::PeerTargetRetired{.lease = unrelated});
        for (std::size_t remaining = 2; remaining > 0; --remaining) {
            reader.SubmitRequests({RequestSpec{
                .request_id = "local", .peer_holder = "another-holder", .tokens = MakeAlignedTokens(4, kP, 300)}});
            const auto plan = Plan(reader);
            EXPECT_TRUE(reader.TakePeerLookups().empty());
            EXPECT_TRUE(plan.peer_fetches.empty());
            EXPECT_EQ(PrefillRows(plan), (std::vector<std::pair<std::string, std::int32_t>>{{"local", 0}}));
            EXPECT_EQ(reader.GetPeerStats().frozen_targets, remaining);
            Send(reader, forward::Abort{.request_id = "local"});
            // The local forward was dispatched: abort retains its pages until
            // that forward reports completion, independently of peer DMA.
            Send(reader, forward::ExtendResult{.request_id = "local", .tokens = {1}});
            Plan(reader);
            Send(reader, cache::PeerTargetRetired{.lease = lookups[remaining - 1].lease});
        }
        EXPECT_EQ(reader.GetPeerStats().frozen_targets, 0u);
        EXPECT_EQ(reader.HostPoolFreeBlocks(), available);

        reader.SubmitRequests({RequestSpec{
            .request_id = "recovered", .peer_holder = "holder-a", .tokens = MakeAlignedTokens(8, kP, 500)}});
        Plan(reader);
        const auto recovered = reader.TakePeerLookups();
        ASSERT_EQ(recovered.size(), 1u);
        Send(reader, cache::PeerLookupAnswered{.lease = recovered.front().lease, .num_tokens = 4 * kP});
        EXPECT_EQ(Plan(reader).peer_fetches.size(), 1u);
    }
}

TEST(PeerSchedulerLongContext, PlansAllPagesOfAOneMillionTokenLanding) {
    constexpr std::int32_t tokens_per_page = 128;
    constexpr std::int32_t full_prefix_tokens = 1 << 20;
    constexpr std::int32_t pages = full_prefix_tokens / tokens_per_page;
    auto cfg = PeerConfigFor("127.0.0.1:1000");
    cfg.prefix_granularity = tokens_per_page;
    cfg.device_allocator.total_pages = pages + 8;
    cfg.host_allocator.total_pages = pages + 8;
    cfg.cache_groups.front().total_pages = cfg.device_allocator.total_pages;
    cfg.cache_groups.front().block_granularity = tokens_per_page;
    cfg.max_scheduled_tokens = 512;
    cfg.peer_config->max_host_landing_bytes = pages;
    cfg = WithHostPackingFromDevice(cfg);
    for (const std::int32_t prefix_tokens : {1 << 17, 1 << 18, full_prefix_tokens}) {
        Scheduler reader{WithNoStoreHold(cfg)};
        const auto prefix_pages = prefix_tokens / tokens_per_page;
        reader.SubmitRequests({RequestSpec{.request_id = "long",
                                           .peer_holder = "127.0.0.1:1001",
                                           .tokens = MakeAlignedTokens(prefix_pages + 1, tokens_per_page)}});
        Plan(reader);
        auto lookups = reader.TakePeerLookups();
        ASSERT_EQ(lookups.size(), 1u);
        ASSERT_GE(lookups.front().prefix_hashes.size(), static_cast<std::size_t>(prefix_pages));
        Send(reader, cache::PeerLookupAnswered{.lease = lookups.front().lease, .num_tokens = prefix_tokens});
        const auto plan = Plan(reader);
        ASSERT_EQ(plan.peer_fetches.size(), 1u);
        const auto& fetch = plan.peer_fetches.front();
        EXPECT_EQ(fetch.end_tokens, prefix_tokens);
        ASSERT_EQ(fetch.destinations.size(), static_cast<std::size_t>(prefix_pages));
        EXPECT_EQ(fetch.destinations.back().slot, prefix_pages - 1);
    }
}

TEST(VersionedPeerLanding, AnOfferAlreadyQueuedBeforeFreezeFallsBackWithoutAnotherLanding) {
    auto cfg = PeerConfigFor("reader");
    cfg.peer_config->versioned_shards = true;
    Scheduler reader{WithNoStoreHold(cfg)};
    reader.SubmitRequests(
        {RequestSpec{.request_id = "frozen", .peer_holder = "holder", .tokens = MakeAlignedTokens(8, kP)}});
    Plan(reader);
    const auto first = reader.TakePeerLookups();
    ASSERT_EQ(first.size(), 1u);
    Send(reader, cache::PeerLookupAnswered{.lease = first.front().lease, .num_tokens = 4 * kP});
    ASSERT_EQ(Plan(reader).peer_fetches.size(), 1u);

    // Healthy reads still permit concurrent lookups. The second offer has
    // already passed lookup when the first read loses its retirement fence.
    reader.SubmitRequests(
        {RequestSpec{.request_id = "queued", .peer_holder = "holder", .tokens = MakeAlignedTokens(8, kP, 100)}});
    Plan(reader);
    const auto queued = reader.TakePeerLookups();
    ASSERT_EQ(queued.size(), 1u);
    Send(reader, cache::PeerLookupAnswered{.lease = queued.front().lease, .num_tokens = 4 * kP});
    Send(reader, cache::PeerFetchDone{.request_id = "frozen", .lease = first.front().lease, .frozen = true});
    Send(reader, forward::Abort{.request_id = "frozen"});
    const auto plan = Plan(reader);
    EXPECT_TRUE(plan.peer_fetches.empty());
    EXPECT_TRUE(reader.TakePeerLookups().empty());
    EXPECT_EQ(PrefillRows(plan), (std::vector<std::pair<std::string, std::int32_t>>{{"queued", 0}}));
    EXPECT_EQ(reader.GetPeerStats().frozen_targets, 1u);
    EXPECT_EQ(reader.GetPeerStats().landing_requests, 0u);
}

TEST(PeerSchedulerConfigTest, RankedAdmissionRechecksPeerPinsBeforeTheOwnerCallback) {
    auto config = PeerConfigFor("holder");
    config.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
    config.device_allocator.total_pages = config.cache_groups.front().total_pages = 2;
    Scheduler scheduler{config};
    auto& cache = SchedulerTestAccess::Coordinator(scheduler);
    auto& device = SchedulerTestAccess::Pool(scheduler);
    const auto& tree = cache.Store().Boundaries();
    ASSERT_TRUE(tree.RanksDeviceSegments());
    const CacheKey key{.group_id = 0, .content_hash = ContentHash{"peer"}};
    auto pins = device.AcquireBlocks(0, 1);
    ASSERT_EQ(pins.size(), 1u);
    cache.CacheDeviceBlock(pins.front(), key, 0, CacheBoundaryKind::kChunk, 1);
    std::vector<BlockTable> tables(1);
    ASSERT_FALSE(AdmitForTest(cache, tables, kP));
    EXPECT_FALSE(tree.IsDeviceSubtreePinned(tree.Find(key.content_hash)));

    // The peer has dropped its reference. The counter still includes the
    // pending callback until the owner closes the ticket before commit.
    PeerPinRelease ticket(pins);
    ASSERT_TRUE(ticket.Release());
    EXPECT_EQ(cache.GroupPrefixIndex(0).NumPinnedEntries(device), 1);
    const std::array demands{GroupDemand{.table = &tables[0], .extent = DenseGrowth{kP}}};
    auto plan = planAdmission(cache.Store(), CheckpointAging{}, cache.Prober().ProbePrefix({}), demands, std::nullopt,
                              std::nullopt, {}, {}, /*evicts_segments=*/true);
    ticket.Close();
    ASSERT_TRUE(plan);
    ASSERT_EQ(plan->eviction.victims.size(), 1u);
    CacheCoordinatorTestAccess::CommitAdmission(cache, std::move(*plan), demands, RequestProgress{},
                                                CacheCoordinatorTestAccess::NextAccessEpoch(cache));
    EXPECT_EQ(tables[0].NumBlocks(), 1);
    cache.Free(tables);
}

TEST(PeerSchedulerConfigTest, ReadersRejectDeviceLandingEvenWithEnoughDevicePages) {
    auto cfg = PeerConfigFor("reader");
    cfg.peer_config->landing_tier = PeerLandingTier::kDevice;
    cfg.peer_config->max_host_landing_bytes = 0;
    cfg.peer_config->host_ready_timeout_us = 0;
    EXPECT_THROW(cfg.Validate(), std::invalid_argument);
}

TEST_P(PeerSchedulerTest, AReaderLandsTheHoldersPrefixAndComputesTheRest) {
    const std::vector<std::int32_t> tokens = MakeAlignedTokens(8, kP);
    HolderComputes(tokens);
    std::vector<std::int32_t> longer = tokens;
    longer.insert(longer.end(), {901, 902, 903, 904});
    reader_.SubmitRequests({RequestSpec{.request_id = "r", .peer_holder = "holder", .tokens = longer}});

    // The first plan asks the holder and holds the prompt back meanwhile.
    EXPECT_TRUE(PrefillRows(Plan(reader_)).empty());
    EXPECT_EQ(reader_.GetPeerStats().looking_requests, 1u);
    RelayLookups();

    // The landing rides beside the batch, which does not carry the prompt.
    const ExecutionPlan landing_plan = Plan(reader_);
    EXPECT_TRUE(PrefillRows(landing_plan).empty());
    ASSERT_EQ(landing_plan.peer_fetches.size(), 1u);
    const PeerFetchOperation fetch = landing_plan.peer_fetches.front();
    EXPECT_EQ(fetch.request_id, "r");
    EXPECT_EQ(fetch.holder, "holder");
    EXPECT_EQ(fetch.begin_tokens, 0);
    EXPECT_EQ(fetch.end_tokens, static_cast<std::int32_t>(tokens.size()));
    const auto destinations_of = [&](std::uint32_t group) {
        return std::ranges::count_if(fetch.destinations,
                                     [group](const PeerPage& page) { return page.group_id == group; });
    };
    EXPECT_EQ(destinations_of(0), static_cast<std::ptrdiff_t>(tokens.size() / kP)) << "every full page";
    if (GetParam().hybrid) {
        EXPECT_EQ(destinations_of(1), 2) << "the window behind the landing's end";
        EXPECT_EQ(destinations_of(2), 1) << "the State group's live slot";
        EXPECT_TRUE(std::ranges::any_of(fetch.destinations, [](const PeerPage& page) {
            return page.group_id == 2 && page.slot == kPeerStateSlot;
        }));
    }
    EXPECT_EQ(reader_.GetPeerStats().landing_requests, 1u);
    EXPECT_TRUE(
        std::ranges::all_of(fetch.destinations, [](const auto& page) { return page.tier == CacheTier::kHost; }));
    EXPECT_TRUE(PrefillRows(Plan(reader_)).empty()) << "nothing reads a landing's pages";

    EXPECT_EQ(reader_.GetHostCacheStats().prefix_hits.prompt_tokens, 0u);
    EXPECT_EQ(Fetch(fetch, /*read_succeeds=*/true, /*head_between=*/true), fetch.end_tokens);
    EXPECT_EQ(reader_.GetHostCacheStats().prefix_hits.peer_hit_tokens, 0u);
    EXPECT_EQ(PrefillRows(Plan(reader_)), (std::vector<std::pair<std::string, std::int32_t>>{{"r", fetch.end_tokens}}));
    const auto hits = reader_.GetHostCacheStats().prefix_hits;
    EXPECT_EQ(hits.prompt_tokens, longer.size());
    EXPECT_EQ(hits.host_hit_tokens, static_cast<std::uint64_t>(fetch.end_tokens));
    EXPECT_EQ(hits.device_hit_tokens + hits.peer_hit_tokens, 0u);
    EXPECT_EQ(reader_.GetPeerStats().landed_tokens, static_cast<std::uint64_t>(fetch.end_tokens));
    EXPECT_EQ(holder_.GetPeerStats().leases, 0u);
}

TEST_P(PeerSchedulerTest, ALandedPromptEndingInsideAPagePublishesItsEnd) {
    // The prompt ends one token past the landed pages: its first decode
    // publishes the prompt end and keeps writing past it, through the
    // copy-in blocks the landing's admission reserved as a local prompt's
    // would.
    const std::vector<std::int32_t> tokens = MakeAlignedTokens(8, kP);
    HolderComputes(tokens);
    std::vector<std::int32_t> longer = tokens;
    longer.push_back(901);
    // Decode room makes the landing's admission prepay the rest of the
    // prompt: the tail's block, and its copy-in slot, come with the landing.
    reader_.SubmitRequests(
        {RequestSpec{.request_id = "r", .peer_holder = "holder", .tokens = longer, .max_new_tokens = 4}});
    Plan(reader_);
    RelayLookups();
    const ExecutionPlan landing_plan = Plan(reader_);
    ASSERT_EQ(landing_plan.peer_fetches.size(), 1u);
    const PeerFetchOperation fetch = landing_plan.peer_fetches.front();
    EXPECT_EQ(Fetch(fetch, /*read_succeeds=*/true), fetch.end_tokens);
    EXPECT_EQ(PrefillRows(Plan(reader_)), (std::vector<std::pair<std::string, std::int32_t>>{{"r", fetch.end_tokens}}));
    Send(reader_, forward::ExtendResult{.request_id = "r", .tokens = {77}});
    Plan(reader_);  // the first decode publishes the prompt end
    Send(reader_, forward::ExtendResult{.request_id = "r", .tokens = {78}});
    Plan(reader_);
    Send(reader_, forward::Finish{.request_id = "r"});
    Plan(reader_);

    // The landed prompt, its end included, is the reader's own now.
    std::vector<std::int32_t> again = longer;
    again.insert(again.end(), {77, 600, 601, 602});
    reader_.SubmitRequests({RequestSpec{.request_id = "again", .tokens = again}});
    const auto rows = PrefillRows(Plan(reader_));
    ASSERT_EQ(rows.size(), 1u);
    EXPECT_GE(rows.front().second, static_cast<std::int32_t>(tokens.size()));
    const auto hits = reader_.GetHostCacheStats().prefix_hits;
    EXPECT_EQ(hits.host_hit_tokens, static_cast<std::uint64_t>(fetch.end_tokens));
    EXPECT_EQ(hits.prompt_tokens, longer.size() + again.size());
}

TEST_P(PeerSchedulerTest, AShortLandingIsAdmittedAgainFromTheLocalHit) {
    const std::vector<std::int32_t> tokens = MakeAlignedTokens(8, kP);
    HolderComputes(tokens);
    std::vector<std::int32_t> longer = tokens;
    longer.insert(longer.end(), {901, 902});
    reader_.SubmitRequests({RequestSpec{.request_id = "r", .peer_holder = "holder", .tokens = longer}});
    Plan(reader_);
    RelayLookups();
    const ExecutionPlan landing_plan = Plan(reader_);
    ASSERT_EQ(landing_plan.peer_fetches.size(), 1u);

    EXPECT_EQ(Fetch(landing_plan.peer_fetches.front(), /*read_succeeds=*/false), 0);
    const ExecutionPlan plan = Plan(reader_);
    EXPECT_EQ(PrefillRows(plan), (std::vector<std::pair<std::string, std::int32_t>>{{"r", 0}}));
    EXPECT_EQ(reader_.GetHostCacheStats().prefix_hits.prompt_tokens, longer.size());
    EXPECT_EQ(reader_.GetHostCacheStats().prefix_hits.peer_hit_tokens, 0u);
    EXPECT_TRUE(plan.peer_fetches.empty()) << "it asked its holder once";
    EXPECT_TRUE(reader_.TakePeerLookups().empty());
    EXPECT_EQ(reader_.GetPeerStats().failed_landings, 1u);
}

TEST_P(PeerSchedulerTest, AMissOrAnUnansweredLookupIsAdmittedLocally) {
    reader_.SubmitRequests(
        {RequestSpec{.request_id = "miss", .peer_holder = "holder", .tokens = MakeAlignedTokens(4, kP)},
         RequestSpec{
             .request_id = "late", .peer_holder = "holder", .tokens = MakeAlignedTokens(4, kP, /*start=*/500)}});
    Send(reader_, cache::PeerTick{.now_us = 0});
    Plan(reader_);
    const std::vector<PeerLookupRequest> lookups = reader_.TakePeerLookups();
    ASSERT_EQ(lookups.size(), 2u);
    EXPECT_EQ(lookups[0].lease.id, (std::uint64_t{7} << 32) + 1) << "counted from the reader's incarnation";
    Send(reader_, cache::PeerLookupAnswered{.lease = lookups[0].lease, .num_tokens = 0});
    EXPECT_EQ(PrefillRows(Plan(reader_)), (std::vector<std::pair<std::string, std::int32_t>>{{"miss", 0}}));

    Send(reader_, cache::PeerTick{.now_us = kLookupTimeoutUs});
    EXPECT_EQ(PrefillRows(Plan(reader_)), (std::vector<std::pair<std::string, std::int32_t>>{{"late", 0}}));
    // An answer after the wait ended changes nothing.
    Send(reader_, cache::PeerLookupAnswered{.lease = lookups[1].lease, .num_tokens = 4 * kP});
    EXPECT_TRUE(Plan(reader_).peer_fetches.empty());
}

TEST_P(PeerSchedulerTest, NoLookupWithoutAHintOrForTooShortAGain) {
    reader_.SubmitRequests(
        {RequestSpec{.request_id = "plain", .tokens = MakeAlignedTokens(4, kP)},
         RequestSpec{.request_id = "self", .peer_holder = "reader", .tokens = MakeAlignedTokens(4, kP, 200)},
         // Less than a page before the replay tail: nothing worth a fetch.
         RequestSpec{.request_id = "short", .peer_holder = "holder", .tokens = {1, 2}}});
    EXPECT_EQ(PrefillRows(Plan(reader_)).size(), 3u);
    EXPECT_TRUE(reader_.TakePeerLookups().empty());
}

TEST_P(PeerSchedulerTest, AnAbortWhileLandingWaitsForTheFetchToEnd) {
    const std::vector<std::int32_t> tokens = MakeAlignedTokens(8, kP);
    HolderComputes(tokens);
    std::vector<std::int32_t> longer = tokens;
    longer.insert(longer.end(), {901, 902});
    reader_.SubmitRequests({RequestSpec{.request_id = "r", .peer_holder = "holder", .tokens = longer}});
    Plan(reader_);
    RelayLookups();
    const ExecutionPlan landing_plan = Plan(reader_);
    ASSERT_EQ(landing_plan.peer_fetches.size(), 1u);
    ASSERT_EQ(reader_.ActiveLcmBlocks(), 0);

    Send(reader_, forward::Abort{.request_id = "r"});
    Plan(reader_);
    EXPECT_EQ(reader_.GetPeerStats().landing_requests, 1u);
    Fetch(landing_plan.peer_fetches.front(), /*read_succeeds=*/true);
    Plan(reader_);
    EXPECT_EQ(reader_.ActiveLcmBlocks(), 0);
    EXPECT_EQ(reader_.GetPeerStats().landing_requests, 0u);
    EXPECT_EQ(reader_.GetHostCacheStats().prefix_hits.peer_hit_tokens, 0u);
}

TEST_P(PeerSchedulerTest, AHolderAnswersBetweenRoundsAndItsPinHoldsAcrossAPlan) {
    const std::vector<std::int32_t> tokens = MakeAlignedTokens(8, kP);
    HolderComputes(tokens);
    std::vector<std::int32_t> longer = tokens;
    longer.insert(longer.end(), {901, 902});
    reader_.SubmitRequests({RequestSpec{.request_id = "r", .peer_holder = "holder", .tokens = longer}});
    Plan(reader_);
    RelayLookups();
    EXPECT_EQ(holder_.GetPeerStats().leases, 0u) << "answering changes nothing until the head";
    servicer_.Head();
    EXPECT_EQ(holder_.GetPeerStats().leases, 1u);
    const ExecutionPlan landing_plan = Plan(reader_);
    ASSERT_EQ(landing_plan.peer_fetches.size(), 1u);
    const PeerLeaseId lease = landing_plan.peer_fetches.front().lease;

    ASSERT_TRUE(servicer_.Pin(lease).held);
    servicer_.Head();
    EXPECT_GT(holder_.GetPeerStats().pinned_blocks, 0u);
    // A plan between the pin and the release: the pin held the pages.
    Plan(holder_);
    EXPECT_TRUE(servicer_.Release(lease, /*demote=*/false).held);
    servicer_.Head();
    EXPECT_EQ(holder_.GetPeerStats().leases, 0u);
    EXPECT_EQ(holder_.GetPeerStats().pinned_blocks, 0u);
}

TEST_P(PeerSchedulerTest, AReleaseAfterAPlanThePinMissedIsNotHeld) {
    const std::vector<std::int32_t> tokens = MakeAlignedTokens(8, kP);
    HolderComputes(tokens);
    std::vector<std::int32_t> longer = tokens;
    longer.insert(longer.end(), {901, 902});
    reader_.SubmitRequests({RequestSpec{.request_id = "r", .peer_holder = "holder", .tokens = longer}});
    Plan(reader_);
    RelayLookups();
    servicer_.Head();
    const ExecutionPlan landing_plan = Plan(reader_);
    ASSERT_EQ(landing_plan.peer_fetches.size(), 1u);
    const PeerLeaseId lease = landing_plan.peer_fetches.front().lease;
    ASSERT_TRUE(servicer_.Pin(lease).held);
    // The lookup's soft pin expired before the head applied the pin, which
    // then holds nothing; a plan ran since the pin's answer.
    servicer_.Head(/*now_us=*/1'000'000);
    Plan(holder_);
    EXPECT_FALSE(servicer_.Release(lease, /*demote=*/true).held);
}

TEST_P(PeerSchedulerTest, AHolderPinsLoadedDevicePagesOnlyAfterTheirLoadAcknowledgment) {
    const std::vector<std::int32_t> tokens = MakeAlignedTokens(4, kP);
    const ExecutionPlan stored = HolderComputes(tokens);
    const auto stores = CacheOpIds<WriteBackBatch>(stored);
    ASSERT_FALSE(stores.empty());
    for (const std::uint32_t id : stores) {
        Send(holder_, cache::WriteBackDone{.op_id = id});
    }
    ASSERT_TRUE(holder_.ClearL1Cache());

    // An unrelated Device prefix stays readable while this prefix loads.
    const std::vector<std::int32_t> ready_tokens = MakeAlignedTokens(2, kP, 501);
    HolderComputes(ready_tokens);
    std::vector<std::int32_t> longer = tokens;
    longer.insert(longer.end(), {901, 902});
    holder_.SubmitRequests({RequestSpec{.request_id = "load", .tokens = longer}});
    const ExecutionPlan loading = Plan(holder_);
    const auto loads = CacheOpIds<LoadBackBatch>(loading);
    ASSERT_FALSE(loads.empty());
    ASSERT_EQ(PrefillRows(loading),
              (std::vector<std::pair<std::string, std::int32_t>>{{"load", static_cast<std::int32_t>(tokens.size())}}));

    std::vector<std::int32_t> ready_longer = ready_tokens;
    ready_longer.insert(ready_longer.end(), {903, 904});
    reader_.SubmitRequests({RequestSpec{.request_id = "r", .peer_holder = "holder", .tokens = longer},
                            RequestSpec{.request_id = "ready", .peer_holder = "holder", .tokens = ready_longer}});
    Plan(reader_);
    const auto lookups = reader_.TakePeerLookups();
    ASSERT_EQ(lookups.size(), 2u);
    for (const PeerLookupRequest& lookup : lookups) {
        const PeerAnswer answer = servicer_.Lookup(lookup);
        ASSERT_GT(answer.num_tokens, 0);
        ASSERT_TRUE(
            std::ranges::any_of(answer.pages, [](const PeerPage& page) { return page.tier == CacheTier::kDevice; }));
        const bool ready = lookup.tokens.front() == ready_tokens.front();
        auto lease = lookup.lease;
        lease.reader += "-repin";
        cache::PeerLookup checkpoint{.lease = lease,
                                     .prefix_hashes = lookup.prefix_hashes,
                                     .tokens = lookup.tokens,
                                     .max_tokens = answer.num_tokens};
        checkpoint.prefix_hashes.resize(answer.num_tokens / kP);
        checkpoint.tokens.resize(answer.num_tokens);
        cache::PeerPin repin{.lease = lease, .num_tokens = answer.num_tokens, .pages = answer.pages};
        holder_.ApplyPeerExport(repin, 4'000'000, &checkpoint);
        EXPECT_EQ(holder_.PeerLeaseHeld(lease), ready);
        holder_.ApplyPeerExport(cache::PeerRelease{.lease = lease}, 4'000'001);
        EXPECT_EQ(servicer_.Pin(lookup.lease).held, ready)
            << "the Device index alone does not establish that H2D has completed";
    }
    for (const std::uint32_t id : loads) {
        Send(holder_, cache::LoadBackDone{.op_id = id});
    }
    for (const PeerLookupRequest& lookup : lookups) {
        EXPECT_TRUE(servicer_.Pin(lookup.lease).held);
    }
}

// A retraction publishes a decoding victim's frontier. When the State group
// defers its decode state, the runtime commits it into the published block
// only while it runs that plan, so no PIN exports the block until the plan's
// commit fence is acknowledged; without deferral the endpoint is readable at
// once.
TEST(PeerStateCommitTest, ARetractedDecodeEndpointIsPinnedOnlyAfterItsCommit) {
    for (const bool deferred : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "deferred=" << deferred);
        auto cfg = PeerConfigFor("holder", /*hybrid=*/true);
        cfg.cache_groups.back().deferred_decode_state = deferred;
        cfg.debug_force_retraction_interval = 1;
        Scheduler holder{std::move(cfg)};
        Scheduler reader{PeerConfigFor("reader", /*hybrid=*/true)};
        HolderServicer servicer{holder};

        holder.SubmitRequests({RequestSpec{.request_id = "seed", .tokens = {11, 12, 13}, .max_new_tokens = 8}});
        ASSERT_EQ(PrefillRows(Plan(holder)).size(), 1u);
        Send(holder, forward::ExtendResult{.request_id = "seed", .tokens = {14}});
        // The first decode consumes 14; the retraction then publishes the
        // state after four tokens.
        ASSERT_NE(FindForwardBatch(Plan(holder)), nullptr);
        Send(holder, forward::ExtendResult{.request_id = "seed", .tokens = {15}});
        std::optional<ExecutionPlan> retraction;
        for (int round = 0; round < 3 && holder.RetractedSize() == 0; ++round) {
            retraction = Plan(holder);
        }
        ASSERT_EQ(holder.RetractedSize(), 1u);
        EXPECT_EQ(retraction->state_commit_fence.has_value(), deferred);

        reader.SubmitRequests(
            {RequestSpec{.request_id = "hit", .peer_holder = "holder", .tokens = {11, 12, 13, 14, 80, 81}}});
        Plan(reader);
        const auto lookups = reader.TakePeerLookups();
        ASSERT_EQ(lookups.size(), 1u);
        const auto answer = servicer.Lookup(lookups.front());
        ASSERT_EQ(answer.num_tokens, 4);
        const auto& lookup = lookups.front();
        auto lease = lookup.lease;
        lease.reader += "-repin";
        cache::PeerLookup checkpoint{.lease = lease,
                                     .prefix_hashes = lookup.prefix_hashes,
                                     .tokens = lookup.tokens,
                                     .max_tokens = answer.num_tokens};
        checkpoint.tokens.resize(answer.num_tokens);
        checkpoint.prefix_hashes.resize(answer.num_tokens / kP);
        cache::PeerPin repin{.lease = lease, .num_tokens = answer.num_tokens, .pages = answer.pages};
        holder.ApplyPeerExport(repin, 4'000'000, &checkpoint);
        EXPECT_EQ(holder.PeerLeaseHeld(lease), !deferred);
        EXPECT_EQ(servicer.Pin(lookups.front().lease).held, !deferred);
        if (deferred) {
            Send(holder, cache::StateCommitDone{.op_id = *retraction->state_commit_fence});
            holder.ApplyPeerExport(repin, 4'000'001, &checkpoint);
            EXPECT_TRUE(holder.PeerLeaseHeld(lease));
            EXPECT_TRUE(servicer.Pin(lookups.front().lease).held);
        }
    }
}

// A local hit that ends inside a page (a tail) ends inside a block, which a
// landing would fill as well as the hit's copy: the landing starts at the
// page boundary below instead.
TEST(PeerLoadOwnershipTest, HostPrefixLoadUsesTheAllocatedLandingSlot) {
    Scheduler holder{PeerConfigFor("holder")};
    auto reader_config = PeerConfigFor("reader");
    reader_config.max_batch_size = 1;
    reader_config.max_resident_requests = 1;
    Scheduler reader{reader_config};
    auto sink = std::make_shared<RecordingCacheEventSink>();
    reader.SetCacheEventSink(sink);
    const auto tokens = MakeAlignedTokens(8, kP);
    for (Scheduler* scheduler : {&holder, &reader}) {
        const auto computed =
            scheduler == &holder ? tokens : std::vector<std::int32_t>(tokens.begin(), tokens.begin() + 2 * kP);
        scheduler->SubmitRequests(
            {RequestSpec{.request_id = "warm", .admission_id = 11, .tokens = computed, .max_new_tokens = 1}});
        Plan(*scheduler);
        Send(*scheduler, forward::ExtendResult{.request_id = "warm", .tokens = {7}});
        Send(*scheduler, forward::Finish{.request_id = "warm"});
        const auto finish = Plan(*scheduler);
        for (const auto id : CacheOpIds<WriteBackBatch>(finish)) Send(*scheduler, cache::WriteBackDone{.op_id = id});
    }
    ASSERT_TRUE(reader.ClearL1Cache());
    reader.SubmitRequests(
        {RequestSpec{.request_id = "r", .admission_id = 22, .peer_holder = "holder", .tokens = tokens}});
    Plan(reader);
    HolderServicer servicer{holder};
    for (const auto& lookup : reader.TakePeerLookups()) {
        const auto answer = servicer.Lookup(lookup);
        Send(reader, cache::PeerLookupAnswered{.lease = answer.lease, .num_tokens = answer.num_tokens});
    }
    const auto plan = Plan(reader);
    ASSERT_EQ(plan.peer_fetches.size(), 1u);
    EXPECT_TRUE(sink->prefix_loads.empty());
    const auto& fetch = plan.peer_fetches.front();
    Send(reader, cache::PeerFetchDone{.request_id = "r", .num_tokens = fetch.end_tokens, .lease = fetch.lease});
    ASSERT_FALSE(CacheOpIds<LoadBackBatch>(Plan(reader)).empty());
    ASSERT_EQ(sink->prefix_loads.size(), 1u);
    const auto& load = sink->prefix_loads.front();
    EXPECT_EQ(load.request_id, "r");
    EXPECT_EQ(load.telemetry.admission_id, 22u);
    EXPECT_EQ(load.telemetry.request_pool_index, sink->slots.back().slot);
    EXPECT_EQ(load.telemetry.slot_generation, sink->slots.back().generation);
    EXPECT_EQ(load.telemetry.slot_generation, 2u);
    EXPECT_EQ(load.telemetry.op_generation, 0u);
    EXPECT_FALSE(load.transfers.empty());
}

TEST(PeerLandingAlignmentTest, ALocalTailHitKeepsItsExactMatchedBoundary) {
    Scheduler holder{PeerConfigFor("holder")};
    Scheduler reader{PeerConfigFor("reader")};
    const std::vector<std::int32_t> tokens = MakeAlignedTokens(8, kP);
    for (Scheduler* scheduler : {&holder, &reader}) {
        // The holder computes the whole prompt, the reader a page and a tail.
        const auto computed =
            scheduler == &holder ? tokens : std::vector<std::int32_t>(tokens.begin(), tokens.begin() + kP + 1);
        scheduler->SubmitRequests({RequestSpec{.request_id = "warm", .tokens = computed, .max_new_tokens = 1}});
        ASSERT_EQ(PrefillRows(Plan(*scheduler)).size(), 1u);
        Send(*scheduler, forward::ExtendResult{.request_id = "warm", .tokens = {7}});
        Send(*scheduler, forward::Finish{.request_id = "warm"});
        Plan(*scheduler);
    }
    reader.SubmitRequests({RequestSpec{.request_id = "r", .peer_holder = "holder", .tokens = tokens}});
    Plan(reader);
    HolderServicer servicer{holder};
    for (const PeerLookupRequest& lookup : reader.TakePeerLookups()) {
        const PeerAnswer answer = servicer.Lookup(lookup);
        ASSERT_GT(answer.num_tokens, 2 * kP);
        Send(reader, cache::PeerLookupAnswered{.lease = answer.lease, .num_tokens = answer.num_tokens});
    }
    const ExecutionPlan plan = Plan(reader);
    ASSERT_EQ(plan.peer_fetches.size(), 1u);
    EXPECT_EQ(plan.peer_fetches.front().begin_tokens, kP + 1);
    for (const auto& [group, copies] : plan.pages_to_copy) {
        EXPECT_TRUE(copies.empty()) << group;
    }
}

// A decode replica of a disaggregated deployment as the holder
// (docs/rfcs/0005-runtime-pd-roles.md): it holds the history it decoded, the
// prompt its PD peer sent and the reply it generated, and serves it as any
// holder does, but never reads.
SchedulerConfig DecodePeerConfigFor(const std::string& name) {
    SchedulerConfig cfg = PeerConfigFor(name);
    cfg.role = Role::kD;
    cfg.cache_groups.front().transfer_policy = CacheTransferPolicy::FullSuffix;
    return WithNoStoreHold(std::move(cfg));
}

class PeerDecodeHolderTest : public ::testing::Test, protected PeerPair {
protected:
    PeerDecodeHolderTest() : PeerPair(DecodePeerConfigFor("holder"), PeerConfigFor("reader")) {}

    // The holder lands `prompt` from its PD peer with `first` as the peer's
    // first token, decodes `replies` and finishes, publishing the history.
    void HolderDecodes(const std::vector<std::int32_t>& prompt, std::int32_t first,
                       const std::vector<std::int32_t>& replies) {
        holder_.SubmitRequests({RequestSpec{.request_id = "d", .tokens = prompt, .max_new_tokens = 8}});
        Send(holder_, pd::BootstrappedEvent{"d"});
        ASSERT_TRUE(Plan(holder_).remote_prefill.has_value());
        Send(holder_, pd::RemotePrefillDoneEvent{"d", first});
        for (const std::int32_t token : replies) {
            ASSERT_NE(FindForwardBatch(Plan(holder_)), nullptr);
            Send(holder_, forward::ExtendResult{.request_id = "d", .tokens = {token}});
        }
        Send(holder_, forward::Finish{.request_id = "d"});
        Plan(holder_);
    }
};

TEST_F(PeerDecodeHolderTest, TheNextTurnReadsThePreviousReplyFromTheDecodeReplica) {
    // The peer's first token 801, then 802 and 803 decoded here: 801 and 802
    // were fed back, so the history the replica computed is the prompt and
    // those two.
    const std::vector<std::int32_t> prompt = MakeAlignedTokens(8, kP);
    const auto history = static_cast<std::int32_t>(prompt.size()) + 2;
    HolderDecodes(prompt, /*first=*/801, /*replies=*/{802, 803});
    std::vector<std::int32_t> next_turn = prompt;
    next_turn.insert(next_turn.end(), {801, 802, 803, 901, 902, 903});
    reader_.SubmitRequests({RequestSpec{.request_id = "r", .peer_holder = "holder", .tokens = next_turn}});

    EXPECT_TRUE(PrefillRows(Plan(reader_)).empty());
    RelayLookups();
    const ExecutionPlan landing_plan = Plan(reader_);
    ASSERT_EQ(landing_plan.peer_fetches.size(), 1u);
    const PeerFetchOperation fetch = landing_plan.peer_fetches.front();
    EXPECT_EQ(fetch.begin_tokens, 0);
    EXPECT_EQ(fetch.end_tokens, history) << "the prompt and the reply the replica computed";
    EXPECT_EQ(Fetch(fetch, /*read_succeeds=*/true, /*head_between=*/true), history);
    EXPECT_EQ(PrefillRows(Plan(reader_)), (std::vector<std::pair<std::string, std::int32_t>>{{"r", history}}));
    EXPECT_EQ(holder_.GetPeerStats().leases, 0u);
}

TEST_F(PeerDecodeHolderTest, ADecodeReplicaNeverReads) {
    holder_.SubmitRequests({RequestSpec{
        .request_id = "d", .peer_holder = "reader", .tokens = MakeAlignedTokens(8, kP), .max_new_tokens = 4}});
    Send(holder_, pd::BootstrappedEvent{"d"});
    EXPECT_TRUE(Plan(holder_).remote_prefill.has_value()) << "its PD peer sends the whole prompt";
    EXPECT_TRUE(holder_.TakePeerLookups().empty());
}

TEST(VersionedPeerLanding, CancelledHostReservationIsHeldUntilMatchingRetirement) {
    auto cfg = PeerConfigFor("reader", /*hybrid=*/false);
    cfg.peer_config->versioned_shards = true;
    Scheduler reader{WithNoStoreHold(cfg)};
    const auto free = reader.HostPoolFreeBlocks();
    reader.SubmitRequests(
        {RequestSpec{.request_id = "r", .peer_holder = "holder", .tokens = MakeAlignedTokens(8, kP)}});
    Plan(reader);
    const auto lookups = reader.TakePeerLookups();
    ASSERT_EQ(lookups.size(), 1u);
    const auto lease = lookups.front().lease;
    Send(reader, cache::PeerLookupAnswered{.lease = lease, .num_tokens = 4 * kP});
    ASSERT_EQ(Plan(reader).peer_fetches.size(), 1u);
    Send(reader, forward::Abort{.request_id = "r"});
    Send(reader, cache::PeerFetchDone{.request_id = "r", .lease = lease, .frozen = true});
    auto other = lease;
    ++other.id;
    reader.RetirePeerTarget(other);
    EXPECT_LT(reader.HostPoolFreeBlocks(), free);
    EXPECT_EQ(reader.GetPeerStats().frozen_targets, 1u);
    reader.RetirePeerTarget(lease);
    reader.RetirePeerTarget(lease);
    EXPECT_EQ(reader.HostPoolFreeBlocks(), free);
    EXPECT_EQ(reader.GetPeerStats().frozen_targets, 0u);
}

class PeerHostLandingTest : public ::testing::TestWithParam<PeerCacheScenario>, protected PeerPair {
protected:
    PeerHostLandingTest()
        : PeerPair(PeerPolicyConfig(PeerConfigFor("holder", GetParam().hybrid), GetParam(),
                                    SchedulerConfig::HostWritePolicy::kWriteThrough),
                   PeerPolicyConfig(PeerConfigFor("reader", GetParam().hybrid), GetParam(),
                                    GetParam().reader_write_policy)) {}

    void HolderComputes(const std::vector<std::int32_t>& tokens) {
        holder_.SubmitRequests({RequestSpec{.request_id = "h", .tokens = tokens, .max_new_tokens = 1}});
        EXPECT_EQ(PrefillRows(Plan(holder_)).size(), 1u);
        Send(holder_, forward::ExtendResult{.request_id = "h", .tokens = {7}});
        Send(holder_, forward::Finish{.request_id = "h"});
        Plan(holder_);
    }

    // The reader asks for `longer`, whose prefix the holder computed, and
    // returns its landing.
    PeerFetchOperation StartLanding(const std::vector<std::int32_t>& longer) {
        reader_.SubmitRequests({RequestSpec{.request_id = "r", .peer_holder = "holder", .tokens = longer}});
        EXPECT_TRUE(PrefillRows(Plan(reader_)).empty());
        RelayLookups();
        const ExecutionPlan plan = Plan(reader_);
        EXPECT_TRUE(PrefillRows(plan).empty()) << "the prompt waits for its landing before its admission";
        EXPECT_EQ(plan.peer_fetches.size(), 1u);
        return plan.peer_fetches.empty() ? PeerFetchOperation{} : plan.peer_fetches.front();
    }
};

INSTANTIATE_TEST_SUITE_P(Groups, PeerHostLandingTest, ::testing::ValuesIn(kPeerCacheScenarios),
                         [](const ::testing::TestParamInfo<PeerCacheScenario>& info) { return info.param.name; });

TEST_P(PeerHostLandingTest, ALandingIntoHostIsAdmittedAsAHostHit) {
    const std::vector<std::int32_t> tokens = MakeAlignedTokens(8, kP);
    HolderComputes(tokens);
    std::vector<std::int32_t> longer = tokens;
    longer.insert(longer.end(), {901, 902, 903, 904});
    const std::int32_t free_host = reader_.HostPoolFreeBlocks();
    const PeerFetchOperation fetch = StartLanding(longer);
    EXPECT_EQ(fetch.end_tokens, static_cast<std::int32_t>(tokens.size()));
    EXPECT_TRUE(
        std::ranges::all_of(fetch.destinations, [](const PeerPage& page) { return page.tier == CacheTier::kHost; }));
    const auto destinations_of = [&](std::uint32_t group) {
        return std::ranges::count_if(fetch.destinations,
                                     [group](const PeerPage& page) { return page.group_id == group; });
    };
    EXPECT_EQ(destinations_of(0), static_cast<std::ptrdiff_t>(tokens.size() / kP)) << "every full page";
    if (GetParam().hybrid) {
        EXPECT_EQ(destinations_of(1), 2) << "the window behind the landing's end";
        EXPECT_TRUE(std::ranges::any_of(fetch.destinations, [](const PeerPage& page) {
            return page.group_id == 2 && page.slot == kPeerStateSlot;
        })) << "the State checkpoint fills the live slot";
    }
    EXPECT_LT(reader_.HostPoolFreeBlocks(), free_host) << "the destinations are reserved";
    EXPECT_EQ(reader_.GetPeerStats().landing_requests, 1u);
    EXPECT_TRUE(reader_.StoragePending()) << "a clear waits for the landing";
    EXPECT_TRUE(PrefillRows(Plan(reader_)).empty()) << "still landing";

    EXPECT_EQ(Fetch(fetch, /*read_succeeds=*/true), fetch.end_tokens);
    EXPECT_FALSE(reader_.StorageProgressPending()) << "landed: held for the admission";
    const ExecutionPlan admitted = Plan(reader_);
    EXPECT_EQ(PrefillRows(admitted), (std::vector<std::pair<std::string, std::int32_t>>{{"r", fetch.end_tokens}}))
        << "the landed prefix is a Host hit";
    const auto hits = reader_.GetHostCacheStats().prefix_hits;
    EXPECT_EQ(hits.host_hit_tokens, static_cast<std::uint64_t>(fetch.end_tokens));
    EXPECT_EQ(hits.peer_hit_tokens, 0u);
    EXPECT_FALSE(CacheOpIds<LoadBackBatch>(admitted).empty()) << "loaded to the Device";
    EXPECT_EQ(reader_.GetPeerStats().landed_tokens, static_cast<std::uint64_t>(fetch.end_tokens));
    EXPECT_EQ(holder_.GetPeerStats().leases, 0u);
}

TEST_P(PeerHostLandingTest, AFailedLandingReturnsItsHostBlocksAndIsAdmittedLocally) {
    const std::vector<std::int32_t> tokens = MakeAlignedTokens(8, kP);
    HolderComputes(tokens);
    std::vector<std::int32_t> longer = tokens;
    longer.insert(longer.end(), {901, 902});
    const std::int32_t free_host = reader_.HostPoolFreeBlocks();
    const PeerFetchOperation fetch = StartLanding(longer);
    EXPECT_EQ(Fetch(fetch, /*read_succeeds=*/false), fetch.begin_tokens);
    EXPECT_EQ(reader_.HostPoolFreeBlocks(), free_host);
    EXPECT_EQ(PrefillRows(Plan(reader_)), (std::vector<std::pair<std::string, std::int32_t>>{{"r", 0}}));
    EXPECT_EQ(reader_.GetPeerStats().failed_landings, 1u);
}

TEST_P(PeerHostLandingTest, AnAbortWhileLandingKeepsTheBlocksUntilTheLandingEnds) {
    const std::vector<std::int32_t> tokens = MakeAlignedTokens(8, kP);
    HolderComputes(tokens);
    std::vector<std::int32_t> longer = tokens;
    longer.insert(longer.end(), {901, 902});
    const std::int32_t free_host = reader_.HostPoolFreeBlocks();
    const PeerFetchOperation fetch = StartLanding(longer);
    Send(reader_, forward::Abort{.request_id = "r"});
    Plan(reader_);
    EXPECT_LT(reader_.HostPoolFreeBlocks(), free_host) << "the reads may still write its blocks";
    EXPECT_TRUE(reader_.StoragePending());
    Fetch(fetch, /*read_succeeds=*/true);
    Plan(reader_);
    EXPECT_FALSE(reader_.StoragePending());
    EXPECT_EQ(reader_.GetPeerStats().landing_requests, 0u);
}

TEST_P(PeerHostLandingTest, ALandedPrefixNotAdmittedInTimeIsNoLongerHeld) {
    const std::vector<std::int32_t> tokens = MakeAlignedTokens(8, kP);
    HolderComputes(tokens);
    std::vector<std::int32_t> longer = tokens;
    longer.insert(longer.end(), {901, 902});
    const PeerFetchOperation fetch = StartLanding(longer);
    Fetch(fetch, /*read_succeeds=*/true);
    // The Ready hold keeps the peer clock: past it, the entries stay in Host
    // as any other, and the admission still finds them.
    Send(reader_, cache::PeerTick{.now_us = 5000});
    EXPECT_EQ(PrefillRows(Plan(reader_)), (std::vector<std::pair<std::string, std::int32_t>>{{"r", fetch.end_tokens}}));
}

// Keep actual write-back tickets outstanding until the selected completion order.
class AsyncHostReservationTest : public ::testing::Test {
protected:
    Scheduler reader{PeerConfigFor("reader")};
    const std::vector<std::int32_t> prefix = MakeAlignedTokens(4, kP);

    void SetUp() override { ASSERT_TRUE(reader.EnableAsyncHostPeer()); }

    PeerLookupRequest Lookup() {
        auto prompt = prefix;
        prompt.insert(prompt.end(), {901, 902});
        reader.SubmitRequests({RequestSpec{.request_id = "peer", .peer_holder = "holder", .tokens = prompt}});
        Plan(reader);
        auto attempts = reader.TakePeerLookups();
        EXPECT_EQ(attempts.size(), 1u);
        return attempts.at(0);
    }

    ExecutionPlan StartStore(const std::vector<std::int32_t>& tokens) {
        reader.SubmitRequests({RequestSpec{.request_id = "local", .tokens = tokens, .max_new_tokens = 1}});
        EXPECT_EQ(PrefillRows(Plan(reader)).size(), 1u);
        Send(reader, forward::ExtendResult{.request_id = "local", .tokens = {7}});
        Send(reader, forward::Finish{.request_id = "local"});
        return Plan(reader);
    }

    void CheckIndependentPages(const ExecutionPlan& store, const PeerFetchOperation& fetch) {
        ASSERT_FALSE(CacheOpIds<WriteBackBatch>(store).empty());
        ASSERT_FALSE(fetch.destinations.empty());
        for (const auto& operation : store.Operations()) {
            const auto* cache = std::get_if<CacheOperation>(&operation);
            const auto* batch = cache ? std::get_if<WriteBackBatch>(cache) : nullptr;
            if (!batch) continue;
            for (const auto& pages : batch->dst_pages) {
                for (const auto& destination : fetch.destinations) {
                    EXPECT_EQ(std::ranges::count(pages, destination.block_id), 0);
                }
            }
        }
    }

    void FinishStore(const ExecutionPlan& store) {
        for (auto id : CacheOpIds<WriteBackBatch>(store)) Send(reader, cache::WriteBackDone{.op_id = id});
    }

    void SameKey(bool peer_first) {
        const auto lookup = Lookup();
        bool retry = false;
        auto fetch = reader.ReservePeerHost(lookup.lease, prefix.size(), retry);
        ASSERT_TRUE(fetch.has_value());
        auto store = StartStore(prefix);
        CheckIndependentPages(store, *fetch);
        const auto free_before = reader.HostPoolFreeBlocks();
        if (!peer_first) FinishStore(store);
        Send(reader, cache::PeerFetchDone{.request_id = "peer", .num_tokens = fetch->end_tokens});
        if (peer_first) FinishStore(store);
        EXPECT_EQ(reader.HostPoolFreeBlocks() - free_before, static_cast<int>(fetch->destinations.size()));
        EXPECT_EQ(PrefillRows(Plan(reader)),
                  (std::vector<std::pair<std::string, std::int32_t>>{{"peer", fetch->end_tokens}}));
    }
};

TEST_F(AsyncHostReservationTest, UnrelatedStoreAndPeerReserveUseDifferentPagesBeforeStoreAck) {
    auto store = StartStore(MakeAlignedTokens(4, kP, 1001));
    auto lookup = Lookup();
    bool retry = false;
    auto fetch = reader.ReservePeerHost(lookup.lease, prefix.size(), retry);
    ASSERT_TRUE(fetch.has_value());
    CheckIndependentPages(store, *fetch);
    Send(reader, cache::PeerFetchDone{.request_id = "peer", .num_tokens = fetch->end_tokens});
    EXPECT_EQ(PrefillRows(Plan(reader)),
              (std::vector<std::pair<std::string, std::int32_t>>{{"peer", fetch->end_tokens}}));
    FinishStore(store);
}

TEST_F(AsyncHostReservationTest, SameKeyStorePublishesFirst) {
    SameKey(false);
}
TEST_F(AsyncHostReservationTest, SameKeyPeerPublishesFirst) {
    SameKey(true);
}

TEST(PeerHostLandingGdsTest, OversizedExactBoundaryDoesNotConsumeOrEvictPages) {
    auto cfg = PeerConfigFor("reader", /*hybrid=*/true);
    cfg.prefix_cache_evict_policy = "gds";
    cfg.prefix_cache_gds_prefill_cost = std::array{1.0, 0.5};
    cfg.peer_config->max_host_landing_bytes = 2;
    Scheduler reader{WithNoStoreHold(cfg)};
    ASSERT_TRUE(reader.EnableAsyncHostPeer());
    const auto large = MakeAlignedTokens(5, kP);
    reader.SubmitRequests({RequestSpec{.request_id = "large", .peer_holder = "holder", .tokens = large}});
    Plan(reader);
    const auto lookup = reader.TakePeerLookups().at(0);
    const auto free_before = reader.HostPoolFreeBlocks();
    const auto before = reader.GetHostCacheStats().gds_evictions;
    bool retry = true;
    EXPECT_FALSE(reader.ReservePeerHost(lookup.lease, 4 * kP, retry));
    EXPECT_FALSE(retry);
    EXPECT_EQ(reader.HostPoolFreeBlocks(), free_before);
    const auto after = reader.GetHostCacheStats().gds_evictions;
    EXPECT_EQ(after.committed_plans, before.committed_plans);
    EXPECT_EQ(after.watermark, before.watermark);
    EXPECT_EQ(after.host_watermark, before.host_watermark);
}

TEST(PeerHostLandingGdsTest, HybridShardsChargeTheOwningRanksInBytes) {
    auto cfg = PeerConfigFor("reader", /*hybrid=*/true);
    cfg.cache_groups[0].shard_count = 2;
    cfg.cache_groups[0].cache_blocks_per_lcm_block = 2;
    cfg.cache_groups[0].total_pages = cfg.device_allocator.NumUsableBlocks() * 2 + 1;
    cfg = WithHostPackingFromDevice(cfg);
    cfg.peer_config->versioned_shards = true;
    cfg.peer_config->host_rank_count = 2;
    // Five sharded KV pages, two replicated window pages, one large replicated State.
    const std::int64_t state_bytes = std::int64_t{1} << 32;
    cfg.peer_config->host_block_bytes = {8, 4, state_bytes};
    const auto needed = state_bytes + 2 * 4 + 3 * 8;
    for (const auto limit : {needed - 1, needed}) {
        cfg.peer_config->max_host_landing_bytes = limit;
        Scheduler reader{WithNoStoreHold(cfg)};
        ASSERT_TRUE(reader.EnableAsyncHostPeer());
        reader.SubmitRequests(
            {RequestSpec{.request_id = "peer", .peer_holder = "holder", .tokens = MakeAlignedTokens(6, kP)}});
        Plan(reader);
        const auto lookup = reader.TakePeerLookups().at(0);
        bool retry = false;
        const auto fetch = reader.ReservePeerHost(lookup.lease, 5 * kP, retry);
        EXPECT_EQ(fetch.has_value(), limit == needed);
        EXPECT_FALSE(retry);
        if (fetch) {
            EXPECT_EQ(fetch->destinations.size(), 8u);
        }
    }
}

TEST_F(AsyncHostReservationTest, HostCreditRetriesPastLookupTimeoutUntilDmaRetires) {
    const auto large = MakeAlignedTokens(23, kP, 2000);
    reader.SubmitRequests({RequestSpec{.request_id = "busy", .peer_holder = "holder", .tokens = large}});
    Plan(reader);
    const auto busy = reader.TakePeerLookups().at(0);
    bool retry = false;
    auto first = reader.ReservePeerHost(busy.lease, 22 * kP, retry);
    ASSERT_TRUE(first);
    auto lookup = Lookup();
    Send(reader, cache::PeerLookupAnswered{.lease = lookup.lease, .num_tokens = static_cast<int>(prefix.size())});
    EXPECT_FALSE(reader.ReservePeerHost(lookup.lease, prefix.size(), retry));
    EXPECT_TRUE(retry);
    Send(reader, forward::Abort{.request_id = "busy"});
    Send(reader, cache::PeerTick{.now_us = 100'000});
    EXPECT_FALSE(reader.ReservePeerHost(lookup.lease, prefix.size(), retry));
    EXPECT_TRUE(retry);
    Send(reader, cache::PeerFetchDone{.request_id = "busy", .num_tokens = first->end_tokens});
    EXPECT_EQ(reader.GetPeerStats().unused_host_landings, 1u);
    EXPECT_EQ(reader.GetPeerStats().failed_landings, 0u);
    EXPECT_EQ(reader.GetPeerStats().landed_tokens, 0u);
    auto next = reader.ReservePeerHost(lookup.lease, prefix.size(), retry);
    ASSERT_TRUE(next);
    EXPECT_FALSE(retry);
    Send(reader, cache::PeerFetchDone{.request_id = "peer", .num_tokens = next->end_tokens});
    EXPECT_EQ(PrefillRows(Plan(reader)),
              (std::vector<std::pair<std::string, std::int32_t>>{{"peer", next->end_tokens}}));
}

TEST_F(AsyncHostReservationTest, BypassedLocalAdmissionRetainsGrantAndCommittedAdmissionRevokesIt) {
    auto lookup = Lookup();
    Send(reader, cache::PeerLookupAnswered{.lease = lookup.lease, .num_tokens = static_cast<int>(prefix.size())});
    reader.NextExecutionPlan({.allow_prefill = false, .apply_prefill_watermark = false});
    Send(reader, cache::PeerTick{.now_us = 100'000});
    EXPECT_EQ(reader.GetPeerStats().looking_requests, 1u);
    const auto local = Plan(reader);
    EXPECT_EQ(PrefillRows(local), (std::vector<std::pair<std::string, std::int32_t>>{{"peer", 0}}));
    ASSERT_EQ(local.peer_local_choices.size(), 1u);
    EXPECT_EQ(local.peer_local_choices.front().second, "local_sufficient");
    bool retry = true;
    EXPECT_FALSE(reader.ReservePeerHost(lookup.lease, prefix.size(), retry));
    EXPECT_FALSE(retry);
}

TEST(PeerSchedulerConfigTest, HostLandingsNeedAHostPoolAndCredits) {
    EXPECT_NO_THROW(PeerConfigFor("ok", /*hybrid=*/false).Validate());
    SchedulerConfig no_credits = PeerConfigFor("c", false);
    no_credits.peer_config->max_host_landing_bytes = 0;
    EXPECT_THROW(no_credits.Validate(), std::invalid_argument);
    SchedulerConfig device_with_credits = PeerConfigFor("d");
    device_with_credits.peer_config->landing_tier = PeerLandingTier::kDevice;
    device_with_credits.peer_config->max_host_landing_bytes = 4;
    EXPECT_THROW(device_with_credits.Validate(), std::invalid_argument) << "Device landings use no Host credits";
    SchedulerConfig missing_size = PeerConfigFor("t", false);
    missing_size.peer_config->host_block_bytes.clear();
    EXPECT_THROW(missing_size.Validate(), std::invalid_argument);
}

TEST(PeerSchedulerConfigTest, PeerSharingNeedsPrefixCachingAndNoReplayableGroup) {
    EXPECT_NO_THROW(DecodePeerConfigFor("d").Validate());
    SchedulerConfig uncached = PeerConfigFor("u");
    uncached.disable_prefix_cache = true;
    EXPECT_THROW(uncached.Validate(), std::invalid_argument);
    SchedulerConfig replayable = PeerConfigFor("r");
    replayable.cache_groups.front().replayable = true;
    EXPECT_THROW(replayable.Validate(), std::invalid_argument);
    EXPECT_NO_THROW(PeerConfigFor("ok").Validate());
}

TEST(PeerLifecycleAccountingTest, PeerLookingAndPeerLandingCountInSizesAndCanAbort) {
    Scheduler holder{PeerConfigFor("holder")};
    Scheduler reader{PeerConfigFor("reader")};
    const std::vector<std::int32_t> prefix = MakeAlignedTokens(6, kP);
    holder.SubmitRequests({RequestSpec{.request_id = "seed", .tokens = prefix, .max_new_tokens = 1}});
    ASSERT_EQ(PrefillRows(Plan(holder)).size(), 1u);
    Send(holder, forward::ExtendResult{.request_id = "seed", .tokens = {7}});
    Send(holder, forward::Finish{.request_id = "seed"});
    Plan(holder);

    std::vector<std::int32_t> prompt = prefix;
    prompt.insert(prompt.end(), {901, 902, 903, 904});
    reader.SubmitRequests({RequestSpec{.request_id = "r1", .peer_holder = "holder", .tokens = prompt},
                           RequestSpec{.request_id = "r2", .peer_holder = "holder", .tokens = prompt}});
    EXPECT_TRUE(PrefillRows(Plan(reader)).empty());
    EXPECT_EQ(reader.WaitingSize(), 2u);
    EXPECT_EQ(reader.PendingPrefillTokens(), 2 * static_cast<std::int64_t>(prompt.size()));
    EXPECT_TRUE(reader.CanAbortBeforeAdmission("r2"));
    Send(reader, forward::Abort{.request_id = "r2"});
    EXPECT_EQ(reader.WaitingSize(), 1u);

    HolderServicer servicer{holder};
    for (const PeerLookupRequest& lookup : reader.TakePeerLookups()) {
        if (lookup.request_id == "r1") {
            const PeerAnswer ans = servicer.Lookup(lookup);
            Send(reader, cache::PeerLookupAnswered{.lease = ans.lease, .num_tokens = ans.num_tokens});
        }
    }
    const ExecutionPlan landing = Plan(reader);
    ASSERT_EQ(landing.peer_fetches.size(), 1u);
    EXPECT_EQ(reader.WaitingSize(), 1u);
    EXPECT_EQ(reader.PrefillSize(), 0u);
    EXPECT_TRUE(reader.CanAbortBeforeAdmission("r1"));
    EXPECT_EQ(reader.PendingPrefillTokens(), static_cast<std::int64_t>(prompt.size()));
}

TEST(PeerEndpointNormalizationTest, Dp0AliasesNormalizeForSelfAndCrossRankHints) {
    EXPECT_EQ(CanonicalPeerEndpoint("10.0.0.1:7100/0"), "10.0.0.1:7100");
    EXPECT_EQ(CanonicalPeerEndpoint("10.0.0.1:7100/00"), "10.0.0.1:7100");
    EXPECT_EQ(CanonicalPeerEndpoint("10.0.0.1:7100/+0"), "10.0.0.1:7100");
    EXPECT_EQ(CanonicalPeerEndpoint("[::1]:7100/00"), "[::1]:7100");
    EXPECT_EQ(CanonicalPeerEndpoint("10.0.0.1:7100/1"), "10.0.0.1:7100/1");

    Scheduler holder{PeerConfigFor("10.0.0.1:8680")};
    Scheduler reader{PeerConfigFor("10.0.0.1:8680/1")};
    const std::vector<std::int32_t> prefix = MakeAlignedTokens(6, kP);
    holder.SubmitRequests({RequestSpec{.request_id = "seed", .tokens = prefix, .max_new_tokens = 1}});
    ASSERT_EQ(PrefillRows(Plan(holder)).size(), 1u);
    Send(holder, forward::ExtendResult{.request_id = "seed", .tokens = {7}});
    Send(holder, forward::Finish{.request_id = "seed"});
    Plan(holder);

    std::vector<std::int32_t> prompt = prefix;
    prompt.insert(prompt.end(), {801, 802});
    holder.SubmitRequests({RequestSpec{.request_id = "self0", .peer_holder = "10.0.0.1:8680/0", .tokens = prompt}});
    EXPECT_EQ(PrefillRows(Plan(holder)).size(), 1u);
    EXPECT_TRUE(holder.TakePeerLookups().empty());

    reader.SubmitRequests({RequestSpec{.request_id = "cross0", .peer_holder = "10.0.0.1:8680/00", .tokens = prompt}});
    EXPECT_TRUE(PrefillRows(Plan(reader)).empty());
    const auto lookups = reader.TakePeerLookups();
    ASSERT_EQ(lookups.size(), 1u);
    EXPECT_EQ(lookups[0].holder, "10.0.0.1:8680");
}

namespace {
std::vector<DiskOperation> ExtractDiskOps(const ExecutionPlan& plan) {
    std::vector<DiskOperation> ops;
    for (const Operation& op : plan.Operations()) {
        if (const auto* c = std::get_if<CacheOperation>(&op)) {
            if (const auto* d = std::get_if<DiskOperation>(c)) ops.push_back(*d);
        }
    }
    return ops;
}

void WarmOnHolder(Scheduler& holder, const std::vector<std::int32_t>& tokens) {
    holder.SubmitRequests({RequestSpec{.request_id = "h-warm", .tokens = tokens, .max_new_tokens = 1}});
    const ExecutionPlan p1 = Plan(holder);
    Send(holder, forward::ExtendResult{.request_id = "h-warm", .tokens = {7}});
    Send(holder, forward::Finish{.request_id = "h-warm"});
    const ExecutionPlan p2 = Plan(holder);
    for (const auto wb : CacheOpIds<WriteBackBatch>(p1)) Send(holder, cache::WriteBackDone{.op_id = wb});
    for (const auto wb : CacheOpIds<WriteBackBatch>(p2)) Send(holder, cache::WriteBackDone{.op_id = wb});
}

void SeedAndCleanToDisk(Scheduler& reader,
                        const std::vector<std::pair<std::string, std::vector<std::int32_t>>>& seeds) {
    for (const auto& [id, toks] : seeds) {
        reader.SubmitRequests({RequestSpec{.request_id = id, .tokens = toks, .max_new_tokens = 1}});
        const ExecutionPlan p1 = Plan(reader);
        ASSERT_EQ(PrefillRows(p1).size(), 1u);
        Send(reader, forward::ExtendResult{.request_id = id, .tokens = {7}});
        Send(reader, forward::Finish{.request_id = id});
        const ExecutionPlan p2 = Plan(reader);
        for (const auto wb : CacheOpIds<WriteBackBatch>(p1)) Send(reader, cache::WriteBackDone{.op_id = wb});
        for (const auto wb : CacheOpIds<WriteBackBatch>(p2)) Send(reader, cache::WriteBackDone{.op_id = wb});
    }
    for (int i = 0; i < 3; ++i) {
        const std::string pid = "press-" + std::to_string(i);
        reader.SubmitRequests(
            {RequestSpec{.request_id = pid, .tokens = MakeAlignedTokens(7, kP, 2000 + i * 100), .max_new_tokens = 1}});
        const ExecutionPlan p1 = Plan(reader);
        for (const auto& w : ExtractDiskOps(p1)) Send(reader, cache::DiskDone{.op_id = w.op_id, .success = true});
        Send(reader, forward::ExtendResult{.request_id = pid, .tokens = {7}});
        Send(reader, forward::Finish{.request_id = pid});
        const ExecutionPlan p2 = Plan(reader);
        for (const auto wb : CacheOpIds<WriteBackBatch>(p1)) Send(reader, cache::WriteBackDone{.op_id = wb});
        for (const auto wb : CacheOpIds<WriteBackBatch>(p2)) Send(reader, cache::WriteBackDone{.op_id = wb});
        for (const auto& w : ExtractDiskOps(p2)) Send(reader, cache::DiskDone{.op_id = w.op_id, .success = true});
    }
    // Temporarily hold free Host blocks and already-clean Host entries so
    // Host safe capacity stays below the clean-reserve watermark until the real
    // cleaning path has flushed every seeded page to Disk.
    CacheCoordinator& coord = SchedulerTestAccess::Coordinator(reader);
    BlockPool* host_pool = coord.Store().HostPool();
    ASSERT_NE(host_pool, nullptr);
    std::vector<CacheBlockRef> held_free;
    const std::array<std::int32_t, 1> bucket{0};
    while (true) {
        auto blocks = host_pool->AcquireBlocksInBuckets(0, bucket);
        if (blocks.empty()) break;
        held_free.push_back(std::move(blocks.front()));
    }
    std::vector<CacheBlockRef> pinned_clean;
    const auto pin_clean_host_entries = [&]() {
        // Collect keys first so `ForEachEntry` never mutates block ownership
        // during traversal.
        std::vector<CacheKey> to_pin;
        for (const auto& group : coord.Store().Groups()) {
            group.Index().ForEachEntry(*host_pool, [&](const CacheKey& key, const auto& entry) {
                if (!entry.pinned && coord.Disk().ContainsDiskCachedBlock(key)) {
                    to_pin.push_back(key);
                }
            });
        }
        for (const CacheKey& key : to_pin) {
            if (auto pin = coord.Store().Groups()[key.group_id].Index().Find(*host_pool, key)) {
                pinned_clean.push_back(std::move(pin));
            }
        }
    };
    pin_clean_host_entries();
    for (int step = 0; step < 32; ++step) {
        const auto ops = ExtractDiskOps(Plan(reader));
        if (ops.empty()) break;
        for (const auto& w : ops) Send(reader, cache::DiskDone{.op_id = w.op_id, .success = true});
        pin_clean_host_entries();
    }
    pinned_clean.clear();
    held_free.clear();
    for (const auto& [id, toks] : seeds) {
        std::vector<std::span<const std::int32_t>> pages;
        for (std::size_t off = 0; off + kP <= toks.size(); off += kP) pages.emplace_back(toks.data() + off, kP);
        for (const CacheKey& key : coord.Store().KeysForGroup(ComputePrefixHashes(pages, ""), 0)) {
            ASSERT_TRUE(coord.Disk().ContainsDiskCachedBlock(key)) << "seed " << id << " did not reach Disk";
        }
    }
}

void EvictHostTokens(Scheduler& reader, const std::vector<std::int32_t>& toks) {
    CacheCoordinator& coord = SchedulerTestAccess::Coordinator(reader);
    std::vector<std::span<const std::int32_t>> pages;
    for (std::size_t off = 0; off < toks.size(); off += kP) pages.emplace_back(toks.data() + off, kP);
    for (const CacheKey& key : coord.Store().KeysForGroup(ComputePrefixHashes(pages, ""), 0)) {
        if (const auto loc = coord.Store().LocationOf(*coord.Store().HostPool(), 0, key)) {
            ASSERT_TRUE(coord.Evictor().EvictHostCachedBlock(0, *loc, &CacheEvictor::HostEvictionStats::lru));
        }
    }
}
}  // namespace

TEST(PeerDiskInterleavingTest, DiskCreditsAndLookingReadyHoldCoordinateCleanlyWithPeerLanding) {
    Scheduler holder{PeerConfigFor("holder")};
    const std::vector<std::int32_t> full_prefix = MakeAlignedTokens(8, kP);
    WarmOnHolder(holder, full_prefix);

    SchedulerConfig cfg = PeerConfigFor("reader", /*hybrid=*/false);
    cfg.device_allocator.total_pages = 17;
    cfg.cache_groups.front().total_pages = 17;
    cfg.host_allocator.total_pages = 33;
    cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
    cfg.disk_allocator.total_pages = 33;
    cfg.disk_config = DiskConfig{.max_operations = 4,
                                 .max_blocks_per_operation = 32,
                                 .max_host_blocks = 4,
                                 .max_write_host_blocks = 4,
                                 .max_queued_cleanings = 32,
                                 .min_prefetch_tokens = kP,
                                 .wait_timeout_us = 10'000,
                                 .ready_timeout_us = 50};
    cfg.max_batch_size = 1;
    cfg.max_resident_requests = 1;
    SetTestSnapshotPool(cfg);
    Scheduler reader{WithNoStoreHold(cfg)};

    Send(reader, cache::StorageTick{.now_us = 1, .allow_forward = true, .allow_storage = true});
    const std::vector<std::int32_t> short_prefix(full_prefix.begin(), full_prefix.begin() + 2 * kP);
    const std::vector<std::int32_t> other_disk = MakeAlignedTokens(4, kP, 5000);
    SeedAndCleanToDisk(reader, {{"s1", short_prefix}, {"s2", other_disk}});
    ASSERT_TRUE(SchedulerTestAccess::Coordinator(reader).ClearDeviceCache());
    EvictHostTokens(reader, short_prefix);
    EvictHostTokens(reader, other_disk);

    // Occupy the 1 resident slot and exhaust all 4 Disk read credits with `disk-hog`.
    reader.SubmitRequests(
        {RequestSpec{.request_id = "blk", .tokens = MakeAlignedTokens(2, kP, 8000), .max_new_tokens = 4}});
    ASSERT_EQ(PrefillRows(Plan(reader)).size(), 1u);
    std::vector<std::int32_t> hog = other_disk;
    hog.insert(hog.end(), {7001, 7002});
    std::vector<std::int32_t> peer_toks = full_prefix;
    peer_toks.insert(peer_toks.end(), {9001, 9002});
    reader.SubmitRequests(
        {RequestSpec{.request_id = "hog", .tokens = hog, .max_new_tokens = 1},
         RequestSpec{.request_id = "r-peer", .peer_holder = "holder", .tokens = peer_toks, .max_new_tokens = 1}});

    const auto reads_a = ExtractDiskOps(Plan(reader));
    ASSERT_EQ(reads_a.size(), 1u);
    EXPECT_TRUE(reader.TakePeerLookups().empty()) << "preparePeer waits while Disk is credit-exhausted";

    // Free credits -> r-peer prefetches [0, 4) from Disk, carries Ready hold into PeerLooking.
    Send(reader, cache::DiskDone{.op_id = reads_a[0].op_id, .success = true});
    Send(reader, forward::Abort{.request_id = "hog"});
    const auto reads_b = ExtractDiskOps(Plan(reader));
    ASSERT_EQ(reads_b.size(), 1u);
    Send(reader, cache::DiskDone{.op_id = reads_b[0].op_id, .success = true});
    Plan(reader);
    EXPECT_EQ(reader.GetDiskStats().ready_requests, 1u);
    EXPECT_EQ(reader.GetDiskStats().held_host_blocks, 2u);
    const auto lookups = reader.TakePeerLookups();
    ASSERT_EQ(lookups.size(), 1u);

    // Holder answers 16 tokens -> startPeerHostLanding keeps Disk storage_hold
    // alive while landing [4, 16) so [0, 4) cannot be evicted under Host pressure.
    HolderServicer servicer{holder};
    const PeerAnswer ans = servicer.Lookup(lookups[0]);
    Send(reader, cache::PeerLookupAnswered{.lease = ans.lease, .num_tokens = ans.num_tokens});
    for (int i = 0; i < 4; ++i) Send(reader, forward::ExtendResult{.request_id = "blk", .tokens = {7}});
    Send(reader, forward::Finish{.request_id = "blk"});

    const ExecutionPlan p_land = Plan(reader);
    EXPECT_TRUE(ExtractDiskOps(p_land).empty());
    ASSERT_EQ(p_land.peer_fetches.size(), 1u);
    EXPECT_EQ(p_land.peer_fetches[0].begin_tokens, 4);
    EXPECT_EQ(p_land.peer_fetches[0].end_tokens, 16);
    EXPECT_EQ(reader.GetDiskStats().held_host_blocks, 2u);
    EXPECT_EQ(reader.GetDiskStats().ready_requests, 1u);

    // Expiring the Disk Ready hold via StorageTick releases only the Disk hold
    // and leaves the in-flight peer Host landing untouched.
    Send(reader, cache::StorageTick{.now_us = 100, .allow_forward = true, .allow_storage = true});
    EXPECT_EQ(reader.GetDiskStats().held_host_blocks, 0u);
    EXPECT_EQ(reader.GetDiskStats().ready_expirations, 1u);
    EXPECT_EQ(reader.GetDiskStats().wait_timeouts, 0u);
    EXPECT_EQ(reader.GetPeerStats().landing_requests, 1u);

    // PeerFetchDone Ready hold allows CanPrepareStorageClear() -> ClearCache().
    Send(reader, cache::PeerFetchDone{.request_id = "r-peer", .num_tokens = 16});
    ASSERT_TRUE(reader.StoragePending());
    EXPECT_TRUE(reader.CanPrepareStorageClear());
    reader.CancelStorageForClear();
    EXPECT_TRUE(reader.ClearCache());
}

TEST(PeerDiskInterleavingTest, DiskReadyHoldSurvivesFailedPeerHostLandingAsFallback) {
    Scheduler holder{PeerConfigFor("holder")};
    const std::vector<std::int32_t> full_prefix = MakeAlignedTokens(4, kP);
    WarmOnHolder(holder, full_prefix);

    SchedulerConfig cfg = PeerConfigFor("reader", /*hybrid=*/false);
    cfg.device_allocator.total_pages = 17;
    cfg.cache_groups.front().total_pages = 17;
    cfg.host_allocator.total_pages = 33;
    cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
    cfg.disk_allocator.total_pages = 33;
    cfg.disk_config = DiskConfig{.max_operations = 4,
                                 .max_blocks_per_operation = 32,
                                 .max_host_blocks = 8,
                                 .max_write_host_blocks = 4,
                                 .max_queued_cleanings = 32,
                                 .min_prefetch_tokens = kP,
                                 .wait_timeout_us = 10'000,
                                 .ready_timeout_us = 10'000};
    cfg.max_batch_size = 1;
    cfg.max_resident_requests = 1;
    SetTestSnapshotPool(cfg);
    Scheduler reader{WithNoStoreHold(cfg)};

    Send(reader, cache::StorageTick{.now_us = 1, .allow_forward = true, .allow_storage = true});
    const std::vector<std::int32_t> short_prefix(full_prefix.begin(), full_prefix.begin() + 2 * kP);
    SeedAndCleanToDisk(reader, {{"s1", short_prefix}});
    ASSERT_TRUE(SchedulerTestAccess::Coordinator(reader).ClearDeviceCache());
    EvictHostTokens(reader, short_prefix);

    reader.SubmitRequests(
        {RequestSpec{.request_id = "blk", .tokens = MakeAlignedTokens(2, kP, 8000), .max_new_tokens = 1}});
    ASSERT_EQ(PrefillRows(Plan(reader)).size(), 1u);

    std::vector<std::int32_t> peer_toks = full_prefix;
    peer_toks.insert(peer_toks.end(), {9001, 9002});
    reader.SubmitRequests(
        {RequestSpec{.request_id = "r-fb", .peer_holder = "holder", .tokens = peer_toks, .max_new_tokens = 1}});
    const auto reads = ExtractDiskOps(Plan(reader));
    ASSERT_EQ(reads.size(), 1u);
    Send(reader, cache::DiskDone{.op_id = reads[0].op_id, .success = true});
    Plan(reader);
    EXPECT_EQ(reader.GetDiskStats().held_host_blocks, 2u);
    const auto lookups = reader.TakePeerLookups();
    ASSERT_EQ(lookups.size(), 1u);

    HolderServicer servicer{holder};
    const PeerAnswer ans = servicer.Lookup(lookups[0]);
    Send(reader, cache::PeerLookupAnswered{.lease = ans.lease, .num_tokens = ans.num_tokens});
    const ExecutionPlan p_land = Plan(reader);
    ASSERT_EQ(p_land.peer_fetches.size(), 1u);
    EXPECT_EQ(p_land.peer_fetches[0].begin_tokens, 4);
    EXPECT_EQ(reader.GetDiskStats().held_host_blocks, 2u);

    // Under Host eviction pressure while the peer Host landing is in flight,
    // the Disk-prefetched [0, 4) Host blocks stay pinned and cannot be evicted.
    {
        CacheCoordinator& coord = SchedulerTestAccess::Coordinator(reader);
        std::vector<std::span<const std::int32_t>> pages;
        for (std::size_t off = 0; off < short_prefix.size(); off += kP) {
            pages.emplace_back(short_prefix.data() + off, kP);
        }
        for (const CacheKey& key : coord.Store().KeysForGroup(ComputePrefixHashes(pages, ""), 0)) {
            const auto loc = coord.Store().LocationOf(*coord.Store().HostPool(), 0, key);
            ASSERT_TRUE(loc.has_value());
            EXPECT_FALSE(coord.Evictor().EvictHostCachedBlock(0, *loc, &CacheEvictor::HostEvictionStats::lru));
        }
    }

    // Peer Host landing fails -> Disk Ready hold stays intact as fallback.
    Send(reader, cache::PeerFetchDone{.request_id = "r-fb", .num_tokens = 0});
    EXPECT_EQ(reader.GetDiskStats().held_host_blocks, 2u);
    EXPECT_EQ(reader.GetDiskStats().ready_requests, 1u);

    // Release blocker and admit r-fb: it reuses the Disk-prefetched [0, 4) Host hit.
    while (SchedulerTestAccess::ResultsInFlight(reader, "blk") > 0) {
        Send(reader, forward::ExtendResult{.request_id = "blk", .tokens = {7}});
    }
    Send(reader, forward::Finish{.request_id = "blk"});
    const ExecutionPlan admitted = Plan(reader);
    const auto rows = PrefillRows(admitted);
    ASSERT_EQ(rows.size(), 1u);
    EXPECT_EQ(rows[0].first, "r-fb");
    EXPECT_EQ(rows[0].second, 4);
    EXPECT_EQ(reader.GetDiskStats().held_host_blocks, 0u);
}

TEST(PeerDiskInterleavingTest, DiskReadyHoldSurvivesASuccessfulPeerHostLandingUntilAdmission) {
    Scheduler holder{PeerConfigFor("holder")};
    const std::vector<std::int32_t> full_prefix = MakeAlignedTokens(4, kP);
    WarmOnHolder(holder, full_prefix);

    SchedulerConfig cfg = PeerConfigFor("reader", /*hybrid=*/false);
    cfg.device_allocator.total_pages = 17;
    cfg.cache_groups.front().total_pages = 17;
    cfg.host_allocator.total_pages = 33;
    cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
    cfg.disk_allocator.total_pages = 33;
    cfg.disk_config = DiskConfig{.max_operations = 4,
                                 .max_blocks_per_operation = 32,
                                 .max_host_blocks = 8,
                                 .max_write_host_blocks = 4,
                                 .max_queued_cleanings = 32,
                                 .min_prefetch_tokens = kP,
                                 .wait_timeout_us = 10'000,
                                 .ready_timeout_us = 10'000};
    cfg.max_batch_size = 1;
    cfg.max_resident_requests = 1;
    SetTestSnapshotPool(cfg);
    Scheduler reader{WithNoStoreHold(cfg)};

    Send(reader, cache::StorageTick{.now_us = 1, .allow_forward = true, .allow_storage = true});
    const std::vector<std::int32_t> short_prefix(full_prefix.begin(), full_prefix.begin() + 2 * kP);
    SeedAndCleanToDisk(reader, {{"s1", short_prefix}});
    ASSERT_TRUE(SchedulerTestAccess::Coordinator(reader).ClearDeviceCache());
    EvictHostTokens(reader, short_prefix);

    reader.SubmitRequests(
        {RequestSpec{.request_id = "blk", .tokens = MakeAlignedTokens(2, kP, 8000), .max_new_tokens = 1}});
    ASSERT_EQ(PrefillRows(Plan(reader)).size(), 1u);

    std::vector<std::int32_t> peer_toks = full_prefix;
    peer_toks.insert(peer_toks.end(), {9001, 9002});
    reader.SubmitRequests(
        {RequestSpec{.request_id = "r-ok", .peer_holder = "holder", .tokens = peer_toks, .max_new_tokens = 1}});
    const auto reads = ExtractDiskOps(Plan(reader));
    ASSERT_EQ(reads.size(), 1u);
    Send(reader, cache::DiskDone{.op_id = reads[0].op_id, .success = true});
    Plan(reader);
    EXPECT_EQ(reader.GetDiskStats().held_host_blocks, 2u);
    const auto lookups = reader.TakePeerLookups();
    ASSERT_EQ(lookups.size(), 1u);

    HolderServicer servicer{holder};
    const PeerAnswer ans = servicer.Lookup(lookups[0]);
    Send(reader, cache::PeerLookupAnswered{.lease = ans.lease, .num_tokens = ans.num_tokens});
    const ExecutionPlan p_land = Plan(reader);
    ASSERT_EQ(p_land.peer_fetches.size(), 1u);
    EXPECT_EQ(p_land.peer_fetches[0].begin_tokens, 4);
    EXPECT_EQ(reader.GetDiskStats().held_host_blocks, 2u);

    // Under Host eviction pressure while the peer Host landing is in flight,
    // the Disk-prefetched [0, 4) Host blocks stay pinned and cannot be evicted.
    {
        CacheCoordinator& coord = SchedulerTestAccess::Coordinator(reader);
        std::vector<std::span<const std::int32_t>> pages;
        for (std::size_t off = 0; off < short_prefix.size(); off += kP) {
            pages.emplace_back(short_prefix.data() + off, kP);
        }
        for (const CacheKey& key : coord.Store().KeysForGroup(ComputePrefixHashes(pages, ""), 0)) {
            const auto loc = coord.Store().LocationOf(*coord.Store().HostPool(), 0, key);
            ASSERT_TRUE(loc.has_value());
            EXPECT_FALSE(coord.Evictor().EvictHostCachedBlock(0, *loc, &CacheEvictor::HostEvictionStats::lru));
        }
    }

    // The landing succeeds: its hold takes the request's hold slot, and the Disk
    // hold under the prefix it extends stays until admission.
    Send(reader, cache::PeerFetchDone{.request_id = "r-ok", .num_tokens = p_land.peer_fetches[0].end_tokens});
    EXPECT_EQ(reader.GetDiskStats().held_host_blocks, 2u);
    EXPECT_EQ(reader.GetDiskStats().ready_requests, 1u);
    {
        CacheCoordinator& coord = SchedulerTestAccess::Coordinator(reader);
        std::vector<std::span<const std::int32_t>> pages;
        for (std::size_t off = 0; off < short_prefix.size(); off += kP) {
            pages.emplace_back(short_prefix.data() + off, kP);
        }
        for (const CacheKey& key : coord.Store().KeysForGroup(ComputePrefixHashes(pages, ""), 0)) {
            const auto loc = coord.Store().LocationOf(*coord.Store().HostPool(), 0, key);
            ASSERT_TRUE(loc.has_value());
            EXPECT_FALSE(coord.Evictor().EvictHostCachedBlock(0, *loc, &CacheEvictor::HostEvictionStats::lru));
        }
    }

    // Admission resumes from the whole landed prefix and gives both holds up.
    while (SchedulerTestAccess::ResultsInFlight(reader, "blk") > 0) {
        Send(reader, forward::ExtendResult{.request_id = "blk", .tokens = {7}});
    }
    Send(reader, forward::Finish{.request_id = "blk"});
    const auto rows = PrefillRows(Plan(reader));
    ASSERT_EQ(rows.size(), 1u);
    EXPECT_EQ(rows[0].first, "r-ok");
    EXPECT_EQ(rows[0].second, p_land.peer_fetches[0].end_tokens);
    EXPECT_EQ(reader.GetDiskStats().held_host_blocks, 0u);
    EXPECT_EQ(reader.GetDiskStats().ready_requests, 0u);
}

TEST(PeerDiskInterleavingTest, AsyncHostPeerWithDiskReadyHoldCompletesAndPreservesBase) {
    Scheduler holder{PeerConfigFor("holder")};
    const std::vector<std::int32_t> full_prefix = MakeAlignedTokens(4, kP);
    WarmOnHolder(holder, full_prefix);

    auto make_async_reader = [] {
        SchedulerConfig cfg = PeerConfigFor("reader", /*hybrid=*/false);
        cfg.device_allocator.total_pages = 17;
        cfg.cache_groups.front().total_pages = 17;
        cfg.host_allocator.total_pages = 33;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
        cfg.disk_allocator.total_pages = 33;
        cfg.disk_config = DiskConfig{.max_operations = 4,
                                     .max_blocks_per_operation = 32,
                                     .max_host_blocks = 8,
                                     .max_write_host_blocks = 4,
                                     .max_queued_cleanings = 32,
                                     .min_prefetch_tokens = kP,
                                     .wait_timeout_us = 10'000,
                                     .ready_timeout_us = 10'000};
        cfg.max_batch_size = 1;
        cfg.max_resident_requests = 1;
        SetTestSnapshotPool(cfg);
        return Scheduler{WithNoStoreHold(cfg)};
    };

    const std::vector<std::int32_t> short_prefix(full_prefix.begin(), full_prefix.begin() + 2 * kP);
    std::vector<std::int32_t> peer_toks = full_prefix;
    peer_toks.insert(peer_toks.end(), {9001, 9002});

    // Subcase 1: async_host_peer_ + Disk Ready hold + successful peer Host landing
    // must NOT strand in PeerLooking, must keep the Disk base hold pinned until
    // admission, and must release both holds on admission.
    {
        Scheduler reader = make_async_reader();
        ASSERT_TRUE(reader.EnableAsyncHostPeer());
        Send(reader, cache::StorageTick{.now_us = 1, .allow_forward = true, .allow_storage = true});
        Send(reader, cache::PeerTick{.now_us = 1, .expire = false});
        SeedAndCleanToDisk(reader, {{"s1", short_prefix}});
        ASSERT_TRUE(SchedulerTestAccess::Coordinator(reader).ClearDeviceCache());
        EvictHostTokens(reader, short_prefix);

        reader.SubmitRequests(
            {RequestSpec{.request_id = "blk", .tokens = MakeAlignedTokens(2, kP, 8000), .max_new_tokens = 1}});
        ASSERT_EQ(PrefillRows(Plan(reader)).size(), 1u);

        reader.SubmitRequests({RequestSpec{
            .request_id = "r-async-ok", .peer_holder = "holder", .tokens = peer_toks, .max_new_tokens = 1}});
        const auto reads = ExtractDiskOps(Plan(reader));
        ASSERT_EQ(reads.size(), 1u);
        Send(reader, cache::DiskDone{.op_id = reads[0].op_id, .success = true});
        Plan(reader);
        EXPECT_EQ(reader.GetDiskStats().held_host_blocks, 2u);
        const auto lookups = reader.TakePeerLookups();
        ASSERT_EQ(lookups.size(), 1u);

        HolderServicer servicer{holder};
        const PeerAnswer ans = servicer.Lookup(lookups[0]);
        ASSERT_EQ(ans.num_tokens, 8);
        Send(reader, cache::PeerLookupAnswered{.lease = ans.lease, .num_tokens = ans.num_tokens});

        // Async worker reserves peer Host destinations while Disk hold is present.
        bool retry = true;
        const auto reserved = reader.ReservePeerHost(ans.lease, ans.num_tokens, retry);
        ASSERT_TRUE(reserved.has_value());
        EXPECT_FALSE(retry);
        EXPECT_EQ(reserved->begin_tokens, 4);
        EXPECT_EQ(reserved->end_tokens, 8);

        // Landing completes -> leaves PeerLooking, preserves Disk hold in storage_base_hold.
        Send(reader, cache::PeerFetchDone{.request_id = "r-async-ok", .num_tokens = reserved->end_tokens});
        EXPECT_EQ(reader.GetPeerStats().landed_tokens, 4u);
        EXPECT_EQ(reader.GetPeerStats().unused_host_landings, 0u);
        EXPECT_EQ(reader.GetDiskStats().held_host_blocks, 2u);
        EXPECT_EQ(reader.GetDiskStats().ready_requests, 1u);

        // Disk base blocks remain non-evictable until admission.
        {
            CacheCoordinator& coord = SchedulerTestAccess::Coordinator(reader);
            std::vector<std::span<const std::int32_t>> pages;
            for (std::size_t off = 0; off < short_prefix.size(); off += kP) {
                pages.emplace_back(short_prefix.data() + off, kP);
            }
            for (const CacheKey& key : coord.Store().KeysForGroup(ComputePrefixHashes(pages, ""), 0)) {
                const auto loc = coord.Store().LocationOf(*coord.Store().HostPool(), 0, key);
                ASSERT_TRUE(loc.has_value());
                EXPECT_FALSE(coord.Evictor().EvictHostCachedBlock(0, *loc, &CacheEvictor::HostEvictionStats::lru));
            }
        }

        while (SchedulerTestAccess::ResultsInFlight(reader, "blk") > 0) {
            Send(reader, forward::ExtendResult{.request_id = "blk", .tokens = {7}});
        }
        Send(reader, forward::Finish{.request_id = "blk"});
        const auto rows = PrefillRows(Plan(reader));
        ASSERT_EQ(rows.size(), 1u);
        EXPECT_EQ(rows[0].first, "r-async-ok");
        EXPECT_EQ(rows[0].second, 8);
        EXPECT_EQ(reader.GetDiskStats().held_host_blocks, 0u);
        EXPECT_EQ(reader.GetDiskStats().ready_requests, 0u);
    }

    // Subcase 2: async_host_peer_ + Disk Ready hold + FAILED peer Host landing
    // restores the Disk Ready hold to storage_hold so local admission keeps it.
    {
        Scheduler reader = make_async_reader();
        ASSERT_TRUE(reader.EnableAsyncHostPeer());
        Send(reader, cache::StorageTick{.now_us = 1, .allow_forward = true, .allow_storage = true});
        Send(reader, cache::PeerTick{.now_us = 1, .expire = false});
        SeedAndCleanToDisk(reader, {{"s1", short_prefix}});
        ASSERT_TRUE(SchedulerTestAccess::Coordinator(reader).ClearDeviceCache());
        EvictHostTokens(reader, short_prefix);

        reader.SubmitRequests(
            {RequestSpec{.request_id = "blk", .tokens = MakeAlignedTokens(2, kP, 8000), .max_new_tokens = 1}});
        ASSERT_EQ(PrefillRows(Plan(reader)).size(), 1u);

        reader.SubmitRequests({RequestSpec{
            .request_id = "r-async-fail", .peer_holder = "holder", .tokens = peer_toks, .max_new_tokens = 1}});
        const auto reads = ExtractDiskOps(Plan(reader));
        ASSERT_EQ(reads.size(), 1u);
        Send(reader, cache::DiskDone{.op_id = reads[0].op_id, .success = true});
        Plan(reader);
        const auto lookups = reader.TakePeerLookups();
        ASSERT_EQ(lookups.size(), 1u);

        HolderServicer servicer{holder};
        const PeerAnswer ans = servicer.Lookup(lookups[0]);
        Send(reader, cache::PeerLookupAnswered{.lease = ans.lease, .num_tokens = ans.num_tokens});
        bool retry = true;
        ASSERT_TRUE(reader.ReservePeerHost(ans.lease, ans.num_tokens, retry).has_value());

        Send(reader, cache::PeerFetchDone{.request_id = "r-async-fail", .num_tokens = 0});
        EXPECT_EQ(reader.GetPeerStats().failed_landings, 1u);
        EXPECT_EQ(reader.GetDiskStats().held_host_blocks, 2u);
        EXPECT_EQ(reader.GetDiskStats().ready_requests, 1u);

        while (SchedulerTestAccess::ResultsInFlight(reader, "blk") > 0) {
            Send(reader, forward::ExtendResult{.request_id = "blk", .tokens = {7}});
        }
        Send(reader, forward::Finish{.request_id = "blk"});
        const auto rows = PrefillRows(Plan(reader));
        ASSERT_EQ(rows.size(), 1u);
        EXPECT_EQ(rows[0].first, "r-async-fail");
        EXPECT_EQ(rows[0].second, 4);
        EXPECT_EQ(reader.GetDiskStats().held_host_blocks, 0u);
        EXPECT_EQ(reader.GetDiskStats().ready_requests, 0u);
    }
}

TEST(PeerDiskInterleavingTest, LandingReadyHoldExpiryAndAbortDropBothLandingAndDiskBaseHold) {
    Scheduler holder{PeerConfigFor("holder")};
    const std::vector<std::int32_t> full_prefix = MakeAlignedTokens(4, kP);
    WarmOnHolder(holder, full_prefix);

    auto make_reader = [] {
        SchedulerConfig cfg = PeerConfigFor("reader", /*hybrid=*/false);
        cfg.device_allocator.total_pages = 17;
        cfg.cache_groups.front().total_pages = 17;
        cfg.host_allocator.total_pages = 33;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
        cfg.disk_allocator.total_pages = 33;
        cfg.disk_config = DiskConfig{.max_operations = 4,
                                     .max_blocks_per_operation = 32,
                                     .max_host_blocks = 8,
                                     .max_write_host_blocks = 4,
                                     .max_queued_cleanings = 32,
                                     .min_prefetch_tokens = kP,
                                     .wait_timeout_us = 10'000,
                                     .ready_timeout_us = 10'000};
        cfg.peer_config->host_ready_timeout_us = 50;
        cfg.max_batch_size = 1;
        cfg.max_resident_requests = 1;
        SetTestSnapshotPool(cfg);
        return Scheduler{WithNoStoreHold(cfg)};
    };

    const std::vector<std::int32_t> short_prefix(full_prefix.begin(), full_prefix.begin() + 2 * kP);
    std::vector<std::int32_t> peer_toks = full_prefix;
    peer_toks.insert(peer_toks.end(), {9001, 9002});

    auto land_with_base_hold = [&](Scheduler& reader, const std::string& rid) {
        Send(reader, cache::StorageTick{.now_us = 1, .allow_forward = true, .allow_storage = true});
        Send(reader, cache::PeerTick{.now_us = 1, .expire = false});
        SeedAndCleanToDisk(reader, {{"s1", short_prefix}});
        ASSERT_TRUE(SchedulerTestAccess::Coordinator(reader).ClearDeviceCache());
        EvictHostTokens(reader, short_prefix);

        reader.SubmitRequests(
            {RequestSpec{.request_id = "blk", .tokens = MakeAlignedTokens(2, kP, 8000), .max_new_tokens = 1}});
        ASSERT_EQ(PrefillRows(Plan(reader)).size(), 1u);
        reader.SubmitRequests(
            {RequestSpec{.request_id = rid, .peer_holder = "holder", .tokens = peer_toks, .max_new_tokens = 1}});
        const auto reads = ExtractDiskOps(Plan(reader));
        ASSERT_EQ(reads.size(), 1u);
        Send(reader, cache::DiskDone{.op_id = reads[0].op_id, .success = true});
        Plan(reader);
        const auto lookups = reader.TakePeerLookups();
        ASSERT_EQ(lookups.size(), 1u);
        HolderServicer servicer{holder};
        const PeerAnswer ans = servicer.Lookup(lookups[0]);
        Send(reader, cache::PeerLookupAnswered{.lease = ans.lease, .num_tokens = ans.num_tokens});
        const ExecutionPlan p_land = Plan(reader);
        ASSERT_EQ(p_land.peer_fetches.size(), 1u);
        Send(reader, cache::PeerFetchDone{.request_id = rid, .num_tokens = p_land.peer_fetches[0].end_tokens});
        ASSERT_EQ(reader.GetDiskStats().held_host_blocks, 2u);
        ASSERT_EQ(reader.GetDiskStats().ready_requests, 1u);
    };

    // 1. Peer-clock expiry of the landing Ready hold also releases storage_base_hold.
    {
        Scheduler reader = make_reader();
        land_with_base_hold(reader, "r-expire");
        Send(reader, cache::PeerTick{.now_us = 100, .expire = true});
        EXPECT_EQ(reader.GetDiskStats().held_host_blocks, 0u);
        EXPECT_EQ(reader.GetDiskStats().ready_requests, 0u);
        EXPECT_FALSE(reader.StoragePending());
    }

    // 2. Aborting a request carrying both storage_hold and storage_base_hold leaks neither.
    {
        Scheduler reader = make_reader();
        land_with_base_hold(reader, "r-abort");
        Send(reader, forward::Abort{.request_id = "r-abort"});
        EXPECT_EQ(reader.GetDiskStats().held_host_blocks, 0u);
        EXPECT_EQ(reader.GetDiskStats().ready_requests, 0u);
        EXPECT_FALSE(reader.StoragePending());
    }
}

TEST(PeerSchedulerLeaseSafetyTest, ExpiredSoftPinMaxLeasesOverflowAndFusedAbortSafety) {
    // 1. max_leases overflow & expired soft pin never phantom-pin or vouch across ClearCache.
    SchedulerConfig cfg = PeerConfigFor("holder");
    cfg.peer_config->max_leases = 2;
    cfg.peer_config->soft_pin_us = 10;
    cfg.peer_config->hard_pin_us = 100;
    Scheduler holder{cfg};
    HolderServicer servicer{holder};

    const std::vector<std::int32_t> prefix = MakeAlignedTokens(4, kP, 100);
    std::vector<std::int32_t> warm = prefix;
    warm.push_back(999);
    WarmOnHolder(holder, warm);
    const auto hashes = holder.PrefixHashesForTokens(warm);
    const auto mk = [&](std::uint64_t id) {
        return PeerLookupRequest{.request_id = "r" + std::to_string(id),
                                 .deadline_us = 1000,
                                 .lease = PeerLeaseId{.reader = "reader", .id = id},
                                 .holder = "holder",
                                 .prefix_hashes = hashes,
                                 .tokens = prefix,
                                 .max_tokens = 8};
    };
    const PeerAnswer a1 = servicer.Lookup(mk(1));
    EXPECT_EQ(a1.num_tokens, 8);
    EXPECT_EQ(servicer.Lookup(mk(2)).num_tokens, 8);
    EXPECT_EQ(servicer.Lookup(mk(3)).num_tokens, 0) << "3rd unsynced lookup past max_leases=2";
    servicer.Head(5);
    EXPECT_EQ(servicer.Lookup(mk(4)).num_tokens, 0) << "synced max_leases=2 overflow";
    servicer.Head(20);  // past soft_pin_us = 10
    EXPECT_FALSE(servicer.Pin(a1.lease).held) << "expired soft pin must not return held=true";

    const PeerAnswer a5 = servicer.Lookup(mk(5));
    ASSERT_TRUE(servicer.Pin(a5.lease).held);
    const std::int64_t before = holder.PlanCalls();
    ASSERT_TRUE(holder.ClearL1Cache());
    ASSERT_TRUE(holder.ClearCache());
    EXPECT_GT(holder.PlanCalls(), before);
    EXPECT_FALSE(servicer.Release(a5.lease, true).held);

    // A cancelled Host transfer keeps its DMA targets until the fetch retires.
    Scheduler h2{PeerConfigFor("holder")};
    WarmOnHolder(h2, warm);
    Scheduler reader{PeerConfigFor("reader")};
    std::vector<std::int32_t> prompt = prefix;
    prompt.push_back(502);
    reader.SubmitRequests(
        {RequestSpec{.request_id = "ab", .peer_holder = "holder/00", .tokens = prompt, .max_new_tokens = 1}});
    Plan(reader);
    const auto lookups = reader.TakePeerLookups();
    ASSERT_EQ(lookups.size(), 1u);
    HolderServicer s2{h2};
    const PeerAnswer ans = s2.Lookup(lookups[0]);
    Send(reader, cache::PeerLookupAnswered{.lease = ans.lease, .num_tokens = ans.num_tokens});
    ASSERT_EQ(Plan(reader).peer_fetches.size(), 1u);
    Send(reader, forward::Abort{.request_id = "ab"});
    EXPECT_EQ(reader.PdTransferSize(), 0u);
    EXPECT_TRUE(reader.StoragePending());
    EXPECT_TRUE(reader.ClearL1Cache());
    Send(reader, cache::PeerFetchDone{.request_id = "ab", .num_tokens = 0});
    EXPECT_FALSE(reader.StoragePending());
    EXPECT_EQ(reader.PdTransferSize(), 0u);
    EXPECT_TRUE(reader.ClearL1Cache());
}

TEST(PeerDeadlineTest, SaturatesOverflowAndHandlesNegativeClock) {
    constexpr auto kMax = std::numeric_limits<std::int64_t>::max();
    constexpr auto kMin = std::numeric_limits<std::int64_t>::min();

    EXPECT_EQ(PeerDeadline(100, 250), 350);
    EXPECT_EQ(PeerDeadline(kMax - 5, 5), kMax);
    EXPECT_EQ(PeerDeadline(kMax - 5, 10), kMax);
    EXPECT_EQ(PeerDeadline(kMax, kMax), kMax);

    // Negative `now_us` must not trigger signed-overflow UB in `max() - now_us`.
    EXPECT_EQ(PeerDeadline(-100, 250), 150);
    EXPECT_EQ(PeerDeadline(-100, kMax), kMax - 100);
    EXPECT_EQ(PeerDeadline(kMin, 10), kMin + 10);
    EXPECT_EQ(PeerDeadline(kMin, kMax), -1);
    EXPECT_EQ(PeerDeadline(kMin + 5, -10), kMin);
    EXPECT_EQ(PeerDeadline(kMin, kMin), kMin);
}

TEST(AsyncWarmLanding, RechecksTheWindowAtTheExactLandingBoundary) {
    for (const int tail : {0, 1}) {
        SCOPED_TRACE(tail);
        auto cfg = PeerConfigFor("reader", /*hybrid=*/true);
        cfg.peer_config->min_fetch_tokens = 1;
        Scheduler reader{cfg};
        ASSERT_TRUE(reader.EnableAsyncHostPeer());
        const auto prompt = MakeAlignedTokens(6, kP);
        const std::vector<std::int32_t> seed(prompt.begin(), prompt.begin() + 4 * kP);
        WarmOnHolder(reader, seed);
        auto& coord = SchedulerTestAccess::Coordinator(reader);
        std::vector<std::span<const std::int32_t>> pages;
        for (int off = 0; off < 4 * kP; off += kP) pages.emplace_back(seed.data() + off, kP);
        const auto key = coord.Store().KeysForGroup(ComputePrefixHashes(pages, ""), 1).back();
        const auto loc = CacheCoordinatorTestAccess::DeviceLocationOf(coord, 1, key);
        ASSERT_TRUE(loc);
        if (coord.Store().LocationOf(*coord.Store().HostPool(), 1, key)) {
            ASSERT_TRUE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coord, key));
        }
        reader.SubmitRequests({RequestSpec{.request_id = "r", .peer_holder = "holder", .tokens = prompt}});
        Plan(reader);
        const auto lookup = reader.TakePeerLookups().at(0);
        bool retry = false;
        const int end = tail ? 4 * kP + tail : 5 * kP;
        const auto fetch = reader.ReservePeerHost(lookup.lease, end, retry);
        ASSERT_TRUE(fetch);
        ASSERT_EQ(fetch->end_tokens, end);
        ASSERT_TRUE(CacheCoordinatorTestAccess::EvictCachedBlock(coord, 1, *loc));
        Send(reader, cache::PeerFetchDone{.request_id = "r", .num_tokens = end});
        ASSERT_TRUE(PrefillRows(Plan(reader)).empty());
        const auto repair = reader.TakePeerLookups();
        ASSERT_EQ(repair.size(), 1u);
        ASSERT_NE(repair[0].lease, lookup.lease);
        const auto second = reader.ReservePeerHost(repair[0].lease, end, retry);
        ASSERT_TRUE(second);
        ASSERT_EQ(second->destinations.size(), 1u);
        EXPECT_EQ(second->destinations.front().group_id, 1);
        Send(reader, cache::PeerFetchDone{.request_id = "r", .num_tokens = end});
        EXPECT_EQ(PrefillRows(Plan(reader)), (std::vector<std::pair<std::string, std::int32_t>>{{"r", end}}));
        EXPECT_TRUE(reader.TakePeerLookups().empty());
    }
}

TEST(AsyncWarmLanding, ReopensForAnEvictedStateEvenWithCompleteHistory) {
    Scheduler reader{PeerConfigFor("reader", /*hybrid=*/true)};
    ASSERT_TRUE(reader.EnableAsyncHostPeer());
    const auto prompt = MakeAlignedTokens(6, kP);
    const std::vector<std::int32_t> seed(prompt.begin(), prompt.begin() + 4 * kP);
    WarmOnHolder(reader, seed);
    auto& coord = SchedulerTestAccess::Coordinator(reader);
    std::vector<std::span<const std::int32_t>> pages;
    for (int off = 0; off < 4 * kP; off += kP) pages.emplace_back(seed.data() + off, kP);
    const auto hashes = ComputePrefixHashes(pages, "");
    const CacheKey checkpoint{.group_id = 2, .content_hash = ContentHash{hashes.back()}};
    const auto loc = CacheCoordinatorTestAccess::DeviceLocationOf(coord, 2, checkpoint);
    ASSERT_TRUE(loc);
    const auto history = coord.Store().KeysForGroup(hashes, 0).back();
    const auto page = CacheCoordinatorTestAccess::DeviceLocationOf(coord, 0, history);
    ASSERT_TRUE(page);
    // Remove only the page, leaving a Device checkpoint on the boundary.
    ASSERT_TRUE(CacheCoordinatorTestAccess::EvictAloneInto(coord, 0, *page,
                                                           &CacheEvictor::DeviceEvictionStats::admission, nullptr));
    for (const auto& key : {history, checkpoint}) {
        if (coord.Store().LocationOf(*coord.Store().HostPool(), key.group_id, key)) {
            ASSERT_TRUE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coord, key));
        }
    }
    reader.SubmitRequests({RequestSpec{.request_id = "r", .peer_holder = "holder", .tokens = prompt}});
    Plan(reader);
    const auto lookup = reader.TakePeerLookups().at(0);
    bool retry = false;
    const auto fetch = reader.ReservePeerHost(lookup.lease, 4 * kP, retry);
    ASSERT_TRUE(fetch);
    ASSERT_TRUE(CacheCoordinatorTestAccess::DeviceLocationOf(coord, 2, checkpoint));
    ASSERT_TRUE(std::ranges::none_of(fetch->destinations, [](const PeerPage& page) { return page.group_id == 2; }));
    ASSERT_TRUE(CacheCoordinatorTestAccess::EvictCachedBlock(coord, 2, *loc));
    Send(reader, cache::PeerFetchDone{.request_id = "r", .num_tokens = fetch->end_tokens});
    ASSERT_TRUE(PrefillRows(Plan(reader)).empty());
    const auto repair = reader.TakePeerLookups();
    ASSERT_EQ(repair.size(), 1u);
    const auto second = reader.ReservePeerHost(repair[0].lease, 4 * kP, retry);
    ASSERT_TRUE(second);
    ASSERT_EQ(second->destinations.size(), 1u);
    EXPECT_EQ(second->destinations.front().group_id, 2);
    Send(reader, cache::PeerFetchDone{.request_id = "r", .num_tokens = second->end_tokens});
    EXPECT_EQ(PrefillRows(Plan(reader)), (std::vector<std::pair<std::string, std::int32_t>>{{"r", 4 * kP}}));
}

TEST(AsyncWarmLanding, RepairsSkippedDeviceTailWhileTheBoundaryIsPublished) {
    for (const std::uint32_t missing : {2u, 0u}) {
        SCOPED_TRACE(missing);
        auto cfg = PeerConfigFor("reader", /*hybrid=*/true);
        cfg.peer_config->min_fetch_tokens = 1;
        Scheduler reader{cfg};
        ASSERT_TRUE(reader.EnableAsyncHostPeer());
        const auto prompt = MakeAlignedTokens(5, kP);
        constexpr int end = 4 * kP + 1;
        WarmOnHolder(reader, {prompt.begin(), prompt.begin() + end});
        auto& coord = SchedulerTestAccess::Coordinator(reader);
        const auto hashes = reader.PrefixHashesForTokens(prompt);
        const auto hash = HashPrefixPage(std::span{prompt}.subspan(4 * kP, 1), ContentHash{hashes[3]});
        const auto key = [&](int group) { return coord.Store().TailKeysForGroup(group, hash, 1).at(0); };
        // Leave either the State checkpoint or all KV on Device. The
        // opposite part of the tail must arrive via the first Host read.
        const int other = missing == 2 ? 0 : 2;
        for (const int group : {0, 1, 2}) {
            if (coord.Store().LocationOf(*coord.Store().HostPool(), group, key(group))) {
                ASSERT_TRUE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coord, key(group)));
            }
        }
        const auto loc = CacheCoordinatorTestAccess::DeviceLocationOf(coord, other, key(other));
        ASSERT_TRUE(loc);
        ASSERT_TRUE(CacheCoordinatorTestAccess::EvictAloneInto(coord, other, *loc,
                                                               &CacheEvictor::DeviceEvictionStats::admission, nullptr));
        reader.SubmitRequests({RequestSpec{.request_id = "r", .peer_holder = "holder", .tokens = prompt}});
        Plan(reader);
        const auto first = reader.TakePeerLookups();
        ASSERT_EQ(first.size(), 1u);
        bool retry = false;
        const auto fetch = reader.ReservePeerHost(first[0].lease, end, retry);
        ASSERT_TRUE(fetch);
        ASSERT_EQ(fetch->end_tokens, end);
        ASSERT_TRUE(
            std::ranges::none_of(fetch->destinations, [&](const PeerPage& p) { return p.group_id == missing; }));
        const auto skipped = CacheCoordinatorTestAccess::DeviceLocationOf(coord, missing, key(missing));
        ASSERT_TRUE(skipped);
        ASSERT_TRUE(CacheCoordinatorTestAccess::EvictCachedBlock(coord, missing, *skipped));
        Send(reader, cache::PeerFetchDone{.request_id = "r", .num_tokens = end});
        ASSERT_EQ(coord.Store().Boundaries().Tails().TailTokensOf(hash), 1);
        ASSERT_TRUE(PrefillRows(Plan(reader)).empty());
        const auto repair = reader.TakePeerLookups();
        ASSERT_EQ(repair.size(), 1u);
        const auto second = reader.ReservePeerHost(repair[0].lease, end, retry);
        ASSERT_TRUE(second);
        EXPECT_TRUE(
            std::ranges::any_of(second->destinations, [&](const PeerPage& p) { return p.group_id == missing; }));
        Send(reader, cache::PeerFetchDone{.request_id = "r", .num_tokens = end});
        EXPECT_EQ(PrefillRows(Plan(reader)), (std::vector<std::pair<std::string, std::int32_t>>{{"r", end}}));
        EXPECT_TRUE(reader.TakePeerLookups().empty());
    }
}

TEST(AsyncWarmLanding, ReopensOnceForALostDeviceDependencyOnlyWhileReady) {
    enum class Outcome { Repair, Miss, SecondGap, Expired, Exhausted, Frozen };
    for (const auto outcome :
         {Outcome::Repair, Outcome::Miss, Outcome::SecondGap, Outcome::Expired, Outcome::Exhausted, Outcome::Frozen}) {
        SCOPED_TRACE(static_cast<int>(outcome));
        auto cfg = PeerConfigFor("reader");
        Scheduler reader{cfg};
        ASSERT_TRUE(reader.EnableAsyncHostPeer());
        const auto prompt = MakeAlignedTokens(6, kP);
        const std::vector<std::int32_t> seed(prompt.begin(), prompt.begin() + 3 * kP);
        WarmOnHolder(reader, seed);
        EvictHostTokens(reader, seed);
        auto& coord = SchedulerTestAccess::Coordinator(reader);
        const auto keys = coord.Store().KeysForGroup(
            ComputePrefixHashes(std::vector<std::span<const std::int32_t>>{std::span{prompt}.first(kP),
                                                                           std::span{prompt}.subspan(kP, kP)},
                                ""),
            0);
        const auto evict = [&](int i) {
            const auto loc = CacheCoordinatorTestAccess::DeviceLocationOf(coord, 0, keys[i]);
            ASSERT_TRUE(loc);
            ASSERT_TRUE(CacheCoordinatorTestAccess::EvictCachedBlock(coord, 0, *loc));
        };

        reader.SubmitRequests({RequestSpec{.request_id = "r", .peer_holder = "holder", .tokens = prompt}});
        Plan(reader);
        const auto lookup = reader.TakePeerLookups().at(0);
        bool retry = false;
        const auto fetch = reader.ReservePeerHost(lookup.lease, 5 * kP, retry);
        ASSERT_TRUE(fetch);
        ASSERT_GE(fetch->begin_tokens, 2 * kP);
        evict(1);
        Send(reader, cache::PeerFetchDone{.request_id = "r", .num_tokens = fetch->end_tokens});
        if (outcome == Outcome::Exhausted) {
            SchedulerTestAccess::ExhaustPeerLeases(reader);
        } else if (outcome == Outcome::Frozen) {
            SchedulerTestAccess::FreezePeerTarget(reader, lookup.lease);
        } else if (outcome == Outcome::Expired) {
            Send(reader, cache::PeerTick{.now_us = cfg.peer_config->host_ready_timeout_us + 1});
        } else {
            ASSERT_TRUE(PrefillRows(Plan(reader)).empty());
            const auto repair = reader.TakePeerLookups();
            ASSERT_EQ(repair.size(), 1u);
            ASSERT_NE(lookup.lease, repair[0].lease);
            if (outcome == Outcome::Miss) {
                Send(reader, cache::PeerLookupAnswered{.lease = repair[0].lease, .num_tokens = 0});
            } else {
                const auto next = reader.ReservePeerHost(repair[0].lease, 5 * kP, retry);
                ASSERT_TRUE(next);
                EXPECT_TRUE(std::ranges::none_of(
                    next->destinations, [&](const PeerPage& page) { return page.slot >= fetch->begin_tokens / kP; }));
                if (outcome == Outcome::SecondGap) evict(0);
                Send(reader, cache::PeerFetchDone{.request_id = "r", .num_tokens = next->end_tokens});
            }
        }
        const auto rows = PrefillRows(Plan(reader));
        ASSERT_EQ(rows.size(), 1u);
        EXPECT_EQ(rows[0].second, outcome == Outcome::Repair ? 5 * kP : outcome == Outcome::SecondGap ? 0 : kP);
        EXPECT_TRUE(reader.TakePeerLookups().empty());
    }
}

TEST(AsyncWarmLanding, ReleasesWarmHostDependenciesOnFailureAndAbort) {
    for (bool abort : {false, true}) {
        Scheduler reader{PeerConfigFor("reader")};
        ASSERT_TRUE(reader.EnableAsyncHostPeer());
        const auto prompt = MakeAlignedTokens(6, kP);
        WarmOnHolder(reader, std::vector<std::int32_t>(prompt.begin(), prompt.begin() + 3 * kP));
        auto& coord = SchedulerTestAccess::Coordinator(reader);
        ASSERT_TRUE(coord.ClearDeviceCache());
        const auto hashes =
            ComputePrefixHashes(std::vector<std::span<const std::int32_t>>{std::span{prompt}.first(kP)}, "");
        const auto key = coord.Store().KeysForGroup(hashes, 0).front();
        reader.SubmitRequests({RequestSpec{.request_id = "r", .peer_holder = "holder", .tokens = prompt}});
        Plan(reader);
        const auto lookup = reader.TakePeerLookups().at(0);
        bool retry = false;
        ASSERT_TRUE(reader.ReservePeerHost(lookup.lease, 5 * kP, retry));
        ASSERT_FALSE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coord, key));
        if (abort) {
            Send(reader, forward::Abort{.request_id = "r"});
            EXPECT_TRUE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coord, key));
        }
        Send(reader, cache::PeerFetchDone{.request_id = "r", .num_tokens = 0});
        if (!abort) {
            EXPECT_TRUE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coord, key));
        }
        EXPECT_EQ(reader.GetPeerStats().landing_requests, 0u);
    }
}

TEST(AsyncWarmLanding, KeepsHistoryWithoutAResumableStateUntilAdmission) {
    auto cfg = PeerConfigFor("reader", /*hybrid=*/true);
    Scheduler reader{cfg};
    ASSERT_TRUE(reader.EnableAsyncHostPeer());
    // The seed shares two history pages but has its checkpoint on a different branch.
    const auto prompt = MakeAlignedTokens(6, kP);
    auto seed = MakeAlignedTokens(3, kP);
    seed.back() += 50;
    WarmOnHolder(reader, seed);
    auto& coord = SchedulerTestAccess::Coordinator(reader);
    ASSERT_TRUE(coord.ClearDeviceCache());
    reader.SubmitRequests({RequestSpec{.request_id = "r", .peer_holder = "holder", .tokens = prompt}});
    Plan(reader);
    const auto lookup = reader.TakePeerLookups().at(0);
    bool retry = false;
    const auto fetch = reader.ReservePeerHost(lookup.lease, 5 * kP, retry);
    ASSERT_TRUE(fetch);
    ASSERT_EQ(fetch->begin_tokens, 0);
    const auto hashes = ComputePrefixHashes(std::array{std::span{prompt}.first(kP)}, "");
    const auto key = coord.Store().KeysForGroup(hashes, 0).front();
    ASSERT_TRUE(coord.Store().LocationOf(*coord.Store().HostPool(), 0, key));
    EXPECT_TRUE(std::ranges::none_of(fetch->destinations,
                                     [](const PeerPage& page) { return page.group_id == 0 && page.slot < 2; }));
    EXPECT_FALSE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coord, key));
    Send(reader, cache::PeerFetchDone{.request_id = "r", .num_tokens = fetch->end_tokens});
    EXPECT_EQ(reader.GetPeerStats().landed_tokens, 5 * kP);
    EXPECT_TRUE(reader.CanPrepareStorageClear());
    EXPECT_FALSE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coord, key));
    const auto admitted = Plan(reader);
    EXPECT_EQ(PrefillRows(admitted), (std::vector<std::pair<std::string, std::int32_t>>{{"r", 5 * kP}}));
    for (auto op : CacheOpIds<LoadBackBatch>(admitted)) Send(reader, cache::LoadBackDone{.op_id = op});
    EXPECT_TRUE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coord, key));
}

TEST(PeerLandingReuseMissTest, ReadyHoldExpiryWarmBaseCacheClearAndTailDisplacement) {
    Scheduler holder{PeerConfigFor("holder", /*hybrid=*/false)};
    const std::vector<std::int32_t> prefix = MakeAlignedTokens(4, kP, 100);
    std::vector<std::int32_t> warm = prefix;
    warm.push_back(999);
    WarmOnHolder(holder, warm);

    auto make_reader = [] {
        SchedulerConfig cfg = PeerConfigFor("reader", /*hybrid=*/false);
        cfg.peer_config->host_ready_timeout_us = 50;
        cfg.max_batch_size = 1;
        cfg.max_resident_requests = 1;
        return Scheduler{WithNoStoreHold(cfg)};
    };

    std::vector<std::int32_t> prompt = prefix;
    prompt.push_back(777);

    auto plan_and_ack_wb = [](Scheduler& reader) {
        const ExecutionPlan p = Plan(reader);
        for (const auto wb : CacheOpIds<WriteBackBatch>(p)) {
            Send(reader, cache::WriteBackDone{.op_id = wb});
        }
        return p;
    };
    auto start_blocker = [&](Scheduler& reader) {
        reader.SubmitRequests(
            {RequestSpec{.request_id = "blk", .tokens = MakeAlignedTokens(2, kP, 8000), .max_new_tokens = 1}});
        const ExecutionPlan p = plan_and_ack_wb(reader);
        ASSERT_EQ(PrefillRows(p).size(), 1u);
    };
    auto release_blocker = [](Scheduler& reader) {
        while (SchedulerTestAccess::ResultsInFlight(reader, "blk") > 0) {
            Send(reader, forward::ExtendResult{.request_id = "blk", .tokens = {7}});
        }
        Send(reader, forward::Finish{.request_id = "blk"});
        const ExecutionPlan drain =
            reader.NextExecutionPlan(Scheduler::PlanOptions{.allow_prefill = false, .apply_prefill_watermark = false});
        ASSERT_TRUE(PrefillRows(drain).empty());
        for (const auto wb : CacheOpIds<WriteBackBatch>(drain)) {
            Send(reader, cache::WriteBackDone{.op_id = wb});
        }
    };

    // 1a. Ready hold expires and landed Host blocks are evicted -> landing_ready_hold_expired.
    {
        Scheduler reader = make_reader();
        Send(reader, cache::PeerTick{.now_us = 1, .expire = false});
        start_blocker(reader);

        reader.SubmitRequests(
            {RequestSpec{.request_id = "r-exp", .peer_holder = "holder", .tokens = prompt, .max_new_tokens = 1}});
        Plan(reader);
        const auto lookups = reader.TakePeerLookups();
        ASSERT_EQ(lookups.size(), 1u);
        HolderServicer servicer{holder};
        const PeerAnswer ans = servicer.Lookup(lookups[0]);
        Send(reader, cache::PeerLookupAnswered{.lease = ans.lease, .num_tokens = ans.num_tokens});
        const ExecutionPlan p_land = Plan(reader);
        ASSERT_EQ(p_land.peer_fetches.size(), 1u);
        Send(reader, cache::PeerFetchDone{.request_id = "r-exp", .num_tokens = p_land.peer_fetches[0].end_tokens});

        // Expire ready hold and evict landed Host blocks while blocker still occupies the slot.
        Send(reader, cache::PeerTick{.now_us = 100, .expire = true});
        EvictHostTokens(reader, prefix);
        release_blocker(reader);

        const ExecutionPlan admitted = Plan(reader);
        ASSERT_EQ(PrefillRows(admitted), (std::vector<std::pair<std::string, std::int32_t>>{{"r-exp", 0}}));
        ASSERT_EQ(admitted.peer_local_choices.size(), 1u);
        EXPECT_EQ(admitted.peer_local_choices[0],
                  (std::pair<std::string, std::string>{"r-exp", "landing_ready_hold_expired"}));
    }

    // 1b. Ready hold expires, but Host blocks survive -> full reuse, no miss reason.
    {
        Scheduler reader = make_reader();
        Send(reader, cache::PeerTick{.now_us = 1, .expire = false});
        start_blocker(reader);

        reader.SubmitRequests(
            {RequestSpec{.request_id = "r-ok", .peer_holder = "holder", .tokens = prompt, .max_new_tokens = 1}});
        Plan(reader);
        const auto lookups = reader.TakePeerLookups();
        ASSERT_EQ(lookups.size(), 1u);
        HolderServicer servicer{holder};
        const PeerAnswer ans = servicer.Lookup(lookups[0]);
        Send(reader, cache::PeerLookupAnswered{.lease = ans.lease, .num_tokens = ans.num_tokens});
        const ExecutionPlan p_land = Plan(reader);
        ASSERT_EQ(p_land.peer_fetches.size(), 1u);
        Send(reader, cache::PeerFetchDone{.request_id = "r-ok", .num_tokens = p_land.peer_fetches[0].end_tokens});

        Send(reader, cache::PeerTick{.now_us = 100, .expire = true});
        release_blocker(reader);

        const ExecutionPlan admitted = Plan(reader);
        ASSERT_EQ(
            PrefillRows(admitted),
            (std::vector<std::pair<std::string, std::int32_t>>{{"r-ok", static_cast<std::int32_t>(prefix.size())}}));
        EXPECT_TRUE(admitted.peer_local_choices.empty());
    }

    // 2. A landing also depends on already cached Host blocks below the fetched suffix.
    {
        Scheduler reader = make_reader();
        Send(reader, cache::PeerTick{.now_us = 1, .expire = false});
        // Warm the first 2 pages on Host only.
        const std::vector<std::int32_t> local_base(prefix.begin(), prefix.begin() + 2 * kP);
        std::vector<std::int32_t> seed = local_base;
        seed.push_back(555);
        WarmOnHolder(reader, seed);
        ASSERT_TRUE(SchedulerTestAccess::Coordinator(reader).ClearDeviceCache());

        start_blocker(reader);

        reader.SubmitRequests(
            {RequestSpec{.request_id = "r-base", .peer_holder = "holder", .tokens = prompt, .max_new_tokens = 1}});
        Plan(reader);
        const auto lookups = reader.TakePeerLookups();
        ASSERT_EQ(lookups.size(), 1u);
        HolderServicer servicer{holder};
        const PeerAnswer ans = servicer.Lookup(lookups[0]);
        Send(reader, cache::PeerLookupAnswered{.lease = ans.lease, .num_tokens = ans.num_tokens});
        const ExecutionPlan p_land = Plan(reader);
        ASSERT_EQ(p_land.peer_fetches.size(), 1u);
        EXPECT_EQ(p_land.peer_fetches[0].begin_tokens, 2 * kP);
        Send(reader, cache::PeerFetchDone{.request_id = "r-base", .num_tokens = p_land.peer_fetches[0].end_tokens});

        auto& coord = SchedulerTestAccess::Coordinator(reader);
        auto first = std::span{local_base}.first(kP);
        const auto hashes = ComputePrefixHashes(std::array{first}, "");
        const auto key = coord.Store().KeysForGroup(hashes, 0).front();
        ASSERT_TRUE(coord.Store().LocationOf(*coord.Store().HostPool(), 0, key));
        EXPECT_FALSE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coord, key));
        release_blocker(reader);

        const ExecutionPlan admitted = Plan(reader);
        EXPECT_EQ(PrefillRows(admitted), (std::vector<std::pair<std::string, std::int32_t>>{{"r-base", 4 * kP}}));
        EXPECT_TRUE(admitted.peer_local_choices.empty());
    }

    // 3. CancelStorageForClear + ClearCache invalidates the landed Host prefix -> landing_cache_cleared.
    {
        Scheduler reader = make_reader();
        Send(reader, cache::PeerTick{.now_us = 1, .expire = false});
        start_blocker(reader);

        reader.SubmitRequests(
            {RequestSpec{.request_id = "r-clr", .peer_holder = "holder", .tokens = prompt, .max_new_tokens = 1}});
        plan_and_ack_wb(reader);
        const auto lookups = reader.TakePeerLookups();
        ASSERT_EQ(lookups.size(), 1u);
        HolderServicer servicer{holder};
        const PeerAnswer ans = servicer.Lookup(lookups[0]);
        Send(reader, cache::PeerLookupAnswered{.lease = ans.lease, .num_tokens = ans.num_tokens});
        const ExecutionPlan p_land = plan_and_ack_wb(reader);
        ASSERT_EQ(p_land.peer_fetches.size(), 1u);
        Send(reader, cache::PeerFetchDone{.request_id = "r-clr", .num_tokens = p_land.peer_fetches[0].end_tokens});

        release_blocker(reader);
        reader.CancelStorageForClear();
        ASSERT_TRUE(reader.ClearCache());

        const ExecutionPlan admitted = Plan(reader);
        ASSERT_EQ(PrefillRows(admitted), (std::vector<std::pair<std::string, std::int32_t>>{{"r-clr", 0}}));
        ASSERT_EQ(admitted.peer_local_choices.size(), 1u);
        EXPECT_EQ(admitted.peer_local_choices[0],
                  (std::pair<std::string, std::string>{"r-clr", "landing_cache_cleared"}));
    }

    // 3b. Device-only ClearL1Cache leaves Host L2 untouched and must not mask a later
    // Ready hold expiry + eviction as landing_cache_cleared.
    {
        Scheduler reader = make_reader();
        Send(reader, cache::PeerTick{.now_us = 1, .expire = false});
        start_blocker(reader);

        reader.SubmitRequests(
            {RequestSpec{.request_id = "r-l1", .peer_holder = "holder", .tokens = prompt, .max_new_tokens = 1}});
        plan_and_ack_wb(reader);
        const auto lookups = reader.TakePeerLookups();
        ASSERT_EQ(lookups.size(), 1u);
        HolderServicer servicer{holder};
        const PeerAnswer ans = servicer.Lookup(lookups[0]);
        Send(reader, cache::PeerLookupAnswered{.lease = ans.lease, .num_tokens = ans.num_tokens});
        const ExecutionPlan p_land = plan_and_ack_wb(reader);
        ASSERT_EQ(p_land.peer_fetches.size(), 1u);
        Send(reader, cache::PeerFetchDone{.request_id = "r-l1", .num_tokens = p_land.peer_fetches[0].end_tokens});

        release_blocker(reader);
        ASSERT_TRUE(reader.ClearL1Cache());
        Send(reader, cache::PeerTick{.now_us = 100, .expire = true});
        EvictHostTokens(reader, prefix);

        const ExecutionPlan admitted = Plan(reader);
        ASSERT_EQ(PrefillRows(admitted), (std::vector<std::pair<std::string, std::int32_t>>{{"r-l1", 0}}));
        ASSERT_EQ(admitted.peer_local_choices.size(), 1u);
        EXPECT_EQ(admitted.peer_local_choices[0],
                  (std::pair<std::string, std::string>{"r-l1", "landing_ready_hold_expired"}));
    }

    // 4. TailTable displacement under kMaxTailsPerPrior while Ready hold is live -> landing_evicted.
    // Use kTailP = 4 so r-tail lands a 1-token tail that can be displaced by distinct 2-token tails
    // (leaving no offset=1 hint in TailTable even while r-tail's Ready hold pins its Host block).
    {
        constexpr std::int32_t kTailP = 4;
        auto make_tail_cfg = [&](const std::string& name, bool is_reader) {
            SchedulerConfig cfg = PeerConfigFor(name, /*hybrid=*/false);
            cfg.prefix_granularity = kTailP;
            cfg.cache_groups.front().block_granularity = kTailP;
            cfg.peer_config->min_fetch_tokens = 1;  // A single missing token qualifies for repair.
            if (is_reader) {
                cfg.peer_config->host_ready_timeout_us = 50;
                cfg.max_batch_size = 1;
                cfg.max_resident_requests = 1;
            }
            return WithHostPackingFromDevice(cfg);
        };
        Scheduler tail_holder{make_tail_cfg("holder", /*is_reader=*/false)};
        const std::vector<std::int32_t> tail_prefix = MakeAlignedTokens(2, kTailP, 300);
        std::vector<std::int32_t> tail_warm = tail_prefix;
        tail_warm.push_back(601);  // 2 full pages + 1-token tail (kTailP = 4)
        WarmOnHolder(tail_holder, tail_warm);

        std::vector<std::int32_t> tail_prompt = tail_warm;
        tail_prompt.push_back(602);  // final recomputed token

        Scheduler reader{make_tail_cfg("reader", /*is_reader=*/true)};
        Send(reader, cache::PeerTick{.now_us = 1, .expire = false});
        start_blocker(reader);

        reader.SubmitRequests(
            {RequestSpec{.request_id = "r-tail", .peer_holder = "holder", .tokens = tail_prompt, .max_new_tokens = 1}});
        plan_and_ack_wb(reader);
        const auto lookups = reader.TakePeerLookups();
        ASSERT_EQ(lookups.size(), 1u);
        HolderServicer servicer{tail_holder};
        const PeerAnswer ans = servicer.Lookup(lookups[0]);
        const std::int32_t expected_tail_end = static_cast<std::int32_t>(tail_prefix.size()) + 1;
        ASSERT_EQ(ans.num_tokens, expected_tail_end);
        Send(reader, cache::PeerLookupAnswered{.lease = ans.lease, .num_tokens = ans.num_tokens});
        const ExecutionPlan p_land = plan_and_ack_wb(reader);
        ASSERT_EQ(p_land.peer_fetches.size(), 1u);
        ASSERT_EQ(p_land.peer_fetches[0].end_tokens, expected_tail_end);
        Send(reader, cache::PeerFetchDone{.request_id = "r-tail", .num_tokens = expected_tail_end});

        // Push kMaxTailsPerPrior + 1 distinct 2-token tails under the same prior page hash
        // to displace r-tail's 1-token tail entry from TailTable.
        // Pass tail_prompt (10 tokens) so PrefixHashesForTokens computes both full pages [0..4) and [4..8).
        const auto full_hashes = reader.PrefixHashesForTokens(tail_prompt);
        ASSERT_EQ(full_hashes.size(), 2u);
        const ContentHash prior{full_hashes.back()};
        CacheCoordinator& coord = SchedulerTestAccess::Coordinator(reader);
        for (int i = 0; i <= TailTable::kMaxTailsPerPrior; ++i) {
            const std::vector<std::int32_t> other_tail{900 + i, 1000 + i};
            coord.Evictor().RecordTail(prior,
                                       TailPublication{.tail_tokens = 2, .hash = HashPrefixPage(other_tail, prior)});
        }

        release_blocker(reader);
        const ExecutionPlan admitted = Plan(reader);
        EXPECT_TRUE(reader.TakePeerLookups().empty());
        ASSERT_EQ(PrefillRows(admitted), (std::vector<std::pair<std::string, std::int32_t>>{
                                             {"r-tail", static_cast<std::int32_t>(tail_prefix.size())}}));
        ASSERT_EQ(admitted.peer_local_choices.size(), 1u);
        EXPECT_EQ(admitted.peer_local_choices[0], (std::pair<std::string, std::string>{"r-tail", "landing_evicted"}));
    }
}

TEST(PeerSchedulerTest, PreparePrefetchAdvancesLandingsAndLookupsWithoutDeviceWork) {
    Scheduler holder{PeerConfigFor("holder")};
    const std::vector<std::int32_t> prefix = MakeAlignedTokens(6, kP);
    WarmOnHolder(holder, prefix);

    Scheduler reader{PeerConfigFor("reader")};
    Send(reader, cache::PeerTick{.now_us = 1, .expire = false});

    std::vector<std::int32_t> prompt = prefix;
    prompt.insert(prompt.end(), {901, 902});

    // Submit r0, dispatch its lookup, and feed back the holder's answer so r0
    // is ready for Host landing when fresh peer requests arrive.
    reader.SubmitRequests(
        {RequestSpec{.request_id = "r0", .peer_holder = "holder", .tokens = prompt, .max_new_tokens = 1}});
    const ExecutionPlan p0 = reader.PreparePrefetch();
    EXPECT_TRUE(p0.Operations().empty());
    EXPECT_TRUE(p0.peer_fetches.empty());
    const auto l0 = reader.TakePeerLookups();
    ASSERT_EQ(l0.size(), 1u);
    EXPECT_EQ(l0[0].request_id, "r0");

    HolderServicer servicer{holder};
    const PeerAnswer ans = servicer.Lookup(l0[0]);
    ASSERT_EQ(ans.num_tokens, static_cast<std::int32_t>(prefix.size()));
    Send(reader, cache::PeerLookupAnswered{.lease = ans.lease, .num_tokens = ans.num_tokens});

    reader.SubmitRequests(
        {RequestSpec{.request_id = "local0", .tokens = prompt, .max_new_tokens = 1},
         RequestSpec{.request_id = "self0", .peer_holder = "reader", .tokens = prompt, .max_new_tokens = 1}});
    for (int i = 1; i <= 3; ++i) {
        std::vector<std::int32_t> p = prefix;
        p.insert(p.end(), {910 + i, 920 + i});
        reader.SubmitRequests({RequestSpec{.request_id = "r" + std::to_string(i),
                                           .peer_holder = "holder",
                                           .tokens = std::move(p),
                                           .max_new_tokens = 1}});
    }

    // Unbounded single-policy PreparePrefetch() lands r0 and dispatches all
    // fresh peer lookups in one pass with zero device or forward operations.
    const ExecutionPlan p1 = reader.PreparePrefetch();
    EXPECT_TRUE(p1.Operations().empty());
    ASSERT_EQ(p1.peer_fetches.size(), 1u);
    EXPECT_EQ(p1.peer_fetches[0].request_id, "r0");
    const auto l1 = reader.TakePeerLookups();
    ASSERT_EQ(l1.size(), 3u);
    EXPECT_EQ(l1[0].request_id, "r1");
    EXPECT_EQ(l1[1].request_id, "r2");
    EXPECT_EQ(l1[2].request_id, "r3");
}

TEST(PeerDiskInterleavingTest, PreparePrefetchPreservesDiskPriorityWithFreeSlotsAndMidSaturationCompletion) {
    Scheduler holder{PeerConfigFor("holder")};
    const std::vector<std::int32_t> full_prefix = MakeAlignedTokens(8, kP);
    WarmOnHolder(holder, full_prefix);

    SchedulerConfig cfg = PeerConfigFor("reader", /*hybrid=*/false);
    cfg.device_allocator.total_pages = 17;
    cfg.cache_groups.front().total_pages = 17;
    cfg.host_allocator.total_pages = 33;
    cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
    cfg.disk_allocator.total_pages = 33;
    cfg.disk_config = DiskConfig{.max_operations = 4,
                                 .max_blocks_per_operation = 32,
                                 .max_host_blocks = 4,
                                 .max_write_host_blocks = 4,
                                 .max_queued_cleanings = 32,
                                 .min_prefetch_tokens = 2 * kP,
                                 .wait_timeout_us = 10'000,
                                 .ready_timeout_us = 50'000};
    // Keep max_resident_requests > 1 so AvailableSlots() > 0 while saturated.
    cfg.max_batch_size = 4;
    cfg.max_resident_requests = 4;
    SetTestSnapshotPool(cfg);
    Scheduler reader{WithNoStoreHold(cfg)};

    Send(reader, cache::StorageTick{.now_us = 1, .allow_forward = true, .allow_storage = true});
    Send(reader, cache::PeerTick{.now_us = 1, .expire = false});
    const std::vector<std::int32_t> short_prefix(full_prefix.begin(), full_prefix.begin() + 3 * kP);
    const std::vector<std::int32_t> other_disk = MakeAlignedTokens(4, kP, 5000);
    SeedAndCleanToDisk(reader, {{"s1", short_prefix}, {"s2", other_disk}});
    ASSERT_TRUE(SchedulerTestAccess::Coordinator(reader).ClearDeviceCache());
    EvictHostTokens(reader, short_prefix);
    EvictHostTokens(reader, other_disk);

    // Case 1: AvailableSlots() > 0 and Disk is idle with free read credits.
    // PreparePrefetch() must start local Disk read for `r-free` instead of
    // firing a remote peer lookup.
    std::vector<std::int32_t> peer_toks = full_prefix;
    peer_toks.insert(peer_toks.end(), {9001, 9002});
    reader.SubmitRequests(
        {RequestSpec{.request_id = "r-free", .peer_holder = "holder", .tokens = peer_toks, .max_new_tokens = 1}});
    const auto free_disk_ops = ExtractDiskOps(reader.PreparePrefetch());
    ASSERT_EQ(free_disk_ops.size(), 1u);
    EXPECT_TRUE(reader.TakePeerLookups().empty());

    // Deliver StorageTick PAST wait_timeout_us (1 + 10'000) BEFORE DiskDone in
    // the SAME Advance() batch — matching production `advance_head` ordering in
    // facade.cc — WITHOUT calling NextExecutionPlan(). Advance() must apply
    // DiskDone before evaluating prefetch expiry, settling the read into
    // storage_hold instead of falsely expiring it.
    ExecutionEvent tick_and_done;
    tick_and_done.With(cache::StorageTick{.now_us = 15'000, .allow_forward = true, .allow_storage = true});
    tick_and_done.With(cache::DiskDone{.op_id = free_disk_ops[0].op_id, .success = true});
    reader.Advance(tick_and_done);
    EXPECT_EQ(reader.GetDiskStats().wait_timeouts, 0u);
    EXPECT_EQ(reader.GetDiskStats().ready_requests, 1u);

    // Next PreparePrefetch() now queries the peer holder with local_tokens >=
    // short_prefix.size() (extending the Disk base rather than fetching from 0).
    Send(reader, cache::PeerTick{.now_us = 15'000, .expire = false});
    EXPECT_TRUE(reader.PreparePrefetch().peer_fetches.empty());
    const auto l_after = reader.TakePeerLookups();
    ASSERT_EQ(l_after.size(), 1u);
    EXPECT_EQ(l_after[0].request_id, "r-free");
    EXPECT_GE(l_after[0].local_tokens, static_cast<std::int32_t>(short_prefix.size()));

    // Case 2: Mid-saturation Disk read completion while AvailableSlots() > 0.
    // Re-evict `short_prefix` from Host (after clearing `r-free`'s hold via
    // StorageTick past ready_timeout_us) and saturate Disk credits with `hog`.
    Send(reader, cache::PeerLookupAnswered{.lease = l_after[0].lease, .num_tokens = 0});
    Send(reader, cache::StorageTick{.now_us = 100'000, .allow_forward = true, .allow_storage = true});
    EvictHostTokens(reader, short_prefix);

    std::vector<std::int32_t> hog = other_disk;
    hog.insert(hog.end(), {7001, 7002});
    reader.SubmitRequests(
        {RequestSpec{.request_id = "hog", .tokens = hog, .max_new_tokens = 1},
         RequestSpec{.request_id = "r-wait", .peer_holder = "holder", .tokens = peer_toks, .max_new_tokens = 1}});
    Send(reader, cache::PeerTick{.now_us = 100'000, .expire = false});
    const auto hog_ops = ExtractDiskOps(reader.PreparePrefetch());
    ASSERT_EQ(hog_ops.size(), 1u);
    // `r-wait` defers peer lookup even with AvailableSlots() > 0 while `hog`'s
    // Disk read occupies all read credits.
    EXPECT_TRUE(reader.TakePeerLookups().empty());

    // `hog`'s Disk read completes and releases its hold mid-saturation; the
    // next PreparePrefetch() claims the freed Disk credits for `r-wait`
    // instead of firing a remote peer lookup.
    Send(reader, cache::DiskDone{.op_id = hog_ops[0].op_id, .success = true});
    Send(reader, cache::StorageDetach{.request_id = "hog"});
    Send(reader, cache::StorageTick{.now_us = 101'000, .allow_forward = true, .allow_storage = true});
    Send(reader, cache::PeerTick{.now_us = 101'000, .expire = false});
    const auto r_wait_ops = ExtractDiskOps(reader.PreparePrefetch());
    ASSERT_EQ(r_wait_ops.size(), 1u);
    EXPECT_TRUE(reader.TakePeerLookups().empty());
}

TEST(PeerDiskInterleavingTest, PeerDiskWaitUsesPeerClockDeadlineAcrossPollingRounds) {
    Scheduler holder{PeerConfigFor("holder")};
    const std::vector<std::int32_t> full_prefix = MakeAlignedTokens(8, kP);
    WarmOnHolder(holder, full_prefix);

    SchedulerConfig cfg = PeerConfigFor("reader", /*hybrid=*/false);
    cfg.device_allocator.total_pages = 17;
    cfg.cache_groups.front().total_pages = 17;
    cfg.host_allocator.total_pages = 33;
    cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
    cfg.disk_allocator.total_pages = 33;
    cfg.disk_config = DiskConfig{.max_operations = 4,
                                 .max_blocks_per_operation = 32,
                                 .max_host_blocks = 4,
                                 .max_write_host_blocks = 4,
                                 .max_queued_cleanings = 32,
                                 .min_prefetch_tokens = 2 * kP,
                                 .wait_timeout_us = 10'000,
                                 .ready_timeout_us = 50};
    cfg.max_batch_size = 1;
    cfg.max_resident_requests = 1;
    SetTestSnapshotPool(cfg);
    Scheduler reader{WithNoStoreHold(cfg)};

    Send(reader, cache::StorageTick{.now_us = 1, .allow_forward = true, .allow_storage = true});
    Send(reader, cache::PeerTick{.now_us = 1, .expire = false});
    const std::vector<std::int32_t> short_prefix(full_prefix.begin(), full_prefix.begin() + 3 * kP);
    const std::vector<std::int32_t> other_disk = MakeAlignedTokens(4, kP, 5000);
    SeedAndCleanToDisk(reader, {{"s1", short_prefix}, {"s2", other_disk}});
    ASSERT_TRUE(SchedulerTestAccess::Coordinator(reader).ClearDeviceCache());
    EvictHostTokens(reader, short_prefix);
    EvictHostTokens(reader, other_disk);

    // Occupy the 1 resident slot and exhaust all 4 Disk read credits with `hog`.
    reader.SubmitRequests(
        {RequestSpec{.request_id = "blk", .tokens = MakeAlignedTokens(2, kP, 8000), .max_new_tokens = 4}});
    ASSERT_EQ(PrefillRows(Plan(reader)).size(), 1u);
    std::vector<std::int32_t> hog = other_disk;
    hog.insert(hog.end(), {7001, 7002});
    std::vector<std::int32_t> peer_toks = full_prefix;
    peer_toks.insert(peer_toks.end(), {9001, 9002});
    reader.SubmitRequests(
        {RequestSpec{.request_id = "hog", .tokens = hog, .max_new_tokens = 1},
         RequestSpec{.request_id = "r-peer", .peer_holder = "holder", .tokens = peer_toks, .max_new_tokens = 1}});

    const auto reads_a = ExtractDiskOps(Plan(reader));
    ASSERT_EQ(reads_a.size(), 1u);
    EXPECT_TRUE(reader.TakePeerLookups().empty());

    // Repeated NextExecutionPlan() and PreparePrefetch() calls (e.g. 500 us
    // async_complete polling rounds) must not prematurely expire the Disk wait
    // before peer_now_us_ reaches the 10 ms deadline.
    for (int round = 1; round <= 10; ++round) {
        Send(reader, cache::PeerTick{.now_us = 1 + round * 500, .expire = false});
        Plan(reader);
        EXPECT_TRUE(reader.TakePeerLookups().empty()) << "NextExecutionPlan expired disk wait early on round " << round;
        const ExecutionPlan pref = reader.PreparePrefetch();
        EXPECT_TRUE(pref.peer_fetches.empty());
        EXPECT_TRUE(reader.TakePeerLookups().empty()) << "PreparePrefetch expired disk wait early on round " << round;
    }

    // Once peer_now_us_ reaches the deadline (1 + 10'000 = 10'001),
    // PreparePrefetch proceeds to query the peer holder cleanly.
    Send(reader, cache::PeerTick{.now_us = 10'001, .expire = false});
    const ExecutionPlan expired = reader.PreparePrefetch();
    EXPECT_TRUE(expired.peer_fetches.empty());
    const auto lookups = reader.TakePeerLookups();
    ASSERT_EQ(lookups.size(), 1u);
    EXPECT_EQ(lookups[0].request_id, "r-peer");
}

}  // namespace
}  // namespace tokenspeed::test
