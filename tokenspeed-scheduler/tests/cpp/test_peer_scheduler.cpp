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

#include "parameterized_test.h"
#include "scheduler_test.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "cache/prefix/prefix_hasher.h"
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

PeerAnswer AnswerLookup(const Scheduler& holder, const PeerLookupRequest& request) {
    return holder.AnswerPeerLookup({.lease = request.lease,
                                    .prefix_hashes = request.prefix_hashes,
                                    .tokens = request.tokens,
                                    .max_tokens = request.max_tokens},
                                   /*pending_new_leases=*/0, /*include_disk=*/true);
}

struct Offer {
    cache::PeerLookup checkpoint;
    PeerAnswer answer;
};

// As in the Rust offer protocol, revalidate only the answered prefix.
Offer MakeOffer(const Scheduler& holder, const PeerLookupRequest& request) {
    auto answer = AnswerLookup(holder, request);
    const auto end = answer.num_tokens;
    return {.checkpoint = {.lease = request.lease,
                           .prefix_hashes = {request.prefix_hashes.begin(), request.prefix_hashes.begin() + end / kP},
                           .tokens = {request.tokens.begin(), request.tokens.begin() + end},
                           .max_tokens = end},
            .answer = std::move(answer)};
}

class PeerPrefillProgressTest : public scheduler_test::Fixture,
                                public scheduler_test::Parameter<PrefillSchedulingPolicyKind> {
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

const auto kPeerPrefillProgressTestCases = scheduler_test::NumberedCases<PeerPrefillProgressTest::ParamType>(
    std::array{PrefillSchedulingPolicyKind::kFifo, PrefillSchedulingPolicyKind::kShortPrefillFirst});

PARAMETERIZED_TEST_CASE(PeerPrefillProgressTest, HostFetchOverlapsResidentWithoutConsumingItsDevicePages,
                        "SerialPolicies") {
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
        INFO(chunk);
        const auto plan = Plan(scheduler);
        const auto alone = Plan(control);
        REQUIRE(FindForwardBatch(plan) != nullptr);
        CHECK(PrefillRows(plan) == PrefillRows(alone));
        CHECK(PrefillRows(plan) == (std::vector<std::pair<std::string, std::int32_t>>{{"A", chunk * 4}}));
        CHECK(scheduler.EmptyLcmBlocks() == control.EmptyLcmBlocks());
        CHECK(scheduler.ActiveLcmBlocks() == control.ActiveLcmBlocks());
        if (chunk == 0) {
            const auto lookups = scheduler.TakePeerLookups();
            REQUIRE(lookups.size() == 1u);
            Send(scheduler, cache::PeerLookupAnswered{.lease = lookups.front().lease, .num_tokens = 12});
        } else if (chunk == 1) {
            REQUIRE(plan.peer_fetches.size() == 1u);
            const auto& fetch = plan.peer_fetches.front();
            landing = fetch.lease;
            CHECK(fetch.request_id == "B");
            REQUIRE_FALSE(fetch.destinations.empty());
            CHECK(std::ranges::all_of(fetch.destinations,
                                      [](const auto& page) { return page.tier == CacheTier::kHost; }));
        } else {
            CHECK(scheduler.GetPeerStats().landing_requests == 1u);
            CHECK(plan.peer_fetches.empty());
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
                CHECK(prefix == 12);
                CHECK_FALSE(CacheOpIds<LoadBackBatch>(plan).empty());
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
    CHECK(completed == (std::vector<std::string>{"A", "B"}));
}

void LandPeerPrefixBesideResident(Scheduler& reader, std::vector<std::int32_t> peer_tokens) {
    reader.SubmitRequests({{.request_id = "resident", .tokens = MakeAlignedTokens(24, kP)},
                           {.request_id = "peer", .peer_holder = "holder", .tokens = std::move(peer_tokens)}});
    Send(reader, pd::BootstrappedEvent{"resident"});
    Send(reader, pd::BootstrappedEvent{"peer"});

    Plan(reader);
    const auto lookups = reader.TakePeerLookups();
    REQUIRE(lookups.size() == 1u);
    Send(reader, forward::ExtendResult{"resident", {}});
    Send(reader, cache::PeerLookupAnswered{.lease = lookups.front().lease, .num_tokens = 12});
    const auto fetching = Plan(reader);
    REQUIRE(fetching.peer_fetches.size() == 1u);
    Send(reader, forward::ExtendResult{"resident", {}});
    Send(reader, cache::PeerFetchDone{.request_id = "peer", .num_tokens = 12, .lease = fetching.peer_fetches[0].lease});
}

PARAMETERIZED_TEST_CASE(PeerPrefillProgressTest, AConfirmedHostSuffixCompletesBesideTheYieldingResident,
                        "SerialPolicies") {
    auto cfg = Config(64);
    cfg.max_scheduled_tokens = 8;
    cfg.prefill_chunk_yield_tokens = 4;
    Scheduler reader{WithNoStoreHold(cfg)};
    LandPeerPrefixBesideResident(reader, MakeAlignedTokens(7, kP, 100));

    const auto carried = Plan(reader);
    const auto* batch = FindForwardBatch(carried);
    REQUIRE(batch != nullptr);
    CHECK(batch->request_ids == (std::vector<std::string>{"peer", "resident"}));
    CHECK(batch->input_lengths == (std::vector<std::int32_t>{2, 6}));
    CHECK(batch->extend_prefix_lens.front() == 12);
    CHECK_FALSE(CacheOpIds<LoadBackBatch>(carried).empty());
}

PARAMETERIZED_TEST_CASE(PeerPrefillProgressTest, AConfirmedHostPrefixYieldsBudgetBeforeAdmissionChecksTheJunction,
                        "SerialPolicies") {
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
    REQUIRE(handoff.remote_decode);
    Send(reader, pd::SucceededEvent{"seed"});

    // The landing at 12 leaves four tokens. Exact admission sees the KV junction at 14.
    LandPeerPrefixBesideResident(reader, std::move(peer_tokens));
    const auto plan = Plan(reader);
    const auto* batch = FindForwardBatch(plan);
    REQUIRE(batch != nullptr);
    CHECK(batch->request_ids == (std::vector<std::string>{"resident"}));
    CHECK(batch->input_lengths == (std::vector<std::int32_t>{4}));
}

// Two replicas of one deployment: a holder that holds a prefix and a reader
// that is asked to continue it; the test relays their messages as the
// runtime would.
class PeerPair {
protected:
    PeerPair(const SchedulerConfig& holder, const SchedulerConfig& reader) : holder_{holder}, reader_{reader} {}

    void RelayLookup() {
        const auto lookups = reader_.TakePeerLookups();
        REQUIRE(lookups.size() == 1u);
        REQUIRE(lookups.front().holder == "holder");
        offer_ = MakeOffer(holder_, lookups.front());
        Send(reader_, cache::PeerLookupAnswered{.lease = offer_.answer.lease, .num_tokens = offer_.answer.num_tokens});
    }

    std::int32_t Fetch(const PeerFetchOperation& fetch, bool read_succeeds) {
        const auto& answer = offer_.answer;
        CHECK(answer.lease == fetch.lease);
        CHECK(answer.num_tokens == fetch.end_tokens);
        for (const PeerPage& destination : fetch.destinations) {
            {
                INFO("slot " << destination.slot);
                CHECK((std::ranges::any_of(answer.pages, [&](const PeerPage& page) {
                    return page.group_id == destination.group_id && page.slot == destination.slot;
                })));
            }
        }
        const bool pinned = holder_.PinPeerOffer(offer_.checkpoint, answer, /*now_us=*/1);
        CHECK(pinned);
        Plan(holder_);
        CHECK(holder_.ClosePeerOffer(answer.lease, /*now_us=*/2));
        const std::int32_t confirmed = read_succeeds && pinned ? fetch.end_tokens : fetch.begin_tokens;
        Send(reader_,
             cache::PeerFetchDone{.request_id = fetch.request_id, .num_tokens = confirmed, .lease = fetch.lease});
        return confirmed;
    }

    Scheduler holder_;
    Scheduler reader_;
    Offer offer_;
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
class PeerSchedulerTest : public scheduler_test::Fixture,
                          public scheduler_test::Parameter<PeerCacheScenario>,
                          protected PeerPair {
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
        CHECK(PrefillRows(plan).size() == 1u);
        Send(holder_, forward::ExtendResult{.request_id = "h", .tokens = {7}});
        Send(holder_, forward::Finish{.request_id = "h"});
        return Plan(holder_);
    }
};

const auto kPeerSchedulerTestCases = scheduler_test::NamedCases<PeerSchedulerTest::ParamType>(
    kPeerCacheScenarios, [](const PeerCacheScenario& param) { return param.name; });

PARAMETERIZED_TEST_CASE(PeerSchedulerTest, RenewedPinRequiresExactCheckpointAndEveryOriginalBlock, "Groups") {
    const auto tokens = MakeAlignedTokens(8, kP);
    HolderComputes(tokens);
    auto longer = tokens;
    longer.push_back(666);
    reader_.SubmitRequests({RequestSpec{.request_id = "read", .peer_holder = "holder", .tokens = longer}});
    Plan(reader_);
    const auto lookups = reader_.TakePeerLookups();
    REQUIRE(lookups.size() == 1u);
    auto [checkpoint, answer] = MakeOffer(holder_, lookups.front());
    REQUIRE_FALSE(answer.pages.empty());
    CHECK(holder_.GetPeerStats().leases == 0u);

    ++answer.pages.back().block_id;
    CHECK_FALSE(holder_.PinPeerOffer(checkpoint, answer, 1));
    --answer.pages.back().block_id;
    --answer.num_tokens;
    CHECK_FALSE(holder_.PinPeerOffer(checkpoint, answer, 2));
    ++answer.num_tokens;
    CHECK(holder_.GetPeerStats().pinned_blocks == 0u);

    REQUIRE(holder_.PinPeerOffer(checkpoint, answer, 3));
    CHECK_FALSE(holder_.PinPeerOffer(checkpoint, answer, 4));
    CHECK(holder_.GetPeerStats().leases == 1u);
    // Neither another plan nor a reader clock tick can retire a read.
    Plan(holder_);
    Send(holder_, cache::PeerTick{.now_us = 2000});
    CHECK(holder_.GetPeerStats().pinned_blocks == answer.pages.size());
    CHECK(holder_.ClosePeerOffer(answer.lease, 2003));
    CHECK(holder_.ClosePeerOffer(answer.lease, 2004));
    CHECK(holder_.GetPeerStats().pinned_blocks == 0u);
}

PARAMETERIZED_TEST_CASE(PeerSchedulerTest, LookupBoundCanExcludeAPublishedTailCheckpoint, "Groups") {
    auto tokens = MakeAlignedTokens(8, kP);
    auto published = tokens;
    published.resize(6 * kP + 1);
    HolderComputes(published);
    reader_.SubmitRequests({RequestSpec{.request_id = "continued", .peer_holder = "holder", .tokens = tokens}});
    Plan(reader_);
    auto lookups = reader_.TakePeerLookups();
    REQUIRE(lookups.size() == 1u);
    auto query = lookups.front();
    const auto wide = AnswerLookup(holder_, query).num_tokens;
    query.max_tokens = 6 * kP;
    query.tokens.resize(query.max_tokens);
    query.prefix_hashes.resize(query.max_tokens / kP);
    const auto bounded = AnswerLookup(holder_, query).num_tokens;
    CHECK(wide == static_cast<int>(published.size()));
    CHECK(bounded < wide);
}

TEST_CASE("VersionedPeerLanding.MatchingRetirementReturnsFrozenPagesToTheHostPool") {
    for (const bool frozen : {false, true}) {
        auto cfg = PeerConfigFor("reader");
        cfg.peer_config->versioned_shards = true;
        Scheduler reader{WithNoStoreHold(cfg)};
        const auto available = reader.HostPoolFreeBlocks();
        reader.SubmitRequests(
            {RequestSpec{.request_id = "r", .peer_holder = "holder", .tokens = MakeAlignedTokens(8, kP)}});
        Plan(reader);
        auto lookups = reader.TakePeerLookups();
        REQUIRE(lookups.size() == 1u);
        const auto lease = lookups.front().lease;
        Send(reader, cache::PeerLookupAnswered{.lease = lease, .num_tokens = 4 * kP});
        REQUIRE(Plan(reader).peer_fetches.size() == 1u);
        auto other = lease;
        ++other.id;
        Send(reader, cache::PeerFetchDone{.request_id = "r", .lease = other});
        CHECK(reader.GetPeerStats().landing_requests == 1u);
        Send(reader, cache::PeerFetchDone{.request_id = "r", .lease = lease, .frozen = frozen});
        CHECK(reader.GetPeerStats().landing_requests == 0u);
        if (frozen) {
            reader.RetirePeerTarget(other);
            CHECK(reader.HostPoolFreeBlocks() < available);
            reader.RetirePeerTarget(lease);
        }
        CHECK(reader.HostPoolFreeBlocks() == available);
    }
}

TEST_CASE("VersionedPeerLanding.TargetRetirementBeforeFetchDoneCompletesLandingWithoutFreezing") {
    auto cfg = PeerConfigFor("reader");
    cfg.peer_config->versioned_shards = true;
    Scheduler reader{WithNoStoreHold(cfg)};
    const auto available = reader.HostPoolFreeBlocks();
    reader.SubmitRequests(
        {RequestSpec{.request_id = "r", .peer_holder = "holder", .tokens = MakeAlignedTokens(8, kP)}});
    Plan(reader);
    const auto lookups = reader.TakePeerLookups();
    REQUIRE(lookups.size() == 1u);
    const auto lease = lookups.front().lease;
    Send(reader, cache::PeerLookupAnswered{.lease = lease, .num_tokens = 4 * kP});
    REQUIRE(Plan(reader).peer_fetches.size() == 1u);
    REQUIRE(reader.GetPeerStats().landing_requests == 1u);

    // Out-of-order retirement before PeerFetchDone must not strand the request
    // or freeze the target when the late frozen fallback arrives.
    Send(reader, cache::PeerTargetRetired{.lease = lease});
    Send(reader, cache::PeerTargetRetired{.lease = lease});
    Send(reader, cache::PeerFetchDone{.request_id = "r", .num_tokens = 0, .lease = lease, .frozen = true});

    const auto stats = reader.GetPeerStats();
    CHECK(stats.landing_requests == 0u);
    CHECK(stats.frozen_targets == 0u);
    CHECK(stats.frozen_blocks == 0u);
    CHECK(stats.frozen_landings == 0u);
    CHECK(reader.HostPoolFreeBlocks() == available);
    CHECK(PrefillRows(Plan(reader)) == (std::vector<std::pair<std::string, std::int32_t>>{{"r", 0}}));
}

// A Decode cancellation and the stop of its PD room can both arrive before
// the independent prefix read reports its outcome.
TEST_CASE("PeerSchedulerCancellation.PdStopDoesNotRetireACancelledHostLanding") {
    // A legacy completion is synchronous; a versioned completion can also freeze its target.
    for (const auto& [versioned, frozen] : {std::pair{false, false}, std::pair{true, false}, std::pair{true, true}}) {
        INFO("versioned=" << versioned << " frozen=" << frozen);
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
        REQUIRE(lookups.size() == 1u);
        const auto lease = lookups.front().lease;
        Send(reader, cache::PeerLookupAnswered{.lease = lease, .num_tokens = 4 * kP});
        REQUIRE(Plan(reader).peer_fetches.size() == 1u);
        const auto landing_available = reader.HostPoolFreeBlocks();
        REQUIRE(landing_available < available);

        Send(reader, pd::FailedEvent{"r"});
        Send(reader, pd::TransferStoppedEvent{"r"});
        CHECK(reader.HostPoolFreeBlocks() == landing_available);
        CHECK_NOTHROW(
            Send(reader, cache::PeerFetchDone{
                             .request_id = "r", .num_tokens = frozen ? 0 : 4 * kP, .lease = lease, .frozen = frozen}));
        if (frozen) {
            CHECK(reader.HostPoolFreeBlocks() == landing_available);
            Send(reader, cache::PeerTargetRetired{.lease = lease});
        }
        CHECK(reader.HostPoolFreeBlocks() == available);
        CHECK(reader.GetHostCacheStats().prefix_hits.peer_hit_tokens == 0u);

        reader.SubmitRequests({RequestSpec{.request_id = "next", .tokens = MakeAlignedTokens(8, kP)}});
        Send(reader, pd::BootstrappedEvent{"next"});
        CHECK(PrefillRows(Plan(reader)) == (std::vector<std::pair<std::string, std::int32_t>>{{"next", 0}}));
    }
}

TEST_CASE("VersionedPeerLanding.FrozenTransfersStopNewReadsUntilEveryTargetRetires") {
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
        REQUIRE(lookups.size() == 2u);
        for (const auto& lookup : lookups) {
            Send(reader, cache::PeerLookupAnswered{.lease = lookup.lease, .num_tokens = 4 * kP});
        }
        REQUIRE(Plan(reader).peer_fetches.size() == 2u);
        for (const auto& lookup : lookups) {
            Send(reader, cache::PeerFetchDone{.request_id = lookup.request_id, .lease = lookup.lease, .frozen = true});
            Send(reader, forward::Abort{.request_id = lookup.request_id});
        }
        Plan(reader);
        const auto held_available = reader.HostPoolFreeBlocks();
        REQUIRE(held_available < available);
        REQUIRE(reader.GetPeerStats().frozen_targets == 2u);
        REQUIRE(reader.GetPeerStats().landing_requests == 0u);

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
            CHECK(reader.TakePeerLookups().empty());
            CHECK(plan.peer_fetches.empty());
            CHECK(PrefillRows(plan) == (std::vector<std::pair<std::string, std::int32_t>>{{"local", 0}}));
            CHECK(reader.GetPeerStats().frozen_targets == remaining);
            Send(reader, forward::Abort{.request_id = "local"});
            // The local forward was dispatched: abort retains its pages until
            // that forward reports completion, independently of peer DMA.
            Send(reader, forward::ExtendResult{.request_id = "local", .tokens = {1}});
            Plan(reader);
            Send(reader, cache::PeerTargetRetired{.lease = lookups[remaining - 1].lease});
        }
        CHECK(reader.GetPeerStats().frozen_targets == 0u);
        CHECK(reader.HostPoolFreeBlocks() == available);

        reader.SubmitRequests({RequestSpec{
            .request_id = "recovered", .peer_holder = "holder-a", .tokens = MakeAlignedTokens(8, kP, 500)}});
        Plan(reader);
        const auto recovered = reader.TakePeerLookups();
        REQUIRE(recovered.size() == 1u);
        Send(reader, cache::PeerLookupAnswered{.lease = recovered.front().lease, .num_tokens = 4 * kP});
        CHECK(Plan(reader).peer_fetches.size() == 1u);
    }
}

TEST_CASE("PeerSchedulerLongContext.PlansAllPagesOfAOneMillionTokenLanding") {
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
        REQUIRE(lookups.size() == 1u);
        REQUIRE(lookups.front().prefix_hashes.size() >= static_cast<std::size_t>(prefix_pages));
        Send(reader, cache::PeerLookupAnswered{.lease = lookups.front().lease, .num_tokens = prefix_tokens});
        const auto plan = Plan(reader);
        REQUIRE(plan.peer_fetches.size() == 1u);
        const auto& fetch = plan.peer_fetches.front();
        CHECK(fetch.end_tokens == prefix_tokens);
        REQUIRE(fetch.destinations.size() == static_cast<std::size_t>(prefix_pages));
        CHECK(fetch.destinations.back().slot == prefix_pages - 1);
    }
}

TEST_CASE("VersionedPeerLanding.AnOfferAlreadyQueuedBeforeFreezeFallsBackWithoutAnotherLanding") {
    auto cfg = PeerConfigFor("reader");
    cfg.peer_config->versioned_shards = true;
    Scheduler reader{WithNoStoreHold(cfg)};
    reader.SubmitRequests(
        {RequestSpec{.request_id = "frozen", .peer_holder = "holder", .tokens = MakeAlignedTokens(8, kP)}});
    Plan(reader);
    const auto first = reader.TakePeerLookups();
    REQUIRE(first.size() == 1u);
    Send(reader, cache::PeerLookupAnswered{.lease = first.front().lease, .num_tokens = 4 * kP});
    REQUIRE(Plan(reader).peer_fetches.size() == 1u);

    // Healthy reads still permit concurrent lookups. The second offer has
    // already passed lookup when the first read loses its retirement fence.
    reader.SubmitRequests(
        {RequestSpec{.request_id = "queued", .peer_holder = "holder", .tokens = MakeAlignedTokens(8, kP, 100)}});
    Plan(reader);
    const auto queued = reader.TakePeerLookups();
    REQUIRE(queued.size() == 1u);
    Send(reader, cache::PeerLookupAnswered{.lease = queued.front().lease, .num_tokens = 4 * kP});
    Send(reader, cache::PeerFetchDone{.request_id = "frozen", .lease = first.front().lease, .frozen = true});
    Send(reader, forward::Abort{.request_id = "frozen"});
    const auto plan = Plan(reader);
    CHECK(plan.peer_fetches.empty());
    CHECK(reader.TakePeerLookups().empty());
    CHECK(PrefillRows(plan) == (std::vector<std::pair<std::string, std::int32_t>>{{"queued", 0}}));
    CHECK(reader.GetPeerStats().frozen_targets == 1u);
    CHECK(reader.GetPeerStats().landing_requests == 0u);
}

TEST_CASE("PeerSchedulerConfigTest.ReadersRejectDeviceLandingEvenWithEnoughDevicePages") {
    auto cfg = PeerConfigFor("reader");
    cfg.peer_config->landing_tier = PeerLandingTier::kDevice;
    cfg.peer_config->max_host_landing_bytes = 0;
    cfg.peer_config->host_ready_timeout_us = 0;
    CHECK_THROWS_AS(cfg.Validate(), std::invalid_argument);
}

PARAMETERIZED_TEST_CASE(PeerSchedulerTest, AReaderLandsTheHoldersPrefixAndComputesTheRest, "Groups") {
    const std::vector<std::int32_t> tokens = MakeAlignedTokens(8, kP);
    HolderComputes(tokens);
    std::vector<std::int32_t> longer = tokens;
    longer.insert(longer.end(), {901, 902, 903, 904});
    reader_.SubmitRequests({RequestSpec{.request_id = "r", .peer_holder = "holder", .tokens = longer}});

    // The first plan asks the holder and holds the prompt back meanwhile.
    CHECK(PrefillRows(Plan(reader_)).empty());
    CHECK(reader_.GetPeerStats().looking_requests == 1u);
    RelayLookup();

    // The landing rides beside the batch, which does not carry the prompt.
    const ExecutionPlan landing_plan = Plan(reader_);
    CHECK(PrefillRows(landing_plan).empty());
    REQUIRE(landing_plan.peer_fetches.size() == 1u);
    const PeerFetchOperation fetch = landing_plan.peer_fetches.front();
    CHECK(fetch.request_id == "r");
    CHECK(fetch.holder == "holder");
    CHECK(fetch.begin_tokens == 0);
    CHECK(fetch.end_tokens == static_cast<std::int32_t>(tokens.size()));
    const auto destinations_of = [&](std::uint32_t group) {
        return std::ranges::count_if(fetch.destinations,
                                     [group](const PeerPage& page) { return page.group_id == group; });
    };
    {
        INFO("every full page");
        CHECK(destinations_of(0) == static_cast<std::ptrdiff_t>(tokens.size() / kP));
    }
    if (GetParam().hybrid) {
        {
            INFO("the window behind the landing's end");
            CHECK(destinations_of(1) == 2);
        }
        {
            INFO("the State group's live slot");
            CHECK(destinations_of(2) == 1);
        }
        CHECK((std::ranges::any_of(fetch.destinations, [](const PeerPage& page) {
            return page.group_id == 2 && page.slot == kPeerStateSlot;
        })));
    }
    CHECK(reader_.GetPeerStats().landing_requests == 1u);
    CHECK(std::ranges::all_of(fetch.destinations, [](const auto& page) { return page.tier == CacheTier::kHost; }));
    {
        INFO("nothing reads a landing's pages");
        CHECK(PrefillRows(Plan(reader_)).empty());
    }

    CHECK(reader_.GetHostCacheStats().prefix_hits.prompt_tokens == 0u);
    CHECK(Fetch(fetch, /*read_succeeds=*/true) == fetch.end_tokens);
    CHECK(reader_.GetHostCacheStats().prefix_hits.peer_hit_tokens == 0u);
    CHECK(PrefillRows(Plan(reader_)) == (std::vector<std::pair<std::string, std::int32_t>>{{"r", fetch.end_tokens}}));
    const auto hits = reader_.GetHostCacheStats().prefix_hits;
    CHECK(hits.prompt_tokens == longer.size());
    CHECK(hits.host_hit_tokens == static_cast<std::uint64_t>(fetch.end_tokens));
    CHECK(hits.device_hit_tokens + hits.peer_hit_tokens == 0u);
    CHECK(reader_.GetPeerStats().landed_tokens == static_cast<std::uint64_t>(fetch.end_tokens));
    CHECK(holder_.GetPeerStats().leases == 0u);
}

PARAMETERIZED_TEST_CASE(PeerSchedulerTest, ALandedPromptEndingInsideAPagePublishesItsEnd, "Groups") {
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
    RelayLookup();
    const ExecutionPlan landing_plan = Plan(reader_);
    REQUIRE(landing_plan.peer_fetches.size() == 1u);
    const PeerFetchOperation fetch = landing_plan.peer_fetches.front();
    CHECK(Fetch(fetch, /*read_succeeds=*/true) == fetch.end_tokens);
    CHECK(PrefillRows(Plan(reader_)) == (std::vector<std::pair<std::string, std::int32_t>>{{"r", fetch.end_tokens}}));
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
    REQUIRE(rows.size() == 1u);
    CHECK(rows.front().second >= static_cast<std::int32_t>(tokens.size()));
    const auto hits = reader_.GetHostCacheStats().prefix_hits;
    CHECK(hits.host_hit_tokens == static_cast<std::uint64_t>(fetch.end_tokens));
    CHECK(hits.prompt_tokens == longer.size() + again.size());
}

PARAMETERIZED_TEST_CASE(PeerSchedulerTest, AShortLandingIsAdmittedAgainFromTheLocalHit, "Groups") {
    const std::vector<std::int32_t> tokens = MakeAlignedTokens(8, kP);
    HolderComputes(tokens);
    std::vector<std::int32_t> longer = tokens;
    longer.insert(longer.end(), {901, 902});
    reader_.SubmitRequests({RequestSpec{.request_id = "r", .peer_holder = "holder", .tokens = longer}});
    Plan(reader_);
    RelayLookup();
    const ExecutionPlan landing_plan = Plan(reader_);
    REQUIRE(landing_plan.peer_fetches.size() == 1u);

    CHECK(Fetch(landing_plan.peer_fetches.front(), /*read_succeeds=*/false) == 0);
    const ExecutionPlan plan = Plan(reader_);
    CHECK(PrefillRows(plan) == (std::vector<std::pair<std::string, std::int32_t>>{{"r", 0}}));
    CHECK(reader_.GetHostCacheStats().prefix_hits.prompt_tokens == longer.size());
    CHECK(reader_.GetHostCacheStats().prefix_hits.peer_hit_tokens == 0u);
    {
        INFO("it asked its holder once");
        CHECK(plan.peer_fetches.empty());
    }
    CHECK(reader_.TakePeerLookups().empty());
    CHECK(reader_.GetPeerStats().failed_landings == 1u);
}

PARAMETERIZED_TEST_CASE(PeerSchedulerTest, AMissOrAnUnansweredLookupIsAdmittedLocally, "Groups") {
    reader_.SubmitRequests(
        {RequestSpec{.request_id = "miss", .peer_holder = "holder", .tokens = MakeAlignedTokens(4, kP)},
         RequestSpec{
             .request_id = "late", .peer_holder = "holder", .tokens = MakeAlignedTokens(4, kP, /*start=*/500)}});
    Send(reader_, cache::PeerTick{.now_us = 0});
    Plan(reader_);
    const std::vector<PeerLookupRequest> lookups = reader_.TakePeerLookups();
    REQUIRE(lookups.size() == 2u);
    {
        INFO("counted from the reader's incarnation");
        CHECK(lookups[0].lease.id == ((std::uint64_t{7} << 32) + 1));
    }
    Send(reader_, cache::PeerLookupAnswered{.lease = lookups[0].lease, .num_tokens = 0});
    CHECK(PrefillRows(Plan(reader_)) == (std::vector<std::pair<std::string, std::int32_t>>{{"miss", 0}}));

    Send(reader_, cache::PeerTick{.now_us = kLookupTimeoutUs});
    CHECK(PrefillRows(Plan(reader_)) == (std::vector<std::pair<std::string, std::int32_t>>{{"late", 0}}));
    // An answer after the wait ended changes nothing.
    Send(reader_, cache::PeerLookupAnswered{.lease = lookups[1].lease, .num_tokens = 4 * kP});
    CHECK(Plan(reader_).peer_fetches.empty());
}

PARAMETERIZED_TEST_CASE(PeerSchedulerTest, NoLookupWithoutAHintOrForTooShortAGain, "Groups") {
    reader_.SubmitRequests(
        {RequestSpec{.request_id = "plain", .tokens = MakeAlignedTokens(4, kP)},
         RequestSpec{.request_id = "self", .peer_holder = "reader", .tokens = MakeAlignedTokens(4, kP, 200)},
         // Less than a page before the replay tail: nothing worth a fetch.
         RequestSpec{.request_id = "short", .peer_holder = "holder", .tokens = {1, 2}}});
    CHECK(PrefillRows(Plan(reader_)).size() == 3u);
    CHECK(reader_.TakePeerLookups().empty());
}

PARAMETERIZED_TEST_CASE(PeerSchedulerTest, AnAbortWhileLandingWaitsForTheFetchToEnd, "Groups") {
    const std::vector<std::int32_t> tokens = MakeAlignedTokens(8, kP);
    HolderComputes(tokens);
    std::vector<std::int32_t> longer = tokens;
    longer.insert(longer.end(), {901, 902});
    reader_.SubmitRequests({RequestSpec{.request_id = "r", .peer_holder = "holder", .tokens = longer}});
    Plan(reader_);
    RelayLookup();
    const ExecutionPlan landing_plan = Plan(reader_);
    REQUIRE(landing_plan.peer_fetches.size() == 1u);
    REQUIRE(reader_.ActiveLcmBlocks() == 0);

    Send(reader_, forward::Abort{.request_id = "r"});
    Plan(reader_);
    CHECK(reader_.GetPeerStats().landing_requests == 1u);
    Fetch(landing_plan.peer_fetches.front(), /*read_succeeds=*/true);
    Plan(reader_);
    CHECK(reader_.ActiveLcmBlocks() == 0);
    CHECK(reader_.GetPeerStats().landing_requests == 0u);
    CHECK(reader_.GetHostCacheStats().prefix_hits.peer_hit_tokens == 0u);
}

PARAMETERIZED_TEST_CASE(PeerSchedulerTest, AHolderPinsLoadedDevicePagesOnlyAfterTheirLoadAcknowledgment, "Groups") {
    const std::vector<std::int32_t> tokens = MakeAlignedTokens(4, kP);
    const ExecutionPlan stored = HolderComputes(tokens);
    const auto stores = CacheOpIds<WriteBackBatch>(stored);
    REQUIRE_FALSE(stores.empty());
    for (const std::uint32_t id : stores) {
        Send(holder_, cache::WriteBackDone{.op_id = id});
    }
    REQUIRE(holder_.ClearL1Cache());

    // An unrelated Device prefix stays readable while this prefix loads.
    const std::vector<std::int32_t> ready_tokens = MakeAlignedTokens(2, kP, 501);
    HolderComputes(ready_tokens);
    std::vector<std::int32_t> longer = tokens;
    longer.insert(longer.end(), {901, 902});
    holder_.SubmitRequests({RequestSpec{.request_id = "load", .tokens = longer}});
    const ExecutionPlan loading = Plan(holder_);
    const auto loads = CacheOpIds<LoadBackBatch>(loading);
    REQUIRE_FALSE(loads.empty());
    REQUIRE(PrefillRows(loading) ==
            (std::vector<std::pair<std::string, std::int32_t>>{{"load", static_cast<std::int32_t>(tokens.size())}}));

    std::vector<std::int32_t> ready_longer = ready_tokens;
    ready_longer.insert(ready_longer.end(), {903, 904});
    reader_.SubmitRequests({RequestSpec{.request_id = "r", .peer_holder = "holder", .tokens = longer},
                            RequestSpec{.request_id = "ready", .peer_holder = "holder", .tokens = ready_longer}});
    Plan(reader_);
    const auto lookups = reader_.TakePeerLookups();
    REQUIRE(lookups.size() == 2u);
    std::vector<Offer> offers;
    for (const PeerLookupRequest& lookup : lookups) {
        auto& offer = offers.emplace_back(MakeOffer(holder_, lookup));
        REQUIRE(offer.answer.num_tokens > 0);
        REQUIRE(std::ranges::any_of(offer.answer.pages,
                                    [](const PeerPage& page) { return page.tier == CacheTier::kDevice; }));
        const bool ready = lookup.tokens.front() == ready_tokens.front();
        {
            INFO("the Device index alone does not establish that H2D has completed");
            CHECK(holder_.PinPeerOffer(offer.checkpoint, offer.answer, 1) == ready);
        }
        if (ready) {
            CHECK(holder_.ClosePeerOffer(offer.answer.lease, 1));
        }
    }
    for (const std::uint32_t id : loads) {
        Send(holder_, cache::LoadBackDone{.op_id = id});
    }
    for (const auto& offer : offers) {
        CHECK(holder_.PinPeerOffer(offer.checkpoint, offer.answer, 2));
        CHECK(holder_.ClosePeerOffer(offer.answer.lease, 3));
    }
}

// A retraction publishes a decoding victim's frontier. When the State group
// defers its decode state, the runtime commits it into the published block
// only while it runs that plan, so no PIN exports the block until the plan's
// commit fence is acknowledged; without deferral the endpoint is readable at
// once.
TEST_CASE("PeerStateCommitTest.ARetractedDecodeEndpointIsPinnedOnlyAfterItsCommit") {
    for (const bool deferred : {false, true}) {
        INFO("deferred=" << deferred);
        auto cfg = PeerConfigFor("holder", /*hybrid=*/true);
        cfg.cache_groups.back().deferred_decode_state = deferred;
        cfg.debug_force_retraction_interval = 1;
        Scheduler holder{std::move(cfg)};
        Scheduler reader{PeerConfigFor("reader", /*hybrid=*/true)};

        holder.SubmitRequests({RequestSpec{.request_id = "seed", .tokens = {11, 12, 13}, .max_new_tokens = 8}});
        REQUIRE(PrefillRows(Plan(holder)).size() == 1u);
        Send(holder, forward::ExtendResult{.request_id = "seed", .tokens = {14}});
        // The first decode consumes 14; the retraction then publishes the
        // state after four tokens.
        REQUIRE(FindForwardBatch(Plan(holder)) != nullptr);
        Send(holder, forward::ExtendResult{.request_id = "seed", .tokens = {15}});
        std::optional<ExecutionPlan> retraction;
        for (int round = 0; round < 3 && holder.RetractedSize() == 0; ++round) {
            retraction = Plan(holder);
        }
        REQUIRE(holder.RetractedSize() == 1u);
        CHECK(retraction->state_commit_fence.has_value() == deferred);

        reader.SubmitRequests(
            {RequestSpec{.request_id = "hit", .peer_holder = "holder", .tokens = {11, 12, 13, 14, 80, 81}}});
        Plan(reader);
        const auto lookups = reader.TakePeerLookups();
        REQUIRE(lookups.size() == 1u);
        const auto [checkpoint, answer] = MakeOffer(holder, lookups.front());
        REQUIRE(answer.num_tokens == 4);
        CHECK(holder.PinPeerOffer(checkpoint, answer, 1) == !deferred);
        if (deferred) {
            Send(holder, cache::StateCommitDone{.op_id = *retraction->state_commit_fence});
            CHECK(holder.PinPeerOffer(checkpoint, answer, 2));
        }
        CHECK(holder.ClosePeerOffer(answer.lease, 3));
    }
}

namespace {

constexpr std::int32_t kCompactionPage = 8;
constexpr std::int32_t kCompactionParents = 29;

SchedulerConfig CompactionPeerConfig(const std::string& name, bool with_peer) {
    SchedulerConfig cfg{};
    cfg.prefix_granularity = kCompactionPage;
    cfg.device_allocator.total_pages = kCompactionParents + 1;
    cfg.host_allocator.total_pages = 33;
    cfg.disable_l2_cache = false;
    cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
    cfg.enable_l3_storage = false;
    cfg.snapshot_allocator.total_pages = 1;
    cfg.max_retracted_requests = 0;
    cfg.max_scheduled_tokens = 64;
    cfg.max_batch_size = 64;
    cfg.max_resident_requests = cfg.max_batch_size;
    cfg.decode_input_tokens = 1;
    cfg.overlap_schedule_depth = 0;
    cfg.disable_prefix_cache = false;
    cfg.role = Role::kFused;
    cfg.cache_groups.push_back(CacheGroupConfig{.group_id = "full_attention",
                                                .block_granularity = kCompactionPage,
                                                .total_pages = (kCompactionParents + 1) * 2,
                                                .cache_blocks_per_lcm_block = 2,
                                                .attn_kind = AttnKind::kFull,
                                                .transfer_policy = CacheTransferPolicy::FullSuffix});
    cfg.cache_groups.push_back(CacheGroupConfig{.group_id = "sliding",
                                                .block_granularity = kCompactionPage,
                                                .total_pages = kCompactionParents + 1,
                                                .attn_kind = AttnKind::kSlidingWindow,
                                                .sliding_window_tokens = 64,
                                                .transfer_policy = CacheTransferPolicy::FullSuffix});
    if (with_peer) {
        cfg.peer_config = PeerConfig{.name = name,
                                     .incarnation = 7,
                                     .max_leases = 16,
                                     .lookup_timeout_us = kLookupTimeoutUs,
                                     .min_fetch_tokens = kCompactionPage,
                                     .landing_tier = PeerLandingTier::kHost,
                                     .max_host_landing_bytes = 64,
                                     .host_ready_timeout_us = 1000,
                                     .versioned_shards = true,
                                     .host_block_bytes = {1, 1},
                                     .host_rank_count = 1};
    }
    return WithHostPackingFromDevice(cfg);
}

void AckWriteBacks(Scheduler& scheduler, const ExecutionPlan& plan) {
    for (const std::uint32_t id : CacheOpIds<WriteBackBatch>(plan)) {
        Send(scheduler, cache::WriteBackDone{.op_id = id});
    }
}

void LandCompactionPlan(Scheduler& scheduler, const ExecutionPlan& plan, std::int32_t& next_token) {
    AckWriteBacks(scheduler, plan);
    const ForwardBatch* batch = FindForwardBatch(plan);
    if (batch == nullptr || batch->request_ids.empty()) {
        return;
    }
    ExecutionEvent results;
    std::vector<std::string> finishes;
    for (std::size_t i = 0; i < batch->request_ids.size(); ++i) {
        const bool mid_chunk = i < batch->NumExtends() &&
                               batch->extend_prefix_lens[i] + batch->input_lengths[i] < batch->prefill_lengths[i];
        results.With(forward::ExtendResult{
            .request_id = batch->request_ids[i],
            .tokens = mid_chunk ? std::vector<std::int32_t>{} : std::vector<std::int32_t>{++next_token}});
        if (!mid_chunk) {
            finishes.push_back(batch->request_ids[i]);
        }
    }
    for (const std::string& id : finishes) {
        results.With(forward::Finish{.request_id = id});
    }
    scheduler.Advance(std::move(results));
}

Offer MakeCompactionOffer(const Scheduler& holder, Scheduler& reader, const std::string& req_id,
                          const std::vector<std::int32_t>& prefix) {
    std::vector<std::int32_t> prompt = prefix;
    prompt.push_back(999'999);
    reader.SubmitRequests(
        {RequestSpec{.request_id = req_id, .peer_holder = "holder", .tokens = std::move(prompt), .max_new_tokens = 1}});
    Plan(reader);
    auto lookups = reader.TakePeerLookups();
    CHECK(lookups.size() == 1u);
    const PeerLookupRequest& lookup = lookups.front();
    auto answer = AnswerLookup(holder, lookup);
    const auto end = answer.num_tokens;
    Offer offer{
        .checkpoint = {.lease = lookup.lease,
                       .prefix_hashes = {lookup.prefix_hashes.begin(),
                                         lookup.prefix_hashes.begin() + end / kCompactionPage},
                       .tokens = {lookup.tokens.begin(), lookup.tokens.begin() + end},
                       .max_tokens = end},
        .answer = std::move(answer),
    };
    Send(reader, forward::Abort{.request_id = req_id});
    Plan(reader);
    return offer;
}

std::vector<std::int32_t> MakeSeqTokens(std::int32_t count, std::int32_t start) {
    std::vector<std::int32_t> tokens(static_cast<std::size_t>(count));
    for (std::int32_t i = 0; i < count; ++i) {
        tokens[static_cast<std::size_t>(i)] = start + i;
    }
    return tokens;
}

}  // namespace

// Lone-request compaction relocates published Device pages by copy; until the
// plan's state_commit_fence is acknowledged, peer PINs referencing any
// relocated destination page are refused while unrelated settled Device pages
// remain pinnable. Covers both a successful retry and a copies-only plan with
// no forward.
TEST_CASE("PeerStateCommitTest.ACompactionRelocatedPageIsPinnedOnlyAfterItsCommitFence") {
    for (const bool copies_only : {false, true}) {
        INFO("copies_only=" << copies_only);
        Scheduler holder{CompactionPeerConfig("holder", /*with_peer=*/true)};
        Scheduler reader{CompactionPeerConfig("reader", /*with_peer=*/true)};
        std::int32_t next_token = 5000;

        // Fragment the pool with eight one-page prompts: eight [cached | hole]
        // history parents and eight cached sliding parents.
        std::vector<RequestSpec> seeds;
        for (std::int32_t k = 0; k < 8; ++k) {
            seeds.push_back(RequestSpec{.request_id = "a" + std::to_string(k),
                                        .tokens = MakeSeqTokens(kCompactionPage, 100 + 50 * k),
                                        .max_new_tokens = 1});
        }
        holder.SubmitRequests(std::move(seeds));
        for (int round = 0; round < 4 && holder.RequestTokenSize("a7") != -1; ++round) {
            LandCompactionPlan(holder, Plan(holder), next_token);
        }
        REQUIRE(holder.RequestTokenSize("a7") == -1);

        // Pin all eight seed prefixes via real peer leases so R's chunk 1 fills
        // the eight history holes and chunk 2 triggers publish-first.
        std::vector<PeerLeaseId> seed_leases;
        for (std::int32_t k = 0; k < 8; ++k) {
            const Offer offer = MakeCompactionOffer(holder, reader, "pin-a" + std::to_string(k),
                                                    MakeSeqTokens(kCompactionPage, 100 + 50 * k));
            REQUIRE(offer.answer.num_tokens == kCompactionPage);
            REQUIRE(holder.PinPeerOffer(offer.checkpoint, offer.answer, 1));
            seed_leases.push_back(offer.answer.lease);
        }

        const std::vector<std::int32_t> prompt = MakeSeqTokens(126, 3000);
        holder.SubmitRequests({RequestSpec{.request_id = "R", .tokens = prompt, .max_new_tokens = 1}});
        LandCompactionPlan(holder, Plan(holder), next_token);
        const ExecutionPlan publishes = Plan(holder);
        REQUIRE(FindForwardBatch(publishes)->request_ids.empty());
        REQUIRE_FALSE(publishes.state_commit_fence.has_value());

        // Release enough seed leases for compaction to relocate R's published
        // history page into a cleared slot. Keeping three seeds pinned (a0, a6,
        // a7) leaves the retry short of sliding parents, yielding a copies-only
        // plan with no forward; keeping only a0 lets the retry run.
        const std::size_t keep_end = copies_only ? 6u : 8u;
        for (std::size_t k = 1; k < keep_end; ++k) {
            REQUIRE(holder.ClosePeerOffer(seed_leases[k], 2));
        }

        const ExecutionPlan compaction = Plan(holder);
        const auto& copies = compaction.pages_to_copy.at("full_attention");
        REQUIRE_FALSE(copies.empty());
        CHECK(holder.GetHostCacheStats().lone_compactions == 1u);
        CHECK(FindForwardBatch(compaction)->request_ids.empty() == copies_only);
        REQUIRE(compaction.state_commit_fence.has_value());
        const std::uint32_t fence_id = *compaction.state_commit_fence;
        AckWriteBacks(holder, compaction);

        if (copies_only) {
            // Abort R so no request and no forward ever runs after the
            // copies-only compaction plan.
            Send(holder, forward::Abort{.request_id = "R"});
            const ExecutionPlan drained = Plan(holder);
            REQUIRE(FindForwardBatch(drained)->request_ids.empty());
            AckWriteBacks(holder, drained);
        }

        const std::vector<std::int32_t> relocated_prefix(prompt.begin(), prompt.begin() + 64);
        const Offer relocated_offer = MakeCompactionOffer(holder, reader, "relocated", relocated_prefix);
        REQUIRE(relocated_offer.answer.num_tokens == 64);
        const bool includes_copy_dest = std::ranges::any_of(relocated_offer.answer.pages, [&](const PeerPage& page) {
            return page.group_id == 0 && page.tier == CacheTier::kDevice &&
                   std::ranges::any_of(copies, [&](const auto& pair) { return pair.second == page.block_id; });
        });
        REQUIRE(includes_copy_dest);
        CHECK_FALSE(holder.PinPeerOffer(relocated_offer.checkpoint, relocated_offer.answer, 3));

        // Unrelated settled Device pages remain pinnable while the fence is open.
        const Offer unrelated_offer =
            MakeCompactionOffer(holder, reader, "unrelated", MakeSeqTokens(kCompactionPage, 100));
        REQUIRE(unrelated_offer.answer.num_tokens == kCompactionPage);
        CHECK(holder.PinPeerOffer(unrelated_offer.checkpoint, unrelated_offer.answer, 3));
        CHECK(holder.ClosePeerOffer(unrelated_offer.answer.lease, 4));

        // Acknowledging the device-ordered commit fence makes the relocated
        // pages pinnable immediately, even with no following forward.
        Send(holder, cache::StateCommitDone{.op_id = fence_id});
        CHECK(holder.PinPeerOffer(relocated_offer.checkpoint, relocated_offer.answer, 5));
        CHECK(holder.ClosePeerOffer(relocated_offer.answer.lease, 6));

        CHECK(holder.ClosePeerOffer(seed_leases[0], 7));
        if (copies_only) {
            CHECK(holder.ClosePeerOffer(seed_leases[6], 7));
            CHECK(holder.ClosePeerOffer(seed_leases[7], 7));
        }
    }
}

// Request-private copies (such as prompt-end copy-in on first decode) never
// put their destination into the prefix index, so they emit no commit fence
// and do not block unrelated Device PINs.
TEST_CASE("PeerStateCommitTest.APrivateTailCopyEmitsNoCommitFenceAndDoesNotBlockDevicePins") {
    Scheduler holder{PeerConfigFor("holder")};
    Scheduler reader{PeerConfigFor("reader")};

    holder.SubmitRequests({RequestSpec{.request_id = "settled", .tokens = {1, 2, 3, 4}, .max_new_tokens = 1}});
    REQUIRE(PrefillRows(Plan(holder)).size() == 1u);
    Send(holder, forward::ExtendResult{.request_id = "settled", .tokens = {5}});
    Send(holder, forward::Finish{.request_id = "settled"});
    const ExecutionPlan finish = Plan(holder);
    AckWriteBacks(holder, finish);

    // Unaligned prompt with max_new_tokens=2: first decode publishes the
    // partial prompt-end block and copies it into a request-private block.
    holder.SubmitRequests({RequestSpec{.request_id = "copy-owner", .tokens = {11, 12, 13}, .max_new_tokens = 2}});
    REQUIRE(PrefillRows(Plan(holder)).size() == 1u);
    Send(holder, forward::ExtendResult{.request_id = "copy-owner", .tokens = {14}});
    const ExecutionPlan first_decode = Plan(holder);
    REQUIRE_FALSE(first_decode.pages_to_copy.at("full_attention").empty());
    CHECK_FALSE(first_decode.state_commit_fence.has_value());

    reader.SubmitRequests({RequestSpec{.request_id = "hit", .peer_holder = "holder", .tokens = {1, 2, 3, 4, 90}}});
    Plan(reader);
    const auto lookups = reader.TakePeerLookups();
    REQUIRE(lookups.size() == 1u);
    const auto [checkpoint, answer] = MakeOffer(holder, lookups.front());
    REQUIRE(answer.num_tokens == 4);
    CHECK(holder.PinPeerOffer(checkpoint, answer, 1));
    CHECK(holder.ClosePeerOffer(answer.lease, 2));
}

// Without peer sharing configured, compaction moves emit no state_commit_fence.
TEST_CASE("PeerStateCommitTest.CompactionWithoutPeerConfigEmitsNoCommitFence") {
    Scheduler holder{CompactionPeerConfig("holder", /*with_peer=*/false)};
    std::int32_t next_token = 5000;

    std::vector<RequestSpec> seeds;
    for (std::int32_t k = 0; k < 8; ++k) {
        seeds.push_back(RequestSpec{.request_id = "a" + std::to_string(k),
                                    .tokens = MakeSeqTokens(kCompactionPage, 100 + 50 * k),
                                    .max_new_tokens = 1});
    }
    holder.SubmitRequests(std::move(seeds));
    for (int round = 0; round < 4 && holder.RequestTokenSize("a7") != -1; ++round) {
        LandCompactionPlan(holder, Plan(holder), next_token);
    }
    CacheCoordinator& coordinator = SchedulerTestAccess::Coordinator(holder);
    const BlockPool& pool = SchedulerTestAccess::Pool(holder);
    std::vector<CacheBlockRef> held;
    for (std::int32_t k = 0; k < 8; ++k) {
        for (const CacheKey& key :
             holder.ExpandPrefixKeys(holder.PrefixHashesForTokens(MakeSeqTokens(kCompactionPage + 1, 100 + 50 * k)))) {
            held.push_back(coordinator.GroupPrefixIndex(static_cast<std::int32_t>(key.group_id)).Find(pool, key));
        }
    }
    const std::vector<std::int32_t> prompt = MakeSeqTokens(126, 3000);
    holder.SubmitRequests({RequestSpec{.request_id = "R", .tokens = prompt, .max_new_tokens = 1}});
    LandCompactionPlan(holder, Plan(holder), next_token);
    REQUIRE(FindForwardBatch(Plan(holder))->request_ids.empty());
    held.erase(held.begin() + 2, held.end());

    const ExecutionPlan compaction = Plan(holder);
    REQUIRE_FALSE(compaction.pages_to_copy.at("full_attention").empty());
    CHECK(holder.GetHostCacheStats().lone_compactions == 1u);
    CHECK_FALSE(compaction.state_commit_fence.has_value());
}

// A local hit that ends inside a page (a tail) ends inside a block, which a
// landing would fill as well as the hit's copy: the landing starts at the
// page boundary below instead.
TEST_CASE("PeerLoadOwnershipTest.HostPrefixLoadUsesTheAllocatedLandingSlot") {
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
    REQUIRE(reader.ClearL1Cache());
    reader.SubmitRequests(
        {RequestSpec{.request_id = "r", .admission_id = 22, .peer_holder = "holder", .tokens = tokens}});
    Plan(reader);
    for (const auto& lookup : reader.TakePeerLookups()) {
        const auto answer = AnswerLookup(holder, lookup);
        Send(reader, cache::PeerLookupAnswered{.lease = answer.lease, .num_tokens = answer.num_tokens});
    }
    const auto plan = Plan(reader);
    REQUIRE(plan.peer_fetches.size() == 1u);
    CHECK(sink->prefix_loads.empty());
    const auto& fetch = plan.peer_fetches.front();
    Send(reader, cache::PeerFetchDone{.request_id = "r", .num_tokens = fetch.end_tokens, .lease = fetch.lease});
    REQUIRE_FALSE(CacheOpIds<LoadBackBatch>(Plan(reader)).empty());
    REQUIRE(sink->prefix_loads.size() == 1u);
    const auto& load = sink->prefix_loads.front();
    CHECK(load.request_id == "r");
    CHECK(load.telemetry.admission_id == 22u);
    CHECK(load.telemetry.request_pool_index == sink->slots.back().slot);
    CHECK(load.telemetry.slot_generation == sink->slots.back().generation);
    CHECK(load.telemetry.slot_generation == 2u);
    CHECK(load.telemetry.op_generation == 0u);
    CHECK_FALSE(load.transfers.empty());
}

TEST_CASE("PeerLandingAlignmentTest.ALocalTailHitKeepsItsExactMatchedBoundary") {
    Scheduler holder{PeerConfigFor("holder")};
    Scheduler reader{PeerConfigFor("reader")};
    const std::vector<std::int32_t> tokens = MakeAlignedTokens(8, kP);
    for (Scheduler* scheduler : {&holder, &reader}) {
        // The holder computes the whole prompt, the reader a page and a tail.
        const auto computed =
            scheduler == &holder ? tokens : std::vector<std::int32_t>(tokens.begin(), tokens.begin() + kP + 1);
        scheduler->SubmitRequests({RequestSpec{.request_id = "warm", .tokens = computed, .max_new_tokens = 1}});
        REQUIRE(PrefillRows(Plan(*scheduler)).size() == 1u);
        Send(*scheduler, forward::ExtendResult{.request_id = "warm", .tokens = {7}});
        Send(*scheduler, forward::Finish{.request_id = "warm"});
        Plan(*scheduler);
    }
    reader.SubmitRequests({RequestSpec{.request_id = "r", .peer_holder = "holder", .tokens = tokens}});
    Plan(reader);
    for (const PeerLookupRequest& lookup : reader.TakePeerLookups()) {
        const PeerAnswer answer = AnswerLookup(holder, lookup);
        REQUIRE(answer.num_tokens > 2 * kP);
        Send(reader, cache::PeerLookupAnswered{.lease = answer.lease, .num_tokens = answer.num_tokens});
    }
    const ExecutionPlan plan = Plan(reader);
    REQUIRE(plan.peer_fetches.size() == 1u);
    CHECK(plan.peer_fetches.front().begin_tokens == kP + 1);
    for (const auto& [group, copies] : plan.pages_to_copy) {
        {
            INFO(group);
            CHECK(copies.empty());
        }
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

class PeerDecodeHolderTest : public scheduler_test::Fixture, protected PeerPair {
protected:
    PeerDecodeHolderTest() : PeerPair(DecodePeerConfigFor("holder"), PeerConfigFor("reader")) {}

    // The holder lands `prompt` from its PD peer with `first` as the peer's
    // first token, decodes `replies` and finishes, publishing the history.
    void HolderDecodes(const std::vector<std::int32_t>& prompt, std::int32_t first,
                       const std::vector<std::int32_t>& replies) {
        holder_.SubmitRequests({RequestSpec{.request_id = "d", .tokens = prompt, .max_new_tokens = 8}});
        Send(holder_, pd::BootstrappedEvent{"d"});
        REQUIRE(Plan(holder_).remote_prefill.has_value());
        Send(holder_, pd::RemotePrefillDoneEvent{"d", first});
        for (const std::int32_t token : replies) {
            REQUIRE(FindForwardBatch(Plan(holder_)) != nullptr);
            Send(holder_, forward::ExtendResult{.request_id = "d", .tokens = {token}});
        }
        Send(holder_, forward::Finish{.request_id = "d"});
        Plan(holder_);
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<PeerDecodeHolderTest>,
                 "PeerDecodeHolderTest.TheNextTurnReadsThePreviousReplyFromTheDecodeReplica") {
    // The peer's first token 801, then 802 and 803 decoded here: 801 and 802
    // were fed back, so the history the replica computed is the prompt and
    // those two.
    const std::vector<std::int32_t> prompt = MakeAlignedTokens(8, kP);
    const auto history = static_cast<std::int32_t>(prompt.size()) + 2;
    HolderDecodes(prompt, /*first=*/801, /*replies=*/{802, 803});
    std::vector<std::int32_t> next_turn = prompt;
    next_turn.insert(next_turn.end(), {801, 802, 803, 901, 902, 903});
    reader_.SubmitRequests({RequestSpec{.request_id = "r", .peer_holder = "holder", .tokens = next_turn}});

    CHECK(PrefillRows(Plan(reader_)).empty());
    RelayLookup();
    const ExecutionPlan landing_plan = Plan(reader_);
    REQUIRE(landing_plan.peer_fetches.size() == 1u);
    const PeerFetchOperation fetch = landing_plan.peer_fetches.front();
    CHECK(fetch.begin_tokens == 0);
    {
        INFO("the prompt and the reply the replica computed");
        CHECK(fetch.end_tokens == history);
    }
    CHECK(Fetch(fetch, /*read_succeeds=*/true) == history);
    CHECK(PrefillRows(Plan(reader_)) == (std::vector<std::pair<std::string, std::int32_t>>{{"r", history}}));
    CHECK(holder_.GetPeerStats().leases == 0u);
}

TEST_CASE_METHOD(scheduler_test::Prepared<PeerDecodeHolderTest>, "PeerDecodeHolderTest.ADecodeReplicaNeverReads") {
    holder_.SubmitRequests({RequestSpec{
        .request_id = "d", .peer_holder = "reader", .tokens = MakeAlignedTokens(8, kP), .max_new_tokens = 4}});
    Send(holder_, pd::BootstrappedEvent{"d"});
    {
        INFO("its PD peer sends the whole prompt");
        CHECK(Plan(holder_).remote_prefill.has_value());
    }
    CHECK(holder_.TakePeerLookups().empty());
}

TEST_CASE("VersionedPeerLanding.CancelledHostReservationIsHeldUntilMatchingRetirement") {
    auto cfg = PeerConfigFor("reader", /*hybrid=*/false);
    cfg.peer_config->versioned_shards = true;
    Scheduler reader{WithNoStoreHold(cfg)};
    const auto free = reader.HostPoolFreeBlocks();
    reader.SubmitRequests(
        {RequestSpec{.request_id = "r", .peer_holder = "holder", .tokens = MakeAlignedTokens(8, kP)}});
    Plan(reader);
    const auto lookups = reader.TakePeerLookups();
    REQUIRE(lookups.size() == 1u);
    const auto lease = lookups.front().lease;
    Send(reader, cache::PeerLookupAnswered{.lease = lease, .num_tokens = 4 * kP});
    REQUIRE(Plan(reader).peer_fetches.size() == 1u);
    Send(reader, forward::Abort{.request_id = "r"});
    Send(reader, cache::PeerFetchDone{.request_id = "r", .lease = lease, .frozen = true});
    auto other = lease;
    ++other.id;
    reader.RetirePeerTarget(other);
    CHECK(reader.HostPoolFreeBlocks() < free);
    CHECK(reader.GetPeerStats().frozen_targets == 1u);
    reader.RetirePeerTarget(lease);
    reader.RetirePeerTarget(lease);
    CHECK(reader.HostPoolFreeBlocks() == free);
    CHECK(reader.GetPeerStats().frozen_targets == 0u);
}

class PeerHostLandingTest : public scheduler_test::Fixture,
                            public scheduler_test::Parameter<PeerCacheScenario>,
                            protected PeerPair {
protected:
    PeerHostLandingTest()
        : PeerPair(PeerPolicyConfig(PeerConfigFor("holder", GetParam().hybrid), GetParam(),
                                    SchedulerConfig::HostWritePolicy::kWriteThrough),
                   PeerPolicyConfig(PeerConfigFor("reader", GetParam().hybrid), GetParam(),
                                    GetParam().reader_write_policy)) {}

    void HolderComputes(const std::vector<std::int32_t>& tokens) {
        holder_.SubmitRequests({RequestSpec{.request_id = "h", .tokens = tokens, .max_new_tokens = 1}});
        CHECK(PrefillRows(Plan(holder_)).size() == 1u);
        Send(holder_, forward::ExtendResult{.request_id = "h", .tokens = {7}});
        Send(holder_, forward::Finish{.request_id = "h"});
        Plan(holder_);
    }

    // The reader asks for `longer`, whose prefix the holder computed, and
    // returns its landing.
    PeerFetchOperation StartLanding(const std::vector<std::int32_t>& longer) {
        reader_.SubmitRequests({RequestSpec{.request_id = "r", .peer_holder = "holder", .tokens = longer}});
        CHECK(PrefillRows(Plan(reader_)).empty());
        RelayLookup();
        const ExecutionPlan plan = Plan(reader_);
        {
            INFO("the prompt waits for its landing before its admission");
            CHECK(PrefillRows(plan).empty());
        }
        CHECK(plan.peer_fetches.size() == 1u);
        return plan.peer_fetches.empty() ? PeerFetchOperation{} : plan.peer_fetches.front();
    }
};

const auto kPeerHostLandingTestCases = scheduler_test::NamedCases<PeerHostLandingTest::ParamType>(
    kPeerCacheScenarios, [](const PeerCacheScenario& param) { return param.name; });

PARAMETERIZED_TEST_CASE(PeerHostLandingTest, ALandingIntoHostIsAdmittedAsAHostHit, "Groups") {
    const std::vector<std::int32_t> tokens = MakeAlignedTokens(8, kP);
    HolderComputes(tokens);
    std::vector<std::int32_t> longer = tokens;
    longer.insert(longer.end(), {901, 902, 903, 904});
    const std::int32_t free_host = reader_.HostPoolFreeBlocks();
    const PeerFetchOperation fetch = StartLanding(longer);
    CHECK(fetch.end_tokens == static_cast<std::int32_t>(tokens.size()));
    CHECK(std::ranges::all_of(fetch.destinations, [](const PeerPage& page) { return page.tier == CacheTier::kHost; }));
    const auto destinations_of = [&](std::uint32_t group) {
        return std::ranges::count_if(fetch.destinations,
                                     [group](const PeerPage& page) { return page.group_id == group; });
    };
    {
        INFO("every full page");
        CHECK(destinations_of(0) == static_cast<std::ptrdiff_t>(tokens.size() / kP));
    }
    if (GetParam().hybrid) {
        {
            INFO("the window behind the landing's end");
            CHECK(destinations_of(1) == 2);
        }
        {
            INFO("the State checkpoint fills the live slot");
            CHECK((std::ranges::any_of(fetch.destinations, [](const PeerPage& page) {
                return page.group_id == 2 && page.slot == kPeerStateSlot;
            })));
        }
    }
    {
        INFO("the destinations are reserved");
        CHECK(reader_.HostPoolFreeBlocks() < free_host);
    }
    CHECK(reader_.GetPeerStats().landing_requests == 1u);
    {
        INFO("a clear waits for the landing");
        CHECK(reader_.StoragePending());
    }
    {
        INFO("still landing");
        CHECK(PrefillRows(Plan(reader_)).empty());
    }

    CHECK(Fetch(fetch, /*read_succeeds=*/true) == fetch.end_tokens);
    {
        INFO("landed: held for the admission");
        CHECK_FALSE(reader_.StorageProgressPending());
        CHECK_FALSE(reader_.CanClearCacheRetainingStorage());
    }
    const ExecutionPlan admitted = Plan(reader_);
    {
        INFO("the landed prefix is a Host hit");
        CHECK(PrefillRows(admitted) == (std::vector<std::pair<std::string, std::int32_t>>{{"r", fetch.end_tokens}}));
    }
    const auto hits = reader_.GetHostCacheStats().prefix_hits;
    CHECK(hits.host_hit_tokens == static_cast<std::uint64_t>(fetch.end_tokens));
    CHECK(hits.peer_hit_tokens == 0u);
    {
        INFO("loaded to the Device");
        CHECK_FALSE(CacheOpIds<LoadBackBatch>(admitted).empty());
    }
    CHECK(reader_.GetPeerStats().landed_tokens == static_cast<std::uint64_t>(fetch.end_tokens));
    CHECK(holder_.GetPeerStats().leases == 0u);
}

PARAMETERIZED_TEST_CASE(PeerHostLandingTest, AFailedLandingReturnsItsHostBlocksAndIsAdmittedLocally, "Groups") {
    const std::vector<std::int32_t> tokens = MakeAlignedTokens(8, kP);
    HolderComputes(tokens);
    std::vector<std::int32_t> longer = tokens;
    longer.insert(longer.end(), {901, 902});
    const std::int32_t free_host = reader_.HostPoolFreeBlocks();
    const PeerFetchOperation fetch = StartLanding(longer);
    CHECK(Fetch(fetch, /*read_succeeds=*/false) == fetch.begin_tokens);
    CHECK(reader_.HostPoolFreeBlocks() == free_host);
    CHECK(PrefillRows(Plan(reader_)) == (std::vector<std::pair<std::string, std::int32_t>>{{"r", 0}}));
    CHECK(reader_.GetPeerStats().failed_landings == 1u);
}

PARAMETERIZED_TEST_CASE(PeerHostLandingTest, AnAbortWhileLandingKeepsTheBlocksUntilTheLandingEnds, "Groups") {
    const std::vector<std::int32_t> tokens = MakeAlignedTokens(8, kP);
    HolderComputes(tokens);
    std::vector<std::int32_t> longer = tokens;
    longer.insert(longer.end(), {901, 902});
    const std::int32_t free_host = reader_.HostPoolFreeBlocks();
    const PeerFetchOperation fetch = StartLanding(longer);
    Send(reader_, forward::Abort{.request_id = "r"});
    Plan(reader_);
    {
        INFO("the reads may still write its blocks");
        CHECK(reader_.HostPoolFreeBlocks() < free_host);
    }
    CHECK(reader_.StoragePending());
    Fetch(fetch, /*read_succeeds=*/true);
    Plan(reader_);
    CHECK_FALSE(reader_.StoragePending());
    CHECK(reader_.GetPeerStats().landing_requests == 0u);
}

PARAMETERIZED_TEST_CASE(PeerHostLandingTest, ALandedPrefixNotAdmittedInTimeIsNoLongerHeld, "Groups") {
    const std::vector<std::int32_t> tokens = MakeAlignedTokens(8, kP);
    HolderComputes(tokens);
    std::vector<std::int32_t> longer = tokens;
    longer.insert(longer.end(), {901, 902});
    const PeerFetchOperation fetch = StartLanding(longer);
    Fetch(fetch, /*read_succeeds=*/true);
    // The Ready hold keeps the peer clock: past it, the entries stay in Host
    // as any other, and the admission still finds them.
    Send(reader_, cache::PeerTick{.now_us = 5000});
    CHECK(PrefillRows(Plan(reader_)) == (std::vector<std::pair<std::string, std::int32_t>>{{"r", fetch.end_tokens}}));
}

// Keep actual write-back tickets outstanding until the selected completion order.
class AsyncHostReservationTest : public scheduler_test::Fixture {
protected:
    Scheduler reader{PeerConfigFor("reader")};
    const std::vector<std::int32_t> prefix = MakeAlignedTokens(4, kP);

    void SetUp() override { REQUIRE(reader.EnableAsyncHostPeer()); }

    PeerLookupRequest Lookup() {
        auto prompt = prefix;
        prompt.insert(prompt.end(), {901, 902});
        reader.SubmitRequests({RequestSpec{.request_id = "peer", .peer_holder = "holder", .tokens = prompt}});
        Plan(reader);
        auto attempts = reader.TakePeerLookups();
        CHECK(attempts.size() == 1u);
        return attempts.at(0);
    }

    ExecutionPlan StartStore(const std::vector<std::int32_t>& tokens) {
        reader.SubmitRequests({RequestSpec{.request_id = "local", .tokens = tokens, .max_new_tokens = 1}});
        CHECK(PrefillRows(Plan(reader)).size() == 1u);
        Send(reader, forward::ExtendResult{.request_id = "local", .tokens = {7}});
        Send(reader, forward::Finish{.request_id = "local"});
        return Plan(reader);
    }

    void CheckIndependentPages(const ExecutionPlan& store, const PeerFetchOperation& fetch) {
        REQUIRE_FALSE(CacheOpIds<WriteBackBatch>(store).empty());
        REQUIRE_FALSE(fetch.destinations.empty());
        for (const auto& operation : store.Operations()) {
            const auto* cache = std::get_if<CacheOperation>(&operation);
            const auto* batch = cache ? std::get_if<WriteBackBatch>(cache) : nullptr;
            if (!batch) continue;
            for (const auto& pages : batch->dst_pages) {
                for (const auto& destination : fetch.destinations) {
                    CHECK(std::ranges::count(pages, destination.block_id) == 0);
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
        REQUIRE(fetch.has_value());
        auto store = StartStore(prefix);
        CheckIndependentPages(store, *fetch);
        const auto free_before = reader.HostPoolFreeBlocks();
        if (!peer_first) FinishStore(store);
        Send(reader, cache::PeerFetchDone{.request_id = "peer", .num_tokens = fetch->end_tokens});
        if (peer_first) FinishStore(store);
        CHECK(reader.HostPoolFreeBlocks() - free_before == static_cast<int>(fetch->destinations.size()));
        CHECK(PrefillRows(Plan(reader)) ==
              (std::vector<std::pair<std::string, std::int32_t>>{{"peer", fetch->end_tokens}}));
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<AsyncHostReservationTest>,
                 "AsyncHostReservationTest.UnrelatedStoreAndPeerReserveUseDifferentPagesBeforeStoreAck") {
    auto store = StartStore(MakeAlignedTokens(4, kP, 1001));
    auto lookup = Lookup();
    bool retry = false;
    auto fetch = reader.ReservePeerHost(lookup.lease, prefix.size(), retry);
    REQUIRE(fetch.has_value());
    CheckIndependentPages(store, *fetch);
    Send(reader, cache::PeerFetchDone{.request_id = "peer", .num_tokens = fetch->end_tokens});
    CHECK(PrefillRows(Plan(reader)) ==
          (std::vector<std::pair<std::string, std::int32_t>>{{"peer", fetch->end_tokens}}));
    FinishStore(store);
}

TEST_CASE_METHOD(scheduler_test::Prepared<AsyncHostReservationTest>,
                 "AsyncHostReservationTest.SameKeyStorePublishesFirst") {
    SameKey(false);
}
TEST_CASE_METHOD(scheduler_test::Prepared<AsyncHostReservationTest>,
                 "AsyncHostReservationTest.SameKeyPeerPublishesFirst") {
    SameKey(true);
}

TEST_CASE("PeerHostLandingGdsTest.OversizedExactBoundaryDoesNotConsumeOrEvictPages") {
    auto cfg = PeerConfigFor("reader", /*hybrid=*/true);
    cfg.prefix_cache_evict_policy = "gds";
    cfg.prefix_cache_gds_prefill_cost = std::array{1.0, 0.5};
    cfg.peer_config->max_host_landing_bytes = 2;
    Scheduler reader{WithNoStoreHold(cfg)};
    REQUIRE(reader.EnableAsyncHostPeer());
    const auto large = MakeAlignedTokens(5, kP);
    reader.SubmitRequests({RequestSpec{.request_id = "large", .peer_holder = "holder", .tokens = large}});
    Plan(reader);
    const auto lookup = reader.TakePeerLookups().at(0);
    const auto free_before = reader.HostPoolFreeBlocks();
    const auto before = reader.GetHostCacheStats().gds_evictions;
    bool retry = true;
    CHECK_FALSE(reader.ReservePeerHost(lookup.lease, 4 * kP, retry));
    CHECK_FALSE(retry);
    CHECK(reader.HostPoolFreeBlocks() == free_before);
    const auto after = reader.GetHostCacheStats().gds_evictions;
    CHECK(after.committed_plans == before.committed_plans);
    CHECK(after.watermark == before.watermark);
    CHECK(after.host_watermark == before.host_watermark);
}

TEST_CASE("PeerHostLandingGdsTest.HybridShardsChargeTheOwningRanksInBytes") {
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
        REQUIRE(reader.EnableAsyncHostPeer());
        reader.SubmitRequests(
            {RequestSpec{.request_id = "peer", .peer_holder = "holder", .tokens = MakeAlignedTokens(6, kP)}});
        Plan(reader);
        const auto lookup = reader.TakePeerLookups().at(0);
        bool retry = false;
        const auto fetch = reader.ReservePeerHost(lookup.lease, 5 * kP, retry);
        CHECK(fetch.has_value() == (limit == needed));
        CHECK_FALSE(retry);
        if (fetch) {
            CHECK(fetch->destinations.size() == 8u);
        }
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<AsyncHostReservationTest>,
                 "AsyncHostReservationTest.HostCreditRetriesPastLookupTimeoutUntilDmaRetires") {
    const auto large = MakeAlignedTokens(23, kP, 2000);
    reader.SubmitRequests({RequestSpec{.request_id = "busy", .peer_holder = "holder", .tokens = large}});
    Plan(reader);
    const auto busy = reader.TakePeerLookups().at(0);
    bool retry = false;
    auto first = reader.ReservePeerHost(busy.lease, 22 * kP, retry);
    REQUIRE(first);
    auto lookup = Lookup();
    Send(reader, cache::PeerLookupAnswered{.lease = lookup.lease, .num_tokens = static_cast<int>(prefix.size())});
    CHECK_FALSE(reader.ReservePeerHost(lookup.lease, prefix.size(), retry));
    CHECK(retry);
    Send(reader, forward::Abort{.request_id = "busy"});
    Send(reader, cache::PeerTick{.now_us = 100'000});
    CHECK_FALSE(reader.ReservePeerHost(lookup.lease, prefix.size(), retry));
    CHECK(retry);
    Send(reader, cache::PeerFetchDone{.request_id = "busy", .num_tokens = first->end_tokens});
    CHECK(reader.GetPeerStats().unused_host_landings == 1u);
    CHECK(reader.GetPeerStats().failed_landings == 0u);
    CHECK(reader.GetPeerStats().landed_tokens == 0u);
    auto next = reader.ReservePeerHost(lookup.lease, prefix.size(), retry);
    REQUIRE(next);
    CHECK_FALSE(retry);
    Send(reader, cache::PeerFetchDone{.request_id = "peer", .num_tokens = next->end_tokens});
    CHECK(PrefillRows(Plan(reader)) == (std::vector<std::pair<std::string, std::int32_t>>{{"peer", next->end_tokens}}));
}

TEST_CASE_METHOD(scheduler_test::Prepared<AsyncHostReservationTest>,
                 "AsyncHostReservationTest.BypassedLocalAdmissionRetainsGrantAndCommittedAdmissionRevokesIt") {
    auto lookup = Lookup();
    Send(reader, cache::PeerLookupAnswered{.lease = lookup.lease, .num_tokens = static_cast<int>(prefix.size())});
    reader.NextExecutionPlan({.allow_prefill = false, .apply_prefill_watermark = false});
    Send(reader, cache::PeerTick{.now_us = 100'000});
    CHECK(reader.GetPeerStats().looking_requests == 1u);
    const auto local = Plan(reader);
    CHECK(PrefillRows(local) == (std::vector<std::pair<std::string, std::int32_t>>{{"peer", 0}}));
    REQUIRE(local.peer_local_choices.size() == 1u);
    CHECK(local.peer_local_choices.front().second == "local_sufficient");
    bool retry = true;
    CHECK_FALSE(reader.ReservePeerHost(lookup.lease, prefix.size(), retry));
    CHECK_FALSE(retry);
}

TEST_CASE("PeerSchedulerConfigTest.HostLandingsNeedAHostPoolAndCredits") {
    CHECK_NOTHROW(PeerConfigFor("ok", /*hybrid=*/false).Validate());
    SchedulerConfig no_credits = PeerConfigFor("c", false);
    no_credits.peer_config->max_host_landing_bytes = 0;
    CHECK_THROWS_AS(no_credits.Validate(), std::invalid_argument);
    SchedulerConfig device_with_credits = PeerConfigFor("d");
    device_with_credits.peer_config->landing_tier = PeerLandingTier::kDevice;
    device_with_credits.peer_config->max_host_landing_bytes = 4;
    {
        INFO("Device landings use no Host credits");
        CHECK_THROWS_AS(device_with_credits.Validate(), std::invalid_argument);
    }
    SchedulerConfig missing_size = PeerConfigFor("t", false);
    missing_size.peer_config->host_block_bytes.clear();
    CHECK_THROWS_AS(missing_size.Validate(), std::invalid_argument);
}

TEST_CASE("PeerSchedulerConfigTest.PeerSharingNeedsPrefixCachingAndNoReplayableGroup") {
    CHECK_NOTHROW(DecodePeerConfigFor("d").Validate());
    SchedulerConfig uncached = PeerConfigFor("u");
    uncached.disable_prefix_cache = true;
    CHECK_THROWS_AS(uncached.Validate(), std::invalid_argument);
    SchedulerConfig replayable = PeerConfigFor("r");
    replayable.cache_groups.front().replayable = true;
    CHECK_THROWS_AS(replayable.Validate(), std::invalid_argument);
    CHECK_NOTHROW(PeerConfigFor("ok").Validate());
}

TEST_CASE("PeerLifecycleAccountingTest.PeerLookingAndPeerLandingCountInSizesAndCanAbort") {
    Scheduler holder{PeerConfigFor("holder")};
    Scheduler reader{PeerConfigFor("reader")};
    const std::vector<std::int32_t> prefix = MakeAlignedTokens(6, kP);
    holder.SubmitRequests({RequestSpec{.request_id = "seed", .tokens = prefix, .max_new_tokens = 1}});
    REQUIRE(PrefillRows(Plan(holder)).size() == 1u);
    Send(holder, forward::ExtendResult{.request_id = "seed", .tokens = {7}});
    Send(holder, forward::Finish{.request_id = "seed"});
    Plan(holder);

    std::vector<std::int32_t> prompt = prefix;
    prompt.insert(prompt.end(), {901, 902, 903, 904});
    reader.SubmitRequests({RequestSpec{.request_id = "r1", .peer_holder = "holder", .tokens = prompt},
                           RequestSpec{.request_id = "r2", .peer_holder = "holder", .tokens = prompt}});
    CHECK(PrefillRows(Plan(reader)).empty());
    CHECK(reader.WaitingSize() == 2u);
    CHECK(reader.PendingPrefillTokens() == 2 * static_cast<std::int64_t>(prompt.size()));
    CHECK(reader.CanAbortBeforeAdmission("r2"));
    Send(reader, forward::Abort{.request_id = "r2"});
    CHECK(reader.WaitingSize() == 1u);

    for (const PeerLookupRequest& lookup : reader.TakePeerLookups()) {
        if (lookup.request_id == "r1") {
            const PeerAnswer ans = AnswerLookup(holder, lookup);
            Send(reader, cache::PeerLookupAnswered{.lease = ans.lease, .num_tokens = ans.num_tokens});
        }
    }
    const ExecutionPlan landing = Plan(reader);
    REQUIRE(landing.peer_fetches.size() == 1u);
    CHECK(reader.WaitingSize() == 1u);
    CHECK(reader.PrefillSize() == 0u);
    CHECK(reader.CanAbortBeforeAdmission("r1"));
    CHECK(reader.PendingPrefillTokens() == static_cast<std::int64_t>(prompt.size()));
}

TEST_CASE("PeerEndpointNormalizationTest.Dp0AliasesNormalizeForSelfAndCrossRankHints") {
    CHECK(CanonicalPeerEndpoint("10.0.0.1:7100/0") == "10.0.0.1:7100");
    CHECK(CanonicalPeerEndpoint("10.0.0.1:7100/00") == "10.0.0.1:7100");
    CHECK(CanonicalPeerEndpoint("10.0.0.1:7100/+0") == "10.0.0.1:7100");
    CHECK(CanonicalPeerEndpoint("[::1]:7100/00") == "[::1]:7100");
    CHECK(CanonicalPeerEndpoint("10.0.0.1:7100/1") == "10.0.0.1:7100/1");

    Scheduler holder{PeerConfigFor("10.0.0.1:8680")};
    Scheduler reader{PeerConfigFor("10.0.0.1:8680/1")};
    const std::vector<std::int32_t> prefix = MakeAlignedTokens(6, kP);
    holder.SubmitRequests({RequestSpec{.request_id = "seed", .tokens = prefix, .max_new_tokens = 1}});
    REQUIRE(PrefillRows(Plan(holder)).size() == 1u);
    Send(holder, forward::ExtendResult{.request_id = "seed", .tokens = {7}});
    Send(holder, forward::Finish{.request_id = "seed"});
    Plan(holder);

    std::vector<std::int32_t> prompt = prefix;
    prompt.insert(prompt.end(), {801, 802});
    holder.SubmitRequests({RequestSpec{.request_id = "self0", .peer_holder = "10.0.0.1:8680/0", .tokens = prompt}});
    CHECK(PrefillRows(Plan(holder)).size() == 1u);
    CHECK(holder.TakePeerLookups().empty());

    reader.SubmitRequests({RequestSpec{.request_id = "cross0", .peer_holder = "10.0.0.1:8680/00", .tokens = prompt}});
    CHECK(PrefillRows(Plan(reader)).empty());
    const auto lookups = reader.TakePeerLookups();
    REQUIRE(lookups.size() == 1u);
    CHECK(lookups[0].holder == "10.0.0.1:8680");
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
        REQUIRE(PrefillRows(p1).size() == 1u);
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
    REQUIRE(host_pool != nullptr);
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
            {
                INFO("seed " << id << " did not reach Disk");
                REQUIRE(coord.Disk().ContainsDiskCachedBlock(key));
            }
        }
    }
}

void EvictHostTokens(Scheduler& reader, const std::vector<std::int32_t>& toks) {
    CacheCoordinator& coord = SchedulerTestAccess::Coordinator(reader);
    std::vector<std::span<const std::int32_t>> pages;
    for (std::size_t off = 0; off < toks.size(); off += kP) pages.emplace_back(toks.data() + off, kP);
    for (const CacheKey& key : coord.Store().KeysForGroup(ComputePrefixHashes(pages, ""), 0)) {
        if (const auto loc = coord.Store().LocationOf(*coord.Store().HostPool(), 0, key)) {
            REQUIRE(coord.Evictor().EvictHostCachedBlock(0, *loc, &CacheEvictor::HostEvictionStats::lru));
        }
    }
}
}  // namespace

TEST_CASE("PeerDiskInterleavingTest.DiskCreditsAndLookingReadyHoldCoordinateCleanlyWithPeerLanding") {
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
    REQUIRE(SchedulerTestAccess::Coordinator(reader).ClearDeviceCache());
    EvictHostTokens(reader, short_prefix);
    EvictHostTokens(reader, other_disk);

    // Occupy the 1 resident slot and exhaust all 4 Disk read credits with `disk-hog`.
    reader.SubmitRequests(
        {RequestSpec{.request_id = "blk", .tokens = MakeAlignedTokens(2, kP, 8000), .max_new_tokens = 4}});
    REQUIRE(PrefillRows(Plan(reader)).size() == 1u);
    std::vector<std::int32_t> hog = other_disk;
    hog.insert(hog.end(), {7001, 7002});
    std::vector<std::int32_t> peer_toks = full_prefix;
    peer_toks.insert(peer_toks.end(), {9001, 9002});
    reader.SubmitRequests(
        {RequestSpec{.request_id = "hog", .tokens = hog, .max_new_tokens = 1},
         RequestSpec{.request_id = "r-peer", .peer_holder = "holder", .tokens = peer_toks, .max_new_tokens = 1}});

    const auto reads_a = ExtractDiskOps(Plan(reader));
    REQUIRE(reads_a.size() == 1u);
    {
        INFO("preparePeer waits while Disk is credit-exhausted");
        CHECK(reader.TakePeerLookups().empty());
    }

    // Free credits -> r-peer prefetches [0, 4) from Disk, carries Ready hold into PeerLooking.
    Send(reader, cache::DiskDone{.op_id = reads_a[0].op_id, .success = true});
    Send(reader, forward::Abort{.request_id = "hog"});
    const auto reads_b = ExtractDiskOps(Plan(reader));
    REQUIRE(reads_b.size() == 1u);
    Send(reader, cache::DiskDone{.op_id = reads_b[0].op_id, .success = true});
    Plan(reader);
    CHECK(reader.GetDiskStats().ready_requests == 1u);
    CHECK(reader.GetDiskStats().held_host_blocks == 2u);
    const auto lookups = reader.TakePeerLookups();
    REQUIRE(lookups.size() == 1u);

    // Holder answers 16 tokens -> startPeerHostLanding keeps the Disk Ready hold
    // alive while landing [4, 16) so [0, 4) cannot be evicted under Host pressure.
    const PeerAnswer ans = AnswerLookup(holder, lookups[0]);
    Send(reader, cache::PeerLookupAnswered{.lease = ans.lease, .num_tokens = ans.num_tokens});
    for (int i = 0; i < 4; ++i) Send(reader, forward::ExtendResult{.request_id = "blk", .tokens = {7}});
    Send(reader, forward::Finish{.request_id = "blk"});

    const ExecutionPlan p_land = Plan(reader);
    CHECK(ExtractDiskOps(p_land).empty());
    REQUIRE(p_land.peer_fetches.size() == 1u);
    CHECK(p_land.peer_fetches[0].begin_tokens == 4);
    CHECK(p_land.peer_fetches[0].end_tokens == 16);
    CHECK(reader.GetDiskStats().held_host_blocks == 2u);
    CHECK(reader.GetDiskStats().ready_requests == 1u);

    // Expiring the Disk Ready hold via StorageTick releases only the Disk hold
    // and leaves the in-flight peer Host landing untouched.
    Send(reader, cache::StorageTick{.now_us = 100, .allow_forward = true, .allow_storage = true});
    CHECK(reader.GetDiskStats().held_host_blocks == 0u);
    CHECK(reader.GetDiskStats().ready_expirations == 1u);
    CHECK(reader.GetDiskStats().wait_timeouts == 0u);
    CHECK(reader.GetPeerStats().landing_requests == 1u);

    // PeerFetchDone Ready hold allows CanPrepareStorageClear() -> ClearCache().
    Send(reader, cache::PeerFetchDone{.request_id = "r-peer", .num_tokens = 16});
    REQUIRE(reader.StoragePending());
    CHECK(reader.CanPrepareStorageClear());
    reader.CancelStorageForClear();
    CHECK(reader.ClearCache());
}

TEST_CASE("PeerDiskInterleavingTest.DiskReadyHoldSurvivesFailedPeerHostLandingAsFallback") {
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
    REQUIRE(SchedulerTestAccess::Coordinator(reader).ClearDeviceCache());
    EvictHostTokens(reader, short_prefix);

    reader.SubmitRequests(
        {RequestSpec{.request_id = "blk", .tokens = MakeAlignedTokens(2, kP, 8000), .max_new_tokens = 1}});
    REQUIRE(PrefillRows(Plan(reader)).size() == 1u);

    std::vector<std::int32_t> peer_toks = full_prefix;
    peer_toks.insert(peer_toks.end(), {9001, 9002});
    reader.SubmitRequests(
        {RequestSpec{.request_id = "r-fb", .peer_holder = "holder", .tokens = peer_toks, .max_new_tokens = 1}});
    const auto reads = ExtractDiskOps(Plan(reader));
    REQUIRE(reads.size() == 1u);
    Send(reader, cache::DiskDone{.op_id = reads[0].op_id, .success = true});
    Plan(reader);
    CHECK(reader.GetDiskStats().held_host_blocks == 2u);
    const auto lookups = reader.TakePeerLookups();
    REQUIRE(lookups.size() == 1u);

    const PeerAnswer ans = AnswerLookup(holder, lookups[0]);
    Send(reader, cache::PeerLookupAnswered{.lease = ans.lease, .num_tokens = ans.num_tokens});
    const ExecutionPlan p_land = Plan(reader);
    REQUIRE(p_land.peer_fetches.size() == 1u);
    CHECK(p_land.peer_fetches[0].begin_tokens == 4);
    CHECK(reader.GetDiskStats().held_host_blocks == 2u);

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
            REQUIRE(loc.has_value());
            CHECK_FALSE(coord.Evictor().EvictHostCachedBlock(0, *loc, &CacheEvictor::HostEvictionStats::lru));
        }
    }

    // Peer Host landing fails -> Disk Ready hold stays intact as fallback.
    Send(reader, cache::PeerFetchDone{.request_id = "r-fb", .num_tokens = 0});
    CHECK(reader.GetDiskStats().held_host_blocks == 2u);
    CHECK(reader.GetDiskStats().ready_requests == 1u);

    // Release blocker and admit r-fb: it reuses the Disk-prefetched [0, 4) Host hit.
    while (SchedulerTestAccess::ResultsInFlight(reader, "blk") > 0) {
        Send(reader, forward::ExtendResult{.request_id = "blk", .tokens = {7}});
    }
    Send(reader, forward::Finish{.request_id = "blk"});
    const ExecutionPlan admitted = Plan(reader);
    const auto rows = PrefillRows(admitted);
    REQUIRE(rows.size() == 1u);
    CHECK(rows[0].first == "r-fb");
    CHECK(rows[0].second == 4);
    CHECK(reader.GetDiskStats().held_host_blocks == 0u);
}

TEST_CASE("PeerDiskInterleavingTest.DiskReadyHoldSurvivesASuccessfulPeerHostLandingUntilAdmission") {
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
    REQUIRE(SchedulerTestAccess::Coordinator(reader).ClearDeviceCache());
    EvictHostTokens(reader, short_prefix);

    reader.SubmitRequests(
        {RequestSpec{.request_id = "blk", .tokens = MakeAlignedTokens(2, kP, 8000), .max_new_tokens = 1}});
    REQUIRE(PrefillRows(Plan(reader)).size() == 1u);

    std::vector<std::int32_t> peer_toks = full_prefix;
    peer_toks.insert(peer_toks.end(), {9001, 9002});
    reader.SubmitRequests(
        {RequestSpec{.request_id = "r-ok", .peer_holder = "holder", .tokens = peer_toks, .max_new_tokens = 1}});
    const auto reads = ExtractDiskOps(Plan(reader));
    REQUIRE(reads.size() == 1u);
    Send(reader, cache::DiskDone{.op_id = reads[0].op_id, .success = true});
    Plan(reader);
    CHECK(reader.GetDiskStats().held_host_blocks == 2u);
    const auto lookups = reader.TakePeerLookups();
    REQUIRE(lookups.size() == 1u);

    const PeerAnswer ans = AnswerLookup(holder, lookups[0]);
    Send(reader, cache::PeerLookupAnswered{.lease = ans.lease, .num_tokens = ans.num_tokens});
    const ExecutionPlan p_land = Plan(reader);
    REQUIRE(p_land.peer_fetches.size() == 1u);
    CHECK(p_land.peer_fetches[0].begin_tokens == 4);
    CHECK(reader.GetDiskStats().held_host_blocks == 2u);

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
            REQUIRE(loc.has_value());
            CHECK_FALSE(coord.Evictor().EvictHostCachedBlock(0, *loc, &CacheEvictor::HostEvictionStats::lru));
        }
    }

    // The landing succeeds: its hold takes the request's hold slot, and the Disk
    // hold under the prefix it extends stays until admission.
    Send(reader, cache::PeerFetchDone{.request_id = "r-ok", .num_tokens = p_land.peer_fetches[0].end_tokens});
    CHECK(reader.GetDiskStats().held_host_blocks == 2u);
    CHECK(reader.GetDiskStats().ready_requests == 1u);
    {
        CacheCoordinator& coord = SchedulerTestAccess::Coordinator(reader);
        std::vector<std::span<const std::int32_t>> pages;
        for (std::size_t off = 0; off < short_prefix.size(); off += kP) {
            pages.emplace_back(short_prefix.data() + off, kP);
        }
        for (const CacheKey& key : coord.Store().KeysForGroup(ComputePrefixHashes(pages, ""), 0)) {
            const auto loc = coord.Store().LocationOf(*coord.Store().HostPool(), 0, key);
            REQUIRE(loc.has_value());
            CHECK_FALSE(coord.Evictor().EvictHostCachedBlock(0, *loc, &CacheEvictor::HostEvictionStats::lru));
        }
    }

    // Admission resumes from the whole landed prefix and gives both holds up.
    while (SchedulerTestAccess::ResultsInFlight(reader, "blk") > 0) {
        Send(reader, forward::ExtendResult{.request_id = "blk", .tokens = {7}});
    }
    Send(reader, forward::Finish{.request_id = "blk"});
    const auto rows = PrefillRows(Plan(reader));
    REQUIRE(rows.size() == 1u);
    CHECK(rows[0].first == "r-ok");
    CHECK(rows[0].second == p_land.peer_fetches[0].end_tokens);
    CHECK(reader.GetDiskStats().held_host_blocks == 0u);
    CHECK(reader.GetDiskStats().ready_requests == 0u);
}

TEST_CASE("PeerDiskInterleavingTest.AsyncHostPeerWithDiskReadyHoldCompletesAndPreservesBase") {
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
        REQUIRE(reader.EnableAsyncHostPeer());
        Send(reader, cache::StorageTick{.now_us = 1, .allow_forward = true, .allow_storage = true});
        Send(reader, cache::PeerTick{.now_us = 1});
        SeedAndCleanToDisk(reader, {{"s1", short_prefix}});
        REQUIRE(SchedulerTestAccess::Coordinator(reader).ClearDeviceCache());
        EvictHostTokens(reader, short_prefix);

        reader.SubmitRequests(
            {RequestSpec{.request_id = "blk", .tokens = MakeAlignedTokens(2, kP, 8000), .max_new_tokens = 1}});
        REQUIRE(PrefillRows(Plan(reader)).size() == 1u);

        reader.SubmitRequests({RequestSpec{
            .request_id = "r-async-ok", .peer_holder = "holder", .tokens = peer_toks, .max_new_tokens = 1}});
        const auto reads = ExtractDiskOps(Plan(reader));
        REQUIRE(reads.size() == 1u);
        Send(reader, cache::DiskDone{.op_id = reads[0].op_id, .success = true});
        Plan(reader);
        CHECK(reader.GetDiskStats().held_host_blocks == 2u);
        const auto lookups = reader.TakePeerLookups();
        REQUIRE(lookups.size() == 1u);

        const PeerAnswer ans = AnswerLookup(holder, lookups[0]);
        REQUIRE(ans.num_tokens == 8);
        Send(reader, cache::PeerLookupAnswered{.lease = ans.lease, .num_tokens = ans.num_tokens});

        // Async worker reserves peer Host destinations while Disk hold is present.
        bool retry = true;
        const auto reserved = reader.ReservePeerHost(ans.lease, ans.num_tokens, retry);
        REQUIRE(reserved.has_value());
        CHECK_FALSE(retry);
        CHECK(reserved->begin_tokens == 4);
        CHECK(reserved->end_tokens == 8);

        // The successful landing takes the Disk hold as its base.
        Send(reader, cache::PeerFetchDone{.request_id = "r-async-ok", .num_tokens = reserved->end_tokens});
        CHECK(reader.GetPeerStats().landed_tokens == 4u);
        CHECK(reader.GetPeerStats().unused_host_landings == 0u);
        CHECK(reader.GetDiskStats().held_host_blocks == 2u);
        CHECK(reader.GetDiskStats().ready_requests == 1u);

        // The local read deadline no longer governs the extended prefix.
        Send(reader, cache::StorageTick{.now_us = 100'000, .allow_forward = true, .allow_storage = true});
        CHECK(reader.GetDiskStats().ready_expirations == 0u);
        CHECK(reader.GetDiskStats().ready_requests == 1u);

        // Disk base blocks remain non-evictable until admission.
        {
            CacheCoordinator& coord = SchedulerTestAccess::Coordinator(reader);
            std::vector<std::span<const std::int32_t>> pages;
            for (std::size_t off = 0; off < short_prefix.size(); off += kP) {
                pages.emplace_back(short_prefix.data() + off, kP);
            }
            for (const CacheKey& key : coord.Store().KeysForGroup(ComputePrefixHashes(pages, ""), 0)) {
                const auto loc = coord.Store().LocationOf(*coord.Store().HostPool(), 0, key);
                REQUIRE(loc.has_value());
                CHECK_FALSE(coord.Evictor().EvictHostCachedBlock(0, *loc, &CacheEvictor::HostEvictionStats::lru));
            }
        }

        while (SchedulerTestAccess::ResultsInFlight(reader, "blk") > 0) {
            Send(reader, forward::ExtendResult{.request_id = "blk", .tokens = {7}});
        }
        Send(reader, forward::Finish{.request_id = "blk"});
        const auto rows = PrefillRows(Plan(reader));
        REQUIRE(rows.size() == 1u);
        CHECK(rows[0].first == "r-async-ok");
        CHECK(rows[0].second == 8);
        CHECK(reader.GetDiskStats().held_host_blocks == 0u);
        CHECK(reader.GetDiskStats().ready_requests == 0u);
    }

    // Subcase 2: async_host_peer_ + Disk Ready hold + FAILED peer Host landing
    // leaves the Disk Ready hold available for local admission.
    {
        Scheduler reader = make_async_reader();
        REQUIRE(reader.EnableAsyncHostPeer());
        Send(reader, cache::StorageTick{.now_us = 1, .allow_forward = true, .allow_storage = true});
        Send(reader, cache::PeerTick{.now_us = 1});
        SeedAndCleanToDisk(reader, {{"s1", short_prefix}});
        REQUIRE(SchedulerTestAccess::Coordinator(reader).ClearDeviceCache());
        EvictHostTokens(reader, short_prefix);

        reader.SubmitRequests(
            {RequestSpec{.request_id = "blk", .tokens = MakeAlignedTokens(2, kP, 8000), .max_new_tokens = 1}});
        REQUIRE(PrefillRows(Plan(reader)).size() == 1u);

        reader.SubmitRequests({RequestSpec{
            .request_id = "r-async-fail", .peer_holder = "holder", .tokens = peer_toks, .max_new_tokens = 1}});
        const auto reads = ExtractDiskOps(Plan(reader));
        REQUIRE(reads.size() == 1u);
        Send(reader, cache::DiskDone{.op_id = reads[0].op_id, .success = true});
        Plan(reader);
        const auto lookups = reader.TakePeerLookups();
        REQUIRE(lookups.size() == 1u);

        const PeerAnswer ans = AnswerLookup(holder, lookups[0]);
        Send(reader, cache::PeerLookupAnswered{.lease = ans.lease, .num_tokens = ans.num_tokens});
        bool retry = true;
        REQUIRE(reader.ReservePeerHost(ans.lease, ans.num_tokens, retry).has_value());

        Send(reader, cache::PeerFetchDone{.request_id = "r-async-fail", .num_tokens = 0});
        CHECK(reader.GetPeerStats().failed_landings == 1u);
        CHECK(reader.GetDiskStats().held_host_blocks == 2u);
        CHECK(reader.GetDiskStats().ready_requests == 1u);

        while (SchedulerTestAccess::ResultsInFlight(reader, "blk") > 0) {
            Send(reader, forward::ExtendResult{.request_id = "blk", .tokens = {7}});
        }
        Send(reader, forward::Finish{.request_id = "blk"});
        const auto rows = PrefillRows(Plan(reader));
        REQUIRE(rows.size() == 1u);
        CHECK(rows[0].first == "r-async-fail");
        CHECK(rows[0].second == 4);
        CHECK(reader.GetDiskStats().held_host_blocks == 0u);
        CHECK(reader.GetDiskStats().ready_requests == 0u);
    }
}

TEST_CASE("PeerDiskInterleavingTest.LandingReadyHoldExpiryAndAbortDropBothLandingAndDiskBaseHold") {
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
        Send(reader, cache::PeerTick{.now_us = 1});
        SeedAndCleanToDisk(reader, {{"s1", short_prefix}});
        REQUIRE(SchedulerTestAccess::Coordinator(reader).ClearDeviceCache());
        EvictHostTokens(reader, short_prefix);

        reader.SubmitRequests(
            {RequestSpec{.request_id = "blk", .tokens = MakeAlignedTokens(2, kP, 8000), .max_new_tokens = 1}});
        REQUIRE(PrefillRows(Plan(reader)).size() == 1u);
        reader.SubmitRequests(
            {RequestSpec{.request_id = rid, .peer_holder = "holder", .tokens = peer_toks, .max_new_tokens = 1}});
        const auto reads = ExtractDiskOps(Plan(reader));
        REQUIRE(reads.size() == 1u);
        Send(reader, cache::DiskDone{.op_id = reads[0].op_id, .success = true});
        Plan(reader);
        const auto lookups = reader.TakePeerLookups();
        REQUIRE(lookups.size() == 1u);
        const PeerAnswer ans = AnswerLookup(holder, lookups[0]);
        Send(reader, cache::PeerLookupAnswered{.lease = ans.lease, .num_tokens = ans.num_tokens});
        const ExecutionPlan p_land = Plan(reader);
        REQUIRE(p_land.peer_fetches.size() == 1u);
        Send(reader, cache::PeerFetchDone{.request_id = rid, .num_tokens = p_land.peer_fetches[0].end_tokens});
        REQUIRE(reader.GetDiskStats().held_host_blocks == 2u);
        REQUIRE(reader.GetDiskStats().ready_requests == 1u);
    };

    // 1. Peer-clock expiry of the landing Ready hold also releases its Disk base.
    {
        Scheduler reader = make_reader();
        land_with_base_hold(reader, "r-expire");
        Send(reader, cache::PeerTick{.now_us = 100});
        CHECK(reader.GetDiskStats().held_host_blocks == 0u);
        CHECK(reader.GetDiskStats().ready_requests == 0u);
        CHECK_FALSE(reader.StoragePending());
    }

    // 2. Aborting a request carrying both the peer and Disk holds leaks neither.
    {
        Scheduler reader = make_reader();
        land_with_base_hold(reader, "r-abort");
        Send(reader, forward::Abort{.request_id = "r-abort"});
        CHECK(reader.GetDiskStats().held_host_blocks == 0u);
        CHECK(reader.GetDiskStats().ready_requests == 0u);
        CHECK_FALSE(reader.StoragePending());
    }
}

TEST_CASE("PeerSchedulerLeaseSafetyTest.PinnedOffersBlockClearUntilCloseAndStaleOffersCannotPin") {
    auto cfg = PeerConfigFor("holder");
    cfg.peer_config->max_leases = 1;
    Scheduler holder{cfg};
    auto tokens = MakeAlignedTokens(4, kP);
    auto warm = tokens;
    warm.push_back(999);
    WarmOnHolder(holder, warm);
    const PeerLookupRequest lookup{.lease = {.reader = "reader", .id = 1},
                                   .prefix_hashes = holder.PrefixHashesForTokens(warm),
                                   .tokens = tokens,
                                   .max_tokens = 4 * kP};
    const auto first = MakeOffer(holder, lookup);
    auto other = lookup;
    ++other.lease.id;
    const auto second = MakeOffer(holder, other);
    REQUIRE(holder.PinPeerOffer(first.checkpoint, first.answer, 1));
    CHECK_FALSE(holder.PinPeerOffer(second.checkpoint, second.answer, 2));
    CHECK_FALSE(holder.ClearCache());
    REQUIRE(holder.ClosePeerOffer(first.answer.lease, 3));
    REQUIRE(holder.PinPeerOffer(second.checkpoint, second.answer, 4));
    REQUIRE(holder.ClosePeerOffer(second.answer.lease, 5));
    REQUIRE(holder.ClearCache());
    CHECK_FALSE(holder.PinPeerOffer(first.checkpoint, first.answer, 6));
    CHECK(holder.GetPeerStats().leases == 0u);
}

TEST_CASE("PeerSchedulerLeaseSafetyTest.WriteBackRemembersBlockedSubtreeUntilLastOfferCloses") {
    auto cfg = PeerConfigFor("holder");
    cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
    cfg.device_allocator.total_pages = cfg.cache_groups[0].total_pages = 9;
    Scheduler holder{cfg};
    const auto tokens = MakeAlignedTokens(4, kP);
    auto warm = tokens;
    warm.push_back(999);
    WarmOnHolder(holder, warm);

    PeerLookupRequest lookup{.lease = {.reader = "reader", .id = 1},
                             .prefix_hashes = holder.PrefixHashesForTokens(warm),
                             .tokens = tokens,
                             .max_tokens = 4 * kP};
    const auto first = MakeOffer(holder, lookup);
    REQUIRE(holder.PinPeerOffer(first.checkpoint, first.answer, 1));
    ++lookup.lease.id;
    const auto second = MakeOffer(holder, lookup);
    REQUIRE(holder.PinPeerOffer(second.checkpoint, second.answer, 2));

    WarmOnHolder(holder, MakeAlignedTokens(2, kP, 100));
    auto& cache = SchedulerTestAccess::Coordinator(holder);
    const auto& tree = cache.Store().Boundaries();
    const auto* root = tree.Find(ContentHash{lookup.prefix_hashes.front()});
    REQUIRE(root != nullptr);

    // Four of eight pages are pinned. An impossible request keeps the peer
    // scan, while a smaller one can skip the pins and evict newer pages.
    std::vector<BlockTable> tables(1);
    CHECK_FALSE(AdmitForTest(cache, tables, 5 * kP));
    CHECK_FALSE(tree.IsDeviceSubtreePinned(root));
    REQUIRE(AdmitForTest(cache, tables, 4 * kP));
    CHECK(tree.IsDeviceSubtreePinned(root));

    std::vector<BlockTable> waiting(1);
    REQUIRE(holder.ClosePeerOffer(first.answer.lease, 3));
    CHECK_FALSE(AdmitForTest(cache, waiting, kP));
    CHECK(tree.IsDeviceSubtreePinned(root));
    REQUIRE(holder.ClosePeerOffer(second.answer.lease, 4));
    CHECK_FALSE(tree.IsDeviceSubtreePinned(root));
    CHECK(AdmitForTest(cache, waiting, kP));
}

TEST_CASE("PeerSchedulerLeaseSafetyTest.FailedPeerWriteBackAdmissionRemembersAndReusesBlockedSubtreePin") {
    auto cfg = PeerConfigFor("holder");
    cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
    cfg.device_allocator.total_pages = cfg.cache_groups[0].total_pages = 8;  // 7 usable pages
    Scheduler holder{cfg};
    auto& cache = SchedulerTestAccess::Coordinator(holder);
    const BlockPool& pool = SchedulerTestAccess::Pool(holder);
    REQUIRE_FALSE(cache.Store().UsesDevicePinnedEntryBound());
    REQUIRE(cache.Store().Boundaries().RanksDeviceSegments());

    // Branch A (2 aligned pages, oldest) is pinned by a peer offer.
    const auto a_tokens = MakeAlignedTokens(2, kP, 1);
    WarmOnHolder(holder, a_tokens);
    auto a_for_hashes = a_tokens;
    a_for_hashes.push_back(991);
    const auto a_hashes = holder.PrefixHashesForTokens(a_for_hashes);
    REQUIRE(a_hashes.size() == 2u);
    PeerLookupRequest lookup{
        .lease = {.reader = "reader", .id = 1}, .prefix_hashes = a_hashes, .tokens = a_tokens, .max_tokens = 2 * kP};
    const auto offer = MakeOffer(holder, lookup);
    REQUIRE(holder.PinPeerOffer(offer.checkpoint, offer.answer, 1));

    // Branch B (3 aligned pages) and Branch C (1 aligned page) are unpinned,
    // leaving 1 empty parent and 4 unpinned cached pages.
    const auto b_tokens = MakeAlignedTokens(3, kP, 200);
    WarmOnHolder(holder, b_tokens);
    auto b_for_hashes = b_tokens;
    b_for_hashes.push_back(992);
    const auto b_hashes = holder.PrefixHashesForTokens(b_for_hashes);
    REQUIRE(b_hashes.size() == 3u);
    WarmOnHolder(holder, MakeAlignedTokens(1, kP, 400));
    REQUIRE(cache.NumEmptyLcmBlocks() == 1);
    REQUIRE(cache.GroupPrefixIndex(0).NumEntries(pool) == 6);
    REQUIRE(cache.GroupPrefixIndex(0).NumPinnedEntries(pool) == 2);

    const auto& tree = cache.Store().Boundaries();
    const auto* root_a = tree.Find(ContentHash{a_hashes.front()});
    const auto* root_b = tree.Find(ContentHash{b_hashes.front()});
    REQUIRE(root_a != nullptr);
    REQUIRE(root_b != nullptr);
    CHECK_FALSE(tree.IsDeviceSubtreePinned(root_a));

    // Request hits Branch B (3 protected pages) and needs 3 fresh pages.
    // 4 unpinned entries + 1 empty >= 3 -> reuse_pins is true, so the ranked scan
    // discovers Branch A's peer pin, skips protected Branch B, evicts only Branch C
    // (2 < 3), and fails while still recording RememberDevicePin on Branch A.
    std::vector<BlockTable> tables(1);
    const std::array demands{GroupDemand{.table = &tables[0], .extent = DenseGrowth{3 * kP}}};
    const AdmissionOutcome failed =
        cache.Admit(cache.Prober().ProbePrefix(b_hashes), demands, RequestProgress{}, /*copy_in_blocks=*/{},
                    /*copy_in_point=*/std::nullopt, /*request_access_epoch=*/std::nullopt, /*session_id=*/{},
                    /*cache_group_id=*/{});
    const auto* shortfall = std::get_if<AdmissionShortfall>(&failed);
    REQUIRE(shortfall != nullptr);
    CHECK(*shortfall == (AdmissionShortfall{.shared = true, .l1_mapped_host = false}));
    {
        INFO("failed peer-mode admission must still remember discovered subtree pins");
        CHECK(tree.IsDeviceSubtreePinned(root_a));
    }
    {
        INFO("request-local prefix protection must not be recorded as a shared pin");
        CHECK_FALSE(tree.IsDeviceSubtreePinned(root_b));
    }

    // A later admission reuses the remembered pin on Branch A and succeeds by
    // evicting Branch C without unblocking Branch A.
    std::vector<BlockTable> small(1);
    const AdmissionOutcome reused = AdmitOutcomeForTest(cache, small, 2 * kP);
    REQUIRE(std::holds_alternative<AdmissionResult>(reused));
    CHECK(tree.IsDeviceSubtreePinned(root_a));
    cache.Free(small);

    // Closing the peer offer clears the remembered pin so Branch A can be evicted.
    REQUIRE(holder.ClosePeerOffer(offer.answer.lease, 2));
    CHECK_FALSE(tree.IsDeviceSubtreePinned(root_a));
    const AdmissionOutcome retried =
        cache.Admit(cache.Prober().ProbePrefix(b_hashes), demands, RequestProgress{}, /*copy_in_blocks=*/{},
                    /*copy_in_point=*/std::nullopt, /*request_access_epoch=*/std::nullopt, /*session_id=*/{},
                    /*cache_group_id=*/{});
    REQUIRE(std::holds_alternative<AdmissionResult>(retried));
    cache.Free(tables);
}

TEST_CASE("PeerSchedulerLeaseSafetyTest.FusedAbortKeepsHostTargetsUntilFetchCompletion") {
    Scheduler holder{PeerConfigFor("holder")};
    const auto prefix = MakeAlignedTokens(4, kP, 100);
    auto warm = prefix;
    warm.push_back(999);
    WarmOnHolder(holder, warm);
    Scheduler reader{PeerConfigFor("reader")};
    std::vector<std::int32_t> prompt = prefix;
    prompt.push_back(502);
    reader.SubmitRequests(
        {RequestSpec{.request_id = "ab", .peer_holder = "holder/00", .tokens = prompt, .max_new_tokens = 1}});
    Plan(reader);
    const auto lookups = reader.TakePeerLookups();
    REQUIRE(lookups.size() == 1u);
    const PeerAnswer ans = AnswerLookup(holder, lookups[0]);
    Send(reader, cache::PeerLookupAnswered{.lease = ans.lease, .num_tokens = ans.num_tokens});
    REQUIRE(Plan(reader).peer_fetches.size() == 1u);
    Send(reader, forward::Abort{.request_id = "ab"});
    CHECK(reader.PdTransferSize() == 0u);
    CHECK(reader.StoragePending());
    CHECK(reader.ClearL1Cache());
    Send(reader, cache::PeerFetchDone{.request_id = "ab", .num_tokens = 0});
    CHECK_FALSE(reader.StoragePending());
    CHECK(reader.PdTransferSize() == 0u);
    CHECK(reader.ClearL1Cache());
}

TEST_CASE("PeerDeadlineTest.SaturatesOverflowAndHandlesNegativeClock") {
    constexpr auto kMax = std::numeric_limits<std::int64_t>::max();
    constexpr auto kMin = std::numeric_limits<std::int64_t>::min();

    CHECK(PeerDeadline(100, 250) == 350);
    CHECK(PeerDeadline(kMax - 5, 5) == kMax);
    CHECK(PeerDeadline(kMax - 5, 10) == kMax);
    CHECK(PeerDeadline(kMax, kMax) == kMax);

    // Negative `now_us` must not trigger signed-overflow UB in `max() - now_us`.
    CHECK(PeerDeadline(-100, 250) == 150);
    CHECK(PeerDeadline(-100, kMax) == kMax - 100);
    CHECK(PeerDeadline(kMin, 10) == kMin + 10);
    CHECK(PeerDeadline(kMin, kMax) == -1);
    CHECK(PeerDeadline(kMin + 5, -10) == kMin);
    CHECK(PeerDeadline(kMin, kMin) == kMin);
}

TEST_CASE("AsyncWarmLanding.RechecksTheWindowAtTheExactLandingBoundary") {
    for (const int tail : {0, 1}) {
        INFO(tail);
        auto cfg = PeerConfigFor("reader", /*hybrid=*/true);
        cfg.peer_config->min_fetch_tokens = 1;
        Scheduler reader{cfg};
        REQUIRE(reader.EnableAsyncHostPeer());
        const auto prompt = MakeAlignedTokens(6, kP);
        const std::vector<std::int32_t> seed(prompt.begin(), prompt.begin() + 4 * kP);
        WarmOnHolder(reader, seed);
        auto& coord = SchedulerTestAccess::Coordinator(reader);
        std::vector<std::span<const std::int32_t>> pages;
        for (int off = 0; off < 4 * kP; off += kP) pages.emplace_back(seed.data() + off, kP);
        const auto key = coord.Store().KeysForGroup(ComputePrefixHashes(pages, ""), 1).back();
        const auto loc = CacheCoordinatorTestAccess::DeviceLocationOf(coord, 1, key);
        REQUIRE(loc);
        if (coord.Store().LocationOf(*coord.Store().HostPool(), 1, key)) {
            REQUIRE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coord, key));
        }
        reader.SubmitRequests({RequestSpec{.request_id = "r", .peer_holder = "holder", .tokens = prompt}});
        Plan(reader);
        const auto lookup = reader.TakePeerLookups().at(0);
        bool retry = false;
        const int end = tail ? 4 * kP + tail : 5 * kP;
        const auto fetch = reader.ReservePeerHost(lookup.lease, end, retry);
        REQUIRE(fetch);
        REQUIRE(fetch->end_tokens == end);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(coord, 1, *loc));
        Send(reader, cache::PeerFetchDone{.request_id = "r", .num_tokens = end});
        REQUIRE(PrefillRows(Plan(reader)).empty());
        const auto repair = reader.TakePeerLookups();
        REQUIRE(repair.size() == 1u);
        REQUIRE(repair[0].lease != lookup.lease);
        const auto second = reader.ReservePeerHost(repair[0].lease, end, retry);
        REQUIRE(second);
        REQUIRE(second->destinations.size() == 1u);
        CHECK(second->destinations.front().group_id == 1);
        Send(reader, cache::PeerFetchDone{.request_id = "r", .num_tokens = end});
        CHECK(PrefillRows(Plan(reader)) == (std::vector<std::pair<std::string, std::int32_t>>{{"r", end}}));
        CHECK(reader.TakePeerLookups().empty());
    }
}

TEST_CASE("AsyncWarmLanding.ReopensForAnEvictedStateEvenWithCompleteHistory") {
    Scheduler reader{PeerConfigFor("reader", /*hybrid=*/true)};
    REQUIRE(reader.EnableAsyncHostPeer());
    const auto prompt = MakeAlignedTokens(6, kP);
    const std::vector<std::int32_t> seed(prompt.begin(), prompt.begin() + 4 * kP);
    WarmOnHolder(reader, seed);
    auto& coord = SchedulerTestAccess::Coordinator(reader);
    std::vector<std::span<const std::int32_t>> pages;
    for (int off = 0; off < 4 * kP; off += kP) pages.emplace_back(seed.data() + off, kP);
    const auto hashes = ComputePrefixHashes(pages, "");
    const CacheKey checkpoint{.group_id = 2, .content_hash = ContentHash{hashes.back()}};
    const auto loc = CacheCoordinatorTestAccess::DeviceLocationOf(coord, 2, checkpoint);
    REQUIRE(loc);
    const auto history = coord.Store().KeysForGroup(hashes, 0).back();
    const auto page = CacheCoordinatorTestAccess::DeviceLocationOf(coord, 0, history);
    REQUIRE(page);
    // Remove only the page, leaving a Device checkpoint on the boundary.
    REQUIRE(CacheCoordinatorTestAccess::EvictAloneInto(coord, 0, *page, &CacheEvictor::DeviceEvictionStats::admission,
                                                       nullptr));
    for (const auto& key : {history, checkpoint}) {
        if (coord.Store().LocationOf(*coord.Store().HostPool(), key.group_id, key)) {
            REQUIRE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coord, key));
        }
    }
    reader.SubmitRequests({RequestSpec{.request_id = "r", .peer_holder = "holder", .tokens = prompt}});
    Plan(reader);
    const auto lookup = reader.TakePeerLookups().at(0);
    bool retry = false;
    const auto fetch = reader.ReservePeerHost(lookup.lease, 4 * kP, retry);
    REQUIRE(fetch);
    REQUIRE(CacheCoordinatorTestAccess::DeviceLocationOf(coord, 2, checkpoint));
    REQUIRE(std::ranges::none_of(fetch->destinations, [](const PeerPage& page) { return page.group_id == 2; }));
    REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(coord, 2, *loc));
    Send(reader, cache::PeerFetchDone{.request_id = "r", .num_tokens = fetch->end_tokens});
    REQUIRE(PrefillRows(Plan(reader)).empty());
    const auto repair = reader.TakePeerLookups();
    REQUIRE(repair.size() == 1u);
    const auto second = reader.ReservePeerHost(repair[0].lease, 4 * kP, retry);
    REQUIRE(second);
    REQUIRE(second->destinations.size() == 1u);
    CHECK(second->destinations.front().group_id == 2);
    Send(reader, cache::PeerFetchDone{.request_id = "r", .num_tokens = second->end_tokens});
    CHECK(PrefillRows(Plan(reader)) == (std::vector<std::pair<std::string, std::int32_t>>{{"r", 4 * kP}}));
}

TEST_CASE("AsyncWarmLanding.RepairsSkippedDeviceTailWhileTheBoundaryIsPublished") {
    for (const std::uint32_t missing : {2u, 0u}) {
        INFO(missing);
        auto cfg = PeerConfigFor("reader", /*hybrid=*/true);
        cfg.peer_config->min_fetch_tokens = 1;
        Scheduler reader{cfg};
        REQUIRE(reader.EnableAsyncHostPeer());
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
                REQUIRE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coord, key(group)));
            }
        }
        const auto loc = CacheCoordinatorTestAccess::DeviceLocationOf(coord, other, key(other));
        REQUIRE(loc);
        REQUIRE(CacheCoordinatorTestAccess::EvictAloneInto(coord, other, *loc,
                                                           &CacheEvictor::DeviceEvictionStats::admission, nullptr));
        reader.SubmitRequests({RequestSpec{.request_id = "r", .peer_holder = "holder", .tokens = prompt}});
        Plan(reader);
        const auto first = reader.TakePeerLookups();
        REQUIRE(first.size() == 1u);
        bool retry = false;
        const auto fetch = reader.ReservePeerHost(first[0].lease, end, retry);
        REQUIRE(fetch);
        REQUIRE(fetch->end_tokens == end);
        REQUIRE(std::ranges::none_of(fetch->destinations, [&](const PeerPage& p) { return p.group_id == missing; }));
        const auto skipped = CacheCoordinatorTestAccess::DeviceLocationOf(coord, missing, key(missing));
        REQUIRE(skipped);
        REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(coord, missing, *skipped));
        Send(reader, cache::PeerFetchDone{.request_id = "r", .num_tokens = end});
        REQUIRE(coord.Store().Boundaries().Tails().TailTokensOf(hash) == 1);
        REQUIRE(PrefillRows(Plan(reader)).empty());
        const auto repair = reader.TakePeerLookups();
        REQUIRE(repair.size() == 1u);
        const auto second = reader.ReservePeerHost(repair[0].lease, end, retry);
        REQUIRE(second);
        CHECK(std::ranges::any_of(second->destinations, [&](const PeerPage& p) { return p.group_id == missing; }));
        Send(reader, cache::PeerFetchDone{.request_id = "r", .num_tokens = end});
        CHECK(PrefillRows(Plan(reader)) == (std::vector<std::pair<std::string, std::int32_t>>{{"r", end}}));
        CHECK(reader.TakePeerLookups().empty());
    }
}

TEST_CASE("AsyncWarmLanding.ReopensOnceForALostDeviceDependencyOnlyWhileReady") {
    enum class Outcome { Repair, Miss, SecondGap, Expired, Exhausted, Frozen };
    for (const auto outcome :
         {Outcome::Repair, Outcome::Miss, Outcome::SecondGap, Outcome::Expired, Outcome::Exhausted, Outcome::Frozen}) {
        INFO(static_cast<int>(outcome));
        auto cfg = PeerConfigFor("reader");
        Scheduler reader{cfg};
        REQUIRE(reader.EnableAsyncHostPeer());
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
            REQUIRE(loc);
            REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(coord, 0, *loc));
        };

        reader.SubmitRequests({RequestSpec{.request_id = "r", .peer_holder = "holder", .tokens = prompt}});
        Plan(reader);
        const auto lookup = reader.TakePeerLookups().at(0);
        bool retry = false;
        const auto fetch = reader.ReservePeerHost(lookup.lease, 5 * kP, retry);
        REQUIRE(fetch);
        REQUIRE(fetch->begin_tokens >= 2 * kP);
        evict(1);
        Send(reader, cache::PeerFetchDone{.request_id = "r", .num_tokens = fetch->end_tokens});
        if (outcome == Outcome::Exhausted) {
            SchedulerTestAccess::ExhaustPeerLeases(reader);
        } else if (outcome == Outcome::Frozen) {
            SchedulerTestAccess::FreezePeerTarget(reader, lookup.lease);
        } else if (outcome == Outcome::Expired) {
            Send(reader, cache::PeerTick{.now_us = cfg.peer_config->host_ready_timeout_us + 1});
        } else {
            REQUIRE(PrefillRows(Plan(reader)).empty());
            const auto repair = reader.TakePeerLookups();
            REQUIRE(repair.size() == 1u);
            REQUIRE(lookup.lease != repair[0].lease);
            if (outcome == Outcome::Miss) {
                Send(reader, cache::PeerLookupAnswered{.lease = repair[0].lease, .num_tokens = 0});
            } else {
                const auto next = reader.ReservePeerHost(repair[0].lease, 5 * kP, retry);
                REQUIRE(next);
                CHECK(std::ranges::none_of(
                    next->destinations, [&](const PeerPage& page) { return page.slot >= fetch->begin_tokens / kP; }));
                if (outcome == Outcome::SecondGap) evict(0);
                Send(reader, cache::PeerFetchDone{.request_id = "r", .num_tokens = next->end_tokens});
            }
        }
        const auto rows = PrefillRows(Plan(reader));
        REQUIRE(rows.size() == 1u);
        CHECK(rows[0].second == (outcome == Outcome::Repair ? 5 * kP : outcome == Outcome::SecondGap ? 0 : kP));
        CHECK(reader.TakePeerLookups().empty());
    }
}

TEST_CASE("AsyncWarmLanding.SharesWarmHostCreditButStillChargesDistinctDestinations") {
    // Two 13-block boundaries share ten warm blocks and need three private destinations each.
    for (int limit : {15, 16, 24}) {
        auto cfg = PeerConfigFor("reader");
        cfg.peer_config->max_host_landing_bytes = limit;
        Scheduler reader{cfg};
        REQUIRE(reader.EnableAsyncHostPeer());
        auto prompt = MakeAlignedTokens(14, kP);
        WarmOnHolder(reader, {prompt.begin(), prompt.begin() + 10 * kP});
        REQUIRE(SchedulerTestAccess::Coordinator(reader).ClearDeviceCache());
        for (int i = 0; i < 2; ++i) {
            prompt[10 * kP] += i;
            reader.SubmitRequests(
                {RequestSpec{.request_id = std::to_string(i), .peer_holder = "holder", .tokens = prompt}});
            Plan(reader);
            const auto lookup = reader.TakePeerLookups().at(0);
            bool retry = false;
            const auto fetch = reader.ReservePeerHost(lookup.lease, 13 * kP, retry);
            CHECK(fetch.has_value() == (i == 0 || limit >= 16));
            CHECK(retry == (i == 1 && limit < 16));
            if (fetch) {
                CHECK(fetch->destinations.size() == 3u);
            }
        }
    }
}

TEST_CASE("AsyncWarmLanding.SharesPublishedDestinationsWithAReadyReader") {
    // The first reader still holds its ten published destinations. The second
    // needs those same ten blocks as warm dependencies and three more to land.
    for (int limit : {12, 13}) {
        auto cfg = PeerConfigFor("reader");
        cfg.peer_config->max_host_landing_bytes = limit;
        Scheduler reader{cfg};
        REQUIRE(reader.EnableAsyncHostPeer());
        const auto prompt = MakeAlignedTokens(14, kP);
        reader.SubmitRequests({RequestSpec{.request_id = "first", .peer_holder = "holder", .tokens = prompt}});
        Plan(reader);
        const auto first = reader.TakePeerLookups().at(0);
        bool retry = false;
        const auto landing = reader.ReservePeerHost(first.lease, 10 * kP, retry);
        REQUIRE(landing);
        REQUIRE(landing->destinations.size() == 10u);
        Send(reader, cache::PeerFetchDone{.request_id = "first", .num_tokens = landing->end_tokens});

        reader.SubmitRequests({RequestSpec{.request_id = "second", .peer_holder = "holder", .tokens = prompt}});
        const auto held = reader.NextExecutionPlan({.allow_prefill = false, .apply_prefill_watermark = false});
        REQUIRE(PrefillRows(held).empty());
        REQUIRE(reader.GetPeerStats().landing_requests == 1u);
        const auto lookups = reader.TakePeerLookups();
        REQUIRE(lookups.size() == 1u);
        const auto fetch = reader.ReservePeerHost(lookups.front().lease, 13 * kP, retry);
        CHECK(fetch.has_value() == (limit == 13));
        // The second boundary alone needs 13 blocks. Retiring the first cannot help at 12.
        CHECK_FALSE(retry);
        if (fetch) {
            CHECK(fetch->destinations.size() == 3u);
            CHECK(reader.GetPeerStats().landing_requests == 2u);
        }
    }
}

TEST_CASE("AsyncWarmLanding.ReleasesWarmHostDependenciesOnFailureAndAbort") {
    for (bool abort : {false, true}) {
        Scheduler reader{PeerConfigFor("reader")};
        REQUIRE(reader.EnableAsyncHostPeer());
        const auto prompt = MakeAlignedTokens(6, kP);
        WarmOnHolder(reader, std::vector<std::int32_t>(prompt.begin(), prompt.begin() + 3 * kP));
        auto& coord = SchedulerTestAccess::Coordinator(reader);
        REQUIRE(coord.ClearDeviceCache());
        const auto hashes =
            ComputePrefixHashes(std::vector<std::span<const std::int32_t>>{std::span{prompt}.first(kP)}, "");
        const auto key = coord.Store().KeysForGroup(hashes, 0).front();
        reader.SubmitRequests({RequestSpec{.request_id = "r", .peer_holder = "holder", .tokens = prompt}});
        Plan(reader);
        const auto lookup = reader.TakePeerLookups().at(0);
        bool retry = false;
        REQUIRE(reader.ReservePeerHost(lookup.lease, 5 * kP, retry));
        REQUIRE_FALSE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coord, key));
        if (abort) {
            Send(reader, forward::Abort{.request_id = "r"});
            CHECK(CacheCoordinatorTestAccess::EvictHostCachedBlock(coord, key));
        }
        Send(reader, cache::PeerFetchDone{.request_id = "r", .num_tokens = 0});
        if (!abort) {
            CHECK(CacheCoordinatorTestAccess::EvictHostCachedBlock(coord, key));
        }
        CHECK(reader.GetPeerStats().landing_requests == 0u);
    }
}

TEST_CASE("AsyncWarmLanding.KeepsHistoryWithoutAResumableStateUntilAdmission") {
    auto cfg = PeerConfigFor("reader", /*hybrid=*/true);
    Scheduler reader{cfg};
    REQUIRE(reader.EnableAsyncHostPeer());
    // The seed shares two history pages but has its checkpoint on a different branch.
    const auto prompt = MakeAlignedTokens(6, kP);
    auto seed = MakeAlignedTokens(3, kP);
    seed.back() += 50;
    WarmOnHolder(reader, seed);
    auto& coord = SchedulerTestAccess::Coordinator(reader);
    REQUIRE(coord.ClearDeviceCache());
    reader.SubmitRequests({RequestSpec{.request_id = "r", .peer_holder = "holder", .tokens = prompt}});
    Plan(reader);
    const auto lookup = reader.TakePeerLookups().at(0);
    bool retry = false;
    const auto fetch = reader.ReservePeerHost(lookup.lease, 5 * kP, retry);
    REQUIRE(fetch);
    REQUIRE(fetch->begin_tokens == 0);
    const auto hashes = ComputePrefixHashes(std::array{std::span{prompt}.first(kP)}, "");
    const auto key = coord.Store().KeysForGroup(hashes, 0).front();
    REQUIRE(coord.Store().LocationOf(*coord.Store().HostPool(), 0, key));
    CHECK((std::ranges::none_of(fetch->destinations,
                                [](const PeerPage& page) { return page.group_id == 0 && page.slot < 2; })));
    CHECK_FALSE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coord, key));
    Send(reader, cache::PeerFetchDone{.request_id = "r", .num_tokens = fetch->end_tokens});
    CHECK(reader.GetPeerStats().landed_tokens == 5 * kP);
    CHECK(reader.CanPrepareStorageClear());
    CHECK_FALSE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coord, key));
    const auto admitted = Plan(reader);
    CHECK(PrefillRows(admitted) == (std::vector<std::pair<std::string, std::int32_t>>{{"r", 5 * kP}}));
    for (auto op : CacheOpIds<LoadBackBatch>(admitted)) Send(reader, cache::LoadBackDone{.op_id = op});
    CHECK(CacheCoordinatorTestAccess::EvictHostCachedBlock(coord, key));
}

TEST_CASE("PeerLandingReuseMissTest.ReadyHoldExpiryWarmBaseCacheClearAndTailDisplacement") {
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
        REQUIRE(PrefillRows(p).size() == 1u);
    };
    auto release_blocker = [](Scheduler& reader) {
        while (SchedulerTestAccess::ResultsInFlight(reader, "blk") > 0) {
            Send(reader, forward::ExtendResult{.request_id = "blk", .tokens = {7}});
        }
        Send(reader, forward::Finish{.request_id = "blk"});
        const ExecutionPlan drain =
            reader.NextExecutionPlan(Scheduler::PlanOptions{.allow_prefill = false, .apply_prefill_watermark = false});
        REQUIRE(PrefillRows(drain).empty());
        for (const auto wb : CacheOpIds<WriteBackBatch>(drain)) {
            Send(reader, cache::WriteBackDone{.op_id = wb});
        }
    };

    // 1a. Ready hold expires and landed Host blocks are evicted -> landing_ready_hold_expired.
    {
        Scheduler reader = make_reader();
        Send(reader, cache::PeerTick{.now_us = 1});
        start_blocker(reader);

        reader.SubmitRequests(
            {RequestSpec{.request_id = "r-exp", .peer_holder = "holder", .tokens = prompt, .max_new_tokens = 1}});
        Plan(reader);
        const auto lookups = reader.TakePeerLookups();
        REQUIRE(lookups.size() == 1u);
        const PeerAnswer ans = AnswerLookup(holder, lookups[0]);
        Send(reader, cache::PeerLookupAnswered{.lease = ans.lease, .num_tokens = ans.num_tokens});
        const ExecutionPlan p_land = Plan(reader);
        REQUIRE(p_land.peer_fetches.size() == 1u);
        Send(reader, cache::PeerFetchDone{.request_id = "r-exp", .num_tokens = p_land.peer_fetches[0].end_tokens});

        // A publication during a DP wait timestamps new holds but must not
        // expire an unrelated reader's existing hold before the regular tick.
        Send(reader, cache::PeerPublicationTime{.now_us = 100});
        CHECK(reader.GetPeerStats().landing_requests == 1u);

        // Expire ready hold and evict landed Host blocks while blocker still occupies the slot.
        Send(reader, cache::PeerTick{.now_us = 100});
        EvictHostTokens(reader, prefix);
        release_blocker(reader);

        const ExecutionPlan admitted = Plan(reader);
        REQUIRE(PrefillRows(admitted) == (std::vector<std::pair<std::string, std::int32_t>>{{"r-exp", 0}}));
        REQUIRE(admitted.peer_local_choices.size() == 1u);
        CHECK(admitted.peer_local_choices[0] ==
              (std::pair<std::string, std::string>{"r-exp", "landing_ready_hold_expired"}));
    }

    // 1b. Ready hold expires, but Host blocks survive -> full reuse, no miss reason.
    {
        Scheduler reader = make_reader();
        Send(reader, cache::PeerTick{.now_us = 1});
        start_blocker(reader);

        reader.SubmitRequests(
            {RequestSpec{.request_id = "r-ok", .peer_holder = "holder", .tokens = prompt, .max_new_tokens = 1}});
        Plan(reader);
        const auto lookups = reader.TakePeerLookups();
        REQUIRE(lookups.size() == 1u);
        const PeerAnswer ans = AnswerLookup(holder, lookups[0]);
        Send(reader, cache::PeerLookupAnswered{.lease = ans.lease, .num_tokens = ans.num_tokens});
        const ExecutionPlan p_land = Plan(reader);
        REQUIRE(p_land.peer_fetches.size() == 1u);
        Send(reader, cache::PeerFetchDone{.request_id = "r-ok", .num_tokens = p_land.peer_fetches[0].end_tokens});

        Send(reader, cache::PeerTick{.now_us = 100});
        release_blocker(reader);

        const ExecutionPlan admitted = Plan(reader);
        REQUIRE(PrefillRows(admitted) == (std::vector<std::pair<std::string, std::int32_t>>{
                                             {"r-ok", static_cast<std::int32_t>(prefix.size())}}));
        CHECK(admitted.peer_local_choices.empty());
    }

    // 2. A landing also depends on already cached Host blocks below the fetched suffix.
    {
        Scheduler reader = make_reader();
        Send(reader, cache::PeerTick{.now_us = 1});
        // Warm the first 2 pages on Host only.
        const std::vector<std::int32_t> local_base(prefix.begin(), prefix.begin() + 2 * kP);
        std::vector<std::int32_t> seed = local_base;
        seed.push_back(555);
        WarmOnHolder(reader, seed);
        REQUIRE(SchedulerTestAccess::Coordinator(reader).ClearDeviceCache());

        start_blocker(reader);

        reader.SubmitRequests(
            {RequestSpec{.request_id = "r-base", .peer_holder = "holder", .tokens = prompt, .max_new_tokens = 1}});
        Plan(reader);
        const auto lookups = reader.TakePeerLookups();
        REQUIRE(lookups.size() == 1u);
        const PeerAnswer ans = AnswerLookup(holder, lookups[0]);
        Send(reader, cache::PeerLookupAnswered{.lease = ans.lease, .num_tokens = ans.num_tokens});
        const ExecutionPlan p_land = Plan(reader);
        REQUIRE(p_land.peer_fetches.size() == 1u);
        CHECK(p_land.peer_fetches[0].begin_tokens == 2 * kP);
        Send(reader, cache::PeerFetchDone{.request_id = "r-base", .num_tokens = p_land.peer_fetches[0].end_tokens});

        auto& coord = SchedulerTestAccess::Coordinator(reader);
        auto first = std::span{local_base}.first(kP);
        const auto hashes = ComputePrefixHashes(std::array{first}, "");
        const auto key = coord.Store().KeysForGroup(hashes, 0).front();
        REQUIRE(coord.Store().LocationOf(*coord.Store().HostPool(), 0, key));
        CHECK_FALSE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coord, key));
        release_blocker(reader);

        const ExecutionPlan admitted = Plan(reader);
        CHECK(PrefillRows(admitted) == (std::vector<std::pair<std::string, std::int32_t>>{{"r-base", 4 * kP}}));
        CHECK(admitted.peer_local_choices.empty());
    }

    // 3. CancelStorageForClear + ClearCache invalidates the landed Host prefix -> landing_cache_cleared.
    {
        Scheduler reader = make_reader();
        Send(reader, cache::PeerTick{.now_us = 1});
        start_blocker(reader);

        reader.SubmitRequests(
            {RequestSpec{.request_id = "r-clr", .peer_holder = "holder", .tokens = prompt, .max_new_tokens = 1}});
        plan_and_ack_wb(reader);
        const auto lookups = reader.TakePeerLookups();
        REQUIRE(lookups.size() == 1u);
        const PeerAnswer ans = AnswerLookup(holder, lookups[0]);
        Send(reader, cache::PeerLookupAnswered{.lease = ans.lease, .num_tokens = ans.num_tokens});
        const ExecutionPlan p_land = plan_and_ack_wb(reader);
        REQUIRE(p_land.peer_fetches.size() == 1u);
        Send(reader, cache::PeerFetchDone{.request_id = "r-clr", .num_tokens = p_land.peer_fetches[0].end_tokens});

        release_blocker(reader);
        reader.CancelStorageForClear();
        REQUIRE(reader.ClearCache());

        const ExecutionPlan admitted = Plan(reader);
        REQUIRE(PrefillRows(admitted) == (std::vector<std::pair<std::string, std::int32_t>>{{"r-clr", 0}}));
        REQUIRE(admitted.peer_local_choices.size() == 1u);
        CHECK(admitted.peer_local_choices[0] ==
              (std::pair<std::string, std::string>{"r-clr", "landing_cache_cleared"}));
    }

    // 3b. Device-only ClearL1Cache leaves Host L2 untouched and must not mask a later
    // Ready hold expiry + eviction as landing_cache_cleared.
    {
        Scheduler reader = make_reader();
        Send(reader, cache::PeerTick{.now_us = 1});
        start_blocker(reader);

        reader.SubmitRequests(
            {RequestSpec{.request_id = "r-l1", .peer_holder = "holder", .tokens = prompt, .max_new_tokens = 1}});
        plan_and_ack_wb(reader);
        const auto lookups = reader.TakePeerLookups();
        REQUIRE(lookups.size() == 1u);
        const PeerAnswer ans = AnswerLookup(holder, lookups[0]);
        Send(reader, cache::PeerLookupAnswered{.lease = ans.lease, .num_tokens = ans.num_tokens});
        const ExecutionPlan p_land = plan_and_ack_wb(reader);
        REQUIRE(p_land.peer_fetches.size() == 1u);
        Send(reader, cache::PeerFetchDone{.request_id = "r-l1", .num_tokens = p_land.peer_fetches[0].end_tokens});

        release_blocker(reader);
        REQUIRE(reader.ClearL1Cache());
        Send(reader, cache::PeerTick{.now_us = 100});
        EvictHostTokens(reader, prefix);

        const ExecutionPlan admitted = Plan(reader);
        REQUIRE(PrefillRows(admitted) == (std::vector<std::pair<std::string, std::int32_t>>{{"r-l1", 0}}));
        REQUIRE(admitted.peer_local_choices.size() == 1u);
        CHECK(admitted.peer_local_choices[0] ==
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
        Send(reader, cache::PeerTick{.now_us = 1});
        start_blocker(reader);

        reader.SubmitRequests(
            {RequestSpec{.request_id = "r-tail", .peer_holder = "holder", .tokens = tail_prompt, .max_new_tokens = 1}});
        plan_and_ack_wb(reader);
        const auto lookups = reader.TakePeerLookups();
        REQUIRE(lookups.size() == 1u);
        const PeerAnswer ans = AnswerLookup(tail_holder, lookups[0]);
        const std::int32_t expected_tail_end = static_cast<std::int32_t>(tail_prefix.size()) + 1;
        REQUIRE(ans.num_tokens == expected_tail_end);
        Send(reader, cache::PeerLookupAnswered{.lease = ans.lease, .num_tokens = ans.num_tokens});
        const ExecutionPlan p_land = plan_and_ack_wb(reader);
        REQUIRE(p_land.peer_fetches.size() == 1u);
        REQUIRE(p_land.peer_fetches[0].end_tokens == expected_tail_end);
        Send(reader, cache::PeerFetchDone{.request_id = "r-tail", .num_tokens = expected_tail_end});

        // Push kMaxTailsPerPrior + 1 distinct 2-token tails under the same prior page hash
        // to displace r-tail's 1-token tail entry from TailTable.
        // Pass tail_prompt (10 tokens) so PrefixHashesForTokens computes both full pages [0..4) and [4..8).
        const auto full_hashes = reader.PrefixHashesForTokens(tail_prompt);
        REQUIRE(full_hashes.size() == 2u);
        const ContentHash prior{full_hashes.back()};
        CacheCoordinator& coord = SchedulerTestAccess::Coordinator(reader);
        for (int i = 0; i <= TailTable::kMaxTailsPerPrior; ++i) {
            const std::vector<std::int32_t> other_tail{900 + i, 1000 + i};
            coord.Evictor().RecordTail(prior,
                                       TailPublication{.tail_tokens = 2, .hash = HashPrefixPage(other_tail, prior)});
        }

        release_blocker(reader);
        const ExecutionPlan early =
            reader.NextExecutionPlan({.allow_prefill = true, .apply_prefill_watermark = true, .max_early_tokens = 1});
        CHECK(early.aborts.empty());
        CHECK(PrefillRows(early).empty());
        AckWriteBacks(reader, early);
        const ExecutionPlan admitted = Plan(reader);
        CHECK(reader.TakePeerLookups().empty());
        REQUIRE(PrefillRows(admitted) == (std::vector<std::pair<std::string, std::int32_t>>{
                                             {"r-tail", static_cast<std::int32_t>(tail_prefix.size())}}));
        REQUIRE(admitted.peer_local_choices.size() == 1u);
        CHECK(admitted.peer_local_choices[0] == (std::pair<std::string, std::string>{"r-tail", "landing_evicted"}));
    }
}

TEST_CASE("PeerSchedulerTest.SettledHolderHintsCanUseTheLocalWindow") {
    for (const std::string holder : {"reader", "missing", "small"}) {
        auto cfg = PeerConfigFor("reader");
        if (holder == "small") cfg.peer_config->min_fetch_tokens = 10 * kP;
        Scheduler reader{cfg};
        const auto prompt = MakeAlignedTokens(3, kP);
        reader.SubmitRequests({RequestSpec{
            .request_id = "r", .admission_id = 7, .peer_holder = holder, .tokens = prompt, .max_new_tokens = 1}});
        const auto budget = static_cast<std::int32_t>(prompt.size());
        CHECK(reader.SoleLocalPrefill(budget, false) == 0u);
        reader.NextExecutionPlan({.allow_prefill = false, .apply_prefill_watermark = true});
        const auto lookups = reader.TakePeerLookups();
        if (holder == "missing") {
            REQUIRE(lookups.size() == 1u);
            CHECK(reader.SoleLocalPrefill(budget, false) == 0u);
            Send(reader, cache::PeerLookupAnswered{.lease = lookups[0].lease, .num_tokens = 0});
        } else {
            CHECK(lookups.empty());
        }
        CHECK(reader.SoleLocalPrefill(budget, false) == 7u);
        CHECK(reader.SolePeerPrefill(budget) == 0u);
    }
}

TEST_CASE("PeerSchedulerTest.EarlyWindowRequiresASingleLiveLandingWithinBudget") {
    for (const bool expire : {false, true}) {
        INFO("expire=" << expire);
        Scheduler holder{PeerConfigFor("holder")};
        auto prompt = MakeAlignedTokens(6, kP);
        WarmOnHolder(holder, prompt);
        prompt.insert(prompt.end(), {901, 902});
        Scheduler reader{PeerConfigFor("reader")};
        Send(reader, cache::PeerTick{.now_us = 1});
        reader.SubmitRequests(
            {RequestSpec{.request_id = "r", .peer_holder = "holder", .tokens = prompt, .max_new_tokens = 1}});
        reader.PreparePrefetch();
        const auto pending = reader.TakePeerLookups();
        REQUIRE(pending.size() == 1u);
        const auto answer = AnswerLookup(holder, pending[0]);
        Send(reader, cache::PeerLookupAnswered{.lease = answer.lease, .num_tokens = answer.num_tokens});
        const auto plan = reader.PreparePrefetch();
        REQUIRE(plan.peer_fetches.size() == 1u);
        const auto end = plan.peer_fetches.front().end_tokens;
        const auto suffix = static_cast<std::int32_t>(prompt.size()) - end;
        CHECK(reader.SolePeerPrefill(suffix) == 0u);
        Send(reader, cache::PeerFetchDone{.request_id = "r", .num_tokens = end});
        const auto id = reader.SolePeerPrefill(suffix);
        REQUIRE(id != 0u);
        CHECK(reader.SolePeerPrefill(suffix - 1) == 0u);
        CHECK(reader.SolePeerPrefill(suffix) == id);
        if (expire) {
            Send(reader, cache::PeerTick{.now_us = 2000});
        } else {
            reader.SubmitRequests({RequestSpec{.request_id = "new", .tokens = prompt, .max_new_tokens = 1}});
        }
        CHECK(reader.SolePeerPrefill(suffix) == 0u);
    }
}

TEST_CASE("PeerLandingReuseMissTest.ColdStartFallbackReportsLandingAdmissionFallback") {
    // 1 Full + 3 State groups with prefix granularity 4 on a 1-State-block
    // reader pool (9 usable Device blocks, matching MaxSingleRequestTokens >=
    // 16). The holder warms an aligned 12-token prefix; claiming that landed
    // 12-token Host prefix + 3 State checkpoints would need 4 KV + 6 State =
    // 10 > 9 usable blocks. Lone cold-start fallback admits r-cold at prefix 0
    // (4 KV + 3 live State = 7 <= 9) with no load-back and records
    // landing_admission_fallback.
    constexpr std::int32_t kColdP = 4;
    auto make_cfg = [&](const std::string& name, std::int32_t device_pages) {
        SchedulerConfig cfg{};
        cfg.prefix_granularity = kColdP;
        cfg.device_allocator.total_pages = device_pages;
        cfg.host_allocator.total_pages = 20;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.max_scheduled_tokens = 16;
        cfg.max_batch_size = 1;
        cfg.max_resident_requests = 1;
        cfg.cache_groups.push_back(CacheGroupConfig{
            .group_id = "full_attention",
            .block_granularity = kColdP,
            .total_pages = device_pages,
            .attn_kind = AttnKind::kFull,
        });
        for (int i = 0; i < 3; ++i) {
            cfg.cache_groups.push_back(CacheGroupConfig{
                .group_id = "state" + std::to_string(i),
                .block_granularity = 0,
                .total_pages = device_pages,
                .attn_kind = AttnKind::kState,
            });
        }
        cfg.peer_config = PeerConfig{.name = name,
                                     .incarnation = 7,
                                     .max_leases = 8,
                                     .lookup_timeout_us = kLookupTimeoutUs,
                                     .min_fetch_tokens = kColdP,
                                     .landing_tier = PeerLandingTier::kHost,
                                     .max_host_landing_bytes = 24,
                                     .host_ready_timeout_us = 1000,
                                     .host_block_bytes = std::vector<std::int64_t>(cfg.cache_groups.size(), 1),
                                     .host_rank_count = 1};
        SetTestSnapshotPool(cfg);
        return WithNoStoreHold(WithHostPackingFromDevice(cfg));
    };

    Scheduler holder{make_cfg("holder", /*device_pages=*/32)};
    const std::vector<std::int32_t> prefix = MakeAlignedTokens(3, kColdP, 200);
    WarmOnHolder(holder, prefix);

    Scheduler reader{make_cfg("reader", /*device_pages=*/10)};
    REQUIRE(reader.MaxSingleRequestTokens() >= 16);
    Send(reader, cache::PeerTick{.now_us = 1});

    std::vector<std::int32_t> prompt = prefix;
    prompt.push_back(777);
    reader.SubmitRequests(
        {RequestSpec{.request_id = "r-cold", .peer_holder = "holder", .tokens = prompt, .max_new_tokens = 3}});
    Plan(reader);
    const auto lookups = reader.TakePeerLookups();
    REQUIRE(lookups.size() == 1u);
    const PeerAnswer ans = AnswerLookup(holder, lookups[0]);
    REQUIRE(ans.num_tokens == static_cast<std::int32_t>(prefix.size()));
    Send(reader, cache::PeerLookupAnswered{.lease = ans.lease, .num_tokens = ans.num_tokens});
    const ExecutionPlan p_land = Plan(reader);
    REQUIRE(p_land.peer_fetches.size() == 1u);
    Send(reader, cache::PeerFetchDone{.request_id = "r-cold", .num_tokens = p_land.peer_fetches[0].end_tokens});

    const ExecutionPlan admitted = Plan(reader);
    CHECK(admitted.aborts.empty());
    {
        INFO("cold-start fallback must not emit a Host load-back");
        CHECK(CacheOpIds<LoadBackBatch>(admitted).empty());
    }
    REQUIRE(PrefillRows(admitted) == (std::vector<std::pair<std::string, std::int32_t>>{{"r-cold", 0}}));
    REQUIRE(admitted.peer_local_choices.size() == 1u);
    CHECK(admitted.peer_local_choices[0] ==
          (std::pair<std::string, std::string>{"r-cold", "landing_admission_fallback"}));
}

TEST_CASE("PeerSchedulerTest.PreparePrefetchAdvancesLandingsAndLookupsWithoutDeviceWork") {
    Scheduler holder{PeerConfigFor("holder")};
    const std::vector<std::int32_t> prefix = MakeAlignedTokens(6, kP);
    WarmOnHolder(holder, prefix);

    Scheduler reader{PeerConfigFor("reader")};
    Send(reader, cache::PeerTick{.now_us = 1});

    std::vector<std::int32_t> prompt = prefix;
    prompt.insert(prompt.end(), {901, 902});

    // Submit r0, dispatch its lookup, and feed back the holder's answer so r0
    // is ready for Host landing when fresh peer requests arrive.
    reader.SubmitRequests(
        {RequestSpec{.request_id = "r0", .peer_holder = "holder", .tokens = prompt, .max_new_tokens = 1}});
    const ExecutionPlan p0 = reader.PreparePrefetch();
    CHECK(p0.Operations().empty());
    CHECK(p0.peer_fetches.empty());
    const auto l0 = reader.TakePeerLookups();
    REQUIRE(l0.size() == 1u);
    CHECK(l0[0].request_id == "r0");

    const PeerAnswer ans = AnswerLookup(holder, l0[0]);
    REQUIRE(ans.num_tokens == static_cast<std::int32_t>(prefix.size()));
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
    CHECK(p1.Operations().empty());
    REQUIRE(p1.peer_fetches.size() == 1u);
    CHECK(p1.peer_fetches[0].request_id == "r0");
    const auto l1 = reader.TakePeerLookups();
    REQUIRE(l1.size() == 3u);
    CHECK(l1[0].request_id == "r1");
    CHECK(l1[1].request_id == "r2");
    CHECK(l1[2].request_id == "r3");
}

TEST_CASE("PeerDiskInterleavingTest.PreparePrefetchPreservesDiskPriorityWithFreeSlotsAndMidSaturationCompletion") {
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
    Send(reader, cache::PeerTick{.now_us = 1});
    const std::vector<std::int32_t> short_prefix(full_prefix.begin(), full_prefix.begin() + 3 * kP);
    const std::vector<std::int32_t> other_disk = MakeAlignedTokens(4, kP, 5000);
    SeedAndCleanToDisk(reader, {{"s1", short_prefix}, {"s2", other_disk}});
    REQUIRE(SchedulerTestAccess::Coordinator(reader).ClearDeviceCache());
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
    REQUIRE(free_disk_ops.size() == 1u);
    CHECK(reader.TakePeerLookups().empty());

    // Deliver StorageTick PAST wait_timeout_us (1 + 10'000) BEFORE DiskDone in
    // the SAME Advance() batch — matching production `advance_head` ordering in
    // facade.cc — WITHOUT calling NextExecutionPlan(). Advance() must apply
    // DiskDone before evaluating prefetch expiry, settling the read into
    // a Ready hold instead of falsely expiring it.
    ExecutionEvent tick_and_done;
    tick_and_done.With(cache::StorageTick{.now_us = 15'000, .allow_forward = true, .allow_storage = true});
    tick_and_done.With(cache::DiskDone{.op_id = free_disk_ops[0].op_id, .success = true});
    reader.Advance(tick_and_done);
    CHECK(reader.GetDiskStats().wait_timeouts == 0u);
    CHECK(reader.GetDiskStats().ready_requests == 1u);

    // Next PreparePrefetch() now queries the peer holder with local_tokens >=
    // short_prefix.size() (extending the Disk base rather than fetching from 0).
    Send(reader, cache::PeerTick{.now_us = 15'000});
    CHECK(reader.PreparePrefetch().peer_fetches.empty());
    const auto l_after = reader.TakePeerLookups();
    REQUIRE(l_after.size() == 1u);
    CHECK(l_after[0].request_id == "r-free");
    CHECK(l_after[0].local_tokens >= static_cast<std::int32_t>(short_prefix.size()));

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
    Send(reader, cache::PeerTick{.now_us = 100'000});
    const auto hog_ops = ExtractDiskOps(reader.PreparePrefetch());
    REQUIRE(hog_ops.size() == 1u);
    // `r-wait` defers peer lookup even with AvailableSlots() > 0 while `hog`'s
    // Disk read occupies all read credits.
    CHECK(reader.TakePeerLookups().empty());

    // `hog`'s Disk read completes and releases its hold mid-saturation; the
    // next PreparePrefetch() claims the freed Disk credits for `r-wait`
    // instead of firing a remote peer lookup.
    Send(reader, cache::DiskDone{.op_id = hog_ops[0].op_id, .success = true});
    Send(reader, cache::StorageDetach{.request_id = "hog"});
    Send(reader, cache::StorageTick{.now_us = 101'000, .allow_forward = true, .allow_storage = true});
    Send(reader, cache::PeerTick{.now_us = 101'000});
    const auto r_wait_ops = ExtractDiskOps(reader.PreparePrefetch());
    REQUIRE(r_wait_ops.size() == 1u);
    CHECK(reader.TakePeerLookups().empty());
}

TEST_CASE("PeerDiskInterleavingTest.PeerDiskWaitUsesPeerClockDeadlineAcrossPollingRounds") {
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
    Send(reader, cache::PeerTick{.now_us = 1});
    const std::vector<std::int32_t> short_prefix(full_prefix.begin(), full_prefix.begin() + 3 * kP);
    const std::vector<std::int32_t> other_disk = MakeAlignedTokens(4, kP, 5000);
    SeedAndCleanToDisk(reader, {{"s1", short_prefix}, {"s2", other_disk}});
    REQUIRE(SchedulerTestAccess::Coordinator(reader).ClearDeviceCache());
    EvictHostTokens(reader, short_prefix);
    EvictHostTokens(reader, other_disk);

    // Occupy the 1 resident slot and exhaust all 4 Disk read credits with `hog`.
    reader.SubmitRequests(
        {RequestSpec{.request_id = "blk", .tokens = MakeAlignedTokens(2, kP, 8000), .max_new_tokens = 4}});
    REQUIRE(PrefillRows(Plan(reader)).size() == 1u);
    std::vector<std::int32_t> hog = other_disk;
    hog.insert(hog.end(), {7001, 7002});
    std::vector<std::int32_t> peer_toks = full_prefix;
    peer_toks.insert(peer_toks.end(), {9001, 9002});
    reader.SubmitRequests(
        {RequestSpec{.request_id = "hog", .tokens = hog, .max_new_tokens = 1},
         RequestSpec{.request_id = "r-peer", .peer_holder = "holder", .tokens = peer_toks, .max_new_tokens = 1}});

    const auto reads_a = ExtractDiskOps(Plan(reader));
    REQUIRE(reads_a.size() == 1u);
    CHECK(reader.TakePeerLookups().empty());

    // Repeated NextExecutionPlan() and PreparePrefetch() calls (e.g. 500 us
    // async_complete polling rounds) must not prematurely expire the Disk wait
    // before peer_now_us_ reaches the 10 ms deadline.
    for (int round = 1; round <= 10; ++round) {
        Send(reader, cache::PeerTick{.now_us = 1 + round * 500});
        Plan(reader);
        {
            INFO("NextExecutionPlan expired disk wait early on round " << round);
            CHECK(reader.TakePeerLookups().empty());
        }
        const ExecutionPlan pref = reader.PreparePrefetch();
        CHECK(pref.peer_fetches.empty());
        {
            INFO("PreparePrefetch expired disk wait early on round " << round);
            CHECK(reader.TakePeerLookups().empty());
        }
    }

    // Once peer_now_us_ reaches the deadline (1 + 10'000 = 10'001),
    // PreparePrefetch proceeds to query the peer holder cleanly.
    Send(reader, cache::PeerTick{.now_us = 10'001});
    const ExecutionPlan expired = reader.PreparePrefetch();
    CHECK(expired.peer_fetches.empty());
    const auto lookups = reader.TakePeerLookups();
    REQUIRE(lookups.size() == 1u);
    CHECK(lookups[0].request_id == "r-peer");
}

}  // namespace
}  // namespace tokenspeed::test
