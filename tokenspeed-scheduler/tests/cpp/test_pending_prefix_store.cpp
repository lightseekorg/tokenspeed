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

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "cache/coordinator/cache_coordinator.h"
#include "cache/coordinator/cache_store.h"
#include "cache/prefix/prefix_mutation.h"
#include "integration_test_helper.h"

namespace tokenspeed::test {
namespace {

class PendingPrefixStoreTest : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig config = SchedulerTestSuite::MakeConfig();
        config.prefix_granularity = 4;
        // Eight usable blocks: pressure's 23-token prompt holds six and the
        // copy-in block of its prompt end, so it evicts one of seed's two
        // cached pages; the startup bound charges a tail handover beside it.
        config.device_allocator.total_pages = 9;
        config.host_allocator.total_pages = 65;
        config.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
        config.cache_groups.front().block_granularity = 4;
        config.cache_groups.front().total_pages = 9;
        SetTestSnapshotPool(config);
        return config;
    }

    ExecutionPlan StartSeedEviction() {
        Submit(RequestSpec{.request_id = "seed", .tokens = MakeTokens(8), .max_new_tokens = 1});
        const ExecutionPlan seed = PlanOnce();
        CHECK(FindForwardBatch(seed) != nullptr);
        SendForwardDone("seed", {900});
        SendFinish("seed");

        Submit(RequestSpec{.request_id = "pressure", .tokens = MakeTokens(23, 101), .max_new_tokens = 1});
        ExecutionPlan pressure = PlanOnce();
        CHECK(FindForwardBatch(pressure) != nullptr);
        CHECK_FALSE(ExtractCacheOpsOfKind<WriteBackBatch>(pressure).empty());
        SendForwardDone("pressure", {900});
        SendFinish("pressure");
        return pressure;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<PendingPrefixStoreTest>,
                 "PendingPrefixStoreTest.WaitsForItsCopyWhileAnUnrelatedPromptRuns") {
    const ExecutionPlan store = StartSeedEviction();
    Submit({RequestSpec{.request_id = "hit", .tokens = MakeTokens(9), .max_new_tokens = 1},
            RequestSpec{.request_id = "other", .tokens = MakeTokens(4, 501), .max_new_tokens = 1}});
    const ExecutionPlan waiting = PlanOnce();
    const ForwardBatch* other = FindForwardBatch(waiting);
    REQUIRE(other != nullptr);
    CHECK(other->request_ids == std::vector<std::string>{"other"});
    CHECK(waiting.aborts.empty());
    CHECK(scheduler_->RetractedSize() == 0u);
    SendForwardDone("other", {900});
    SendFinish("other");

    AckWriteBacks(waiting);
    AckWriteBacks(store);
    const ExecutionPlan resumed = PlanOnce();
    const ForwardBatch* hit = FindForwardBatch(resumed);
    REQUIRE(hit != nullptr);
    REQUIRE(hit->request_ids == std::vector<std::string>{"hit"});
    CHECK(hit->extend_prefix_lens == std::vector<std::int32_t>{8});
    CHECK_FALSE(ExtractCacheOpsOfKind<LoadBackBatch>(resumed).empty());
}

TEST_CASE_METHOD(scheduler_test::Prepared<PendingPrefixStoreTest>,
                 "PendingPrefixStoreTest.AnUnrelatedCopyDoesNotDelayAdmission") {
    const ExecutionPlan store = StartSeedEviction();
    Submit(RequestSpec{.request_id = "other", .tokens = MakeTokens(9, 501), .max_new_tokens = 1});
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(plan);
    REQUIRE(batch != nullptr);
    CHECK(batch->request_ids == std::vector<std::string>{"other"});
    CHECK(batch->extend_prefix_lens == std::vector<std::int32_t>{0});
    AckWriteBacks(store);
}

TEST_CASE_METHOD(scheduler_test::Prepared<PendingPrefixStoreTest>,
                 "PendingPrefixStoreTest.ARequestThatForbidsReuseDoesNotWaitForItsCopy") {
    const ExecutionPlan store = StartSeedEviction();
    RequestSpec request{.request_id = "uncached", .tokens = MakeTokens(9), .max_new_tokens = 1};
    request.max_cached_prefix_tokens = 0;
    Submit(request);
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(plan);
    REQUIRE(batch != nullptr);
    CHECK(batch->request_ids == std::vector<std::string>{"uncached"});
    CHECK(batch->extend_prefix_lens == std::vector<std::int32_t>{0});
    AckWriteBacks(store);
}

// A prior branch leaves a longer checkpoint beside the one hit will reuse.
// Pressure evicts both in its admission; later prompts in that same plan
// must see the recorded store before the plan drains it into a copy command.
// The pool fits hit beside pressure exactly once the store lands: the
// branch's last page is the cache hit may still evict, for the copy-in block
// of its prompt end at 9.
class SamePlanPrefixStoreTest : public PendingPrefixStoreTest {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig config = PendingPrefixStoreTest::MakeConfig();
        config.device_allocator.total_pages = 24;
        config.cache_groups.front().total_pages = 24;
        config.cache_groups.push_back(CacheGroupConfig{
            .group_id = "state", .block_granularity = 0, .total_pages = 24, .attn_kind = AttnKind::kState});
        SetTestSnapshotPool(config);
        return config;
    }

    void SeedBranches() {
        for (const auto& [id, length] :
             std::vector<std::pair<std::string, std::int32_t>>{{"seed", 8}, {"branch", 20}}) {
            Submit(RequestSpec{.request_id = id, .tokens = MakeTokens(length), .max_new_tokens = 1});
            const ExecutionPlan plan = PlanOnce();
            const ForwardBatch* batch = FindForwardBatch(plan);
            REQUIRE(batch != nullptr);
            REQUIRE(batch->request_ids == std::vector<std::string>{id});
            REQUIRE(batch->extend_prefix_lens.at(0) + batch->input_lengths.at(0) == length);
            AckWriteBacks(plan);
            SendForwardDone(id, {900});
            SendFinish(id);
        }
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<SamePlanPrefixStoreTest>,
                 "SamePlanPrefixStoreTest.WaitsForAnEarlierAdmissionInTheSamePlan") {
    SeedBranches();
    Submit({RequestSpec{.request_id = "pressure", .tokens = MakeTokens(60, 101), .max_new_tokens = 1},
            RequestSpec{.request_id = "hit", .tokens = MakeTokens(9), .max_new_tokens = 1},
            RequestSpec{.request_id = "other", .tokens = MakeTokens(4, 501), .max_new_tokens = 1}});
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(plan);
    REQUIRE(batch != nullptr);
    REQUIRE(batch->request_ids == (std::vector<std::string>{"pressure", "other"}));
    CHECK_FALSE(ExtractCacheOpsOfKind<WriteBackBatch>(plan).empty());
    CHECK(plan.aborts.empty());
    CHECK(scheduler_->RetractedSize() == 0u);
    // Only the copy changes hit visibility. Keep pressure's allocation alive.
    AckWriteBacks(plan);
    SendForwardDone("pressure", {900});
    SendForwardDone("other", {900});
    SendFinish("other");
    const ExecutionPlan resumed = PlanOnce();
    const ForwardBatch* hit = FindForwardBatch(resumed);
    REQUIRE(hit != nullptr);
    REQUIRE(hit->NumExtends() >= 1u);
    CHECK(hit->request_ids.front() == "hit");
    CHECK(hit->extend_prefix_lens.front() == 8);
    CHECK_FALSE(ExtractCacheOpsOfKind<LoadBackBatch>(resumed).empty());
}

TEST_CASE_METHOD(scheduler_test::Prepared<SamePlanPrefixStoreTest>,
                 "SamePlanPrefixStoreTest.ARecordedStoreDoesNotDelayAPromptThatForbidsReuse") {
    SeedBranches();
    RequestSpec uncached{.request_id = "uncached", .tokens = MakeTokens(9), .max_new_tokens = 1};
    uncached.max_cached_prefix_tokens = 0;
    Submit({RequestSpec{.request_id = "pressure", .tokens = MakeTokens(60, 101), .max_new_tokens = 1}, uncached});
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(plan);
    REQUIRE(batch != nullptr);
    CHECK(batch->request_ids == (std::vector<std::string>{"pressure", "uncached"}));
    CHECK(batch->extend_prefix_lens == (std::vector<std::int32_t>{0, 0}));
    CHECK_FALSE(ExtractCacheOpsOfKind<WriteBackBatch>(plan).empty());
}

// Write-through streaming with a Host store hold
// (SchedulerConfig::host_store_hold_max_plans): a decode-only plan carries no
// pinned Host store; the stores wait in the scheduler until a plan that has
// an extend, other cache work or no forward, a gate they refuse, or a cap
// emits them all at once.
class HostStoreHoldTest : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig config = SchedulerTestSuite::MakeConfig();
        config.host_store_hold_max_plans = hold_plans_;
        config.host_store_hold_max_blocks = hold_blocks_;
        return config;
    }

    void Rebuild(std::int32_t plans, std::int32_t blocks) {
        hold_plans_ = plans;
        hold_blocks_ = blocks;
        SetUp();
    }

    static std::vector<std::uint32_t> WriteBackIds(const ExecutionPlan& plan) {
        std::vector<std::uint32_t> ids;
        for (const CacheOperation& op : ExtractCacheOpsOfKind<WriteBackBatch>(plan)) {
            const auto& batch = std::get<WriteBackBatch>(op);
            ids.insert(ids.end(), batch.op_ids.begin(), batch.op_ids.end());
        }
        return ids;
    }

    // Plans once; every request the plan forwards gets a token back.
    ExecutionPlan Step() {
        ExecutionPlan plan = PlanOnce();
        if (const ForwardBatch* batch = FindForwardBatch(plan)) {
            for (const std::string& id : batch->request_ids) {
                SendForwardDone(id, {next_token_++});
            }
        }
        return plan;
    }

    // `id` prefilled 2 pages and its first decode, which starts the pinned
    // store of its prompt pages, ran: that store is held.
    void StartHeldDecode(const std::string& id) {
        Submit(RequestSpec{.request_id = id, .tokens = MakeTokens(4), .max_new_tokens = 32});
        const ExecutionPlan prefill = Step();
        REQUIRE(WriteBackIds(prefill).empty());
        const ExecutionPlan first_decode = Step();
        REQUIRE(FindForwardBatch(first_decode)->request_ids == std::vector<std::string>{id});
        {
            INFO("a decode-only plan holds the store it started");
            REQUIRE(WriteBackIds(first_decode).empty());
        }
        REQUIRE(scheduler_->HasUnplannedWriteBacks());
    }

    std::int32_t hold_plans_{4};
    std::int32_t hold_blocks_{64};
    std::int32_t next_token_{900};
};

TEST_CASE_METHOD(scheduler_test::Prepared<HostStoreHoldTest>,
                 "HostStoreHoldTest.DecodePlansHoldTheStoreUntilItsAgeCap") {
    StartHeldDecode("a");  // the store started in this plan: age 0
    for (std::int32_t age = 1; age < hold_plans_; ++age) {
        const ExecutionPlan decode = Step();
        REQUIRE(FindForwardBatch(decode) != nullptr);
        {
            INFO("age " << age);
            CHECK(WriteBackIds(decode).empty());
        }
        CHECK(scheduler_->HasUnplannedWriteBacks());
    }
    const ExecutionPlan capped = Step();
    REQUIRE(FindForwardBatch(capped) != nullptr);
    const std::vector<CacheOperation> stores = ExtractCacheOpsOfKind<WriteBackBatch>(capped);
    {
        INFO("the plan at the age cap emits every held store in one batch");
        REQUIRE(stores.size() == 1u);
    }
    const auto& batch = std::get<WriteBackBatch>(stores.front());
    CHECK_FALSE(batch.op_ids.empty());
    CHECK(std::ranges::all_of(batch.source_pinned, [](bool pinned) { return pinned; }));
    CHECK_FALSE(scheduler_->HasUnplannedWriteBacks());
}

TEST_CASE_METHOD(scheduler_test::Prepared<HostStoreHoldTest>, "HostStoreHoldTest.AnExtendEmitsTheHeldStores") {
    StartHeldDecode("a");
    Submit(RequestSpec{.request_id = "x", .tokens = MakeTokens(4, 501), .max_new_tokens = 4});
    const ExecutionPlan extend = Step();
    REQUIRE(FindForwardBatch(extend)->NumExtends() >= 1u);
    CHECK_FALSE(WriteBackIds(extend).empty());
    CHECK_FALSE(scheduler_->HasUnplannedWriteBacks());
}

TEST_CASE_METHOD(scheduler_test::Prepared<HostStoreHoldTest>,
                 "HostStoreHoldTest.APlanWithoutAForwardEmitsTheHeldStores") {
    StartHeldDecode("a");
    SendFinish("a");
    CHECK(scheduler_->HasUnplannedWriteBacks());
    const ExecutionPlan idle = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(idle);
    CHECK((batch == nullptr || batch->empty()));
    {
        INFO("the prompt store and the finish store go out");
        CHECK_FALSE(WriteBackIds(idle).empty());
    }
    CHECK_FALSE(scheduler_->HasUnplannedWriteBacks());
}

TEST_CASE_METHOD(scheduler_test::Prepared<HostStoreHoldTest>, "HostStoreHoldTest.AFrozenRoundEmitsTheHeldStores") {
    StartHeldDecode("a");
    ExecutionEvent freeze;
    freeze.With(cache::StorageTick{.now_us = 1, .allow_forward = false, .allow_storage = false});
    scheduler_->Advance(std::move(freeze));
    const ExecutionPlan frozen = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(frozen);
    CHECK((batch == nullptr || batch->empty()));
    CHECK_FALSE(WriteBackIds(frozen).empty());
    CHECK_FALSE(scheduler_->HasUnplannedWriteBacks());
}

TEST_CASE_METHOD(scheduler_test::Prepared<HostStoreHoldTest>, "HostStoreHoldTest.AFinishStoreWaitsBesideADecode") {
    Submit({RequestSpec{.request_id = "a", .tokens = MakeTokens(4), .max_new_tokens = 8},
            RequestSpec{.request_id = "b", .tokens = MakeTokens(4, 301), .max_new_tokens = 8}});
    REQUIRE(FindForwardBatch(Step())->NumExtends() == 2u);
    {
        INFO("both decode: their prompt stores wait");
        REQUIRE(WriteBackIds(Step()).empty());
    }
    SendFinish("a");
    CHECK(scheduler_->HasUnplannedWriteBacks());
    const ExecutionPlan decode = Step();
    REQUIRE(FindForwardBatch(decode)->request_ids == std::vector<std::string>{"b"});
    {
        INFO("b's decode-only plan holds a's finish store too");
        CHECK(WriteBackIds(decode).empty());
    }
    SendFinish("b");
    const ExecutionPlan idle = PlanOnce();
    {
        INFO("nothing to forward: every held store goes out");
        CHECK_FALSE(WriteBackIds(idle).empty());
    }
    CHECK_FALSE(scheduler_->HasUnplannedWriteBacks());
}

TEST_CASE_METHOD(scheduler_test::Prepared<HostStoreHoldTest>, "HostStoreHoldTest.TheBlockCapEmitsAtOnce") {
    Rebuild(/*plans=*/64, /*blocks=*/1);
    Submit(RequestSpec{.request_id = "a", .tokens = MakeTokens(4), .max_new_tokens = 32});
    REQUIRE(WriteBackIds(Step()).empty());
    const ExecutionPlan first_decode = Step();
    {
        INFO("the prompt store alone reaches the block cap");
        CHECK_FALSE(WriteBackIds(first_decode).empty());
    }
    CHECK_FALSE(scheduler_->HasUnplannedWriteBacks());
}

// A forced retraction's plan carries the victim's image (a snapshot store and
// a stream-ordered Host leg) and every held store with it: the image may pin
// a held store's Host blocks and waits for its ACK.
class HostStoreHoldRetractionTest : public HostStoreHoldTest {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig config = HostStoreHoldTest::MakeConfig();
        config.debug_force_retraction_interval = 4;
        return config;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<HostStoreHoldRetractionTest>,
                 "HostStoreHoldRetractionTest.ARetractionPlanEmitsTheHeldStores") {
    hold_plans_ = 16;
    SetUp();
    StartHeldDecode("a");                 // plans 1 and 2
    const ExecutionPlan decode = Step();  // plan 3
    CHECK(WriteBackIds(decode).empty());
    const ExecutionPlan retraction = PlanOnce();  // plan 4: the knob retracts a
    REQUIRE(scheduler_->RetractedSize() == 1u);
    CHECK_FALSE(ExtractCacheOpsOfKind<SnapshotStoreBatch>(retraction).empty());
    CHECK_FALSE(WriteBackIds(retraction).empty());
    CHECK_FALSE(scheduler_->HasUnplannedWriteBacks());
}

// Holding moves only when a pinned store goes out: over one trace -- two
// decodes that publish pages as they go and finish, a late prompt -- the
// hold emits the same ops with the same transfers as emitting at once, never
// earlier, and both caps 0 never holds anything.
TEST_CASE_METHOD(scheduler_test::Prepared<HostStoreHoldTest>,
                 "HostStoreHoldTest.HoldingDelaysTheSameOpsAndZeroCapsHoldNothing") {
    struct Emission {
        std::size_t plan;
        std::vector<std::uint32_t> groups;
        std::vector<std::int32_t> sources;
        std::vector<std::int32_t> destinations;
    };
    const auto run = [&](std::int32_t plans, std::int32_t blocks) {
        Rebuild(plans, blocks);
        next_token_ = 900;
        std::map<std::uint32_t, Emission> emitted;
        const auto record = [&](std::size_t index, const ExecutionPlan& plan) {
            for (const CacheOperation& op : ExtractCacheOpsOfKind<WriteBackBatch>(plan)) {
                const auto& batch = std::get<WriteBackBatch>(op);
                for (std::size_t i = 0; i < batch.op_ids.size(); ++i) {
                    CHECK(emitted
                              .emplace(batch.op_ids[i],
                                       Emission{index, batch.group_ids[i], batch.src_pages[i], batch.dst_pages[i]})
                              .second);
                }
            }
            if (plans == 0) {
                {
                    INFO("plan " << index);
                    CHECK_FALSE(scheduler_->HasUnplannedWriteBacks());
                }
            }
            AckWriteBacks(plan);
        };
        Submit({RequestSpec{.request_id = "a", .tokens = MakeTokens(4), .max_new_tokens = 8},
                RequestSpec{.request_id = "b", .tokens = MakeTokens(6, 301), .max_new_tokens = 12}});
        std::size_t index = 0;
        for (; index < 16; ++index) {
            if (index == 6) {
                SendFinish("a");
            }
            if (index == 8) {
                Submit(RequestSpec{.request_id = "c", .tokens = MakeTokens(4, 601), .max_new_tokens = 8});
            }
            if (index == 12) {
                SendFinish("b");
            }
            record(index, Step());
        }
        SendFinish("c");
        record(index, PlanOnce());
        CHECK_FALSE(scheduler_->HasUnplannedWriteBacks());
        return emitted;
    };
    const std::map<std::uint32_t, Emission> at_once = run(0, 0);
    const std::map<std::uint32_t, Emission> held = run(4, 64);
    REQUIRE_FALSE(at_once.empty());
    REQUIRE(held.size() == at_once.size());
    bool any_later = false;
    for (const auto& [op_id, emission] : at_once) {
        const auto found = held.find(op_id);
        {
            INFO("op " << op_id);
            REQUIRE(found != held.end());
        }
        CHECK(found->second.groups == emission.groups);
        CHECK(found->second.sources == emission.sources);
        CHECK(found->second.destinations == emission.destinations);
        {
            INFO("op " << op_id);
            CHECK(found->second.plan >= emission.plan);
        }
        {
            INFO("op " << op_id);
            CHECK(found->second.plan <= emission.plan + static_cast<std::size_t>(hold_plans_));
        }
        any_later |= found->second.plan > emission.plan;
    }
    {
        INFO("the trace's decode-only plans held something");
        CHECK(any_later);
    }
}

// A capacity-blocked round emits every held store, including those it starts
// after its build, whatever it decides: the
// held stores pin the pages the blocked admission waits for, and the gate
// that waits for pinned stores returns early in most such rounds (here: the
// waiting prompt v is blocked while every decode is scheduled, so no resident
// is offered). Two decodes and a waiting prompt v on 12 usable blocks in two
// groups: w stops at its next page, d1 decodes until it needs one too, and the
// round where neither fits retracts d1.
class HostStoreHoldCapacityTest : public HostStoreHoldTest {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = HostStoreHoldTest::MakeConfig();
        cfg.device_allocator.total_pages = 13;
        cfg.host_allocator.total_pages = 16;
        cfg.cache_groups.clear();
        for (const char* group_id : {"full_a", "full_b"}) {
            cfg.cache_groups.push_back(CacheGroupConfig{
                .group_id = group_id,
                .block_granularity = cfg.prefix_granularity,
                .total_pages = cfg.device_allocator.total_pages,
                .attn_kind = AttnKind::kFull,
            });
        }
        SetTestSnapshotPool(cfg);
        return cfg;
    }

    // Plans until the first retraction (at most 12 plans), acknowledging every
    // store as soon as a plan carries it; returns the plans.
    std::vector<ExecutionPlan> RunUntilRetraction() {
        Submit({RequestSpec{.request_id = "d1", .tokens = MakeTokens(2), .max_new_tokens = 6},
                RequestSpec{.request_id = "v", .tokens = MakeTokens(4, 301), .max_new_tokens = 4},
                RequestSpec{.request_id = "w", .tokens = MakeTokens(2, 601), .max_new_tokens = 2}});
        std::vector<ExecutionPlan> plans;
        while (plans.size() < 12 && scheduler_->RetractedSize() == 0) {
            plans.push_back(Step());
            AckWriteBacks(plans.back());
        }
        return plans;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<HostStoreHoldCapacityTest>,
                 "HostStoreHoldCapacityTest.ACapacityBlockedDecodePlanEmitsTheHeldStores") {
    Rebuild(/*plans=*/0, /*blocks=*/0);
    const std::vector<ExecutionPlan> at_once = RunUntilRetraction();
    {
        INFO("the scenario retracts without a hold");
        REQUIRE(scheduler_->RetractedSize() == 1u);
    }

    Rebuild(/*plans=*/16, /*blocks=*/64);
    const std::vector<ExecutionPlan> held = RunUntilRetraction();
    {
        INFO("the hold does not stall the retraction");
        REQUIRE(scheduler_->RetractedSize() == 1u);
    }
    {
        INFO("the retraction comes in the same plan as without the hold");
        REQUIRE(held.size() == at_once.size());
    }
    REQUIRE(held.size() >= 3u);
    for (std::size_t index = 0; index < held.size(); ++index) {
        {
            INFO("plan " << index << " emits what it emits without the hold");
            CHECK(WriteBackIds(held[index]).size() == WriteBackIds(at_once[index]).size());
        }
    }
    // v's admission is blocked for capacity from the first plan on. Plan 1,
    // the decodes' first plan, starts their prompt stores after its build
    // queue was sampled; being capacity-blocked, it emits them beside its
    // decode all the same.
    const ExecutionPlan& blocked = held[1];
    const ForwardBatch* decode = FindForwardBatch(blocked);
    REQUIRE(decode != nullptr);
    CHECK(decode->request_ids == (std::vector<std::string>{"d1", "w"}));
    {
        INFO("a decode-only plan");
        CHECK(decode->NumExtends() == 0u);
    }
    CHECK(ExtractCacheOpsOfKind<SnapshotStoreBatch>(blocked).empty());
    {
        INFO("the capacity-blocked plan emits the held stores");
        CHECK_FALSE(WriteBackIds(blocked).empty());
    }
    CHECK_FALSE(ExtractCacheOpsOfKind<SnapshotStoreBatch>(held.back()).empty());
}

// A finish's store pins the finished request's pages until its ACK. A
// prompt that needs those pages is blocked for capacity in the next plan,
// while the other resident decodes and nobody can be offered as a victim:
// the plan emits the held stores beside that decode, so the prompt is
// admitted in the plan after, as it is when every store goes out at once.
// a (6 tokens) and b (4 tokens) decode on 10 usable pages; a finishes and c
// (8 tokens) arrives.
class HostStoreHoldFinishTest : public HostStoreHoldTest {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = HostStoreHoldTest::MakeConfig();
        cfg.device_allocator.total_pages = 11;
        cfg.cache_groups.front().total_pages = cfg.device_allocator.total_pages;
        return cfg;
    }

    static constexpr std::size_t kFinishPlan = 3;

    // Plans until c's prefill is scheduled (at most 8 plans), acknowledging
    // every store as soon as a plan carries it; returns the plans.
    std::vector<ExecutionPlan> RunUntilAdmitted() {
        Submit({RequestSpec{.request_id = "a", .tokens = MakeTokens(6), .max_new_tokens = 4},
                RequestSpec{.request_id = "b", .tokens = MakeTokens(4, 301), .max_new_tokens = 6}});
        std::vector<ExecutionPlan> plans;
        const auto admitted = [&] {
            const ForwardBatch* batch = plans.empty() ? nullptr : FindForwardBatch(plans.back());
            return batch != nullptr && std::ranges::find(batch->request_ids, "c") != batch->request_ids.end();
        };
        while (plans.size() < 8 && !admitted()) {
            if (plans.size() == kFinishPlan) {
                SendFinish("a");
                Submit(RequestSpec{.request_id = "c", .tokens = MakeTokens(8, 601), .max_new_tokens = 2});
            }
            plans.push_back(Step());
            AckWriteBacks(plans.back());
        }
        return plans;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<HostStoreHoldFinishTest>,
                 "HostStoreHoldFinishTest.APromptBlockedByAHeldFinishStoreIsAdmittedTheNextPlan") {
    Rebuild(/*plans=*/0, /*blocks=*/0);
    const std::vector<ExecutionPlan> at_once = RunUntilAdmitted();
    {
        INFO("without a hold, c waits one plan for the finish store's ACK");
        REQUIRE(at_once.size() == kFinishPlan + 2);
    }

    Rebuild(/*plans=*/16, /*blocks=*/64);
    const std::vector<ExecutionPlan> held = RunUntilAdmitted();
    {
        INFO("the hold delays c's admission by no plan");
        REQUIRE(held.size() == at_once.size());
    }
    for (std::size_t index = 1; index < kFinishPlan; ++index) {
        {
            INFO("decode-only plan " << index << " holds the prompt stores");
            CHECK(WriteBackIds(held[index]).empty());
        }
    }
    const ExecutionPlan& blocked = held[kFinishPlan];
    const ForwardBatch* decode = FindForwardBatch(blocked);
    REQUIRE(decode != nullptr);
    CHECK(decode->request_ids == std::vector<std::string>{"b"});
    {
        INFO("c is blocked: a decode-only plan");
        CHECK(decode->NumExtends() == 0u);
    }
    {
        INFO("the capacity-blocked plan emits the finish store");
        CHECK_FALSE(WriteBackIds(blocked).empty());
    }
    CHECK_FALSE(scheduler_->HasUnplannedWriteBacks());
}

// A retracted request whose image landed waits for Device pages like a
// blocked prompt: when a finish store the scheduler holds pins the pages it
// needs, the restore's plan emits the held stores beside the decode, so the
// restore runs in the plan after, as it does when every store goes out at
// once. No prompt waits then, so no capacity blocker emits them. r and a
// decode on 12 usable pages; the knob retracts r in plan 5, whose pages go to
// the waiting prompt b; r's image lands at once and waits; a finishes before
// plan 8, its finish store pinning half of the pages r needs.
class HostStoreHoldReadmissionTest : public HostStoreHoldTest {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = HostStoreHoldTest::MakeConfig();
        cfg.device_allocator.total_pages = 13;
        cfg.cache_groups.front().total_pages = cfg.device_allocator.total_pages;
        cfg.debug_force_retraction_interval = 6;
        SetTestSnapshotPool(cfg);
        return cfg;
    }

    static constexpr std::size_t kRetractionPlan = 5;
    static constexpr std::size_t kFinishPlan = 8;

    // Plans until r's restore is scheduled (at most 11 plans, before the knob
    // arms again), acknowledging every store and restore as soon as a plan
    // carries it; returns the plans.
    std::vector<ExecutionPlan> RunUntilRestored() {
        Submit({RequestSpec{.request_id = "r", .tokens = MakeTokens(4), .max_new_tokens = 8},
                RequestSpec{.request_id = "a", .tokens = MakeTokens(4, 301), .max_new_tokens = 8},
                RequestSpec{.request_id = "b", .tokens = MakeTokens(4, 601), .max_new_tokens = 8}});
        std::vector<ExecutionPlan> plans;
        const auto restored = [&] {
            return !plans.empty() && !ExtractCacheOpsOfKind<SnapshotRestoreBatch>(plans.back()).empty();
        };
        while (plans.size() < 11 && !restored()) {
            if (plans.size() == kFinishPlan) {
                SendFinish("a");
            }
            plans.push_back(Step());
            AckImageStores(plans.back());
            AckRestores(plans.back());
        }
        return plans;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<HostStoreHoldReadmissionTest>,
                 "HostStoreHoldReadmissionTest.ARestoreBlockedByAHeldFinishStoreRunsTheNextPlan") {
    Rebuild(/*plans=*/0, /*blocks=*/0);
    const std::vector<ExecutionPlan> at_once = RunUntilRestored();
    {
        INFO("r is retracted");
        REQUIRE_FALSE(ExtractCacheOpsOfKind<SnapshotStoreBatch>(at_once[kRetractionPlan]).empty());
    }
    {
        INFO("without a hold, r waits one plan for the finish store's ACK");
        REQUIRE(at_once.size() == kFinishPlan + 2);
    }

    Rebuild(/*plans=*/16, /*blocks=*/64);
    const std::vector<ExecutionPlan> held = RunUntilRestored();
    {
        INFO("the hold delays r's restore by no plan");
        REQUIRE(held.size() == at_once.size());
    }
    const ExecutionPlan& blocked = held[kFinishPlan];
    const ForwardBatch* decode = FindForwardBatch(blocked);
    REQUIRE(decode != nullptr);
    CHECK(decode->request_ids == std::vector<std::string>{"b"});
    {
        INFO("a decode-only plan");
        CHECK(decode->NumExtends() == 0u);
    }
    {
        INFO("r's restore waits for pages");
        CHECK(ExtractCacheOpsOfKind<SnapshotRestoreBatch>(blocked).empty());
    }
    {
        INFO("the plan whose restore is blocked emits the finish store");
        CHECK_FALSE(WriteBackIds(blocked).empty());
    }
    CHECK_FALSE(scheduler_->HasUnplannedWriteBacks());
}

struct RecordingPrefixMutationSink final : PrefixMutationSink {
    void Emit(PrefixMutationEvent event) noexcept override { events.push_back(std::move(event)); }
    std::vector<PrefixMutationEvent> events;
};

struct StandaloneStoreFixture {
    static constexpr std::int32_t kGrain = 4;

    BlockPool device{8, {1, 1}};
    BlockPool host{8, {1, 1}};
    CacheStore store;

    StandaloneStoreFixture() : store{makeStore()} {}

    CacheStore makeStore() {
        const std::array<CacheGroupSpec, 2> specs{{
            CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kGrain},
            CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        }};
        std::vector<CacheGroup> groups;
        groups.reserve(specs.size());
        for (std::size_t i = 0; i < specs.size(); ++i) {
            auto allocator = std::make_unique<GroupAllocator>(specs[i].cache_blocks_per_lcm_block,
                                                              static_cast<std::uint32_t>(i), specs[i].shard_count, 0);
            groups.emplace_back(specs[i], std::move(allocator), MakePrefixMatcher(specs[i]));
        }
        return CacheStore{std::move(groups),
                          kGrain,
                          device,
                          &host,
                          /*disk_pool=*/nullptr,
                          /*snapshot_pool=*/nullptr,
                          /*write_back_evictions=*/true,
                          /*checkpoint_retention_enabled=*/false,
                          /*checkpoint_retention_leaf_distance=*/0,
                          /*use_pinned_entry_bound=*/true};
    }

    BoundaryTree::Hold LinkPage(const std::string& page_hash) {
        CompletedPages completed;
        completed.prefix_hashes = std::span<const std::string>{&page_hash, 1};
        completed.first_new_prefix_page = 0;
        return store.Boundaries().LinkPublication(completed);
    }
};

TEST_CASE("PendingPrefixStoreTest.PendingHostStoreMoveResetAndSelfAssignment") {
    StandaloneStoreFixture fixture;
    const std::string hash_a(64, 'a');
    const std::string hash_b(64, 'b');
    const BoundaryTree::Hold link_a = fixture.LinkPage(hash_a);
    const BoundaryTree::Hold link_b = fixture.LinkPage(hash_b);
    const CacheKey key_a{.group_id = 0, .content_hash = ContentHash{hash_a}, .page_offset = 0};
    const CacheKey key_b{.group_id = 0, .content_hash = ContentHash{hash_b}, .page_offset = 0};

    // Default-constructed guard is empty and resetting it is a no-op.
    CacheStore::PendingHostStore empty;
    CHECK_FALSE(static_cast<bool>(empty));
    empty.reset();
    CHECK(fixture.store.PendingHostKeys().empty());
    CHECK(fixture.store.PendingHostKeySettlements() == 0u);

    // Move construction transfers ownership without releasing or settling.
    CacheStore::PendingHostStore first = fixture.store.HoldPendingHostStore(link_a.node(), key_a, /*reserved=*/false);
    REQUIRE(static_cast<bool>(first));
    CHECK(&first.node() == &link_a.node());
    CHECK(first.key() == key_a);
    CHECK(link_a.node().PendingHostStores() == 1);
    CHECK(fixture.store.PendingHostKeys().contains(key_a));

    CacheStore::PendingHostStore moved{std::move(first)};
    // NOLINTNEXTLINE(bugprone-use-after-move): checks the moved-from state
    CHECK_FALSE(static_cast<bool>(first));
    REQUIRE(static_cast<bool>(moved));
    CHECK(&moved.node() == &link_a.node());
    CHECK(moved.key() == key_a);
    first.reset();  // resetting moved-from guard is a no-op
    CHECK(link_a.node().PendingHostStores() == 1);
    CHECK(fixture.store.PendingHostKeys().contains(key_a));
    CHECK(fixture.store.PendingHostKeySettlements() == 0u);

    // Self-move-assignment preserves the active hold.
    CacheStore::PendingHostStore& self_alias = moved;
    moved = std::move(self_alias);
    REQUIRE(static_cast<bool>(moved));
    CHECK(moved.key() == key_a);
    CHECK(link_a.node().PendingHostStores() == 1);
    CHECK(fixture.store.PendingHostKeySettlements() == 0u);

    // Move-assigning over an active hold settles the overwritten key and keeps the incoming key.
    CacheStore::PendingHostStore second = fixture.store.HoldPendingHostStore(link_b.node(), key_b, /*reserved=*/false);
    moved = std::move(second);
    // NOLINTNEXTLINE(bugprone-use-after-move): checks the moved-from state
    CHECK_FALSE(static_cast<bool>(second));
    REQUIRE(static_cast<bool>(moved));
    CHECK(&moved.node() == &link_b.node());
    CHECK(moved.key() == key_b);
    CHECK(link_a.node().PendingHostStores() == 0);
    CHECK(link_b.node().PendingHostStores() == 1);
    CHECK_FALSE(fixture.store.PendingHostKeys().contains(key_a));
    CHECK(fixture.store.PendingHostKeys().contains(key_b));
    CHECK(fixture.store.PendingHostKeySettlements() == 1u);

    // Repeated reset() settles only once.
    moved.reset();
    CHECK_FALSE(static_cast<bool>(moved));
    CHECK(link_b.node().PendingHostStores() == 0);
    CHECK(fixture.store.PendingHostKeys().empty());
    CHECK(fixture.store.PendingHostKeySettlements() == 2u);
    moved.reset();
    CHECK(fixture.store.PendingHostKeySettlements() == 2u);
}

TEST_CASE("PendingPrefixStoreTest.PendingHostStoreDuplicateKeyRefcountingAndPointerStability") {
    StandaloneStoreFixture fixture;
    const std::string page_hash(64, 'c');
    const BoundaryTree::Hold link = fixture.LinkPage(page_hash);
    const CacheKey key{.group_id = 0, .content_hash = ContentHash{page_hash}, .page_offset = 0};

    CacheStore::PendingHostStore h1 = fixture.store.HoldPendingHostStore(link.node(), key, /*reserved=*/false);
    CacheStore::PendingHostStore h2 = fixture.store.HoldPendingHostStore(link.node(), key, /*reserved=*/false);
    CacheStore::PendingHostStore h3 = fixture.store.HoldPendingHostStore(link.node(), key, /*reserved=*/false);

    // All holds for the same key share one interned key pointer in PendingHostKeys().
    CHECK(&h1.key() == &h2.key());
    CHECK(&h2.key() == &h3.key());
    CHECK(fixture.store.PendingHostKeys().size() == 1u);
    CHECK(link.node().PendingHostStores() == 3);
    CHECK(fixture.store.PendingHostKeySettlements() == 0u);

    h1.reset();
    CHECK(fixture.store.PendingHostKeys().size() == 1u);
    CHECK(link.node().PendingHostStores() == 2);
    CHECK(fixture.store.PendingHostKeySettlements() == 0u);

    h2.reset();
    CHECK(fixture.store.PendingHostKeys().size() == 1u);
    CHECK(link.node().PendingHostStores() == 1);
    CHECK(fixture.store.PendingHostKeySettlements() == 0u);
    CHECK(h3.key() == key);

    h3.reset();
    CHECK(fixture.store.PendingHostKeys().empty());
    CHECK(link.node().PendingHostStores() == 0);
    CHECK(fixture.store.PendingHostKeySettlements() == 1u);
}

TEST_CASE("PendingPrefixStoreTest.PendingHostStoreReservedPromiseRefcountingAndReleaseOrder") {
    StandaloneStoreFixture fixture;
    RecordingPrefixMutationSink sink;
    fixture.store.Checkpoints().SetPrefixMutationSink(&sink);
    struct SinkDetachGuard {
        CheckpointTree& checkpoints;
        ~SinkDetachGuard() { checkpoints.SetPrefixMutationSink(nullptr); }
    } detach{fixture.store.Checkpoints()};

    const std::string page_hash(64, 'd');
    BoundaryTree::Hold link = fixture.LinkPage(page_hash);
    const CacheKey kv_key{.group_id = 0, .content_hash = ContentHash{page_hash}, .page_offset = 0};
    const CacheKey state_key{.group_id = 1, .content_hash = ContentHash{page_hash}, .page_offset = 0};

    // Checkpoint classification follows store.GroupIsState(key.group_id).
    {
        const CacheStore::PendingHostStore kv_hold =
            fixture.store.HoldPendingHostStore(link.node(), kv_key, /*reserved=*/false);
        CHECK(link.node().PendingHostStores() == 1);
        CHECK(link.node().PendingCheckpointStores() == 0);
    }
    CHECK(fixture.store.PendingHostKeySettlements() == 1u);

    sink.events.clear();
    const auto promise_events = [&] {
        std::vector<bool> flags;
        for (const PrefixMutationEvent& ev : sink.events) {
            if (ev.kind == PrefixMutationKind::kHostPromise && ev.key == state_key) {
                flags.push_back(ev.flag);
            }
        }
        return flags;
    };

    // Overlapping reserved (0 -> 1 -> 2 -> 1 -> 0) plus unreserved hold on the same State key.
    CacheStore::PendingHostStore r1 = fixture.store.HoldPendingHostStore(link.node(), state_key, /*reserved=*/true);
    CHECK(link.node().PendingCheckpointStores() == 1);
    CHECK(fixture.store.HasReservedHostKey(state_key));
    CHECK(promise_events() == std::vector<bool>{true});

    CacheStore::PendingHostStore r2 = fixture.store.HoldPendingHostStore(link.node(), state_key, /*reserved=*/true);
    CacheStore::PendingHostStore unreserved =
        fixture.store.HoldPendingHostStore(link.node(), state_key, /*reserved=*/false);
    CHECK(link.node().PendingHostStores() == 3);
    CHECK(link.node().PendingCheckpointStores() == 3);
    CHECK(promise_events() == std::vector<bool>{true});

    r1.reset();
    CHECK(fixture.store.HasReservedHostKey(state_key));
    CHECK(promise_events() == std::vector<bool>{true});

    // Dropping the last reserved hold clears HasReservedHostKey and emits kHostPromise(false),
    // while the unreserved hold keeps the key in PendingHostKeys() without settling yet.
    r2.reset();
    CHECK_FALSE(fixture.store.HasReservedHostKey(state_key));
    CHECK(promise_events() == (std::vector<bool>{true, false}));
    CHECK(fixture.store.PendingHostKeys().contains(state_key));
    CHECK(fixture.store.PendingHostKeySettlements() == 1u);

    // Dropping the final unreserved hold settles the key without emitting another kHostPromise.
    unreserved.reset();
    CHECK_FALSE(fixture.store.PendingHostKeys().contains(state_key));
    CHECK(fixture.store.PendingHostKeySettlements() == 2u);
    CHECK(promise_events() == (std::vector<bool>{true, false}));

    // When a sole reserved hold drops the last reference to the boundary node, kHostPromise(false)
    // must be emitted before boundary teardown (kBoundaryErase / kCheckpointRemove).
    CacheStore::PendingHostStore sole = fixture.store.HoldPendingHostStore(link.node(), state_key, /*reserved=*/true);
    link.reset();
    sink.events.clear();
    sole.reset();

    std::size_t promise_false_idx = sink.events.size();
    std::size_t first_teardown_idx = sink.events.size();
    for (std::size_t i = 0; i < sink.events.size(); ++i) {
        const PrefixMutationEvent& ev = sink.events[i];
        if (ev.kind == PrefixMutationKind::kHostPromise && !ev.flag && ev.key == state_key &&
            promise_false_idx == sink.events.size()) {
            promise_false_idx = i;
        }
        if ((ev.kind == PrefixMutationKind::kBoundaryErase || ev.kind == PrefixMutationKind::kCheckpointRemove) &&
            first_teardown_idx == sink.events.size()) {
            first_teardown_idx = i;
        }
    }
    REQUIRE(promise_false_idx < sink.events.size());
    REQUIRE(first_teardown_idx < sink.events.size());
    CHECK(promise_false_idx < first_teardown_idx);
}

}  // namespace
}  // namespace tokenspeed::test
