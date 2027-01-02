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
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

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

}  // namespace
}  // namespace tokenspeed::test
