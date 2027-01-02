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
#include <array>
#include "integration_test_helper.h"

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace tokenspeed::test {
namespace {

class PrefillOrderTest : public SchedulerTestSuite, public scheduler_test::Parameter<Role> {
protected:
    SchedulerConfig MakeConfig() override {
        auto config = SchedulerTestSuite::MakeConfig();
        config.role = GetParam();
        config.prefix_granularity = 4;
        config.max_scheduled_tokens = 64;
        config.max_batch_size = 32;
        config.max_resident_requests = config.max_batch_size;
        config.device_allocator.total_pages = 2049;
        config.host_allocator.total_pages = 4097;
        config.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
        config.cache_groups.front().block_granularity = 4;
        config.cache_groups.front().total_pages = 2049;
        config.cache_groups.front().transfer_policy = CacheTransferPolicy::FullSuffix;
        SetTestSnapshotPool(config);
        return config;
    }

    void Start(const std::vector<RequestSpec>& requests) {
        Submit(requests);
        if (GetParam() == Role::kP) {
            for (const auto& request : requests) {
                ExecutionEvent event;
                event.With(pd::BootstrappedEvent{request.request_id});
                scheduler_->Advance(std::move(event));
            }
        }
    }

    void Land(const ExecutionPlan& plan) {
        for (const auto& operation : ExtractCacheOpsOfKind<LoadBackBatch>(plan)) {
            for (const auto id : std::get<LoadBackBatch>(operation).op_ids) {
                SendLoadBackDone(id);
            }
        }
        if (const auto* batch = FindForwardBatch(plan)) {
            for (std::size_t row = 0; row < batch->request_ids.size(); ++row) {
                const auto& id = batch->request_ids[row];
                const bool complete =
                    batch->extend_prefix_lens[row] + batch->input_lengths[row] == batch->prefill_lengths[row];
                SendForwardDone(id, complete ? std::vector<std::int32_t>{42} : std::vector<std::int32_t>{});
                if (complete && GetParam() == Role::kFused) {
                    SendFinish(id);
                }
            }
        }
        if (plan.remote_decode) {
            for (const auto& id : plan.remote_decode->request_ids) {
                ExecutionEvent event;
                event.With(pd::SucceededEvent{id});
                scheduler_->Advance(std::move(event));
            }
        }
        AckWriteBacks(plan);
    }

    void Seed(const RequestSpec& request) {
        Start({request});
        for (int round = 0; round < 16 && scheduler_->RequestTokenSize(request.request_id) != -1; ++round) {
            Land(PlanOnce());
        }
        REQUIRE(scheduler_->RequestTokenSize(request.request_id) == -1);
    }
};

class ShortPrefillOrderTest : public PrefillOrderTest {
protected:
    SchedulerConfig MakeConfig() override {
        auto config = PrefillOrderTest::MakeConfig();
        config.enable_short_prefill_first = true;
        return config;
    }

    std::vector<std::string> RunPrefill() {
        const auto plan = PlanOnce();
        Land(plan);
        const auto* batch = FindForwardBatch(plan);
        return batch ? batch->request_ids : std::vector<std::string>{};
    }
};

class ShortPrefillYieldOrderTest : public ShortPrefillOrderTest {
protected:
    SchedulerConfig MakeConfig() override {
        auto config = ShortPrefillOrderTest::MakeConfig();
        config.prefill_chunk_yield_tokens = 32;
        return config;
    }
};

class WaitRoundPrefillOrderTest : public ShortPrefillOrderTest {
protected:
    SchedulerConfig MakeConfig() override {
        auto config = ShortPrefillOrderTest::MakeConfig();
        config.short_prefill_aging = ShortPrefillAging::kWaitRounds;
        return config;
    }
};

class WaitTimePrefillOrderTest : public ShortPrefillOrderTest {
protected:
    SchedulerConfig MakeConfig() override {
        auto config = ShortPrefillOrderTest::MakeConfig();
        config.short_prefill_aging = ShortPrefillAging::kWaitTime;
        config.short_prefill_wait_seconds = 60;
        return config;
    }
};

const auto kWaitTimePrefillOrderTestCases =
    scheduler_test::NumberedCases<WaitTimePrefillOrderTest::ParamType>(std::array{Role::kP, Role::kFused});

PARAMETERIZED_TEST_CASE(WaitTimePrefillOrderTest, KeepsShortestFirstBeforeThreshold, "LocalRoles") {
    Start({RequestSpec{.request_id = "long", .tokens = MakeTokens(512, 1000), .max_new_tokens = 1},
           RequestSpec{.request_id = "short", .tokens = MakeTokens(64, 2000), .max_new_tokens = 1}});
    SchedulerTestAccess::BackdateSubmission(*scheduler_, "long", 30);
    CHECK(RunPrefill() == (std::vector<std::string>{"short"}));
}

PARAMETERIZED_TEST_CASE(WaitTimePrefillOrderTest, OldestOverdueFirstEvenWhenMoreWorkRemains, "LocalRoles") {
    Start({RequestSpec{.request_id = "long", .tokens = MakeTokens(512, 1000), .max_new_tokens = 1},
           RequestSpec{.request_id = "mid", .tokens = MakeTokens(160, 2000), .max_new_tokens = 1},
           RequestSpec{.request_id = "fresh", .tokens = MakeTokens(64, 3000), .max_new_tokens = 1}});
    const auto wait_seconds = Config().short_prefill_wait_seconds;
    SchedulerTestAccess::BackdateSubmission(*scheduler_, "long", wait_seconds);
    SchedulerTestAccess::BackdateSubmission(*scheduler_, "mid", wait_seconds);
    CHECK(RunPrefill() == (std::vector<std::string>{"long"}));
}

PARAMETERIZED_TEST_CASE(WaitTimePrefillOrderTest, PromotesAtMostOneOverduePromptPerRound, "LocalRoles") {
    Start({RequestSpec{.request_id = "old1", .tokens = MakeTokens(24, 1000), .max_new_tokens = 1},
           RequestSpec{.request_id = "old2", .tokens = MakeTokens(24, 2000), .max_new_tokens = 1},
           RequestSpec{.request_id = "old3", .tokens = MakeTokens(24, 3000), .max_new_tokens = 1},
           RequestSpec{.request_id = "fresh1", .tokens = MakeTokens(20, 4000), .max_new_tokens = 1},
           RequestSpec{.request_id = "fresh2", .tokens = MakeTokens(20, 5000), .max_new_tokens = 1}});
    const auto wait_seconds = Config().short_prefill_wait_seconds;
    SchedulerTestAccess::BackdateSubmission(*scheduler_, "old1", wait_seconds);
    SchedulerTestAccess::BackdateSubmission(*scheduler_, "old2", wait_seconds);
    SchedulerTestAccess::BackdateSubmission(*scheduler_, "old3", wait_seconds);
    CHECK(RunPrefill() == (std::vector<std::string>{"old1", "fresh1", "fresh2"}));
    Start({RequestSpec{.request_id = "fresh3", .tokens = MakeTokens(20, 6000), .max_new_tokens = 1},
           RequestSpec{.request_id = "fresh4", .tokens = MakeTokens(20, 7000), .max_new_tokens = 1}});
    CHECK(RunPrefill() == (std::vector<std::string>{"old2", "fresh3", "fresh4"}));
}

PARAMETERIZED_TEST_CASE(WaitTimePrefillOrderTest, RequiresPositiveWait, "LocalRoles") {
    auto config = MakeConfig();
    config.short_prefill_wait_seconds = 0;
    CHECK_THROWS_AS(config.Validate(), std::invalid_argument);
    config.short_prefill_wait_seconds = Config().short_prefill_wait_seconds;
    config.short_prefill_aging = ShortPrefillAging::kDisabled;
    CHECK_THROWS_AS(config.Validate(), std::invalid_argument);
}

const auto kPrefillOrderTestCases =
    scheduler_test::NumberedCases<PrefillOrderTest::ParamType>(std::array{Role::kP, Role::kFused});

PARAMETERIZED_TEST_CASE(PrefillOrderTest, DefaultKeepsSubmissionOrderDespiteCachedWork, "LocalRoles") {
    Seed(RequestSpec{.request_id = "seed", .tokens = MakeTokens(64), .max_new_tokens = 1});
    Start({RequestSpec{.request_id = "cold", .tokens = MakeTokens(16, 101), .max_new_tokens = 1},
           RequestSpec{.request_id = "hot", .tokens = MakeTokens(65), .max_new_tokens = 1}});
    const auto plan = PlanOnce();
    const auto* batch = FindForwardBatch(plan);
    REQUIRE(batch != nullptr);
    CHECK(batch->request_ids == (std::vector<std::string>{"cold", "hot"}));
    CHECK(batch->extend_prefix_lens == (std::vector<std::int32_t>{0, 64}));
    CHECK(batch->input_lengths == (std::vector<std::int32_t>{16, 1}));
}

PARAMETERIZED_TEST_CASE(PrefillOrderTest, DefaultStartsAnEarlierLongPromptBeforeAShortOne, "LocalRoles") {
    Start({RequestSpec{.request_id = "long", .tokens = MakeTokens(128), .max_new_tokens = 1},
           RequestSpec{.request_id = "short", .tokens = MakeTokens(1, 501), .max_new_tokens = 1}});
    const auto plan = PlanOnce();
    const auto* batch = FindForwardBatch(plan);
    REQUIRE(batch != nullptr);
    CHECK(batch->request_ids == (std::vector<std::string>{"long"}));
    CHECK(batch->input_lengths == (std::vector<std::int32_t>{64}));
}

const auto kShortPrefillOrderTestCases =
    scheduler_test::NumberedCases<ShortPrefillOrderTest::ParamType>(std::array{Role::kP, Role::kFused});

PARAMETERIZED_TEST_CASE(ShortPrefillOrderTest, CachedWorkPrecedesAnEarlierShorterColdPrompt, "LocalRoles") {
    Seed(RequestSpec{.request_id = "seed", .tokens = MakeTokens(64), .max_new_tokens = 1});
    Start({RequestSpec{.request_id = "cold", .tokens = MakeTokens(16, 101), .max_new_tokens = 1},
           RequestSpec{.request_id = "hot", .tokens = MakeTokens(65), .max_new_tokens = 1}});
    const auto plan = PlanOnce();
    const auto* batch = FindForwardBatch(plan);
    REQUIRE(batch != nullptr);
    REQUIRE(batch->request_ids == (std::vector<std::string>{"hot", "cold"}));
    CHECK(batch->extend_prefix_lens == (std::vector<std::int32_t>{64, 0}));
    CHECK(batch->input_lengths == (std::vector<std::int32_t>{1, 16}));
}

PARAMETERIZED_TEST_CASE(ShortPrefillOrderTest, AHostPrefixAlsoReducesTheRemainingWork, "LocalRoles") {
    auto config = MakeConfig();
    config.device_allocator.total_pages = 17;
    config.cache_groups.front().total_pages = 17;
    SetTestSnapshotPool(config);
    config_ = WithHostPackingFromDevice(config);
    scheduler_ = std::make_unique<Scheduler>(config_);
    Seed(RequestSpec{.request_id = "seed", .tokens = MakeTokens(32), .max_new_tokens = 1});
    Seed(RequestSpec{.request_id = "pressure", .tokens = MakeTokens(55, 101), .max_new_tokens = 1});
    Start({RequestSpec{.request_id = "cold", .tokens = MakeTokens(16, 501), .max_new_tokens = 1},
           RequestSpec{.request_id = "hot", .tokens = MakeTokens(33), .max_new_tokens = 1}});
    const auto plan = PlanOnce();
    const auto* batch = FindForwardBatch(plan);
    REQUIRE(batch != nullptr);
    REQUIRE(batch->NumExtends() >= 1u);
    CHECK(batch->request_ids.front() == "hot");
    CHECK(batch->extend_prefix_lens.front() == 32);
    CHECK(batch->input_lengths.front() == 1);
    CHECK_FALSE(ExtractCacheOpsOfKind<LoadBackBatch>(plan).empty());
}

PARAMETERIZED_TEST_CASE(ShortPrefillOrderTest, ForbiddenReuseDoesNotImproveTheRank, "LocalRoles") {
    Seed(RequestSpec{.request_id = "seed", .tokens = MakeTokens(64), .max_new_tokens = 1});
    RequestSpec uncached{.request_id = "uncached", .tokens = MakeTokens(65), .max_new_tokens = 1};
    uncached.max_cached_prefix_tokens = 0;
    Start({uncached, RequestSpec{.request_id = "cold", .tokens = MakeTokens(16, 101), .max_new_tokens = 1}});
    const auto plan = PlanOnce();
    const auto* batch = FindForwardBatch(plan);
    REQUIRE(batch != nullptr);
    REQUIRE(batch->request_ids == (std::vector<std::string>{"cold", "uncached"}));
    CHECK(batch->extend_prefix_lens == (std::vector<std::int32_t>{0, 0}));
}

PARAMETERIZED_TEST_CASE(ShortPrefillOrderTest, ReplayWorkRanksAfterASmallerColdPrompt, "LocalRoles") {
    auto config = MakeConfig();
    config.max_scheduled_tokens = 16;
    config.cache_groups.push_back(CacheGroupConfig{
        .group_id = "replayable",
        .block_granularity = 4,
        .total_pages = 2049,
        .attn_kind = AttnKind::kSlidingWindow,
        .sliding_window_tokens = 8,
        .replayable = true,
        .transfer_policy = CacheTransferPolicy::FullSuffix,
    });
    config_ = WithHostPackingFromDevice(config);
    scheduler_ = std::make_unique<Scheduler>(config_);
    Seed(RequestSpec{.request_id = "seed", .tokens = MakeTokens(64), .max_new_tokens = 1});
    // The hit leaves one new token but also replays eight: nine tokens of
    // work must rank after the eight-token cold prompt.
    Start({RequestSpec{.request_id = "cold", .tokens = MakeTokens(8, 501), .max_new_tokens = 1},
           RequestSpec{.request_id = "hit", .tokens = MakeTokens(65), .max_new_tokens = 1}});
    const auto first = PlanOnce();
    const auto* batch = FindForwardBatch(first);
    REQUIRE(batch != nullptr);
    CHECK(batch->request_ids == (std::vector<std::string>{"cold"}));
    CHECK(batch->input_lengths == (std::vector<std::int32_t>{8}));
    Land(first);
    const auto next = PlanOnce();
    batch = FindForwardBatch(next);
    REQUIRE(batch != nullptr);
    CHECK(batch->request_ids == (std::vector<std::string>{"hit"}));
    CHECK(batch->extend_prefix_lens == (std::vector<std::int32_t>{56}));
    CHECK(batch->input_lengths == (std::vector<std::int32_t>{9}));
}

PARAMETERIZED_TEST_CASE(ShortPrefillOrderTest, EqualWorkPreservesSubmissionOrder, "LocalRoles") {
    Start({RequestSpec{.request_id = "first", .tokens = MakeTokens(8, 101), .max_new_tokens = 1},
           RequestSpec{.request_id = "second", .tokens = MakeTokens(8, 201), .max_new_tokens = 1}});
    const auto plan = PlanOnce();
    const auto* batch = FindForwardBatch(plan);
    REQUIRE(batch != nullptr);
    CHECK(batch->request_ids == (std::vector<std::string>{"first", "second"}));
}

PARAMETERIZED_TEST_CASE(ShortPrefillOrderTest, BypassLimitIsAppliedWithinOneBatch, "LocalRoles") {
    std::vector<RequestSpec> requests{{.request_id = "old-long", .tokens = MakeTokens(128, 101), .max_new_tokens = 1}};
    for (int i = 0; i < 20; ++i) {
        requests.push_back(RequestSpec{
            .request_id = "short" + std::to_string(i), .tokens = MakeTokens(1, 1001 + i), .max_new_tokens = 1});
    }
    Start(requests);
    const auto plan = PlanOnce();
    const auto* batch = FindForwardBatch(plan);
    REQUIRE(batch != nullptr);
    const auto old = std::find(batch->request_ids.begin(), batch->request_ids.end(), "old-long");
    REQUIRE(old != batch->request_ids.end());
    CHECK(old - batch->request_ids.begin() == 8);
    CHECK(batch->request_ids.back() == "old-long");
    CHECK(batch->input_lengths.back() == 56);
}

PARAMETERIZED_TEST_CASE(ShortPrefillOrderTest, WithoutAgingShorterPromptsStillLeadAfterRepeatedOvertakes,
                        "LocalRoles") {
    config_.short_prefill_aging = ShortPrefillAging::kDisabled;
    scheduler_ = std::make_unique<Scheduler>(config_);
    std::vector<RequestSpec> arrivals{{.request_id = "long", .tokens = MakeTokens(160, 1000), .max_new_tokens = 1}};
    for (int i = 0; i < 16; ++i) {
        arrivals.push_back(RequestSpec{
            .request_id = "short" + std::to_string(i), .tokens = MakeTokens(16, 2000 + 32 * i), .max_new_tokens = 1});
    }
    Start(arrivals);

    // Sixteen short prompts fill four rounds, crossing both aging thresholds.
    for (int round = 0; round < 4; ++round) {
        Land(PlanOnce());
    }
    Start({RequestSpec{.request_id = "medium", .tokens = MakeTokens(64, 4000), .max_new_tokens = 1}});
    REQUIRE(RunPrefill() == (std::vector<std::string>{"medium"}));
    CHECK(RunPrefill() == (std::vector<std::string>{"long"}));
}

const auto kWaitRoundPrefillOrderTestCases =
    scheduler_test::NumberedCases<WaitRoundPrefillOrderTest::ParamType>(std::array{Role::kP, Role::kFused});

PARAMETERIZED_TEST_CASE(WaitRoundPrefillOrderTest, ResidentChunksCountTowardTheFourthRoundForEveryWaiter,
                        "LocalRoles") {
    Start({RequestSpec{.request_id = "resident", .tokens = MakeTokens(192, 1000), .max_new_tokens = 1}});
    REQUIRE(RunPrefill() == (std::vector<std::string>{"resident"}));
    Start({RequestSpec{.request_id = "first", .tokens = MakeTokens(102, 2000), .max_new_tokens = 1},
           RequestSpec{.request_id = "second", .tokens = MakeTokens(100, 3000), .max_new_tokens = 1}});
    REQUIRE(RunPrefill() == (std::vector<std::string>{"resident"}));
    REQUIRE(RunPrefill() == (std::vector<std::string>{"resident"}));

    // On their third round both waiters still rank behind a fresh 96-token prompt.
    Start({RequestSpec{.request_id = "new", .tokens = MakeTokens(96, 4000), .max_new_tokens = 1}});
    REQUIRE(RunPrefill() == (std::vector<std::string>{"new"}));
    Start({RequestSpec{.request_id = "small", .tokens = MakeTokens(8, 5000), .max_new_tokens = 1},
           RequestSpec{.request_id = "medium", .tokens = MakeTokens(48, 6000), .max_new_tokens = 1}});

    // Only 24 tokens remain after the resident and the small prompt. The old
    // waiters rank at the full chunk of 64, so the 48-token prompt starts first.
    REQUIRE(RunPrefill() == (std::vector<std::string>{"new", "small", "medium"}));
    Start({RequestSpec{.request_id = "waiting", .tokens = MakeTokens(128, 7000), .max_new_tokens = 1}});
    REQUIRE(RunPrefill() == (std::vector<std::string>{"medium", "first"}));
    REQUIRE(RunPrefill() == (std::vector<std::string>{"first", "second"}));
    REQUIRE(RunPrefill() == (std::vector<std::string>{"second"}));

    // On its fourth round, "waiting" ranks at 64 and beats a fresh 65.
    Start({RequestSpec{.request_id = "fresh", .tokens = MakeTokens(65, 8000), .max_new_tokens = 1}});
    CHECK(RunPrefill() == (std::vector<std::string>{"second", "waiting"}));
}

PARAMETERIZED_TEST_CASE(WaitRoundPrefillOrderTest, MultipleAdmissionsInOneBatchCountAsOneRound, "LocalRoles") {
    std::vector<RequestSpec> requests{{.request_id = "long", .tokens = MakeTokens(128, 1000), .max_new_tokens = 1},
                                      {.request_id = "medium", .tokens = MakeTokens(65, 2000), .max_new_tokens = 1}};
    std::vector<std::string> expected;
    for (int i = 0; i < 8; ++i) {
        const auto id = "short" + std::to_string(i);
        requests.push_back(RequestSpec{.request_id = id, .tokens = MakeTokens(1, 3000 + i), .max_new_tokens = 1});
        expected.push_back(id);
    }
    Start(requests);
    expected.push_back("medium");
    CHECK(RunPrefill() == expected);
}

PARAMETERIZED_TEST_CASE(ShortPrefillOrderTest, EachOldestPromptGetsItsOwnBypassAllowance, "LocalRoles") {
    std::vector<RequestSpec> requests;
    for (int i = 0; i < 2; ++i) {
        requests.push_back(RequestSpec{
            .request_id = "long" + std::to_string(i), .tokens = MakeTokens(128, 101 + i * 200), .max_new_tokens = 1});
    }
    for (int i = 0; i < 17; ++i) {
        requests.push_back(RequestSpec{
            .request_id = "short" + std::to_string(i), .tokens = MakeTokens(1, 1001 + i), .max_new_tokens = 1});
    }
    Start(requests);
    std::vector<std::string> first_admissions;
    int tokens = 0;
    for (int round = 0; round < 16; ++round) {
        const auto plan = PlanOnce();
        if (const auto* batch = FindForwardBatch(plan)) {
            for (std::size_t row = 0; row < batch->request_ids.size(); ++row) {
                const auto& id = batch->request_ids[row];
                if (std::find(first_admissions.begin(), first_admissions.end(), id) == first_admissions.end()) {
                    first_admissions.push_back(id);
                }
                tokens += batch->input_lengths[row];
            }
        }
        Land(plan);
    }
    std::vector<std::string> expected;
    for (int i = 0; i < 17; ++i) {
        expected.push_back("short" + std::to_string(i));
        if (i == 7 || i == 15) {
            expected.push_back("long" + std::to_string(i / 8));
        }
    }
    CHECK(first_admissions == expected);
    CHECK(tokens == 2 * 128 + 17);
    for (const auto& request : requests) {
        CHECK(scheduler_->RequestTokenSize(request.request_id) == -1);
    }
}

PARAMETERIZED_TEST_CASE(ShortPrefillOrderTest, ContinuousShortArrivalsAdvanceEveryEarlierLongPrompt, "LocalRoles") {
    auto config = MakeConfig();
    config.max_batch_size = 2;
    config.max_resident_requests = config.max_batch_size;
    config_ = WithHostPackingFromDevice(config);
    scheduler_ = std::make_unique<Scheduler>(config_);
    for (int i = 0; i < 3; ++i) {
        Start({RequestSpec{
            .request_id = "long" + std::to_string(i), .tokens = MakeTokens(128, 101 + i * 200), .max_new_tokens = 1}});
    }
    int admitted_shorts = 0;
    std::vector<int> overtakes(3, -1);
    std::vector<int> long_tokens(3, 0);
    for (int round = 0; round < 64; ++round) {
        for (int i = 0; i < 2; ++i) {
            const int index = 2 * round + i;
            Start({RequestSpec{.request_id = "short" + std::to_string(index),
                               .tokens = MakeTokens(32, 1001 + 100 * index),
                               .max_new_tokens = 1}});
        }
        const auto plan = PlanOnce();
        if (const auto* batch = FindForwardBatch(plan)) {
            for (std::size_t row = 0; row < batch->request_ids.size(); ++row) {
                const auto& id = batch->request_ids[row];
                if (id.starts_with("long")) {
                    const int index = id.back() - '0';
                    if (overtakes[index] == -1) {
                        overtakes[index] = admitted_shorts;
                    }
                    long_tokens[index] += batch->input_lengths[row];
                } else {
                    ++admitted_shorts;
                }
            }
        }
        Land(plan);
    }
    CHECK(overtakes.front() == 8);
    for (int i = 0; i < 3; ++i) {
        CHECK(overtakes[i] >= 0);
        CHECK(overtakes[i] <= 8 * (i + 1));
        CHECK(long_tokens[i] == 128);
        CHECK(scheduler_->RequestTokenSize("long" + std::to_string(i)) == -1);
    }
}

PARAMETERIZED_TEST_CASE(ShortPrefillOrderTest, ResidentPrefillKeepsItsPlaceWhenAShortPromptArrives, "LocalRoles") {
    Start({RequestSpec{.request_id = "resident", .tokens = MakeTokens(128, 101), .max_new_tokens = 1}});
    const auto first = PlanOnce();
    REQUIRE(FindForwardBatch(first) != nullptr);
    REQUIRE(FindForwardBatch(first)->input_lengths == (std::vector<std::int32_t>{64}));
    Land(first);
    Start({RequestSpec{.request_id = "short", .tokens = MakeTokens(1, 501), .max_new_tokens = 1}});
    const auto next = PlanOnce();
    REQUIRE(FindForwardBatch(next) != nullptr);
    CHECK(FindForwardBatch(next)->request_ids == (std::vector<std::string>{"resident"}));
    CHECK(FindForwardBatch(next)->input_lengths == (std::vector<std::int32_t>{64}));
}

const auto kShortPrefillYieldOrderTestCases =
    scheduler_test::NumberedCases<ShortPrefillYieldOrderTest::ParamType>(std::array{Role::kP});

PARAMETERIZED_TEST_CASE(ShortPrefillYieldOrderTest, CarriedFirstAdmissionsProtectTheOldestWaitingPrompt,
                        "PrefillRole") {
    Start({RequestSpec{.request_id = "resident", .tokens = MakeTokens(224, 101), .max_new_tokens = 1}});
    Land(PlanOnce());
    Start({RequestSpec{.request_id = "old-long", .tokens = MakeTokens(128, 501), .max_new_tokens = 1}});
    for (int round = 0; round < 2; ++round) {
        std::vector<RequestSpec> shorts;
        std::vector<std::string> expected;
        for (int i = 0; i < 4; ++i) {
            const int index = 4 * round + i;
            const auto id = "short" + std::to_string(index);
            shorts.push_back(
                RequestSpec{.request_id = id, .tokens = MakeTokens(8, 1001 + 100 * index), .max_new_tokens = 1});
            expected.push_back(id);
        }
        Start(shorts);
        const auto plan = PlanOnce();
        const auto* batch = FindForwardBatch(plan);
        REQUIRE(batch != nullptr);
        expected.push_back("resident");
        CHECK(batch->request_ids == expected);
        CHECK(batch->input_lengths == (std::vector<std::int32_t>{8, 8, 8, 8, 32}));
        Land(plan);
    }
    Land(PlanOnce());  // The resident has 32 tokens left after this full chunk.
    Start({RequestSpec{.request_id = "late-short", .tokens = MakeTokens(33, 3001), .max_new_tokens = 1}});
    const auto plan = PlanOnce();
    const auto* batch = FindForwardBatch(plan);
    REQUIRE(batch != nullptr);
    // Eight carried first admissions protect the oldest waiter. The resident
    // finishes first; the protected prompt starts before the later short one.
    // The later prompt cannot fit whole beside either chunk.
    CHECK(batch->request_ids == (std::vector<std::string>{"resident", "old-long"}));
    CHECK(batch->input_lengths == (std::vector<std::int32_t>{32, 32}));
    CHECK(batch->extend_prefix_lens == (std::vector<std::int32_t>{192, 0}));
}

}  // namespace
}  // namespace tokenspeed::test
