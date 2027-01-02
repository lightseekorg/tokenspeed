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
#include <random>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <ostream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "integration_test_helper.h"
#include "scheduler/prefill_policy.h"

namespace tokenspeed::test {
namespace {

struct PrefillSlice {
    std::string id;
    std::int32_t start;
    std::int32_t end;
    bool operator==(const PrefillSlice&) const = default;
};

std::ostream& operator<<(std::ostream& out, const PrefillSlice& row) {
    return out << row.id << "[" << row.start << ", " << row.end << ")";
}

class PrefillPolicyTest : public SchedulerTestSuite, public scheduler_test::Parameter<std::tuple<Role, bool>> {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.role = std::get<0>(GetParam());
        cfg.enable_short_prefill_first = std::get<1>(GetParam());
        cfg.prefix_granularity = 128;
        cfg.device_allocator.total_pages = 513;
        cfg.disable_l2_cache = true;
        cfg.max_scheduled_tokens = 8192;
        cfg.max_batch_size = 8;
        cfg.max_resident_requests = 8;
        cfg.cache_groups.push_back(CacheGroupConfig{
            .group_id = "full_attention",
            .block_granularity = cfg.prefix_granularity,
            .total_pages = cfg.device_allocator.total_pages,
            .attn_kind = AttnKind::kFull,
            .transfer_policy = CacheTransferPolicy::FullSuffix,
        });
        SetTestSnapshotPool(cfg);
        return cfg;
    }

    void Prompt(const std::string& id, std::int32_t tokens, std::int32_t first) {
        Submit(RequestSpec{.request_id = id, .tokens = MakeTokens(tokens, first), .max_new_tokens = 1});
        if (config_.role == Role::kP) {
            ExecutionEvent event;
            event.With(pd::BootstrappedEvent{id});
            scheduler_->Advance(std::move(event));
        }
    }

    void ExpectPromptOrder(bool short_first) {
        Prompt("A", 16384, 10000);
        Prompt("B", 8192, 100000);
        if (short_first) {
            CHECK(Round() == (std::vector<PrefillSlice>{{"B", 0, 8192}}));
            CHECK(Round() == (std::vector<PrefillSlice>{{"A", 0, 8192}}));
            CHECK(Round() == (std::vector<PrefillSlice>{{"A", 8192, 16384}}));
        } else {
            CHECK(Round() == (std::vector<PrefillSlice>{{"A", 0, 8192}}));
            CHECK(Round() == (std::vector<PrefillSlice>{{"A", 8192, 16384}}));
            CHECK(Round() == (std::vector<PrefillSlice>{{"B", 0, 8192}}));
        }
    }

    std::vector<PrefillSlice> Round() {
        ExecutionPlan plan = PlanOnce();
        std::vector<PrefillSlice> rows;
        if (const ForwardBatch* batch = FindForwardBatch(plan)) {
            for (std::size_t i = 0; i < batch->NumExtends(); ++i) {
                rows.push_back({batch->request_ids[i], batch->extend_prefix_lens[i] + batch->extend_replay_lens[i],
                                batch->extend_prefix_lens[i] + batch->input_lengths[i]});
                const bool complete = rows.back().end == batch->prefill_lengths[i];
                SendForwardDone(rows.back().id,
                                complete ? std::vector<std::int32_t>{900} : std::vector<std::int32_t>{});
                if (complete && config_.role == Role::kFused) SendFinish(rows.back().id);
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
        return rows;
    }
};

const auto kPrefillPolicyTestCases = scheduler_test::NumberedCases<PrefillPolicyTest::ParamType>(
    std::array{std::tuple{Role::kP, false}, std::tuple{Role::kP, true}, std::tuple{Role::kFused, false},
               std::tuple{Role::kFused, true}});

PARAMETERIZED_TEST_CASE(PrefillPolicyTest, ChoosesPromptOrderWhenSchedulerIsConstructed, "LocalRoles") {
    ExpectPromptOrder(config_.enable_short_prefill_first);
}

PARAMETERIZED_TEST_CASE(PrefillPolicyTest, IncompletePrefillKeepsItsPlaceWhenAShortPromptArrives, "LocalRoles") {
    Prompt("A", 16384, 10000);
    CHECK(Round() == (std::vector<PrefillSlice>{{"A", 0, 8192}}));
    Prompt("B", 1024, 100000);
    CHECK(Round() == (std::vector<PrefillSlice>{{"A", 8192, 16384}}));
    CHECK(Round() == (std::vector<PrefillSlice>{{"B", 0, 1024}}));
}

// Model a cold queue in submission order. Only the head can accumulate
// bypasses. A partially admitted row owns the start of the next round.
// Keep lengths page-aligned so there is no replay or rounding in the oracle.
PARAMETERIZED_TEST_CASE(PrefillPolicyTest, AdmissionTraceMatchesModel, "LocalRoles") {
    struct PromptState {
        std::string id;
        int length;
        int done = 0;
    };
    constexpr unsigned seed = 0x51ec7;
    std::mt19937 rng(seed);
    std::vector<PromptState> queue;
    int bypasses = 0;
    int submitted = 0;
    for (int round = 0; round < 40; ++round) {
        CAPTURE(seed, round, bypasses);
        // A long head and short arrivals exercise promotion within a batch.
        const int arrivals = round == 0 ? 6 : (round < 9 ? 3 : 0);
        for (int i = 0; i < arrivals; ++i) {
            const int length = submitted == 0 ? 12288 : 1024 * (1 + static_cast<int>(rng() % 6));
            auto& item = queue.emplace_back("q" + std::to_string(submitted), length);
            Prompt(item.id, length, 1 + 16384 * submitted);
            ++submitted;
        }

        std::vector<PrefillSlice> expected;
        int remaining = config_.max_scheduled_tokens;
        while (!queue.empty() && remaining > 0 && std::ssize(expected) < config_.max_batch_size) {
            auto next = queue.begin();
            if (config_.enable_short_prefill_first && next->done == 0 && bypasses < 8) {
                next = std::ranges::min_element(queue, {}, &PromptState::length);
            }
            if (next->done == 0) bypasses = next == queue.begin() ? 0 : bypasses + 1;
            const int take = std::min(remaining, next->length - next->done);
            expected.push_back({next->id, next->done, next->done + take});
            remaining -= take;
            next->done += take;
            if (next->done == next->length) {
                queue.erase(next);
            } else {
                std::rotate(queue.begin(), next, next + 1);
            }
        }
        const auto actual = Round();
        REQUIRE(actual == expected);
        if (round >= 9 && expected.empty()) return;
    }
    FAIL("the cold queue did not drain");
}

class ExplicitPrefillPolicyTest : public PrefillPolicyTest {
protected:
    SchedulerConfig MakeConfig() override {
        auto cfg = PrefillPolicyTest::MakeConfig();
        cfg.prefill_scheduling_policy = cfg.enable_short_prefill_first ? PrefillSchedulingPolicyKind::kShortPrefillFirst
                                                                       : PrefillSchedulingPolicyKind::kFifo;
        cfg.enable_short_prefill_first = false;
        return cfg;
    }
};

const auto kExplicitPrefillPolicyTestCases = scheduler_test::NumberedCases<ExplicitPrefillPolicyTest::ParamType>(
    std::array{std::tuple{Role::kP, false}, std::tuple{Role::kP, true}, std::tuple{Role::kFused, false},
               std::tuple{Role::kFused, true}});

PARAMETERIZED_TEST_CASE(ExplicitPrefillPolicyTest, ChoosesPromptOrderWithTheExplicitSelector, "LocalRoles") {
    ExpectPromptOrder(config_.prefill_scheduling_policy == PrefillSchedulingPolicyKind::kShortPrefillFirst);
}

PARAMETERIZED_TEST_CASE(ExplicitPrefillPolicyTest, RejectsTheLegacySelectorAlongsideAnExplicitPolicy, "LocalRoles") {
    auto cfg = config_;
    REQUIRE_NOTHROW(cfg.Validate());
    cfg.enable_short_prefill_first = true;
    CHECK_THROWS_AS(Scheduler{cfg}, std::invalid_argument);
}

PARAMETERIZED_TEST_CASE(ExplicitPrefillPolicyTest, RejectsAnUnknownExplicitPolicy, "LocalRoles") {
    auto cfg = config_;
    REQUIRE_NOTHROW(cfg.Validate());
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    cfg.prefill_scheduling_policy = static_cast<PrefillSchedulingPolicyKind>(99);
    CHECK_THROWS_AS(cfg.Validate(), std::invalid_argument);
}

PARAMETERIZED_TEST_CASE(ExplicitPrefillPolicyTest, CapacityValidationKeepsPriorityOverAnInvalidPolicy, "LocalRoles") {
    auto cfg = config_;
    cfg.max_scheduled_tokens = 0;
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    cfg.prefill_scheduling_policy = static_cast<PrefillSchedulingPolicyKind>(99);
    std::string validation_error;
    try {
        cfg.Validate();
        FAIL("expected the invalid capacity to be rejected");
    } catch (const std::invalid_argument& error) {
        validation_error = error.what();
    }
    try {
        Scheduler scheduler{cfg};
        FAIL("expected the invalid scheduler configuration to be rejected");
    } catch (const std::invalid_argument& error) {
        CHECK(error.what() == validation_error);
    }
}

class AlternatingQuotaPrefillPolicy final : public PrefillPolicy {
public:
    AlternatingQuotaPrefillPolicy() : next_quota_{4096} {}

    void Schedule(PrefillSchedulingContext& context) override {
        const auto candidates = context.Candidates();
        for (std::size_t index = 0; index < candidates.size(); ++index) {
            Request* request = candidates[index];
            if (!context.Eligible(*request)) continue;
            const auto admitted = context.Admit(PrefillAllocation{.candidate = {index, request},
                                                                  .max_tokens = next_quota_,
                                                                  .yield_tokens = 0,
                                                                  .completion = PrefillCompletion::kAllowPartial});
            if (admitted.status == PrefillAdmissionStatus::kScheduled) {
                next_quota_ = next_quota_ == 4096 ? 2048 : 4096;
            }
            return;
        }
    }

    void FirstAdmissionSucceeded(std::span<Request* const>, const Request&) override {}

private:
    std::int32_t next_quota_;
};

class EagerQuotaPrefillPolicy final : public PrefillPolicy {
public:
    void Schedule(PrefillSchedulingContext& context) override {
        // A policy may compute its candidate order before admitting anything.
        // Admission must still enforce the existing incomplete-prefill barrier.
        std::vector<PrefillCandidate> pending;
        const auto candidates = context.Candidates();
        for (std::size_t index = 0; index < candidates.size(); ++index) {
            Request* request = candidates[index];
            if (context.Eligible(*request)) pending.push_back({index, request});
        }
        for (const PrefillCandidate candidate : pending) {
            context.Admit(PrefillAllocation{.candidate = candidate,
                                            .max_tokens = 4096,
                                            .yield_tokens = 0,
                                            .completion = PrefillCompletion::kAllowPartial});
        }
    }

    void FirstAdmissionSucceeded(std::span<Request* const>, const Request&) override {}
};

class InjectedPrefillPolicyTest : public PrefillPolicyTest {
protected:
    void SetUp() override {
        config_ = WithHostPackingFromDevice(MakeConfig());
        scheduler_ = std::make_unique<Scheduler>(config_, std::make_unique<AlternatingQuotaPrefillPolicy>());
    }
};

class CheckingPrefillPolicy final : public PrefillPolicy {
public:
    explicit CheckingPrefillPolicy(std::function<void(PrefillSchedulingContext&)> check) : check_{std::move(check)} {}

    void Schedule(PrefillSchedulingContext& context) override { check_(context); }
    void FirstAdmissionSucceeded(std::span<Request* const>, const Request&) override {}

private:
    std::function<void(PrefillSchedulingContext&)> check_;
};

void ExpectSameBudget(const PrefillBudget& actual, const PrefillBudget& expected) {
    CHECK(actual.tokens == expected.tokens);
    CHECK(actual.kv_pages == expected.kv_pages);
    CHECK(actual.request_slots == expected.request_slots);
    CHECK(actual.batch_slots == expected.batch_slots);
    CHECK(actual.stopped == expected.stopped);
}

class PrefillCandidateMembershipTest : public PrefillPolicyTest {};

const auto kPrefillCandidateMembershipTestCases =
    scheduler_test::NumberedCases<PrefillCandidateMembershipTest::ParamType>(
        std::array{std::tuple{Role::kP, false}, std::tuple{Role::kFused, false}});

PARAMETERIZED_TEST_CASE(PrefillCandidateMembershipTest, RejectsInvalidCandidatesWithoutSpendingAdmissionBudget,
                        "LocalRoles") {
    Request outside{RequestSpec{.request_id = "outside", .tokens = MakeTokens(128, 500000)}, 128, false};
    scheduler_ = std::make_unique<Scheduler>(
        config_, std::make_unique<CheckingPrefillPolicy>([&](PrefillSchedulingContext& context) {
            const auto candidates = context.Candidates();
            REQUIRE(candidates.size() == 2u);
            const PrefillBudget before = context.Budget();
            const std::vector<PrefillCandidate> invalid{
                {0, nullptr},
                {0, &outside},
                {candidates.size(), candidates.front()},
                {std::numeric_limits<std::size_t>::max(), candidates.front()},
                {1, candidates.front()},
                {0, candidates.back()},
            };
            for (const PrefillCandidate candidate : invalid) {
                INFO("candidate index " << candidate.index << ", request " << candidate.request);
                CHECK_THROWS_AS(context.Admit(PrefillAllocation{.candidate = candidate,
                                                                .max_tokens = 128,
                                                                .yield_tokens = 0,
                                                                .completion = PrefillCompletion::kAllowPartial}),
                                std::invalid_argument);
                ExpectSameBudget(context.Budget(), before);
            }
            for (std::size_t index = 0; index < candidates.size(); ++index) {
                const PrefillCandidate candidate{index, candidates[index]};
                const auto admitted = context.Admit(PrefillAllocation{.candidate = candidate,
                                                                      .max_tokens = 128,
                                                                      .yield_tokens = 0,
                                                                      .completion = PrefillCompletion::kAllowPartial});
                CHECK(admitted.status == PrefillAdmissionStatus::kScheduled);
            }
        }));
    Prompt("A", 128, 10000);
    Prompt("B", 128, 100000);
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(plan);
    REQUIRE(batch != nullptr);
    CHECK(batch->request_ids == (std::vector<std::string>{"A", "B"}));
    CHECK(batch->input_lengths == (std::vector<std::int32_t>{128, 128}));
}

class PrefillPreviousRoundCandidateTest : public PrefillPolicyTest {};

const auto kPrefillPreviousRoundCandidateTestCases =
    scheduler_test::NumberedCases<PrefillPreviousRoundCandidateTest::ParamType>(
        std::array{std::tuple{Role::kP, false}});

PARAMETERIZED_TEST_CASE(PrefillPreviousRoundCandidateTest, RejectsALiveRequestMissingFromTheCurrentRound,
                        "PrefillWorker") {
    PrefillCandidate previous{0, nullptr};
    scheduler_ = std::make_unique<Scheduler>(
        config_, std::make_unique<CheckingPrefillPolicy>([&](PrefillSchedulingContext& context) {
            const auto candidates = context.Candidates();
            REQUIRE(candidates.size() == 1u);
            const PrefillCandidate candidate{0, candidates.front()};
            if (previous.request != nullptr) {
                REQUIRE(previous.request->Is<fsm::PrefillAwaitingResult>());
                const PrefillBudget before = context.Budget();
                CHECK_THROWS_AS(context.Admit(PrefillAllocation{.candidate = previous,
                                                                .max_tokens = 128,
                                                                .yield_tokens = 0,
                                                                .completion = PrefillCompletion::kAllowPartial}),
                                std::invalid_argument);
                ExpectSameBudget(context.Budget(), before);
            } else {
                previous = candidate;
            }
            const auto admitted = context.Admit(PrefillAllocation{.candidate = candidate,
                                                                  .max_tokens = 128,
                                                                  .yield_tokens = 0,
                                                                  .completion = PrefillCompletion::kAllowPartial});
            CHECK(admitted.status == PrefillAdmissionStatus::kScheduled);
        }));
    Prompt("A", 128, 10000);
    const ExecutionPlan first = PlanOnce();
    const ForwardBatch* first_batch = FindForwardBatch(first);
    REQUIRE(first_batch != nullptr);
    CHECK(first_batch->request_ids == (std::vector<std::string>{"A"}));
    // Keep A alive with its result in flight while B becomes the next candidate.
    Prompt("B", 128, 100000);
    const ExecutionPlan second = PlanOnce();
    const ForwardBatch* second_batch = FindForwardBatch(second);
    REQUIRE(second_batch != nullptr);
    CHECK(second_batch->request_ids == (std::vector<std::string>{"B"}));
    CHECK(second_batch->input_lengths == (std::vector<std::int32_t>{128}));
}

class PrefillDeepQueueCapacityTest : public SchedulerTestSuite,
                                     public scheduler_test::Parameter<PrefillSchedulingPolicyKind> {
protected:
    static void ExpectNoPrefill(const ExecutionPlan& plan) {
        const ForwardBatch* batch = FindForwardBatch(plan);
        CHECK((batch == nullptr || batch->NumExtends() == 0));
    }

    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.role = Role::kP;
        cfg.prefix_granularity = 128;
        cfg.device_allocator.total_pages = 5;
        cfg.disable_l2_cache = true;
        cfg.max_scheduled_tokens = 512;
        cfg.max_batch_size = 8;
        cfg.max_resident_requests = 8;
        cfg.prefill_scheduling_policy = GetParam();
        cfg.cache_groups.push_back(CacheGroupConfig{
            .group_id = "full_attention",
            .block_granularity = cfg.prefix_granularity,
            .total_pages = cfg.device_allocator.total_pages,
            .attn_kind = AttnKind::kFull,
            .transfer_policy = CacheTransferPolicy::FullSuffix,
        });
        SetTestSnapshotPool(cfg);
        return cfg;
    }

    void Prompt(const std::string& id, std::int32_t first, std::int32_t tokens) {
        Submit(RequestSpec{.request_id = id, .tokens = MakeTokens(tokens, first)});
        ExecutionEvent event;
        event.With(pd::BootstrappedEvent{id});
        scheduler_->Advance(std::move(event));
    }

    void AckTransfer(const std::string& id) {
        ExecutionEvent event;
        event.With(pd::SucceededEvent{id});
        scheduler_->Advance(std::move(event));
    }
};

const auto kPrefillDeepQueueCapacityTestCases = scheduler_test::NumberedCases<PrefillDeepQueueCapacityTest::ParamType>(
    std::array{PrefillSchedulingPolicyKind::kFifo, PrefillSchedulingPolicyKind::kShortPrefillFirst});

PARAMETERIZED_TEST_CASE(PrefillDeepQueueCapacityTest, TransferAcknowledgementsResumeADeepQueueInStableOrder,
                        "SerialPolicies") {
    Prompt("holder-A", 10000, 128);
    Prompt("holder-B", 20000, 128);
    const ExecutionPlan holders = PlanOnce();
    const ForwardBatch* holders_batch = FindForwardBatch(holders);
    REQUIRE(holders_batch != nullptr);
    REQUIRE(holders_batch->request_ids == (std::vector<std::string>{"holder-A", "holder-B"}));
    SendForwardDone("holder-A", {900});
    SendForwardDone("holder-B", {900});
    const ExecutionPlan transfers = PlanOnce();
    REQUIRE(transfers.remote_decode);
    CHECK(transfers.remote_decode->request_ids == (std::vector<std::string>{"holder-A", "holder-B"}));

    constexpr std::int32_t kQueueSize = 257;
    for (std::int32_t i = 0; i < kQueueSize; ++i) {
        Prompt("queued-" + std::to_string(i), 100000 + i * 256, i == 0 ? 192 : 128);
    }
    std::vector<std::int32_t> expected;
    if (GetParam() == PrefillSchedulingPolicyKind::kShortPrefillFirst) {
        // Eight shorter first admissions protect the oldest long prompt,
        // even when capacity interruptions split them over several plans.
        for (std::int32_t i = 1; i <= 8; ++i) expected.push_back(i);
        expected.push_back(0);
        for (std::int32_t i = 9; i < kQueueSize; ++i) expected.push_back(i);
    } else {
        for (std::int32_t i = 0; i < kQueueSize; ++i) expected.push_back(i);
    }
    const auto queued_id = [](std::int32_t index) { return "queued-" + std::to_string(index); };
    const auto queued_tokens = [](std::int32_t index) { return index == 0 ? 192 : 128; };
    ExpectNoPrefill(PlanOnce());
    AckTransfer("holder-A");
    const ExecutionPlan first = PlanOnce();
    const ForwardBatch* first_batch = FindForwardBatch(first);
    REQUIRE(first_batch != nullptr);
    REQUIRE(first_batch->request_ids == (std::vector<std::string>{queued_id(expected.front())}));
    CHECK(first_batch->input_lengths == (std::vector<std::int32_t>{queued_tokens(expected.front())}));
    SendForwardDone(queued_id(expected.front()), {900});
    const ExecutionPlan first_transfer = PlanOnce();
    REQUIRE(first_transfer.remote_decode);
    CHECK(first_transfer.remote_decode->request_ids == (std::vector<std::string>{queued_id(expected.front())}));
    ExpectNoPrefill(first_transfer);
    AckTransfer("holder-B");
    AckTransfer(queued_id(expected.front()));

    for (std::int32_t next = 1; next < kQueueSize;) {
        const ExecutionPlan plan = PlanOnce();
        const ForwardBatch* batch = FindForwardBatch(plan);
        {
            INFO("next queued request " << next);
            REQUIRE(batch != nullptr);
        }
        REQUIRE(batch->NumExtends() == 2u);
        CHECK(batch->request_ids ==
              (std::vector<std::string>{queued_id(expected[next]), queued_id(expected[next + 1])}));
        CHECK(batch->input_lengths ==
              (std::vector<std::int32_t>{queued_tokens(expected[next]), queued_tokens(expected[next + 1])}));
        for (const std::string& id : batch->request_ids) SendForwardDone(id, {900});
        const ExecutionPlan transfer = PlanOnce();
        REQUIRE(transfer.remote_decode);
        // Transfers keep submission order independently of local prefill rank.
        const auto older = std::min(expected[next], expected[next + 1]);
        const auto newer = std::max(expected[next], expected[next + 1]);
        CHECK(transfer.remote_decode->request_ids == (std::vector<std::string>{queued_id(older), queued_id(newer)}));
        ExpectNoPrefill(transfer);
        for (const std::string& id : transfer.remote_decode->request_ids) AckTransfer(id);
        next += 2;
    }
    ExpectNoPrefill(PlanOnce());
}

const auto kInjectedPrefillPolicyTestCases = scheduler_test::NumberedCases<InjectedPrefillPolicyTest::ParamType>(
    std::array{std::tuple{Role::kP, false}, std::tuple{Role::kFused, false}});

PARAMETERIZED_TEST_CASE(InjectedPrefillPolicyTest, AStatefulPolicyKeepsItsQuotaAcrossSerialRounds, "LocalRoles") {
    Prompt("A", 16384, 10000);
    CHECK(Round() == (std::vector<PrefillSlice>{{"A", 0, 4096}}));
    CHECK(Round() == (std::vector<PrefillSlice>{{"A", 4096, 6144}}));
    CHECK(Round() == (std::vector<PrefillSlice>{{"A", 6144, 10240}}));
    CHECK(Round() == (std::vector<PrefillSlice>{{"A", 10240, 12288}}));
    CHECK(Round() == (std::vector<PrefillSlice>{{"A", 12288, 16384}}));
}

PARAMETERIZED_TEST_CASE(InjectedPrefillPolicyTest, AnIncompletePrefillStillPreventsASecondPartialAdmission,
                        "LocalRoles") {
    scheduler_ = std::make_unique<Scheduler>(config_, std::make_unique<EagerQuotaPrefillPolicy>());
    Prompt("A", 16384, 10000);
    Prompt("B", 8192, 100000);
    CHECK(Round() == (std::vector<PrefillSlice>{{"A", 0, 4096}}));
    CHECK(Round() == (std::vector<PrefillSlice>{{"A", 4096, 8192}}));
}

class CountingWholePromptContext final : public PrefillSchedulingContext {
public:
    CountingWholePromptContext(PrefillSchedulingContext& inner, std::int64_t& probes, std::int64_t& estimates,
                               std::int64_t& bounded_estimates)
        : inner_{inner}, probes_{probes}, estimates_{estimates}, bounded_estimates_{bounded_estimates} {}

    std::span<Request* const> Candidates() const override { return inner_.Candidates(); }
    const SchedulerConfig& Config() const override { return inner_.Config(); }
    PrefillBudget Budget() const override { return inner_.Budget(); }
    bool Eligible(const Request& request) const override { return inner_.Eligible(request); }
    bool PrefillAllowed(const Request& request) const override { return inner_.PrefillAllowed(request); }
    std::int32_t EstimateRemaining(Request& request) override {
        ++estimates_;
        return inner_.EstimateRemaining(request);
    }
    std::optional<std::int32_t> EstimateRemainingWithin(Request& request, std::int32_t max_remaining) override {
        ++bounded_estimates_;
        return inner_.EstimateRemainingWithin(request, max_remaining);
    }
    CarryCacheState CarryState() const override { return inner_.CarryState(); }
    std::int32_t MaxYieldTokens(Request& holder) override { return inner_.MaxYieldTokens(holder); }
    std::optional<std::int32_t> WholePromptTokens(Request& request, Request* resident_holder) override {
        ++probes_;
        return inner_.WholePromptTokens(request, resident_holder);
    }
    PrefillAdmission Admit(const PrefillAllocation& allocation) override { return inner_.Admit(allocation); }

private:
    PrefillSchedulingContext& inner_;
    std::int64_t& probes_;
    std::int64_t& estimates_;
    std::int64_t& bounded_estimates_;
};

class CountingPrefillPolicy final : public PrefillPolicy {
public:
    CountingPrefillPolicy(std::unique_ptr<PrefillPolicy> inner, std::int64_t& probes, std::int64_t& estimates,
                          std::int64_t& bounded_estimates)
        : inner_{std::move(inner)}, probes_{probes}, estimates_{estimates}, bounded_estimates_{bounded_estimates} {}

    void Schedule(PrefillSchedulingContext& context) override {
        CountingWholePromptContext wrapped{context, probes_, estimates_, bounded_estimates_};
        inner_->Schedule(wrapped);
    }
    void FirstAdmissionSucceeded(std::span<Request* const> fifo, const Request& admitted) override {
        inner_->FirstAdmissionSucceeded(fifo, admitted);
    }

private:
    std::unique_ptr<PrefillPolicy> inner_;
    std::int64_t& probes_;
    std::int64_t& estimates_;
    std::int64_t& bounded_estimates_;
};

class ShortPrefillCarryReuseTest : public SchedulerTestSuite {
protected:
    static constexpr std::int32_t kPage = 4;
    static constexpr std::int32_t kBudget = 32;

    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.role = Role::kP;
        cfg.prefix_granularity = kPage;
        cfg.device_allocator.total_pages = pages_;
        cfg.disable_l2_cache = true;
        cfg.max_scheduled_tokens = kBudget;
        cfg.max_batch_size = batch_;
        cfg.max_resident_requests = batch_;
        cfg.max_kv_page_num = kv_pages_;
        cfg.prefill_chunk_yield_tokens = yield_;
        cfg.prefill_scheduling_policy = PrefillSchedulingPolicyKind::kShortPrefillFirst;
        cfg.short_prefill_aging = ShortPrefillAging::kWaitTime;
        cfg.short_prefill_wait_seconds = 60;
        cfg.cache_groups.push_back(CacheGroupConfig{
            .group_id = "full_attention",
            .block_granularity = kPage,
            .total_pages = cfg.device_allocator.total_pages,
            .attn_kind = AttnKind::kFull,
            .transfer_policy = CacheTransferPolicy::FullSuffix,
        });
        SetTestSnapshotPool(cfg);
        return cfg;
    }

    void RestartWithCounter() {
        whole_prompt_probes_ = 0;
        estimate_probes_ = 0;
        bounded_estimate_probes_ = 0;
        config_ = WithHostPackingFromDevice(MakeConfig());
        scheduler_ = std::make_unique<Scheduler>(
            config_,
            std::make_unique<CountingPrefillPolicy>(
                MakePrefillPolicy(PrefillSchedulingPolicyKind::kShortPrefillFirst, ShortPrefillAging::kWaitTime),
                whole_prompt_probes_, estimate_probes_, bounded_estimate_probes_));
    }

    void Prompt(const std::string& id, std::vector<std::int32_t> tokens) {
        Submit(RequestSpec{.request_id = id, .tokens = std::move(tokens)});
        ExecutionEvent event;
        event.With(pd::BootstrappedEvent{id});
        scheduler_->Advance(std::move(event));
    }

    std::vector<PrefillSlice> Round(bool ack = true) {
        const ExecutionPlan plan = PlanOnce();
        std::vector<PrefillSlice> rows;
        if (const ForwardBatch* batch = FindForwardBatch(plan)) {
            for (std::size_t i = 0; i < batch->NumExtends(); ++i) {
                rows.push_back({batch->request_ids[i], batch->extend_prefix_lens[i] + batch->extend_replay_lens[i],
                                batch->extend_prefix_lens[i] + batch->input_lengths[i]});
            }
        }
        if (plan.remote_decode && ack) {
            for (const std::string& id : plan.remote_decode->request_ids) {
                ExecutionEvent event;
                event.With(pd::SucceededEvent{id});
                scheduler_->Advance(std::move(event));
            }
        }
        for (const PrefillSlice& row : rows) {
            const auto* batch = FindForwardBatch(plan);
            const auto it = std::ranges::find(batch->request_ids, row.id);
            const auto idx = static_cast<std::size_t>(it - batch->request_ids.begin());
            const bool complete = row.end == batch->prefill_lengths[idx];
            SendForwardDone(row.id, complete ? std::vector<std::int32_t>{900} : std::vector<std::int32_t>{});
        }
        return rows;
    }

    std::int32_t pages_{10};
    std::int32_t batch_{64};
    std::int32_t kv_pages_{0};
    std::int32_t yield_{16};
    std::int64_t whole_prompt_probes_{0};
    std::int64_t estimate_probes_{0};
    std::int64_t bounded_estimate_probes_{0};
};

// Across 128 rejected cold overdue holders in a tight pool (3 free 4-token
// pages), ranked carry reuses the sorted short-prompt list and WholePromptTokens
// estimates instead of rebuilding and re-probing 128 * 16 = 2,048 times.
TEST_CASE_METHOD(scheduler_test::Prepared<ShortPrefillCarryReuseTest>,
                 "ShortPrefillCarryReuseTest.ReusesWholePromptEstimatesAcrossRejectedOverdueHolders") {
    pages_ = 13;  // 12 usable pages (48-token capacity): 9 pinned by transfer, 3 free.
    batch_ = 64;
    kv_pages_ = 0;
    RestartWithCounter();

    Prompt("pin", MakeTokens(32, 500));
    CHECK(Round(/*ack=*/false) == (std::vector<PrefillSlice>{{"pin", 0, 32}}));
    CHECK(Round(/*ack=*/false).empty());

    for (int i = 0; i < 128; ++i) {
        const std::string id = "old" + std::to_string(i);
        Prompt(id, MakeTokens(40, 10000 + 200 * i));
        SchedulerTestAccess::BackdateSubmission(*scheduler_, id, 60);
    }
    for (int i = 0; i < 128; ++i) {
        Prompt("s" + std::to_string(i), MakeTokens(1, 50000 + 100 * i));
    }

    whole_prompt_probes_ = 0;
    CHECK(Round(/*ack=*/false) == (std::vector<PrefillSlice>{{"s0", 0, 1}, {"s1", 0, 1}, {"s2", 0, 1}}));
    // Reusing the carry cache across 128 rejected holders stays bounded by the
    // yield capacity (at most 16 probes instead of 128 * 16 = 2,048).
    CHECK(whole_prompt_probes_ <= 16);
}

// Reusing the carry cache across failed new-holder attempts still reapplies
// holder-specific KV page limits: a second holder with a looser page budget
// probes a previously page-skipped candidate once while reusing cached
// WholePromptTokens results for candidates already probed.
TEST_CASE_METHOD(scheduler_test::Prepared<ShortPrefillCarryReuseTest>,
                 "ShortPrefillCarryReuseTest.ReappliesHolderPageLimitsWhileReusingCachedProbes") {
    pages_ = 25;  // 24 usable: 10 pinned (seed_small + decode slot) + 9 evictable (earlier_big) + 5 free.
    batch_ = 32;
    kv_pages_ = 24;
    RestartWithCounter();

    const std::vector<std::int32_t> seed_small = MakeTokens(36, 5000);
    Prompt("seed_small", seed_small);
    CHECK(Round(/*ack=*/false) == (std::vector<PrefillSlice>{{"seed_small", 0, 32}}));
    CHECK(Round(/*ack=*/false) == (std::vector<PrefillSlice>{{"seed_small", 32, 36}}));
    CHECK(Round(/*ack=*/false).empty());

    const std::vector<std::int32_t> earlier_big = MakeTokens(36, 8000);
    Prompt("earlier_big", earlier_big);
    CHECK(Round(/*ack=*/true) == (std::vector<PrefillSlice>{{"earlier_big", 0, 32}}));
    CHECK(Round(/*ack=*/true) == (std::vector<PrefillSlice>{{"earlier_big", 32, 36}}));
    CHECK(Round(/*ack=*/true).empty());

    // old_big (80 tokens = 20 pages, page_budget = 4) skips cached_short
    // (38 tokens = 10 pages > 4), probes cold_tiny (2 tokens, 1 page), and
    // fails on capacity (needs 7 pages > 5 free while pinning earlier_big).
    // old_smaller (44 tokens = 11 pages, page_budget = 13) reuses cold_tiny's
    // cached probe, probes cached_short once, and carries both.
    auto old_big_tokens = earlier_big;
    const auto old_big_tail = MakeTokens(44, 12000);
    old_big_tokens.insert(old_big_tokens.end(), old_big_tail.begin(), old_big_tail.end());
    Prompt("old_big", std::move(old_big_tokens));

    Prompt("old_smaller", MakeTokens(44, 20000));
    Prompt("cold_tiny", MakeTokens(2, 30000));

    auto cached_short_tokens = seed_small;
    cached_short_tokens.push_back(40001);
    cached_short_tokens.push_back(40002);
    Prompt("cached_short", std::move(cached_short_tokens));

    SchedulerTestAccess::BackdateSubmission(*scheduler_, "old_big", 60);
    SchedulerTestAccess::BackdateSubmission(*scheduler_, "old_smaller", 60);

    whole_prompt_probes_ = 0;
    CHECK(Round(/*ack=*/false) ==
          (std::vector<PrefillSlice>{{"cold_tiny", 0, 2}, {"cached_short", 36, 38}, {"old_smaller", 0, 28}}));
    CHECK(whole_prompt_probes_ <= 2);
}

// After an admission evicts cached pages, rebuilding the new-holder carry plan
// refreshes remaining work once before sorting and reuses that refreshed plan
// across subsequent rejected holders without re-probing.
TEST_CASE_METHOD(scheduler_test::Prepared<ShortPrefillCarryReuseTest>,
                 "ShortPrefillCarryReuseTest.RefreshesAndReusesCarryPlanAfterEvictingAdmission") {
    pages_ = 12;  // 11 usable: 4 pin + 3 p_cand + 4 p_holder leaf pages.
    batch_ = 32;
    kv_pages_ = 0;
    yield_ = 12;
    RestartWithCounter();

    const std::vector<std::int32_t> p_cand = MakeTokens(12, 5000);
    Prompt("p_cand", p_cand);
    CHECK(Round(/*ack=*/true) == (std::vector<PrefillSlice>{{"p_cand", 0, 12}}));
    CHECK(Round(/*ack=*/true).empty());

    auto p_holder = p_cand;
    const auto p_holder_tail = MakeTokens(16, 6000);
    p_holder.insert(p_holder.end(), p_holder_tail.begin(), p_holder_tail.end());
    Prompt("p_holder", p_holder);
    CHECK(Round(/*ack=*/true) == (std::vector<PrefillSlice>{{"p_holder", 12, 28}}));
    CHECK(Round(/*ack=*/true).empty());

    Prompt("pin", MakeTokens(12, 400));
    CHECK(Round(/*ack=*/false) == (std::vector<PrefillSlice>{{"pin", 0, 12}}));
    CHECK(Round(/*ack=*/false).empty());

    // evictor (overdue, 16 tokens = 5 pages) evicts all 4 leaf pages of
    // p_holder and 1 page of p_cand (leaving 2 pages = 8 cached tokens of
    // p_cand and 0 free pages). Each blocked_i extends p_holder by 3 tokens
    // (remaining 3 -> 23 > 16 after eviction), pins the remaining 2 p_cand
    // pages, and fails on capacity. On blocked_0, carry rebuilds once with
    // refreshed remaining work (cached_cand grows 5 -> 9 > cold_a=cold_b=6, so
    // only cold_a and cold_b are probed), and blocked_1..blocked_7 reuse that
    // refreshed plan without re-estimating or re-probing.
    Prompt("evictor", MakeTokens(16, 1000));
    SchedulerTestAccess::BackdateSubmission(*scheduler_, "evictor", 60);
    for (int i = 0; i < 8; ++i) {
        auto tokens = p_holder;
        const auto tail = MakeTokens(3, 10000 + 100 * i);
        tokens.insert(tokens.end(), tail.begin(), tail.end());
        Prompt("blocked" + std::to_string(i), std::move(tokens));
    }
    auto cached_cand = p_cand;
    const auto cand_tail = MakeTokens(5, 20000);
    cached_cand.insert(cached_cand.end(), cand_tail.begin(), cand_tail.end());
    Prompt("cached_cand", std::move(cached_cand));
    Prompt("cold_a", MakeTokens(6, 30000));
    Prompt("cold_b", MakeTokens(6, 40000));

    // Initial load estimates each candidate once; rebuilding carry after the
    // evicting admission refreshes only once (reused across blocked1..7) and
    // probes whole-prompt eligibility only for the two cold candidates that
    // remain short enough after eviction (at most 2 probes, not 16).
    whole_prompt_probes_ = 0;
    estimate_probes_ = 0;
    bounded_estimate_probes_ = 0;
    CHECK(Round(/*ack=*/false) == (std::vector<PrefillSlice>{{"evictor", 0, 16}, {"cold_a", 0, 6}}));
    CHECK(whole_prompt_probes_ <= 2);
    CHECK(estimate_probes_ <= 12);
    CHECK(bounded_estimate_probes_ <= 12);
}

// Empty resident carry memoizes while cache state, waiting set, and yield/page
// bounds stay unchanged (zero re-estimates), and invalidates immediately when:
// (a) a newly submitted/bootstrapped prompt arrives,
// (b) a resident chunk publishes pages that bring a waiting prompt within yield,
// (c) max_yield grows across rounds, or
// (d) page_budget grows across rounds under max_kv_page_num > 0.
TEST_CASE_METHOD(scheduler_test::Prepared<ShortPrefillCarryReuseTest>,
                 "ShortPrefillCarryReuseTest.EmptyResidentCarryMemoizesAndInvalidatesOnQueueCacheAndBudgetGrowth") {
    // 1. With prefix caching off, a resident advancing across rounds does not
    // mutate cache membership, so consecutive empty carry scans hit the memo
    // until a new short prompt arrives.
    {
        pages_ = 64;
        batch_ = 32;
        kv_pages_ = 0;
        yield_ = 12;
        config_ = WithHostPackingFromDevice(MakeConfig());
        config_.disable_prefix_cache = true;
        whole_prompt_probes_ = 0;
        estimate_probes_ = 0;
        bounded_estimate_probes_ = 0;
        scheduler_ = std::make_unique<Scheduler>(
            config_, std::make_unique<CountingPrefillPolicy>(
                         MakePrefillPolicy(PrefillSchedulingPolicyKind::kShortPrefillFirst, ShortPrefillAging::kBypass),
                         whole_prompt_probes_, estimate_probes_, bounded_estimate_probes_));

        Prompt("res", MakeTokens(160, 1000));
        CHECK(Round(/*ack=*/true) == (std::vector<PrefillSlice>{{"res", 0, 32}}));
        for (int i = 0; i < 8; ++i) {
            Prompt("long" + std::to_string(i), MakeTokens(20, 10000 + 100 * i));
        }

        // First resident round scans all 8 waiting prompts and records empty memo.
        bounded_estimate_probes_ = 0;
        CHECK(Round(/*ack=*/true) == (std::vector<PrefillSlice>{{"res", 32, 64}}));
        CHECK(bounded_estimate_probes_ == 8);

        // Second resident round hits the empty memo without re-estimating any waiter.
        bounded_estimate_probes_ = 0;
        CHECK(Round(/*ack=*/true) == (std::vector<PrefillSlice>{{"res", 64, 96}}));
        CHECK(bounded_estimate_probes_ == 0);

        // Submitting and bootstrapping a short prompt invalidates the memo and
        // carries the newcomer immediately.
        Prompt("short_new", MakeTokens(4, 90000));
        CHECK(Round(/*ack=*/true) == (std::vector<PrefillSlice>{{"short_new", 0, 4}, {"res", 96, 124}}));
    }

    // 2. Cache publication invalidates the empty memo: a waiting prompt sharing
    // the resident's prefix starts uncarryable (remaining 40 > yield 12) and
    // becomes carryable as soon as the resident publishes [0, 32) (remaining 8 <= 12).
    {
        pages_ = 64;
        batch_ = 32;
        kv_pages_ = 0;
        yield_ = 12;
        RestartWithCounter();

        const auto resident_tokens = MakeTokens(128, 20000);
        Prompt("res", resident_tokens);
        CHECK(Round(/*ack=*/true) == (std::vector<PrefillSlice>{{"res", 0, 32}}));

        std::vector<std::int32_t> follow_up(resident_tokens.begin(), resident_tokens.begin() + 32);
        const auto tail = MakeTokens(8, 50000);
        follow_up.insert(follow_up.end(), tail.begin(), tail.end());
        Prompt("follow_up", std::move(follow_up));

        // Round 2: res has not published [0, 32) yet, so follow_up has 40
        // uncached tokens (> 12) and cannot carry. Admitting res[32, 64)
        // publishes [0, 32).
        CHECK(Round(/*ack=*/true) == (std::vector<PrefillSlice>{{"res", 32, 64}}));
        // Round 3: cache membership changed; follow_up now has 8 uncached
        // tokens (<= 12) and must be carried immediately.
        CHECK(Round(/*ack=*/true) == (std::vector<PrefillSlice>{{"follow_up", 32, 40}, {"res", 64, 88}}));
    }

    // 3. Growing max_yield invalidates the empty memo: with replayable SWA
    // (window = 12, MinPrefillChunkTokens = 24), res1 starts at unaligned
    // first_pos = 26 (min_chunk = 52 - 26 = 26, max_yield = 6), so waiter8
    // 3. Growing max_yield invalidates the empty memo: with replayable SWA
    // (window = 8, MinPrefillChunkTokens = 16), res1 starts at unaligned
    // first_pos = 30 (min_end = 48, max_yield = 14), so waiter16 cannot carry
    // and memoizes empty at max_yield = 14. After res1 finishes [62, 70)
    // (8 tokens), overdue res2 starts aligned [0, 24) (max_yield = 8 < 16) and
    // then as a resident at 24 has max_yield = 16 > 14, invalidating the memo
    // and carrying waiter16.
    {
        pages_ = 64;
        batch_ = 32;
        kv_pages_ = 0;
        yield_ = 16;
        config_ = WithHostPackingFromDevice(MakeConfig());
        config_.disable_prefix_cache = true;
        config_.cache_groups.push_back(CacheGroupConfig{
            .group_id = "swa_replayable",
            .block_granularity = kPage,
            .total_pages = config_.device_allocator.total_pages,
            .attn_kind = AttnKind::kSlidingWindow,
            .sliding_window_tokens = 8,
            .replayable = true,
            .transfer_policy = CacheTransferPolicy::FullSuffix,
        });
        whole_prompt_probes_ = 0;
        estimate_probes_ = 0;
        bounded_estimate_probes_ = 0;
        scheduler_ = std::make_unique<Scheduler>(
            config_,
            std::make_unique<CountingPrefillPolicy>(
                MakePrefillPolicy(PrefillSchedulingPolicyKind::kShortPrefillFirst, ShortPrefillAging::kWaitTime),
                whole_prompt_probes_, estimate_probes_, bounded_estimate_probes_));

        Prompt("pad", MakeTokens(2, 100));
        Prompt("res1", MakeTokens(70, 1000));
        CHECK(Round(/*ack=*/true) == (std::vector<PrefillSlice>{{"pad", 0, 2}, {"res1", 0, 30}}));

        Prompt("waiter16", MakeTokens(16, 30000));
        Prompt("res2", MakeTokens(100, 5000));
        SchedulerTestAccess::BackdateSubmission(*scheduler_, "res2", 60);

        // Round 2: res1 at unaligned 30 has max_yield = 14 < 16 -> empty memo at max_yield = 14.
        CHECK(Round(/*ack=*/true) == (std::vector<PrefillSlice>{{"res1", 30, 62}}));
        // Round 3: res1 finishes [62, 70), leaving 24 tokens; overdue res2 has
        // max_yield = 24 - 16 = 8 < 16 and starts aligned [0, 24).
        CHECK(Round(/*ack=*/true) == (std::vector<PrefillSlice>{{"res1", 62, 70}, {"res2", 0, 24}}));
        // Round 4: resident res2 at aligned 24 has max_yield = 16 > 14 -> memo
        // invalidates and waiter16 carries beside res2[24, 40).
        CHECK(Round(/*ack=*/true) == (std::vector<PrefillSlice>{{"waiter16", 0, 16}, {"res2", 24, 40}}));
    }

    // 4. Growing page_budget invalidates the empty memo under max_kv_page_num:
    // res_a at [64, 96) leaves page_budget = 2 (< 3 pages for waiter12) and
    // records an empty memo; after res_a finishes [96, 100) and overdue res_b
    // takes the remaining 1 KV page ([0, 4)), resident res_b[4, 36) needs 9
    // pages (page_budget = 17 > 2), invalidating the memo and carrying waiter12.
    {
        pages_ = 64;
        batch_ = 32;
        kv_pages_ = 26;
        yield_ = 16;
        config_ = WithHostPackingFromDevice(MakeConfig());
        config_.disable_prefix_cache = true;
        whole_prompt_probes_ = 0;
        estimate_probes_ = 0;
        bounded_estimate_probes_ = 0;
        scheduler_ = std::make_unique<Scheduler>(
            config_,
            std::make_unique<CountingPrefillPolicy>(
                MakePrefillPolicy(PrefillSchedulingPolicyKind::kShortPrefillFirst, ShortPrefillAging::kWaitTime),
                whole_prompt_probes_, estimate_probes_, bounded_estimate_probes_));

        Prompt("res_a", MakeTokens(100, 1000));
        CHECK(Round(/*ack=*/true) == (std::vector<PrefillSlice>{{"res_a", 0, 32}}));
        CHECK(Round(/*ack=*/true) == (std::vector<PrefillSlice>{{"res_a", 32, 64}}));

        Prompt("waiter12", MakeTokens(12, 30000));
        Prompt("res_b", MakeTokens(100, 5000));
        SchedulerTestAccess::BackdateSubmission(*scheduler_, "res_b", 60);

        // Round 3: res_a[64, 96) uses 24 pages -> page_budget = 2 < 3 -> empty memo at page_budget = 2.
        CHECK(Round(/*ack=*/true) == (std::vector<PrefillSlice>{{"res_a", 64, 96}}));
        // Round 4: res_a finishes [96, 100) (25 pages); overdue res_b starts [0, 4) in the remaining 1 KV page.
        CHECK(Round(/*ack=*/true) == (std::vector<PrefillSlice>{{"res_a", 96, 100}, {"res_b", 0, 4}}));
        // Round 5: resident res_b[4, 36) needs 9 pages -> page_budget = 17 > 2 -> memo invalidates and carries
        // waiter12.
        CHECK(Round(/*ack=*/true) == (std::vector<PrefillSlice>{{"waiter12", 0, 12}, {"res_b", 4, 24}}));
    }
}

// Differential check: EstimateRemainingWithin must agree with EstimateRemaining
// across random cache publications, evictions, published tails, Host L2 hits,
// and replayable sliding windows, for every max_remaining bound around the exact
// remaining work.
TEST_CASE("PrefillPolicy.EstimateRemainingWithinMatchesEstimateRemainingAcrossCacheStates") {
    constexpr std::int32_t kPage = 8;
    for (const bool with_replayable : {false, true}) {
        for (const bool with_host : {false, true}) {
            SchedulerConfig cfg{};
            cfg.role = Role::kP;
            cfg.prefix_granularity = kPage;
            cfg.device_allocator.total_pages = 32;
            cfg.host_allocator.total_pages = with_host ? 32 : 1;
            cfg.snapshot_allocator.total_pages = 1;
            cfg.disable_l2_cache = !with_host;
            cfg.host_write_policy = with_host ? SchedulerConfig::HostWritePolicy::kWriteBack
                                              : SchedulerConfig::HostWritePolicy::kWriteThrough;
            cfg.max_scheduled_tokens = 32;
            cfg.max_batch_size = 16;
            cfg.max_resident_requests = 16;
            cfg.prefill_scheduling_policy = PrefillSchedulingPolicyKind::kShortPrefillFirst;
            cfg.prefill_chunk_yield_tokens = 16;
            cfg.prefix_replay_tokens = 1;
            cfg.cache_groups.push_back(CacheGroupConfig{
                .group_id = "full_attention",
                .block_granularity = kPage,
                .total_pages = cfg.device_allocator.total_pages,
                .attn_kind = AttnKind::kFull,
                .transfer_policy = CacheTransferPolicy::FullSuffix,
            });
            if (with_replayable) {
                cfg.cache_groups.push_back(CacheGroupConfig{
                    .group_id = "swa_replayable",
                    .block_granularity = kPage,
                    .total_pages = cfg.device_allocator.total_pages,
                    .attn_kind = AttnKind::kSlidingWindow,
                    .sliding_window_tokens = 8,
                    .replayable = true,
                    .transfer_policy = CacheTransferPolicy::FullSuffix,
                });
            }
            cfg = WithHostPackingFromDevice(cfg);

            auto inner = MakePrefillPolicy(PrefillSchedulingPolicyKind::kShortPrefillFirst, ShortPrefillAging::kBypass);
            std::int64_t checked_pairs = 0;
            auto verifier = std::make_unique<CheckingPrefillPolicy>([&](PrefillSchedulingContext& ctx) {
                for (Request* req : ctx.Candidates()) {
                    if (!req->Is<fsm::Submitted>() || !ctx.Eligible(*req)) continue;
                    const std::int32_t exact = ctx.EstimateRemaining(*req);
                    const std::array<std::int32_t, 7> bounds{
                        0,
                        1,
                        exact == std::numeric_limits<std::int32_t>::max() ? 16 : std::max(exact - 1, 0),
                        exact == std::numeric_limits<std::int32_t>::max() ? 16 : exact,
                        exact == std::numeric_limits<std::int32_t>::max() ? 16 : exact + 1,
                        16,
                        req->PrefillSize(),
                    };
                    for (const std::int32_t bound : bounds) {
                        const auto got = ctx.EstimateRemainingWithin(*req, bound);
                        const std::optional<std::int32_t> expected =
                            exact <= bound ? std::optional{exact} : std::nullopt;
                        INFO("with_replayable=" << with_replayable << " with_host=" << with_host << " req=" << req->Id()
                                                << " bound=" << bound << " exact=" << exact);
                        REQUIRE(got == expected);
                        ++checked_pairs;
                    }
                }
                inner->Schedule(ctx);
            });
            Scheduler scheduler(cfg, std::move(verifier));

            std::mt19937 rng(0x5346u + (with_replayable ? 10u : 0u) + (with_host ? 100u : 0u));
            std::vector<std::vector<std::int32_t>> corpus;
            for (int c = 0; c < 4; ++c) {
                corpus.push_back(MakeTokens(40, 1000 + 200 * c));
            }
            int seq = 0;
            for (int round = 0; round < 35; ++round) {
                if (round < 20) {
                    for (int k = 0; k < 2; ++k) {
                        const auto& base = corpus[rng() % corpus.size()];
                        const std::size_t shared_len = static_cast<std::size_t>(rng() % (base.size() + 1));
                        const std::int32_t suffix_len = 1 + static_cast<std::int32_t>(rng() % 28);
                        std::vector<std::int32_t> toks(base.begin(), base.begin() + shared_len);
                        const auto suf = MakeTokens(suffix_len, 50000 + 100 * seq);
                        toks.insert(toks.end(), suf.begin(), suf.end());
                        const std::string id = "r" + std::to_string(seq++);
                        scheduler.SubmitRequests({RequestSpec{.request_id = id, .tokens = std::move(toks)}});
                        ExecutionEvent ev;
                        ev.With(pd::BootstrappedEvent{id});
                        scheduler.Advance(std::move(ev));
                    }
                }
                const ExecutionPlan plan =
                    scheduler.NextExecutionPlan({.allow_prefill = true, .apply_prefill_watermark = false});
                if (plan.remote_decode) {
                    ExecutionEvent ev;
                    for (const std::string& id : plan.remote_decode->request_ids) ev.With(pd::SucceededEvent{id});
                    scheduler.Advance(std::move(ev));
                }
                for (const auto& op : plan.Operations()) {
                    if (const auto* wb = std::get_if<CacheOperation>(&op)) {
                        if (const auto* batch = std::get_if<WriteBackBatch>(wb)) {
                            ExecutionEvent ev;
                            for (const std::uint32_t op_id : batch->op_ids) {
                                ev.With(cache::WriteBackDone{.op_id = op_id});
                            }
                            scheduler.Advance(std::move(ev));
                        } else if (const auto* lb = std::get_if<LoadBackBatch>(wb)) {
                            ExecutionEvent ev;
                            for (const std::uint32_t op_id : lb->op_ids) {
                                ev.With(cache::LoadBackDone{.op_id = op_id});
                            }
                            scheduler.Advance(std::move(ev));
                        }
                    } else if (const auto* batch = std::get_if<ForwardBatch>(&op)) {
                        ExecutionEvent ev;
                        for (std::size_t i = 0; i < batch->NumExtends(); ++i) {
                            const bool complete =
                                batch->extend_prefix_lens[i] + batch->input_lengths[i] == batch->prefill_lengths[i];
                            ev.With(forward::ExtendResult{
                                .request_id = batch->request_ids[i],
                                .tokens = complete ? std::vector<std::int32_t>{900} : std::vector<std::int32_t>{}});
                        }
                        scheduler.Advance(std::move(ev));
                    }
                }
            }
            CHECK(checked_pairs > 200);
        }
    }
}

}  // namespace
}  // namespace tokenspeed::test
