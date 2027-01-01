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
    CountingWholePromptContext(PrefillSchedulingContext& inner, std::int64_t& probes, std::int64_t& estimates)
        : inner_{inner}, probes_{probes}, estimates_{estimates} {}

    std::span<Request* const> Candidates() const override { return inner_.Candidates(); }
    const SchedulerConfig& Config() const override { return inner_.Config(); }
    PrefillBudget Budget() const override { return inner_.Budget(); }
    bool Eligible(const Request& request) const override { return inner_.Eligible(request); }
    bool PrefillAllowed(const Request& request) const override { return inner_.PrefillAllowed(request); }
    std::int32_t EstimateRemaining(Request& request) override {
        ++estimates_;
        return inner_.EstimateRemaining(request);
    }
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
};

class CountingPrefillPolicy final : public PrefillPolicy {
public:
    CountingPrefillPolicy(std::unique_ptr<PrefillPolicy> inner, std::int64_t& probes, std::int64_t& estimates)
        : inner_{std::move(inner)}, probes_{probes}, estimates_{estimates} {}

    void Schedule(PrefillSchedulingContext& context) override {
        CountingWholePromptContext wrapped{context, probes_, estimates_};
        inner_->Schedule(wrapped);
    }
    void FirstAdmissionSucceeded(std::span<Request* const> fifo, const Request& admitted) override {
        inner_->FirstAdmissionSucceeded(fifo, admitted);
    }

private:
    std::unique_ptr<PrefillPolicy> inner_;
    std::int64_t& probes_;
    std::int64_t& estimates_;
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
        config_ = WithHostPackingFromDevice(MakeConfig());
        scheduler_ = std::make_unique<Scheduler>(
            config_,
            std::make_unique<CountingPrefillPolicy>(
                MakePrefillPolicy(PrefillSchedulingPolicyKind::kShortPrefillFirst, ShortPrefillAging::kWaitTime),
                whole_prompt_probes_, estimate_probes_));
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
    CHECK(whole_prompt_probes_ == 16);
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
    CHECK(whole_prompt_probes_ == 2);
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

    // 12 initial candidates loaded once + 10 remaining <= 12 refreshed once on
    // blocked0 (7 remaining blocked1..7 + cached_cand + cold_a + cold_b) = 22.
    // WholePromptTokens probes only cold_a and cold_b once (2 total, not 16).
    whole_prompt_probes_ = 0;
    estimate_probes_ = 0;
    CHECK(Round(/*ack=*/false) == (std::vector<PrefillSlice>{{"evictor", 0, 16}, {"cold_a", 0, 6}}));
    CHECK(whole_prompt_probes_ == 2);
    CHECK(estimate_probes_ == 22);
}

}  // namespace
}  // namespace tokenspeed::test
