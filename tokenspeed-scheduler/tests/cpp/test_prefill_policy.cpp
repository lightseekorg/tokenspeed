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

#include "core/profile_span.h"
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

class PrefillPolicyTest : public SchedulerTestSuite, public ::testing::WithParamInterface<std::tuple<Role, bool>> {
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
            EXPECT_EQ(Round(), (std::vector<PrefillSlice>{{"B", 0, 8192}}));
            EXPECT_EQ(Round(), (std::vector<PrefillSlice>{{"A", 0, 8192}}));
            EXPECT_EQ(Round(), (std::vector<PrefillSlice>{{"A", 8192, 16384}}));
        } else {
            EXPECT_EQ(Round(), (std::vector<PrefillSlice>{{"A", 0, 8192}}));
            EXPECT_EQ(Round(), (std::vector<PrefillSlice>{{"A", 8192, 16384}}));
            EXPECT_EQ(Round(), (std::vector<PrefillSlice>{{"B", 0, 8192}}));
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

TEST_P(PrefillPolicyTest, ChoosesPromptOrderWhenSchedulerIsConstructed) {
    ExpectPromptOrder(config_.enable_short_prefill_first);
}

TEST_P(PrefillPolicyTest, IncompletePrefillKeepsItsPlaceWhenAShortPromptArrives) {
    Prompt("A", 16384, 10000);
    EXPECT_EQ(Round(), (std::vector<PrefillSlice>{{"A", 0, 8192}}));
    Prompt("B", 1024, 100000);
    EXPECT_EQ(Round(), (std::vector<PrefillSlice>{{"A", 8192, 16384}}));
    EXPECT_EQ(Round(), (std::vector<PrefillSlice>{{"B", 0, 1024}}));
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

TEST_P(ExplicitPrefillPolicyTest, ChoosesPromptOrderWithTheExplicitSelector) {
    ExpectPromptOrder(config_.prefill_scheduling_policy == PrefillSchedulingPolicyKind::kShortPrefillFirst);
}

TEST_P(ExplicitPrefillPolicyTest, RejectsTheLegacySelectorAlongsideAnExplicitPolicy) {
    auto cfg = config_;
    ASSERT_NO_THROW(cfg.Validate());
    cfg.enable_short_prefill_first = true;
    EXPECT_THROW(Scheduler{cfg}, std::invalid_argument);
}

TEST_P(ExplicitPrefillPolicyTest, RejectsAnUnknownExplicitPolicy) {
    auto cfg = config_;
    ASSERT_NO_THROW(cfg.Validate());
    cfg.prefill_scheduling_policy = static_cast<PrefillSchedulingPolicyKind>(99);
    EXPECT_THROW(cfg.Validate(), std::invalid_argument);
}

TEST_P(ExplicitPrefillPolicyTest, CapacityValidationKeepsPriorityOverAnInvalidPolicy) {
    auto cfg = config_;
    cfg.max_scheduled_tokens = 0;
    cfg.prefill_scheduling_policy = static_cast<PrefillSchedulingPolicyKind>(99);
    std::string validation_error;
    try {
        cfg.Validate();
        FAIL() << "expected the invalid capacity to be rejected";
    } catch (const std::invalid_argument& error) {
        validation_error = error.what();
    }
    try {
        Scheduler scheduler{cfg};
        FAIL() << "expected the invalid scheduler configuration to be rejected";
    } catch (const std::invalid_argument& error) {
        EXPECT_EQ(error.what(), validation_error);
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
    EXPECT_EQ(actual.tokens, expected.tokens);
    EXPECT_EQ(actual.kv_pages, expected.kv_pages);
    EXPECT_EQ(actual.request_slots, expected.request_slots);
    EXPECT_EQ(actual.batch_slots, expected.batch_slots);
    EXPECT_EQ(actual.stopped, expected.stopped);
}

class PrefillCandidateMembershipTest : public PrefillPolicyTest {};

TEST_P(PrefillCandidateMembershipTest, RejectsInvalidCandidatesWithoutSpendingAdmissionBudget) {
    Request outside{RequestSpec{.request_id = "outside", .tokens = MakeTokens(128, 500000)}, 128, false};
    scheduler_ = std::make_unique<Scheduler>(
        config_, std::make_unique<CheckingPrefillPolicy>([&](PrefillSchedulingContext& context) {
            const auto candidates = context.Candidates();
            ASSERT_EQ(candidates.size(), 2u);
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
                SCOPED_TRACE(::testing::Message()
                             << "candidate index " << candidate.index << ", request " << candidate.request);
                EXPECT_THROW(context.Admit(PrefillAllocation{.candidate = candidate,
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
                EXPECT_EQ(admitted.status, PrefillAdmissionStatus::kScheduled);
            }
        }));
    Prompt("A", 128, 10000);
    Prompt("B", 128, 100000);
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(plan);
    ASSERT_NE(batch, nullptr);
    EXPECT_EQ(batch->request_ids, (std::vector<std::string>{"A", "B"}));
    EXPECT_EQ(batch->input_lengths, (std::vector<std::int32_t>{128, 128}));
}

class PrefillPreviousRoundCandidateTest : public PrefillPolicyTest {};

TEST_P(PrefillPreviousRoundCandidateTest, RejectsALiveRequestMissingFromTheCurrentRound) {
    PrefillCandidate previous{0, nullptr};
    scheduler_ = std::make_unique<Scheduler>(
        config_, std::make_unique<CheckingPrefillPolicy>([&](PrefillSchedulingContext& context) {
            const auto candidates = context.Candidates();
            ASSERT_EQ(candidates.size(), 1u);
            const PrefillCandidate candidate{0, candidates.front()};
            if (previous.request != nullptr) {
                ASSERT_TRUE(previous.request->Is<fsm::PrefillAwaitingResult>());
                const PrefillBudget before = context.Budget();
                EXPECT_THROW(context.Admit(PrefillAllocation{.candidate = previous,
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
            EXPECT_EQ(admitted.status, PrefillAdmissionStatus::kScheduled);
        }));
    Prompt("A", 128, 10000);
    const ExecutionPlan first = PlanOnce();
    const ForwardBatch* first_batch = FindForwardBatch(first);
    ASSERT_NE(first_batch, nullptr);
    EXPECT_EQ(first_batch->request_ids, (std::vector<std::string>{"A"}));
    // Keep A alive with its result in flight while B becomes the next candidate.
    Prompt("B", 128, 100000);
    const ExecutionPlan second = PlanOnce();
    const ForwardBatch* second_batch = FindForwardBatch(second);
    ASSERT_NE(second_batch, nullptr);
    EXPECT_EQ(second_batch->request_ids, (std::vector<std::string>{"B"}));
    EXPECT_EQ(second_batch->input_lengths, (std::vector<std::int32_t>{128}));
}

class PrefillDeepQueueCapacityTest : public SchedulerTestSuite,
                                     public ::testing::WithParamInterface<PrefillSchedulingPolicyKind> {
protected:
    static void ExpectNoPrefill(const ExecutionPlan& plan) {
        const ForwardBatch* batch = FindForwardBatch(plan);
        EXPECT_TRUE(batch == nullptr || batch->NumExtends() == 0);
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

TEST_P(PrefillDeepQueueCapacityTest, TransferAcknowledgementsResumeADeepQueueInStableOrder) {
    Prompt("holder-A", 10000, 128);
    Prompt("holder-B", 20000, 128);
    const ExecutionPlan holders = PlanOnce();
    const ForwardBatch* holders_batch = FindForwardBatch(holders);
    ASSERT_NE(holders_batch, nullptr);
    ASSERT_EQ(holders_batch->request_ids, (std::vector<std::string>{"holder-A", "holder-B"}));
    SendForwardDone("holder-A", {900});
    SendForwardDone("holder-B", {900});
    const ExecutionPlan transfers = PlanOnce();
    ASSERT_TRUE(transfers.remote_decode);
    EXPECT_EQ(transfers.remote_decode->request_ids, (std::vector<std::string>{"holder-A", "holder-B"}));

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
    ASSERT_NE(first_batch, nullptr);
    ASSERT_EQ(first_batch->request_ids, (std::vector<std::string>{queued_id(expected.front())}));
    EXPECT_EQ(first_batch->input_lengths, (std::vector<std::int32_t>{queued_tokens(expected.front())}));
    SendForwardDone(queued_id(expected.front()), {900});
    const ExecutionPlan first_transfer = PlanOnce();
    ASSERT_TRUE(first_transfer.remote_decode);
    EXPECT_EQ(first_transfer.remote_decode->request_ids, (std::vector<std::string>{queued_id(expected.front())}));
    ExpectNoPrefill(first_transfer);
    AckTransfer("holder-B");
    AckTransfer(queued_id(expected.front()));

    for (std::int32_t next = 1; next < kQueueSize;) {
        const ExecutionPlan plan = PlanOnce();
        const ForwardBatch* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr) << "next queued request " << next;
        ASSERT_EQ(batch->NumExtends(), 2u);
        EXPECT_EQ(batch->request_ids,
                  (std::vector<std::string>{queued_id(expected[next]), queued_id(expected[next + 1])}));
        EXPECT_EQ(batch->input_lengths,
                  (std::vector<std::int32_t>{queued_tokens(expected[next]), queued_tokens(expected[next + 1])}));
        for (const std::string& id : batch->request_ids) SendForwardDone(id, {900});
        const ExecutionPlan transfer = PlanOnce();
        ASSERT_TRUE(transfer.remote_decode);
        // Transfers keep submission order independently of local prefill rank.
        const auto older = std::min(expected[next], expected[next + 1]);
        const auto newer = std::max(expected[next], expected[next + 1]);
        EXPECT_EQ(transfer.remote_decode->request_ids, (std::vector<std::string>{queued_id(older), queued_id(newer)}));
        ExpectNoPrefill(transfer);
        for (const std::string& id : transfer.remote_decode->request_ids) AckTransfer(id);
        next += 2;
    }
    ExpectNoPrefill(PlanOnce());
}

TEST_P(InjectedPrefillPolicyTest, AStatefulPolicyKeepsItsQuotaAcrossSerialRounds) {
    Prompt("A", 16384, 10000);
    EXPECT_EQ(Round(), (std::vector<PrefillSlice>{{"A", 0, 4096}}));
    EXPECT_EQ(Round(), (std::vector<PrefillSlice>{{"A", 4096, 6144}}));
    EXPECT_EQ(Round(), (std::vector<PrefillSlice>{{"A", 6144, 10240}}));
    EXPECT_EQ(Round(), (std::vector<PrefillSlice>{{"A", 10240, 12288}}));
    EXPECT_EQ(Round(), (std::vector<PrefillSlice>{{"A", 12288, 16384}}));
}

TEST_P(InjectedPrefillPolicyTest, AnIncompletePrefillStillPreventsASecondPartialAdmission) {
    scheduler_ = std::make_unique<Scheduler>(config_, std::make_unique<EagerQuotaPrefillPolicy>());
    Prompt("A", 16384, 10000);
    Prompt("B", 8192, 100000);
    EXPECT_EQ(Round(), (std::vector<PrefillSlice>{{"A", 0, 4096}}));
    EXPECT_EQ(Round(), (std::vector<PrefillSlice>{{"A", 4096, 8192}}));
}

std::size_t* g_probe_span_counter = nullptr;

class PrefillPolicyBoundedProbeTest : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.role = Role::kP;
        cfg.prefix_granularity = 128;
        cfg.prefix_replay_tokens = 128;
        cfg.device_allocator.total_pages = 256;
        cfg.disable_l2_cache = true;
        // After admitting one 192-token prompt, 64 tokens remain (< 128 replay window).
        cfg.max_scheduled_tokens = 256;
        cfg.max_batch_size = 32;
        cfg.max_resident_requests = 32;
        cfg.cache_groups.push_back(CacheGroupConfig{
            .group_id = "swa",
            .block_granularity = 64,
            .total_pages = 256,
            .cache_blocks_per_lcm_block = 2,
            .attn_kind = AttnKind::kSlidingWindow,
            .sliding_window_tokens = 128,
            .replayable = true,
            .transfer_policy = CacheTransferPolicy::FullSuffix,
        });
        cfg.cache_groups.push_back(CacheGroupConfig{
            .group_id = "full",
            .block_granularity = 128,
            .total_pages = 256,
            .cache_blocks_per_lcm_block = 2,
            .attn_kind = AttnKind::kFull,
            .transfer_policy = CacheTransferPolicy::FullSuffix,
        });
        SetTestSnapshotPool(cfg);
        return cfg;
    }

    void BootstrappedPrompt(const std::string& id, std::vector<std::int32_t> tokens) {
        Submit(RequestSpec{.request_id = id, .tokens = std::move(tokens), .max_new_tokens = 1});
        ExecutionEvent boot;
        boot.With(pd::BootstrappedEvent{id});
        scheduler_->Advance(std::move(boot));
    }
};

TEST_F(PrefillPolicyBoundedProbeTest, StopsProbingDeepQueueOnceRoundHasWorkAndBudgetFallsBelowReplayWindow) {
    // Seed a 256-token cached prefix so subsequent prompts get a 256-token hit
    // and require a 128-token SWA replay window (> 64 remaining token budget).
    const std::vector<std::int32_t> shared_prefix = MakeTokens(256, 1);
    {
        std::vector<std::int32_t> seed_tokens = shared_prefix;
        seed_tokens.push_back(99999);
        BootstrappedPrompt("seed", std::move(seed_tokens));
        ASSERT_NE(FindForwardBatch(PlanOnce()), nullptr);
        SendForwardDone("seed", {});
        ASSERT_NE(FindForwardBatch(PlanOnce()), nullptr);
        SendForwardDone("seed", {1});
        const ExecutionPlan tx = PlanOnce();
        ASSERT_TRUE(tx.remote_decode);
        ExecutionEvent ok;
        ok.With(pd::SucceededEvent{"seed"});
        scheduler_->Advance(std::move(ok));
    }

    // Submit 1 cold 192-token prompt (leaves 64 tokens < 128 replay window)
    // followed by 30 cached-prefix prompts that each need >= 129 tokens (128 replay + 1).
    BootstrappedPrompt("lead", MakeTokens(192, 50000));
    for (int i = 0; i < 30; ++i) {
        std::vector<std::int32_t> tokens = shared_prefix;
        tokens.push_back(60000 + i);
        BootstrappedPrompt("q" + std::to_string(i), std::move(tokens));
    }

    std::size_t probe_calls = 0;
    struct ScopedSink {
        explicit ScopedSink(std::size_t* counter) {
            g_probe_span_counter = counter;
            SetProfileSpanSink([](const char* name, std::int64_t, std::int64_t) {
                if (std::string_view{name} == "Scheduler::matchPrefixAtAdmission") {
                    ++(*g_probe_span_counter);
                }
            });
        }
        ~ScopedSink() {
            SetProfileSpanSink(nullptr);
            g_probe_span_counter = nullptr;
        }
    };

    ExecutionPlan plan;
    {
        ScopedSink sink{&probe_calls};
        plan = PlanOnce();
    }
    const ForwardBatch* batch = FindForwardBatch(plan);
    ASSERT_NE(batch, nullptr);
    EXPECT_EQ(batch->request_ids, (std::vector<std::string>{"lead"}));
    // Must probe "lead" plus at most kMaxNewPromptSkipsWhenBusy (8) skipped prompts,
    // NOT all 30 queued prompts.
    EXPECT_LE(probe_calls, 10u);
    EXPECT_GT(probe_calls, 1u);
}

INSTANTIATE_TEST_SUITE_P(SerialPolicies, PrefillDeepQueueCapacityTest,
                         ::testing::Values(PrefillSchedulingPolicyKind::kFifo,
                                           PrefillSchedulingPolicyKind::kShortPrefillFirst));

INSTANTIATE_TEST_SUITE_P(LocalRoles, PrefillPolicyTest,
                         ::testing::Combine(::testing::Values(Role::kP, Role::kFused), ::testing::Bool()));
INSTANTIATE_TEST_SUITE_P(LocalRoles, ExplicitPrefillPolicyTest,
                         ::testing::Combine(::testing::Values(Role::kP, Role::kFused), ::testing::Bool()));
INSTANTIATE_TEST_SUITE_P(LocalRoles, InjectedPrefillPolicyTest,
                         ::testing::Combine(::testing::Values(Role::kP, Role::kFused), ::testing::Values(false)));
INSTANTIATE_TEST_SUITE_P(LocalRoles, PrefillCandidateMembershipTest,
                         ::testing::Combine(::testing::Values(Role::kP, Role::kFused), ::testing::Values(false)));
INSTANTIATE_TEST_SUITE_P(PrefillWorker, PrefillPreviousRoundCandidateTest,
                         ::testing::Combine(::testing::Values(Role::kP), ::testing::Values(false)));

}  // namespace
}  // namespace tokenspeed::test
