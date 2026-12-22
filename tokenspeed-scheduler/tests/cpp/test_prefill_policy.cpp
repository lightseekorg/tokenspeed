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
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <ostream>
#include <span>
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
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
    cfg.prefill_scheduling_policy = static_cast<PrefillSchedulingPolicyKind>(99);
    EXPECT_THROW(cfg.Validate(), std::invalid_argument);
}

TEST_P(ExplicitPrefillPolicyTest, CapacityValidationKeepsPriorityOverAnInvalidPolicy) {
    auto cfg = config_;
    cfg.max_scheduled_tokens = 0;
    // NOLINTNEXTLINE(clang-analyzer-optin.core.EnumCastOutOfRange)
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

struct PrefillObservation {
    std::int32_t admit_calls{0};
    std::int32_t capacity_blocked_calls{0};
    bool last_device_capacity_exhausted{false};
};

class ObservingPrefillContext final : public PrefillSchedulingContext {
public:
    ObservingPrefillContext(PrefillSchedulingContext& inner, PrefillObservation& obs) : inner_{inner}, obs_{obs} {}

    std::span<Request* const> Candidates() const override { return inner_.Candidates(); }
    const SchedulerConfig& Config() const override { return inner_.Config(); }
    PrefillBudget Budget() const override { return inner_.Budget(); }
    bool Eligible(const Request& request) const override { return inner_.Eligible(request); }
    bool PrefillAllowed(const Request& request) const override { return inner_.PrefillAllowed(request); }
    std::chrono::steady_clock::time_point Now() const override { return inner_.Now(); }
    std::int32_t EstimateRemaining(Request& request) override { return inner_.EstimateRemaining(request); }
    std::optional<std::int32_t> WholePromptTokens(Request& request, Request* resident_holder) override {
        return inner_.WholePromptTokens(request, resident_holder);
    }
    PrefillAdmission Admit(const PrefillAllocation& allocation) override {
        ++obs_.admit_calls;
        const PrefillAdmission result = inner_.Admit(allocation);
        if (result.status == PrefillAdmissionStatus::kCapacityBlocked) {
            ++obs_.capacity_blocked_calls;
            obs_.last_device_capacity_exhausted = result.device_capacity_exhausted;
        }
        return result;
    }

private:
    PrefillSchedulingContext& inner_;
    PrefillObservation& obs_;
};

class ObservingPrefillPolicy final : public PrefillPolicy {
public:
    ObservingPrefillPolicy(std::unique_ptr<PrefillPolicy> inner, PrefillObservation& obs)
        : inner_{std::move(inner)}, obs_{obs} {}

    void Schedule(PrefillSchedulingContext& context) override {
        ObservingPrefillContext wrapped{context, obs_};
        inner_->Schedule(wrapped);
    }

    void FirstAdmissionSucceeded(std::span<Request* const> fifo, const Request& admitted) override {
        inner_->FirstAdmissionSucceeded(fifo, admitted);
    }

private:
    std::unique_ptr<PrefillPolicy> inner_;
    PrefillObservation& obs_;
};

class WaitingQueueCapacityTest
    : public SchedulerTestSuite,
      public ::testing::WithParamInterface<std::tuple<PrefillSchedulingPolicyKind, ShortPrefillAging>> {
protected:
    SchedulerConfig MakeTightConfig(Role role, std::int32_t total_pages) {
        SchedulerConfig cfg{};
        cfg.role = role;
        cfg.prefix_granularity = 16;
        cfg.device_allocator.total_pages = total_pages;
        cfg.disable_l2_cache = true;
        cfg.enable_mixed_prefill_decode = (role == Role::kFused);
        cfg.max_scheduled_tokens = 256;
        cfg.max_batch_size = 8;
        cfg.max_resident_requests = 8;
        cfg.prefill_scheduling_policy = std::get<0>(GetParam());
        cfg.short_prefill_aging = std::get<1>(GetParam());
        if (cfg.short_prefill_aging == ShortPrefillAging::kWaitTime) {
            cfg.short_prefill_wait_seconds = 60;
        }
        cfg.cache_groups.push_back(CacheGroupConfig{
            .group_id = "full_attention",
            .block_granularity = cfg.prefix_granularity,
            .total_pages = total_pages,
            .attn_kind = AttnKind::kFull,
            .transfer_policy = CacheTransferPolicy::FullSuffix,
        });
        SetTestSnapshotPool(cfg);
        return WithHostPackingFromDevice(cfg);
    }

    void ResetWithObserver(const SchedulerConfig& cfg) {
        config_ = cfg;
        obs_ = {};
        auto policy = MakePrefillPolicy(*cfg.prefill_scheduling_policy, cfg.short_prefill_aging);
        scheduler_ =
            std::make_unique<Scheduler>(config_, std::make_unique<ObservingPrefillPolicy>(std::move(policy), obs_));
    }

    PrefillObservation obs_;
};

TEST_P(WaitingQueueCapacityTest, KvFullStopsNewPromptScanAfterFirstCapacityBlockerOnFused) {
    // 12 usable pages (+1 null = 13 total). Two aligned 80-token holders use 6
    // pages each (5 prompt + 1 decode reserve, no copy-in block -> 12 pages),
    // leaving 0 empty pages and 0 evictable cache entries while 6 request slots
    // stay open.
    ResetWithObserver(MakeTightConfig(Role::kFused, /*total_pages=*/13));
    Submit(RequestSpec{.request_id = "holder-0", .tokens = MakeTokens(80, 100)});
    Submit(RequestSpec{.request_id = "holder-1", .tokens = MakeTokens(80, 500)});
    const ExecutionPlan first = PlanOnce();
    ASSERT_NE(FindForwardBatch(first), nullptr);
    ASSERT_EQ(scheduler_->EmptyLcmBlocks(), 0);
    SendForwardDone("holder-0", {900});
    SendForwardDone("holder-1", {901});

    for (int i = 0; i < 32; ++i) {
        Submit(RequestSpec{
            .request_id = "wait-" + std::to_string(i),
            .tokens = MakeTokens(16 + (i % 4) * 16, 10000 + i * 256),
        });
    }

    obs_ = {};
    const ExecutionPlan round = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(round);
    ASSERT_NE(batch, nullptr);
    EXPECT_EQ(batch->NumExtends(), 0u);
    EXPECT_EQ(batch->request_ids, (std::vector<std::string>{"holder-0", "holder-1"}));
    EXPECT_EQ(obs_.admit_calls, 1) << "kv_full must stop after the first capacity-blocked Submitted candidate";
    EXPECT_EQ(obs_.capacity_blocked_calls, 1);
    EXPECT_TRUE(obs_.last_device_capacity_exhausted);
}

TEST_P(WaitingQueueCapacityTest, KvFullStillRecordsFirstBlockerForRetractionOnFused) {
    // Without mixed mode, once residents exhaust their reserved decode token
    // they cannot decode on the next round and become retractable. Even though
    // scanning stops after the first blocked candidate, that candidate must
    // still be recorded as capacity_blocker so retraction runs and admits the
    // policy's top-ranked waiting prompt.
    auto cfg = MakeTightConfig(Role::kFused, /*total_pages=*/13);
    cfg.enable_mixed_prefill_decode = false;
    cfg.disable_prefix_cache = true;
    ResetWithObserver(cfg);

    // Without prefix caching there is no prompt-end copy-in block: 95 tokens +
    // 1 decode reserve = 6 pages each (12 usable pages, 0 free).
    Submit(RequestSpec{.request_id = "holder-0", .tokens = MakeTokens(95, 100)});
    Submit(RequestSpec{.request_id = "holder-1", .tokens = MakeTokens(95, 500)});
    ASSERT_NE(FindForwardBatch(PlanOnce()), nullptr);
    ASSERT_EQ(scheduler_->EmptyLcmBlocks(), 0);
    SendForwardDone("holder-0", {900});
    SendForwardDone("holder-1", {901});
    // Consume the 1 reserved decode token on both holders so their next decode
    // needs a fresh page and fails, leaving both idle and retractable.
    ASSERT_NE(FindForwardBatch(PlanOnce()), nullptr);
    SendForwardDone("holder-0", {902});
    SendForwardDone("holder-1", {903});

    Submit(RequestSpec{.request_id = "long-first", .tokens = MakeTokens(80, 10000)});
    Submit(RequestSpec{.request_id = "short-second", .tokens = MakeTokens(15, 20000)});

    obs_ = {};
    const ExecutionPlan retracted = PlanOnce();
    EXPECT_NE(FindSnapshotStore(retracted), nullptr) << "a holder must be retracted to admit the capacity blocker";
    const ForwardBatch* batch = FindForwardBatch(retracted);
    ASSERT_NE(batch, nullptr);
    const std::string expected_admitted =
        std::get<0>(GetParam()) == PrefillSchedulingPolicyKind::kShortPrefillFirst ? "short-second" : "long-first";
    EXPECT_EQ(batch->request_ids, (std::vector<std::string>{expected_admitted}));
    EXPECT_EQ(obs_.admit_calls, 1);
}

TEST_P(WaitingQueueCapacityTest, KvFullStopsNewPromptScanOnPrefillRole) {
    // 5 usable pages (+1 null = 6 total). Resident P prompt uses 5 pages and
    // awaits transfer ACK, leaving 0 free and 0 evictable with open slots.
    ResetWithObserver(MakeTightConfig(Role::kP, /*total_pages=*/6));
    Submit(RequestSpec{.request_id = "holder", .tokens = MakeTokens(64, 100), .max_new_tokens = 1});
    {
        ExecutionEvent ev;
        ev.With(pd::BootstrappedEvent{"holder"});
        scheduler_->Advance(std::move(ev));
    }
    ASSERT_NE(FindForwardBatch(PlanOnce()), nullptr);
    ASSERT_EQ(scheduler_->EmptyLcmBlocks(), 0);
    SendForwardDone("holder", {900});
    const ExecutionPlan xfer = PlanOnce();
    ASSERT_TRUE(xfer.remote_decode.has_value());

    for (int i = 0; i < 24; ++i) {
        const std::string id = "wait-" + std::to_string(i);
        Submit(RequestSpec{.request_id = id, .tokens = MakeTokens(16 + (i % 3) * 16, 10000 + i * 256)});
        ExecutionEvent ev;
        ev.With(pd::BootstrappedEvent{id});
        scheduler_->Advance(std::move(ev));
    }

    obs_ = {};
    const ExecutionPlan blocked = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(blocked);
    EXPECT_TRUE(batch == nullptr || batch->NumExtends() == 0u);
    EXPECT_EQ(obs_.admit_calls, 1);
    EXPECT_TRUE(obs_.last_device_capacity_exhausted);
}

TEST_F(SchedulerTestSuite, HeadOfLineBypassStillWorksWithFreeOrEvictablePages) {
    // 14 usable pages (+1 null = 15 total). Two aligned 80-token holders use 6
    // pages each (5 prompt + 1 decode reserve, no copy-in block -> 12 pages),
    // leaving 2 free pages. A large waiting prompt (96 tokens = 7 pages) fails
    // admission, while a small waiting prompt behind it (16 tokens = 2 pages)
    // fits and must still be admitted in the same round.
    SchedulerConfig cfg{};
    cfg.role = Role::kFused;
    cfg.prefix_granularity = 16;
    cfg.device_allocator.total_pages = 15;
    cfg.disable_l2_cache = true;
    cfg.enable_mixed_prefill_decode = true;
    cfg.max_scheduled_tokens = 256;
    cfg.max_batch_size = 8;
    cfg.max_resident_requests = 8;
    cfg.prefill_scheduling_policy = PrefillSchedulingPolicyKind::kFifo;
    cfg.cache_groups.push_back(CacheGroupConfig{
        .group_id = "full_attention",
        .block_granularity = cfg.prefix_granularity,
        .total_pages = cfg.device_allocator.total_pages,
        .attn_kind = AttnKind::kFull,
        .transfer_policy = CacheTransferPolicy::FullSuffix,
    });
    SetTestSnapshotPool(cfg);
    config_ = WithHostPackingFromDevice(cfg);
    PrefillObservation obs;
    scheduler_ = std::make_unique<Scheduler>(
        config_, std::make_unique<ObservingPrefillPolicy>(
                     MakePrefillPolicy(PrefillSchedulingPolicyKind::kFifo, ShortPrefillAging::kBypass), obs));

    // Aligned 80 tokens + 1 decode reserve = 6 pages each -> 12 used, 2 free.
    Submit(RequestSpec{.request_id = "holder-0", .tokens = MakeTokens(80, 100)});
    Submit(RequestSpec{.request_id = "holder-1", .tokens = MakeTokens(80, 500)});
    ASSERT_NE(FindForwardBatch(PlanOnce()), nullptr);
    ASSERT_EQ(scheduler_->EmptyLcmBlocks(), 2);
    SendForwardDone("holder-0", {900});
    SendForwardDone("holder-1", {901});

    Submit(RequestSpec{.request_id = "big", .tokens = MakeTokens(96, 5000)});
    Submit(RequestSpec{.request_id = "small", .tokens = MakeTokens(16, 9000)});

    obs = {};
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(plan);
    ASSERT_NE(batch, nullptr);
    EXPECT_EQ(obs.admit_calls, 2);
    EXPECT_FALSE(obs.last_device_capacity_exhausted);
    EXPECT_EQ(std::ranges::find(batch->request_ids, "big"), batch->request_ids.end());
    EXPECT_NE(std::ranges::find(batch->request_ids, "small"), batch->request_ids.end());
    for (const std::string& rid : batch->request_ids) {
        SendForwardDone(rid, {902});
    }
    SendFinish("small");
    SendAbortEvent("big");
    SendFinish("holder-0");
    SendFinish("holder-1");
    // Drain finishes and reset with fresh scheduler to test the 0-free,
    // 2-evictable case cleanly: seed 2 cached full pages first, then fill the
    // remaining 12 pages with two aligned 80-token holders so EmptyLcmBlocks()
    // == 0 while 2 unpinned evictable pages remain.
    scheduler_ = std::make_unique<Scheduler>(
        config_, std::make_unique<ObservingPrefillPolicy>(
                     MakePrefillPolicy(PrefillSchedulingPolicyKind::kFifo, ShortPrefillAging::kBypass), obs));
    Submit(RequestSpec{.request_id = "seed", .tokens = MakeTokens(32, 15000), .max_new_tokens = 1});
    const ExecutionPlan seed_plan = PlanOnce();
    ASSERT_NE(FindForwardBatch(seed_plan), nullptr);
    SendForwardDone("seed", {903});
    SendFinish("seed");
    Submit(RequestSpec{.request_id = "holder-0", .tokens = MakeTokens(80, 100)});
    Submit(RequestSpec{.request_id = "holder-1", .tokens = MakeTokens(80, 500)});
    ASSERT_NE(FindForwardBatch(PlanOnce()), nullptr);
    SendForwardDone("holder-0", {904});
    SendForwardDone("holder-1", {905});
    ASSERT_EQ(scheduler_->EmptyLcmBlocks(), 0);

    Submit(RequestSpec{.request_id = "big2", .tokens = MakeTokens(96, 25000)});
    Submit(RequestSpec{.request_id = "small2", .tokens = MakeTokens(16, 30000)});
    obs = {};
    const ExecutionPlan evict_plan = PlanOnce();
    const ForwardBatch* evict_batch = FindForwardBatch(evict_plan);
    ASSERT_NE(evict_batch, nullptr);
    EXPECT_EQ(obs.admit_calls, 2);
    EXPECT_FALSE(obs.last_device_capacity_exhausted);
    EXPECT_EQ(std::ranges::find(evict_batch->request_ids, "big2"), evict_batch->request_ids.end());
    EXPECT_NE(std::ranges::find(evict_batch->request_ids, "small2"), evict_batch->request_ids.end());
}

TEST_F(SchedulerTestSuite, MultiGroupOneEmptyParentStillStopsWhenTwoSharedGroupsNeedParents) {
    // Two shared groups (Full + SWA) with packing 1. Both groups have 0 free
    // slots in bound parents and 0 evictable entries. A single empty LCM
    // parent cannot fund >= 1 block in BOTH groups, so Admit() must report
    // device_capacity_exhausted and stop scanning after the first blocked prompt.
    SchedulerConfig cfg{};
    cfg.role = Role::kP;
    cfg.prefix_granularity = 16;
    cfg.device_allocator.total_pages = 6;  // 5 usable parents
    cfg.disable_l2_cache = true;
    cfg.max_scheduled_tokens = 256;
    cfg.max_batch_size = 8;
    cfg.max_resident_requests = 8;
    cfg.prefill_scheduling_policy = PrefillSchedulingPolicyKind::kFifo;
    cfg.cache_groups.push_back(CacheGroupConfig{
        .group_id = "full_attention",
        .block_granularity = 16,
        .total_pages = 6,
        .attn_kind = AttnKind::kFull,
        .transfer_policy = CacheTransferPolicy::FullSuffix,
    });
    cfg.cache_groups.push_back(CacheGroupConfig{
        .group_id = "swa_attention",
        .block_granularity = 16,
        .total_pages = 6,
        .attn_kind = AttnKind::kSlidingWindow,
        .sliding_window_tokens = 32,
        .transfer_policy = CacheTransferPolicy::FullSuffix,
    });
    SetTestSnapshotPool(cfg);
    config_ = WithHostPackingFromDevice(cfg);
    PrefillObservation obs;
    scheduler_ = std::make_unique<Scheduler>(
        config_, std::make_unique<ObservingPrefillPolicy>(
                     MakePrefillPolicy(PrefillSchedulingPolicyKind::kFifo, ShortPrefillAging::kBypass), obs));

    // 16-token prompt + 1 decode reserve = 2 blocks in Full + 2 blocks in SWA
    // = 4 of 5 usable parents, leaving exactly 1 empty parent.
    Submit(RequestSpec{.request_id = "holder", .tokens = MakeTokens(16, 100), .max_new_tokens = 1});
    {
        ExecutionEvent ev;
        ev.With(pd::BootstrappedEvent{"holder"});
        scheduler_->Advance(std::move(ev));
    }
    ASSERT_NE(FindForwardBatch(PlanOnce()), nullptr);
    ASSERT_EQ(scheduler_->EmptyLcmBlocks(), 1);
    SendForwardDone("holder", {900});
    ASSERT_TRUE(PlanOnce().remote_decode.has_value());

    for (int i = 0; i < 16; ++i) {
        const std::string id = "wait-" + std::to_string(i);
        Submit(RequestSpec{.request_id = id, .tokens = MakeTokens(8, 10000 + i * 64)});
        ExecutionEvent ev;
        ev.With(pd::BootstrappedEvent{id});
        scheduler_->Advance(std::move(ev));
    }

    obs = {};
    const ExecutionPlan blocked = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(blocked);
    EXPECT_TRUE(batch == nullptr || batch->NumExtends() == 0u);
    EXPECT_EQ(obs.admit_calls, 1);
    EXPECT_TRUE(obs.last_device_capacity_exhausted);
}

TEST_F(SchedulerTestSuite, DecodeRoleStopsWhenKvFullAndPreservesBypassWhenPagesRemain) {
    // 12 usable pages (+1 null = 13 total) on Role::kD.
    SchedulerConfig cfg{};
    cfg.role = Role::kD;
    cfg.prefix_granularity = 16;
    cfg.device_allocator.total_pages = 13;
    cfg.disable_l2_cache = true;
    cfg.max_scheduled_tokens = 256;
    cfg.max_batch_size = 8;
    cfg.max_resident_requests = 8;
    cfg.cache_groups.push_back(CacheGroupConfig{
        .group_id = "full_attention",
        .block_granularity = 16,
        .total_pages = 13,
        .attn_kind = AttnKind::kFull,
        .transfer_policy = CacheTransferPolicy::FullSuffix,
    });
    SetTestSnapshotPool(cfg);
    config_ = WithHostPackingFromDevice(cfg);
    scheduler_ = std::make_unique<Scheduler>(config_);

    const auto submit_bootstrapped = [&](const std::string& id, std::int32_t tokens, std::int32_t first) {
        Submit(RequestSpec{.request_id = id, .tokens = MakeTokens(tokens, first)});
        ExecutionEvent ev;
        ev.With(pd::BootstrappedEvent{id});
        scheduler_->Advance(std::move(ev));
    };

    // Land two holders using 5 pages each (64 tokens + 1 decode reserve = 5
    // pages each with 16 tokens of spare room -> 10 pages used, 2 free; D-role
    // landings carry no copy-in and default max_remote_admissions_per_round = 1
    // lands one per round).
    submit_bootstrapped("holder-0", 64, 100);
    submit_bootstrapped("holder-1", 64, 500);
    const ExecutionPlan land0 = PlanOnce();
    ASSERT_TRUE(land0.remote_prefill.has_value());
    ASSERT_EQ(land0.remote_prefill->request_ids, (std::vector<std::string>{"holder-0"}));
    const ExecutionPlan land1 = PlanOnce();
    ASSERT_TRUE(land1.remote_prefill.has_value());
    ASSERT_EQ(land1.remote_prefill->request_ids, (std::vector<std::string>{"holder-1"}));
    ASSERT_EQ(scheduler_->EmptyLcmBlocks(), 2);
    {
        ExecutionEvent ev;
        ev.With(pd::RemotePrefillDoneEvent{"holder-0", 900});
        ev.With(pd::RemotePrefillDoneEvent{"holder-1", 901});
        scheduler_->Advance(std::move(ev));
    }

    // With 2 free pages, `big` (96 tokens = 7 pages) is blocked, but `small`
    // (31 tokens + 1 decode reserve = 2 pages) behind `big` must still bypass
    // and land, consuming the last 2 free pages.
    submit_bootstrapped("big", 96, 5000);
    submit_bootstrapped("small", 31, 9000);
    EXPECT_FALSE(SchedulerTestAccess::HasPreparedPrefixKeys(*scheduler_, "big"));
    const ExecutionPlan bypass_plan = PlanOnce();
    EXPECT_TRUE(SchedulerTestAccess::HasPreparedPrefixKeys(*scheduler_, "big"));
    ASSERT_TRUE(bypass_plan.remote_prefill.has_value());
    EXPECT_EQ(bypass_plan.remote_prefill->request_ids, (std::vector<std::string>{"small"}));
    EXPECT_EQ(scheduler_->EmptyLcmBlocks(), 0);
    if (const ForwardBatch* db = FindForwardBatch(bypass_plan)) {
        for (const std::string& rid : db->request_ids) {
            SendForwardDone(rid, {902});
        }
    }
    {
        ExecutionEvent ev;
        ev.With(pd::RemotePrefillDoneEvent{"small", 903});
        scheduler_->Advance(std::move(ev));
    }

    // Now 0 free and 0 evictable pages remain with open request slots. Queue
    // additional prompts and confirm decode continues while stopping the remote
    // admission scan after the first capacity-blocked candidate (`big`).
    for (int i = 0; i < 16; ++i) {
        submit_bootstrapped("extra-" + std::to_string(i), 15, 20000 + i * 64);
        ASSERT_FALSE(SchedulerTestAccess::HasPreparedPrefixKeys(*scheduler_, "extra-" + std::to_string(i)));
    }
    const ExecutionPlan full_plan = PlanOnce();
    for (int i = 0; i < 16; ++i) {
        EXPECT_FALSE(SchedulerTestAccess::HasPreparedPrefixKeys(*scheduler_, "extra-" + std::to_string(i)))
            << "kv_full on D role must stop after the first capacity-blocked Submitted candidate";
    }
    EXPECT_FALSE(full_plan.remote_prefill.has_value());
    const ForwardBatch* db = FindForwardBatch(full_plan);
    ASSERT_NE(db, nullptr);
    EXPECT_EQ(db->request_ids, (std::vector<std::string>{"holder-0", "holder-1", "small"}));
}

struct PrefillHooks {
    std::function<void()> before_schedule;
    std::function<std::chrono::steady_clock::time_point()> now;
    std::function<void(Request&)> on_estimate_remaining;
    std::function<void(const PrefillAllocation&, const PrefillAdmission&)> on_admit;
};

class HookedPrefillContext final : public PrefillSchedulingContext {
public:
    HookedPrefillContext(PrefillSchedulingContext& inner, PrefillHooks& hooks) : inner_{inner}, hooks_{hooks} {}

    std::span<Request* const> Candidates() const override { return inner_.Candidates(); }
    const SchedulerConfig& Config() const override { return inner_.Config(); }
    PrefillBudget Budget() const override { return inner_.Budget(); }
    bool Eligible(const Request& request) const override { return inner_.Eligible(request); }
    bool PrefillAllowed(const Request& request) const override { return inner_.PrefillAllowed(request); }
    std::chrono::steady_clock::time_point Now() const override { return hooks_.now ? hooks_.now() : inner_.Now(); }
    std::int32_t EstimateRemaining(Request& request) override {
        const std::int32_t remaining = inner_.EstimateRemaining(request);
        if (hooks_.on_estimate_remaining) hooks_.on_estimate_remaining(request);
        return remaining;
    }
    std::optional<std::int32_t> WholePromptTokens(Request& request, Request* resident_holder) override {
        return inner_.WholePromptTokens(request, resident_holder);
    }
    PrefillAdmission Admit(const PrefillAllocation& allocation) override {
        const PrefillAdmission result = inner_.Admit(allocation);
        if (hooks_.on_admit) hooks_.on_admit(allocation, result);
        return result;
    }

private:
    PrefillSchedulingContext& inner_;
    PrefillHooks& hooks_;
};

class HookedPrefillPolicy final : public PrefillPolicy {
public:
    HookedPrefillPolicy(std::unique_ptr<PrefillPolicy> inner, PrefillHooks& hooks)
        : inner_{std::move(inner)}, hooks_{hooks} {}

    void Schedule(PrefillSchedulingContext& context) override {
        if (hooks_.before_schedule) hooks_.before_schedule();
        HookedPrefillContext wrapped{context, hooks_};
        inner_->Schedule(wrapped);
    }

    void FirstAdmissionSucceeded(std::span<Request* const> fifo, const Request& admitted) override {
        inner_->FirstAdmissionSucceeded(fifo, admitted);
    }

private:
    std::unique_ptr<PrefillPolicy> inner_;
    PrefillHooks& hooks_;
};

class WaitTimeMidRoundPromotionTest : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.role = Role::kFused;
        cfg.prefix_granularity = 16;
        cfg.device_allocator.total_pages = 32;
        cfg.disable_l2_cache = true;
        cfg.enable_mixed_prefill_decode = true;
        cfg.max_scheduled_tokens = 64;
        cfg.max_batch_size = 8;
        cfg.max_resident_requests = 8;
        cfg.prefill_scheduling_policy = PrefillSchedulingPolicyKind::kShortPrefillFirst;
        cfg.short_prefill_aging = ShortPrefillAging::kWaitTime;
        cfg.short_prefill_wait_seconds = 60;
        cfg.cache_groups.push_back(CacheGroupConfig{
            .group_id = "full_attention",
            .block_granularity = cfg.prefix_granularity,
            .total_pages = cfg.device_allocator.total_pages,
            .attn_kind = AttnKind::kFull,
            .transfer_policy = CacheTransferPolicy::FullSuffix,
        });
        SetTestSnapshotPool(cfg);
        return WithHostPackingFromDevice(cfg);
    }

    void ResetWithHooks(const SchedulerConfig& cfg, PrefillHooks& hooks) {
        config_ = cfg;
        auto policy = MakePrefillPolicy(*cfg.prefill_scheduling_policy, cfg.short_prefill_aging);
        scheduler_ = std::make_unique<Scheduler>(cfg, std::make_unique<HookedPrefillPolicy>(std::move(policy), hooks));
    }
};

TEST_F(WaitTimeMidRoundPromotionTest, PromotesDuringProbingAndBetweenNextPicksWhileExcludingPendingStore) {
    auto cfg = MakeConfig();
    cfg.device_allocator.total_pages = 21;
    cfg.cache_groups.front().total_pages = 21;
    cfg.disable_l2_cache = false;
    cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
    cfg.host_allocator.total_pages = 64;
    cfg.max_scheduled_tokens = 128;
    cfg = WithHostPackingFromDevice(cfg);

    PrefillHooks hooks;
    ResetWithHooks(cfg, hooks);

    // Leave the write-back store unacknowledged so `pending-store` waits on a
    // pending eviction store (EstimateRemaining == INT32_MAX).
    const std::vector<std::int32_t> evicted_prefix = MakeTokens(160, 100);
    Submit(RequestSpec{.request_id = "seed", .tokens = evicted_prefix, .max_new_tokens = 1});
    {
        const ExecutionPlan seed_plan = PlanOnce();
        ASSERT_NE(FindForwardBatch(seed_plan), nullptr);
        SendForwardDone("seed", {});
        const ExecutionPlan seed_plan2 = PlanOnce();
        ASSERT_NE(FindForwardBatch(seed_plan2), nullptr);
        SendForwardDone("seed", {901});
        SendFinish("seed");
    }
    Submit(RequestSpec{.request_id = "evictor", .tokens = MakeTokens(192, 5000), .max_new_tokens = 1});
    {
        const ExecutionPlan evict_plan1 = PlanOnce();
        ASSERT_NE(FindForwardBatch(evict_plan1), nullptr);
        bool saw_write_back = !ExtractCacheOpsOfKind<WriteBackBatch>(evict_plan1).empty();
        SendForwardDone("evictor", {});
        const ExecutionPlan evict_plan2 = PlanOnce();
        ASSERT_NE(FindForwardBatch(evict_plan2), nullptr);
        saw_write_back = saw_write_back || !ExtractCacheOpsOfKind<WriteBackBatch>(evict_plan2).empty();
        ASSERT_TRUE(saw_write_back);
        SendForwardDone("evictor", {903});
        SendFinish("evictor");
    }

    const auto probe_base = std::chrono::steady_clock::now();
    std::vector<std::int32_t> pending_tokens = evicted_prefix;
    for (int i = 0; i < 16; ++i) pending_tokens.push_back(9000 + i);
    Submit(RequestSpec{.request_id = "pending-store", .tokens = pending_tokens, .max_new_tokens = 1});
    Submit(RequestSpec{.request_id = "long-probe", .tokens = MakeTokens(256, 10000), .max_new_tokens = 1});
    Submit(RequestSpec{.request_id = "mid", .tokens = MakeTokens(192, 20000), .max_new_tokens = 1});

    auto current_time = probe_base;
    const auto probe_deadline = probe_base + std::chrono::milliseconds{40};
    bool advanced_in_probe = false;
    std::vector<std::string> attempted_admits;
    hooks.now = [&] { return current_time; };
    hooks.before_schedule = [&] {
        const auto wait = std::chrono::seconds{cfg.short_prefill_wait_seconds};
        SchedulerTestAccess::SetSubmissionTime(*scheduler_, "pending-store",
                                               probe_base - wait - std::chrono::seconds{10});
        SchedulerTestAccess::SetSubmissionTime(*scheduler_, "long-probe", probe_deadline - wait);
    };
    hooks.on_estimate_remaining = [&](Request& req) {
        if (req.Id() == "mid") {
            current_time = probe_deadline + std::chrono::milliseconds{2};
            advanced_in_probe = true;
        }
    };
    hooks.on_admit = [&](const PrefillAllocation& alloc, const PrefillAdmission&) {
        attempted_admits.push_back(alloc.candidate.request->Id());
    };

    const ExecutionPlan probe_plan = PlanOnce();
    ASSERT_TRUE(advanced_in_probe);
    EXPECT_EQ(attempted_admits, (std::vector<std::string>{"long-probe"}));
    const ForwardBatch* probe_batch = FindForwardBatch(probe_plan);
    ASSERT_NE(probe_batch, nullptr);
    EXPECT_EQ(probe_batch->request_ids, (std::vector<std::string>{"long-probe"}));

    // Expire both `long-first` and `long-second` during `short-fresh`'s Admit().
    // `long-second` gets an earlier timestamp to verify submission-order tie-breaking.
    hooks = {};
    auto next_cfg = MakeConfig();
    next_cfg.max_scheduled_tokens = 64;
    ResetWithHooks(next_cfg, hooks);

    const auto next_base = std::chrono::steady_clock::now();
    Submit(RequestSpec{.request_id = "long-first", .tokens = MakeTokens(128, 30000), .max_new_tokens = 1});
    Submit(RequestSpec{.request_id = "long-second", .tokens = MakeTokens(96, 40000), .max_new_tokens = 1});
    Submit(RequestSpec{.request_id = "mid-fresh", .tokens = MakeTokens(48, 50000), .max_new_tokens = 1});
    Submit(RequestSpec{.request_id = "short-fresh", .tokens = MakeTokens(16, 60000), .max_new_tokens = 1});

    current_time = next_base;
    const auto expire_second = next_base + std::chrono::milliseconds{30};
    const auto expire_first = next_base + std::chrono::milliseconds{40};
    bool advanced_on_short = false;
    hooks.now = [&] { return current_time; };
    hooks.before_schedule = [&] {
        const auto wait = std::chrono::seconds{next_cfg.short_prefill_wait_seconds};
        SchedulerTestAccess::SetSubmissionTime(*scheduler_, "long-first", expire_first - wait);
        SchedulerTestAccess::SetSubmissionTime(*scheduler_, "long-second", expire_second - wait);
    };
    hooks.on_admit = [&](const PrefillAllocation& alloc, const PrefillAdmission&) {
        if (alloc.candidate.request->Id() == "short-fresh") {
            current_time = expire_first + std::chrono::milliseconds{2};
            advanced_on_short = true;
        }
    };

    const ExecutionPlan next_plan = PlanOnce();
    ASSERT_TRUE(advanced_on_short);
    const ForwardBatch* next_batch = FindForwardBatch(next_plan);
    ASSERT_NE(next_batch, nullptr);
    EXPECT_EQ(next_batch->request_ids, (std::vector<std::string>{"short-fresh", "long-first"}));
    EXPECT_EQ(next_batch->input_lengths, (std::vector<std::int32_t>{16, 48}));
}

TEST_F(WaitTimeMidRoundPromotionTest, PromotesOverduePromptDuringFill) {
    auto cfg = MakeConfig();
    cfg.role = Role::kP;
    cfg.enable_mixed_prefill_decode = false;
    SetTestSnapshotPool(cfg);
    cfg.max_scheduled_tokens = 64;
    cfg.prefill_chunk_yield_tokens = 32;
    cfg = WithHostPackingFromDevice(cfg);

    PrefillHooks hooks;
    ResetWithHooks(cfg, hooks);

    auto submit_p = [&](const std::string& id, std::int32_t tokens, std::int32_t first) {
        Submit(RequestSpec{.request_id = id, .tokens = MakeTokens(tokens, first), .max_new_tokens = 1});
        ExecutionEvent ev;
        ev.With(pd::BootstrappedEvent{id});
        scheduler_->Advance(std::move(ev));
    };

    submit_p("resident", 320, 100);
    {
        const ExecutionPlan p = PlanOnce();
        ASSERT_NE(FindForwardBatch(p), nullptr);
        SendForwardDone("resident", {});
    }

    // `carry` (17) + `resident` yield (32) leave 15 tokens for Fill(); `too-big`
    // stops carry. `fill-overdue` (8) expires during `fill-first` (4) and must
    // beat `fill-mid` (6).
    const auto fill_base = std::chrono::steady_clock::now();
    submit_p("carry", 17, 1000);
    submit_p("too-big", 20, 2000);
    submit_p("fill-overdue", 8, 3000);
    submit_p("fill-mid", 6, 4000);
    submit_p("fill-first", 4, 5000);

    auto current_time = fill_base;
    const auto fill_deadline = fill_base + std::chrono::milliseconds{40};
    bool advanced_in_fill = false;
    hooks.now = [&] { return current_time; };
    hooks.before_schedule = [&] {
        const auto wait = std::chrono::seconds{cfg.short_prefill_wait_seconds};
        SchedulerTestAccess::SetSubmissionTime(*scheduler_, "fill-overdue", fill_deadline - wait);
    };
    hooks.on_admit = [&](const PrefillAllocation& alloc, const PrefillAdmission&) {
        if (alloc.candidate.request->Id() == "fill-first") {
            current_time = fill_deadline + std::chrono::milliseconds{2};
            advanced_in_fill = true;
        }
    };

    const ExecutionPlan plan = PlanOnce();
    ASSERT_TRUE(advanced_in_fill);
    const ForwardBatch* batch = FindForwardBatch(plan);
    ASSERT_NE(batch, nullptr);
    EXPECT_EQ(batch->request_ids, (std::vector<std::string>{"carry", "fill-first", "fill-overdue", "resident"}));
    EXPECT_EQ(batch->input_lengths, (std::vector<std::int32_t>{17, 4, 8, 32}));
}

INSTANTIATE_TEST_SUITE_P(
    WaitingQueuePolicies, WaitingQueueCapacityTest,
    ::testing::Values(std::make_tuple(PrefillSchedulingPolicyKind::kFifo, ShortPrefillAging::kBypass),
                      std::make_tuple(PrefillSchedulingPolicyKind::kShortPrefillFirst, ShortPrefillAging::kBypass),
                      std::make_tuple(PrefillSchedulingPolicyKind::kShortPrefillFirst, ShortPrefillAging::kWaitRounds),
                      std::make_tuple(PrefillSchedulingPolicyKind::kShortPrefillFirst, ShortPrefillAging::kWaitTime),
                      std::make_tuple(PrefillSchedulingPolicyKind::kShortPrefillFirst, ShortPrefillAging::kDisabled)));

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
