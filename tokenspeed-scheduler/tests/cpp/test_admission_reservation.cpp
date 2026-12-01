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

#include "integration_test_helper.h"

#include <limits>
#include <stdexcept>

namespace tokenspeed::test {

class ReadyPhysicalAdmissionTest : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        auto cfg = SchedulerTestSuite::MakeConfig();
        cfg.role = Role::kD;
        cfg.require_ready_claim = true;
        cfg.disable_retraction = true;
        cfg.disable_prefix_cache = true;
        cfg.disable_l2_cache = true;
        cfg.host_allocator.total_pages = 0;
        cfg.snapshot_allocator.total_pages = 1;
        cfg.max_retracted_requests = 0;
        cfg.max_batch_size = 1;
        cfg.max_resident_requests = 1;
        cfg.cache_groups[0].transfer_policy = CacheTransferPolicy::FullSuffix;
        return cfg;
    }

    RequestSpec Spec(const std::string& id, std::uint64_t admission) {
        return RequestSpec{.request_id = id, .admission_id = admission, .tokens = {1, 2}, .max_new_tokens = 4};
    }
};

TEST_F(ReadyPhysicalAdmissionTest, LegacyReadyAddCannotOverbookTheLastPhysicalSlot) {
    Submit(Spec("first-fe", 1));
    EXPECT_EQ(scheduler_->FreeRequestSlots(), 0);
    EXPECT_GT(scheduler_->ActiveLcmBlocks(), 0);
    EXPECT_THROW(Submit(Spec("second-fe", 2)), std::runtime_error);
    EXPECT_EQ(scheduler_->BootstrappingSize(), 1u);
}

TEST_F(ReadyPhysicalAdmissionTest, PendingGuardOwnsThePhysicalSlotAndBlocksUntilDropped) {
    const auto first = Spec("first-fe", 1);
    auto guard = scheduler_->TryReserveAdmission(first);
    ASSERT_NE(guard, nullptr);
    EXPECT_EQ(scheduler_->FreeRequestSlots(), 0);
    EXPECT_GT(scheduler_->ActiveLcmBlocks(), 0);
    EXPECT_EQ(scheduler_->BootstrappingSize(), 0u);
    EXPECT_EQ(scheduler_->ReadySupply().pending_admission, 1u);
    EXPECT_EQ(scheduler_->TryReserveAdmission(Spec("second-fe", 2)), nullptr);
    EXPECT_THROW(scheduler_->TryReserveAdmission(first), std::invalid_argument);
    guard.reset();
    EXPECT_EQ(scheduler_->FreeRequestSlots(), 1);
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), scheduler_->TotalLcmBlocks());
    EXPECT_NE(scheduler_->TryReserveAdmission(first), nullptr);
}

TEST_F(ReadyPhysicalAdmissionTest, RequestRetirementPendingIncludesAnUnsubmittedPhysicalReservation) {
    auto guard = scheduler_->TryReserveAdmission(Spec("reserved", 91));
    ASSERT_NE(guard, nullptr);
    const Scheduler& observed = *scheduler_;
    const auto free_slots = observed.FreeRequestSlots();
    const auto blocks = observed.ActiveLcmBlocks();
    EXPECT_TRUE(observed.RequestRetirementPending("reserved", 91));
    EXPECT_FALSE(observed.RequestRetirementPending("reserved", 92));
    EXPECT_FALSE(observed.RequestRetirementPending("other", 91));
    EXPECT_TRUE(observed.RequestRetirementPending("reserved", 91));
    EXPECT_EQ(observed.FreeRequestSlots(), free_slots);
    EXPECT_EQ(observed.ActiveLcmBlocks(), blocks);
    guard.reset();
    EXPECT_FALSE(observed.RequestRetirementPending("reserved", 91));
    EXPECT_EQ(observed.FreeRequestSlots(), 1);
}

TEST_F(ReadyPhysicalAdmissionTest, BootstrapConsumesTheReservationWithoutAllocatingAgain) {
    const auto spec = Spec("first-fe", 1);
    auto guard = scheduler_->TryReserveAdmission(spec);
    ASSERT_NE(guard, nullptr);
    const auto blocks = scheduler_->ActiveLcmBlocks();
    scheduler_->SubmitReservedRequest(spec, std::move(guard));
    EXPECT_EQ(scheduler_->ReadySupply().pending_admission, 1u);
    EXPECT_EQ(scheduler_->BootstrappingSize(), 1u);
    EXPECT_FALSE(PlanOnce().remote_prefill.has_value());
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), blocks);
    scheduler_->Advance(ExecutionEvent{}.With(pd::BootstrappedEvent{spec.request_id}));
    const auto plan = PlanOnce();
    ASSERT_TRUE(plan.remote_prefill.has_value());
    EXPECT_EQ(plan.remote_prefill->request_ids, std::vector<std::string>{spec.request_id});
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), blocks);
    EXPECT_EQ(scheduler_->FreeRequestSlots(), 0);
    SendAbortEvent(spec.request_id);
    EXPECT_EQ(scheduler_->PdTransferSize(), 1u);
    for (int i = 0; i < 4; ++i) {
        EXPECT_EQ(scheduler_->TryReserveAdmission(Spec("next-fe", 2)), nullptr);
        PlanOnce();
    }
    scheduler_->Advance(ExecutionEvent{}.With(pd::TransferStoppedEvent{spec.request_id}));
    EXPECT_EQ(scheduler_->FreeRequestSlots(), 1);
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);
    EXPECT_NE(scheduler_->TryReserveAdmission(Spec("next-fe", 2)), nullptr);
}

TEST_F(ReadyPhysicalAdmissionTest, CancellationBeforeBootstrapReleasesWithoutNeedingAPlan) {
    const auto spec = Spec("pending-grammar", 1);
    scheduler_->SubmitReservedRequest(spec, scheduler_->TryReserveAdmission(spec));
    SendAbortEvent(spec.request_id);
    EXPECT_EQ(scheduler_->FreeRequestSlots(), 1);
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);
    EXPECT_NE(scheduler_->TryReserveAdmission(Spec("new-fe", 2)), nullptr);
}

TEST_F(ReadyPhysicalAdmissionTest, ChangedContentCannotConsumeAnotherReservation) {
    auto spec = Spec("same-id", 1);
    auto guard = scheduler_->TryReserveAdmission(spec);
    ASSERT_NE(guard, nullptr);
    spec.max_new_tokens += 1;
    EXPECT_THROW(scheduler_->SubmitReservedRequest(spec, std::move(guard)), std::invalid_argument);
    EXPECT_EQ(scheduler_->BootstrappingSize(), 0u);
    EXPECT_EQ(scheduler_->FreeRequestSlots(), 1);
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);
}

TEST_F(ReadyPhysicalAdmissionTest, ARejectedLegacyBatchDoesNotKeepItsEarlierReservation) {
    EXPECT_THROW(Submit(std::vector<RequestSpec>{Spec("one", 1), Spec("two", 2)}), AdmissionBusy);
    EXPECT_EQ(scheduler_->BootstrappingSize(), 0u);
    EXPECT_EQ(scheduler_->FreeRequestSlots(), 1);
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);
}

TEST_F(ReadyPhysicalAdmissionTest, InvalidFiniteBudgetsDoNotConsumeResources) {
    for (const auto budget : {0, -1, std::numeric_limits<std::int32_t>::max()}) {
        auto spec = Spec("invalid", 1);
        spec.max_new_tokens = budget;
        EXPECT_THROW(scheduler_->TryReserveAdmission(spec), std::invalid_argument);
        EXPECT_EQ(scheduler_->FreeRequestSlots(), 1);
        EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);
    }
}

class ReadyPhysicalBlocksTest : public ReadyPhysicalAdmissionTest {
protected:
    SchedulerConfig MakeConfig() override {
        auto cfg = ReadyPhysicalAdmissionTest::MakeConfig();
        cfg.max_batch_size = 4;
        cfg.max_resident_requests = 4;
        cfg.device_allocator.total_pages = 9;
        cfg.cache_groups[0].total_pages = 9;
        return cfg;
    }
};

TEST_F(ReadyPhysicalBlocksTest, FullCompletionPagesAreHeldWhileAnotherSlotRemainsFree) {
    auto first = scheduler_->TryReserveAdmission(Spec("one", 1));
    ASSERT_NE(first, nullptr);
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 4);
    auto second = scheduler_->TryReserveAdmission(Spec("two", 2));
    ASSERT_NE(second, nullptr);
    EXPECT_EQ(scheduler_->FreeRequestSlots(), 2);
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 8);
    EXPECT_EQ(scheduler_->TryReserveAdmission(Spec("third", 3)), nullptr);
    first.reset();
    EXPECT_NE(scheduler_->TryReserveAdmission(Spec("third", 3)), nullptr);
}

TEST_F(ReadyPhysicalBlocksTest, ImportedReadyAndFrontendAddUseTheSamePhysicalBudget) {
    auto imported = Spec("remote-import", 1);
    imported.imported_ready = true;
    auto guard = scheduler_->TryReserveAdmission(imported);
    ASSERT_NE(guard, nullptr);
    EXPECT_EQ(scheduler_->ReadySupply().free_resident, 3u);
    EXPECT_EQ(scheduler_->ReadySupply().imports, 1u);
    auto local = scheduler_->TryReserveAdmission(Spec("frontend", 2));
    ASSERT_NE(local, nullptr);
    EXPECT_EQ(scheduler_->ReadySupply().free_resident, 2u);
    EXPECT_EQ(scheduler_->TryReserveAdmission(Spec("too-late", 3)), nullptr);
    scheduler_->SubmitReservedRequest(imported, std::move(guard));
    EXPECT_EQ(scheduler_->ReadySupply().free_resident, 2u);
    SendAbortEvent(imported.request_id);
    EXPECT_EQ(scheduler_->ReadySupply().imports, 0u);
    EXPECT_NE(scheduler_->TryReserveAdmission(Spec("retry", 4)), nullptr);
}

TEST_F(ReadyPhysicalBlocksTest, AFullPoolReservationCanBootstrapAndFinishWithoutBorrowingPages) {
    const auto first = Spec("running", 1);
    auto guard = scheduler_->TryReserveAdmission(first);
    auto other = scheduler_->TryReserveAdmission(Spec("pending-grammar", 2));
    ASSERT_NE(guard, nullptr);
    ASSERT_NE(other, nullptr);
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 8);
    scheduler_->SubmitReservedRequest(first, std::move(guard));
    scheduler_->Advance(ExecutionEvent{}.With(pd::BootstrappedEvent{first.request_id}));
    ASSERT_TRUE(PlanOnce().remote_prefill.has_value());
    scheduler_->Advance(ExecutionEvent{}.With(pd::RemotePrefillDoneEvent{first.request_id, 9}));
    ASSERT_TRUE(scheduler_->ClaimReady(first.request_id, 1, "claim", "local", "reservation", true));
    ASSERT_TRUE(scheduler_->AcceptReady(first.request_id, 1, "claim", "local", "reservation"));
    for (int step = 0; step < 3; ++step) {
        const auto plan = PlanOnce();
        ASSERT_NE(FindForwardBatch(plan), nullptr);
        EXPECT_EQ(FindForwardBatch(plan)->request_ids, std::vector<std::string>{first.request_id});
        SendForwardDone(first.request_id, {10 + step});
        EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 8);
    }
    SendFinish(first.request_id);
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 4);
    EXPECT_EQ(scheduler_->FreeRequestSlots(), 3);
    EXPECT_NE(scheduler_->TryReserveAdmission(Spec("next", 3)), nullptr);
}

class ReadyPhysicalHybridTest : public ReadyPhysicalAdmissionTest {
protected:
    SchedulerConfig MakeConfig() override {
        auto cfg = ReadyPhysicalAdmissionTest::MakeConfig();
        cfg.device_allocator.total_pages = 129;
        cfg.cache_groups[0].total_pages = 129;
        cfg.cache_groups.push_back(CacheGroupConfig{
            .group_id = "window",
            .block_granularity = 2,
            .total_pages = 129,
            .attn_kind = AttnKind::kSlidingWindow,
            .sliding_window_tokens = 4,
            .transfer_policy = CacheTransferPolicy::FullSuffix,
        });
        cfg.cache_groups.push_back(CacheGroupConfig{
            .group_id = "state",
            .block_granularity = 0,
            .total_pages = 129,
            .attn_kind = AttnKind::kState,
            .transfer_policy = CacheTransferPolicy::LatestSnapshot,
        });
        return cfg;
    }
};

TEST_F(ReadyPhysicalHybridTest, WindowAndStateOwnersSurvivePreparationAndAllDecodeSteps) {
    auto spec = Spec("hybrid", 1);
    spec.tokens.resize(17, 7);
    spec.max_new_tokens = 8;
    auto guard = scheduler_->TryReserveAdmission(spec);
    ASSERT_NE(guard, nullptr);
    const auto reserved_blocks = scheduler_->ActiveLcmBlocks();
    scheduler_->SubmitReservedRequest(spec, std::move(guard));
    scheduler_->Advance(ExecutionEvent{}.With(pd::BootstrappedEvent{spec.request_id}));
    ASSERT_TRUE(PlanOnce().remote_prefill.has_value());
    scheduler_->Advance(ExecutionEvent{}.With(pd::RemotePrefillDoneEvent{spec.request_id, 9}));
    ASSERT_TRUE(scheduler_->ClaimReady(spec.request_id, 1, "claim", "local", "reservation", true));
    ASSERT_TRUE(scheduler_->AcceptReady(spec.request_id, 1, "claim", "local", "reservation"));
    for (int step = 0; step < 7; ++step) {
        const auto plan = PlanOnce();
        ASSERT_NE(FindForwardBatch(plan), nullptr);
        EXPECT_EQ(FindForwardBatch(plan)->request_ids, std::vector<std::string>{spec.request_id});
        SendForwardDone(spec.request_id, {10 + step});
        EXPECT_LE(scheduler_->ActiveLcmBlocks(), reserved_blocks);
    }
    SendFinish(spec.request_id);
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), scheduler_->TotalLcmBlocks());
    EXPECT_EQ(scheduler_->FreeRequestSlots(), 1);
}

class ReadyPhysicalPrefixTest : public ReadyPhysicalAdmissionTest {
protected:
    SchedulerConfig MakeConfig() override {
        auto cfg = ReadyPhysicalAdmissionTest::MakeConfig();
        cfg.disable_prefix_cache = false;
        return cfg;
    }
};

TEST_F(ReadyPhysicalPrefixTest, APreparedCachedPrefixContinuesThroughOrdinaryRemoteLanding) {
    auto warm = Spec("warm", 1);
    warm.tokens = {1, 2, 3, 4, 5};
    Submit(warm);
    scheduler_->Advance(ExecutionEvent{}.With(pd::BootstrappedEvent{warm.request_id}));
    ASSERT_TRUE(PlanOnce().remote_prefill.has_value());
    scheduler_->Advance(ExecutionEvent{}.With(pd::RemotePrefillDoneEvent{warm.request_id, 9}));
    SendFinish(warm.request_id);
    PlanOnce();
    warm.request_id = "reuse";
    warm.admission_id = 2;
    auto guard = scheduler_->TryReserveAdmission(warm);
    ASSERT_NE(guard, nullptr);
    scheduler_->SubmitReservedRequest(warm, std::move(guard));
    scheduler_->Advance(ExecutionEvent{}.With(pd::BootstrappedEvent{warm.request_id}));
    const auto plan = PlanOnce();
    ASSERT_TRUE(plan.remote_prefill.has_value());
    EXPECT_EQ(plan.remote_prefill->extend_prefix_lens, std::vector<std::int32_t>{4});
}

TEST_F(SchedulerTestSuite, LegacyNonReadyQueueKeepsItsExistingCapacitySemantics) {
    std::vector<RequestSpec> queued;
    for (int i = 0; i < 12; ++i) queued.push_back(MakeRequestSpec("legacy-" + std::to_string(i), 2));
    Submit(queued);
    EXPECT_EQ(scheduler_->WaitingSize(), 12u);
    EXPECT_EQ(scheduler_->FreeRequestSlots(), 8);
    EXPECT_THROW(scheduler_->TryReserveAdmission(MakeRequestSpec("unsupported", 2)), std::invalid_argument);
}

// KV pages received for an active Ready request are its computational state.
// Equal token hashes do not establish byte equality when the P used a different
// prefill chunk shape. A completed request supplies the conflicting cache here.
class ReadyLiveKvTest : public ReadyPhysicalAdmissionTest {
protected:
    SchedulerConfig MakeConfig() override {
        auto cfg = ReadyPhysicalAdmissionTest::MakeConfig();
        cfg.disable_prefix_cache = false;
        cfg.max_batch_size = 2;
        cfg.max_resident_requests = 2;
        return cfg;
    }

    std::vector<std::int32_t> Land(const std::string& id, std::uint64_t admission, bool imported) {
        RequestSpec spec{.request_id = id,
                         .admission_id = admission,
                         .tokens = {1, 2, 3, 4},
                         .max_new_tokens = 8,
                         .imported_ready = imported};
        Submit(spec);
        scheduler_->Advance(ExecutionEvent{}.With(pd::BootstrappedEvent{id}));
        auto landing = PlanOnce();
        const auto* batch = FindRemoteAdmission(landing);
        if (batch == nullptr) throw std::runtime_error("missing actual remote landing");
        auto pages = batch->BlockTables().at("full_attention").at(0);
        if (imported) {
            EXPECT_EQ(batch->extend_prefix_lens, std::vector<std::int32_t>{0});
            EXPECT_TRUE(scheduler_->CompleteReadyImport(id, admission, 9));
        } else {
            scheduler_->Advance(ExecutionEvent{}.With(pd::RemotePrefillDoneEvent{id, 9}));
        }
        EXPECT_TRUE(scheduler_->ClaimReady(id, admission, "claim", "local", "reservation", true));
        EXPECT_TRUE(scheduler_->AcceptReady(id, admission, "claim", "local", "reservation"));
        return pages;
    }

    void CheckLivePages(bool imported) {
        const auto cold = Land("cold", 1, false);
        ASSERT_GE(cold.size(), 4u);
        for (int step = 0; step < 3; ++step) {
            auto plan = PlanOnce();
            ASSERT_NE(FindForwardBatch(plan), nullptr);
            SendForwardDone("cold", {10 + step});
        }
        SendFinish("cold");
        EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);
        EXPECT_EQ(scheduler_->FreeRequestSlots(), Config().max_resident_requests);

        const auto received = Land("warm", 2, imported);
        ASSERT_GE(received.size(), 4u);
        // A fake device keeps different contents on real allocator-owned pages.
        // No model or transport is needed to observe which state the plan reads.
        std::map<std::int32_t, int> payload;
        payload[cold[1]] = 101;
        payload[cold[2]] = 102;
        ASSERT_NE(received[1], cold[1]);
        ASSERT_NE(received[2], cold[2]);
        payload[received[1]] = 201;
        auto pending = scheduler_->TryReserveAdmission(Spec("pending", 3));
        ASSERT_NE(pending, nullptr);
        EXPECT_EQ(scheduler_->FreeRequestSlots(), 0);
        EXPECT_EQ(scheduler_->TryReserveAdmission(Spec("too-late", 4)), nullptr);
        const auto active_reserved = scheduler_->ActiveLcmBlocks();
        for (int step = 0; step < 3; ++step) {
            auto plan = PlanOnce();
            const auto* batch = FindForwardBatch(plan);
            ASSERT_NE(batch, nullptr);
            const auto actual = batch->BlockTables().at("full_attention").at(0);
            ASSERT_GE(actual.size(), 3u);
            EXPECT_EQ(actual[1], received[1]) << "the received prompt page changed at decode " << step;
            EXPECT_EQ(payload.at(actual[1]), 201);
            EXPECT_EQ(actual[2], received[2]) << "the live generated page changed at decode " << step;
            if (step >= 2) EXPECT_EQ(payload.at(actual[2]), 202);
            EXPECT_EQ(scheduler_->ActiveLcmBlocks(), active_reserved);
            // The fake GPU writes this page in the first two Decode forwards.
            payload[actual[2]] = 202;
            SendForwardDone("warm", {10 + step});
        }
        SendFinish("warm");
        EXPECT_GT(scheduler_->ActiveLcmBlocks(), 0);
        EXPECT_EQ(scheduler_->FreeRequestSlots(), 1);
        pending.reset();
        EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);
        EXPECT_EQ(scheduler_->FreeRequestSlots(), Config().max_resident_requests);
        EXPECT_TRUE(scheduler_->CanClearCache());
        scheduler_->ClearCache();
        EXPECT_EQ(scheduler_->AvailableLcmBlocks(), scheduler_->TotalLcmBlocks());
    }
};

TEST_F(ReadyLiveKvTest, LocalLandingKeepsReceivedAndGeneratedPagesAcrossPublication) {
    CheckLivePages(false);
}
TEST_F(ReadyLiveKvTest, ImportedLandingKeepsReceivedAndGeneratedPagesAcrossPublication) {
    CheckLivePages(true);
}

}  // namespace tokenspeed::test
