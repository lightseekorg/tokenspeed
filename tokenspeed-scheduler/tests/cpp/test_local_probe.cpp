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

namespace tokenspeed::test {

class LocalPrefillProbeTest : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        auto cfg = SchedulerTestSuite::MakeConfig();
        cfg.role = Role::kP;
        cfg.decode_allocation_policy = SchedulerConfig::DecodeAllocationPolicy::kDeferred;
        cfg.disable_l2_cache = true;
        cfg.host_allocator.total_pages = 0;
        cfg.disable_prefix_cache = true;
        cfg.max_scheduled_tokens = 4;
        cfg.cache_groups.front().transfer_policy = CacheTransferPolicy::FullSuffix;
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_F(LocalPrefillProbeTest, ComputesAndRetiresWithoutPeerDestination) {
    scheduler_->SubmitLocalProbe(MakeRequestSpec("probe", 3), LocalProbePlan::kPrefill);
    EXPECT_EQ(scheduler_->BootstrappingSize(), 0u);
    auto first = PlanOnce();
    ASSERT_NE(FindForwardBatch(first), nullptr);
    EXPECT_EQ(FindForwardBatch(first)->input_lengths, (std::vector<std::int32_t>{4}));
    EXPECT_FALSE(scheduler_->PdTransferPinned("probe"));
    SendForwardDone("probe");
    auto last = PlanOnce();
    ASSERT_NE(FindForwardBatch(last), nullptr);
    EXPECT_EQ(FindForwardBatch(last)->input_lengths, (std::vector<std::int32_t>{2}));
    EXPECT_FALSE(PlanOnce().remote_decode.has_value());
    SendForwardDone("probe", {42});
    EXPECT_EQ(scheduler_->AwaitingDestinationSize(), 0u);
    EXPECT_FALSE(PlanOnce().remote_decode.has_value());
    SendFinish("probe");
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);
    EXPECT_EQ(scheduler_->AllocatedRequestSlots(), 0);
}

TEST_F(LocalPrefillProbeTest, CancellationDrainsForwardWithoutTransferAcknowledgement) {
    scheduler_->SubmitLocalProbe(MakeRequestSpec("probe", 2), LocalProbePlan::kPrefill);
    ASSERT_NE(FindForwardBatch(PlanOnce()), nullptr);
    SendAbortEvent("probe");
    EXPECT_EQ(scheduler_->AllocatedRequestSlots(), 1);
    SendForwardDone("probe");
    EXPECT_EQ(scheduler_->AllocatedRequestSlots(), 0);
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);
}

class CachedLocalPrefillProbeTest : public LocalPrefillProbeTest {
protected:
    SchedulerConfig MakeConfig() override {
        auto cfg = LocalPrefillProbeTest::MakeConfig();
        cfg.disable_prefix_cache = false;
        return cfg;
    }
};

TEST_F(CachedLocalPrefillProbeTest, ZeroPrefixBoundComputesEveryChunkOfAWarmPrompt) {
    for (const std::string id : {"first", "warm"}) {
        auto spec = MakeRequestSpec(id, 3);
        spec.max_cached_prefix_tokens = 0;
        scheduler_->SubmitLocalProbe(spec, LocalProbePlan::kPrefill);
        const auto first = PlanOnce();
        const auto* batch = FindForwardBatch(first);
        ASSERT_NE(batch, nullptr);
        EXPECT_EQ(batch->extend_prefix_lens, (std::vector<std::int32_t>{0}));
        EXPECT_EQ(batch->input_lengths, (std::vector<std::int32_t>{4}));
        SendForwardDone(id);
        const auto last = PlanOnce();
        ASSERT_NE(FindForwardBatch(last), nullptr);
        EXPECT_EQ(FindForwardBatch(last)->input_lengths, (std::vector<std::int32_t>{2}));
        EXPECT_FALSE(last.remote_decode.has_value());
        SendForwardDone(id, {42});
        SendFinish(id);
        EXPECT_EQ(scheduler_->AllocatedRequestSlots(), 0);
    }
    // The same prompt can hit without the per-request bound, proving the
    // previous probe took the full compute path even with a warm cache.
    scheduler_->SubmitLocalProbe(MakeRequestSpec("cached", 3), LocalProbePlan::kPrefill);
    const auto hit = PlanOnce();
    ASSERT_NE(FindForwardBatch(hit), nullptr);
    EXPECT_EQ(FindForwardBatch(hit)->extend_prefix_lens, (std::vector<std::int32_t>{4}));
    EXPECT_EQ(FindForwardBatch(hit)->input_lengths, (std::vector<std::int32_t>{2}));
    SendForwardDone("cached", {42});
    SendFinish("cached");
}

class LocalDecodeProbeTest : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        auto cfg = SchedulerTestSuite::MakeConfig();
        cfg.role = Role::kD;
        cfg.disable_l2_cache = true;
        cfg.host_allocator.total_pages = 0;
        cfg.disable_prefix_cache = true;
        cfg.max_batch_size = 1;
        cfg.max_resident_requests = 2;
        cfg.overlap_schedule_depth = 1;
        cfg.decode_input_tokens = 4;
        cfg.cache_groups.front().transfer_policy = CacheTransferPolicy::FullSuffix;
        cfg.cache_groups.push_back(CacheGroupConfig{
            .group_id = "state",
            .block_granularity = 0,
            .total_pages = cfg.device_allocator.total_pages,
            .attn_kind = AttnKind::kState,
            .transfer_policy = CacheTransferPolicy::LatestSnapshot,
        });
        SetTestSnapshotPool(cfg);
        return cfg;
    }
    RequestSpec Seed(const std::string& id) {
        return RequestSpec{.request_id = id, .tokens = {7}, .max_new_tokens = 1};
    }
};

TEST_F(LocalDecodeProbeTest, EmptyHistoryUsesNormalDecodeResourcesAndOneInitialization) {
    scheduler_->SubmitLocalProbe(Seed("probe"), LocalProbePlan::kDecode);
    EXPECT_EQ(scheduler_->BootstrappingSize(), 0u);
    auto plan = PlanOnce();
    const auto* batch = FindForwardBatch(plan);
    ASSERT_NE(batch, nullptr);
    EXPECT_EQ(batch->NumExtends(), 0u);
    EXPECT_EQ(batch->decode_input_ids, (std::vector<std::int32_t>{7}));
    EXPECT_EQ(batch->input_lengths, (std::vector<std::int32_t>{4}));
    EXPECT_EQ(plan.local_decode_initializations, batch->request_pool_indices);
    EXPECT_FALSE(plan.remote_prefill.has_value());
    EXPECT_FALSE(plan.remote_decode.has_value());
    EXPECT_FALSE(plan.pages_to_zero.empty());
    EXPECT_EQ(scheduler_->AllocatedRequestSlots(), 1);
    EXPECT_EQ(scheduler_->ActiveDecodeSlots(), 1);
    const auto state = batch->BlockTables().at("state").front();
    ASSERT_EQ(state.size(), 2u);
    // Cold-start State geometry holds only the live output block. A null
    // input checkpoint means zero history, without allocating a fake input.
    EXPECT_EQ(state[0], 0);
    EXPECT_GT(state[1], 0);
    EXPECT_EQ(plan.pages_to_zero.at("state"), (std::vector<std::int32_t>{state[1]}));
    auto overlap = PlanOnce();
    EXPECT_TRUE(FindForwardBatch(overlap) == nullptr || FindForwardBatch(overlap)->empty());
    EXPECT_TRUE(overlap.local_decode_initializations.empty());
    SendForwardDone("probe", {8});
    SendFinish("probe");
    EXPECT_EQ(scheduler_->ActiveDecodeSlots(), 0);
    EXPECT_EQ(scheduler_->AllocatedRequestSlots(), 0);
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);
}

TEST_F(LocalDecodeProbeTest, PermitWaitAndCancellationRecoverResources) {
    scheduler_->SubmitLocalProbe(Seed("first"), LocalProbePlan::kDecode);
    ASSERT_NE(FindForwardBatch(PlanOnce()), nullptr);
    scheduler_->SubmitLocalProbe(Seed("waiting"), LocalProbePlan::kDecode);
    auto wait = PlanOnce();
    EXPECT_TRUE(FindForwardBatch(wait) == nullptr || FindForwardBatch(wait)->empty());
    EXPECT_TRUE(wait.local_decode_initializations.empty());
    EXPECT_EQ(scheduler_->AllocatedRequestSlots(), 1);
    SendAbortEvent("waiting");
    SendAbortEvent("first");
    EXPECT_EQ(scheduler_->AllocatedRequestSlots(), 1);
    EXPECT_EQ(scheduler_->ActiveDecodeSlots(), 1);
    SendForwardDone("first");
    EXPECT_EQ(scheduler_->AllocatedRequestSlots(), 0);
    EXPECT_EQ(scheduler_->ActiveDecodeSlots(), 0);
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);
    scheduler_->SubmitLocalProbe(Seed("next"), LocalProbePlan::kDecode);
    EXPECT_NE(FindForwardBatch(PlanOnce()), nullptr);
}

TEST_F(LocalDecodeProbeTest, RemoteLandingAndLocalDecodeUseSeparateRequestAndExecutionSlots) {
    Submit(MakeRequestSpec("receiving", 1));
    scheduler_->Advance(ExecutionEvent{}.With(pd::BootstrappedEvent{"receiving"}));
    const auto landing = PlanOnce();
    ASSERT_TRUE(landing.remote_prefill.has_value());
    EXPECT_EQ(landing.remote_prefill->request_pool_indices, (std::vector<std::int32_t>{1}));
    EXPECT_EQ(scheduler_->ActiveDecodeSlots(), 0);

    scheduler_->SubmitLocalProbe(Seed("probe"), LocalProbePlan::kDecode);
    const auto local = PlanOnce();
    const auto* batch = FindForwardBatch(local);
    ASSERT_NE(batch, nullptr);
    EXPECT_EQ(batch->request_pool_indices, (std::vector<std::int32_t>{2}));
    EXPECT_EQ(batch->execution_slots, (std::vector<std::int32_t>{1}));
    EXPECT_EQ(batch->execution_slot_fresh, (std::vector<bool>{true}));
    EXPECT_EQ(local.local_decode_initializations, batch->request_pool_indices);
    EXPECT_FALSE(local.remote_prefill.has_value());
    EXPECT_FALSE(local.remote_decode.has_value());

    SendAbortEvent("probe");
    EXPECT_EQ(scheduler_->AllocatedRequestSlots(), 2);
    SendForwardDone("probe");
    EXPECT_EQ(scheduler_->AllocatedRequestSlots(), 1);
    EXPECT_EQ(scheduler_->ActiveDecodeSlots(), 0);
    SendAbortEvent("receiving");
    SendTransferStopped("receiving");
    EXPECT_EQ(scheduler_->AllocatedRequestSlots(), 0);
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);
}

TEST_F(LocalDecodeProbeTest, OrdinaryRequestsStillRequireBootstrapAndProbePlanIsValidated) {
    Submit(Seed("client"));
    EXPECT_EQ(scheduler_->BootstrappingSize(), 1u);
    const auto idle = PlanOnce();
    EXPECT_TRUE(FindForwardBatch(idle) == nullptr || FindForwardBatch(idle)->empty());
    EXPECT_THROW(scheduler_->SubmitLocalProbe(Seed("wrong"), LocalProbePlan::kPrefill), std::invalid_argument);
    auto invalid = Seed("invalid");
    invalid.tokens.push_back(8);
    EXPECT_THROW(scheduler_->SubmitLocalProbe(invalid, LocalProbePlan::kDecode), std::invalid_argument);
    EXPECT_EQ(scheduler_->AllocatedRequestSlots(), 0);
}

class CachedLocalDecodeProbeTest : public LocalDecodeProbeTest {
protected:
    SchedulerConfig MakeConfig() override {
        auto cfg = LocalDecodeProbeTest::MakeConfig();
        cfg.disable_prefix_cache = false;
        return cfg;
    }
};

TEST_F(CachedLocalDecodeProbeTest, PublishedSeedDoesNotBecomeComputedProbeHistory) {
    for (const std::string id : {"first", "warm"}) {
        scheduler_->SubmitLocalProbe(Seed(id), LocalProbePlan::kDecode);
        const auto plan = PlanOnce();
        const auto* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr);
        EXPECT_EQ(batch->decode_input_ids, (std::vector<std::int32_t>{7}));
        const auto state = batch->BlockTables().at("state").front();
        ASSERT_EQ(state.size(), 2u);
        EXPECT_EQ(state[0], 0);
        EXPECT_GT(state[1], 0);
        EXPECT_EQ(plan.pages_to_zero.at("state"), (std::vector<std::int32_t>{state[1]}));
        SendForwardDone(id, {8});
        SendFinish(id);
        EXPECT_EQ(scheduler_->AllocatedRequestSlots(), 0);
        EXPECT_EQ(scheduler_->ActiveDecodeSlots(), 0);
    }
    const auto seed = Seed("unused");
    const auto cached = SchedulerTestAccess::Coordinator(*scheduler_)
                            .Prober()
                            .ProbePromptPrefix(PromptPrefix{.tokens = seed.tokens, .max_tokens = 1});
    EXPECT_EQ(cached.device.num_common_tokens, 1);
}

}  // namespace tokenspeed::test
