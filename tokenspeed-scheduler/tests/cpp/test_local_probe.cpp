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
    scheduler_->SubmitLocalPrefillProbe(MakeRequestSpec("probe", 3));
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
    scheduler_->SubmitLocalPrefillProbe(MakeRequestSpec("probe", 2));
    ASSERT_NE(FindForwardBatch(PlanOnce()), nullptr);
    SendAbortEvent("probe");
    EXPECT_EQ(scheduler_->AllocatedRequestSlots(), 1);
    SendForwardDone("probe");
    EXPECT_EQ(scheduler_->AllocatedRequestSlots(), 0);
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);
}

TEST_F(LocalPrefillProbeTest, WaitingAndTokenCountsTrackTheActualProbeState) {
    scheduler_->SubmitLocalPrefillProbe(MakeRequestSpec("probe", 3));
    EXPECT_EQ(scheduler_->RequestLoad("missing"), std::make_pair(false, std::int64_t{0}));
    EXPECT_EQ(scheduler_->RequestLoad("probe"), std::make_pair(true, std::int64_t{6}));
    ASSERT_NE(FindForwardBatch(PlanOnce()), nullptr);
    Submit(MakeRequestSpec("client", 1));
    EXPECT_EQ(scheduler_->RequestLoad("probe"), std::make_pair(false, std::int64_t{2}));
    EXPECT_EQ(scheduler_->RequestLoad("client"), std::make_pair(true, std::int64_t{2}));
    SendAbortEvent("probe");
    SendForwardDone("probe");
    EXPECT_EQ(scheduler_->RequestLoad("probe"), std::make_pair(false, std::int64_t{0}));
    EXPECT_EQ(scheduler_->WaitingSize(), 1u);
    EXPECT_EQ(scheduler_->PendingPrefillTokens(), 2);
}

TEST_F(LocalPrefillProbeTest, QueuedProbeDoesNotCountAsWaitingBusiness) {
    Submit(MakeRequestSpec("client", 1));
    ASSERT_NE(FindForwardBatch(PlanOnce()), nullptr);
    SendForwardDone("client", {42});
    ASSERT_EQ(scheduler_->AwaitingDestinationSize(), 1u);

    scheduler_->SubmitLocalPrefillProbe(MakeRequestSpec("probe", 3));
    EXPECT_EQ(scheduler_->WaitingSize(), 1u);
    EXPECT_TRUE(scheduler_->RequestLoad("probe").first);
    EXPECT_EQ(scheduler_->RunningSize(), 1u);

    Submit(MakeRequestSpec("next-client", 1));
    EXPECT_EQ(scheduler_->WaitingSize(), 2u);
    EXPECT_TRUE(scheduler_->RequestLoad("probe").first);
    EXPECT_TRUE(scheduler_->RequestLoad("next-client").first);
    EXPECT_EQ(scheduler_->PendingPrefillTokens(), 8);
}

TEST_F(LocalPrefillProbeTest, AbortingRunningProbePreservesWaitingBusiness) {
    scheduler_->SubmitLocalPrefillProbe(MakeRequestSpec("probe", 3));
    ASSERT_NE(FindForwardBatch(PlanOnce()), nullptr);
    EXPECT_EQ(scheduler_->RunningSize(), 1u);

    Submit(MakeRequestSpec("client", 1));
    EXPECT_EQ(scheduler_->WaitingSize(), 1u);
    EXPECT_FALSE(scheduler_->RequestLoad("probe").first);
    EXPECT_TRUE(scheduler_->RequestLoad("client").first);

    SendAbortEvent("probe");
    EXPECT_EQ(scheduler_->AllocatedRequestSlots(), 1);
    EXPECT_EQ(scheduler_->RunningSize(), 0u);
    EXPECT_EQ(scheduler_->WaitingSize(), 1u);
    EXPECT_FALSE(scheduler_->RequestLoad("probe").first);
    EXPECT_TRUE(scheduler_->RequestLoad("client").first);
    SendForwardDone("probe");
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
        scheduler_->SubmitLocalPrefillProbe(spec);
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
    scheduler_->SubmitLocalPrefillProbe(MakeRequestSpec("cached", 3));
    const auto hit = PlanOnce();
    ASSERT_NE(FindForwardBatch(hit), nullptr);
    EXPECT_EQ(FindForwardBatch(hit)->extend_prefix_lens, (std::vector<std::int32_t>{4}));
    EXPECT_EQ(FindForwardBatch(hit)->input_lengths, (std::vector<std::int32_t>{2}));
    SendForwardDone("cached", {42});
    SendFinish("cached");
}

TEST_F(LocalPrefillProbeTest, DecodeWorkerRequiresBootstrapAndRejectsLocalPrefillProbe) {
    auto config = Config();
    config.role = Role::kD;
    config.decode_allocation_policy.reset();
    Scheduler decode{config};
    const auto client = MakeRequestSpec("client", 1);
    decode.SubmitRequests({client});
    EXPECT_EQ(decode.BootstrappingSize(), 1u);
    const auto idle =
        decode.NextExecutionPlan(Scheduler::PlanOptions{.allow_prefill = true, .apply_prefill_watermark = false});
    EXPECT_TRUE(FindForwardBatch(idle) == nullptr || FindForwardBatch(idle)->empty());
    EXPECT_FALSE(idle.remote_prefill.has_value());
    EXPECT_THROW(decode.SubmitLocalPrefillProbe(MakeRequestSpec("probe", 1)), std::invalid_argument);
    EXPECT_EQ(decode.AllocatedRequestSlots(), 0);
}

}  // namespace tokenspeed::test
