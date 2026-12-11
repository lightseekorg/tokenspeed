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

TEST(ExecutionEventTest, StoresConcreteEventsInInsertionOrder) {
    ExecutionEvent event;
    event.With(cache::WriteBackDone{.op_id = 7})
        .With(forward::Abort{.request_id = "r0"})
        .With(pd::BootstrappedEvent{"r1"});

    ASSERT_EQ(event.Events().size(), 3u);
    EXPECT_TRUE(std::holds_alternative<cache::WriteBackDone>(event.Events()[0]));
    EXPECT_TRUE(std::holds_alternative<forward::Abort>(event.Events()[1]));
    EXPECT_TRUE(std::holds_alternative<pd::BootstrappedEvent>(event.Events()[2]));
}

inline const ForwardBatch* FindForwardBatch(const std::vector<Operation>& operations) {
    for (const auto& operation : operations) {
        if (auto* batch = std::get_if<ForwardBatch>(&operation)) {
            return batch;
        }
    }
    return nullptr;
}

inline std::int32_t FindRequestIndex(const ForwardBatch* fwd, const std::string& rid) {
    if (fwd == nullptr) return -1;
    for (std::size_t i = 0; i < fwd->request_ids.size(); ++i) {
        if (fwd->request_ids[i] == rid) return static_cast<std::int32_t>(i);
    }
    return -1;
}

class FinishOnlyWriteBackTestSuite : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = SchedulerTestSuite::MakeConfig();
        cfg.device_allocator.total_pages = 8;
        cfg.host_allocator.total_pages = 8;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.cache_groups.front().total_pages = cfg.device_allocator.total_pages;
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_F(FinishOnlyWriteBackTestSuite, PrefillStreamsMlaPagesDecodeDefersUntilFinish) {
    Submit(MakeRequestSpec("r0", /*num_pages=*/2, /*start=*/1));
    const ExecutionPlan prefill = PlanOnce();
    EXPECT_TRUE(ExtractCacheOpsOfKind<WriteBackBatch>(prefill).empty())
        << "the first prefill admit has no completed pages yet";
    SendForwardDone("r0", {42});

    const ExecutionPlan after_prefill = PlanOnce();
    std::vector<CacheOperation> prefill_stores = ExtractCacheOpsOfKind<WriteBackBatch>(after_prefill);
    ASSERT_EQ(prefill_stores.size(), 1u) << "completed prompt pages stream when leaving prefill";
    const auto& prefill_write_back = std::get<WriteBackBatch>(prefill_stores.front());
    ASSERT_EQ(prefill_write_back.op_ids.size(), 1u);
    ASSERT_EQ(prefill_write_back.group_ids.size(), 1u);
    EXPECT_EQ(prefill_write_back.group_ids.front(), (std::vector<std::uint32_t>{0, 0}));
    SendWriteBackDone(prefill_write_back.op_ids.front());
    EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), 2);
    const HostCacheStats after_publication = scheduler_->GetHostCacheStats();
    EXPECT_EQ(after_publication.publication_stores.ops, 1u);
    EXPECT_EQ(after_publication.publication_stores.blocks, (std::vector<std::uint64_t>{2}));
    EXPECT_EQ(after_publication.finish_stores.ops, 0u);

    SendForwardDone("r0", {43});
    EXPECT_TRUE(ExtractCacheOpsOfKind<WriteBackBatch>(PlanOnce()).empty());
    SendForwardDone("r0", {44});
    EXPECT_TRUE(ExtractCacheOpsOfKind<WriteBackBatch>(PlanOnce()).empty())
        << "ordinary decode must not stream a newly completed MLA page";
    SendForwardDone("r0", {45});
    SendFinish("r0");

    const ExecutionPlan finish_plan = PlanOnce();
    const std::vector<CacheOperation> finish_stores = ExtractCacheOpsOfKind<WriteBackBatch>(finish_plan);
    ASSERT_EQ(finish_stores.size(), 1u);
    const auto& finish_write_back = std::get<WriteBackBatch>(finish_stores.front());
    ASSERT_EQ(finish_write_back.group_ids.size(), 1u);
    EXPECT_EQ(finish_write_back.group_ids.front(), (std::vector<std::uint32_t>{0, 0}))
        << "finish writes the new decode MLA page and the partial page at the computed frontier (7 tokens: page "
           "2 plus a one-token tail)";
    SendWriteBackDone(finish_write_back.op_ids.front());
    EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), 4);
    // Finish requeues the whole chain: the two prompt pages are skipped as
    // already on Host, the decode page and the tail are stored.
    const HostCacheStats stats = scheduler_->GetHostCacheStats();
    EXPECT_EQ(stats.publication_stores.ops, 1u) << "decode publishes nothing to Host";
    EXPECT_EQ(stats.finish_stores.ops, 1u);
    EXPECT_EQ(stats.finish_stores.blocks, (std::vector<std::uint64_t>{2}));
    EXPECT_EQ(stats.finish_stores.host_cached, 2u);
    EXPECT_EQ(
        stats.finish_stores.in_flight + stats.finish_stores.evicted_before_drain + stats.finish_stores.no_placement,
        0u);
}

TEST_F(FinishOnlyWriteBackTestSuite, FinishStoresTheTailOfAOneTokenPrompt) {
    Submit(RequestSpec{.request_id = "r0", .tokens = {1}});
    PlanOnce();
    SendForwardDone("r0", {42});
    SendFinish("r0");

    // One computed token: no full page, but the partial page [0, 1) is a
    // resumable boundary for any prompt starting with that token.
    const std::vector<CacheOperation> finish_stores = ExtractCacheOpsOfKind<WriteBackBatch>(PlanOnce());
    ASSERT_EQ(finish_stores.size(), 1u);
    const auto& finish_write_back = std::get<WriteBackBatch>(finish_stores.front());
    EXPECT_EQ(finish_write_back.group_ids.front(), (std::vector<std::uint32_t>{0}));
    EXPECT_EQ(finish_write_back.page_offsets.front(), (std::vector<std::int32_t>{0}));
}

TEST_F(FinishOnlyWriteBackTestSuite, AbortEmitsNoStore) {
    Submit(MakeRequestSpec("r0", /*num_pages=*/2, /*start=*/1));
    PlanOnce();
    SendForwardDone("r0", {42});
    PlanOnce();
    SendForwardDone("r0", {43});
    SendAbortEvent("r0");

    EXPECT_TRUE(ExtractCacheOpsOfKind<WriteBackBatch>(PlanOnce()).empty());
    const TierTransferManager::WriteBackStats finish_stores = scheduler_->GetHostCacheStats().finish_stores;
    EXPECT_EQ(finish_stores.ops, 0u);
    EXPECT_EQ(finish_stores.host_cached + finish_stores.in_flight + finish_stores.evicted_before_drain +
                  finish_stores.no_placement + finish_stores.blocks[0],
              0u)
        << "an abort drains no finish candidate";
}

TEST_F(FinishOnlyWriteBackTestSuite, MultipleRequestsFinishingInOneAdvanceBatchIntoOneWriteBack) {
    Submit(MakeRequestSpec("r0", /*num_pages=*/1, /*start=*/1));
    Submit(MakeRequestSpec("r1", /*num_pages=*/1, /*start=*/100));
    Submit(MakeRequestSpec("r2", /*num_pages=*/1, /*start=*/200));
    PlanOnce();
    SendForwardDone("r0", {42});
    SendForwardDone("r1", {43});
    SendForwardDone("r2", {44});

    // Drain initial prompt publication stores first.
    const ExecutionPlan after_prefill = PlanOnce();
    AckWriteBacks(after_prefill);
    EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), 3);

    // Advance one decode token per request, then finish all three in one Advance.
    SendForwardDone("r0", {45});
    SendForwardDone("r1", {46});
    SendForwardDone("r2", {47});
    ExecutionEvent finish_batch;
    finish_batch.With(forward::Finish{.request_id = "r0"})
        .With(forward::Finish{.request_id = "r1"})
        .With(forward::Finish{.request_id = "r2"});
    scheduler_->Advance(std::move(finish_batch));

    const ExecutionPlan finish_plan = PlanOnce();
    const std::vector<CacheOperation> finish_stores = ExtractCacheOpsOfKind<WriteBackBatch>(finish_plan);
    ASSERT_EQ(finish_stores.size(), 1u);
    const auto& wb = std::get<WriteBackBatch>(finish_stores.front());
    ASSERT_EQ(wb.op_ids.size(), 1u) << "all finishing requests in one Advance share one write-back op";
    ASSERT_EQ(wb.group_ids.size(), 1u);
    EXPECT_EQ(wb.group_ids.front().size(), 3u);
    EXPECT_FALSE(scheduler_->CanClearCache()) << "batched finish store pins all source blocks until ack";

    SendWriteBackDone(wb.op_ids.front());
    EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), 6);
    const HostCacheStats stats = scheduler_->GetHostCacheStats();
    EXPECT_EQ(stats.finish_stores.ops, 1u);
    EXPECT_EQ(stats.finish_stores.host_cached, 3u);
    EXPECT_TRUE(scheduler_->CanClearCache());
}

TEST_F(FinishOnlyWriteBackTestSuite, ReplayableFineGrainedGroupSkipsHostStoresOnFinish) {
    SchedulerConfig cfg = MakeConfig();
    cfg.prefix_granularity = 8;
    cfg.device_allocator.total_pages = 16;
    cfg.host_allocator.total_pages = 16;
    cfg.cache_groups[0].block_granularity = 8;
    cfg.cache_groups[0].cache_blocks_per_lcm_block = 2;
    cfg.cache_groups[0].total_pages = 32;
    cfg.cache_groups.push_back(CacheGroupConfig{
        .group_id = "replay_tail",
        .block_granularity = 2,
        .total_pages = 64,
        .cache_blocks_per_lcm_block = 4,
        .attn_kind = AttnKind::kSlidingWindow,
        .sliding_window_tokens = 2,
        .replayable = true,
    });
    cfg = WithHostPackingFromDevice(cfg);
    scheduler_ = std::make_unique<Scheduler>(cfg);

    Submit(RequestSpec{.request_id = "r0", .tokens = MakeTokens(16, 1)});
    PlanOnce();
    SendForwardDone("r0", {42});
    SendFinish("r0");

    const ExecutionPlan finish_plan = PlanOnce();
    const std::vector<CacheOperation> finish_stores = ExtractCacheOpsOfKind<WriteBackBatch>(finish_plan);
    ASSERT_EQ(finish_stores.size(), 1u);
    const auto& wb = std::get<WriteBackBatch>(finish_stores.front());
    ASSERT_EQ(wb.group_ids.size(), 1u);
    // Only the cached full-attention group (group 0) is queued for Host store;
    // the replayable fine-grained group (group 1) produces zero Host stores.
    EXPECT_EQ(wb.group_ids.front(), (std::vector<std::uint32_t>{0, 0}));
    SendWriteBackDone(wb.op_ids.front());
    EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), 2);
}

class FinishOnlyHybridWriteBackTestSuite : public FinishOnlyWriteBackTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = FinishOnlyWriteBackTestSuite::MakeConfig();
        cfg.device_allocator.total_pages = 16;
        cfg.host_allocator.total_pages = 16;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.cache_groups.front().total_pages = cfg.device_allocator.total_pages;
        for (std::int32_t i = 0; i < 3; ++i) {
            CacheGroupConfig state = cfg.cache_groups.front();
            state.group_id = "state_" + std::to_string(i);
            state.attn_kind = AttnKind::kState;
            state.block_granularity = 0;
            cfg.cache_groups.push_back(std::move(state));
        }
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_F(FinishOnlyHybridWriteBackTestSuite, FinishStoresDecodeMlaPagesAndTheFinalKdaStates) {
    Submit(MakeRequestSpec("r0", /*num_pages=*/2, /*start=*/1));
    const ExecutionPlan prefill = PlanOnce();
    EXPECT_TRUE(ExtractCacheOpsOfKind<WriteBackBatch>(prefill).empty());
    SendForwardDone("r0", {42});

    const ExecutionPlan after_prefill = PlanOnce();
    std::vector<CacheOperation> prefill_stores = ExtractCacheOpsOfKind<WriteBackBatch>(after_prefill);
    ASSERT_EQ(prefill_stores.size(), 1u);
    const auto& prefill_write_back = std::get<WriteBackBatch>(prefill_stores.front());
    ASSERT_EQ(prefill_write_back.group_ids.size(), 1u);
    EXPECT_EQ(prefill_write_back.group_ids.front(), (std::vector<std::uint32_t>{0, 0, 1, 2, 3}))
        << "the prompt end streams every MLA page plus the prompt-end state of each of three KDA groups";
    SendWriteBackDone(prefill_write_back.op_ids.front());
    EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), 5);

    SendForwardDone("r0", {43});
    EXPECT_TRUE(ExtractCacheOpsOfKind<WriteBackBatch>(PlanOnce()).empty());
    SendForwardDone("r0", {44});
    EXPECT_TRUE(ExtractCacheOpsOfKind<WriteBackBatch>(PlanOnce()).empty())
        << "ordinary decode must not stream the new MLA page or a state";
    SendForwardDone("r0", {45});
    SendFinish("r0");
    const std::vector<CacheOperation> finish_stores = ExtractCacheOpsOfKind<WriteBackBatch>(PlanOnce());
    ASSERT_EQ(finish_stores.size(), 1u);
    const auto& finish_write_back = std::get<WriteBackBatch>(finish_stores.front());
    ASSERT_EQ(finish_write_back.group_ids.size(), 1u);
    EXPECT_EQ(finish_write_back.group_ids.front(), (std::vector<std::uint32_t>{0, 0, 1, 2, 3}))
        << "finish writes the decode MLA page, the MLA tail and each KDA group's final state";
    SendWriteBackDone(finish_write_back.op_ids.front());
    EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), 10);
}

TEST_F(FinishOnlyHybridWriteBackTestSuite, FinalCheckpointSurvivesOwnerRetirementUntilHostStoreAck) {
    Submit(RequestSpec{.request_id = "r0", .tokens = {1, 2, 3}});
    PlanOnce();
    SendForwardDone("r0", {4});
    SendFinish("r0");
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);
    const ExecutionPlan stores = PlanOnce();
    ASSERT_FALSE(ExtractCacheOpsOfKind<WriteBackBatch>(stores).empty());
    EXPECT_FALSE(scheduler_->CanClearCache()) << "the pending store still pins the final KV and State blocks";

    // The finished request has gone; reusing its id also reuses the complete
    // unaligned checkpoint while the first request's Host store is pending.
    Submit(RequestSpec{.request_id = "r0", .tokens = {1, 2, 3, 4}});
    const ExecutionPlan hit = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(hit.Operations());
    ASSERT_NE(batch, nullptr);
    ASSERT_EQ(batch->request_ids.size(), 1u);
    EXPECT_EQ(batch->extend_prefix_lens.front(), 3);
    AckWriteBacks(stores);
    SendForwardDone("r0", {5});
    SendFinish("r0");
    const ExecutionPlan final = PlanOnce();
    AckWriteBacks(final);
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);
    EXPECT_TRUE(scheduler_->CanClearCache());
    EXPECT_TRUE(scheduler_->ClearCache());
}

class LoadBackDoneTestSuite : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        auto cfg = SchedulerTestSuite::MakeConfig();
        cfg.decode_input_tokens = 0;
        cfg.device_allocator.total_pages = 7;
        cfg.host_allocator.total_pages = 32;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.enable_l3_storage = false;
        return cfg;
    }

    // The seeds finish right after their prefill (a zero decode width plans
    // no decode step): the quiescent finish publishes the prompt pages, whose
    // stream to Host rides the next plan. Of the six usable Device pages,
    // r_fill's five (four pages and the copy-in block of its prompt end at 7)
    // evict one of r1's and r_fill2's two evict the other, the least recently
    // used, so r1's prompt stays on Host alone.
    void SetupHostCache() {
        Submit(MakeRequestSpec("r1", /*num_pages=*/2, /*start=*/1));
        PlanOnce();
        SendForwardDone("r1", {42});
        SendFinish("r1");
        const ExecutionPlan seed_stream = PlanOnce();
        ASSERT_FALSE(ExtractCacheOpsOfKind<WriteBackBatch>(seed_stream).empty())
            << "SetupHostCache: expected WriteBack op for r1";
        AckWriteBacks(seed_stream);
        PlanOnce();

        Submit(RequestSpec{.request_id = "r_fill", .tokens = MakeTokens(7, 100)});
        PlanOnce();
        SendForwardDone("r_fill", {200});
        SendFinish("r_fill");
        AckWriteBacks(PlanOnce());
        PlanOnce();

        Submit(MakeRequestSpec("r_fill2", /*num_pages=*/2, /*start=*/300));
        PlanOnce();
        SendForwardDone("r_fill2", {201});
        SendFinish("r_fill2");
        AckWriteBacks(PlanOnce());
        PlanOnce();
    }
};

// After host cache is populated, a new request with same tokens should see
// the host cache and be scheduled with reduced input_length (host pages already cached).
TEST_F(LoadBackDoneTestSuite, LoadBackDonePrefixLenChangesInForward) {
    SetupHostCache();
    // The fills' admissions evicted r1's two pages after they reached Host.
    const CacheEvictor::DeviceEvictionCounts seeded = scheduler_->GetHostCacheStats().device_evictions.admission;
    EXPECT_EQ(seeded.blocks, 2u);
    EXPECT_EQ(seeded.host_resident, 2u);

    Submit(MakeRequestSpec("r2", /*num_pages=*/2, /*start=*/1));
    auto plan = PlanOnce();
    auto* fwd = FindForwardBatch(plan.Operations());
    ASSERT_NE(fwd, nullptr);
    auto idx = FindRequestIndex(fwd, "r2");
    ASSERT_GE(idx, 0) << "r2 should be in forward after host cache hit";

    // With prefix_granularity=2 and 4 prefill tokens, FullPrefixPages(except_last=true)
    // yields 3 tokens → 1 matchable page. Host has 2 pages but only 1 matches.
    // unscheduled = 4 - 1*2 = 2, so input_length = 2 and extend_prefix_len = 1*prefix_granularity = 2.
    EXPECT_EQ(fwd->input_lengths[idx], 2) << "host hit covers 1 page; 2 tokens remain";

    if (!fwd->extend_prefix_lens.empty()) {
        EXPECT_EQ(fwd->extend_prefix_lens[idx], 1 * PrefixGranularity())
            << "extend_prefix_len should cover the 1 loadback page";
    }
    // The Device holds none of r2's prompt, so the Host wins with the one page
    // and loads it: all of it counts as a Host hit and as a Host gain.
    const HostCacheStats stats = scheduler_->GetHostCacheStats();
    EXPECT_EQ(stats.prefix_hits.device_hit_tokens, 0u);
    EXPECT_EQ(stats.prefix_hits.host_hit_tokens, 2u);
    EXPECT_EQ(stats.prefix_hits.host_gain_tokens, 2u);
    EXPECT_EQ(stats.prefix_hits.prompt_tokens, 4u + 7u + 4u + 4u);
    EXPECT_EQ(stats.prefix_loads.ops, 1u) << "r2's load-back of the one page";
    EXPECT_EQ(stats.prefix_loads.blocks, (std::vector<std::uint64_t>{1}));
}

class DisaggDecodeAdmissionTestSuite : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.prefix_granularity = 2;
        // Cache block 0 is the null page, leaving three usable pages.
        cfg.device_allocator.total_pages = 4;
        cfg.host_allocator.total_pages = 4;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.max_scheduled_tokens = 2;
        cfg.max_batch_size = 1;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.decode_input_tokens = 1;
        cfg.role = Role::kD;
        cfg.enable_l3_storage = false;
        cfg.disable_l2_cache = false;
        cfg.disable_prefix_cache = true;

        CacheGroupConfig full;
        full.group_id = "full";
        full.block_granularity = cfg.prefix_granularity;
        full.total_pages = cfg.device_allocator.total_pages;
        full.attn_kind = AttnKind::kFull;
        full.transfer_policy = CacheTransferPolicy::FullSuffix;
        cfg.cache_groups = {full};
        SetTestSnapshotPool(cfg);
        return cfg;
    }

    void SendBootstrapped(const std::string& request_id) {
        ExecutionEvent event;
        event.With(pd::BootstrappedEvent{request_id});
        scheduler_->Advance(std::move(event));
    }

    void SendRemotePrefillDone(const std::string& request_id, std::int32_t bootstrap_token) {
        ExecutionEvent event;
        event.With(pd::RemotePrefillDoneEvent{request_id, bootstrap_token});
        scheduler_->Advance(std::move(event));
    }
};

TEST_F(DisaggDecodeAdmissionTestSuite, ReservesWholeDestinationAndSurvivesRemoteCompletion) {
    Submit({MakeRequestSpec("r0", /*num_pages=*/2, /*start=*/1)});
    SendBootstrapped("r0");

    const ExecutionPlan admission = PlanOnce();
    const ForwardBatch* prefill = FindRemoteAdmission(admission);
    ASSERT_NE(prefill, nullptr);
    EXPECT_EQ(prefill->request_ids, (std::vector<std::string>{"r0"}));
    EXPECT_EQ(prefill->input_lengths, (std::vector<std::int32_t>{4}));
    ASSERT_EQ(prefill->BlockTables().count("full"), 1u);
    EXPECT_EQ(prefill->BlockTables().at("full").at(0).size(), 3u);
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 3u);

    SendRemotePrefillDone("r0", /*bootstrap_token=*/42);
    const ExecutionPlan decode_plan = PlanOnce();
    const ForwardBatch* decode = FindForwardBatch(decode_plan.Operations());
    ASSERT_NE(decode, nullptr);
    const std::int32_t r0 = FindRequestIndex(decode, "r0");
    ASSERT_GE(r0, 0);
    EXPECT_EQ(decode->decode_input_ids[static_cast<std::size_t>(r0)], 42);
    ASSERT_EQ(decode->BlockTables().count("full"), 1u);
    EXPECT_EQ(decode->BlockTables().at("full")[static_cast<std::size_t>(r0)].size(), 3u);
}

class DisaggDecodePriorityTestSuite : public DisaggDecodeAdmissionTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = DisaggDecodeAdmissionTestSuite::MakeConfig();
        cfg.device_allocator.total_pages = 5;
        cfg.max_batch_size = 2;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.cache_groups.front().total_pages = cfg.device_allocator.total_pages;
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_F(DisaggDecodePriorityTestSuite, PrefillDoneDoesNotMixWithAnotherSubmittedRequest) {
    Submit(MakeRequestSpec("a", /*num_pages=*/1));
    SendBootstrapped("a");

    const ExecutionPlan admission = PlanOnce();
    ASSERT_NE(FindRemoteAdmission(admission), nullptr);
    ASSERT_EQ(FindRemoteAdmission(admission)->request_ids, (std::vector<std::string>{"a"}));
    SendRemotePrefillDone("a", /*bootstrap_token=*/42);
    Submit(MakeRequestSpec("b", /*num_pages=*/1, /*start=*/101));
    SendBootstrapped("b");

    const ExecutionPlan next = PlanOnce();
    const ForwardBatch* forward = FindForwardBatch(next.Operations());
    ASSERT_NE(forward, nullptr);
    EXPECT_EQ(forward->request_ids, (std::vector<std::string>{"a"})) << "a's bootstrap decode runs";
    // The remote admission rides plan.remote_prefill beside the decode
    // batch: it consumes no token budget and no batch slot, so there is
    // nothing to defer for.
    const ForwardBatch* beside = FindRemoteAdmission(next);
    ASSERT_NE(beside, nullptr) << "a remote admission rides beside the decode batch";
    EXPECT_EQ(beside->request_ids, (std::vector<std::string>{"b"}));
    EXPECT_EQ(beside->NumExtends(), 1u);
    EXPECT_EQ(scheduler_->DecodingSize(), 1u);
}

// D-role retraction: two request slots, six usable Device parents. "running"
// (2-page prompt, 3 blocks) decodes beside "other" (2-page prompt, 3 blocks)
// whose remote prefill never completes until the test says so -- a
// RemotePrefilling request is PD-pinned, never a victim, and holds its pages
// without growing. A third prompt, "blocked", then finds no room.
class DecodeRetractionL2TestSuite : public DisaggDecodeAdmissionTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = DisaggDecodeAdmissionTestSuite::MakeConfig();
        cfg.disable_l2_cache = false;
        cfg.disable_prefix_cache = false;
        cfg.device_allocator.total_pages = 7;
        cfg.host_allocator.total_pages = 7;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.max_batch_size = 2;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.cache_groups.front().total_pages = cfg.device_allocator.total_pages;
        SetTestSnapshotPool(cfg);
        return cfg;
    }

    // Admits "running" and "other" remotely, lands "running" and lets it
    // decode until it needs a fourth page while "blocked" waits: that round
    // retracts "running" (the blocker itself; its pages serve the waiting
    // prompt) and admits "blocked" on them. Returns the retraction round.
    // Post: running is Retracted at 7 tokens (6 computed, 3 pages), other is
    // RemotePrefilling, blocked is RemotePrefilling, the Device pool is full.
    void DriveRunningToRetraction(ExecutionPlan& retract) {
        Submit({MakeRequestSpec("running", /*num_pages=*/2, /*start=*/1),
                MakeRequestSpec("other", /*num_pages=*/2, /*start=*/201)});
        SendBootstrapped("running");
        SendBootstrapped("other");
        ExecutionPlan first = PlanOnce();
        ASSERT_NE(FindRemoteAdmission(first), nullptr);
        ASSERT_EQ(FindRemoteAdmission(first)->request_ids, (std::vector<std::string>{"running"}));
        ExecutionPlan second = PlanOnce();
        ASSERT_NE(FindRemoteAdmission(second), nullptr);
        ASSERT_EQ(FindRemoteAdmission(second)->request_ids, (std::vector<std::string>{"other"}));
        SendRemotePrefillDone("running", /*bootstrap_token=*/42);
        ASSERT_EQ(scheduler_->AvailableLcmBlocks(), 0);

        Submit({MakeRequestSpec("blocked", /*num_pages=*/2, /*start=*/101)});
        SendBootstrapped("blocked");
        // Two decodes fit the reserve (tokens 5 and 6); the third needs a page.
        for (const std::int32_t token : {43, 44}) {
            ExecutionPlan decode = PlanOnce();
            const ForwardBatch* forward = FindForwardBatch(decode.Operations());
            ASSERT_NE(forward, nullptr);
            ASSERT_EQ(forward->request_ids, (std::vector<std::string>{"running"}));
            ASSERT_EQ(FindRemoteAdmission(decode), nullptr) << "blocked does not fit";
            ASSERT_EQ(scheduler_->RetractedSize(), 0u) << "a request with a forward out is never retracted";
            SendForwardDone("running", {token});
        }
        retract = PlanOnce();
        ASSERT_EQ(scheduler_->RetractedSize(), 1u) << "running gave way";
        ASSERT_TRUE(FindForwardBatch(retract.Operations())->request_ids.empty());
        ASSERT_NE(FindRemoteAdmission(retract), nullptr);
        ASSERT_EQ(FindRemoteAdmission(retract)->request_ids, (std::vector<std::string>{"blocked"}))
            << "the freed pages serve the waiting prompt in the same round";
        ASSERT_EQ(scheduler_->RequestTokenSize("running"), 7);
    }

    void FinishRemote(const std::string& request_id, std::int32_t bootstrap_token) {
        SendRemotePrefillDone(request_id, bootstrap_token);
        SendAbortEvent(request_id);
    }
};

class DecodeRetractionCapacityTestSuite : public DecodeRetractionL2TestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = DecodeRetractionL2TestSuite::MakeConfig();
        cfg.device_allocator.total_pages = 16;
        cfg.host_allocator.total_pages = 6;  // null parent + five retraction parents
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.max_batch_size = 3;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.cache_groups.front().total_pages = cfg.device_allocator.total_pages;
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

// Eight usable parents and three slots: room for a restore beside a decoding
// request and a remote admission in the same round once a large pinned
// neighbour leaves.
class DecodeRetractionMixedTestSuite : public DecodeRetractionL2TestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = DecodeRetractionL2TestSuite::MakeConfig();
        cfg.device_allocator.total_pages = 9;
        cfg.cache_groups.front().total_pages = cfg.device_allocator.total_pages;
        cfg.max_batch_size = 3;
        cfg.max_resident_requests = cfg.max_batch_size;
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

class DecodeRetractionWithoutL2TestSuite : public DecodeRetractionL2TestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = DecodeRetractionL2TestSuite::MakeConfig();
        cfg.disable_l2_cache = true;
        cfg.host_allocator.total_pages = 0;
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

// One usable Host L2 parent: of the victim's three published slots, the split
// places one on the Host and sends two to the snapshot pool.
class DecodeRetractionOneHostParentTestSuite : public DecodeRetractionL2TestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = DecodeRetractionL2TestSuite::MakeConfig();
        cfg.host_allocator.total_pages = 2;  // null parent + one
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        return cfg;
    }
};

// And a one-page snapshot pool: the split's two pool slots are too many.
class DecodeRetractionOneSnapshotPageTestSuite : public DecodeRetractionOneHostParentTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = DecodeRetractionOneHostParentTestSuite::MakeConfig();
        cfg.snapshot_allocator.total_pages = 2;  // null parent + one
        return cfg;
    }
};

class DecodeRetractionNoPrefixCacheTestSuite : public DecodeRetractionL2TestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = DecodeRetractionL2TestSuite::MakeConfig();
        cfg.disable_prefix_cache = true;
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

// The D role with write-back (docs/rfcs/0005-runtime-pd-roles.md): what its
// admissions evict is written back to the Host, and a later remote admission
// loads its Host hit below the landing, so the peer sends only what lies past
// it.
class DecodeWriteBackTestSuite : public DisaggDecodeAdmissionTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = DisaggDecodeAdmissionTestSuite::MakeConfig();
        cfg.disable_prefix_cache = false;
        cfg.device_allocator.total_pages = 5;  // the null page and four
        cfg.host_allocator.total_pages = 9;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
        cfg.cache_groups.front().total_pages = cfg.device_allocator.total_pages;
        SetTestSnapshotPool(cfg);
        return cfg;
    }

    // Lands `id`'s prompt and finishes it right after its first token.
    ExecutionPlan LandAndFinish(const RequestSpec& spec) {
        Submit({spec});
        SendBootstrapped(spec.request_id);
        ExecutionPlan admission = PlanOnce();
        EXPECT_NE(FindRemoteAdmission(admission), nullptr) << spec.request_id;
        SendRemotePrefillDone(spec.request_id, /*bootstrap_token=*/42);
        SendFinish(spec.request_id);
        PlanOnce();
        return admission;
    }
};

TEST_F(DecodeWriteBackTestSuite, ARemoteAdmissionLoadsItsHostHitAndLandsOnlyPastIt) {
    LandAndFinish(MakeRequestSpec("seed", /*num_pages=*/2, /*start=*/1));
    // Three pages and the decode room fill the Device: seed's cached pages
    // are evicted and written back.
    const ExecutionPlan pressure = LandAndFinish(MakeRequestSpec("pressure", /*num_pages=*/3, /*start=*/101));
    ASSERT_FALSE(ExtractCacheOpsOfKind<WriteBackBatch>(pressure).empty());
    AckWriteBacks(pressure);

    // hit continues seed's prompt by a page. The Device no longer holds
    // seed's two pages; the Host does.
    Submit({MakeRequestSpec("hit", /*num_pages=*/3, /*start=*/1)});
    SendBootstrapped("hit");
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* landing = FindRemoteAdmission(plan);
    ASSERT_NE(landing, nullptr);
    EXPECT_EQ(landing->request_ids, std::vector<std::string>{"hit"});
    EXPECT_EQ(landing->extend_prefix_lens, std::vector<std::int32_t>{4}) << "the peer sends only the third page";
    EXPECT_EQ(landing->input_lengths, std::vector<std::int32_t>{2});
    EXPECT_FALSE(ExtractCacheOpsOfKind<LoadBackBatch>(plan).empty()) << "the Host hit is loaded";
}

TEST_F(DecodeRetractionCapacityTestSuite, AdmissionDoesNotReserveFutureRetractionCapacity) {
    RequestSpec longest = MakeRequestSpec("a", /*num_pages=*/2, /*start=*/1);
    longest.max_new_tokens = 6;  // five-parent maximum retraction state
    RequestSpec short_b = MakeRequestSpec("b", /*num_pages=*/2, /*start=*/101);
    short_b.max_new_tokens = 2;  // three-parent maximum retraction state
    RequestSpec short_c = MakeRequestSpec("c", /*num_pages=*/2, /*start=*/201);
    short_c.max_new_tokens = 2;
    Submit({longest, short_b, short_c});
    SendBootstrapped("a");
    SendBootstrapped("b");
    SendBootstrapped("c");

    // One remote admission per round: each one reserves a whole prompt, so
    // admitting a queue's worth at once would drain the pool before any of
    // their KV arrives.
    const ExecutionPlan first_plan = PlanOnce();
    const ForwardBatch* first = FindRemoteAdmission(first_plan);
    ASSERT_NE(first, nullptr);
    EXPECT_EQ(first->request_ids, (std::vector<std::string>{"a"}));
    const ExecutionPlan second_plan = PlanOnce();
    const ForwardBatch* second = FindRemoteAdmission(second_plan);
    ASSERT_NE(second, nullptr);
    EXPECT_EQ(second->request_ids, (std::vector<std::string>{"b"}));
    const ExecutionPlan third_plan = PlanOnce();
    const ForwardBatch* third = FindRemoteAdmission(third_plan);
    ASSERT_NE(third, nullptr);
    EXPECT_EQ(third->request_ids, (std::vector<std::string>{"c"}));
    EXPECT_EQ(scheduler_->WaitingSize(), 0u);
}

TEST_F(DecodeRetractionL2TestSuite, InitialAdmissionAndDecodeDoNotUsePrefixL2) {
    Submit({MakeRequestSpec("r0", /*num_pages=*/2, /*start=*/1)});
    SendBootstrapped("r0");

    const ExecutionPlan admission = PlanOnce();
    EXPECT_TRUE(ExtractCacheOps(admission).empty());
    ASSERT_NE(FindForwardBatch(admission.Operations()), nullptr);

    SendRemotePrefillDone("r0", /*bootstrap_token=*/42);
    const ExecutionPlan decode = PlanOnce();
    EXPECT_TRUE(ExtractCacheOps(decode).empty());
    ASSERT_NE(FindForwardBatch(decode.Operations()), nullptr);
}

TEST_F(DecodeRetractionL2TestSuite, AnAbortedVictimStopsQualifyingForReadmission) {
    // Readmission order is read off the Retracted states themselves, so a
    // victim that dies while retracted simply stops qualifying -- there is no
    // separate queue that could still name it -- and its image dies with it.
    ExecutionPlan retract;
    DriveRunningToRetraction(retract);
    ASSERT_NE(FindSnapshotStore(retract), nullptr);
    EXPECT_EQ(scheduler_->WaitingSize(), 1u);
    EXPECT_EQ(scheduler_->SnapshotPoolFreeBlocks(), 6) << "6 computed tokens end on a page boundary: no tail page";
    AckImageStores(retract);
    EXPECT_EQ(scheduler_->HostPoolPinnedBlocks(), 3) << "the image pins its three published pages on Host";

    // The victim dies before it is ever restored.
    SendAbortEvent("running");
    EXPECT_EQ(scheduler_->WaitingSize(), 0u) << "the aborted victim leaves the waiting set";
    EXPECT_EQ(scheduler_->SnapshotPoolFreeBlocks(), 6) << "its image is released";
    EXPECT_EQ(scheduler_->HostPoolPinnedBlocks(), 0) << "and its Host L2 pins; the entries stay cached";
    EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), 3);

    FinishRemote("blocked", /*bootstrap_token=*/142);
    FinishRemote("other", /*bootstrap_token=*/242);
    const ExecutionPlan after_abort = PlanOnce();
    EXPECT_EQ(FindRestore(after_abort), nullptr) << "an aborted victim must not be restored";
}

TEST_F(DecodeRetractionL2TestSuite, RetractionLetsBlockedAdmissionRunAndRestoresTheVictimLater) {
    ExecutionPlan retract;
    DriveRunningToRetraction(retract);

    // The image's L2 leg is today's stream-ordered store of the published
    // pages; its tail leg -- here only the slot-state blob, since 6 computed
    // tokens end on a page boundary -- is the snapshot store.
    const auto write_back_ops = ExtractCacheOpsOfKind<WriteBackBatch>(retract);
    ASSERT_EQ(write_back_ops.size(), 1u);
    const auto& write_back = std::get<WriteBackBatch>(write_back_ops.front());
    ASSERT_EQ(write_back.op_ids.size(), 1u);
    EXPECT_EQ(write_back.source_pinned, std::vector<bool>{false})
        << "the victim's pages are granted away this round; the runtime must order the copy ahead of reuse";
    EXPECT_EQ(write_back.src_pages.at(0).size(), 3u);
    // Every published slot of the attempt took the L2 leg.
    const HostCacheStats retracted = scheduler_->GetHostCacheStats();
    EXPECT_EQ(retracted.retraction_stores.ops, 1u);
    EXPECT_EQ(retracted.retraction_stores.blocks, (std::vector<std::uint64_t>{3}));
    EXPECT_EQ(retracted.retraction_stores.host_cached + retracted.retraction_stores.in_flight +
                  retracted.retraction_stores.snapshot_fallback + retracted.retraction_stores.image_refused,
              0u);
    const SnapshotStoreBatch* store = FindSnapshotStore(retract);
    ASSERT_NE(store, nullptr) << "the tail leg always rides the plan: it carries the slot-state blob";
    EXPECT_EQ(store->request_ids, (std::vector<std::string>{"running"}));
    EXPECT_TRUE(store->src_pages.at(0).empty());
    EXPECT_EQ(store->snapshot_slots.at(0), 1) << "one blob slot, numbered from 1";
    EXPECT_GE(store->request_pool_indices.at(0), 1) << "the victim's slot, to export from";
    EXPECT_EQ(FindRestore(retract), nullptr) << "nothing is restored while its image is still in flight";
    EXPECT_EQ(scheduler_->WaitingSize(), 1u) << "the Retracted request remains visible as scheduler pressure";
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), 0) << "other and blocked hold the pool";

    SendWriteBackDone(write_back.op_ids.front());
    SendWriteBackDone(write_back.op_ids.front());  // Duplicate ACK is ignored.
    EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), 3) << "the L2 leg's ACK publishes the Host entries";
    EXPECT_EQ(scheduler_->HostPoolPinnedBlocks(), 3) << "and the suspended request pins every one of them";
    SendSnapshotDone(store->op_ids.front());
    SendSnapshotDone(store->op_ids.front());  // Duplicate ACK is ignored.

    // The restore (3 imaged pages + a decode slot) does not fit while other
    // and blocked hold the pool: it waits and retracts nobody.
    FinishRemote("blocked", /*bootstrap_token=*/142);
    const ExecutionPlan waiting = PlanOnce();
    EXPECT_EQ(FindRestore(waiting), nullptr);
    EXPECT_EQ(scheduler_->RetractedSize(), 1u);
    EXPECT_TRUE(scheduler_->PdTransferPinned("other")) << "other is never a victim";
    FinishRemote("other", /*bootstrap_token=*/242);

    // The restore rides beside an empty decode batch: no local prefill, no
    // load-back, and the request is schedulable only after the ACK.
    const ExecutionPlan recovery = PlanOnce();
    ASSERT_TRUE(FindForwardBatch(recovery.Operations())->request_ids.empty());
    EXPECT_TRUE(ExtractCacheOpsOfKind<LoadBackBatch>(recovery).empty());
    const SnapshotRestoreBatch* restore = FindRestore(recovery);
    ASSERT_NE(restore, nullptr);
    EXPECT_EQ(restore->request_ids, (std::vector<std::string>{"running"}));
    EXPECT_EQ(restore->snapshot_slots.at(0), 1);
    EXPECT_GE(restore->request_pool_indices.at(0), 1) << "the new slot, to import into";
    EXPECT_EQ(restore->src_pages.at(0).size(), 3u) << "the published pages come back from L2";
    for (const std::uint8_t tier : restore->source_tiers.at(0)) {
        EXPECT_EQ(tier, static_cast<std::uint8_t>(HostTier::kL2));
    }
    EXPECT_EQ(scheduler_->DecodingSize(), 0u) << "a retracted request returns to Decode only after the ACK";
    EXPECT_EQ(scheduler_->WaitingSize(), 1u);
    const HostCacheStats restoring = scheduler_->GetHostCacheStats();
    EXPECT_EQ(restoring.restore_loads.ops, 1u);
    EXPECT_EQ(restoring.restore_loads.blocks, (std::vector<std::uint64_t>{3}));
    EXPECT_EQ(restoring.prefix_loads.ops, 0u) << "a restore is no prefix-hit load";
    SendRestoreDone(restore->op_ids.front());
    SendRestoreDone(restore->op_ids.front());  // Duplicate ACK is ignored.
    EXPECT_EQ(scheduler_->DecodingSize(), 1u);
    EXPECT_EQ(scheduler_->WaitingSize(), 0u);
    EXPECT_EQ(scheduler_->HostPoolPinnedBlocks(), 0) << "the restore released the pins";
    EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), 3) << "the entries stay cached";
    EXPECT_EQ(scheduler_->SnapshotPoolFreeBlocks(), 6);
    EXPECT_EQ(scheduler_->RequestTokenSize("running"), 7) << "the same tokens, nothing rebased";

    const ExecutionPlan decode = PlanOnce();
    const ForwardBatch* resumed = FindForwardBatch(decode.Operations());
    ASSERT_NE(resumed, nullptr);
    EXPECT_EQ(resumed->request_ids, (std::vector<std::string>{"running"}));
    EXPECT_EQ(resumed->NumExtends(), 0u) << "the D role runs no prefill of any kind";
    EXPECT_EQ(resumed->decode_input_ids.front(), 44)
        << "the first decode after a restore carries its input: the new slot holds no in-flight capture";
    EXPECT_EQ(resumed->BlockTables().at("full").at(0).size(), 4u) << "3 restored pages and the decode slot";
    SendForwardDone("running", {45});
    const ExecutionPlan next = PlanOnce();
    const ForwardBatch* ordinary = FindForwardBatch(next.Operations());
    ASSERT_NE(ordinary, nullptr);
    ASSERT_EQ(ordinary->request_ids, (std::vector<std::string>{"running"}));
    EXPECT_EQ(ordinary->decode_input_ids.front(), -1) << "from the second step on the device has its own capture";
}

TEST_F(DecodeRetractionOneHostParentTestSuite, PublishedSlotsWithoutAHostBlockRideTheSnapshotPool) {
    ExecutionPlan retract;
    DriveRunningToRetraction(retract);
    const TierTransferManager::WriteBackStats retraction_stores = scheduler_->GetHostCacheStats().retraction_stores;
    EXPECT_EQ(retraction_stores.ops, 1u);
    EXPECT_EQ(retraction_stores.blocks, (std::vector<std::uint64_t>{1}));
    EXPECT_EQ(retraction_stores.snapshot_fallback, 2u);
    EXPECT_EQ(retraction_stores.image_refused, 0u);
    EXPECT_EQ(scheduler_->SnapshotPoolFreeBlocks(), 6 - 2);
    AckImageStores(retract);
    FinishRemote("blocked", /*bootstrap_token=*/142);
    FinishRemote("other", /*bootstrap_token=*/242);

    const ExecutionPlan recovery = PlanOnce();
    const SnapshotRestoreBatch* restore = FindRestore(recovery);
    ASSERT_NE(restore, nullptr);
    EXPECT_EQ(restore->src_pages.at(0).size(), 3u);
    const TierTransferManager::LoadBackStats restore_loads = scheduler_->GetHostCacheStats().restore_loads;
    EXPECT_EQ(restore_loads.ops, 1u);
    EXPECT_EQ(restore_loads.blocks, (std::vector<std::uint64_t>{1})) << "the snapshot-pool rows are no L2 traffic";
    AckRestores(recovery);
    EXPECT_EQ(scheduler_->DecodingSize(), 1u);
}

TEST_F(DecodeRetractionOneSnapshotPageTestSuite, ARefusedImageAcquiresAndEvictsNothing) {
    Submit({MakeRequestSpec("running", /*num_pages=*/2, /*start=*/1),
            MakeRequestSpec("other", /*num_pages=*/2, /*start=*/201)});
    SendBootstrapped("running");
    SendBootstrapped("other");
    PlanOnce();
    PlanOnce();
    SendRemotePrefillDone("running", /*bootstrap_token=*/42);
    Submit({MakeRequestSpec("blocked", /*num_pages=*/2, /*start=*/101)});
    SendBootstrapped("blocked");
    for (const std::int32_t token : {43, 44}) {
        PlanOnce();
        SendForwardDone("running", {token});
    }

    // running needs a page and is the only victim: its image would put two
    // slots in a one-page pool, so the probe refuses it before a Host block
    // is acquired for it -- no slot is counted -- and running is aborted for
    // the Host's size.
    const std::int32_t host_free = scheduler_->HostPoolFreeBlocks();
    const ExecutionPlan refused = PlanOnce();
    EXPECT_EQ(scheduler_->RetractedSize(), 0u);
    EXPECT_TRUE(ExtractCacheOpsOfKind<WriteBackBatch>(refused).empty());
    const TierTransferManager::WriteBackStats retraction_stores = scheduler_->GetHostCacheStats().retraction_stores;
    EXPECT_EQ(retraction_stores.ops, 0u);
    EXPECT_EQ(retraction_stores.blocks, (std::vector<std::uint64_t>{0}));
    EXPECT_EQ(retraction_stores.snapshot_fallback, 0u);
    EXPECT_EQ(retraction_stores.image_refused, 0u);
    EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), 0);
    EXPECT_EQ(scheduler_->HostPoolFreeBlocks(), host_free);
    ASSERT_EQ(refused.aborts.size(), 1u);
    EXPECT_EQ(refused.aborts.front().request_id, "running");
    EXPECT_NE(refused.aborts.front().detail.find("--kvstore-size"), std::string::npos) << refused.aborts.front().detail;
}

TEST_F(DecodeRetractionNoPrefixCacheTestSuite, RestoreUsesItsOwnImageWithPrefixCachingDisabled) {
    ExecutionPlan retract;
    DriveRunningToRetraction(retract);
    // The victim's own pages are published for its image whatever the prefix
    // cache setting: disabling ordinary request-to-request reuse only stops
    // the admission probe.
    EXPECT_FALSE(ExtractCacheOpsOfKind<WriteBackBatch>(retract).empty())
        << "disabling ordinary prefix caching must not hide a request's own image";
    AckImageStores(retract);
    FinishRemote("blocked", /*bootstrap_token=*/142);
    FinishRemote("other", /*bootstrap_token=*/242);

    const ExecutionPlan recovery = PlanOnce();
    const SnapshotRestoreBatch* restore = FindRestore(recovery);
    ASSERT_NE(restore, nullptr);
    EXPECT_EQ(restore->src_pages.at(0).size(), 3u) << "the image comes back by copy";
    AckRestores(recovery);
    EXPECT_EQ(scheduler_->DecodingSize(), 1u);
}

// A D node with prefix caching disabled and no Host cache (a decode worker
// served with --disable-prefix-caching --disable-kvstore): no admission can
// hit a published page, so the landed request's decode steps and its finish
// publish nothing and its pages return straight to the free pool, as the
// fused case in test_kv_cache_lifecycle.cpp
// (SchedulerConfig::PublishesCompletedPages).
class DecodeNoPrefixCacheNoHostCacheTestSuite : public DisaggDecodeAdmissionTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = DisaggDecodeAdmissionTestSuite::MakeConfig();
        cfg.disable_prefix_cache = true;
        cfg.disable_l2_cache = true;
        cfg.host_allocator.total_pages = 0;
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

// Admission hashes the prompt only to probe the prefix cache: without it,
// nothing can match and the prompt stays unhashed.
TEST_F(DecodeNoPrefixCacheNoHostCacheTestSuite, AdmissionHashesThePromptOnlyWithPrefixCaching) {
    for (const bool prefix_cache : {false, true}) {
        SCOPED_TRACE(prefix_cache ? "with prefix caching" : "without prefix caching");
        config_.disable_prefix_cache = !prefix_cache;
        scheduler_ = std::make_unique<Scheduler>(config_);
        Submit({MakeRequestSpec("r0", /*num_pages=*/2, /*start=*/1)});
        SendBootstrapped("r0");
        ASSERT_NE(FindRemoteAdmission(PlanOnce()), nullptr);
        EXPECT_EQ(SchedulerTestAccess::PromptHashed(*scheduler_, "r0"), prefix_cache);
    }
}

TEST_F(DecodeNoPrefixCacheNoHostCacheTestSuite, FinishedRemotePrefillLeavesNoCacheOnlyParents) {
    const std::int32_t total = scheduler_->EmptyLcmBlocks();
    EXPECT_EQ(total, scheduler_->AvailableLcmBlocks());
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);

    // Two pages so a decode step crosses a page boundary.
    Submit({MakeRequestSpec("r0", /*num_pages=*/2, /*start=*/1)});
    SendBootstrapped("r0");
    const ExecutionPlan admission = PlanOnce();
    ASSERT_NE(FindRemoteAdmission(admission), nullptr);
    SendRemotePrefillDone("r0", /*bootstrap_token=*/42);
    EXPECT_GT(scheduler_->ActiveLcmBlocks(), 0);
    EXPECT_EQ(scheduler_->EmptyLcmBlocks() + scheduler_->ActiveLcmBlocks(), total)
        << "the landed request's pages are active, not cache-only";

    // Two decode steps: the first already lands on a fresh page past the
    // two-page prompt (the admission reserved the whole destination, so
    // this stays within the already-reserved third page).
    int tok = 43;
    for (int step = 0; step < 2; ++step) {
        ExecutionPlan decode = PlanOnce();
        ASSERT_NE(FindForwardBatch(decode.Operations()), nullptr);
        EXPECT_EQ(scheduler_->EmptyLcmBlocks() + scheduler_->ActiveLcmBlocks(), total)
            << "still no cache-only parents mid-decode on the D role";
        SendForwardDone("r0", {tok++});
    }

    SendFinish("r0");
    PlanOnce();
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);
    EXPECT_EQ(scheduler_->EmptyLcmBlocks(), total)
        << "D role + disabled prefix caching: the finished request's pages return to the free pool";
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), total);
}

TEST_F(DecodeRetractionL2TestSuite, RemotePrefillInFlightStallsAdditionalAdmission) {
    ExecutionPlan retract;
    DriveRunningToRetraction(retract);
    AckImageStores(retract);
    Submit({MakeRequestSpec("blocked-b", /*num_pages=*/2, /*start=*/301)});
    SendBootstrapped("blocked-b");

    const ExecutionPlan stalled = PlanOnce();
    EXPECT_EQ(FindRemoteAdmission(stalled), nullptr)
        << "another admission must wait while the first remote prefill can still make progress";
    const ForwardBatch* forward = FindForwardBatch(stalled.Operations());
    ASSERT_NE(forward, nullptr);
    EXPECT_TRUE(forward->request_ids.empty());
    EXPECT_EQ(FindRestore(stalled), nullptr) << "the restore waits for capacity and a request slot";
}

TEST_F(DecodeRetractionL2TestSuite, PrefillDoneRunsBeforeRetractedRecovery) {
    ExecutionPlan retract;
    DriveRunningToRetraction(retract);
    AckImageStores(retract);
    SendRemotePrefillDone("blocked", /*bootstrap_token=*/142);

    // Both request slots are taken (other, blocked): the ready decode runs
    // and the restore waits for a slot without stalling it.
    const ExecutionPlan next = PlanOnce();
    const ForwardBatch* forward = FindForwardBatch(next.Operations());
    ASSERT_NE(forward, nullptr);
    ASSERT_FALSE(forward->request_ids.empty());
    EXPECT_EQ(forward->request_ids.front(), "blocked")
        << "a ready Decode request must run before recovery can consume its capacity";
    EXPECT_EQ(forward->decode_input_ids.front(), 142);
    EXPECT_EQ(FindRestore(next), nullptr);
}

TEST_F(DecodeRetractionMixedTestSuite, ARestoreRidesBesideTheDecodeBatchAndARemoteAdmission) {
    // Eight usable parents: running (3) and other (a 4-page prompt, 5) fill
    // the pool; "blocked-a" (a 1-page prompt, 2 blocks) does not fit, and
    // running gives way at its third decode.
    Submit({MakeRequestSpec("running", /*num_pages=*/2, /*start=*/1),
            MakeRequestSpec("other", /*num_pages=*/4, /*start=*/201)});
    SendBootstrapped("running");
    SendBootstrapped("other");
    PlanOnce();
    PlanOnce();
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), 0);
    SendRemotePrefillDone("running", /*bootstrap_token=*/42);
    Submit({MakeRequestSpec("blocked-a", /*num_pages=*/1, /*start=*/101)});
    SendBootstrapped("blocked-a");
    ExecutionPlan retract;
    for (std::int32_t token = 43; token < 60 && scheduler_->RetractedSize() == 0u; ++token) {
        retract = PlanOnce();
        if (FindRequestIndex(FindForwardBatch(retract.Operations()), "running") >= 0) {
            SendForwardDone("running", {token});
        }
    }
    ASSERT_EQ(scheduler_->RetractedSize(), 1u);
    ASSERT_NE(FindRemoteAdmission(retract), nullptr);
    ASSERT_EQ(FindRemoteAdmission(retract)->request_ids, (std::vector<std::string>{"blocked-a"}));
    ASSERT_EQ(scheduler_->RequestTokenSize("running"), 7);
    AckImageStores(retract);
    SendRemotePrefillDone("blocked-a", /*bootstrap_token=*/142);
    FinishRemote("other", /*bootstrap_token=*/242);
    Submit({MakeRequestSpec("blocked-b", /*num_pages=*/1, /*start=*/301)});
    SendBootstrapped("blocked-b");

    // One round: running's restore (a cache op: 3 pages + a decode slot),
    // blocked-a's first decode (the batch) and blocked-b's remote admission
    // (the remote stream) all ride together; nothing claims the round.
    const ExecutionPlan together = PlanOnce();
    const SnapshotRestoreBatch* restore = FindRestore(together);
    ASSERT_NE(restore, nullptr);
    EXPECT_EQ(restore->request_ids, (std::vector<std::string>{"running"}));
    const ForwardBatch* forward = FindForwardBatch(together.Operations());
    ASSERT_NE(forward, nullptr);
    EXPECT_EQ(forward->request_ids, (std::vector<std::string>{"blocked-a"}));
    EXPECT_EQ(forward->decode_input_ids.front(), 142);
    ASSERT_NE(FindRemoteAdmission(together), nullptr);
    EXPECT_EQ(FindRemoteAdmission(together)->request_ids, (std::vector<std::string>{"blocked-b"}));
    EXPECT_FALSE(scheduler_->PdTransferPinned("running"))
        << "a restore is no PD transfer: nothing waits for a nonexistent completion";
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), 0);
    AckRestores(together);
    SendForwardDone("blocked-a", {143});

    const ExecutionPlan both = PlanOnce();
    const ForwardBatch* decodes = FindForwardBatch(both.Operations());
    ASSERT_NE(decodes, nullptr);
    EXPECT_EQ(decodes->request_ids, (std::vector<std::string>{"running", "blocked-a"}));
    EXPECT_EQ(decodes->NumExtends(), 0u);
}

TEST_F(DecodeRetractionWithoutL2TestSuite, WithoutHostCacheTheWholeImageRidesTheSnapshotPool) {
    ExecutionPlan retract;
    DriveRunningToRetraction(retract);
    EXPECT_TRUE(ExtractCacheOpsOfKind<WriteBackBatch>(retract).empty()) << "no Host cache, no L2 leg";
    const SnapshotStoreBatch* store = FindSnapshotStore(retract);
    ASSERT_NE(store, nullptr);
    EXPECT_EQ(store->src_pages.at(0).size(), 3u) << "every data page goes to the snapshot pool";
    EXPECT_EQ(scheduler_->SnapshotPoolFreeBlocks(), 6 - 3);
    AckImageStores(retract);
    FinishRemote("blocked", /*bootstrap_token=*/142);
    FinishRemote("other", /*bootstrap_token=*/242);

    const ExecutionPlan recovery = PlanOnce();
    const SnapshotRestoreBatch* restore = FindRestore(recovery);
    ASSERT_NE(restore, nullptr);
    EXPECT_EQ(restore->src_pages.at(0).size(), 3u);
    for (const std::uint8_t tier : restore->source_tiers.at(0)) {
        EXPECT_EQ(tier, static_cast<std::uint8_t>(HostTier::kSnapshotPool));
    }
    for (const std::string& hash : restore->content_hashes.at(0)) {
        EXPECT_TRUE(hash.empty()) << "pool rows carry no key";
    }
    EXPECT_TRUE(FindForwardBatch(recovery.Operations())->request_ids.empty()) << "no recompute of any suffix";
    AckRestores(recovery);
    EXPECT_EQ(scheduler_->RequestTokenSize("running"), 7);
    EXPECT_EQ(scheduler_->DecodingSize(), 1u);
    EXPECT_EQ(scheduler_->SnapshotPoolFreeBlocks(), 6);
}

TEST_F(DecodeRetractionL2TestSuite, WriteBackAckPublishesTheImagesHostEntries) {
    ExecutionPlan retract;
    DriveRunningToRetraction(retract);
    const auto write_back_ops = ExtractCacheOpsOfKind<WriteBackBatch>(retract);
    ASSERT_EQ(write_back_ops.size(), 1u);
    const auto& write_back = std::get<WriteBackBatch>(write_back_ops.front());
    ASSERT_EQ(write_back.op_ids.size(), 1u);

    // The victim's pages were freed and immediately granted to the blocked
    // admission in the same round -- no D2H source pin holds them (the
    // execution stream orders the copy ahead of the granted request's use).
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), 0);
    EXPECT_EQ(scheduler_->HostPoolFreeBlocks(), 6 - 3)
        << "the in-flight D2H operation must keep its Host destinations pinned";

    SendWriteBackDone(write_back.op_ids.front());
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), 0);
    EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), 3);
    EXPECT_EQ(scheduler_->HostPoolPinnedBlocks(), 3) << "published AND pinned by the suspended request";
    EXPECT_EQ(scheduler_->HostPoolFreeBlocks(), 6 - 3);
}

class PdSparseDecodeAdmissionTestSuite : public DisaggDecodeAdmissionTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = DisaggDecodeAdmissionTestSuite::MakeConfig();
        cfg.device_allocator.total_pages = 7;  // null parent + six usable LCM parents
        cfg.host_allocator.total_pages = 32;   // Keep retraction capacity outside these placement tests.
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.max_scheduled_tokens = 2;
        cfg.overlap_schedule_depth = 0;
        cfg.disable_prefix_cache = false;

        CacheGroupConfig full = cfg.cache_groups.front();
        full.group_id = "full";
        full.total_pages = 13;
        full.cache_blocks_per_lcm_block = 2;
        full.transfer_policy = CacheTransferPolicy::FullSuffix;

        CacheGroupConfig state = full;
        state.group_id = "state";
        state.total_pages = 7;
        state.cache_blocks_per_lcm_block = 1;
        state.attn_kind = AttnKind::kState;
        state.block_granularity = 0;
        state.transfer_policy = CacheTransferPolicy::LatestSnapshot;
        cfg.cache_groups = {full, state};
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

class PdSparseDecodeNoPrefixCacheTestSuite : public PdSparseDecodeAdmissionTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = PdSparseDecodeAdmissionTestSuite::MakeConfig();
        cfg.device_allocator.total_pages = 8;
        cfg.cache_groups[0].total_pages = 15;
        cfg.cache_groups[1].total_pages = 8;
        cfg.disable_prefix_cache = true;
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

// A D role whose model has a sliding-window group (W=4) with blocks half a
// prefix page (g=2, P=4): a tail hit lands the peer's retained window as a
// sparse suffix behind the hit's privatized tail blocks.
class PdSlidingWindowTailTestSuite : public DisaggDecodeAdmissionTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = DisaggDecodeAdmissionTestSuite::MakeConfig();
        cfg.prefix_granularity = 4;
        cfg.device_allocator.total_pages = 65;
        cfg.host_allocator.total_pages = 65;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.max_scheduled_tokens = 4;
        cfg.max_batch_size = 4;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.disable_prefix_cache = false;

        CacheGroupConfig full = cfg.cache_groups.front();
        full.block_granularity = 4;
        full.total_pages = cfg.device_allocator.total_pages;
        CacheGroupConfig swa = full;
        swa.group_id = "swa";
        swa.block_granularity = 2;
        swa.total_pages = 1 + 64 * 2;
        swa.cache_blocks_per_lcm_block = 2;
        swa.attn_kind = AttnKind::kSlidingWindow;
        swa.sliding_window_tokens = 4;
        cfg.cache_groups = {full, swa};
        SetTestSnapshotPool(cfg);
        return cfg;
    }

    // Lands `tokens` as a remote prompt, decodes once and finishes, so the
    // frontier (the prompt plus one generated token) is published.
    void SeedAndFinish(const std::string& id, std::vector<std::int32_t> tokens, std::int32_t bootstrap_token) {
        Submit({RequestSpec{.request_id = id, .tokens = std::move(tokens), .max_new_tokens = 4}});
        SendBootstrapped(id);
        ASSERT_NE(FindRemoteAdmission(PlanOnce()), nullptr) << id;
        SendRemotePrefillDone(id, bootstrap_token);
        ASSERT_NE(FindForwardBatch(PlanOnce().Operations()), nullptr) << id;
        SendForwardDone(id, {bootstrap_token + 1});
        SendFinish(id);
        PlanOnce();
    }
};

TEST_F(PdSlidingWindowTailTestSuite, AnUnalignedHitLandsTheWindowBehindThePrivatizedTail) {
    // The seed lands ten prompt tokens and finishes after one decode: its
    // frontier of eleven tokens publishes pages [0,4) and [4,8) of both
    // groups and the tail at 11 -- for the sliding group blocks [8,10) (full)
    // and [10,11) (partial), for the full group the partial block [8,11).
    SeedAndFinish("seed", MakeTokens(10), /*bootstrap_token=*/11);
    EXPECT_EQ(scheduler_->TailEntries(), 1u);

    // r2 shares eleven tokens: the hit is the tail at 11, which the sliding
    // group's two-token blocks do not divide. Its full tail block becomes
    // the hitter's copy, the partial one a fresh page the peer fills whole,
    // and the retained window lands behind them as a sparse suffix.
    RequestSpec r2{.request_id = "r2", .tokens = MakeTokens(11), .max_new_tokens = 4};
    r2.tokens.push_back(77);
    r2.tokens.push_back(78);
    Submit({r2});
    SendBootstrapped("r2");
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* destination = FindRemoteAdmission(plan);
    ASSERT_NE(destination, nullptr);
    EXPECT_EQ(destination->extend_prefix_lens, (std::vector<std::int32_t>{11}));
    EXPECT_EQ(destination->input_lengths, (std::vector<std::int32_t>{2}));
    const auto swa = destination->BlockTables().at("swa").at(0);
    // Seven two-token blocks cover the 13-token prompt and the decode slot.
    ASSERT_EQ(swa.size(), 7u);
    for (std::size_t slot = 0; slot < 4; ++slot) {
        EXPECT_EQ(swa.at(slot), 0) << "slot " << slot << " is below the window";
    }
    for (std::size_t slot = 4; slot < swa.size(); ++slot) {
        EXPECT_GT(swa.at(slot), 0) << "slot " << slot;
    }
    ASSERT_EQ(plan.pages_to_copy.at("swa").size(), 1u) << "the full tail block [8, 10) is the hitter's own copy";
    EXPECT_EQ(plan.pages_to_copy.at("swa").front().second, swa.at(4));
    EXPECT_EQ(std::ranges::count(plan.pages_to_zero.at("swa"), swa.at(5)), 1)
        << "the block containing token 11 is a fresh page the peer fills whole";
    EXPECT_EQ(std::ranges::count(plan.pages_to_zero.at("swa"), swa.at(6)), 1) << "the landing's own block";
    EXPECT_EQ(std::ranges::count(plan.pages_to_zero.at("swa"), swa.at(4)), 0) << "a copy destination is never zeroed";
    const auto full = destination->BlockTables().at("full").at(0);
    ASSERT_GE(full.size(), 4u);  // the prompt, the decode slot and the D's admission headroom
    EXPECT_TRUE(plan.pages_to_copy.at("full").empty()) << "the full group's only tail block is the partial one";
    EXPECT_EQ(std::ranges::count(plan.pages_to_zero.at("full"), full.at(2)), 0)
        << "the block containing token 11 ends inside the prompt: the peer fills it whole";
    EXPECT_EQ(std::ranges::count(plan.pages_to_zero.at("full"), full.at(3)), 1)
        << "the block holding the prompt end is partial";
    SendRemotePrefillDone("r2", /*bootstrap_token=*/79);
    const ExecutionPlan decode_plan = PlanOnce();
    const ForwardBatch* decode = FindForwardBatch(decode_plan.Operations());
    ASSERT_NE(decode, nullptr);
    // The first decode reads the window behind the 13 landed tokens, so the
    // copied block [8, 10) has already slid out.
    std::vector<std::int32_t> after_landing = swa;
    after_landing.at(4) = 0;
    EXPECT_EQ(decode->BlockTables().at("swa").at(0), after_landing);
}

class PdDecodeCapacityTestSuite : public PdSparseDecodeAdmissionTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = PdSparseDecodeAdmissionTestSuite::MakeConfig();
        cfg.device_allocator.total_pages = 9;  // null parent + eight usable parents
        cfg.max_scheduled_tokens = 8;
        cfg.cache_groups[0].total_pages = 17;
        cfg.cache_groups[1].total_pages = 9;
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

class PdSlidingSparseDecodeAdmissionTestSuite : public DisaggDecodeAdmissionTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = DisaggDecodeAdmissionTestSuite::MakeConfig();
        cfg.prefix_granularity = 4;
        cfg.device_allocator.total_pages = 8;
        cfg.host_allocator.total_pages = 0;
        cfg.max_scheduled_tokens = 16;
        cfg.disable_prefix_cache = false;

        CacheGroupConfig sliding;
        sliding.group_id = "sliding";
        sliding.block_granularity = 2;
        sliding.total_pages = cfg.device_allocator.total_pages;
        sliding.attn_kind = AttnKind::kSlidingWindow;
        sliding.sliding_window_tokens = 4;
        sliding.transfer_policy = CacheTransferPolicy::FullSuffix;
        cfg.cache_groups = {sliding};
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_F(PdDecodeCapacityTestSuite, SingleRequestCapacityChargesTheLandingShapeOnly) {
    // Full KV uses one 2-token page per two tokens, two pages per parent. A
    // State group is one live slot whatever the prompt length: one parent,
    // since the D role never prefills locally -- a retracted request comes back
    // by restoring that same shape. Eight usable parents therefore admit 28
    // total tokens: 14 pages = 7 full-KV parents plus 1 state parent, where
    // 29 would need an eighth.
    EXPECT_EQ(scheduler_->MaxSingleRequestTokens(), 28);
}

// The D role's State input is a Device tail checkpoint when its prompt
// claims the prompt-end state an earlier request left there: r1 repeats the
// nine tokens r0 computed and claims r0's state at 9. Once r1 decodes, its
// finish publishes its state at 10, which supersedes that one: big's landing
// evicts it first, as r1's reclaim, with its tail's KV block, and old's
// checkpoint, the least recently used, with its own; the prompt ending at 10
// still claims its state, the one ending at 9 no longer does. Had r1 left
// before any decode, its end state would be the state at 9 itself,
// superseding nothing: big's landing evicts only old's, and the prompt ending
// at 9 still claims its state.
TEST_F(PdSparseDecodeAdmissionTestSuite, AClaimedPromptEndStateIsSupersededOnlyByADecode) {
    config_.device_allocator.total_pages = 10;  // null parent + nine usable parents
    config_.cache_groups[0].total_pages = 19;
    config_.cache_groups[1].total_pages = 10;
    SetTestSnapshotPool(config_);
    for (const bool r1_decodes : {false, true}) {
        SCOPED_TRACE(r1_decodes);
        scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
        RequestSpec r1 = MakeRequestSpec("r1", /*num_pages=*/4, /*start=*/1);
        r1.tokens.push_back(42);
        // Each lands with the bootstrap token 42; old and r0 decode it and
        // leave at nine tokens.
        for (const auto& [id, start] : {std::pair{"old", 100}, std::pair{"r0", 1}, std::pair{"r1", 1}}) {
            const std::string request_id = id;
            Submit({request_id == "r1" ? r1 : MakeRequestSpec(request_id, /*num_pages=*/4, start)});
            SendBootstrapped(request_id);
            const ExecutionPlan plan = PlanOnce();
            const ForwardBatch* landing = FindRemoteAdmission(plan);
            ASSERT_NE(landing, nullptr) << request_id;
            EXPECT_EQ(landing->state_prefix_cached, std::vector<bool>{request_id == "r1"}) << request_id;
            SendRemotePrefillDone(request_id, /*bootstrap_token=*/42);
            if (request_id != "r1" || r1_decodes) {
                ASSERT_NE(FindForwardBatch(PlanOnce().Operations()), nullptr) << request_id;
                SendForwardDone(request_id, {43});
            }
            ExecutionEvent succeeded;
            succeeded.With(pd::SucceededEvent{request_id});
            scheduler_->Advance(succeeded);
            AckWriteBacks(PlanOnce());
        }

        Submit({MakeRequestSpec("big", /*num_pages=*/2, /*start=*/500)});
        SendBootstrapped("big");
        ASSERT_NE(FindRemoteAdmission(PlanOnce()), nullptr);
        // Each state at 9 leaves with its tail's KV block: old's as an
        // admission victim, r0's, once r1 decoded, as r1's reclaim.
        const CacheEvictor::DeviceEvictionStats evictions = scheduler_->GetHostCacheStats().device_evictions;
        EXPECT_EQ(evictions.admission.blocks, 2u);
        EXPECT_EQ(evictions.request_reclaim.blocks, r1_decodes ? 2u : 0u);
        SendAbortEvent("big");
        SendTransferStopped("big");
        PlanOnce();

        for (const bool ends_at_10 : {false, true}) {
            RequestSpec again = r1;
            again.request_id = ends_at_10 ? "again-10" : "again-9";
            if (ends_at_10) {
                again.tokens.push_back(42);
            }
            Submit({again});
            SendBootstrapped(again.request_id);
            const ExecutionPlan plan = PlanOnce();
            const ForwardBatch* landing = FindRemoteAdmission(plan);
            ASSERT_NE(landing, nullptr) << again.request_id;
            EXPECT_EQ(landing->state_prefix_cached, std::vector<bool>{ends_at_10 == r1_decodes}) << again.request_id;
            SendAbortEvent(again.request_id);
            SendTransferStopped(again.request_id);
            PlanOnce();
        }
    }
}

TEST_F(PdSparseDecodeAdmissionTestSuite, LandsThePromptEndStateInSlotOneAndDecodesInPlace) {
    Submit({MakeRequestSpec("r0", /*num_pages=*/4, /*start=*/1)});
    SendBootstrapped("r0");

    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* destination = FindRemoteAdmission(plan);
    ASSERT_NE(destination, nullptr);
    EXPECT_EQ(destination->state_prefix_cached, std::vector<bool>{false});
    const auto full = destination->BlockTables().at("full").at(0);
    ASSERT_EQ(full.size(), 5u);
    EXPECT_TRUE(std::ranges::all_of(full, [](std::int32_t page_id) { return page_id > 0; }));

    // The peer's final state lands in slot 1; slot 0 is the zero state, so
    // the first decode writes slot 1 in place.
    const auto state = destination->BlockTables().at("state").at(0);
    ASSERT_EQ(state.size(), 2u);
    EXPECT_EQ(state[0], 0);
    EXPECT_GT(state[1], 0);
    // The peer fills the four prompt pages and the state's slot 1 whole:
    // only the decode reserve page is zeroed.
    ASSERT_EQ(plan.pages_to_zero.size(), 2u);
    EXPECT_EQ(plan.pages_to_zero.at("full"), (std::vector<std::int32_t>{full.at(4)}));
    EXPECT_TRUE(plan.pages_to_zero.at("state").empty());
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), 2);
    EXPECT_TRUE(scheduler_->PdTransferPinned("r0"));

    SendRemotePrefillDone("r0", /*bootstrap_token=*/42);
    EXPECT_FALSE(scheduler_->PdTransferPinned("r0"));
    const ExecutionPlan decode_plan = PlanOnce();
    const ForwardBatch* decode = FindForwardBatch(decode_plan.Operations());
    ASSERT_NE(decode, nullptr);
    const auto decode_state = decode->BlockTables().at("state").at(0);
    ASSERT_EQ(decode_state.size(), 2u);
    EXPECT_EQ(decode_state[0], 0);
    EXPECT_EQ(decode_state[1], state[1]);
    SendForwardDone("r0", {43});
    const ExecutionPlan later_plan = PlanOnce();
    const ForwardBatch* later = FindForwardBatch(later_plan.Operations());
    ASSERT_NE(later, nullptr);
    EXPECT_EQ(later->BlockTables().at("state").at(0), decode_state) << "every decode writes slot 1 in place";

    SendForwardDone("r0", {44});  // the last decode lands: r0 leaves quiescent
    ExecutionEvent succeeded;
    succeeded.With(pd::SucceededEvent{"r0"});
    scheduler_->Advance(succeeded);
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), 6);
}

// The D role keeps a finished request's final state (slot 1, published at
// finish): a later prompt whose end is exactly that boundary claims it as
// slot 0 and tells the peer to omit the state transfer; its KV hit is trimmed
// independently. A prompt that ends elsewhere ignores the shorter checkpoint.
TEST_F(PdSparseDecodeAdmissionTestSuite, AnExactPromptEndStateHitSkipsTheStateTransfer) {
    // r0 = [1..8] + 42, finished after one decode: its frontier is 9 tokens,
    // so finish publishes the KV tail [42] and the state at token 9.
    Submit({MakeRequestSpec("r0", /*num_pages=*/4, /*start=*/1)});
    SendBootstrapped("r0");
    PlanOnce();
    SendRemotePrefillDone("r0", /*bootstrap_token=*/42);
    PlanOnce();  // first decode
    SendForwardDone("r0", {43});
    ExecutionEvent succeeded;
    succeeded.With(pd::SucceededEvent{"r0"});
    scheduler_->Advance(succeeded);
    PlanOnce();

    // r1's prompt is exactly r0's nine computed tokens: the KV hit stops at
    // the probe bound (8, the last token is always recomputed), the state at
    // 9 is the prompt end and is claimed into slot 0.
    RequestSpec r1 = MakeRequestSpec("r1", /*num_pages=*/4, /*start=*/1);
    r1.tokens.push_back(42);
    Submit({r1});
    SendBootstrapped("r1");
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* destination = FindRemoteAdmission(plan);
    ASSERT_NE(destination, nullptr);
    EXPECT_EQ(destination->extend_prefix_lens, (std::vector<std::int32_t>{8}));
    EXPECT_EQ(destination->input_lengths, (std::vector<std::int32_t>{1}));
    EXPECT_EQ(destination->state_prefix_cached, std::vector<bool>{true});
    const auto state = destination->BlockTables().at("state").at(0);
    ASSERT_EQ(state.size(), 2u);
    EXPECT_GT(state[0], 0) << "the cached prompt-end state is slot 0";
    EXPECT_GT(state[1], 0) << "a fresh live slot for the first decode";
    SendRemotePrefillDone("r1", /*bootstrap_token=*/43);
    const ExecutionPlan decode_plan = PlanOnce();
    const ForwardBatch* decode = FindForwardBatch(decode_plan.Operations());
    ASSERT_NE(decode, nullptr);
    EXPECT_EQ(decode->BlockTables().at("state").at(0), state) << "the first decode reads slot 0, writes slot 1";
    SendForwardDone("r1", {44});
    const ForwardBatch* later = FindForwardBatch(PlanOnce().Operations());
    ASSERT_NE(later, nullptr);
    SendForwardDone("r1", {45});  // that decode lands: r1 leaves quiescent
    ExecutionEvent r1_done;
    r1_done.With(pd::SucceededEvent{"r1"});
    scheduler_->Advance(r1_done);
    PlanOnce();

    // r2 shares r0's nine computed tokens but ends elsewhere: the KV hit is
    // the tail at 9 (an unaligned hit_tokens; the partial block is a fresh
    // page the peer fills whole, not a copy), while the state at 9 is not its
    // prompt end and claims nothing.
    RequestSpec r2 = MakeRequestSpec("r2", /*num_pages=*/4, /*start=*/1);
    r2.tokens.push_back(42);
    r2.tokens.push_back(78);
    Submit({r2});
    SendBootstrapped("r2");
    const ExecutionPlan plan2 = PlanOnce();
    const ForwardBatch* destination2 = FindRemoteAdmission(plan2);
    ASSERT_NE(destination2, nullptr);
    EXPECT_EQ(destination2->extend_prefix_lens, (std::vector<std::int32_t>{9}));
    EXPECT_EQ(destination2->input_lengths, (std::vector<std::int32_t>{1}));
    EXPECT_EQ(destination2->state_prefix_cached, std::vector<bool>{false});
    EXPECT_EQ(destination2->BlockTables().at("state").at(0).at(0), 0);
    EXPECT_TRUE(plan2.pages_to_copy.at("full").empty()) << "the hit's only tail block is the partial one";
    const auto full2 = destination2->BlockTables().at("full").at(0);
    ASSERT_EQ(full2.size(), 6u);  // five prompt pages and the decode reserve
    EXPECT_EQ(std::ranges::count(plan2.pages_to_zero.at("full"), full2.at(4)), 0)
        << "the block containing token 9 is a fresh page the peer fills whole";
    EXPECT_EQ(plan2.pages_to_zero.at("full"), (std::vector<std::int32_t>{full2.at(5)}))
        << "only the decode reserve page is zeroed";
}

TEST_F(PdSparseDecodeAdmissionTestSuite, ExactStateHitCanFinishWithoutADecodeForward) {
    // Seed a prompt-end checkpoint, then repeatedly finish on the bootstrap
    // token. No decode forward can initialize the new live state in this case.
    for (int attempt = 0; attempt < 3; ++attempt) {
        const std::string id = "one_token_" + std::to_string(attempt);
        RequestSpec spec = MakeRequestSpec(id, /*num_pages=*/4, /*start=*/1);
        spec.max_new_tokens = 1;
        Submit({spec});
        SendBootstrapped(id);
        const ExecutionPlan plan = PlanOnce();
        const ForwardBatch* destination = FindRemoteAdmission(plan);
        ASSERT_NE(destination, nullptr);
        ASSERT_EQ(destination->state_prefix_cached, std::vector<bool>{attempt > 0});
        const auto state = destination->BlockTables().at("state").at(0);
        ASSERT_EQ(state.size(), 2u);
        if (attempt > 0) {
            ASSERT_GT(state[0], 0);
            ASSERT_NE(state[0], state[1]);
            EXPECT_EQ(plan.pages_to_copy.at("state"),
                      (std::vector<std::pair<std::int32_t, std::int32_t>>{{state[0], state[1]}}));
            EXPECT_EQ(std::ranges::count(plan.pages_to_zero.at("state"), state[1]), 0);
        }
        SendRemotePrefillDone(id, /*bootstrap_token=*/42);
        ExecutionEvent succeeded;
        succeeded.With(pd::SucceededEvent{id});
        scheduler_->Advance(succeeded);
        const ExecutionPlan finish = PlanOnce();
        const ForwardBatch* forward = FindForwardBatch(finish.Operations());
        EXPECT_TRUE(forward == nullptr || forward->request_ids.empty());
        PlanOnce();
    }
}

// The in-forward checkpoint leaves the D role's publication as it was (a PD
// launcher may pass it to both roles): r0 still publishes its finish past the
// prompt end (the KV tail [42] and the state at 9), so r1, whose prompt is
// exactly those nine tokens, claims that state and the peer omits the state
// transfer.
TEST_F(PdSparseDecodeAdmissionTestSuite, TheDRoleStillPublishesItsFinishWithTheInForwardCheckpoint) {
    config_.state_checkpoint_in_forward = true;
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
    Submit({MakeRequestSpec("r0", /*num_pages=*/4, /*start=*/1)});
    SendBootstrapped("r0");
    PlanOnce();
    SendRemotePrefillDone("r0", /*bootstrap_token=*/42);
    PlanOnce();  // first decode
    SendForwardDone("r0", {43});
    ExecutionEvent succeeded;
    succeeded.With(pd::SucceededEvent{"r0"});
    scheduler_->Advance(succeeded);
    PlanOnce();
    EXPECT_EQ(scheduler_->TailEntries(), 1u);

    RequestSpec r1 = MakeRequestSpec("r1", /*num_pages=*/4, /*start=*/1);
    r1.tokens.push_back(42);
    Submit({r1});
    SendBootstrapped("r1");
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* destination = FindRemoteAdmission(plan);
    ASSERT_NE(destination, nullptr);
    EXPECT_EQ(destination->extend_prefix_lens, (std::vector<std::int32_t>{8}));
    EXPECT_EQ(destination->state_prefix_cached, std::vector<bool>{true});
}

// So is a finish at the prompt end, where the fused rule would drop a prompt
// end its pre-tail checkpoint covers: r0 finishes on its bootstrap token at
// its prompt end 8 and publishes the state there; r1 adds token 9, resumes at
// 8 and finishes on its bootstrap token too, at 9, inside the page the cached
// checkpoint 8 starts. It still publishes the tail [9] and the state at 9,
// so r2, whose prompt is r1's, claims that state and the peer omits the
// state transfer.
TEST_F(PdSparseDecodeAdmissionTestSuite, TheDRoleStillPublishesACoveredPromptEndWithTheInForwardCheckpoint) {
    config_.state_checkpoint_in_forward = true;
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
    const RequestSpec r0 = MakeRequestSpec("r0", /*num_pages=*/4, /*start=*/1);
    Submit({r0});
    SendBootstrapped("r0");
    PlanOnce();
    SendRemotePrefillDone("r0", /*bootstrap_token=*/42);
    SendFinish("r0");
    PlanOnce();
    EXPECT_EQ(scheduler_->TailEntries(), 0u) << "an aligned prompt end has no tail";

    RequestSpec r1 = r0;
    r1.request_id = "r1";
    r1.tokens.push_back(9);
    Submit({r1});
    SendBootstrapped("r1");
    const ExecutionPlan admission = PlanOnce();
    const ForwardBatch* landing = FindRemoteAdmission(admission);
    ASSERT_NE(landing, nullptr);
    EXPECT_EQ(landing->extend_prefix_lens, (std::vector<std::int32_t>{8}));
    SendRemotePrefillDone("r1", /*bootstrap_token=*/43);
    SendFinish("r1");
    PlanOnce();
    EXPECT_EQ(scheduler_->TailEntries(), 1u);

    RequestSpec r2 = r1;
    r2.request_id = "r2";
    Submit({r2});
    SendBootstrapped("r2");
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* destination = FindRemoteAdmission(plan);
    ASSERT_NE(destination, nullptr);
    EXPECT_EQ(destination->extend_prefix_lens, (std::vector<std::int32_t>{8}));
    EXPECT_EQ(destination->state_prefix_cached, std::vector<bool>{true});
}

TEST_F(PdSparseDecodeAdmissionTestSuite, ReusesHistoryPrefixAndClaimsAPageAlignedPromptEndState) {
    Submit({MakeRequestSpec("r0", /*num_pages=*/4, /*start=*/1)});
    SendBootstrapped("r0");
    PlanOnce();
    SendRemotePrefillDone("r0", /*bootstrap_token=*/42);
    // The request leaves before any decode runs: its frontier is the landed
    // prompt, eight tokens, and the landed state is the state at that
    // boundary.
    ExecutionEvent succeeded;
    succeeded.With(pd::SucceededEvent{"r0"});
    scheduler_->Advance(succeeded);
    PlanOnce();

    // r1 repeats r0's prompt: the history pages are reused up to the probe
    // bound (the last token is recomputed), and r0's final state -- published
    // at its 8-token frontier, a page boundary -- is exactly r1's prompt end,
    // so it is claimed as slot 0 and the peer omits the state transfer.
    Submit({MakeRequestSpec("r1", /*num_pages=*/4, /*start=*/1)});
    SendBootstrapped("r1");
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* destination = FindRemoteAdmission(plan);
    ASSERT_NE(destination, nullptr);
    EXPECT_EQ(destination->extend_prefix_lens, (std::vector<std::int32_t>{6}));
    EXPECT_EQ(destination->input_lengths, (std::vector<std::int32_t>{2}));
    EXPECT_EQ(destination->state_prefix_cached, std::vector<bool>{true});

    const auto full = destination->BlockTables().at("full").at(0);
    ASSERT_EQ(full.size(), 5u);
    EXPECT_TRUE(std::ranges::all_of(full, [](std::int32_t page_id) { return page_id > 0; }));

    const auto state = destination->BlockTables().at("state").at(0);
    ASSERT_EQ(state.size(), 2u);
    EXPECT_GT(state[0], 0) << "the page-aligned prompt-end checkpoint";
    EXPECT_GT(state[1], 0);
    EXPECT_NE(state[0], state[1]);
}

TEST_F(PdSlidingSparseDecodeAdmissionTestSuite, KeepsCachedPrefixIslandWhileMaterializingRemoteTail) {
    // Seed a resumable W=4 lookback at raw-token boundary 8. At q=2 the
    // cached island occupies slots [2, 4); earlier slots are null holes.
    Submit({MakeRequestSpec("seed", /*num_pages=*/2, /*start=*/1)});
    SendBootstrapped("seed");
    const ExecutionPlan seed_admission = PlanOnce();
    const ForwardBatch* seed_destination = FindRemoteAdmission(seed_admission);
    ASSERT_NE(seed_destination, nullptr);
    const auto seed_row = seed_destination->BlockTables().at("sliding").at(0);
    ASSERT_EQ(seed_row.size(), 5u);
    EXPECT_EQ(seed_row[0], 0);
    EXPECT_EQ(seed_row[1], 0);
    EXPECT_GT(seed_row[2], 0);
    EXPECT_GT(seed_row[3], 0);
    EXPECT_GT(seed_row[4], 0);

    SendRemotePrefillDone("seed", /*bootstrap_token=*/42);
    const ExecutionPlan seed_decode = PlanOnce();
    ASSERT_NE(FindForwardBatch(seed_decode.Operations()), nullptr);
    SendForwardDone("seed", {43});  // the decode lands: the seed leaves quiescent
    ExecutionEvent seed_succeeded;
    seed_succeeded.With(pd::SucceededEvent{"seed"});
    scheduler_->Advance(std::move(seed_succeeded));

    // The longer request hits through token 8. Its retained remote tail begins
    // at floor((16 - W + 1) / q)=6, leaving [4, 6) sparse while preserving the
    // cached island and materializing the phase page for decode reserve.
    Submit({MakeRequestSpec("long", /*num_pages=*/4, /*start=*/1)});
    SendBootstrapped("long");
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* destination = FindRemoteAdmission(plan);
    ASSERT_NE(destination, nullptr);
    EXPECT_EQ(destination->extend_prefix_lens, (std::vector<std::int32_t>{8}));
    EXPECT_EQ(destination->input_lengths, (std::vector<std::int32_t>{8}));

    const auto row = destination->BlockTables().at("sliding").at(0);
    ASSERT_EQ(row.size(), 9u);
    EXPECT_EQ(row[0], 0);
    EXPECT_EQ(row[1], 0);
    EXPECT_EQ(row[2], seed_row[2]);
    EXPECT_EQ(row[3], seed_row[3]);
    EXPECT_EQ(row[4], 0);
    EXPECT_EQ(row[5], 0);
    EXPECT_GT(row[6], 0);
    EXPECT_GT(row[7], 0);
    EXPECT_GT(row[8], 0);
    EXPECT_EQ(plan.pages_to_zero.at("sliding"), (std::vector<std::int32_t>{row[6], row[7], row[8]}));
}

// A sliding group whose blocks are whole pages: the hit's tail copy can hold
// the prompt's last block entirely.
class PdSlidingPageBlockDecodeAdmissionTestSuite : public PdSlidingSparseDecodeAdmissionTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = PdSlidingSparseDecodeAdmissionTestSuite::MakeConfig();
        cfg.cache_groups.front().block_granularity = cfg.prefix_granularity;
        return cfg;
    }
};

// The seed leaves at frontier 5: tail [4, 5) in block 1. A 6-token prompt
// sharing it hits 5; on the D role the partial block is a fresh page the
// peer fills whole, and that page is already the prompt's last block, with
// the one-token decode reserve fitting in its spare row. The remote
// landing's sparse suffix beyond it is therefore empty, not an error.
TEST_F(PdSlidingPageBlockDecodeAdmissionTestSuite, ATailHitInsideThePromptsLastBlockLandsNoSuffix) {
    Submit({RequestSpec{.request_id = "seed", .tokens = {1, 2, 3, 4}}});
    SendBootstrapped("seed");
    ASSERT_NE(FindRemoteAdmission(PlanOnce()), nullptr);
    SendRemotePrefillDone("seed", /*bootstrap_token=*/42);
    ASSERT_NE(FindForwardBatch(PlanOnce().Operations()), nullptr);
    SendForwardDone("seed", {43});
    SendFinish("seed");  // quiescent: frontier 5, tail [4, 5) published
    EXPECT_EQ(scheduler_->TailEntries(), 1u);

    Submit({RequestSpec{.request_id = "hit", .tokens = {1, 2, 3, 4, 42, 99}}});
    SendBootstrapped("hit");
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* destination = FindRemoteAdmission(plan);
    ASSERT_NE(destination, nullptr);
    EXPECT_EQ(destination->extend_prefix_lens, (std::vector<std::int32_t>{5}));
    EXPECT_EQ(destination->input_lengths, (std::vector<std::int32_t>{1}));
    const auto row = destination->BlockTables().at("sliding").at(0);
    ASSERT_EQ(row.size(), 2u) << "blocks [0, 4) and [4, 8): nothing lands beyond the tail's block";
    EXPECT_GT(row[0], 0) << "the window [3, 6) keeps block 0";
    EXPECT_GT(row[1], 0);
    EXPECT_EQ(plan.pages_to_zero.at("sliding"), (std::vector<std::int32_t>{row[1]}))
        << "the tail's block is the fresh page the peer fills whole";
    EXPECT_TRUE(plan.pages_to_copy.at("sliding").empty());
}

TEST_F(PdSparseDecodeNoPrefixCacheTestSuite, DecodeStepsWriteTheLandedStateInPlace) {
    Submit({MakeRequestSpec("r0", /*num_pages=*/4, /*start=*/1)});
    SendBootstrapped("r0");
    PlanOnce();
    SendRemotePrefillDone("r0", /*bootstrap_token=*/42);

    std::vector<std::int32_t> landed;
    for (const std::int32_t token : {43, 44, 45}) {
        const ExecutionPlan decode_plan = PlanOnce();
        const ForwardBatch* decode = FindForwardBatch(decode_plan.Operations());
        ASSERT_NE(decode, nullptr);
        ASSERT_EQ(decode->request_ids, (std::vector<std::string>{"r0"}));
        const std::vector<std::int32_t> state = decode->BlockTables().at("state").at(0);
        ASSERT_EQ(state.size(), 2u);
        EXPECT_EQ(state[0], 0);
        EXPECT_GT(state[1], 0);
        if (landed.empty()) {
            landed = state;
        }
        EXPECT_EQ(state, landed) << "no decode step moves the state: slot 1 is written in place";
        SendForwardDone("r0", {token});
    }
}

// P role, two concurrent requests with identical prompts, submitted and
// admitted in the same first plan: neither can read the other's cache, so
// both compute duplicate pages. P-only publication keeps each request on its
// own private block instead of re-pointing it to the other's canonical one,
// so each hand-off row stays the row its own chunk exported. The tight pool
// fits only "a" and "b"; a third request "c" cannot be admitted while their
// PD transfers hold the pages.
class ConcurrentDuplicatePrefillTestSuite : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.prefix_granularity = 2;
        cfg.role = Role::kP;
        cfg.max_scheduled_tokens = 16;
        cfg.max_batch_size = 4;
        cfg.max_resident_requests = cfg.max_batch_size;
        // Null parent plus four usable: exactly "a"'s two pages and "b"'s
        // two pages, none spare for "c".
        cfg.device_allocator.total_pages = 5;
        cfg.host_allocator.total_pages = 5;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.enable_l3_storage = false;

        CacheGroupConfig full;
        full.group_id = "full_attention";
        full.block_granularity = cfg.prefix_granularity;
        full.total_pages = cfg.device_allocator.total_pages;
        full.attn_kind = AttnKind::kFull;
        full.transfer_policy = CacheTransferPolicy::FullSuffix;
        cfg.cache_groups = {full};
        SetTestSnapshotPool(cfg);
        return cfg;
    }

    void SendBootstrapped(const std::string& request_id) {
        ExecutionEvent event;
        event.With(pd::BootstrappedEvent{request_id});
        scheduler_->Advance(std::move(event));
    }

    void SendPdSucceeded(const std::string& request_id) {
        ExecutionEvent event;
        event.With(pd::SucceededEvent{request_id});
        scheduler_->Advance(std::move(event));
    }

    void SendPdFailed(const std::string& request_id) {
        ExecutionEvent event;
        event.With(pd::FailedEvent{request_id});
        scheduler_->Advance(std::move(event));
    }

    // Submits "a" and "b" with identical prompts (one prompt page and one
    // growth-reserve page each) in one round, so neither's admission can see
    // the other's (not yet published) cache, computes them together, and
    // returns each request's exported page row from that very compute chunk.
    std::map<std::string, std::vector<std::int32_t>> AdmitDuplicatesToCompute() {
        RequestSpec a = MakeRequestSpec("a", /*num_pages=*/1);
        RequestSpec b = a;
        b.request_id = "b";
        Submit({a, b});
        SendBootstrapped("a");
        SendBootstrapped("b");

        const ExecutionPlan compute = PlanOnce();
        const ForwardBatch* batch = FindForwardBatch(compute.Operations());
        EXPECT_NE(batch, nullptr);
        if (batch == nullptr) {
            return {};
        }
        const std::int32_t ia = FindRequestIndex(batch, "a");
        const std::int32_t ib = FindRequestIndex(batch, "b");
        EXPECT_GE(ia, 0);
        EXPECT_GE(ib, 0);
        EXPECT_EQ(batch->extend_prefix_lens.at(static_cast<std::size_t>(ia)), 0)
            << "a computes its prompt: nothing published it yet";
        EXPECT_EQ(batch->extend_prefix_lens.at(static_cast<std::size_t>(ib)), 0)
            << "b computes a duplicate of a's pages instead of hitting them";
        return {{"a", batch->BlockTables().at("full_attention").at(static_cast<std::size_t>(ia))},
                {"b", batch->BlockTables().at("full_attention").at(static_cast<std::size_t>(ib))}};
    }

    // Drives "a" and "b" from AdmitDuplicatesToCompute through their prefill
    // results to the hand-off plan (plan.remote_decode) and acks the stores
    // that hand-off's publication issued, so the pool census afterwards counts
    // only blocks a request or the cache holds. The hand-off rows must be the
    // ones each request's own prefill exported.
    std::map<std::string, std::vector<std::int32_t>> AdmitDuplicatesToHandoff() {
        const auto exported = AdmitDuplicatesToCompute();
        SendForwardDone("a", {1001});
        SendForwardDone("b", {1001});
        const ExecutionPlan handoff = PlanOnce();
        AckWriteBacks(handoff);
        EXPECT_TRUE(handoff.remote_decode.has_value());
        const ForwardBatch& decode = *handoff.remote_decode;
        const std::int32_t ia = FindRequestIndex(&decode, "a");
        const std::int32_t ib = FindRequestIndex(&decode, "b");
        EXPECT_GE(ia, 0);
        EXPECT_GE(ib, 0);
        EXPECT_EQ(decode.BlockTables().at("full_attention").at(static_cast<std::size_t>(ia)), exported.at("a"))
            << "a's hand-off row must be the row its own prefill forward exported";
        EXPECT_EQ(decode.BlockTables().at("full_attention").at(static_cast<std::size_t>(ib)), exported.at("b"))
            << "b's hand-off row must be the row its own prefill forward exported";
        return exported;
    }

    // Submits "c", a distinct one-page prompt. Call once per test; poll its
    // admission afterward with PlanC().
    void SubmitC() {
        Submit({MakeRequestSpec("c", /*num_pages=*/1, /*start=*/901)});
        SendBootstrapped("c");
    }

    // Runs one plan round and returns "c"'s block-table row when it is admitted
    // in that round; an empty row means it waited.
    std::vector<std::int32_t> PlanC() {
        const ExecutionPlan plan = PlanOnce();
        const ForwardBatch* batch = FindForwardBatch(plan.Operations());
        const std::int32_t ic = FindRequestIndex(batch, "c");
        if (ic < 0) {
            return {};
        }
        return batch->BlockTables().at("full_attention").at(static_cast<std::size_t>(ic));
    }
};

// A loose pool: two pages spare, enough for "c" (one data page plus its own
// one-token growth reserve) once a and b release theirs.
class LooseConcurrentDuplicatePrefillTestSuite : public ConcurrentDuplicatePrefillTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = ConcurrentDuplicatePrefillTestSuite::MakeConfig();
        cfg.device_allocator.total_pages = 7;
        cfg.host_allocator.total_pages = 7;
        cfg.cache_groups.front().total_pages = cfg.device_allocator.total_pages;
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

// Guards P-only publication keeping a request's blocks instead of re-pointing
// the table to a canonical entry: a re-pointed row would share page ids with
// the other request's row, and a's or b's hand-off row would stop matching the
// row its own prefill forward exported.
TEST_F(ConcurrentDuplicatePrefillTestSuite, HandOffRowsMatchTheirOwnExportAndStayDisjointInATightPool) {
    const auto exported = AdmitDuplicatesToHandoff();
    std::set<std::int32_t> seen;
    EXPECT_EQ(CollectDisjointRealPages({exported.at("a")}, seen, "a"), 2u);
    EXPECT_EQ(CollectDisjointRealPages({exported.at("b")}, seen, "b"), 2u);
    SubmitC();
    EXPECT_TRUE(PlanC().empty()) << "the tight pool has no page left for c while a and b hold theirs";
}

TEST_F(LooseConcurrentDuplicatePrefillTestSuite, HandOffRowsMatchTheirOwnExportAndCStillFitsInALoosePool) {
    const auto exported = AdmitDuplicatesToHandoff();
    std::set<std::int32_t> seen;
    EXPECT_EQ(CollectDisjointRealPages({exported.at("a")}, seen, "a"), 2u);
    EXPECT_EQ(CollectDisjointRealPages({exported.at("b")}, seen, "b"), 2u);
    SubmitC();
    const std::vector<std::int32_t> c_row = PlanC();
    ASSERT_FALSE(c_row.empty()) << "the loose pool has a spare page for c";
    EXPECT_EQ(CollectDisjointRealPages({c_row}, seen, "c"), 2u) << "c lands beside the duplicates, not on them";
}

// Each terminal path for "a" and "b" from the hand-off in
// ConcurrentDuplicatePrefillTestSuite's tight pool: between the request's end
// (abort or failure) and the transport's stop/success report, the request is
// parked (fsm::PdTransferring) with its pages, so c still cannot be admitted;
// once the transport event lands, the pages return.
class PdTransferParkingTestSuite : public ConcurrentDuplicatePrefillTestSuite {};

// The PD ACK needs no parking: it is the transport's own report that the pages
// are done.
TEST_F(PdTransferParkingTestSuite, SucceededEventFreesBothOnceTheirTransfersSucceed) {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();
    AdmitDuplicatesToHandoff();
    SendPdSucceeded("a");
    SendPdSucceeded("b");
    EXPECT_EQ(scheduler_->PdTransferSize(), 0u);
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0) << "both requests left with their pages";
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start)
        << "the one page publication cached is evictable; nothing is held";
    SubmitC();
    ASSERT_FALSE(PlanC().empty());
}

// A failed transfer parks both requests with their pages until the transport
// reports that every reader and writer on every rank stopped.
TEST_F(PdTransferParkingTestSuite, FailedEventsParkBothUntilTheTransportReportsStopped) {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();
    AdmitDuplicatesToHandoff();
    SendPdFailed("a");
    SendPdFailed("b");
    EXPECT_EQ(scheduler_->PdTransferSize(), 2u) << "both failed, their transfers still stopping";
    EXPECT_TRUE(scheduler_->PdTransferPinned("a"));
    EXPECT_TRUE(scheduler_->PdTransferPinned("b"));
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 4) << "a failed transfer keeps every page it may still touch";
    SubmitC();
    EXPECT_TRUE(PlanC().empty()) << "c still cannot be admitted while the parked transfers hold the pages";

    SendTransferStopped("a");
    SendTransferStopped("b");
    EXPECT_EQ(scheduler_->PdTransferSize(), 0u);
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start) << "the pool is fully available again";
    ASSERT_FALSE(PlanC().empty());
}

// An abort parks both the same way: an aborted request keeps every page its
// transfer may still touch until the transport reports the transfer stopped.
TEST_F(PdTransferParkingTestSuite, AbortsParkBothUntilTheTransportReportsStopped) {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();
    AdmitDuplicatesToHandoff();
    SendAbortEvent("a");
    SendAbortEvent("b");
    EXPECT_EQ(scheduler_->PdTransferSize(), 2u) << "both aborted, their transfers still stopping";
    EXPECT_TRUE(scheduler_->PdTransferPinned("a"));
    EXPECT_TRUE(scheduler_->PdTransferPinned("b"));
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 4) << "an aborted transfer keeps every page it may still touch";
    SubmitC();
    EXPECT_TRUE(PlanC().empty());

    SendTransferStopped("a");
    SendTransferStopped("b");
    EXPECT_EQ(scheduler_->PdTransferSize(), 0u);
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start) << "the pool is fully available again";
    ASSERT_FALSE(PlanC().empty());

    // Once c ends too, nothing holds Device pages and the pool is free again.
    SendAbortEvent("c");
    SendTransferStopped("c");
    EXPECT_TRUE(scheduler_->PdTransferPinned("c")) << "c's dispatched forward has not landed";
    SendForwardDone("c");
    PlanOnce();
    EXPECT_EQ(scheduler_->PdTransferSize(), 0u);
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start);
}

// A success that reaches a parked request first releases it as well: the
// transport completed before the abort's stop report.
TEST_F(PdTransferParkingTestSuite, SucceededEventReleasesAParkedRequest) {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();
    AdmitDuplicatesToHandoff();
    SendAbortEvent("a");
    SendAbortEvent("b");
    EXPECT_EQ(scheduler_->PdTransferSize(), 2u);
    SubmitC();
    EXPECT_TRUE(PlanC().empty());

    // The transfer completed before the abort's stop report reached the peer.
    SendPdSucceeded("a");
    SendPdSucceeded("b");
    EXPECT_EQ(scheduler_->PdTransferSize(), 0u);
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start);
    ASSERT_FALSE(PlanC().empty());
}

TEST_F(PdTransferParkingTestSuite, TransportStopsAndForwardResultsAreTrackedPerRequest) {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();
    ASSERT_EQ(AdmitDuplicatesToCompute().size(), 2u);
    const std::int32_t active = scheduler_->ActiveLcmBlocks();
    ASSERT_GT(active, 0);
    SendAbortEvent("a");
    SendAbortEvent("b");

    // Only a's transfer stopped; only b's local forward completed.
    SendTransferStopped("a");
    SendForwardDone("b");
    EXPECT_TRUE(scheduler_->PdTransferPinned("a"));
    EXPECT_TRUE(scheduler_->PdTransferPinned("b"));
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), active);
    const ExecutionPlan waiting = PlanOnce();
    EXPECT_EQ(FindRequestIndex(FindForwardBatch(waiting.Operations()), "a"), -1);
    EXPECT_EQ(FindRequestIndex(FindForwardBatch(waiting.Operations()), "b"), -1);

    // Repeated terminal input preserves a's stop while b still awaits its own.
    SendPdFailed("a");
    SendAbortEvent("a");
    SendForwardDone("a");
    EXPECT_FALSE(scheduler_->PdTransferPinned("a"));
    EXPECT_TRUE(scheduler_->PdTransferPinned("b"));
    EXPECT_GT(scheduler_->ActiveLcmBlocks(), 0);
    EXPECT_LT(scheduler_->ActiveLcmBlocks(), active);
    const ExecutionPlan after_a = PlanOnce();
    EXPECT_EQ(FindRequestIndex(FindForwardBatch(after_a.Operations()), "a"), -1);
    EXPECT_EQ(FindRequestIndex(FindForwardBatch(after_a.Operations()), "b"), -1);

    SendTransferStopped("b");
    EXPECT_FALSE(scheduler_->PdTransferPinned("b"));
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start);
}

// Robustness on a request parked in fsm::PdTransferring (P role, aborted while
// its own local forward was still out, before that forward's result landed):
// every later event that could end, advance or schedule it is ignored until
// the transport reports the transfer stopped.
class PdTransferParkedRobustnessTestSuite : public ConcurrentDuplicatePrefillTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = ConcurrentDuplicatePrefillTestSuite::MakeConfig();
        cfg.device_allocator.total_pages = 9;  // null parent plus eight usable
        cfg.host_allocator.total_pages = 9;
        cfg.cache_groups.front().total_pages = cfg.device_allocator.total_pages;
        cfg.max_scheduled_tokens = 2;  // a four-token prompt takes two chunks
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_F(PdTransferParkedRobustnessTestSuite, TransportRetirementStillWaitsForTheLocalForward) {
    for (const bool success : {false, true}) {
        const std::string id = success ? "success" : "stopped";
        Submit({MakeRequestSpec(id, /*num_pages=*/2)});
        SendBootstrapped(id);
        ASSERT_NE(FindForwardBatch(PlanOnce().Operations()), nullptr);
        const std::int32_t active = scheduler_->ActiveLcmBlocks();
        ASSERT_GT(active, 0);
        SendAbortEvent(id);
        if (success) {
            SendPdSucceeded(id);
        } else {
            SendTransferStopped(id);
        }
        EXPECT_TRUE(scheduler_->PdTransferPinned(id));
        EXPECT_EQ(scheduler_->ActiveLcmBlocks(), active);
        // Repeated terminal input must not lose an already observed stop.
        SendAbortEvent(id);
        SendPdFailed(id);
        EXPECT_EQ(FindRequestIndex(FindForwardBatch(PlanOnce().Operations()), id), -1);
        EXPECT_EQ(scheduler_->ActiveLcmBlocks(), active);
        SendForwardDone(id);
        EXPECT_FALSE(scheduler_->PdTransferPinned(id));
        EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);
        PlanOnce();
    }
}

TEST_F(PdTransferParkedRobustnessTestSuite, LaterEventsNeitherEndNorScheduleAParkedRequest) {
    Submit({MakeRequestSpec("f1", /*num_pages=*/2)});
    SendBootstrapped("f1");
    ASSERT_NE(FindForwardBatch(PlanOnce().Operations()), nullptr) << "f1's first chunk is now out";

    // A request that is not parked ignores the transport's stop report: its
    // own forward still lands and it is scheduled again.
    SendTransferStopped("f1");
    EXPECT_EQ(scheduler_->PdTransferSize(), 1u);
    EXPECT_TRUE(scheduler_->PdTransferPinned("f1"));
    SendForwardDone("f1");
    const ExecutionPlan next = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(next.Operations());
    ASSERT_NE(batch, nullptr);
    EXPECT_EQ(FindRequestIndex(batch, "f1"), 0) << "the second chunk runs after the stop report was ignored";

    SendAbortEvent("f1");  // ends while its own second chunk is still out
    ASSERT_EQ(scheduler_->PdTransferSize(), 1u);

    // A second Abort and a FailedEvent keep it parked.
    SendAbortEvent("f1");
    EXPECT_EQ(scheduler_->PdTransferSize(), 1u);
    SendPdFailed("f1");
    EXPECT_EQ(scheduler_->PdTransferSize(), 1u);
    EXPECT_TRUE(scheduler_->PdTransferPinned("f1"));

    // The forward that was out when f1 ended lands: nothing reads it, and
    // nothing schedules f1 from it.
    SendForwardDone("f1", {77});
    EXPECT_EQ(scheduler_->PdTransferSize(), 1u);
    EXPECT_EQ(FindRequestIndex(FindForwardBatch(PlanOnce().Operations()), "f1"), -1);

    // forward::Finish on a parked request is ignored.
    SendFinish("f1");
    EXPECT_EQ(scheduler_->PdTransferSize(), 1u);

    // TransferStoppedEvent for a request this role never parked (not even
    // submitted) changes nothing.
    SendTransferStopped("never-submitted");
    EXPECT_EQ(scheduler_->PdTransferSize(), 1u);

    SendTransferStopped("f1");
    EXPECT_EQ(scheduler_->PdTransferSize(), 0u);
    // TransferStoppedEvent for a request that is no longer parked (already
    // released) changes nothing.
    SendTransferStopped("f1");
    EXPECT_EQ(scheduler_->PdTransferSize(), 0u);
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);
}

// The D role while the peer's prefill is still writing the destination pages:
// the request is RemotePrefilling, so an end parks it with its whole bundle
// instead of freeing pages the peer may still write.
class PdTransferParkingDecodeTestSuite : public DisaggDecodeAdmissionTestSuite {
protected:
    void SendPdFailed(const std::string& request_id) {
        ExecutionEvent event;
        event.With(pd::FailedEvent{request_id});
        scheduler_->Advance(std::move(event));
    }

    // Submits "d0" and plans its remote admission: three of the three usable
    // pages (two prompt pages and the decode reserve), RemotePrefilling.
    void AdmitRemote() {
        Submit({MakeRequestSpec("d0", /*num_pages=*/2)});
        SendBootstrapped("d0");
        const ExecutionPlan plan = PlanOnce();
        ASSERT_NE(FindRemoteAdmission(plan), nullptr);
        ASSERT_TRUE(scheduler_->PdTransferPinned("d0"));
        ASSERT_EQ(FindRemoteAdmission(plan)->BlockTables().at("full").at(0).size(), 3u);
    }

    // Runs one plan round and reports whether "d0" rides either stream.
    bool PlanSchedulesD0() {
        const ExecutionPlan plan = PlanOnce();
        return FindRequestIndex(FindForwardBatch(plan.Operations()), "d0") >= 0 ||
               FindRequestIndex(FindRemoteAdmission(plan), "d0") >= 0;
    }
};

TEST_F(PdTransferParkingDecodeTestSuite, AbortWhileRemotePrefillingParksUntilTheTransportStops) {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();
    AdmitRemote();
    SendAbortEvent("d0");
    EXPECT_EQ(scheduler_->PdTransferSize(), 1u) << "the aborted request waits for its transfer to stop";
    EXPECT_TRUE(scheduler_->PdTransferPinned("d0"));
    EXPECT_FALSE(scheduler_->CanClearCache()) << "its pages are not flushable while the peer may write them";
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 3);
    EXPECT_FALSE(PlanSchedulesD0()) << "a parked request is never scheduled";

    SendTransferStopped("d0");
    EXPECT_EQ(scheduler_->PdTransferSize(), 0u);
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start) << "the pages return with the transport's report";
    EXPECT_TRUE(scheduler_->CanClearCache());
    EXPECT_FALSE(PlanSchedulesD0()) << "the released request is gone, not rescheduled";
}

TEST_F(PdTransferParkingDecodeTestSuite, RemotePrefillDoneReleasesTheParkedRequest) {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();
    AdmitRemote();
    SendAbortEvent("d0");
    ASSERT_EQ(scheduler_->PdTransferSize(), 1u);

    // The peer's prefill completed before the abort's stop report: the
    // landing releases the parked request itself.
    SendRemotePrefillDone("d0", /*bootstrap_token=*/42);
    EXPECT_EQ(scheduler_->PdTransferSize(), 0u);
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start);
    EXPECT_FALSE(PlanSchedulesD0());
}

TEST_F(PdTransferParkingDecodeTestSuite, FailedEventWhileRemotePrefillingParksUntilTheTransportStops) {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();
    AdmitRemote();
    SendPdFailed("d0");
    EXPECT_EQ(scheduler_->PdTransferSize(), 1u) << "a failed transfer keeps the request's pages";
    EXPECT_TRUE(scheduler_->PdTransferPinned("d0"));
    EXPECT_FALSE(scheduler_->CanClearCache());
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 3);
    // A second failure and an abort keep it parked too.
    SendPdFailed("d0");
    EXPECT_EQ(scheduler_->PdTransferSize(), 1u);
    SendAbortEvent("d0");
    EXPECT_EQ(scheduler_->PdTransferSize(), 1u);
    EXPECT_FALSE(PlanSchedulesD0());

    SendTransferStopped("d0");
    EXPECT_EQ(scheduler_->PdTransferSize(), 0u);
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start);
    EXPECT_FALSE(PlanSchedulesD0());
}

// A fused cancellation has no PD transfer to retire, but its queued forward
// still owns the request's pages until its result lands.
TEST_F(SchedulerTestSuite, FusedRoleAbortWaitsForForwardCompletion) {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();
    Submit({MakeRequestSpec("f1", /*num_pages=*/2)});
    PlanOnce();
    EXPECT_GT(scheduler_->ActiveLcmBlocks(), 0);
    SendAbortEvent("f1");
    EXPECT_FALSE(scheduler_->PdTransferPinned("f1"));
    EXPECT_EQ(scheduler_->PdTransferSize(), 0u);
    EXPECT_GT(scheduler_->ActiveLcmBlocks(), 0);
    SendForwardDone("f1");
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start);
}

}  // namespace tokenspeed::test
