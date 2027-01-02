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

// End-to-end lifecycle tests for the two-level KV-cache FSM path.
// Config: two cache groups (full + sliding-window), no L2/L3.

#include <algorithm>
#include <array>
#include <optional>
#include <set>

#include "integration_test_helper.h"

namespace tokenspeed::test {

class KvCacheLifecycleTestSuite : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.prefix_granularity = 2;
        cfg.device_allocator.total_pages = 32;
        cfg.host_allocator.total_pages = 32;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.max_scheduled_tokens = 64;
        cfg.max_batch_size = 8;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.enable_l3_storage = false;
        cfg.disable_l2_cache = true;
        cfg.disable_prefix_cache = true;

        CacheGroupConfig full_grp;
        full_grp.group_id = "full";
        full_grp.block_granularity = cfg.prefix_granularity;
        full_grp.total_pages = cfg.device_allocator.total_pages;
        full_grp.cache_blocks_per_lcm_block = 2;
        full_grp.attn_kind = AttnKind::kFull;

        CacheGroupConfig swa_grp;
        swa_grp.group_id = "swa";
        swa_grp.block_granularity = cfg.prefix_granularity;
        swa_grp.total_pages = cfg.device_allocator.total_pages;
        swa_grp.attn_kind = AttnKind::kSlidingWindow;
        swa_grp.sliding_window_tokens = 4;

        cfg.cache_groups = {full_grp, swa_grp};
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<KvCacheLifecycleTestSuite>,
                 "KvCacheLifecycleTestSuite.ConstructAndSubmitWaiting") {
    Submit(MakeRequestSpec("r1", /*num_pages=*/2));
    CHECK(scheduler_->WaitingSize() == 1u);
    CHECK(scheduler_->DecodingSize() == 0u);
}

TEST_CASE_METHOD(scheduler_test::Prepared<KvCacheLifecycleTestSuite>,
                 "KvCacheLifecycleTestSuite.SingleRequestPrefillDecodeFinish") {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();

    Submit(MakeRequestSpec("r1", /*num_pages=*/2));
    ExecutionPlan prefill_plan = PlanOnce();
    CHECK(scheduler_->WaitingSize() == 0u);
    const ForwardBatch* prefill = FindForwardBatch(prefill_plan);
    REQUIRE(prefill != nullptr);
    REQUIRE(prefill->BlockTables().count("full") == 1u);
    REQUIRE(prefill->BlockTables().count("swa") == 1u);
    CHECK(prefill->BlockTables().at("full").size() == 1u);
    CHECK(prefill->BlockTables().at("swa").size() == 1u);
    const auto full_prefill_row = prefill->BlockTables().at("full").at(0);
    REQUIRE(full_prefill_row.size() >= 2u);
    {
        INFO("two child slots in one LCM block need distinct kernel page ids");
        CHECK(full_prefill_row[0] != full_prefill_row[1]);
    }
    REQUIRE(prefill_plan.pages_to_zero.count("full") == 1u);
    REQUIRE(prefill_plan.pages_to_zero.count("swa") == 1u);
    CHECK(prefill_plan.pages_to_zero.at("full") == full_prefill_row);
    CHECK(prefill_plan.pages_to_zero.at("swa") == prefill->BlockTables().at("swa").at(0));

    SendForwardDone("r1", {42});
    CHECK(scheduler_->PrefillSize() == 1u);

    // Swa null hole first appears at decode step 1 (window=4 tokens = 2 pages).
    // last_plan must outlive the loop: the ForwardBatch is owned by its plan.
    std::optional<ExecutionPlan> last_plan;
    int tok = 43;
    for (int step = 0; step < 4; ++step) {
        last_plan = PlanOnce();
        REQUIRE(FindForwardBatch(*last_plan) != nullptr);
        CHECK(scheduler_->DecodingSize() == 1u);
        SendForwardDone("r1", {tok++});
    }
    const ForwardBatch* last_decode = FindForwardBatch(*last_plan);
    REQUIRE(last_decode != nullptr);

    const auto full_row = last_decode->BlockTables().at("full").at(0);
    for (std::int32_t id : full_row) {
        {
            INFO("full row should keep history with no null/padding hole");
            CHECK(id > 0);
        }
    }
    const auto swa_row = last_decode->BlockTables().at("swa").at(0);
    {
        INFO("swa row should contain a null hole after the sliding window slides");
        CHECK(std::find(swa_row.begin(), swa_row.end(), 0) != swa_row.end());
    }

    SendFinish("r1");
    PlanOnce();
    CHECK(scheduler_->DecodingSize() == 0u);
    CHECK(scheduler_->AvailableLcmBlocks() == free_at_start);
}

// AvailableLcmBlocks() reports the shared BlockPool.
TEST_CASE_METHOD(scheduler_test::Prepared<KvCacheLifecycleTestSuite>,
                 "KvCacheLifecycleTestSuite.AvailableLcmBlocksReportsSharedPool") {
    const std::int32_t idle = scheduler_->AvailableLcmBlocks();
    // 32 total pages, block 0 is the never-allocated null placeholder.
    CHECK(idle == 31);

    Submit(MakeRequestSpec("r1", /*num_pages=*/2));
    PlanOnce();
    {
        INFO("prefill draws from the shared pool and the bound accessor must see it");
        CHECK(scheduler_->AvailableLcmBlocks() < idle);
    }

    SendForwardDone("r1", {42});
    SendFinish("r1");
    PlanOnce();
    CHECK(scheduler_->AvailableLcmBlocks() == idle);
}

// The per-step gauge splits the pool into empty, active and cache-only
// parents without asking who holds each child. Only prefix caching keeps a
// finished request's pages as cache-only parents, and the suite disables it.
TEST_CASE_METHOD(scheduler_test::Prepared<KvCacheLifecycleTestSuite>,
                 "KvCacheLifecycleTestSuite.EmptyAndActiveLcmBlocksPartitionThePool") {
    config_.disable_prefix_cache = false;
    scheduler_ = std::make_unique<Scheduler>(config_);

    const std::int32_t total = scheduler_->EmptyLcmBlocks();
    CHECK(total == scheduler_->AvailableLcmBlocks());
    CHECK(scheduler_->ActiveLcmBlocks() == 0);

    Submit(MakeRequestSpec("r1", /*num_pages=*/2));
    PlanOnce();
    CHECK(scheduler_->ActiveLcmBlocks() > 0);
    {
        INFO("a live request's pages are active, not cache-only");
        CHECK(scheduler_->EmptyLcmBlocks() + scheduler_->ActiveLcmBlocks() == total);
    }

    SendForwardDone("r1", {42});
    SendFinish("r1");
    PlanOnce();
    CHECK(scheduler_->ActiveLcmBlocks() == 0);
    {
        INFO("the finished request's pages are evictable");
        CHECK(scheduler_->AvailableLcmBlocks() == total);
    }
    {
        INFO("but they stay resident as cache-only parents");
        CHECK(scheduler_->EmptyLcmBlocks() < total);
    }
}

// With prefix caching disabled no admission can hit a published page, in
// either tier: a running request's completed pages and its finish publish
// nothing, so its pages return straight to the free pool instead of staying
// resident as cache-only parents (SchedulerConfig::PublishesCompletedPages).
TEST_CASE_METHOD(scheduler_test::Prepared<KvCacheLifecycleTestSuite>,
                 "KvCacheLifecycleTestSuite.FinishedPagesReturnToThePoolWithoutPrefixCaching") {
    for (const bool host_cache : {false, true}) {
        INFO((host_cache ? "with a Host cache" : "without a Host cache"));
        config_.disable_l2_cache = !host_cache;
        scheduler_ = std::make_unique<Scheduler>(WithNoStoreHold(config_));
        const std::int32_t total = scheduler_->EmptyLcmBlocks();
        CHECK(total == scheduler_->AvailableLcmBlocks());
        CHECK(scheduler_->ActiveLcmBlocks() == 0);

        // More than one page so a page actually completes mid-request.
        Submit(MakeRequestSpec("r1", /*num_pages=*/2));
        PlanOnce();
        SendForwardDone("r1", {42});
        CHECK(scheduler_->ActiveLcmBlocks() > 0);
        {
            INFO("a live request's pages are active; none are cache-only");
            CHECK(scheduler_->EmptyLcmBlocks() + scheduler_->ActiveLcmBlocks() == total);
        }

        int tok = 43;
        for (int step = 0; step < 4; ++step) {
            PlanOnce();
            {
                INFO("still no cache-only parents mid-decode");
                CHECK(scheduler_->EmptyLcmBlocks() + scheduler_->ActiveLcmBlocks() == total);
            }
            SendForwardDone("r1", {tok++});
        }

        SendFinish("r1");
        PlanOnce();
        CHECK(scheduler_->ActiveLcmBlocks() == 0);
        {
            INFO("with prefix caching disabled the finished request leaves no cache-only parents");
            CHECK(scheduler_->EmptyLcmBlocks() == total);
        }
        CHECK(scheduler_->AvailableLcmBlocks() == total);
    }
}

// One full-attention group with 8-token pages and no Host cache: a decode
// step needs a new block once every 8 tokens.
class DecodeInPlaceReserveTestSuite : public SchedulerTestSuite {
protected:
    static constexpr std::int32_t kPageTokens = 8;

    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.prefix_granularity = kPageTokens;
        cfg.device_allocator.total_pages = 32;
        cfg.max_scheduled_tokens = 64;
        cfg.max_batch_size = 8;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.disable_l2_cache = true;
        cfg.disable_prefix_cache = true;
        cfg.cache_groups.push_back(CacheGroupConfig{
            .group_id = "full_attention",
            .block_granularity = cfg.prefix_granularity,
            .total_pages = cfg.device_allocator.total_pages,
            .attn_kind = AttnKind::kFull,
        });
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

// Without prefix caching a decode step publishes nothing, so one that needs no
// new block consumes its reserve in place: only a step whose block row grows
// runs an admission (SchedulerConfig::PublishesCompletedPages).
TEST_CASE_METHOD(scheduler_test::Prepared<DecodeInPlaceReserveTestSuite>,
                 "DecodeInPlaceReserveTestSuite.DecodeAdmitsOnlyWhenItOpensABlock") {
    Submit(MakeRequestSpec("r1", /*num_pages=*/2));
    ExecutionPlan prefill_plan = PlanOnce();
    const ForwardBatch* prefill = FindForwardBatch(prefill_plan);
    REQUIRE(prefill != nullptr);
    std::size_t row_blocks = prefill->BlockTables().at("full_attention").at(0).size();
    SendForwardDone("r1", {42});

    const std::uint64_t admissions_before = SchedulerTestAccess::DecodeAdmissions(*scheduler_);
    constexpr std::int32_t kSteps = 2 * kPageTokens;
    std::uint64_t steps_opening_a_block = 0;
    int tok = 43;
    for (std::int32_t step = 0; step < kSteps; ++step) {
        ExecutionPlan plan = PlanOnce();
        const ForwardBatch* decode = FindForwardBatch(plan);
        REQUIRE(decode != nullptr);
        const std::size_t blocks = decode->BlockTables().at("full_attention").at(0).size();
        if (blocks > row_blocks) {
            ++steps_opening_a_block;
        }
        row_blocks = blocks;
        SendForwardDone("r1", {tok++});
    }
    REQUIRE(steps_opening_a_block > 0u);
    REQUIRE(steps_opening_a_block < static_cast<std::uint64_t>(kSteps));
    {
        INFO("a decode step that opens no block consumes its reserve in place");
        CHECK(SchedulerTestAccess::DecodeAdmissions(*scheduler_) - admissions_before == steps_opening_a_block);
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<KvCacheLifecycleTestSuite>,
                 "KvCacheLifecycleTestSuite.TwoRequestsBatchBlockTables") {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();

    Submit(MakeRequestSpec("r1", /*num_pages=*/2));
    Submit(MakeRequestSpec("r2", /*num_pages=*/3, /*start=*/101));
    ExecutionPlan prefill_plan = PlanOnce();
    CHECK(scheduler_->WaitingSize() == 0u);

    const ForwardBatch* prefill = FindForwardBatch(prefill_plan);
    REQUIRE(prefill != nullptr);
    REQUIRE(prefill->request_ids.size() == 2u);

    REQUIRE(prefill->BlockTables().count("full") == 1u);
    REQUIRE(prefill->BlockTables().count("swa") == 1u);
    const auto full = prefill->BlockTables().at("full");
    const auto swa = prefill->BlockTables().at("swa");
    REQUIRE(full.size() == 2u);
    REQUIRE(swa.size() == 2u);

    CHECK(full.at(0).size() == full.at(1).size());
    CHECK(swa.at(0).size() == swa.at(1).size());
    const bool any_pad = std::any_of(full.at(0).begin(), full.at(0).end(), [](std::int32_t id) { return id == -1; }) ||
                         std::any_of(full.at(1).begin(), full.at(1).end(), [](std::int32_t id) { return id == -1; });
    {
        INFO("unequal prompt lengths should force -1 padding in one full row");
        CHECK(any_pad);
    }

    // Two requests must not be handed the same physical page within a group.
    std::set<std::int32_t> full_pages;
    CollectDisjointRealPages(full, full_pages, "full");
    std::set<std::int32_t> swa_pages;
    CollectDisjointRealPages(swa, swa_pages, "swa");

    SendForwardDone("r1", {42});
    SendForwardDone("r2", {142});
    SendFinish("r1");
    SendFinish("r2");
    PlanOnce();
    CHECK(scheduler_->DecodingSize() == 0u);
    CHECK(scheduler_->AvailableLcmBlocks() == free_at_start);
}

// KimiFourGroupSuite (integration_test_helper.h) is shared with the
// four-group scenario tests in test_cache_kvcache_scenarios.cpp.

TEST_CASE_METHOD(scheduler_test::Prepared<KimiFourGroupSuite>, "KimiFourGroupSuite.FourTablesUseDisjointGlobalPages") {
    const std::int32_t before = scheduler_->AvailableLcmBlocks();
    REQUIRE(before == 32u);
    Submit(MakeRequestSpec("r1", /*num_pages=*/2));
    ExecutionPlan plan = PlanOnce();
    const ForwardBatch* op = FindForwardBatch(plan);
    REQUIRE(op != nullptr);
    REQUIRE(op->BlockTables().size() == GroupIds().size());

    std::set<std::int32_t> all_real;
    std::size_t fresh_positive_entries = 0;
    for (const auto& group_id : GroupIds()) {
        {
            INFO(group_id);
            REQUIRE(op->BlockTables().count(group_id) == 1u);
        }
        {
            INFO(group_id);
            REQUIRE(op->BlockTables().at(group_id).size() == 1u);
        }
        std::set<std::int32_t> group_real;
        const std::size_t group_entries =
            CollectDisjointRealPages(op->BlockTables().at(group_id), group_real, group_id);
        {
            INFO(group_id);
            CHECK(group_entries > 0u);
        }
        fresh_positive_entries += group_entries;
        for (std::int32_t page_id : group_real) {
            {
                INFO("physical page " << page_id << " reused across groups");
                CHECK(all_real.insert(page_id).second);
            }
        }
        {
            INFO(group_id);
            REQUIRE(plan.pages_to_zero.count(group_id) == 1u);
        }
        {
            INFO("every freshly-owned physical page must be sanitized in its cache group");
            CHECK(std::set<std::int32_t>(plan.pages_to_zero.at(group_id).begin(),
                                         plan.pages_to_zero.at(group_id).end()) == group_real);
        }
    }
    CHECK(all_real.size() == fresh_positive_entries);

    AbortRequest("r1");
    DrainForwardResults("r1");
    PlanOnce();
    CHECK(scheduler_->AvailableLcmBlocks() == before);
}

TEST_CASE_METHOD(scheduler_test::Prepared<KimiFourGroupSuite>,
                 "KimiFourGroupSuite.FinishAndAbortRestoreAllUsablePages") {
    const std::int32_t before = scheduler_->AvailableLcmBlocks();
    REQUIRE(before == 32u);

    Submit(MakeRequestSpec("finished", /*num_pages=*/2));
    REQUIRE(FindForwardBatch(PlanOnce()) != nullptr);
    SendForwardDone("finished", {42});
    SendFinish("finished");
    PlanOnce();
    CHECK(scheduler_->AvailableLcmBlocks() == before);

    Submit(MakeRequestSpec("aborted", /*num_pages=*/2, /*start=*/101));
    REQUIRE(FindForwardBatch(PlanOnce()) != nullptr);
    AbortRequest("aborted");
    DrainForwardResults("aborted");
    PlanOnce();
    CHECK(scheduler_->AvailableLcmBlocks() == before);
}

class InPlaceSwaReclaimTestSuite : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.prefix_granularity = 4;
        cfg.device_allocator.total_pages = 16;
        cfg.host_allocator.total_pages = 16;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.max_scheduled_tokens = 64;
        cfg.max_batch_size = 4;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.disable_l2_cache = true;
        cfg.disable_prefix_cache = true;

        CacheGroupConfig full_grp;
        full_grp.group_id = "full";
        full_grp.block_granularity = 4;
        full_grp.cache_blocks_per_lcm_block = 1;
        full_grp.total_pages = cfg.device_allocator.total_pages;
        full_grp.attn_kind = AttnKind::kFull;

        CacheGroupConfig swa_grp;
        swa_grp.group_id = "swa";
        swa_grp.block_granularity = 2;
        swa_grp.cache_blocks_per_lcm_block = 2;
        swa_grp.total_pages = cfg.device_allocator.total_pages * 2;
        swa_grp.attn_kind = AttnKind::kSlidingWindow;
        swa_grp.sliding_window_tokens = 4;

        cfg.cache_groups = {full_grp, swa_grp};
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<InPlaceSwaReclaimTestSuite>,
                 "InPlaceSwaReclaimTestSuite.SlidingWindowReclaimsInPlaceWithoutAdmission") {
    Submit(MakeRequestSpec("r1", /*num_pages=*/1));  // 4 tokens [0..3]
    REQUIRE(FindForwardBatch(PlanOnce()) != nullptr);
    SendForwardDone("r1", {42});

    // Step 0 crosses the 4-token boundary (4 -> 5), opening LCM block 1.
    REQUIRE(FindForwardBatch(PlanOnce()) != nullptr);
    SendForwardDone("r1", {43});
    const std::uint64_t admissions_after_open = SchedulerTestAccess::DecodeAdmissions(*scheduler_);

    // Step 1 advances within LCM block 1 (5 -> 6): swa block 0 ([0..2)) expires
    // because the live window is [2..6), but no group opens a block. Reclaim
    // must happen in place without calling Admit().
    const ExecutionPlan in_place_plan = PlanOnce();
    const ForwardBatch* decode = FindForwardBatch(in_place_plan);
    REQUIRE(decode != nullptr);
    CHECK(SchedulerTestAccess::DecodeAdmissions(*scheduler_) == admissions_after_open);
    const auto swa_row = decode->BlockTables().at("swa").at(0);
    REQUIRE(swa_row.size() >= 3u);
    {
        INFO("expired SWA block 0 must be reclaimed in place");
        CHECK(swa_row.at(0) == 0);
    }
    CHECK(swa_row.at(1) > 0);
    CHECK(swa_row.at(2) > 0);

    SendForwardDone("r1", {44});
    SendFinish("r1");
    PlanOnce();
}

class ReplayablePrefillBoundaryTestSuite : public SchedulerTestSuite {
protected:
    std::int32_t ChunkBudget() const { return 64; }

    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.prefix_granularity = 4;
        cfg.device_allocator.total_pages = 16;
        cfg.host_allocator.total_pages = 16;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.max_scheduled_tokens = ChunkBudget();
        cfg.max_batch_size = 4;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.disable_l2_cache = true;
        cfg.disable_prefix_cache = true;

        CacheGroupConfig full_grp;
        full_grp.group_id = "full";
        full_grp.block_granularity = 4;
        full_grp.total_pages = cfg.device_allocator.total_pages;
        full_grp.attn_kind = AttnKind::kFull;

        CacheGroupConfig tail_grp;
        tail_grp.group_id = "tail";
        tail_grp.block_granularity = 2;
        tail_grp.cache_blocks_per_lcm_block = 2;
        tail_grp.total_pages = cfg.device_allocator.total_pages * 2;
        tail_grp.attn_kind = AttnKind::kSlidingWindow;
        tail_grp.sliding_window_tokens = 2;
        tail_grp.replayable = true;

        cfg.cache_groups = {full_grp, tail_grp};
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<ReplayablePrefillBoundaryTestSuite>,
                 "ReplayablePrefillBoundaryTestSuite.PrefillReplayableWindowAllocatesSuffixOnly") {
    const std::int32_t idle = scheduler_->AvailableLcmBlocks();
    Submit(RequestSpec{.request_id = "r1", .tokens = MakeTokens(10, 1)});
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(plan);
    REQUIRE(batch != nullptr);
    const auto tail_row = batch->BlockTables().at("tail").at(0);
    // Prompt 10 tokens with window=2 retains [9, 10) plus 1 decode reserve token -> blocks [4, 5].
    REQUIRE(tail_row.size() >= 6u);
    for (std::size_t slot = 0; slot < 4; ++slot) {
        {
            INFO("interior replayable slot " << slot);
            CHECK(tail_row.at(slot) == 0);
        }
    }
    CHECK(tail_row.at(4) > 0);
    CHECK(tail_row.at(5) > 0);

    SendForwardDone("r1", {42});
    SendFinish("r1");
    PlanOnce();
    CHECK(scheduler_->AvailableLcmBlocks() == idle);
}

TEST_CASE_METHOD(
    scheduler_test::Prepared<ReplayablePrefillBoundaryTestSuite>,
    "ReplayablePrefillBoundaryTestSuite.MultiChunkPreservesBoundaryAndSkipsDeadPrepayBesideAnotherHolder") {
    SchedulerConfig chunked = MakeConfig();
    chunked.max_scheduled_tokens = 6;
    Scheduler sched{WithHostPackingFromDevice(chunked)};
    const Scheduler::PlanOptions plan_options{.allow_prefill = true, .apply_prefill_watermark = false};

    // Admit r0 first so another request holds pages when r1's first chunk arrives
    // (exercising the others_hold_pages path in ReservePrefillDemands).
    sched.SubmitRequests({RequestSpec{.request_id = "r0", .tokens = MakeTokens(6, 50)}});
    REQUIRE(FindForwardBatch(sched.NextExecutionPlan(plan_options)) != nullptr);
    sched.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r0", .tokens = {100}}));

    sched.SubmitRequests({RequestSpec{.request_id = "r1", .tokens = MakeTokens(12, 1)}});
    const ExecutionPlan chunk1 = sched.NextExecutionPlan(plan_options);
    const ForwardBatch* b1 = FindForwardBatch(chunk1);
    REQUIRE(b1 != nullptr);
    REQUIRE(b1->request_ids.size() == 1u);
    REQUIRE(b1->request_ids[0] == "r1");
    const auto row1 = b1->BlockTables().at("tail").at(0);
    // Chunk 1 ends at token 6 (window=2, grain=2 -> block 2 only). No dead
    // prepay block is allocated at slot 3 despite r0 holding pages.
    REQUIRE(row1.size() == 3u);
    CHECK(row1.at(0) == 0);
    CHECK(row1.at(1) == 0);
    CHECK(row1.at(2) > 0);
    sched.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r1", .tokens = {}}));

    const ExecutionPlan chunk2 = sched.NextExecutionPlan(plan_options);
    const ForwardBatch* b2 = FindForwardBatch(chunk2);
    REQUIRE(b2 != nullptr);
    REQUIRE(b2->request_ids.size() == 1u);
    REQUIRE(b2->request_ids[0] == "r1");
    const auto row2 = b2->BlockTables().at("tail").at(0);
    REQUIRE(row2.size() == 7u);
    CHECK(row2.at(2) == row1.at(2));  // prior boundary block stays readable at chunk 2 start
    CHECK(row2.at(3) == 0);
    CHECK(row2.at(4) == 0);
    CHECK(row2.at(5) > 0);
    CHECK(row2.at(6) > 0);
}

TEST_CASE_METHOD(
    scheduler_test::Prepared<ReplayablePrefillBoundaryTestSuite>,
    "ReplayablePrefillBoundaryTestSuite.ChunkTwoSparseSuffixCapacityRetractsAndRestoresWithNullHolesIntact") {
    // 7 usable LCM blocks (total_pages = 8 minus page 0 sentinel):
    // - r0 (5 prompt + 3 max_new): 2 full LCM + 1 tail LCM (slot 2; 1 free tail child slot left);
    //   one in-place decode spends slot 2's spare token so r0's next decode needs tail slot 3
    //   while token 5 keeps slot 2 live.
    // - r1 chunk 1 (6/12 prompt + 2 max_new): 4 full LCM + 1 tail block (slot 2, takes that free child slot)
    // Pool is then full (0 empty LCM blocks, 0 free tail slots) with both residents
    // covered by ReserveCoversGeneration(kRetractionSafeSteps). On the next round:
    // - r1 chunk 2 fails on tail's SparseSuffix (needs 2 tail blocks, full needs 0),
    // - r0 decode fails on tail slot 3 (token 5 keeps slot 2 live),
    // triggering empty-round retraction of mid-prefill r1 and verifying snapshot/restore
    // preserves r1's sparse null-hole table shape through chunk 2 and completion.
    SchedulerConfig cfg = MakeConfig();
    cfg.device_allocator.total_pages = 8;
    cfg.host_allocator.total_pages = 8;
    cfg.cache_groups[0].total_pages = cfg.device_allocator.total_pages;
    cfg.cache_groups[1].total_pages = cfg.device_allocator.total_pages * 2;
    cfg.max_scheduled_tokens = 6;
    SetTestSnapshotPool(cfg);
    Scheduler sched{WithHostPackingFromDevice(cfg)};
    const std::int32_t idle = sched.AvailableLcmBlocks();
    REQUIRE(idle == 7);
    const Scheduler::PlanOptions plan_options{.allow_prefill = true, .apply_prefill_watermark = false};

    sched.SubmitRequests({RequestSpec{.request_id = "r0", .tokens = MakeTokens(5, 50), .max_new_tokens = 3}});
    const ExecutionPlan p0 = sched.NextExecutionPlan(plan_options);
    const ForwardBatch* b0 = FindForwardBatch(p0);
    REQUIRE(b0 != nullptr);
    REQUIRE(b0->request_ids == std::vector<std::string>{"r0"});
    sched.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r0", .tokens = {100}}));

    // Spend slot 2's spare token in-place so r0's next decode requires a fresh tail block.
    const ExecutionPlan p0_d1 = sched.NextExecutionPlan(plan_options);
    const ForwardBatch* b0_d1 = FindForwardBatch(p0_d1);
    REQUIRE(b0_d1 != nullptr);
    REQUIRE(b0_d1->request_ids == std::vector<std::string>{"r0"});
    REQUIRE(b0_d1->NumExtends() == 0u);
    sched.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r0", .tokens = {101}}));

    sched.SubmitRequests({RequestSpec{.request_id = "r1", .tokens = MakeTokens(12, 1), .max_new_tokens = 2}});
    const ExecutionPlan chunk1 = sched.NextExecutionPlan(plan_options);
    const ForwardBatch* b1 = FindForwardBatch(chunk1);
    REQUIRE(b1 != nullptr);
    REQUIRE(b1->request_ids == std::vector<std::string>{"r1"});
    const auto row1 = b1->BlockTables().at("tail").at(0);
    REQUIRE(row1.size() == 3u);
    CHECK(row1.at(0) == 0);
    CHECK(row1.at(1) == 0);
    const std::int32_t chunk1_boundary_page = row1.at(2);
    REQUIRE(chunk1_boundary_page > 0);
    REQUIRE(sched.AvailableLcmBlocks() == 0);
    sched.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r1", .tokens = {}}));

    // Empty-round retraction: r1 chunk 2 and r0 decode both block on tail capacity;
    // r1 is retracted mid-prefill and r0 immediately decodes on the freed tail slot.
    const ExecutionPlan retract_plan = sched.NextExecutionPlan(plan_options);
    REQUIRE(retract_plan.aborts.empty());
    const SnapshotStoreBatch* store = FindSnapshotStore(retract_plan);
    REQUIRE(store != nullptr);
    REQUIRE(store->request_ids == std::vector<std::string>{"r1"});
    std::vector<std::int32_t> stored_tail_pages;
    for (std::size_t idx = 0; idx < store->group_ids.at(0).size(); ++idx) {
        if (store->group_ids.at(0).at(idx) == 1u) {
            stored_tail_pages.push_back(store->src_pages.at(0).at(idx));
        }
    }
    CHECK(stored_tail_pages == std::vector<std::int32_t>{chunk1_boundary_page});

    const ForwardBatch* b0_decode = FindForwardBatch(retract_plan);
    REQUIRE(b0_decode != nullptr);
    REQUIRE(b0_decode->request_ids == std::vector<std::string>{"r0"});
    REQUIRE(b0_decode->NumExtends() == 0u);

    // Land r1's snapshot store and finish r0 so the pool is free for r1's restore.
    for (std::uint32_t op_id : store->op_ids) {
        sched.Advance(ExecutionEvent{}.With(cache::SnapshotDone{.op_id = op_id}));
    }
    sched.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r0", .tokens = {101}}));
    sched.Advance(ExecutionEvent{}.With(forward::Finish{.request_id = "r0"}));

    const ExecutionPlan restore_plan = sched.NextExecutionPlan(plan_options);
    REQUIRE(restore_plan.aborts.empty());
    const SnapshotRestoreBatch* restore = FindRestore(restore_plan);
    REQUIRE(restore != nullptr);
    REQUIRE(restore->request_ids == std::vector<std::string>{"r1"});
    std::vector<std::int32_t> restored_tail_pages;
    for (std::size_t idx = 0; idx < restore->group_ids.at(0).size(); ++idx) {
        if (restore->group_ids.at(0).at(idx) == 1u) {
            restored_tail_pages.push_back(restore->dst_pages.at(0).at(idx));
        }
    }
    REQUIRE(restored_tail_pages.size() == 1u);
    const std::int32_t restored_boundary_page = restored_tail_pages.front();
    REQUIRE(restored_boundary_page > 0);

    for (std::uint32_t op_id : restore->op_ids) {
        sched.Advance(ExecutionEvent{}.With(cache::RestoreDone{.op_id = op_id}));
    }

    // Resumed chunk 2 keeps leading null holes [0, 1], reads the restored boundary
    // block at slot 2, leaves interior holes [3, 4], and allocates suffix [5, 6].
    const ExecutionPlan chunk2 = sched.NextExecutionPlan(plan_options);
    REQUIRE(chunk2.aborts.empty());
    const ForwardBatch* b2 = FindForwardBatch(chunk2);
    REQUIRE(b2 != nullptr);
    REQUIRE(b2->request_ids == std::vector<std::string>{"r1"});
    REQUIRE(b2->NumExtends() == 1u);
    CHECK(b2->extend_prefix_lens.at(0) == 6);
    CHECK(b2->input_lengths.at(0) == 6);
    CHECK(b2->CompletesPrompt(0));
    const auto row2 = b2->BlockTables().at("tail").at(0);
    REQUIRE(row2.size() == 7u);
    CHECK(row2.at(0) == 0);
    CHECK(row2.at(1) == 0);
    CHECK(row2.at(2) == restored_boundary_page);
    CHECK(row2.at(3) == 0);
    CHECK(row2.at(4) == 0);
    CHECK(row2.at(5) > 0);
    CHECK(row2.at(6) > 0);

    sched.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r1", .tokens = {200}}));
    const ExecutionPlan decode_plan = sched.NextExecutionPlan(plan_options);
    const ForwardBatch* b1_decode = FindForwardBatch(decode_plan);
    REQUIRE(b1_decode != nullptr);
    REQUIRE(b1_decode->request_ids == std::vector<std::string>{"r1"});
    sched.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r1", .tokens = {201}}));
    sched.Advance(ExecutionEvent{}.With(forward::Finish{.request_id = "r1"}));
    sched.NextExecutionPlan(plan_options);
    CHECK(sched.AvailableLcmBlocks() == idle);
}

TEST_CASE_METHOD(scheduler_test::Prepared<ReplayablePrefillBoundaryTestSuite>,
                 "ReplayablePrefillBoundaryTestSuite.PrefixHitPreservesReplayableSparseSuffix") {
    SchedulerConfig cfg = MakeConfig();
    cfg.disable_prefix_cache = false;
    cfg.max_scheduled_tokens = 64;
    Scheduler sched{WithHostPackingFromDevice(cfg)};
    const std::int32_t idle = sched.AvailableLcmBlocks();
    const Scheduler::PlanOptions plan_options{.allow_prefill = true, .apply_prefill_watermark = false};

    // Seed the prefix cache with a 12-token prompt so full pages [0, 4), [4, 8), [8, 12) publish.
    const std::vector<std::int32_t> prompt1 = MakeTokens(12, 100);
    sched.SubmitRequests({RequestSpec{.request_id = "r1", .tokens = prompt1}});
    const ExecutionPlan p1 = sched.NextExecutionPlan(plan_options);
    const ForwardBatch* b1 = FindForwardBatch(p1);
    REQUIRE(b1 != nullptr);
    const auto r1_full = b1->BlockTables().at("full").at(0);
    REQUIRE(r1_full.size() >= 3u);
    sched.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r1", .tokens = {900}}));
    // First decode publishes the completed prefix pages.
    REQUIRE(FindForwardBatch(sched.NextExecutionPlan(plan_options)) != nullptr);
    sched.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r1", .tokens = {901}}));
    sched.Advance(ExecutionEvent{}.With(forward::Finish{.request_id = "r1"}));
    sched.NextExecutionPlan(plan_options);

    // Follow-up shares the 8-token prefix [0, 8) + 4 new tokens, exercising the
    // prefix-hit path through CacheStore::ReplayedDemands with SparseSuffix.
    std::vector<std::int32_t> prompt2(prompt1.begin(), prompt1.begin() + 8);
    const std::vector<std::int32_t> suffix2 = MakeTokens(4, 500);
    prompt2.insert(prompt2.end(), suffix2.begin(), suffix2.end());
    sched.SubmitRequests({RequestSpec{.request_id = "r2", .tokens = prompt2}});
    const ExecutionPlan p2 = sched.NextExecutionPlan(plan_options);
    const ForwardBatch* b2 = FindForwardBatch(p2);
    REQUIRE(b2 != nullptr);

    // Confirm prefix hit actually occurred on the full-history group.
    const auto r2_full = b2->BlockTables().at("full").at(0);
    REQUIRE(r2_full.size() >= 3u);
    CHECK(r2_full.at(0) == r1_full.at(0));
    CHECK(r2_full.at(1) == r1_full.at(1));
    CHECK(b2->extend_prefix_lens.at(0) > 0);

    // Prompt2 has 12 tokens with window=2, grain=2 -> retains [11, 12) + 1 decode reserve -> blocks [5, 6].
    // Interior blocks [0, 5) must remain null holes even after ReplayedDemands.
    const auto r2_tail = b2->BlockTables().at("tail").at(0);
    REQUIRE(r2_tail.size() >= 7u);
    for (std::size_t slot = 0; slot < 5; ++slot) {
        {
            INFO("prefix-hit replayable interior slot " << slot);
            CHECK(r2_tail.at(slot) == 0);
        }
    }
    CHECK(r2_tail.at(5) > 0);
    CHECK(r2_tail.at(6) > 0);

    sched.Advance(ExecutionEvent{}.With(forward::ExtendResult{.request_id = "r2", .tokens = {902}}));
    sched.Advance(ExecutionEvent{}.With(forward::Finish{.request_id = "r2"}));
    sched.NextExecutionPlan(plan_options);
    CHECK(sched.ClearCache());
    CHECK(sched.AvailableLcmBlocks() == idle);
}

}  // namespace tokenspeed::test
