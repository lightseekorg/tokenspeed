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

// End-to-end scenario tests for the two-level KV-cache FSM path: multi-group
// scheduling, sliding windows, pool accounting, capacity blocking, fused L2
// retraction, and abort/reservation balance.

#include "cache_scenarios_test_fixture.h"

#include <map>
#include <set>
#include <stdexcept>
#include <tuple>
#include <type_traits>

namespace tokenspeed::test {

namespace {

static_assert(
    std::is_same_v<decltype(std::declval<fsm::SchedulePrefillFirstChunkEvent&>()(std::declval<fsm::Submitted&&>())),
                   std::variant<fsm::PrefillDone, fsm::PrefillAwaitingResult, fsm::Prefilling, fsm::RemotePrefilling>>);
static_assert(std::is_same_v<decltype(std::declval<fsm::SchedulePrefillEvent&>()(std::declval<fsm::Prefilling&&>())),
                             std::variant<fsm::PrefillDone, fsm::PrefillAwaitingResult, fsm::Prefilling>>);

}  // namespace

// ---------------------------------------------------------------------------
// Chunked prefill: first-chunk admission followed by one admission per chunk.
// ---------------------------------------------------------------------------
class ChunkedPrefillSuite : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.prefix_granularity = 2;
        cfg.device_allocator.total_pages = 64;
        cfg.host_allocator.total_pages = 64;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.max_scheduled_tokens = 4;  // 4 tokens = 2 pages per chunk
        cfg.max_batch_size = 8;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.enable_l3_storage = false;
        cfg.disable_l2_cache = true;
        cfg.disable_prefix_cache = true;

        cfg.cache_groups = {
            MakeGroup("full", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kFull),
            MakeGroup("swa", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kSlidingWindow,
                      /*sliding_window_tokens=*/4),
        };
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<ChunkedPrefillSuite>,
                 "ChunkedPrefillSuite.MultiChunkPrefillGrowsFullTableThenDecodes") {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();

    // 8 tokens (4 pages) with max_scheduled_tokens=4 -> 2 prefill chunks.
    Submit(MakeRequestSpec("r1", /*num_pages=*/4));

    ExecutionPlan chunk1 = PlanOnce();
    const ForwardBatch* op1 = FindForwardBatch(chunk1);
    REQUIRE(op1 != nullptr);
    REQUIRE(op1->BlockTables().count("full") == 1u);
    const std::size_t full_after_c1 = op1->BlockTables().at("full").at(0).size();
    CHECK(full_after_c1 > 0u);
    CHECK(scheduler_->DecodingSize() == 0u);
    SendForwardDone("r1");

    ExecutionPlan chunk2 = PlanOnce();
    const ForwardBatch* op2 = FindForwardBatch(chunk2);
    REQUIRE(op2 != nullptr);
    const auto full_c2 = op2->BlockTables().at("full").at(0);
    {
        INFO("second chunk should extend the full-history block table");
        CHECK(full_c2.size() > full_after_c1);
    }
    for (std::int32_t id : full_c2) {
        {
            INFO("full-history row must have no null hole");
            CHECK(id > 0);
        }
    }

    SendForwardDone("r1", {99});
    ExecutionPlan decode = PlanOnce();
    REQUIRE(FindForwardBatch(decode) != nullptr);
    CHECK(scheduler_->DecodingSize() == 1u);
    SendForwardDone("r1", {100});

    SendFinish("r1");
    PlanOnce();
    CHECK(scheduler_->DecodingSize() == 0u);
    {
        INFO("all pages returned to the pool after a chunked-prefill request finishes");
        CHECK(scheduler_->AvailableLcmBlocks() == free_at_start);
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<ChunkedPrefillSuite>,
                 "ChunkedPrefillSuite.FirstChunkPrepaysPromptHeadroomOnlyInFullHistoryGroup") {
    // 16 tokens in 4-token chunks with a declared budget of 6: the first
    // chunk prepays the 12 unscheduled prompt tokens plus 6 tokens of decode
    // headroom. The full-history group holds all of it (4 + 18 tokens -> 11
    // pages); the sliding-window group recycles slid-out pages and, with no
    // other request holding pages, holds only the chunk itself. An
    // intermediate chunk banks no tail and no decode slot, so it reserves
    // nothing there.
    RequestSpec request = MakeRequestSpec("r1", /*num_pages=*/8);
    request.max_new_tokens = 6;
    Submit(request);

    ExecutionPlan chunk1 = PlanOnce();
    const ForwardBatch* op1 = FindForwardBatch(chunk1);
    REQUIRE(op1 != nullptr);
    REQUIRE(op1->input_lengths == (std::vector<std::int32_t>{4}));
    CHECK(op1->BlockTables().at("full").at(0).size() == 11u);
    CHECK(op1->BlockTables().at("swa").at(0).size() == 2u);
}

// ---------------------------------------------------------------------------
// Three cache groups: full + two sliding windows. Group 0 stays full-history
// to honor the batch consumer's block_tables_[0] contract.
// ---------------------------------------------------------------------------
class ThreeGroupSuite : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.prefix_granularity = 2;
        cfg.device_allocator.total_pages = 96;
        cfg.host_allocator.total_pages = 96;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.max_scheduled_tokens = 64;
        cfg.max_batch_size = 8;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.enable_l3_storage = false;
        cfg.disable_l2_cache = true;
        cfg.disable_prefix_cache = true;

        cfg.cache_groups = {
            MakeGroup("full", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kFull),
            MakeGroup("swa_small", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kSlidingWindow,
                      /*sliding_window_tokens=*/4),
            MakeGroup("swa_big", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kSlidingWindow,
                      /*sliding_window_tokens=*/8),
        };
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<ThreeGroupSuite>, "ThreeGroupSuite.ThreeGroupsEachEmitARowAndReclaim") {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();

    Submit(MakeRequestSpec("r1", /*num_pages=*/3));
    ExecutionPlan prefill = PlanOnce();
    const ForwardBatch* op = FindForwardBatch(prefill);
    REQUIRE(op != nullptr);

    REQUIRE(op->BlockTables().count("full") == 1u);
    REQUIRE(op->BlockTables().count("swa_small") == 1u);
    REQUIRE(op->BlockTables().count("swa_big") == 1u);
    CHECK(op->BlockTables().at("full").size() == 1u);
    CHECK(op->BlockTables().at("swa_small").size() == 1u);
    CHECK(op->BlockTables().at("swa_big").size() == 1u);

    auto full_pages = RealPages(op->BlockTables().at("full"));
    auto small_pages = RealPages(op->BlockTables().at("swa_small"));
    auto big_pages = RealPages(op->BlockTables().at("swa_big"));
    std::set<std::int32_t> all(full_pages.begin(), full_pages.end());
    all.insert(small_pages.begin(), small_pages.end());
    all.insert(big_pages.begin(), big_pages.end());
    {
        INFO("groups must not share physical pages");
        CHECK(all.size() == full_pages.size() + small_pages.size() + big_pages.size());
    }

    SendForwardDone("r1", {42});
    SendFinish("r1");
    PlanOnce();
    CHECK(scheduler_->AvailableLcmBlocks() == free_at_start);
}

// ---------------------------------------------------------------------------
// Sub-page (w=3 < P=4) and page-straddling (w=5 = P+1) windows (M14): pins
// per-group slide independence and the <=2-real-page steady state.
// ---------------------------------------------------------------------------
class SubPageWindowSuite : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.prefix_granularity = 4;
        cfg.device_allocator.total_pages = 96;
        cfg.host_allocator.total_pages = 96;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.max_scheduled_tokens = 64;
        cfg.max_batch_size = 8;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.enable_l3_storage = false;
        cfg.disable_l2_cache = true;
        cfg.disable_prefix_cache = true;

        cfg.cache_groups = {
            MakeGroup("full", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kFull),
            MakeGroup("swa_w3", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kSlidingWindow,
                      /*sliding_window_tokens=*/3),
            MakeGroup("swa_w5", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kSlidingWindow,
                      /*sliding_window_tokens=*/5),
        };
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<SubPageWindowSuite>,
                 "SubPageWindowSuite.SubPageWindowsPlateauAtTwoRealPages") {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();

    Submit(MakeRequestSpec("r1", /*num_pages=*/3));
    ExecutionPlan prefill = PlanOnce();
    REQUIRE(FindForwardBatch(prefill) != nullptr);
    SendForwardDone("r1", {1000});

    for (std::int32_t step = 0; step < 24; ++step) {
        ExecutionPlan decode = PlanOnce();
        const ForwardBatch* op = FindForwardBatch(decode);
        {
            INFO("decode step " << step);
            REQUIRE(op != nullptr);
        }
        // fullySlidOutBlocks frees only FULLY slid-out pages: 1 <= real pages <= 2.
        const std::size_t w3_real = RealPages(op->BlockTables().at("swa_w3")).size();
        const std::size_t w5_real = RealPages(op->BlockTables().at("swa_w5")).size();
        {
            INFO("w=3 lost its live tail page at step " << step);
            CHECK(w3_real >= 1u);
        }
        {
            INFO("w=3 working set exceeded 2 pages at step " << step);
            CHECK(w3_real <= 2u);
        }
        {
            INFO("w=5 lost its live tail page at step " << step);
            CHECK(w5_real >= 1u);
        }
        {
            INFO("w=5 working set exceeded 2 pages at step " << step);
            CHECK(w5_real <= 2u);
        }
        SendForwardDone("r1", {1001 + step});
    }

    SendFinish("r1");
    PlanOnce();
    CHECK(scheduler_->AvailableLcmBlocks() == free_at_start);
}

TEST_CASE_METHOD(scheduler_test::Prepared<SubPageWindowSuite>, "SubPageWindowSuite.StraddlingWindowHoldsPreviousPage") {
    Submit(MakeRequestSpec("r1", /*num_pages=*/3));
    PlanOnce();
    SendForwardDone("r1", {1000});

    bool diverged = false;
    for (std::int32_t step = 0; step < 8; ++step) {
        ExecutionPlan decode = PlanOnce();
        const ForwardBatch* op = FindForwardBatch(decode);
        REQUIRE(op != nullptr);
        const std::size_t w3_real = RealPages(op->BlockTables().at("swa_w3")).size();
        const std::size_t w5_real = RealPages(op->BlockTables().at("swa_w5")).size();
        {
            INFO("a smaller window can never hold more pages, step " << step);
            CHECK(w3_real <= w5_real);
        }
        if (w3_real < w5_real) {
            diverged = true;  // the straddling window (w=5) holds one more real page
        }
        SendForwardDone("r1", {1001 + step});
    }
    {
        INFO("w=3 and w=5 never diverged: per-group slides are not independent");
        CHECK(diverged);
    }

    SendFinish("r1");
    PlanOnce();
}

// ---------------------------------------------------------------------------
// Two full-history groups (no sliding window at all).
// ---------------------------------------------------------------------------
class AllFullTwoGroupSuite : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.prefix_granularity = 2;
        cfg.device_allocator.total_pages = 64;
        cfg.host_allocator.total_pages = 64;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.max_scheduled_tokens = 64;
        cfg.max_batch_size = 8;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.enable_l3_storage = false;
        cfg.disable_l2_cache = true;
        cfg.disable_prefix_cache = true;

        cfg.cache_groups = {
            MakeGroup("full_a", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kFull),
            MakeGroup("full_b", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kFull),
        };
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<AllFullTwoGroupSuite>,
                 "AllFullTwoGroupSuite.BothFullGroupsKeepHistoryNoHoles") {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();

    Submit(MakeRequestSpec("r1", /*num_pages=*/2));
    PlanOnce();  // prefill
    SendForwardDone("r1", {42});

    std::optional<ExecutionPlan> last;
    int tok = 43;
    for (int i = 0; i < 4; ++i) {
        last = PlanOnce();
        REQUIRE(FindForwardBatch(*last) != nullptr);
        SendForwardDone("r1", {tok++});
    }
    const ForwardBatch* op = FindForwardBatch(*last);
    REQUIRE(op != nullptr);
    for (const char* key : {"full_a", "full_b"}) {
        const auto row = op->BlockTables().at(key).at(0);
        for (std::int32_t id : row) {
            {
                INFO(key << " (full-history) must not develop a null hole");
                CHECK(id > 0);
            }
        }
    }

    SendFinish("r1");
    PlanOnce();
    CHECK(scheduler_->AvailableLcmBlocks() == free_at_start);
}

// ---------------------------------------------------------------------------
// Shared-pool accounting: out-of-order finishes each return exactly their pages.
// ---------------------------------------------------------------------------
class PoolAccountingSuite : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.prefix_granularity = 2;
        cfg.device_allocator.total_pages = 64;
        cfg.host_allocator.total_pages = 64;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.max_scheduled_tokens = 64;
        cfg.max_batch_size = 8;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.enable_l3_storage = false;
        cfg.disable_l2_cache = true;
        cfg.disable_prefix_cache = true;

        cfg.cache_groups = {
            MakeGroup("full", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kFull),
            MakeGroup("swa", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kSlidingWindow,
                      /*sliding_window_tokens=*/4),
        };
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<PoolAccountingSuite>,
                 "PoolAccountingSuite.ThreeRequestsOutOfOrderFinishReclaimExactly") {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();

    Submit(MakeRequestSpec("r1", /*num_pages=*/2));
    Submit(MakeRequestSpec("r2", /*num_pages=*/4, /*start=*/101));
    Submit(MakeRequestSpec("r3", /*num_pages=*/3, /*start=*/201));
    PlanOnce();  // prefill all three (max_scheduled_tokens=64 covers them)
    CHECK(scheduler_->WaitingSize() == 0u);

    const std::int32_t free_after_prefill = scheduler_->AvailableLcmBlocks();
    {
        INFO("prefill must consume pages from the shared pool");
        CHECK(free_after_prefill < free_at_start);
    }

    SendForwardDone("r1", {42});
    SendForwardDone("r2", {142});
    SendForwardDone("r3", {242});

    // Each plan decodes the live requests; those decodes land before the next
    // finish, so every finish is quiescent and releases its pages at once.
    SendFinish("r2");
    PlanOnce();
    SendForwardDone("r1", {43});
    SendForwardDone("r3", {243});
    SendFinish("r1");
    PlanOnce();
    {
        INFO("pool not fully reclaimed while r3 is still live");
        CHECK(scheduler_->AvailableLcmBlocks() < free_at_start);
    }
    SendForwardDone("r3", {244});
    SendFinish("r3");
    PlanOnce();

    CHECK(scheduler_->DecodingSize() == 0u);
    {
        INFO("every page returns to the pool once all requests finish");
        CHECK(scheduler_->AvailableLcmBlocks() == free_at_start);
    }
}

// Chunked prefill slides the SWA window DURING prefill, then decode keeps
// sliding. Window convention used below: with N = tokens computed BEFORE a
// round's forward, the pending query at N attends keys [N-W+1, N], so the
// first kept page is (N-W+1)/block_granularity and everything below it is freed.
TEST_CASE_METHOD(scheduler_test::Prepared<ChunkedPrefillSuite>,
                 "ChunkedPrefillSuite.ChunkedPrefillThenSwaSlidesToNullHole") {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();

    // 12 tokens (6 pages), max_scheduled_tokens=4 -> 3 prefill chunks.
    Submit(MakeRequestSpec("r1", /*num_pages=*/6));
    PlanOnce();  // chunk 1
    CHECK(scheduler_->DecodingSize() == 0u);
    SendForwardDone("r1");
    // Chunk 2: N=4 -> first kept token 4-4+1=1 -> first kept page 0: no hole.
    ExecutionPlan chunk2 = PlanOnce();
    const ForwardBatch* c2op = FindForwardBatch(chunk2);
    REQUIRE(c2op != nullptr);
    {
        const auto swa_c2 = c2op->BlockTables().at("swa").at(0);
        REQUIRE(swa_c2.size() == 4u);
        {
            INFO("N=4, W=4: no page fully below token 1, so chunk 2 punches nothing");
            CHECK(std::count(swa_c2.begin(), swa_c2.end(), 0) == 0);
        }
    }
    CHECK(scheduler_->DecodingSize() == 0u);
    SendForwardDone("r1");
    const std::int32_t free_after_c2 = scheduler_->AvailableLcmBlocks();

    // Chunk 3: N=8 -> first kept token 5 -> page 5/2=2: slots 0,1 punched MID-PREFILL.
    ExecutionPlan chunk3 = PlanOnce();  // chunk 3 (last)
    const ForwardBatch* c3op = FindForwardBatch(chunk3);
    REQUIRE(c3op != nullptr);
    {
        const auto swa_c3 = c3op->BlockTables().at("swa").at(0);
        REQUIRE(swa_c3.size() == 7u);
        for (int s = 0; s <= 1; ++s) {
            INFO("slot " << s << " punched during prefill");
            CHECK(swa_c3[s] == 0);
        }
        for (int s = 2; s <= 6; ++s) {
            INFO("slot " << s);
            CHECK(swa_c3[s] > 0);
        }
        const auto full_row = c3op->BlockTables().at("full").at(0);
        for (std::int32_t id : full_row) {
            {
                INFO("full group keeps every chunk-built page");
                CHECK(id > 0);
            }
        }
    }
    // Chunk-3 balance: slide frees 2 SWA pages, the chunk takes 2/group and
    // the physically-backed decode reservation takes 1/group.
    {
        INFO("the mid-prefill slide must return the out-of-window pages to the pool");
        CHECK(scheduler_->AvailableLcmBlocks() == free_after_c2 + 2 - 4 - 2);
    }

    SendForwardDone("r1", {99});  // container size 13 (12 prompt + 1 sampled)

    // swa_rows[i] = the swa row round i's op carried (after slide + acquire).
    std::vector<std::vector<std::int32_t>> swa_rows;
    int tok = 100;
    for (int i = 0; i < 4; ++i) {
        ExecutionPlan plan = PlanOnce();
        const ForwardBatch* op = FindForwardBatch(plan);
        REQUIRE(op != nullptr);
        const auto full_row = op->BlockTables().at("full").at(0);
        for (std::int32_t id : full_row) {
            {
                INFO("full group must keep chunk-built history without holes (round " << i << ")");
                CHECK(id > 0);
            }
        }
        swa_rows.push_back(op->BlockTables().at("swa").at(0));
        SendForwardDone("r1", {tok++});
    }

    auto null_count = [](const std::vector<std::int32_t>& row) { return std::count(row.begin(), row.end(), 0); };

    // Round 0 (finalize): N=12 -> first kept page 4; + reserve page -> 7 slots, 4 holes.
    REQUIRE(swa_rows[0].size() == 7u);
    {
        INFO("finalize slides at the full prefill length");
        CHECK(null_count(swa_rows[0]) == 4);
    }
    for (int s = 0; s <= 3; ++s) {
        INFO("slot " << s);
        CHECK(swa_rows[0][s] == 0);
    }
    for (int s = 4; s <= 6; ++s) {
        INFO("slot " << s);
        CHECK(swa_rows[0][s] > 0);
    }

    // Round 1: N=13 -> first kept page 5; tail room absorbs the acquire.
    REQUIRE(swa_rows[1].size() == 7u);
    CHECK(null_count(swa_rows[1]) == 5);
    for (int s = 0; s <= 4; ++s) {
        INFO("slot " << s);
        CHECK(swa_rows[1][s] == 0);
    }
    for (int s = 5; s <= 6; ++s) {
        INFO("slot " << s);
        CHECK(swa_rows[1][s] > 0);
    }

    // Round 2: N=14 -> first kept token 11 -> page 5 (unchanged); acquire adds
    // page 7. Sliding at the container size 15 instead would free slot 5 early.
    REQUIRE(swa_rows[2].size() == 8u);
    CHECK(null_count(swa_rows[2]) == 5);
    {
        INFO("slot 5 must survive round 2: key 11 of the pending query lives there");
        CHECK(swa_rows[2][5] > 0);
    }
    for (int s = 6; s <= 7; ++s) {
        INFO("slot " << s);
        CHECK(swa_rows[2][s] > 0);
    }

    // Round 3: N=15 -> first kept token 12 -> first kept page 6.
    REQUIRE(swa_rows[3].size() == 8u);
    CHECK(null_count(swa_rows[3]) == 6);
    {
        INFO("slot 5 slides out once the query window has moved past key 11");
        CHECK(swa_rows[3][5] == 0);
    }
    for (int s = 6; s <= 7; ++s) {
        INFO("slot " << s);
        CHECK(swa_rows[3][s] > 0);
    }

    SendFinish("r1");
    PlanOnce();
    CHECK(scheduler_->AvailableLcmBlocks() == free_at_start);
}

TEST_CASE_METHOD(scheduler_test::Prepared<ThreeGroupSuite>,
                 "ThreeGroupSuite.TwoRequestsBatchedAcrossThreeGroupsNoCollision") {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();

    Submit(MakeRequestSpec("r1", /*num_pages=*/2));
    Submit(MakeRequestSpec("r2", /*num_pages=*/3, /*start=*/101));
    ExecutionPlan prefill = PlanOnce();
    const ForwardBatch* op = FindForwardBatch(prefill);
    REQUIRE(op != nullptr);
    REQUIRE(op->request_ids.size() == 2u);

    for (const char* key : {"full", "swa_small", "swa_big"}) {
        {
            INFO(key);
            REQUIRE(op->BlockTables().count(key) == 1u);
        }
        {
            INFO(key);
            CHECK(op->BlockTables().at(key).size() == 2u);
        }
    }

    std::vector<std::int32_t> every;
    for (const char* key : {"full", "swa_small", "swa_big"}) {
        auto pages = RealPages(op->BlockTables().at(key));
        every.insert(every.end(), pages.begin(), pages.end());
    }
    std::vector<std::int32_t> sorted = every;
    std::sort(sorted.begin(), sorted.end());
    {
        INFO("no physical page may be shared across requests or groups");
        CHECK(std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end());
    }

    SendForwardDone("r1", {42});
    SendForwardDone("r2", {142});
    SendFinish("r1");
    SendFinish("r2");
    PlanOnce();
    CHECK(scheduler_->AvailableLcmBlocks() == free_at_start);
}

// ---------------------------------------------------------------------------
// Mixed batch: with enable_mixed_prefill_decode a decode and a prefill share
// one SoA op; stable_partition puts prefill rows ahead of decode rows.
// ---------------------------------------------------------------------------
class MixedBatchSuite : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.prefix_granularity = 2;
        cfg.device_allocator.total_pages = 64;
        cfg.host_allocator.total_pages = 64;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.max_scheduled_tokens = 64;
        cfg.max_batch_size = 8;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.enable_l3_storage = false;
        cfg.disable_l2_cache = true;
        cfg.disable_prefix_cache = true;
        cfg.enable_mixed_prefill_decode = true;  // decode + prefill in one plan

        cfg.cache_groups = {
            MakeGroup("full", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kFull),
            MakeGroup("swa", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kSlidingWindow,
                      /*sliding_window_tokens=*/4),
        };
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<MixedBatchSuite>, "MixedBatchSuite.PrefillAndDecodeShareOnePlan") {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();

    Submit(MakeRequestSpec("r1", /*num_pages=*/2));
    PlanOnce();                   // r1 prefill
    SendForwardDone("r1", {42});  // r1 -> decode

    Submit(MakeRequestSpec("r2", /*num_pages=*/3, /*start=*/101));
    ExecutionPlan mixed = PlanOnce();
    const ForwardBatch* op = FindForwardBatch(mixed);
    REQUIRE(op != nullptr);

    REQUIRE(op->request_ids.size() == 2u);
    {
        INFO("exactly one prefill row (r2)");
        CHECK(op->NumExtends() == 1u);
    }
    {
        INFO("exactly one decode row (r1)");
        CHECK(op->decode_input_ids.size() == 1u);
    }

    {
        INFO("prefill partitioned first");
        CHECK(op->request_ids.at(0) == "r2");
    }
    {
        INFO("decode after prefill");
        CHECK(op->request_ids.at(1) == "r1");
    }

    for (const char* key : {"full", "swa"}) {
        {
            INFO(key);
            REQUIRE(op->BlockTables().count(key) == 1u);
        }
        {
            INFO(key);
            REQUIRE(op->BlockTables().at(key).size() == 2u);
        }
        auto pages = RealPages(op->BlockTables().at(key));
        std::vector<std::int32_t> sorted = pages;
        std::sort(sorted.begin(), sorted.end());
        {
            INFO(key << ": two requests must not share a physical page");
            CHECK(std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end());
        }
    }

    SendForwardDone("r1", {43});
    SendForwardDone("r2", {142});
    SendFinish("r1");
    SendFinish("r2");
    PlanOnce();
    CHECK(scheduler_->DecodingSize() == 0u);
    CHECK(scheduler_->AvailableLcmBlocks() == free_at_start);
}

// Swa eviction state is tracked independently per request, not batch-wide.
TEST_CASE_METHOD(scheduler_test::Prepared<MixedBatchSuite>,
                 "MixedBatchSuite.PerRequestSwaHoleAtDifferentDecodeDepths") {
    Submit(MakeRequestSpec("r1", /*num_pages=*/2));
    Submit(MakeRequestSpec("r2", /*num_pages=*/2, /*start=*/101));
    PlanOnce();  // both prefill together (mixed batch)
    SendForwardDone("r1", {42});
    SendForwardDone("r2", {142});

    // r1 goes well past the window (W=4 = 2 pages); r2 advances once, staying inside it.
    std::optional<ExecutionPlan> last;
    int t1 = 43, t2 = 143;
    for (int step = 0; step < 5; ++step) {
        last = PlanOnce();
        REQUIRE(FindForwardBatch(*last) != nullptr);
        SendForwardDone("r1", {t1++});
        if (step == 0) {
            SendForwardDone("r2", {t2++});  // r2 advances only once
        }
    }
    const ForwardBatch* op = FindForwardBatch(*last);
    REQUIRE(op != nullptr);

    // Row order within the op is not guaranteed.
    const auto& ids = op->request_ids;
    auto row_of = [&](const std::string& id) -> std::size_t {
        for (std::size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] == id) return i;
        }
        FAIL_CHECK("request " << id << " not in op");
        return 0;
    };

    // r2 may or may not remain in the batch; assert only on rows present.
    const auto swa = op->BlockTables().at("swa");
    const auto full = op->BlockTables().at("full");
    if (std::find(ids.begin(), ids.end(), "r1") != ids.end()) {
        std::size_t r1 = row_of("r1");
        {
            INFO("r1 drove past the window -> swa row must have a null hole");
            CHECK(std::find(swa.at(r1).begin(), swa.at(r1).end(), 0) != swa.at(r1).end());
        }
        for (std::int32_t id : full.at(r1)) {
            {
                INFO("r1 full-history row must stay hole-free");
                CHECK(id > 0);
            }
        }
    }

    SendFinish("r1");
    if (scheduler_->DecodingSize() > 0) SendFinish("r2");
    PlanOnce();
}

// ---------------------------------------------------------------------------
// prefix_granularity = 1: the batch path is not hard-wired to prefix_granularity=2.
// ---------------------------------------------------------------------------
class PrefixGranularityOneSuite : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.prefix_granularity = 1;
        cfg.device_allocator.total_pages = 64;
        cfg.host_allocator.total_pages = 64;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.max_scheduled_tokens = 64;
        cfg.max_batch_size = 8;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.enable_l3_storage = false;
        cfg.disable_l2_cache = true;
        cfg.disable_prefix_cache = true;

        cfg.cache_groups = {
            MakeGroup("full", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kFull),
            MakeGroup("swa", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kSlidingWindow,
                      /*sliding_window_tokens=*/2),
        };
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<PrefixGranularityOneSuite>,
                 "PrefixGranularityOneSuite.TokenGranularPagesSlideAndReclaim") {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();

    Submit(MakeRequestSpec("r1", /*num_pages=*/3));
    ExecutionPlan prefill = PlanOnce();
    const ForwardBatch* pop = FindForwardBatch(prefill);
    REQUIRE(pop != nullptr);
    {
        INFO("three prompt pages plus one preallocated decode page");
        CHECK(pop->BlockTables().at("full").at(0).size() == 4u);
    }

    SendForwardDone("r1", {42});

    std::optional<ExecutionPlan> last;
    int tok = 43;
    for (int i = 0; i < 4; ++i) {
        last = PlanOnce();
        REQUIRE(FindForwardBatch(*last) != nullptr);
        SendForwardDone("r1", {tok++});
    }
    const ForwardBatch* op = FindForwardBatch(*last);
    REQUIRE(op != nullptr);
    const auto full_row = op->BlockTables().at("full").at(0);
    for (std::int32_t id : full_row) {
        {
            INFO("full group hole-free at prefix_granularity=1");
            CHECK(id > 0);
        }
    }
    const auto swa = op->BlockTables().at("swa").at(0);
    {
        INFO("swa group must develop a null hole at prefix_granularity=1 too");
        CHECK(std::find(swa.begin(), swa.end(), 0) != swa.end());
    }

    SendFinish("r1");
    PlanOnce();
    CHECK(scheduler_->AvailableLcmBlocks() == free_at_start);
}

// ---------------------------------------------------------------------------
// Pool-exhaustion admission. The first-chunk gate charges prompt + decode
// reserve = groups * ceil((tokens + 1) / prefix_granularity) blocks.
// ---------------------------------------------------------------------------
class TinyPoolSuite : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.prefix_granularity = 2;
        // 11 physical pages -> 10 usable (page 0 is the null placeholder):
        // one 4-page prompt over 2 groups (8 prefill + 2 reserve) = the pool.
        cfg.device_allocator.total_pages = 11;
        cfg.host_allocator.total_pages = 11;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.max_scheduled_tokens = 64;
        cfg.max_batch_size = 8;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.enable_l3_storage = false;
        cfg.disable_l2_cache = true;
        cfg.disable_prefix_cache = true;

        cfg.cache_groups = {
            MakeGroup("full", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kFull),
            MakeGroup("swa", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kSlidingWindow,
                      /*sliding_window_tokens=*/4),
        };
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<TinyPoolSuite>,
                 "TinyPoolSuite.ExhaustedPoolDefersSecondRequestUntilFirstFinishes") {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();
    REQUIRE(free_at_start == 10);

    // r1 exact admission acquires 8 prefill + 2 reserve blocks: free 0.
    Submit(MakeRequestSpec("r1", /*num_pages=*/4));
    ExecutionPlan plan1 = PlanOnce();
    REQUIRE(FindForwardBatch(plan1) != nullptr);
    CHECK(scheduler_->AvailableLcmBlocks() == 0);

    // r2 needs 4 blocks while r1 owns the whole pool: deferred.
    Submit(MakeRequestSpec("r2", /*num_pages=*/1, /*start=*/101));
    SendForwardDone("r1", {99});
    ExecutionPlan blocked = PlanOnce();
    const ForwardBatch* blocked_op = FindForwardBatch(blocked);
    REQUIRE(blocked_op != nullptr);
    {
        INFO("only r1's reserved decode step fits this round");
        REQUIRE(blocked_op->request_ids.size() == 1u);
    }
    CHECK(blocked_op->request_ids.at(0) == "r1");
    {
        INFO("deferred r2 stays intact in the waiting set");
        CHECK(scheduler_->WaitingSize() == 1u);
    }
    // Finalize consumes the reservation and exposes two slid-out SWA parents.
    CHECK(scheduler_->AvailableLcmBlocks() == 2);

    SendForwardDone("r1", {100});
    SendFinish("r1");
    ExecutionPlan plan2 = PlanOnce();
    const ForwardBatch* op2 = FindForwardBatch(plan2);
    {
        INFO("deferred request must be schedulable after pages free up");
        REQUIRE(op2 != nullptr);
    }
    REQUIRE(op2->request_ids.size() == 1u);
    CHECK(op2->request_ids.at(0) == "r2");
    CHECK(scheduler_->WaitingSize() == 0u);

    SendForwardDone("r2", {142});
    SendFinish("r2");
    PlanOnce();
    {
        INFO("pool back to baseline after the deferred request completes");
        CHECK(scheduler_->AvailableLcmBlocks() == free_at_start);
    }
}

// ---------------------------------------------------------------------------
// Prefill-slide admission: a long chunked prompt fits ONLY because the gate
// credits the slide the chunk itself performs (BlocksFreedByAdvance).
// ---------------------------------------------------------------------------
class PrefillSlideAdmissionSuite : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.prefix_granularity = 2;
        cfg.device_allocator.total_pages = 13;
        cfg.host_allocator.total_pages = 16;  // 15 usable + the null placeholder (page 0): 12 pages + a tail per group
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.max_scheduled_tokens = 4;  // 4-token prefill chunks
        cfg.max_batch_size = 8;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.enable_l3_storage = false;
        cfg.disable_l2_cache = true;
        cfg.disable_prefix_cache = true;

        cfg.cache_groups = {
            MakeGroup("full", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kFull),
            MakeGroup("swa", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kSlidingWindow,
                      /*sliding_window_tokens=*/4),
        };
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<PrefillSlideAdmissionSuite>,
                 "PrefillSlideAdmissionSuite.LongPromptAdmittedOnlyBecausePrefillSlides") {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();
    REQUIRE(free_at_start == 12);

    // page=2, W=4, 4-token chunks: c1 charges 4 blocks (2/group), 12 -> 8;
    // c2 (slide credit 0) charges 4, acquires 4 -> free 4.
    Submit(MakeRequestSpec("r1", /*num_pages=*/6));
    ExecutionPlan c1 = PlanOnce();
    REQUIRE(FindForwardBatch(c1) != nullptr);
    REQUIRE(FindForwardBatch(c1)->request_ids.size() == 1u);
    SendForwardDone("r1");
    ExecutionPlan c2 = PlanOnce();
    REQUIRE(FindForwardBatch(c2) != nullptr);
    REQUIRE(FindForwardBatch(c2)->request_ids.size() == 1u);
    REQUIRE(scheduler_->AvailableLcmBlocks() == 4);
    SendForwardDone("r1");

    // c3 gate: chunk + reserve = 3 blocks/group = 6 vs raw free 4; the pending
    // slide at N=8 frees the 2 swa pages below token 5 -> 4 + 2 = 6, admitted.
    ExecutionPlan c3 = PlanOnce();
    const ForwardBatch* c3op = FindForwardBatch(c3);
    REQUIRE(c3op != nullptr);
    {
        INFO("final chunk must be admitted via the prefill slide credit");
        REQUIRE(c3op->request_ids.size() == 1u);
    }
    // Op balance: punch 2, acquire 2/group plus 1 reserved/group -> exact fit.
    CHECK(scheduler_->AvailableLcmBlocks() == 0);

    // Decode transition: gate needs 2, finalize-slide credit at N=12 gives 2.
    SendForwardDone("r1", {99});
    ExecutionPlan decode = PlanOnce();
    REQUIRE(FindForwardBatch(decode) != nullptr);
    REQUIRE(FindForwardBatch(decode)->request_ids.size() == 1u);
    CHECK(scheduler_->DecodingSize() == 1u);
    CHECK(scheduler_->AvailableLcmBlocks() == 2);

    SendForwardDone("r1", {100});
    SendFinish("r1");
    PlanOnce();
    CHECK(scheduler_->AvailableLcmBlocks() == free_at_start);
}

TEST_CASE_METHOD(scheduler_test::Prepared<PrefillSlideAdmissionSuite>,
                 "PrefillSlideAdmissionSuite.InFlightStorePinsItsSourcesUntilAck") {
    // Sink ON over the LongPromptAdmittedOnlyBecausePrefillSlides math: 12
    // usable pages for r1, c1+c2 charge 8, c3 needs 6 = free 4 + slide credit
    // 2. An ordinary store ticket pins its device sources until the ACK, so the
    // slid SWA pages op1 is copying are not evictable yet: c3 waits one round
    // for the ACK -- and waits, rather than retracting anyone (least of all
    // itself) for capacity that the ACK is about to return.
    //
    // Pages are published, and so streamed, only with prefix caching, whose
    // per-request tail handover and copy-in reserve make r1 need a 17-page
    // device pool. A one-page bystander's stores, never acknowledged, keep the
    // 4 pages beyond r1's 12 pinned throughout.
    config_.disable_prefix_cache = false;
    config_.disable_l2_cache = false;
    config_.device_allocator.total_pages = 17;
    for (CacheGroupConfig& group : config_.cache_groups) {
        group.total_pages = config_.device_allocator.total_pages;
    }
    SetTestSnapshotPool(config_);
    // r1's 12 streamed pages and its finish-time tail in both groups, beside
    // the bystander's 4 pages in flight.
    config_.host_allocator.total_pages = 19;
    config_.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
    Submit(MakeRequestSpec("bystander", /*num_pages=*/1, /*start=*/501));
    PlanOnce();
    SendForwardDone("bystander", {7});
    PlanOnce();  // its first decode streams its prompt page
    SendForwardDone("bystander", {8});
    SendFinish("bystander");
    PlanOnce();  // its finish streams its tail
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();
    REQUIRE(free_at_start == 12);

    Submit(MakeRequestSpec("r1", /*num_pages=*/6));
    ExecutionPlan c1 = PlanOnce();
    REQUIRE(FindForwardBatch(c1) != nullptr);
    REQUIRE(FindForwardBatch(c1)->request_ids.size() == 1u);
    SendForwardDone("r1");

    ExecutionPlan c2 = PlanOnce();  // registers pages 0,1 both groups: streaming op1
    REQUIRE(FindForwardBatch(c2) != nullptr);
    REQUIRE(FindForwardBatch(c2)->request_ids.size() == 1u);
    auto wb1 = ExtractCacheOpsOfKind<WriteBackBatch>(c2);
    REQUIRE(wb1.size() == 1u);
    const auto op1 = std::get<WriteBackBatch>(wb1.front());
    REQUIRE(op1.op_ids.size() == 1u);
    {
        INFO("the first completed Full+SWA pages stream together");
        CHECK(op1.src_pages.at(0).size() == 4u);
    }
    {
        INFO("an ordinary publication pins its sources");
        CHECK(op1.source_pinned == std::vector<bool>{true});
    }
    REQUIRE(scheduler_->AvailableLcmBlocks() == 4);
    SendForwardDone("r1");

    ExecutionPlan stalled = PlanOnce();  // slide credit 2 is pinned by op1: c3 cannot admit yet
    const ForwardBatch* stalled_forward = FindForwardBatch(stalled);
    {
        INFO("an in-flight pinned store holds the slid pages until the ACK");
        REQUIRE((stalled_forward == nullptr || stalled_forward->request_ids.empty()));
    }
    {
        INFO("a retraction would have emitted a snapshot store; the pinned store defers retraction instead");
        CHECK(ExtractCacheOpsOfKind<WriteBackBatch>(stalled).empty());
    }
    {
        INFO("the prefill keeps its place; nothing was retracted");
        CHECK(scheduler_->WaitingSize() == 0u);
    }
    CHECK(scheduler_->PrefillSize() == 1u);

    SendWriteBackDone(op1.op_ids.at(0));
    CHECK(scheduler_->HostPoolCachedBlocks() == 4);

    ExecutionPlan c3 = PlanOnce();  // the ACK released the pins: slide credit 2 -> admitted; emits op2
    REQUIRE(FindForwardBatch(c3) != nullptr);
    {
        INFO("the ACK returns the slid pages; c3 admits");
        REQUIRE(FindForwardBatch(c3)->request_ids.size() == 1u);
    }
    auto wb2 = ExtractCacheOpsOfKind<WriteBackBatch>(c3);
    REQUIRE(wb2.size() == 1u);
    const auto op2 = std::get<WriteBackBatch>(wb2.front());
    CHECK(scheduler_->AvailableLcmBlocks() == 0);

    SendForwardDone("r1", {99});
    ExecutionPlan decode = PlanOnce();  // last prefill pages stream on PrefillDone
    REQUIRE(FindForwardBatch(decode) != nullptr);
    REQUIRE(FindForwardBatch(decode)->request_ids.size() == 1u);
    CHECK(scheduler_->DecodingSize() == 1u);
    auto wb3 = ExtractCacheOpsOfKind<WriteBackBatch>(decode);
    REQUIRE(wb3.size() == 1u);
    const auto op3 = std::get<WriteBackBatch>(wb3.front());

    SendForwardDone("r1", {100});
    SendFinish("r1");
    ExecutionPlan finish = PlanOnce();  // the partial page at token 13 streams as a tail (full + swa)
    auto wb4 = ExtractCacheOpsOfKind<WriteBackBatch>(finish);
    REQUIRE(wb4.size() == 1u);
    const auto op4 = std::get<WriteBackBatch>(wb4.front());
    CHECK(op4.src_pages.at(0).size() == 2u);
    {
        INFO("op2/op3/op4 still pin their sources: the pool does not balance before their ACKs");
        CHECK(scheduler_->AvailableLcmBlocks() < free_at_start);
    }
    SendWriteBackDone(op2.op_ids.at(0));
    SendWriteBackDone(op3.op_ids.at(0));
    SendWriteBackDone(op4.op_ids.at(0));
    CHECK(scheduler_->HostPoolCachedBlocks() == 14);
    {
        INFO("the ACKs return every pinned source");
        CHECK(scheduler_->AvailableLcmBlocks() == free_at_start);
    }
}

// Pool 17 -> 16 usable: swa at full prompt length would need 10+10+2 = 22
// (infeasible); the plateau ceil((chunk+W-1)/P) = ceil(7/2) = 4 keeps the peak
// at full 10 + swa 4 + reserve 2 = 16 (exact fit) -- the batch-swa-alloc contract.
class PrefillPlateauSuite : public PrefillSlideAdmissionSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = PrefillSlideAdmissionSuite::MakeConfig();
        cfg.device_allocator.total_pages = 17;
        cfg.host_allocator.total_pages = 17;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<PrefillPlateauSuite>,
                 "PrefillPlateauSuite.SwaWorkingSetPlateausWhileFullGrowsToPromptLength") {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();
    REQUIRE(free_at_start == 16);

    Submit(MakeRequestSpec("r1", /*num_pages=*/10));  // 20 tokens, 5 chunks of 4
    std::size_t swa_peak = 0;
    std::size_t full_last = 0;
    for (std::int32_t chunk = 0; chunk < 5; ++chunk) {
        if (chunk > 0) {
            SendForwardDone("r1");  // the previous chunk landed: KV only
        }
        ExecutionPlan plan = PlanOnce();
        const ForwardBatch* op = FindForwardBatch(plan);
        {
            INFO("chunk " << chunk);
            REQUIRE(op != nullptr);
        }
        {
            INFO("chunk " << chunk << " must be admitted");
            REQUIRE(op->request_ids.size() == 1u);
        }
        const std::size_t swa_real = RealPages(op->BlockTables().at("swa")).size();
        const std::size_t full_real = RealPages(op->BlockTables().at("full")).size();
        {
            INFO("swa exceeded its four-page window plus decode reserve at chunk " << chunk);
            CHECK(swa_real <= 5u);
        }
        {
            INFO("full group must grow monotonically, chunk " << chunk);
            CHECK(full_real >= full_last);
        }
        swa_peak = std::max(swa_peak, swa_real);
        full_last = full_real;
    }
    {
        INFO("the four-page window plus decode reserve must be reached");
        CHECK(swa_peak == 5u);
    }
    {
        INFO("ten prompt pages plus one preallocated decode page");
        CHECK(full_last == 11u);
    }

    SendForwardDone("r1", {99});
    ExecutionPlan decode = PlanOnce();
    REQUIRE(FindForwardBatch(decode) != nullptr);
    CHECK(scheduler_->DecodingSize() == 1u);

    SendForwardDone("r1", {100});
    SendFinish("r1");
    PlanOnce();
    CHECK(scheduler_->AvailableLcmBlocks() == free_at_start);
}

// ---------------------------------------------------------------------------
// Capacity blocking: once no work or result is in flight, the scheduler
// immediately retracts the largest running request.
// ---------------------------------------------------------------------------
class CapacityBlockSuite : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.prefix_granularity = 2;
        // 13 physical pages -> 12 usable: two 2-page prompts charge
        // 2*ceil(5/2) = 6 blocks each at admission = exactly the pool.
        cfg.device_allocator.total_pages = 13;
        cfg.host_allocator.total_pages = 14;  // 13 usable + the null placeholder (page 0)
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.max_scheduled_tokens = 64;
        cfg.max_batch_size = 8;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.enable_l3_storage = false;
        cfg.disable_l2_cache = true;
        cfg.disable_prefix_cache = true;

        cfg.cache_groups = {
            MakeGroup("full_a", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kFull),
            MakeGroup("full_b", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kFull),
        };
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

// Same pool arithmetic as CapacityBlockSuite, with the prefix cache live so
// that page publication is observable through a later request's hit length.
class CapacityBlockPrefixCacheSuite : public CapacityBlockSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = CapacityBlockSuite::MakeConfig();
        cfg.disable_prefix_cache = false;
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<CapacityBlockPrefixCacheSuite>,
                 "CapacityBlockPrefixCacheSuite.FailedAdmissionLeavesCacheProgressUncommitted") {
    // A decode round advances the request's prefix-hash chain for the page
    // its last step completed and asks admission to publish that page. When
    // admission fails for capacity, NOTHING of that may stick: the retry must
    // see the same page as still-unpublished, or it silently never enters the
    // prefix cache. Resources and progress land when admission succeeds --
    // never before.
    Submit(MakeRequestSpec("r1", /*num_pages=*/2));  // tokens 1..4
    Submit(MakeRequestSpec("r2", /*num_pages=*/2, /*start=*/101));
    PlanOnce();
    SendForwardDone("r1", {42});
    SendForwardDone("r2", {142});
    PlanOnce();  // r1 = [1 2 3 4 42]: publishes pages 0,1
    SendForwardDone("r1", {43});
    SendForwardDone("r2", {143});
    PlanOnce();  // r1 = [1 2 3 4 42 43]
    SendForwardDone("r1", {44});
    // r1 = [1 2 3 4 42 43 44]: page 2 ([42 43]) is complete and due for
    // publication -- but the pool is full and r2's result is still out, so
    // r1's decode admission fails and the round stays quiet.
    ExecutionPlan quiet = PlanOnce();
    REQUIRE(FindForwardBatch(quiet)->request_ids.empty());

    // r2 leaves; r1's retried decode admission now succeeds and publishes
    // page 2 as part of the same admission.
    SendForwardDone("r2", {144});
    SendFinish("r2");
    ExecutionPlan resumed = PlanOnce();
    REQUIRE(FindForwardBatch(resumed)->request_ids == std::vector<std::string>{"r1"});
    SendForwardDone("r1", {45});
    SendFinish("r1");
    PlanOnce();

    // A prompt sharing r1's first six tokens must hit all three pages.
    Submit(RequestSpec{.request_id = "r3", .tokens = {1, 2, 3, 4, 42, 43, 7}});
    ExecutionPlan hit = PlanOnce();
    const ForwardBatch* op = FindForwardBatch(hit);
    REQUIRE(op->request_ids == std::vector<std::string>{"r3"});
    {
        INFO("page 2 was never published: the failed admission's progress leaked into the request");
        CHECK(op->extend_prefix_lens.at(0) == 6);
    }
}

class AllocationRetrySuite : public CapacityBlockSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = CapacityBlockSuite::MakeConfig();
        // A group allocates every two tokens, while prefix progress advances
        // every four. This leaves an allocation-only decode admission between
        // prefix publication boundaries.
        cfg.prefix_granularity = 4;
        cfg.overlap_schedule_depth = 0;
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<AllocationRetrySuite>,
                 "AllocationRetrySuite.DecodeAllocationFailureRetriesWithoutPublishingACompletedPage") {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();
    REQUIRE(free_at_start == 12);
    Submit(MakeRequestSpec("r1", /*num_pages=*/1));
    Submit(MakeRequestSpec("r2", /*num_pages=*/1, /*start=*/101));
    const ExecutionPlan prefill = PlanOnce();
    const ForwardBatch* prefills = FindForwardBatch(prefill);
    REQUIRE(prefills != nullptr);
    REQUIRE(prefills->request_ids == (std::vector<std::string>{"r1", "r2"}));
    SendForwardDone("r1", {42});
    SendForwardDone("r2", {142});

    // Both requests consume their prepaid decode slot. r1 lands at token 6,
    // where two-token cache groups need another block but the four-token
    // prefix hash chain has no newly completed page.
    const ExecutionPlan first_decode = PlanOnce();
    REQUIRE(FindForwardBatch(first_decode) != nullptr);
    CHECK(FindForwardBatch(first_decode)->request_ids == (std::vector<std::string>{"r1", "r2"}));
    SendForwardDone("r1", {43});
    SendForwardDone("r2", {143});
    const ExecutionPlan second_decode = PlanOnce();
    REQUIRE(FindForwardBatch(second_decode)->request_ids == (std::vector<std::string>{"r1", "r2"}));
    SendForwardDone("r1", {44});
    const ExecutionPlan blocked = PlanOnce();
    const ForwardBatch* blocked_batch = FindForwardBatch(blocked);
    CHECK((blocked_batch == nullptr ||
           std::ranges::find(blocked_batch->request_ids, "r1") == blocked_batch->request_ids.end()));

    // Once r2 leaves, r1 retries the same non-publication allocation and gets
    // the new page; its row has grown from the prompt plus reserve to include
    // the page needed for the next decode.
    SendForwardDone("r2", {144});
    SendFinish("r2");
    const ExecutionPlan retried = PlanOnce();
    const ForwardBatch* retry_batch = FindForwardBatch(retried);
    REQUIRE(retry_batch != nullptr);
    REQUIRE(retry_batch->request_ids == (std::vector<std::string>{"r1"}));
    CHECK(retry_batch->BlockTables().at("full_a").at(0).size() > 3u);
    CHECK(retry_batch->BlockTables().at("full_b").at(0).size() > 3u);
    SendForwardDone("r1", {44});
    SendFinish("r1");
    PlanOnce();
    CHECK(scheduler_->AvailableLcmBlocks() == free_at_start);
}

TEST_CASE_METHOD(scheduler_test::Prepared<CapacityBlockSuite>,
                 "CapacityBlockSuite.AllBusyResidentsWaitUntilTheirResultsLand") {
    Submit(MakeRequestSpec("r1", 2));
    Submit(MakeRequestSpec("r2", 2, 101));
    PlanOnce();
    SendForwardDone("r1", {42});
    SendForwardDone("r2", {142});
    PlanOnce();
    SendForwardDone("r1", {43});
    SendForwardDone("r2", {143});
    PlanOnce();
    REQUIRE(scheduler_->AvailableLcmBlocks() == 0);
    Submit(MakeRequestSpec("waiting", 1, 201));
    const ExecutionPlan waiting = PlanOnce();
    CHECK(waiting.aborts.empty());
    CHECK(FindSnapshotStore(waiting) == nullptr);
    CHECK(scheduler_->RetractedSize() == 0u);
    CHECK(scheduler_->DecodingSize() == 2u);
    CHECK(scheduler_->AvailableLcmBlocks() == 0);

    SendForwardDone("r1", {44});
    SendForwardDone("r2", {144});
    const ExecutionPlan resumed = PlanOnce();
    const SnapshotStoreBatch* store = FindSnapshotStore(resumed);
    REQUIRE(store != nullptr);
    CHECK(store->request_ids == std::vector<std::string>{"r1"});
    CHECK(resumed.aborts.empty());
    CHECK(scheduler_->RetractedSize() == 1u);
}

TEST_CASE_METHOD(scheduler_test::Prepared<CapacityBlockSuite>,
                 "CapacityBlockSuite.RetractsLargestRunningRequestImmediately") {
    REQUIRE(scheduler_->AvailableLcmBlocks() == 12);

    // Round 1: both exact admissions include physical decode reservations.
    Submit(MakeRequestSpec("r1", /*num_pages=*/2));
    Submit(MakeRequestSpec("r2", /*num_pages=*/2, /*start=*/101));
    ExecutionPlan prefill = PlanOnce();
    const ForwardBatch* op1 = FindForwardBatch(prefill);
    REQUIRE(op1 != nullptr);
    REQUIRE(op1->request_ids.size() == 2u);
    CHECK(scheduler_->AvailableLcmBlocks() == 0);
    SendForwardDone("r1", {42});
    SendForwardDone("r2", {142});

    // Round 2: both decode transitions consume their 2-block reservations.
    ExecutionPlan round2 = PlanOnce();
    const ForwardBatch* op2 = FindForwardBatch(round2);
    REQUIRE(op2 != nullptr);
    REQUIRE(op2->request_ids.size() == 2u);
    CHECK(scheduler_->AvailableLcmBlocks() == 0);
    SendForwardDone("r1", {43});
    SendForwardDone("r2", {143});

    // Round 3: both next steps fit their tail pages (0 fresh blocks).
    ExecutionPlan round3 = PlanOnce();
    const ForwardBatch* op3 = FindForwardBatch(round3);
    REQUIRE(op3 != nullptr);
    REQUIRE(op3->request_ids.size() == 2u);

    // A blocked round with r2's decode result STILL IN FLIGHT must stay quiet.
    SendForwardDone("r1", {44});
    ExecutionPlan quiet = PlanOnce();
    const ForwardBatch* quiet_op = FindForwardBatch(quiet);
    REQUIRE(quiet_op != nullptr);
    CHECK(quiet_op->request_ids.empty());

    // Nothing is in flight now, so this blocked round retracts immediately.
    // r1 and r2 tie at 2 generated tokens; deterministic candidate order
    // picks r1, and r1 being the blocker itself, its pages serve the other
    // blocked decode, r2, in the same round.
    SendForwardDone("r2", {144});
    ExecutionPlan retract_round = PlanOnce();
    const ForwardBatch* retract_op = FindForwardBatch(retract_round);
    REQUIRE(retract_op != nullptr);
    CHECK(retract_op->request_ids == std::vector<std::string>{"r2"});
    {
        INFO("r1's 3 pages x 2 groups return; r2 takes a page pair");
        CHECK(scheduler_->AvailableLcmBlocks() == 6 - 2);
    }
    {
        INFO("r1 is suspended with its image");
        CHECK(scheduler_->WaitingSize() == 1u);
    }
    CHECK(scheduler_->DecodingSize() == 1u);
    CHECK(scheduler_->RetractedSize() == 1u);
    // No Host cache: the whole image (6 computed tokens = 3 pages x 2 groups)
    // goes to the snapshot pool; the store rides beside the empty batch.
    const SnapshotStoreBatch* store = FindSnapshotStore(retract_round);
    REQUIRE(store != nullptr);
    REQUIRE(store->request_ids == std::vector<std::string>{"r1"});
    CHECK(store->src_pages.at(0).size() == 6u);
    CHECK(ExtractCacheOpsOfKind<WriteBackBatch>(retract_round).empty());
    CHECK(scheduler_->SnapshotPoolFreeBlocks() == 12 - 6);

    // The remaining request keeps decoding on the released pages. r1's image
    // has not been acknowledged, so no restore is attempted yet.
    SendForwardDone("r2", {145});
    ExecutionPlan resumed = PlanOnce();
    const ForwardBatch* resumed_op = FindForwardBatch(resumed);
    REQUIRE(resumed_op != nullptr);
    REQUIRE(resumed_op->request_ids == std::vector<std::string>{"r2"});
    CHECK(FindRestore(resumed) == nullptr);
    AckImageStores(retract_round);
    SendForwardDone("r2", {146});
    SendFinish("r2");

    // With r2 reaped, r1 is restored: a cache op beside an empty batch, no
    // prefill of any kind, and the prompt window untouched.
    ExecutionPlan readmit = PlanOnce();
    REQUIRE(FindForwardBatch(readmit)->request_ids.empty());
    const SnapshotRestoreBatch* restore = FindRestore(readmit);
    REQUIRE(restore != nullptr);
    REQUIRE(restore->request_ids == std::vector<std::string>{"r1"});
    CHECK(restore->src_pages.at(0).size() == 6u);
    {
        INFO("Restoring until the ACK");
        CHECK(scheduler_->WaitingSize() == 1u);
    }
    CHECK(scheduler_->DecodingSize() == 0u);
    AckRestores(readmit);
    {
        INFO("a decoding victim resumes Decoding");
        CHECK(scheduler_->DecodingSize() == 1u);
    }
    {
        INFO("the image is released once copied back");
        CHECK(scheduler_->SnapshotPoolFreeBlocks() == 12);
    }
    CHECK(scheduler_->RequestTokenSize("r1") == 7);

    ExecutionPlan decode = PlanOnce();
    const ForwardBatch* decode_op = FindForwardBatch(decode);
    REQUIRE(decode_op != nullptr);
    REQUIRE(decode_op->request_ids == std::vector<std::string>{"r1"});
    {
        INFO("no recovery prefill: the next step is an ordinary decode");
        CHECK(decode_op->NumExtends() == 0u);
    }
    {
        INFO("nothing was rebased");
        CHECK(decode_op->prefill_lengths.at(0) == 4);
    }
    SendForwardDone("r1", {45});
    SendFinish("r1");
    PlanOnce();
    CHECK(scheduler_->AvailableLcmBlocks() == 12);
}

class ConsumedHeadroomRetractionSuite : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.prefix_granularity = 4096;
        // Four usable blocks: each request initially holds one prompt block
        // and one 4096-token headroom block, exactly filling the pool.
        cfg.device_allocator.total_pages = 5;
        cfg.host_allocator.total_pages = 0;
        cfg.max_scheduled_tokens = 8192;
        cfg.max_batch_size = 2;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.decode_input_tokens = 1024;
        cfg.enable_l3_storage = false;
        cfg.disable_l2_cache = true;
        cfg.disable_prefix_cache = true;
        cfg.cache_groups = {
            MakeGroup("full", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kFull),
        };
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<ConsumedHeadroomRetractionSuite>,
                 "ConsumedHeadroomRetractionSuite.ConsumedPartialHeadroomDoesNotDisableRetraction") {
    RequestSpec first = MakeRequestSpec("a", /*num_pages=*/1, /*start=*/1);
    first.max_new_tokens = 6000;
    RequestSpec second = MakeRequestSpec("b", /*num_pages=*/1, /*start=*/5000);
    second.max_new_tokens = 6000;
    Submit({first, second});

    const ExecutionPlan prefill_plan = PlanOnce();
    const ForwardBatch* prefill = FindForwardBatch(prefill_plan);
    REQUIRE(prefill != nullptr);
    REQUIRE(prefill->request_ids == (std::vector<std::string>{"a", "b"}));
    REQUIRE(scheduler_->AvailableLcmBlocks() == 0);
    SendForwardDone("a", {42});
    SendForwardDone("b", {43});

    const std::vector<std::int32_t> decode_result(1024, 7);
    // Each decode also holds the next 1024-token verify window, so three rounds fill the headroom block.
    for (std::int32_t round = 0; round < 3; ++round) {
        const ExecutionPlan decode_plan = PlanOnce();
        const ForwardBatch* decode = FindForwardBatch(decode_plan);
        {
            INFO("decode round " << round);
            REQUIRE(decode != nullptr);
        }
        {
            INFO("decode round " << round);
            REQUIRE(decode->request_ids == (std::vector<std::string>{"a", "b"}));
        }
        SendForwardDone("a", decode_result);
        SendForwardDone("b", decode_result);
    }

    // Both requests have consumed their partial 4096-token admission
    // headroom and now need another block. Their shorter remaining budgets
    // must not retroactively turn that spent headroom into a full-generation
    // reserve, or chooseVictim finds nobody and this state never changes.
    const ExecutionPlan blocked_plan = PlanOnce();
    const ForwardBatch* blocked = FindForwardBatch(blocked_plan);
    REQUIRE(blocked != nullptr);
    {
        INFO("a's pages serve b's blocked decode");
        CHECK(blocked->request_ids == std::vector<std::string>{"b"});
    }
    CHECK(scheduler_->WaitingSize() == 1u);
    CHECK(scheduler_->DecodingSize() == 1u);
    {
        INFO("a's two blocks freed, b took one");
        CHECK(scheduler_->AvailableLcmBlocks() == 1);
    }

    AckImageStores(blocked_plan);
    SendForwardDone("b", decode_result);
    SendFinish("b");
    // "a" is restored -- its computed tokens come back by copy, not by a
    // prefill -- and resumes decoding.
    const ExecutionPlan readmit_plan = PlanOnce();
    REQUIRE(FindForwardBatch(readmit_plan)->request_ids.empty());
    const SnapshotRestoreBatch* restore = FindRestore(readmit_plan);
    REQUIRE(restore != nullptr);
    REQUIRE(restore->request_ids == std::vector<std::string>{"a"});
    {
        INFO("two 4096-token pages hold the computed tokens");
        CHECK(restore->src_pages.at(0).size() == 2u);
    }
    AckRestores(readmit_plan);
    const ExecutionPlan decode_plan = PlanOnce();
    const ForwardBatch* decode = FindForwardBatch(decode_plan);
    REQUIRE(decode != nullptr);
    REQUIRE(decode->request_ids == std::vector<std::string>{"a"});
    CHECK(decode->NumExtends() == 0u);
    SendForwardDone("a", {44});
    SendFinish("a");
    PlanOnce();
    CHECK(scheduler_->WaitingSize() == 0u);
    CHECK(scheduler_->DecodingSize() == 0u);
    CHECK(scheduler_->AvailableLcmBlocks() == 4);
}

class ScheduledVictimRetractionSuite : public ConsumedHeadroomRetractionSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = ConsumedHeadroomRetractionSuite::MakeConfig();
        // Seven usable blocks: three requests hold a prompt block and a
        // 4096-token headroom block each, and one block is free.
        cfg.device_allocator.total_pages = 8;
        cfg.max_scheduled_tokens = 16384;
        cfg.max_batch_size = 4;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.cache_groups = {
            MakeGroup("full", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kFull),
        };
        SetTestSnapshotPool(cfg);
        return cfg;
    }

    static RequestSpec LongRequest(RequestSpec spec) {
        spec.max_new_tokens = 12000;
        return spec;
    }

    // One plan prefills every submitted request, then `rounds` plans decode
    // all of them, each step accepting 1024 tokens -- three rounds spend a
    // 4096-token headroom block.
    void PrefillAndDecode(const std::vector<std::string>& ids, std::int32_t rounds) {
        const ExecutionPlan prefill_plan = PlanOnce();
        const ForwardBatch* prefill = FindForwardBatch(prefill_plan);
        REQUIRE(prefill != nullptr);
        REQUIRE(prefill->request_ids == ids);
        for (const std::string& id : ids) {
            SendForwardDone(id, {42});
        }
        for (std::int32_t round = 0; round < rounds; ++round) {
            const ExecutionPlan decode_plan = PlanOnce();
            const ForwardBatch* decode = FindForwardBatch(decode_plan);
            {
                INFO("decode round " << round);
                REQUIRE(decode != nullptr);
            }
            {
                INFO("decode round " << round);
                REQUIRE(decode->request_ids == ids);
            }
            for (const std::string& id : ids) {
                SendForwardDone(id, kDecodeStep);
            }
        }
    }

    const std::vector<std::int32_t> kDecodeStep = std::vector<std::int32_t>(1024, 7);
};

TEST_CASE_METHOD(scheduler_test::Prepared<ScheduledVictimRetractionSuite>,
                 "ScheduledVictimRetractionSuite.RequestScheduledThisRoundDoesNotStallTheBlockedDecodes") {
    Submit({LongRequest(MakeRequestSpec("a", /*num_pages=*/1, /*start=*/1)),
            LongRequest(MakeRequestSpec("b", /*num_pages=*/1, /*start=*/5000)),
            LongRequest(MakeRequestSpec("c", /*num_pages=*/1, /*start=*/10000))});
    PrefillAndDecode({"a", "b", "c"}, /*rounds=*/3);
    REQUIRE(scheduler_->AvailableLcmBlocks() == 1);

    // All three have spent their headroom block. The oldest takes the free
    // block and is the largest resident -- the top-ranked victim -- but this
    // round has just scheduled it, so it is not offered: waiting for it to
    // quiesce would idle b and c for as long as its new block lasts. One of
    // the blocked two gives way to the other instead; they tie on everything
    // the ranking weighs, so either may.
    const ExecutionPlan blocked_plan = PlanOnce();
    CHECK(scheduler_->RetractedSize() == 1u);
    const SnapshotStoreBatch* store = FindSnapshotStore(blocked_plan);
    REQUIRE(store != nullptr);
    REQUIRE(store->request_ids.size() == 1u);
    const std::string victim = store->request_ids.front();
    {
        INFO(victim);
        REQUIRE((victim == "b" || victim == "c"));
    }
    const ForwardBatch* blocked = FindForwardBatch(blocked_plan);
    REQUIRE(blocked != nullptr);
    CHECK(blocked->request_ids == ((std::vector<std::string>{"a", victim == "b" ? "c" : "b"})));
}

// The debug knob arms the oldest decode at plan 5. Its forward is still out
// there, so it sits the round out: marked scheduled, with nothing dispatched.
class ForcedScheduledVictimSuite : public ScheduledVictimRetractionSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = ScheduledVictimRetractionSuite::MakeConfig();
        // Ten usable blocks: a holds two prompt blocks and a headroom block,
        // b, c and d a prompt block and a headroom block each, and one block
        // is free.
        cfg.device_allocator.total_pages = 11;
        cfg.max_scheduled_tokens = 32768;
        cfg.cache_groups = {
            MakeGroup("full", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kFull),
        };
        SetTestSnapshotPool(cfg);
        cfg.debug_force_retraction_interval = 5;
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<ForcedScheduledVictimSuite>,
                 "ForcedScheduledVictimSuite.AForcedVictimSittingTheRoundOutIsStillOfferedAndWaitedFor") {
    Submit({LongRequest(MakeRequestSpec("a", /*num_pages=*/2, /*start=*/1)),
            LongRequest(MakeRequestSpec("b", /*num_pages=*/1, /*start=*/10000)),
            LongRequest(MakeRequestSpec("c", /*num_pages=*/1, /*start=*/15000)),
            LongRequest(MakeRequestSpec("d", /*num_pages=*/1, /*start=*/20000))});
    PrefillAndDecode({"a", "b", "c", "d"}, /*rounds=*/2);
    // The third decode round (plan 4) spends every headroom block; a's result
    // stays out.
    const ExecutionPlan last_decode_plan = PlanOnce();
    const ForwardBatch* last_decode = FindForwardBatch(last_decode_plan);
    REQUIRE(last_decode != nullptr);
    REQUIRE(last_decode->request_ids == (std::vector<std::string>{"a", "b", "c", "d"}));
    for (const char* id : {"b", "c", "d"}) {
        SendForwardDone(id, kDecodeStep);
    }
    REQUIRE(scheduler_->AvailableLcmBlocks() == 1);

    // Plan 5 arms a, which sits the round out while its forward lands. b takes
    // the free block; c and d block. a holds the most blocks, so it is the
    // top-ranked victim, and it stays offered although the round marked it
    // scheduled: retraction waits for its forward rather than retracting c or
    // d.
    const ExecutionPlan blocked_plan = PlanOnce();
    CHECK(scheduler_->RetractedSize() == 0u);
    CHECK(FindSnapshotStore(blocked_plan) == nullptr);
    const ForwardBatch* blocked = FindForwardBatch(blocked_plan);
    REQUIRE(blocked != nullptr);
    CHECK(blocked->request_ids == std::vector<std::string>{"b"});
    SendForwardDone("a", kDecodeStep);
    SendForwardDone("b", kDecodeStep);

    // a has quiesced: the knob retracts it, and its blocks reach c and d.
    const ExecutionPlan retract_plan = PlanOnce();
    const SnapshotStoreBatch* store = FindSnapshotStore(retract_plan);
    REQUIRE(store != nullptr);
    CHECK(store->request_ids == std::vector<std::string>{"a"});
    const ForwardBatch* resumed = FindForwardBatch(retract_plan);
    REQUIRE(resumed != nullptr);
    CHECK(resumed->request_ids == (std::vector<std::string>{"b", "c", "d"}));
}

// A two-page snapshot pool: room for the image of a request holding two
// blocks, not for one holding three.
class ScheduledVictimSmallPoolSuite : public ScheduledVictimRetractionSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = ScheduledVictimRetractionSuite::MakeConfig();
        // Eleven usable blocks: a holds a prompt block and a headroom block,
        // b and d two prompt blocks and a headroom block each, c (admitted
        // later) takes two of the three left, and one stays free.
        cfg.device_allocator.total_pages = 12;
        cfg.max_scheduled_tokens = 32768;
        cfg.cache_groups = {
            MakeGroup("full", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kFull),
        };
        cfg.snapshot_allocator.total_pages = 3;  // the null page and two
        cfg.max_retracted_requests = 4;
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<ScheduledVictimSmallPoolSuite>,
                 "ScheduledVictimSmallPoolSuite.AScheduledResidentWhoseImageFitsIsNotChosenOverTheBlockedOnes") {
    Submit({LongRequest(MakeRequestSpec("a", /*num_pages=*/1, /*start=*/1)),
            LongRequest(MakeRequestSpec("b", /*num_pages=*/2, /*start=*/5000)),
            LongRequest(MakeRequestSpec("d", /*num_pages=*/2, /*start=*/15000))});
    PrefillAndDecode({"a", "b", "d"}, /*rounds=*/3);
    Submit({LongRequest(MakeRequestSpec("c", /*num_pages=*/1, /*start=*/10000))});
    const ExecutionPlan admit_plan = PlanOnce();
    const ForwardBatch* admitted = FindForwardBatch(admit_plan);
    REQUIRE(admitted != nullptr);
    REQUIRE(admitted->request_ids == std::vector<std::string>{"c"});
    REQUIRE(scheduler_->AvailableLcmBlocks() == 1);
    SendForwardDone("c", {42});

    // a takes the free block, c runs on its fresh headroom, b and d block.
    // Neither blocked image fits the pool (three blocks each); c's would (two
    // blocks), but this round has scheduled c, so it is not offered -- an
    // image of c could not be taken before the round runs, and the round
    // after schedules c again. The abort tier takes d, the newest offered
    // resident, and b runs on its blocks.
    const ExecutionPlan blocked_plan = PlanOnce();
    REQUIRE(blocked_plan.aborts.size() == 1u);
    CHECK(blocked_plan.aborts.front().request_id == "d");
    CHECK(blocked_plan.aborts.front().reason == AbortReason::kImageDoesNotFit);
    CHECK(scheduler_->RetractedSize() == 0u);
    const ForwardBatch* blocked = FindForwardBatch(blocked_plan);
    REQUIRE(blocked != nullptr);
    CHECK(blocked->request_ids == (std::vector<std::string>{"a", "c", "b"}));
}

// No snapshot pool: no image ever fits, so a capacity block always ends in the
// abort tier.
class ScheduledVictimNoPoolSuite : public ScheduledVictimRetractionSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = ScheduledVictimRetractionSuite::MakeConfig();
        // Nine usable blocks: three requests hold a prompt block and a
        // headroom block each, a fourth takes two of the three left.
        cfg.device_allocator.total_pages = 10;
        cfg.cache_groups = {
            MakeGroup("full", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kFull),
        };
        cfg.snapshot_allocator.total_pages = 1;  // the null page only
        cfg.max_retracted_requests = 0;
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<ScheduledVictimNoPoolSuite>,
                 "ScheduledVictimNoPoolSuite.TheAbortTierTakesTheNewestResidentWhosePagesCanFreeThisRound") {
    Submit({LongRequest(MakeRequestSpec("a", /*num_pages=*/1, /*start=*/1)),
            LongRequest(MakeRequestSpec("b", /*num_pages=*/1, /*start=*/5000)),
            LongRequest(MakeRequestSpec("d", /*num_pages=*/1, /*start=*/15000))});
    PrefillAndDecode({"a", "b", "d"}, /*rounds=*/3);
    Submit({LongRequest(MakeRequestSpec("c", /*num_pages=*/1, /*start=*/10000))});
    const ExecutionPlan admit_plan = PlanOnce();
    const ForwardBatch* admitted = FindForwardBatch(admit_plan);
    REQUIRE(admitted != nullptr);
    REQUIRE(admitted->request_ids == std::vector<std::string>{"c"});
    REQUIRE(scheduler_->AvailableLcmBlocks() == 1);
    SendForwardDone("c", {42});

    // a, b and d have spent their headroom block; c, the newest resident, runs
    // on its fresh one. a takes the free block, b and d block. The abort tier
    // takes the newest resident it is offered: c is scheduled this round, so
    // its pages cannot free in it, and waiting for it would idle b and d for
    // as long as its headroom lasts -- only for c to block and be aborted
    // then, its reserve not covering its generation. d is aborted now, and b
    // runs on its blocks.
    const ExecutionPlan blocked_plan = PlanOnce();
    REQUIRE(blocked_plan.aborts.size() == 1u);
    CHECK(blocked_plan.aborts.front().request_id == "d");
    CHECK(blocked_plan.aborts.front().reason == AbortReason::kImageDoesNotFit);
    const ForwardBatch* blocked = FindForwardBatch(blocked_plan);
    REQUIRE(blocked != nullptr);
    CHECK(blocked->request_ids == (std::vector<std::string>{"a", "c", "b"}));

    // The three keep decoding: nothing is left waiting on anyone.
    for (std::int32_t round = 0; round < 2; ++round) {
        for (const char* id : {"a", "c", "b"}) {
            SendForwardDone(id, kDecodeStep);
        }
        const ExecutionPlan decode_plan = PlanOnce();
        {
            INFO("decode round " << round);
            CHECK(decode_plan.aborts.empty());
        }
        const ForwardBatch* decode = FindForwardBatch(decode_plan);
        {
            INFO("decode round " << round);
            REQUIRE(decode != nullptr);
        }
        {
            INFO("decode round " << round);
            CHECK(decode->request_ids == (std::vector<std::string>{"a", "b", "c"}));
        }
    }
}

// Eight 1024-token decode steps spend the round's token budget.
class FullRoundRetractionSuite : public ConsumedHeadroomRetractionSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = ConsumedHeadroomRetractionSuite::MakeConfig();
        // Twenty usable blocks: ten requests hold a prompt block and a
        // headroom block each.
        cfg.device_allocator.total_pages = 21;
        cfg.max_batch_size = 10;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.cache_groups = {
            MakeGroup("full", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kFull),
        };
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<FullRoundRetractionSuite>,
                 "FullRoundRetractionSuite.ARoundWithNoRoomForTheGrantRetractsNobody") {
    // Submission order is the order the decode phase tries them in.
    std::vector<std::string> ids{"b"};
    for (std::int32_t i = 1; i <= 8; ++i) {
        ids.push_back("r" + std::to_string(i));
    }
    ids.push_back("f");
    std::vector<RequestSpec> specs;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        RequestSpec spec = MakeRequestSpec(ids[i], /*num_pages=*/1, /*start=*/1 + 5000 * static_cast<std::int32_t>(i));
        spec.max_new_tokens = 12000;
        specs.push_back(spec);
    }
    Submit(specs);
    std::size_t prefilled = 0;
    while (prefilled < ids.size()) {
        const ExecutionPlan prefill_plan = PlanOnce();
        const ForwardBatch* prefill = FindForwardBatch(prefill_plan);
        REQUIRE(prefill != nullptr);
        REQUIRE_FALSE(prefill->request_ids.empty());
        {
            INFO("every prompt prefills whole");
            REQUIRE(prefill->NumExtends() == prefill->request_ids.size());
        }
        for (const std::string& id : prefill->request_ids) {
            SendForwardDone(id, {42});
            ++prefilled;
        }
    }
    REQUIRE(scheduler_->AvailableLcmBlocks() == 0);
    // b and the next seven fill each round's budget. b accepts a whole step
    // each round and spends its headroom in three; the others accept a token
    // at a time and never need another block.
    const std::vector<std::string> first_eight(ids.begin(), ids.begin() + 8);
    for (std::int32_t round = 0; round < 3; ++round) {
        const ExecutionPlan decode_plan = PlanOnce();
        const ForwardBatch* decode = FindForwardBatch(decode_plan);
        {
            INFO("decode round " << round);
            REQUIRE(decode != nullptr);
        }
        {
            INFO("decode round " << round);
            REQUIRE(decode->request_ids == first_eight);
        }
        for (const std::string& id : first_eight) {
            SendForwardDone(id, id == "b" ? std::vector<std::int32_t>(1024, 7) : std::vector<std::int32_t>{7});
        }
    }

    // b blocks; r1 to r8 spend the round's budget. f, never tried, ties with
    // b on releasable blocks and has streamed least -- the top-ranked victim,
    // and quiescent -- but no grant can join a round with no budget left:
    // retracting f would serve nobody, so nothing is retracted.
    const ExecutionPlan blocked_plan = PlanOnce();
    CHECK(scheduler_->RetractedSize() == 0u);
    CHECK(FindSnapshotStore(blocked_plan) == nullptr);
    CHECK(blocked_plan.aborts.empty());
    const ForwardBatch* blocked = FindForwardBatch(blocked_plan);
    REQUIRE(blocked != nullptr);
    CHECK(blocked->request_ids == std::vector<std::string>(ids.begin() + 1, ids.begin() + 9));
}

class FusedRetractionL2TestSuite : public CapacityBlockSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = CapacityBlockSuite::MakeConfig();
        cfg.disable_l2_cache = false;
        cfg.disable_prefix_cache = false;
        // Room for a finished request's partial page in both groups beside
        // the pinned image and the streamed prompt pages.
        cfg.host_allocator.total_pages = 16;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        SetTestSnapshotPool(cfg);
        return cfg;
    }

    void CompleteStores(const ExecutionPlan& plan) { AckImageStores(plan); }
};

TEST_CASE_METHOD(scheduler_test::Prepared<FusedRetractionL2TestSuite>,
                 "FusedRetractionL2TestSuite.RetractionStoresTheLatestCompletedBoundary") {
    Submit(MakeRequestSpec("r1", /*num_pages=*/2));
    Submit(MakeRequestSpec("r2", /*num_pages=*/2, /*start=*/101));
    ExecutionPlan prefill = PlanOnce();
    CompleteStores(prefill);
    SendForwardDone("r1", {42});
    SendForwardDone("r2", {142});

    ExecutionPlan first_decode = PlanOnce();
    CompleteStores(first_decode);
    SendForwardDone("r1", {43});
    SendForwardDone("r2", {143});

    ExecutionPlan second_decode = PlanOnce();
    CompleteStores(second_decode);
    SendForwardDone("r1", {44});
    PlanOnce();  // r2 still has a forward result in flight, so retraction waits.
    SendForwardDone("r2", {144});

    const ExecutionPlan retraction = PlanOnce();
    // r1 = [1 2 3 4 42 43 44]: pages [1 2] [3 4] [42 43] are published and
    // ride Host L2. The prompt pages were streamed to Host at prefill already
    // (so were r2's), so the image pins those entries and the stream-ordered
    // store copies only [42 43]; 6 computed tokens end on a page boundary, so
    // no tail page rides the snapshot pool.
    const auto write_backs = ExtractCacheOpsOfKind<WriteBackBatch>(retraction);
    {
        INFO("the image's L2 leg is a stream-ordered store");
        REQUIRE(write_backs.size() == 1u);
    }
    const auto& write_back = std::get<WriteBackBatch>(write_backs.front());
    REQUIRE(write_back.op_ids.size() == 1u);
    {
        INFO("the victim's pages are granted away this round; the runtime fences the copy ahead of reuse");
        CHECK(write_back.source_pinned == std::vector<bool>{false});
    }
    {
        INFO("the one page not yet on Host, in both groups");
        CHECK(write_back.src_pages.at(0).size() == 2u);
    }
    const SnapshotStoreBatch* store = FindSnapshotStore(retraction);
    REQUIRE(store != nullptr);
    CHECK(store->request_ids == std::vector<std::string>{"r1"});
    {
        INFO("no tail page; the op still carries the slot-state blob");
        CHECK(store->src_pages.at(0).empty());
    }
    {
        INFO("the image pins the Host entries that already exist");
        CHECK(scheduler_->HostPoolPinnedBlocks() == 4);
    }
    {
        INFO("r1's and r2's prompt pages");
        CHECK(scheduler_->HostPoolCachedBlocks() == 8);
    }
    CompleteStores(retraction);
    {
        INFO("the ACK publishes the new entries");
        CHECK(scheduler_->HostPoolCachedBlocks() == 10);
    }
    {
        INFO("the suspended request pins every Host entry of its image");
        CHECK(scheduler_->HostPoolPinnedBlocks() == 6);
    }
    {
        INFO("pinned entries refuse a flush");
        CHECK_FALSE(scheduler_->CanClearCache());
    }
}

// A victim whose frontier is not page-aligned publishes its partial page as a
// tail: the image's L2 leg carries it, and the restore copies it back into a
// fresh private block -- never claiming the published block the victim will
// keep writing -- on an unkeyed row, while the full pages are claimed.
class ForcedRetractionL2TailSuite : public FusedRetractionL2TestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = FusedRetractionL2TestSuite::MakeConfig();
        cfg.device_allocator.total_pages = 33;  // no capacity pressure: the knob alone retracts
        for (auto& g : cfg.cache_groups) {
            g.total_pages = cfg.device_allocator.total_pages;
        }
        SetTestSnapshotPool(cfg);
        cfg.debug_force_retraction_interval = 4;
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<ForcedRetractionL2TailSuite>,
                 "ForcedRetractionL2TailSuite.AVictimsPartialPageIsPublishedAndRestoredAsAPrivateCopy") {
    Submit(RequestSpec{.request_id = "r1", .tokens = {1, 2, 3}});
    CompleteStores(PlanOnce());  // plan 1: prefill
    SendForwardDone("r1", {42});
    // Plan 2: the first decode is the prompt end. Page [1 2] streams; the
    // partial page [3] is published as a tail and r1 moves to a fresh copy
    // of it in both groups, so the published block is never written again.
    const ExecutionPlan first_decode = PlanOnce();
    CHECK(scheduler_->TailEntries() == 1u);
    REQUIRE(first_decode.pages_to_copy.size() == 2u);
    for (const auto& [group_id, pairs] : first_decode.pages_to_copy) {
        {
            INFO(group_id);
            REQUIRE(pairs.size() == 1u);
        }
        {
            INFO(group_id);
            CHECK(pairs.front().first != pairs.front().second);
        }
        const auto& zeroed = first_decode.pages_to_zero.at(group_id);
        {
            INFO(group_id << ": a copy destination is filled whole, never zeroed");
            CHECK(std::ranges::find(zeroed, pairs.front().second) == zeroed.end());
        }
    }
    CompleteStores(first_decode);
    SendForwardDone("r1", {43});
    CompleteStores(PlanOnce());  // plan 3: decode
    SendForwardDone("r1", {44});
    // Plan 4 retracts r1 = [1 2 3 42 43 44]: 5 computed tokens, pages [1 2]
    // [3 42] and the partial page [43].
    const ExecutionPlan retraction = PlanOnce();
    REQUIRE(scheduler_->RetractedSize() == 1u);
    const auto write_backs = ExtractCacheOpsOfKind<WriteBackBatch>(retraction);
    REQUIRE(write_backs.size() == 1u);
    const auto& l2_leg = std::get<WriteBackBatch>(write_backs.front());
    {
        INFO("page [3 42] and the tail [43], in both groups");
        CHECK(l2_leg.src_pages.at(0).size() == 4u);
    }
    const SnapshotStoreBatch* store = FindSnapshotStore(retraction);
    REQUIRE(store != nullptr);
    {
        INFO("every data slot is published; the pool carries the blob only");
        CHECK(store->src_pages.at(0).empty());
    }
    CompleteStores(retraction);
    {
        INFO("the prompt-end tail [3] and the retraction's tail [43]");
        CHECK(scheduler_->TailEntries() == 2u);
    }

    const ExecutionPlan readmit = PlanOnce();
    const SnapshotRestoreBatch* restore = FindRestore(readmit);
    REQUIRE(restore != nullptr);
    REQUIRE(restore->request_ids == std::vector<std::string>{"r1"});
    const auto& hashes = restore->content_hashes.at(0);
    const auto& tiers = restore->source_tiers.at(0);
    {
        INFO("the full pages are still Device-cached and claimed; only the tail is copied");
        REQUIRE(hashes.size() == 2u);
    }
    for (std::size_t i = 0; i < hashes.size(); ++i) {
        CHECK(tiers[i] == static_cast<std::uint8_t>(HostTier::kL2));
        {
            INFO("the partial page's row is a private copy, not republished");
            CHECK(hashes[i].empty());
        }
    }
    AckRestores(readmit);
    {
        INFO("the published tails stay cached and enumerable");
        CHECK(scheduler_->TailEntries() == 2u);
    }
    const ExecutionPlan decode = PlanOnce();
    REQUIRE(FindForwardBatch(decode) != nullptr);
    CHECK(FindForwardBatch(decode)->request_ids == std::vector<std::string>{"r1"});
    CHECK(scheduler_->RequestTokenSize("r1") == 6);
}

TEST_CASE_METHOD(scheduler_test::Prepared<FusedRetractionL2TestSuite>,
                 "FusedRetractionL2TestSuite.AReadmissionThatDoesNotFitWaitsWithoutRetracting") {
    // Drive r1 into Retracted with an L2 snapshot while r2 keeps decoding.
    Submit(MakeRequestSpec("r1", /*num_pages=*/2));
    Submit(MakeRequestSpec("r2", /*num_pages=*/2, /*start=*/101));
    ExecutionPlan prefill = PlanOnce();
    CompleteStores(prefill);
    SendForwardDone("r1", {42});
    SendForwardDone("r2", {142});
    CompleteStores(PlanOnce());
    SendForwardDone("r1", {43});
    SendForwardDone("r2", {143});
    CompleteStores(PlanOnce());
    SendForwardDone("r1", {44});
    SendForwardDone("r2", {144});
    const ExecutionPlan retraction = PlanOnce();  // retracts r1; the grant serves r2's blocked decode
    CompleteStores(retraction);
    REQUIRE(scheduler_->WaitingSize() == 1u);
    const auto decoding_before = scheduler_->DecodingSize();

    // r1's readmission cannot fit while r2 holds the pool. It must WAIT --
    // retracting r2 to readmit r1 would be pure thrash -- and r2's decodes
    // keep running unstalled.
    for (std::int32_t token = 145; token < 149; ++token) {
        const ExecutionPlan round = PlanOnce();
        {
            INFO("the readmission waits; nothing new is retracted");
            CHECK(scheduler_->WaitingSize() == 1u);
        }
        {
            INFO("resident decodes are not sacrificed for a readmission");
            CHECK(scheduler_->DecodingSize() == decoding_before);
        }
        const ForwardBatch* op = FindForwardBatch(round);
        REQUIRE(op != nullptr);
        if (!op->request_ids.empty()) {
            SendForwardDone("r2", {token});
        }
        CompleteStores(round);
    }
}

// A decoding victim resumes decoding with the same tokens: nothing is rebased
// and nothing is recomputed, whatever RequestSpec::max_cached_prefix_tokens
// bounded its first admission to.
TEST_CASE_METHOD(scheduler_test::Prepared<FusedRetractionL2TestSuite>,
                 "FusedRetractionL2TestSuite.ADecodingVictimResumesDecodingWithoutRecomputing") {
    // r1 returns prompt logprobs from position 0: nothing may be matched at
    // its first admission. r2 shares the pool and keeps decoding.
    RequestSpec capped = MakeRequestSpec("r1", /*num_pages=*/2);
    capped.max_cached_prefix_tokens = 0;
    Submit(capped);
    Submit(MakeRequestSpec("r2", /*num_pages=*/2, /*start=*/101));
    ExecutionPlan prefill = PlanOnce();
    const ForwardBatch* first = FindForwardBatch(prefill);
    REQUIRE(first != nullptr);
    REQUIRE(first->request_ids.size() == 2u);
    CHECK(first->extend_prefix_lens.at(0) == 0);
    CHECK(first->input_lengths.at(0) == 4);
    CompleteStores(prefill);
    SendForwardDone("r1", {42});
    SendForwardDone("r2", {142});
    CompleteStores(PlanOnce());
    SendForwardDone("r1", {43});
    SendForwardDone("r2", {143});
    CompleteStores(PlanOnce());
    SendForwardDone("r1", {44});
    SendForwardDone("r2", {144});
    // r1 = [1 2 3 4 42 43 44]: the blocked round retracts it; its published
    // pages [1 2] [3 4] [42 43] ride Host L2.
    const ExecutionPlan retraction = PlanOnce();
    CompleteStores(retraction);
    REQUIRE(scheduler_->WaitingSize() == 1u);
    REQUIRE(scheduler_->DecodingSize() == 1u);
    SendForwardDone("r2", {145});  // the decode the grant served

    // r2 leaves; r1 is restored. The bound of 0 would have recomputed all 7
    // tokens on a fresh admission; the restore copies the image back instead
    // and the next round is an ordinary decode step.
    const ExecutionPlan resumed = PlanOnce();
    const ForwardBatch* r2_only = FindForwardBatch(resumed);
    REQUIRE(r2_only != nullptr);
    REQUIRE(r2_only->request_ids == std::vector<std::string>{"r2"});
    CompleteStores(resumed);
    SendForwardDone("r2", {146});
    SendFinish("r2");
    const ExecutionPlan readmit = PlanOnce();
    REQUIRE(FindForwardBatch(readmit)->request_ids.empty());
    const SnapshotRestoreBatch* restore = FindRestore(readmit);
    REQUIRE(restore != nullptr);
    REQUIRE(restore->request_ids == std::vector<std::string>{"r1"});
    // r2's decode grant evicted some of r1's published Device blocks; those
    // come back from L2 (keyed rows), the ones still Device-cached are
    // claimed without a copy. Nothing rides the snapshot pool: 6 computed
    // tokens end on a page boundary.
    const auto& tiers = restore->source_tiers.at(0);
    CHECK(std::ranges::count(tiers, static_cast<std::uint8_t>(HostTier::kSnapshotPool)) == 0);
    {
        INFO("r2 took two of the six freed blocks; the other four stayed Device-cached and are claimed");
        CHECK(std::ranges::count(tiers, static_cast<std::uint8_t>(HostTier::kL2)) == 2);
    }
    for (const std::string& hash : restore->content_hashes.at(0)) {
        {
            INFO("L2 rows carry their key so the ACK republishes them");
            CHECK_FALSE(hash.empty());
        }
    }
    AckRestores(readmit);
    {
        INFO("the restore released the pins");
        CHECK(scheduler_->HostPoolPinnedBlocks() == 0);
    }
    {
        INFO("the entries stay cached for ordinary reuse");
        CHECK(scheduler_->HostPoolCachedBlocks() == 10);
    }
    CompleteStores(readmit);

    const ExecutionPlan decode = PlanOnce();
    const ForwardBatch* op = FindForwardBatch(decode);
    REQUIRE(op != nullptr);
    REQUIRE(op->request_ids == std::vector<std::string>{"r1"});
    CHECK(op->NumExtends() == 0u);
    {
        INFO("the prompt window is untouched");
        CHECK(op->prefill_lengths.at(0) == 4);
    }
    CHECK(scheduler_->RequestTokenSize("r1") == 7);

    // The restored pages are published again: a prompt sharing r1's first
    // six tokens hits all three.
    SendForwardDone("r1", {45});
    SendFinish("r1");
    CompleteStores(PlanOnce());  // r1's finish stores its tail; the ACK unpins the Device sources
    Submit(RequestSpec{.request_id = "r3", .tokens = {1, 2, 3, 4, 42, 43, 7}});
    const ExecutionPlan hit = PlanOnce();
    const ForwardBatch* hit_op = FindForwardBatch(hit);
    REQUIRE(hit_op != nullptr);
    REQUIRE(hit_op->request_ids == std::vector<std::string>{"r3"});
    CHECK(hit_op->extend_prefix_lens.at(0) == 6);
}

// The KV-event feed on: every Device publication mutates a boundary that must
// already carry its token descriptor, and a drain drops the descriptor of a
// boundary with no cached child.
class FusedRetractionKvEventsSuite : public FusedRetractionL2TestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = FusedRetractionL2TestSuite::MakeConfig();
        cfg.enable_kv_cache_events = true;
        SetTestSnapshotPool(cfg);
        return cfg;
    }

    // The boundaries the feed currently reports as stored, keyed by their
    // tokens; a drain's events are applied in order (removals first).
    // The Device stream only: these scenarios follow the Device view.
    using Published = std::map<std::vector<std::int32_t>, std::uint64_t>;
    static void Apply(Published& published, const std::vector<KvCacheEvent>& events) {
        std::map<std::uint64_t, std::vector<std::int32_t>> by_hash;
        for (const auto& [tokens, hash] : published) {
            by_hash.emplace(hash, tokens);
        }
        for (const KvCacheEvent& event : events) {
            if (const auto* removed = std::get_if<KvBlockRemovedEvent>(&event)) {
                if (removed->medium != KvEventMedium::kDevice) continue;
                for (const std::uint64_t hash : removed->block_hashes) {
                    {
                        INFO("a removal names a boundary never stored");
                        REQUIRE(by_hash.contains(hash));
                    }
                    published.erase(by_hash.at(hash));
                }
            } else {
                const auto& stored = std::get<KvBlockStoredEvent>(event);
                if (stored.medium != KvEventMedium::kDevice) continue;
                REQUIRE(stored.block_hashes.size() == 1u);
                {
                    INFO("a boundary is stored once until it is removed");
                    REQUIRE(published.emplace(stored.token_ids, stored.block_hashes.front()).second);
                }
            }
        }
    }
    static std::size_t NumStored(const std::vector<KvCacheEvent>& events) {
        return static_cast<std::size_t>(std::ranges::count_if(
            events, [](const KvCacheEvent& event) { return std::holds_alternative<KvBlockStoredEvent>(event); }));
    }
    static std::size_t NumRemoved(const std::vector<KvCacheEvent>& events) { return events.size() - NumStored(events); }
};

TEST_CASE_METHOD(scheduler_test::Prepared<FusedRetractionKvEventsSuite>,
                 "FusedRetractionKvEventsSuite.RetractionAndRestorePublishWithTheirDescriptorsRegistered") {
    // Both publications a retraction makes happen outside an admission: the
    // retraction itself publishes the victim's decode-completed page (which
    // no admission has registered), and the restore's ACK republishes the
    // L2-tier destinations of boundaries whose descriptors a drain dropped
    // when the victim's pages left the Device. Either would be fatal without
    // the registration that precedes it.
    Published published;
    Submit(MakeRequestSpec("r1", /*num_pages=*/2));
    Submit(MakeRequestSpec("r2", /*num_pages=*/2, /*start=*/101));
    CompleteStores(PlanOnce());
    SendForwardDone("r1", {42});
    SendForwardDone("r2", {142});
    CompleteStores(PlanOnce());  // the first decodes publish both prompts' pages
    Apply(published, scheduler_->DrainKvEvents());
    {
        INFO("two prompt pages each");
        CHECK(published.size() == 4u);
    }
    SendForwardDone("r1", {43});
    SendForwardDone("r2", {143});
    CompleteStores(PlanOnce());
    SendForwardDone("r1", {44});
    SendForwardDone("r2", {144});

    // r1 = [1 2 3 4 42 43 44]: the blocked round retracts it, publishing the
    // decode page [42 43] on the way out, and grants two of its freed blocks
    // to r2's decode in the same round, which evicts two of r1's six
    // cache-only blocks: whichever boundary they belong to is incomplete by
    // the time of the drain, so it is either reported removed or (published
    // and evicted within the round) never reported at all -- and its
    // descriptor is dropped either way.
    const ExecutionPlan retraction = PlanOnce();
    REQUIRE(scheduler_->RetractedSize() == 1u);
    CompleteStores(retraction);
    Apply(published, scheduler_->DrainKvEvents());
    const std::vector<std::vector<std::int32_t>> r1_pages{{1, 2}, {3, 4}, {42, 43}};
    const auto missing = [&] {
        std::vector<std::vector<std::int32_t>> result;
        for (const auto& page : r1_pages) {
            if (!published.contains(page)) {
                result.push_back(page);
            }
        }
        return result;
    };
    const std::vector<std::vector<std::int32_t>> broken = missing();
    {
        INFO("r2's grant evicted part of r1's published prefix");
        REQUIRE_FALSE(broken.empty());
    }
    {
        INFO("r2's own decode page was published by the same admission");
        CHECK(published.contains({142, 143}));
    }
    SendForwardDone("r2", {145});  // the decode the grant served

    CompleteStores(PlanOnce());
    SendForwardDone("r2", {146});
    SendFinish("r2");
    Apply(published, scheduler_->DrainKvEvents());  // r2's finish publishes its own decode page
    CHECK(missing() == broken);

    // The restore copies the evicted pages back from L2 and republishes them
    // at the ACK: every boundary of r1's is whole again, through freshly
    // registered descriptors, and nothing else moves.
    const ExecutionPlan readmit = PlanOnce();
    const SnapshotRestoreBatch* restore = FindRestore(readmit);
    REQUIRE(restore != nullptr);
    REQUIRE(restore->request_ids == std::vector<std::string>{"r1"});
    {
        INFO("the evicted pages, in both groups");
        CHECK(restore->src_pages.at(0).size() == 2u * broken.size());
    }
    // The restore's own admission may evict r2's leftover cache-only entries
    // for its pages; it publishes nothing before the copy lands.
    const std::vector<KvCacheEvent> before_landing = scheduler_->DrainKvEvents();
    CHECK(NumStored(before_landing) == 0u);
    Apply(published, before_landing);
    CHECK(missing() == broken);
    AckRestores(readmit);
    const std::vector<KvCacheEvent> after_restore = scheduler_->DrainKvEvents();
    CHECK(NumStored(after_restore) == broken.size());
    CHECK(NumRemoved(after_restore) == 0u);
    Apply(published, after_restore);
    {
        INFO("every page of the restored request is a stored boundary again");
        CHECK(missing().empty());
    }

    const ExecutionPlan decode = PlanOnce();
    REQUIRE(FindForwardBatch(decode)->request_ids == std::vector<std::string>{"r1"});
    SendForwardDone("r1", {45});
    SendFinish("r1");
    PlanOnce();
}

TEST_CASE_METHOD(scheduler_test::Prepared<FusedRetractionL2TestSuite>,
                 "FusedRetractionL2TestSuite.TheImageWaitsForAnEarlierStoreThatCarriesOneOfItsKeys") {
    // r1's prompt pages are streamed to Host at its first decode (a pinned
    // store). That store is NOT acknowledged before r1 is retracted: the
    // image pins the in-flight ticket's Host block instead of copying the
    // page again, and waits for that older op as well as its own two legs.
    Submit(MakeRequestSpec("r1", /*num_pages=*/2));
    Submit(MakeRequestSpec("r2", /*num_pages=*/2, /*start=*/101));
    ExecutionPlan prefill = PlanOnce();
    CHECK(ExtractCacheOpsOfKind<WriteBackBatch>(prefill).empty());
    SendForwardDone("r1", {42});
    SendForwardDone("r2", {142});
    ExecutionPlan first_decode = PlanOnce();
    const auto pinned_stores = ExtractCacheOpsOfKind<WriteBackBatch>(first_decode);
    {
        INFO("the first decode streams both prompts' pages");
        REQUIRE(pinned_stores.size() == 1u);
    }
    const auto& pinned = std::get<WriteBackBatch>(pinned_stores.front());
    REQUIRE(pinned.op_ids.size() == 1u);
    CHECK(pinned.source_pinned == std::vector<bool>{true});
    SendForwardDone("r1", {43});
    SendForwardDone("r2", {143});
    // A pinned store in flight defers retraction: the blocked round stays
    // quiet until it is acknowledged... so acknowledge nothing yet and let
    // the next step fit its tail page first.
    ExecutionPlan tail = PlanOnce();
    REQUIRE(FindForwardBatch(tail)->request_ids.size() == 2u);
    SendForwardDone("r1", {44});
    SendForwardDone("r2", {144});
    ExecutionPlan deferred = PlanOnce();
    {
        INFO("an in-flight pinned store defers retraction");
        CHECK(scheduler_->RetractedSize() == 0u);
    }
    CHECK(FindForwardBatch(deferred)->request_ids.empty());

    // Acknowledging the pinned store lets the retraction happen; its own L2
    // leg copies only the page the pinned store did not carry.
    SendWriteBackDone(pinned.op_ids.front());
    ExecutionPlan retraction = PlanOnce();
    REQUIRE(scheduler_->RetractedSize() == 1u);
    const auto image_stores = ExtractCacheOpsOfKind<WriteBackBatch>(retraction);
    REQUIRE(image_stores.size() == 1u);
    const auto& image_store = std::get<WriteBackBatch>(image_stores.front());
    {
        INFO("[42 43] in both groups; the prompt pages are Host-warm");
        CHECK(image_store.src_pages.at(0).size() == 2u);
    }
    {
        INFO("the image pins the Host-warm prompt pages");
        CHECK(scheduler_->HostPoolPinnedBlocks() == 4);
    }
    const TierTransferManager::WriteBackStats image_stats = scheduler_->GetHostCacheStats().retraction_stores;
    {
        INFO("the two prompt pages in both groups");
        CHECK(image_stats.host_cached == 4u);
    }
    {
        INFO("their store was acknowledged first");
        CHECK(image_stats.in_flight == 0u);
    }
    CHECK(image_stats.ops == 1u);
    CHECK(image_stats.blocks == (std::vector<std::uint64_t>{1, 1}));
    const SnapshotStoreBatch* tail_store = FindSnapshotStore(retraction);
    REQUIRE(tail_store != nullptr);
    SendForwardDone("r2", {145});
    SendFinish("r2");

    // Neither leg acknowledged: no restore. One leg: still none. Both: the
    // restore is issued.
    {
        INFO("no store ACK yet");
        CHECK(FindRestore(PlanOnce()) == nullptr);
    }
    SendWriteBackDone(image_store.op_ids.front());
    {
        INFO("the tail leg is still in flight");
        CHECK(FindRestore(PlanOnce()) == nullptr);
    }
    SendSnapshotDone(tail_store->op_ids.front());
    ExecutionPlan readmit = PlanOnce();
    REQUIRE(FindRestore(readmit) != nullptr);
    CHECK(FindRestore(readmit)->request_ids == std::vector<std::string>{"r1"});
}

TEST_CASE_METHOD(scheduler_test::Prepared<FusedRetractionL2TestSuite>,
                 "FusedRetractionL2TestSuite.FinishWhileRetractedReleasesTheImage") {
    Submit(MakeRequestSpec("r1", /*num_pages=*/2));
    Submit(MakeRequestSpec("r2", /*num_pages=*/2, /*start=*/101));
    ExecutionPlan prefill = PlanOnce();
    CompleteStores(prefill);
    SendForwardDone("r1", {42});
    SendForwardDone("r2", {142});
    CompleteStores(PlanOnce());
    SendForwardDone("r1", {43});
    SendForwardDone("r2", {143});
    CompleteStores(PlanOnce());
    SendForwardDone("r1", {44});
    SendForwardDone("r2", {144});
    const ExecutionPlan retraction = PlanOnce();
    REQUIRE(scheduler_->RetractedSize() == 1u);
    CompleteStores(retraction);
    CHECK(scheduler_->HostPoolPinnedBlocks() == 6);

    // The client gave up on the suspended request: its Host pins drop (the
    // entries stay cached) and its blob slot returns; the Device pool never
    // held anything of it.
    SendFinish("r1");
    CHECK(scheduler_->RetractedSize() == 0u);
    CHECK(scheduler_->HostPoolPinnedBlocks() == 0);
    CHECK(scheduler_->HostPoolCachedBlocks() == 10);
    CHECK(scheduler_->SnapshotPoolFreeBlocks() == 12);
    CHECK(FindRestore(PlanOnce()) == nullptr);
}

// An L3 prefetch of a key the retraction's L2 leg is also storing: whichever
// publication lands second is redirected to the first one's Host block, and
// the image must end up pinning the canonical entry rather than an unindexed
// block of its own. Mixed mode so the prefetching prompt is considered beside
// the victim's decode; the knob retracts the victim at the fourth plan.
class ImageFollowsCanonicalHostEntrySuite : public FusedRetractionL2TestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = FusedRetractionL2TestSuite::MakeConfig();
        cfg.enable_l3_storage = true;
        cfg.storage_config = StorageConfig{16,
                                           32,
                                           cfg.host_allocator.total_pages - 1,
                                           64,
                                           32,
                                           2,
                                           100,
                                           100,
                                           StoragePressure{16, 1048576, 1000},
                                           StoragePressure{8, 524288, 500}};
        cfg.enable_mixed_prefill_decode = true;
        cfg.debug_force_retraction_interval = 6;
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<ImageFollowsCanonicalHostEntrySuite>,
                 "ImageFollowsCanonicalHostEntrySuite.ARedirectedStoreAckRePointsTheImageToTheCanonicalEntry") {
    // r1 = [1 2 3 4] decodes 42, 43, 44: its prompt pages stream to Host at
    // the first decode; the decode page [42 43] completes at plan 3 and is
    // published only when r1 is retracted at plan 4.
    Submit(MakeRequestSpec("r1", /*num_pages=*/2));
    PlanOnce();  // plan 1
    SendForwardDone("r1", {42});
    const ExecutionPlan p2 = PlanOnce();
    AckWriteBacks(p2);  // K1, K2 are Host-cached (and remembered as L3 objects)
    SendForwardDone("r1", {43});

    // r3 shares r1's first six tokens. Its third page [42 43] is not on the
    // Device yet (r1 publishes it only at its retraction) but is registered as
    // an L3 object, so at plan 3 r3 goes to prefetch it into a fresh Host
    // block beside r1's decode.
    const RequestSpec r3{.request_id = "r3", .tokens = {1, 2, 3, 4, 42, 43, 7}};
    const std::vector<std::string> hashes = scheduler_->PrefixHashesForTokens(r3.tokens);
    REQUIRE(hashes.size() == 3u);
    Submit(r3);
    ExecutionEvent tick;
    tick.With(cache::StorageTick{1, false, true, StoragePressure{0, 0, 0}});
    scheduler_->Advance(std::move(tick));
    const auto query_plan = PlanOnce();
    std::vector<StorageOperation> query_operations;
    for (const auto& operation : query_plan.Operations()) {
        if (const auto* cache = std::get_if<CacheOperation>(&operation)) {
            if (const auto* storage = std::get_if<StorageOperation>(cache)) query_operations.push_back(*storage);
        }
    }
    REQUIRE(query_operations.size() == 1u);
    const auto& query = std::get<StorageQueryOperation>(query_operations.front());
    std::vector<std::uint8_t> present;
    for (const auto& key : query.keys) {
        // This race stores complete pages only, not r3's unrelated tail.
        present.push_back(std::ranges::find(hashes, key.content_hash.ToString()) != hashes.end());
    }
    ExecutionEvent query_done;
    query_done.With(cache::StorageDone{query.op_id, present, true, std::vector<std::uint8_t>(query.keys.size(), 0)});
    scheduler_->Advance(std::move(query_done));
    const auto get_plan = PlanOnce();
    std::vector<StorageOperation> get_operations;
    for (const auto& operation : get_plan.Operations()) {
        if (const auto* cache = std::get_if<CacheOperation>(&operation)) {
            if (const auto* storage = std::get_if<StorageOperation>(cache)) get_operations.push_back(*storage);
        }
    }
    REQUIRE(get_operations.size() == 1u);
    const auto& get = std::get<StorageGetOperation>(get_operations.front());
    {
        INFO("[42 43] in both groups");
        REQUIRE(get.keys.size() == 2u);
    }
    ExecutionEvent resume;
    resume.With(cache::StorageTick{2, true, false, StoragePressure{0, 0, 0}});
    scheduler_->Advance(std::move(resume));
    const ExecutionPlan p3 = PlanOnce();
    REQUIRE(FindForwardBatch(p3)->request_ids == std::vector<std::string>{"r1"});
    SendForwardDone("r1", {44});

    // Plan 4: the knob retracts r1. Its L2 leg finds [42 43] neither
    // Host-cached nor on an in-flight store (the prefetch is no store) and
    // copies it into Host blocks of its own.
    const ExecutionPlan p4 = PlanOnce();
    REQUIRE(scheduler_->RetractedSize() == 1u);
    const auto write_backs = ExtractCacheOpsOfKind<WriteBackBatch>(p4);
    REQUIRE(write_backs.size() == 1u);
    const auto& batch = std::get<WriteBackBatch>(write_backs.front());
    REQUIRE(batch.op_ids.size() == 1u);
    REQUIRE_FALSE(batch.source_pinned.at(0));
    {
        INFO("[42 43] in both groups");
        REQUIRE(batch.src_pages.at(0).size() == 2u);
    }
    const std::uint32_t image_store = batch.op_ids.at(0);
    const std::int32_t host_free_during_race = scheduler_->HostPoolFreeBlocks();

    // The prefetch lands first: its blocks become canonical for [42 43].
    ExecutionEvent get_done;
    get_done.With(cache::StorageDone{get.op_id, std::vector<std::uint8_t>(get.keys.size(), 1), true,
                                     std::vector<std::uint8_t>(get.keys.size(), 0)});
    scheduler_->Advance(std::move(get_done));
    const std::int32_t host_cached_after_prefetch = scheduler_->HostPoolCachedBlocks();
    {
        INFO("r3 pins its two, the image pins K1, K2");
        CHECK(scheduler_->HostPoolPinnedBlocks() == 6);
    }
    // The image's store lands second and is redirected: the image follows the
    // canonical entries, its own two blocks return to the pool, and every
    // Host entry of the image is pinned by it (and [42 43] by r3 as well).
    SendWriteBackDone(image_store);
    {
        INFO("no second entry for [42 43]");
        CHECK(scheduler_->HostPoolCachedBlocks() == host_cached_after_prefetch);
    }
    {
        INFO("the redirected store's blocks return");
        CHECK(scheduler_->HostPoolFreeBlocks() == host_free_during_race + 2);
    }
    CHECK(scheduler_->HostPoolPinnedBlocks() == 6);

    // r3 admits on the Host hit (K1, K2 and the prefetched [42 43]), then
    // leaves; a churn prompt (seven tokens, its decode slot and the copy-in
    // block of its prompt end) evicts r1's cache-only Device blocks before the
    // image lands, so the restore must copy [42 43] back from Host.
    const ExecutionPlan admit = PlanOnce();
    REQUIRE(FindForwardBatch(admit)->request_ids == std::vector<std::string>{"r3"});
    CHECK(FindForwardBatch(admit)->extend_prefix_lens.at(0) == 6);
    for (const CacheOperation& op : ExtractCacheOpsOfKind<LoadBackBatch>(admit)) {
        for (const std::uint32_t id : std::get<LoadBackBatch>(op).op_ids) {
            SendLoadBackDone(id);
        }
    }
    AckWriteBacks(admit);
    SendForwardDone("r3", {9});
    AckWriteBacks(PlanOnce());
    SendForwardDone("r3", {10});
    SendFinish("r3");
    AckWriteBacks(PlanOnce());
    {
        INFO("the image's six pins remain");
        CHECK(scheduler_->HostPoolPinnedBlocks() == 6);
    }
    // This unrelated prompt tests eviction, without starting another L3 read.
    ExecutionEvent no_storage;
    no_storage.With(cache::StorageTick{3, true, false, StoragePressure{0, 0, 0}});
    scheduler_->Advance(std::move(no_storage));
    Submit(RequestSpec{.request_id = "churn", .tokens = MakeTokens(7, 501)});
    const ExecutionPlan churn = PlanOnce();
    REQUIRE(FindForwardBatch(churn)->request_ids == std::vector<std::string>{"churn"});
    AckWriteBacks(churn);
    SendForwardDone("churn", {509});
    SendFinish("churn");
    AckWriteBacks(PlanOnce());
    for (const CacheOperation& op : ExtractCacheOpsOfKind<SnapshotStoreBatch>(p4)) {
        for (const std::uint32_t id : std::get<SnapshotStoreBatch>(op).op_ids) {
            SendSnapshotDone(id);
        }
    }

    const ExecutionPlan readmit = PlanOnce();
    const SnapshotRestoreBatch* restore = FindRestore(readmit);
    {
        INFO("a pinned entry the restore cannot find would have asserted here");
        REQUIRE(restore != nullptr);
    }
    REQUIRE(restore->request_ids == std::vector<std::string>{"r1"});
    {
        INFO("[42 43] comes back from the canonical Host entries, in both groups");
        CHECK(std::ranges::count(restore->content_hashes.at(0), hashes[2]) == 2);
    }
    for (const std::uint8_t tier : restore->source_tiers.at(0)) {
        CHECK(tier == static_cast<std::uint8_t>(HostTier::kL2));
    }
    AckRestores(readmit);
    CHECK(scheduler_->HostPoolPinnedBlocks() == 0);
    CHECK(scheduler_->RequestTokenSize("r1") == 7);
    AckWriteBacks(readmit);
}

// Two victims whose images share pages carried by one earlier, still
// unacknowledged store: neither copies them again, and both wait for it.
class SharedImagePagesSuite : public FusedRetractionL2TestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = FusedRetractionL2TestSuite::MakeConfig();
        cfg.device_allocator.total_pages = 33;
        for (auto& g : cfg.cache_groups) {
            g.total_pages = cfg.device_allocator.total_pages;
        }
        SetTestSnapshotPool(cfg);
        cfg.debug_force_retraction_interval = 3;  // plans 3 and 6 retract the oldest quiescent decode
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<SharedImagePagesSuite>,
                 "SharedImagePagesSuite.VictimsPinAnInFlightStoresBlocksAndWaitForItsAck") {
    Submit(MakeRequestSpec("r1", /*num_pages=*/2));
    PlanOnce();  // plan 1: r1 prefills
    SendForwardDone("r1", {42});
    const ExecutionPlan first_decode = PlanOnce();  // plan 2: r1's first decode streams its prompt pages (pinned)
    const auto pinned_stores = ExtractCacheOpsOfKind<WriteBackBatch>(first_decode);
    REQUIRE(pinned_stores.size() == 1u);
    const auto& pinned = std::get<WriteBackBatch>(pinned_stores.front());
    {
        INFO("two prompt pages in two groups");
        REQUIRE(pinned.src_pages.at(0).size() == 4u);
    }
    SendForwardDone("r1", {43});

    // Plan 3 retracts r1 (quiescent). Its prompt pages are travelling on the
    // pinned store, so the image pins that store's Host blocks; the partial
    // page with token 42 is published as a tail by the retraction and is the
    // only block its own L2 leg copies, so the snapshot pool carries the blob
    // alone. r2, sharing r1's prompt, hits those pages on Device.
    Submit(MakeRequestSpec("r2", /*num_pages=*/2));
    const ExecutionPlan p3 = PlanOnce();
    REQUIRE(scheduler_->RetractedSize() == 1u);
    const auto p3_stores = ExtractCacheOpsOfKind<WriteBackBatch>(p3);
    REQUIRE(p3_stores.size() == 1u);
    const auto& r1_l2_leg = std::get<WriteBackBatch>(p3_stores.front());
    {
        INFO("the tail page with token 42, in both groups");
        CHECK(r1_l2_leg.src_pages.at(0).size() == 2u);
    }
    {
        INFO("an image leg is stream-ordered");
        CHECK(r1_l2_leg.source_pinned == std::vector<bool>{false});
    }
    const TierTransferManager::WriteBackStats r1_image = scheduler_->GetHostCacheStats().retraction_stores;
    {
        INFO("the two prompt pages in both groups ride the pinned store");
        CHECK(r1_image.in_flight == 4u);
    }
    CHECK(r1_image.host_cached == 0u);
    CHECK(r1_image.blocks == (std::vector<std::uint64_t>{1, 1}));
    const SnapshotStoreBatch* r1_tail = FindSnapshotStore(p3);
    REQUIRE(r1_tail != nullptr);
    {
        INFO("every data slot is published: the pool carries the blob only");
        CHECK(r1_tail->src_pages.at(0).empty());
    }
    const ForwardBatch* r2_prefill = FindForwardBatch(p3);
    REQUIRE(r2_prefill->request_ids == std::vector<std::string>{"r2"});
    {
        INFO("r2 hits r1's first page (the second is the replay tail)");
        CHECK(r2_prefill->extend_prefix_lens.at(0) == 2);
    }
    SendForwardDone("r2", {42});
    const ExecutionPlan p4 = PlanOnce();  // r2's first decode
    REQUIRE(FindForwardBatch(p4)->request_ids == std::vector<std::string>{"r2"});
    SendForwardDone("r2", {43});
    const ExecutionPlan p5 = PlanOnce();
    REQUIRE(FindForwardBatch(p5)->request_ids == std::vector<std::string>{"r2"});
    SendForwardDone("r2", {44});

    // Plan 6 retracts r2: the shared page is still on the pinned store, so
    // r2 pins the same ticket block and waits for the same op.
    const ExecutionPlan p6 = PlanOnce();
    REQUIRE(scheduler_->RetractedSize() == 2u);
    const TierTransferManager::WriteBackStats both_images = scheduler_->GetHostCacheStats().retraction_stores;
    {
        INFO("r2's two prompt pages ride the same pinned store");
        CHECK(both_images.in_flight == 8u);
    }
    CHECK(both_images.ops == 2u);
    CHECK(both_images.blocks == (std::vector<std::uint64_t>{2, 2}));
    const SnapshotStoreBatch* r2_tail = FindSnapshotStore(p6);
    REQUIRE(r2_tail != nullptr);
    AckImageStores(p3);
    AckImageStores(p4);
    AckImageStores(p5);
    AckImageStores(p6);
    {
        INFO("both images wait for the pinned store they share");
        CHECK(FindRestore(PlanOnce()) == nullptr);
    }
    CHECK(scheduler_->RetractedSize() == 2u);

    SendWriteBackDone(pinned.op_ids.front());
    {
        INFO("every published Host entry is pinned by an image");
        CHECK(scheduler_->HostPoolPinnedBlocks() == scheduler_->HostPoolCachedBlocks());
    }
    const ExecutionPlan restore_r1 = PlanOnce();
    REQUIRE(FindRestore(restore_r1) != nullptr);
    {
        INFO("the older victim first");
        CHECK(FindRestore(restore_r1)->request_ids == std::vector<std::string>{"r1"});
    }
    AckRestores(restore_r1);
    const ExecutionPlan restore_r2 = PlanOnce();  // plan 9: the knob also strikes the restored r1 again
    REQUIRE(FindRestore(restore_r2) != nullptr);
    CHECK(FindRestore(restore_r2)->request_ids == std::vector<std::string>{"r2"});
    AckRestores(restore_r2);
    AckImageStores(restore_r2);
    {
        INFO("resumed with the same tokens");
        CHECK(scheduler_->RequestTokenSize("r2") == 7);
    }
    SendAbortEvent("r1");
    SendAbortEvent("r2");
    CHECK(scheduler_->RetractedSize() == 0u);
    CHECK(scheduler_->HostPoolPinnedBlocks() == 0);
    CHECK(scheduler_->SnapshotPoolFreeBlocks() == 32);
}

// The debug knob retracts a decoding request on schedule, exemption or not,
// so a test oracle can force a retract/restore cycle on any request.
class ForcedRetractionSuite : public CapacityBlockSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = CapacityBlockSuite::MakeConfig();
        cfg.device_allocator.total_pages = 33;  // ample: nothing is ever blocked for capacity
        for (auto& g : cfg.cache_groups) {
            g.total_pages = cfg.device_allocator.total_pages;
        }
        SetTestSnapshotPool(cfg);
        cfg.debug_force_retraction_interval = 3;
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<ForcedRetractionSuite>,
                 "ForcedRetractionSuite.EveryThirdPlanRetractsTheOldestQuiescentDecodingRequest") {
    RequestSpec exempt = MakeRequestSpec("r1", /*num_pages=*/2);
    exempt.max_new_tokens = 4;  // ReserveCoversGeneration would exempt it from the victim policy
    Submit(exempt);
    Submit(MakeRequestSpec("r2", /*num_pages=*/2, /*start=*/101));
    ExecutionPlan p1 = PlanOnce();  // plan 1: both prefill
    REQUIRE(FindForwardBatch(p1)->request_ids.size() == 2u);
    SendForwardDone("r1", {42});
    SendForwardDone("r2", {142});
    ExecutionPlan p2 = PlanOnce();  // plan 2: both decode
    REQUIRE(FindForwardBatch(p2)->request_ids.size() == 2u);
    CHECK(scheduler_->RetractedSize() == 0u);
    SendForwardDone("r1", {43});
    SendForwardDone("r2", {143});

    // Plan 3 arms the oldest Decoding request, r1 -- quiescent, so it is
    // retracted at once, exemption notwithstanding -- while r2 decodes on.
    ExecutionPlan p3 = PlanOnce();
    CHECK(scheduler_->RetractedSize() == 1u);
    CHECK(FindForwardBatch(p3)->request_ids == std::vector<std::string>{"r2"});
    REQUIRE(FindSnapshotStore(p3) != nullptr);
    CHECK(FindSnapshotStore(p3)->request_ids == std::vector<std::string>{"r1"});
    AckImageStores(p3);
    const std::int32_t r1_tokens = scheduler_->RequestTokenSize("r1");

    // Plan 4 restores it (nothing blocks the restore); plan 5 decodes both.
    ExecutionPlan p4 = PlanOnce();
    REQUIRE(FindRestore(p4) != nullptr);
    CHECK(FindRestore(p4)->request_ids == std::vector<std::string>{"r1"});
    AckRestores(p4);
    SendForwardDone("r2", {144});
    ExecutionPlan p5 = PlanOnce();
    CHECK(FindForwardBatch(p5)->request_ids == (std::vector<std::string>{"r1", "r2"}));
    CHECK(scheduler_->RequestTokenSize("r1") == r1_tokens);
    // Both are in flight at plan 6: the armed victim (r1 again, the oldest)
    // sits the round out and is retracted at plan 7 once its result landed.
    SendForwardDone("r2", {145});
    ExecutionPlan p6 = PlanOnce();
    CHECK(scheduler_->RetractedSize() == 0u);
    {
        INFO("the armed victim sits out");
        CHECK(FindForwardBatch(p6)->request_ids == std::vector<std::string>{"r2"});
    }
    SendForwardDone("r1", {44});
    SendForwardDone("r2", {146});
    ExecutionPlan p7 = PlanOnce();
    CHECK(scheduler_->RetractedSize() == 1u);
    REQUIRE(FindSnapshotStore(p7) != nullptr);
    CHECK(FindSnapshotStore(p7)->request_ids == std::vector<std::string>{"r1"});
}

// ---------------------------------------------------------------------------
// Abort-mid-flight pool balance: abort mid-chunked-prefill or mid-decode must
// return every page to the pool.
// ---------------------------------------------------------------------------
TEST_CASE_METHOD(scheduler_test::Prepared<ChunkedPrefillSuite>,
                 "ChunkedPrefillSuite.AbortMidPrefillRestoresPoolBaseline") {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();

    // 12 tokens (6 pages), max_scheduled_tokens=4 -> abort lands mid-prefill.
    Submit(MakeRequestSpec("r1", /*num_pages=*/6));
    PlanOnce();  // chunk 1
    PlanOnce();  // chunk 2 -> still Prefilling
    CHECK(scheduler_->AvailableLcmBlocks() < free_at_start);

    SendAbort(*scheduler_, "r1");
    DrainForwardResults("r1");
    PlanOnce();  // reap the aborted request
    CHECK(scheduler_->DecodingSize() == 0u);
    {
        INFO("abort mid-prefill must return every page (both groups) to the pool");
        CHECK(scheduler_->AvailableLcmBlocks() == free_at_start);
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<ChunkedPrefillSuite>,
                 "ChunkedPrefillSuite.AbortDuringDecodeRestoresPoolBaseline") {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();

    Submit(MakeRequestSpec("r1", /*num_pages=*/2));
    PlanOnce();  // single-chunk prefill (4 tokens)
    SendForwardDone("r1", {42});
    PlanOnce();  // decode step
    SendForwardDone("r1", {43});
    CHECK(scheduler_->AvailableLcmBlocks() < free_at_start);

    SendAbort(*scheduler_, "r1");
    PlanOnce();
    {
        INFO("abort during decode must return every page to the pool");
        CHECK(scheduler_->AvailableLcmBlocks() == free_at_start);
    }
}

// Admission owns the prepared refs before the event. If the independent request
// slot allocation fails, event destruction releases those refs through RAII.
TEST_CASE("EventFailurePath.ReqPoolExhaustionAtFirstChunkLeavesPoolBalanced") {
    BlockPool pool(/*num_lcm_blocks=*/31, {1, 1});  // Pages are not the constraint.
    std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = 4,
                       .cache_blocks_per_lcm_block = 1,
                       .block_granularity = 2},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    ReqPoolAllocator req_pool{1};
    ReqPoolIndex held = req_pool.Allocate();  // exhaust the single slot
    REQUIRE(req_pool.AvailableSlots() == 0);

    RequestSpec spec{.request_id = "r1", .tokens = MakeAlignedTokens(/*num_pages=*/2, /*granularity=*/2)};
    Request request{spec, /*prefix_granularity=*/2, /*awaits_bootstrap=*/false};
    std::vector<BlockTable> tables(coordinator.NumGroups());
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/4));
    REQUIRE(pool.NumEmptyLcmBlocks() == 27);

    CHECK_THROWS_AS(
        request.Apply(fsm::SchedulePrefillFirstChunkEvent{/*tokens_this_round=*/4,
                                                          /*reserve_num_tokens_in_next_schedule_event=*/1, &req_pool,
                                                          fsm::PrefillSource::kLocal, &coordinator, std::move(tables),
                                                          /*hit_tokens=*/0,
                                                          /*cache_progress=*/{},
                                                          /*copy_in_blocks=*/{},
                                                          /*load_pairs=*/{}, /*awaits_result=*/false}),
        std::runtime_error);
    {
        INFO("a failed req-pool Allocate must not leak block-pool pages");
        CHECK(pool.NumEmptyLcmBlocks() == 31);
    }

    CHECK_NOTHROW(request.Apply(fsm::AbortEvent{&coordinator}));
    CHECK(request.Is<fsm::Finished>());
    CHECK(pool.NumEmptyLcmBlocks() == 31);
}

// ---------------------------------------------------------------------------
// SWA off-by-one regression: decode admission slides at the number of tokens
// computed before the pending query.
// ---------------------------------------------------------------------------
TEST_CASE("SwaWindowBoundary.DecodeStepKeepsOldestInWindowPageAtPageBoundary") {
    BlockPool pool(/*num_lcm_blocks=*/32, {1, 1});
    std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = 4,
                       .cache_blocks_per_lcm_block = 1,
                       .block_granularity = 2},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(coordinator.NumGroups());
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/4));
    REQUIRE(AdmitForTest(coordinator, tables,
                         GroupDemand{
                             .extent = DenseGrowth{1},
                         },
                         RequestProgress{
                             .num_computed_tokens = 4,
                         }));

    const auto swa_slot_null = [&](std::int32_t i) { return !tables[1].Blocks()[i]; };
    REQUIRE(tables[1].NumBlocks() == 3);
    CHECK_FALSE(swa_slot_null(0));

    // N=5; keys [2,5] -> page 0 out: slot 0 punched, slot 1 kept.
    REQUIRE(AdmitForTest(coordinator, tables,
                         GroupDemand{
                             .extent = DenseGrowth{1},
                         },
                         RequestProgress{
                             .num_computed_tokens = 5,
                         }));
    CHECK(swa_slot_null(0));
    CHECK_FALSE(swa_slot_null(1));

    // N=6; keys [3,6]: key 3 still lives in page 1, so slot 1 survives.
    const std::int32_t free_before = pool.NumEmptyLcmBlocks();
    REQUIRE(AdmitForTest(coordinator, tables,
                         GroupDemand{
                             .extent = DenseGrowth{1},
                         },
                         RequestProgress{
                             .num_computed_tokens = 6,
                         }));
    {
        INFO("key 3 of the pending query lives in page 1; freeing it is the off-by-one");
        CHECK_FALSE(swa_slot_null(1));
    }
    CHECK(swa_slot_null(0));
    CHECK(pool.NumEmptyLcmBlocks() == free_before - 2);

    // N=7; keys [4,7] -> page 1 fully out, punched exactly now.
    REQUIRE(AdmitForTest(coordinator, tables,
                         GroupDemand{
                             .extent = DenseGrowth{1},
                         },
                         RequestProgress{
                             .num_computed_tokens = 7,
                         }));
    CHECK(swa_slot_null(1));
    CHECK_FALSE(swa_slot_null(2));

    for (const CacheBlockRef& block : tables[0].Blocks()) {
        CHECK(block);
    }
    coordinator.Free(tables);
}

// ---------------------------------------------------------------------------
// Physically-backed decode reservations cannot be stolen before consumption.
// ---------------------------------------------------------------------------
class PhysicalReserveSuite : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.prefix_granularity = 2;
        cfg.device_allocator.total_pages = 11;
        cfg.host_allocator.total_pages = 11;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.max_scheduled_tokens = 64;
        cfg.max_batch_size = 8;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.enable_l3_storage = false;
        cfg.disable_l2_cache = true;
        cfg.disable_prefix_cache = true;

        cfg.cache_groups = {
            MakeGroup("full_a", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kFull),
            MakeGroup("full_b", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kFull),
        };
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<PhysicalReserveSuite>,
                 "PhysicalReserveSuite.LaterRequestCannotStealReservedDecodeHeadroom") {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();
    REQUIRE(free_at_start == 10);

    // a: exact admission acquires 6 prefill blocks plus 2 decode-reserve
    // blocks, leaving 2. b needs 4 and must defer.
    Submit(MakeRequestSpec("a", /*num_pages=*/3));
    Submit(MakeRequestSpec("b", /*num_pages=*/1, /*start=*/101));
    ExecutionPlan round1 = PlanOnce();
    const ForwardBatch* op1 = FindForwardBatch(round1);
    REQUIRE(op1 != nullptr);
    {
        INFO("b must not be admitted into a's reserved decode blocks");
        REQUIRE(op1->request_ids.size() == 1u);
    }
    CHECK(op1->request_ids.at(0) == "a");
    CHECK(scheduler_->WaitingSize() == 1u);
    CHECK(scheduler_->AvailableLcmBlocks() == 2);

    // a's decode transition consumes its already-owned reservation.
    SendForwardDone("a", {99});
    ExecutionPlan round2 = PlanOnce();
    const ForwardBatch* op2 = FindForwardBatch(round2);
    REQUIRE(op2 != nullptr);
    {
        INFO("a's decode must proceed into its reserved pages");
        REQUIRE(op2->request_ids.size() == 1u);
    }
    CHECK(op2->request_ids.at(0) == "a");
    CHECK(scheduler_->AvailableLcmBlocks() == 2);
    CHECK(scheduler_->WaitingSize() == 1u);

    SendForwardDone("a", {100});
    SendFinish("a");
    ExecutionPlan round3 = PlanOnce();
    const ForwardBatch* op3 = FindForwardBatch(round3);
    REQUIRE(op3 != nullptr);
    REQUIRE(op3->request_ids.size() == 1u);
    CHECK(op3->request_ids.at(0) == "b");

    SendForwardDone("b", {142});
    SendFinish("b");
    PlanOnce();
    CHECK(scheduler_->AvailableLcmBlocks() == free_at_start);
}

TEST_CASE_METHOD(scheduler_test::Prepared<PhysicalReserveSuite>,
                 "PhysicalReserveSuite.AbortWithOutstandingReservationLeavesNoPhantom") {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();
    REQUIRE(free_at_start == 10);

    // a owns a 2-block physical decode reservation (see above).
    Submit(MakeRequestSpec("a", /*num_pages=*/3));
    PlanOnce();
    CHECK(scheduler_->AvailableLcmBlocks() == 2);

    // Abort before the reserve is consumed: RAII must release it too.
    SendAbort(*scheduler_, "a");
    DrainForwardResults("a");
    PlanOnce();  // reap
    CHECK(scheduler_->AvailableLcmBlocks() == free_at_start);

    // b needs the whole pool: gate 2*ceil(9/2) = 10 <= 10 only without a phantom.
    Submit(MakeRequestSpec("b", /*num_pages=*/4, /*start=*/101));
    ExecutionPlan plan = PlanOnce();
    const ForwardBatch* op = FindForwardBatch(plan);
    REQUIRE(op != nullptr);
    {
        INFO("a leaked reservation would defer b forever");
        REQUIRE(op->request_ids.size() == 1u);
    }
    CHECK(op->request_ids.at(0) == "b");
    CHECK(scheduler_->AvailableLcmBlocks() == 0);

    SendForwardDone("b", {142});
    SendFinish("b");
    PlanOnce();
    CHECK(scheduler_->AvailableLcmBlocks() == free_at_start);
}

}  // namespace tokenspeed::test
