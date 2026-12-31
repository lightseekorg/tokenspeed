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

// Recurrent-state groups through the Scheduler: the two-slot table (slot 0
// the checkpoint a forward reads, slot 1 the block it writes) rotating through
// prefill chunks, the first decode and later decodes; natural checkpoints
// published at prompt end, finish and retraction only; hits resuming from
// them; the two-blocks-per-request capacity; the retraction image of both
// slots; and the dead prompt ends and finishes the in-forward checkpoint
// skips, with the short prompt ends the P role may drop beside them.

#include <iostream>
#include "parameterized_test.h"
#include <array>
#include "scheduler_test.h"

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "integration_test_helper.h"

namespace tokenspeed::test {

class StateCheckpointSuite : public SchedulerTestSuite {
protected:
    static constexpr std::int32_t kP = 4;

    // These cache probes cancel to reclaim capacity. Retire the queued
    // forwards and, on P, the transfer before probing the next request.
    void AbortAndRetire(const std::string& id) {
        SendAbortEvent(id);
        if (config_.role == Role::kP) {
            ExecutionEvent event;
            event.With(pd::TransferStoppedEvent{id});
            scheduler_->Advance(std::move(event));
        }
        DrainForwardResults(id);
        CHECK_FALSE(scheduler_->PdTransferPinned(id));
    }

    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.prefix_granularity = kP;
        cfg.device_allocator.total_pages = 257;
        cfg.host_allocator.total_pages = 257;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.max_scheduled_tokens = 8;
        cfg.max_batch_size = 2;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.disable_l2_cache = true;
        for (const std::string id : {"full", "state0", "state1", "state2"}) {
            const bool is_state = id != "full";
            cfg.cache_groups.push_back(CacheGroupConfig{
                .group_id = id,
                .block_granularity = is_state ? 0 : kP,
                .total_pages = cfg.device_allocator.total_pages,
                .attn_kind = is_state ? AttnKind::kState : AttnKind::kFull,
            });
        }
        SetTestSnapshotPool(cfg);
        return cfg;
    }

    void Reset(bool host_cache, std::int32_t decode_width) {
        config_ = WithHostPackingFromDevice(MakeConfig());
        config_.disable_l2_cache = !host_cache;
        config_.decode_input_tokens = decode_width;
        scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
    }

    static RequestSpec RequestWithTokens(const std::string& id, std::vector<std::int32_t> tokens) {
        return RequestSpec{.request_id = id, .tokens = std::move(tokens), .max_new_tokens = 32};
    }

    // The P role's peer events: the bootstrap a prompt waits for before its
    // admission, and the ACK of the KV transfer that finishes it.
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

    static std::vector<std::int32_t> StateRow(const ForwardBatch& batch, const std::string& group,
                                              const std::string& id) {
        const auto it = std::ranges::find(batch.request_ids, id);
        REQUIRE(it != batch.request_ids.end());
        return batch.BlockTables().at(group).at(static_cast<std::size_t>(it - batch.request_ids.begin()));
    }

    // Plans one round and returns the state0 row of `id`, which must be in
    // the batch.
    std::vector<std::int32_t> PlanAndStateRow(const std::string& id, ExecutionPlan* plan_out = nullptr) {
        ExecutionPlan plan = PlanOnce();
        AckWriteBacks(plan);
        const ForwardBatch* batch = FindForwardBatch(plan);
        REQUIRE(batch != nullptr);
        std::vector<std::int32_t> row = StateRow(*batch, "state0", id);
        if (plan_out != nullptr) {
            *plan_out = std::move(plan);
        }
        return row;
    }

    // Submits a prompt, plans one round and reports where its first chunk
    // resumed and the state0 row it was given, then aborts it.
    struct Resume {
        std::int32_t prefix_tokens{-1};
        std::vector<std::int32_t> state_row;
        std::int32_t load_rows{0};
    };
    Resume Probe(const std::string& id, std::vector<std::int32_t> tokens) {
        Submit(RequestWithTokens(id, std::move(tokens)));
        if (config_.role == Role::kP) {
            SendBootstrapped(id);
        }
        const ExecutionPlan plan = PlanOnce();
        const ForwardBatch* batch = FindForwardBatch(plan);
        Resume resume;
        if (batch == nullptr) {
            return resume;
        }
        const auto it = std::ranges::find(batch->request_ids, id);
        if (it == batch->request_ids.end()) {
            return resume;
        }
        const auto row = static_cast<std::size_t>(it - batch->request_ids.begin());
        resume.prefix_tokens = batch->extend_prefix_lens.at(row);
        resume.state_row = batch->BlockTables().at("state0").at(row);
        for (const CacheOperation& operation : ExtractCacheOpsOfKind<LoadBackBatch>(plan)) {
            const auto& load = std::get<LoadBackBatch>(operation);
            for (std::size_t i = 0; i < load.op_ids.size(); ++i) {
                resume.load_rows += static_cast<std::int32_t>(load.src_pages[i].size());
                SendLoadBackDone(load.op_ids[i]);
            }
        }
        AckWriteBacks(plan);
        AbortAndRetire(id);
        PlanOnce();
        return resume;
    }
};

class AlignedStateCheckpointSuite : public StateCheckpointSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = StateCheckpointSuite::MakeConfig();
        cfg.prefix_granularity = 128;
        cfg.max_scheduled_tokens = 16384;
        // An aligned grain requires the consumer that writes the checkpoint block.
        cfg.state_checkpoint_in_forward = true;
        for (auto& group : cfg.cache_groups) {
            if (group.attn_kind == AttnKind::kState) {
                group.checkpoint_granularity = 4096;
            } else {
                group.block_granularity = 128;
            }
        }
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<AlignedStateCheckpointSuite>,
                 "AlignedStateCheckpointSuite.FullPromptAlwaysRecomputesTheLastSegmentAndNeverHitsATail") {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    Submit(RequestWithTokens("seed", MakeTokens(8192)));
    std::map<std::int32_t, std::int32_t> checkpoints;
    {
        ExecutionPlan plan;
        auto state = PlanAndStateRow("seed", &plan);
        const auto* batch = FindForwardBatch(plan);
        REQUIRE(batch != nullptr);
        REQUIRE(batch->extend_prefix_lens.size() == 1u);
        CHECK(batch->extend_prefix_lens[0] == 0);
        CHECK(batch->input_lengths[0] == 8192);
        REQUIRE(state.size() == 3u);
        CHECK(state[2] != state[0]);
        CHECK(state[2] != state[1]);
        CHECK(std::ranges::count(plan.pages_to_zero.at("state0"), state[2]) == 1);
        checkpoints[4096] = state.at(2);
        checkpoints[8192] = state.at(1);
        SendForwardDone("seed", {99});
    }
    SendFinish("seed");
    PlanOnce();
    // Cache lookup is real: no manufactured hits or injected checkpoint keys.
    for (const auto& [length, expected] : std::vector<std::pair<int, int>>{
             {4096, 0}, {4097, 4096}, {8191, 4096}, {8192, 4096}, {8193, 8192}, {12288, 8192}}) {
        const Resume hit = Probe("probe-" + std::to_string(length), MakeTokens(length));
        {
            INFO("prompt=" << length);
            CHECK(hit.prefix_tokens == expected);
        }
        if (expected != 0) {
            CHECK(hit.state_row.at(0) == checkpoints.at(expected));
        }
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<AlignedStateCheckpointSuite>,
                 "AlignedStateCheckpointSuite.OnlyTheLastSegmentEntranceIsPublishedBeforeThePromptEnd") {
    for (const std::int32_t budget : {4096, 16384, 32768}) {
        INFO(budget);
        config_ = MakeConfig();
        config_.max_scheduled_tokens = budget;
        config_.device_allocator.total_pages = 1025;
        config_.host_allocator.total_pages = 1025;
        for (auto& group : config_.cache_groups) {
            group.total_pages = 1025;
        }
        SetTestSnapshotPool(config_);
        scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
        Submit(RequestWithTokens("seed", MakeTokens(16385)));
        std::int32_t saved_state = -1;
        for (std::int32_t begin = 0; begin < 16385;) {
            ExecutionPlan plan;
            const auto state = PlanAndStateRow("seed", &plan);
            const auto* batch = FindForwardBatch(plan);
            REQUIRE(batch != nullptr);
            CHECK(batch->extend_prefix_lens == std::vector<std::int32_t>{begin});
            const std::int32_t length = std::min(budget, 16385 - begin);
            CHECK(batch->input_lengths == std::vector<std::int32_t>{length});
            begin += length;
            if (begin >= 16384 && saved_state < 0) {
                saved_state = state.at(begin == 16384 ? 1 : 2);
            }
            SendForwardDone("seed", begin == 16385 ? std::vector<std::int32_t>{99} : std::vector<std::int32_t>{});
        }
        SendFinish("seed");
        PlanOnce();
        for (const auto& [length, expected] : std::vector<std::pair<int, int>>{
                 {4097, 0}, {8193, 0}, {12289, 0}, {16384, 0}, {16385, 16384}, {20480, 16384}}) {
            const Resume hit = Probe("probe-" + std::to_string(length), MakeTokens(length));
            {
                INFO("prompt=" << length);
                CHECK(hit.prefix_tokens == expected);
            }
            if (expected != 0) {
                CHECK(hit.state_row.at(0) == saved_state);
            }
        }
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<AlignedStateCheckpointSuite>,
                 "AlignedStateCheckpointSuite.A4097TokenRequestSavesItsInteriorCheckpointInOneForward") {
    config_ = MakeConfig();
    config_.max_scheduled_tokens = 8192;
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
    Submit(RequestWithTokens("a", MakeTokens(1808)));
    Submit(RequestWithTokens("b", MakeTokens(4097, 100000)));
    const ExecutionPlan first = PlanOnce();
    const auto* batch = FindForwardBatch(first);
    REQUIRE(batch != nullptr);
    CHECK(batch->request_ids == std::vector<std::string>({"a", "b"}));
    CHECK(batch->input_lengths == std::vector<std::int32_t>({1808, 4097}));
    {
        INFO("padding is not an allocated checkpoint");
        CHECK(StateRow(*batch, "state0", "a").at(2) <= 0);
    }
    const auto checkpoint = StateRow(*batch, "state0", "b").at(2);
    SendForwardDone("a", {99});
    SendFinish("a");
    SendForwardDone("b", {99});
    SendFinish("b");
    PlanOnce();
    const Resume hit = Probe("probe", MakeTokens(4097, 100000));
    CHECK(hit.prefix_tokens == 4096);
    CHECK(hit.state_row.at(0) == checkpoint);
}

TEST_CASE_METHOD(scheduler_test::Prepared<AlignedStateCheckpointSuite>,
                 "AlignedStateCheckpointSuite.RejectsGdsWithoutPrefixCacheBeforeBuildingPools") {
    auto cfg = MakeConfig();
    cfg.state_checkpoint_in_forward = false;
    cfg.disable_prefix_cache = true;
    cfg.prefix_cache_evict_policy = "gds";
    cfg.prefix_cache_gds_prefill_cost = std::array<double, 2>{1, 0};
    try {
        Scheduler scheduler{cfg};
        FAIL("GDS cannot retain unpublished prefixes");
    } catch (const std::invalid_argument& error) {
        CHECK(std::string{error.what()}.find("gds requires prefix caching") != std::string::npos);
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<AlignedStateCheckpointSuite>,
                 "AlignedStateCheckpointSuite.RejectsBudgetSmallerThanOneSegment") {
    auto cfg = MakeConfig();
    cfg.max_scheduled_tokens = 4095;
    CHECK_THROWS_AS(Scheduler{cfg}, std::invalid_argument);
}

TEST_CASE_METHOD(scheduler_test::Prepared<AlignedStateCheckpointSuite>,
                 "AlignedStateCheckpointSuite.InteriorCheckpointSurvivesRotationAndHostOffload") {
    for (const bool host_cache : {false, true}) {
        Reset(host_cache, /*decode_width=*/1);
        Submit(RequestWithTokens("seed", MakeTokens(8192)));
        ExecutionPlan plan;
        const auto first = PlanAndStateRow("seed", &plan);
        REQUIRE(first.size() == 3u);
        SendForwardDone("seed", {99});
        const auto decode = PlanAndStateRow("seed", &plan);
        {
            INFO("the transient output leaves the request after publication");
            REQUIRE(decode.size() == 2u);
        }
        CHECK(decode[0] == first[1]);
        {
            INFO("the published checkpoint is immutable");
            CHECK(decode[1] != first[2]);
        }
        SendForwardDone("seed", {100});
        SendFinish("seed");
        AckWriteBacks(PlanOnce());
        if (host_cache) {
            REQUIRE(scheduler_->ClearL1Cache());
        }
        const Resume hit = Probe("hit", MakeTokens(8192));
        CHECK(hit.prefix_tokens == 4096);
        if (host_cache) {
            {
                INFO("KV pages plus the interior state of every group");
                CHECK(hit.load_rows >= 32 + 3);
            }
        } else {
            CHECK(hit.state_row.at(0) == first[2]);
        }
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<AlignedStateCheckpointSuite>,
                 "AlignedStateCheckpointSuite.AbortDoesNotPublishTheInteriorOutput") {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    const auto empty = scheduler_->EmptyLcmBlocks();
    Submit(RequestWithTokens("seed", MakeTokens(8192)));
    REQUIRE(PlanAndStateRow("seed").size() == 3u);
    SendForwardDone("seed", {99});
    AbortAndRetire("seed");
    PlanOnce();
    CHECK(scheduler_->EmptyLcmBlocks() == empty);
    CHECK(Probe("miss", MakeTokens(8192)).prefix_tokens == 0);
}

TEST_CASE_METHOD(scheduler_test::Prepared<AlignedStateCheckpointSuite>,
                 "AlignedStateCheckpointSuite.PrefillResultsDoNotPublishWithoutAFollowingAdmission") {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    Submit(RequestWithTokens("seed", MakeTokens(8192)));
    REQUIRE(PlanAndStateRow("seed").size() == 3u);
    SendForwardDone("seed", {8193});
    // A result advances the request, but publication remains in admission.
    // Abort before the next admission drops the still-private checkpoint.
    AbortAndRetire("seed");
    PlanOnce();
    CHECK(Probe("miss", MakeTokens(8193)).prefix_tokens == 0);
}

TEST_CASE_METHOD(scheduler_test::Prepared<AlignedStateCheckpointSuite>,
                 "AlignedStateCheckpointSuite.FirstDecodeAdmissionDeliversThePrecedingPrefillCheckpoints") {
    for (const bool prefill_landed : {false, true}) {
        INFO(prefill_landed);
        Reset(/*host_cache=*/false, /*decode_width=*/1);
        Submit(RequestWithTokens("seed", MakeTokens(8192)));
        const auto prefill_state = PlanAndStateRow("seed");
        REQUIRE(prefill_state.size() == 3u);
        if (prefill_landed) {
            SendForwardDone("seed", {8193});
        }
        const auto decode_state = PlanAndStateRow("seed");
        REQUIRE(decode_state.size() == 2u);
        CHECK(decode_state[0] == prefill_state[1]);
        CHECK(decode_state[1] != prefill_state[1]);
        // Stream order permits publication of the previous plan's outputs
        // before its CPU result lands. No checkpoint travels on that result.
        AbortAndRetire("seed");
        PlanOnce();
        const Resume interior = Probe("interior", MakeTokens(8192));
        CHECK(interior.prefix_tokens == 4096);
        REQUIRE_FALSE(interior.state_row.empty());
        CHECK(interior.state_row[0] == prefill_state[2]);
        const Resume endpoint = Probe("endpoint", MakeTokens(8193));
        CHECK(endpoint.prefix_tokens == 8192);
        REQUIRE_FALSE(endpoint.state_row.empty());
        CHECK(endpoint.state_row[0] == prefill_state[1]);
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<AlignedStateCheckpointSuite>,
                 "AlignedStateCheckpointSuite.DecodeRoleDoesNotPublishTheTransferredPromptState") {
    config_ = MakeConfig();
    config_.role = Role::kD;
    for (auto& group : config_.cache_groups) {
        group.transfer_policy =
            group.attn_kind == AttnKind::kState ? CacheTransferPolicy::LatestSnapshot : CacheTransferPolicy::FullSuffix;
    }
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
    Submit(RequestWithTokens("seed", MakeTokens(8192)));
    ExecutionEvent bootstrap;
    bootstrap.With(pd::BootstrappedEvent{"seed"});
    scheduler_->Advance(std::move(bootstrap));
    REQUIRE(PlanOnce().remote_prefill.has_value());
    ExecutionEvent remote_done;
    remote_done.With(pd::RemotePrefillDoneEvent{"seed", 8193});
    scheduler_->Advance(std::move(remote_done));
    REQUIRE(FindForwardBatch(PlanOnce()) != nullptr);
    SendForwardDone("seed", {8194});
    SendFinish("seed");
    PlanOnce();
    Submit(RequestWithTokens("probe", MakeTokens(8192)));
    ExecutionEvent probe_bootstrap;
    probe_bootstrap.With(pd::BootstrappedEvent{"probe"});
    scheduler_->Advance(std::move(probe_bootstrap));
    const ExecutionPlan probe = PlanOnce();
    REQUIRE(probe.remote_prefill.has_value());
    // D may still reuse KV pages. A cached prompt-end State would instead
    // appear in slot 0 and cause that group's transfer to be omitted.
    CHECK(StateRow(*probe.remote_prefill, "state0", "probe").at(0) <= 0);
}

TEST_CASE_METHOD(scheduler_test::Prepared<AlignedStateCheckpointSuite>,
                 "AlignedStateCheckpointSuite.DecodeCannotPublishAnAlignedFrontierAtFinish") {
    for (const bool host_cache : {false, true}) {
        for (const bool finish_in_flight : {false, true}) {
            for (const std::int32_t prompt : {4095, 8191}) {
                INFO("host=" << host_cache << " in_flight=" << finish_in_flight << " prompt=" << prompt);
                config_ = MakeConfig();
                config_.disable_l2_cache = !host_cache;
                config_.enable_mixed_prefill_decode = true;
                config_.decode_input_tokens = 1;
                scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
                Submit(RequestWithTokens("seed", MakeTokens(prompt)));
                const ExecutionPlan prefill = PlanOnce();
                REQUIRE(FindForwardBatch(prefill) != nullptr);
                SendForwardDone("seed", {prompt + 1});
                AckWriteBacks(PlanOnce());  // may publish the preceding prefill checkpoint only
                if (finish_in_flight) {
                    SendFinish("seed");
                }
                SendForwardDone("seed", {prompt + 2});  // decode consumed one token: frontier 4096 or 8192
                if (!finish_in_flight) {
                    SendFinish("seed");
                }
                AckWriteBacks(PlanOnce());
                if (host_cache) {
                    REQUIRE(scheduler_->ClearL1Cache());
                }
                {
                    INFO("only the prefill-created entrance may be reused, not the aligned decode state");
                    CHECK(Probe("hit", MakeTokens(prompt + 2)).prefix_tokens == prompt / 4096 * 4096);
                }
            }
        }
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<AlignedStateCheckpointSuite>,
                 "AlignedStateCheckpointSuite.RetractedDecodeStateRestoresPrivatelyWithoutBecomingAPrefixHit") {
    config_ = MakeConfig();
    config_.disable_l2_cache = false;
    config_.debug_force_retraction_interval = 3;
    config_.decode_input_tokens = 1;
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
    Submit(RequestWithTokens("seed", MakeTokens(4095)));
    const ExecutionPlan prefill = PlanOnce();  // plan 1: prefill
    REQUIRE(FindForwardBatch(prefill) != nullptr);
    AckWriteBacks(prefill);
    SendForwardDone("seed", {4096});
    const ExecutionPlan decode = PlanOnce();  // plan 2: decode consumes token 4096
    REQUIRE(FindForwardBatch(decode) != nullptr);
    AckWriteBacks(decode);
    SendForwardDone("seed", {4097});
    const ExecutionPlan retraction = PlanOnce();  // plan 3: frontier 4096
    REQUIRE(scheduler_->RetractedSize() == 1u);
    REQUIRE(FindSnapshotStore(retraction) != nullptr);
    AckImageStores(retraction);
    const ExecutionPlan readmit = PlanOnce();
    REQUIRE(FindRestore(readmit) != nullptr);
    AckRestores(readmit);
    const auto restored_state = PlanAndStateRow("seed");
    {
        INFO("the request can still resume its private decode state");
        REQUIRE(restored_state.at(1) > 0);
    }
    SendForwardDone("seed", {4098});
    AbortAndRetire("seed");
    {
        INFO("the decode image is not a canonical prefill checkpoint");
        CHECK(Probe("miss", MakeTokens(4097)).prefix_tokens == 0);
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<AlignedStateCheckpointSuite>,
                 "AlignedStateCheckpointSuite.AFinalTailDoesNotAlignTheNextRequestsPackedOffset") {
    for (const bool resumed : {false, true}) {
        for (const std::int32_t budget : {4096, 8192}) {
            for (const std::int32_t tail : {1, 63, 64, 65, 1808, 4095, 4096}) {
                INFO("resumed=" << resumed << " budget=" << budget << " tail=" << tail);
                config_ = MakeConfig();
                config_.max_scheduled_tokens = budget;
                scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
                if (resumed) {
                    Submit(RequestWithTokens("seed", MakeTokens(4096)));
                    const ExecutionPlan first = PlanOnce();
                    const auto* batch = FindForwardBatch(first);
                    REQUIRE(batch != nullptr);
                    CHECK(batch->request_ids == std::vector<std::string>{"seed"});
                    CHECK(batch->input_lengths == std::vector<std::int32_t>{4096});
                    SendForwardDone("seed", {99});
                    SendFinish("seed");
                    PlanOnce();
                }
                Submit(RequestWithTokens("a", MakeTokens((resumed ? 4096 : 0) + tail)));
                Submit(RequestWithTokens("b", MakeTokens(8193, 100000)));
                const ExecutionPlan plan = PlanOnce();
                const auto* batch = FindForwardBatch(plan);
                REQUIRE(batch != nullptr);
                const bool b_fits = budget - tail >= 4096;
                CHECK(batch->request_ids ==
                      (b_fits ? std::vector<std::string>({"a", "b"}) : std::vector<std::string>({"a"})));
                CHECK(batch->input_lengths ==
                      (b_fits ? std::vector<std::int32_t>({tail, 4096}) : std::vector<std::int32_t>({tail})));
                CHECK(batch->extend_prefix_lens == (b_fits ? std::vector<std::int32_t>({resumed ? 4096 : 0, 0})
                                                           : std::vector<std::int32_t>({resumed ? 4096 : 0})));
                auto expected_ids = MakeTokens(tail, resumed ? 4097 : 1);
                if (b_fits) {
                    const auto b_ids = MakeTokens(4096, 100000);
                    expected_ids.insert(expected_ids.end(), b_ids.begin(), b_ids.end());
                }
                CHECK(batch->input_ids == expected_ids);
                const std::string key = std::string(resumed ? "resumed" : "cold") + "_budget_" +
                                        std::to_string(budget) + "_tail_" + std::to_string(tail);
                std::cout << key << "="
                          << (b_fits ? "a=" + std::to_string(tail) + ",b=4096,b_packed_offset=" + std::to_string(tail) +
                                           ",b_prefix=0"
                                     : "a=" + std::to_string(tail) + ",b=wait")
                          << '\n';
                // There is no batch padding after A. B waits only when its
                // complete next segment cannot fit in the remaining budget.
                SendForwardDone("a", {99});
                SendFinish("a");
                if (b_fits) {
                    SendForwardDone("b");
                }
                const ExecutionPlan next = PlanOnce();
                const auto* next_batch = FindForwardBatch(next);
                REQUIRE(next_batch != nullptr);
                CHECK(next_batch->request_ids == std::vector<std::string>{"b"});
                const std::int32_t next_length = b_fits && budget == 8192 ? 4097 : (budget == 8192 ? 8192 : 4096);
                CHECK(next_batch->input_lengths == std::vector<std::int32_t>{next_length});
                CHECK(next_batch->extend_prefix_lens == (std::vector<std::int32_t>{b_fits ? 4096 : 0}));
                CHECK(next_batch->input_ids == (MakeTokens(next_length, b_fits ? 104096 : 100000)));
                AbortAndRetire("b");
                PlanOnce();
            }
        }
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointSuite>,
                 "StateCheckpointSuite.TwoSlotsRotateThroughChunksTheFirstDecodeAndLaterDecodes") {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    // A 10-token prompt under an 8-token chunk: chunk [0, 8), chunk [8, 10),
    // then decode steps.
    Submit(RequestWithTokens("r", MakeTokens(10)));
    ExecutionPlan plan;
    const std::vector<std::int32_t> chunk1 = PlanAndStateRow("r", &plan);
    REQUIRE(chunk1.size() == 2u);
    {
        INFO("no checkpoint: the first chunk leaves slot 0 null (zero state)");
        CHECK(chunk1[0] == 0);
    }
    CHECK(chunk1[1] > 0);
    {
        INFO("only the live slot is allocated on cold start");
        CHECK(plan.pages_to_zero.at("state0") == std::vector<std::int32_t>{chunk1[1]});
    }
    SendForwardDone("r");

    // An ordinary intermediate chunk evolves slot 1 in place (kRelease) without
    // allocating a second State block.
    const std::vector<std::int32_t> chunk2 = PlanAndStateRow("r", &plan);
    {
        INFO("an ordinary intermediate chunk evolves slot 1 in place");
        CHECK(chunk2 == (std::vector<std::int32_t>{0, chunk1[1]}));
    }
    CHECK(plan.pages_to_zero.at("state0").empty());
    {
        INFO("an ordinary chunk end publishes nothing");
        CHECK(plan.pages_to_copy.at("full").empty());
    }
    CHECK(scheduler_->TailEntries() == 0u);
    SendForwardDone("r", {101});

    // The first decode is the prompt end: the state the second chunk wrote
    // is published and rotated into slot 0, the decode writes a fresh slot
    // 1, and the partial KV page is published with a copy-in.
    const std::vector<std::int32_t> decode1 = PlanAndStateRow("r", &plan);
    {
        INFO("the prompt-end state is the first decode's input");
        CHECK(decode1[0] == chunk2[1]);
    }
    CHECK(decode1[1] > 0);
    CHECK(decode1[1] != decode1[0]);
    {
        INFO("the partial page [8, 10) moves to a private copy");
        CHECK(plan.pages_to_copy.at("full").size() == 1u);
    }
    {
        INFO("a state block is never copied");
        CHECK(plan.pages_to_copy.at("state0").empty());
    }
    CHECK(scheduler_->TailEntries() == 1u);
    SendForwardDone("r", {102});

    // Every later decode writes slot 1 in place; slot 0 is released.
    const std::vector<std::int32_t> decode2 = PlanAndStateRow("r", &plan);
    CHECK(decode2 == (std::vector<std::int32_t>{0, decode1[1]}));
    CHECK(plan.pages_to_zero.at("state0").empty());
    SendForwardDone("r", {103});
    CHECK(PlanAndStateRow("r") == decode2);
    SendForwardDone("r", {104});

    // Another prompt sharing the ten prompt tokens resumes at the published
    // prompt-end state; one sharing only the first chunk finds no
    // checkpoint at 8 and starts over (with the junction at 8).
    const Resume at_prompt_end = Probe("hit", {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 77, 78});
    CHECK(at_prompt_end.prefix_tokens == 10);
    {
        INFO("resumes from the published checkpoint");
        CHECK(at_prompt_end.state_row.at(0) == decode1[0]);
    }
    const Resume at_chunk_end = Probe("miss", {1, 2, 3, 4, 5, 6, 7, 8, 77, 78, 79, 80});
    CHECK(at_chunk_end.prefix_tokens == 0);
    {
        INFO("a fresh zero state, not a checkpoint");
        CHECK(at_chunk_end.state_row.at(0) != decode1[0]);
    }

    // The two probes above each planned a decode of r; both land before the
    // finish, which publishes the frontier (15 computed tokens: the prompt
    // and the five consumed generated tokens) and its state.
    SendForwardDone("r", {105});
    SendForwardDone("r", {106});
    SendFinish("r");
    PlanOnce();
    CHECK(scheduler_->TailEntries() == 2u);
    const Resume at_finish = Probe("finish-hit", {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 101, 102, 103, 104, 105, 77});
    CHECK(at_finish.prefix_tokens == 15);
    {
        INFO("the live slot published at finish");
        CHECK(at_finish.state_row.at(0) == decode1[1]);
    }
    {
        INFO("every block is cache-only or free");
        CHECK(scheduler_->AvailableLcmBlocks() == config_.device_allocator.NumUsableBlocks());
    }
}

// The in-forward State checkpoint (SchedulerConfig::state_checkpoint_in_forward):
// the forward that spans a long prompt's last page boundary before its
// replay tail also writes the state there, into a third block of every State
// group's row, without cutting a chunk; the request's next publication point
// publishes that block under the boundary's page hash.
class StateCheckpointInForwardSuite : public StateCheckpointSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = StateCheckpointSuite::MakeConfig();
        cfg.state_checkpoint_in_forward = true;
        return cfg;
    }

    // One prefill forward of a request, as the planner shaped it.
    struct Chunk {
        std::int32_t prefix_tokens{0};
        std::int32_t tokens{0};
        std::int32_t checkpoint_len{0};
        // The state0..state2 rows.
        std::vector<std::vector<std::int32_t>> state_rows;
        std::vector<std::int32_t> zeroed_state0;
        // The full group's row, the pages the forward and its PD transfer address.
        std::vector<std::int32_t> full_row;
    };

    // Plans `id`'s prefill from its hit to its end, alone in each batch,
    // landing every forward (the last with a sampled token).
    std::vector<Chunk> RunPrefill(const std::string& id, std::int32_t prompt_tokens) {
        std::vector<Chunk> chunks;
        std::int32_t scheduled = 0;
        for (int round = 0; scheduled < prompt_tokens && round < 16; ++round) {
            const ExecutionPlan plan = PlanOnce();
            const ForwardBatch* batch = FindForwardBatch(plan);
            REQUIRE((batch != nullptr && batch->request_ids == std::vector<std::string>{id}));
            Chunk chunk{.prefix_tokens = batch->extend_prefix_lens.at(0),
                        .tokens = batch->input_lengths.at(0),
                        .checkpoint_len = batch->extend_state_checkpoint_lens.at(0),
                        .zeroed_state0 = plan.pages_to_zero.at("state0"),
                        .full_row = batch->BlockTables().at("full").at(0)};
            for (const std::string group : {"state0", "state1", "state2"}) {
                chunk.state_rows.push_back(StateRow(*batch, group, id));
            }
            scheduled = chunk.prefix_tokens + chunk.tokens;
            chunks.push_back(std::move(chunk));
            SendForwardDone(id,
                            scheduled == prompt_tokens ? std::vector<std::int32_t>{900} : std::vector<std::int32_t>{});
            AckWriteBacks(plan);
        }
        return chunks;
    }

    // Parents held neither by a request's table nor as evictable cache: a
    // request's copy-in blocks, its pending in-forward checkpoint and its
    // hold on a cached input checkpoint.
    std::int32_t HeldOutsideTables() const {
        return config_.device_allocator.NumUsableBlocks() - scheduler_->AvailableLcmBlocks() -
               scheduler_->ActiveLcmBlocks();
    }
};

class ReservedDecodeCheckpointSuite : public StateCheckpointInForwardSuite {
protected:
    SchedulerConfig MakeConfig() override {
        auto cfg = StateCheckpointInForwardSuite::MakeConfig();
        cfg.prefix_granularity = 64;
        cfg.max_scheduled_tokens = 256;
        cfg.decode_input_tokens = 4;
        cfg.overlap_schedule_depth = 1;
        cfg.disable_l2_cache = false;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
        for (auto& group : cfg.cache_groups) {
            if (group.attn_kind != AttnKind::kState) {
                group.block_granularity = 64;
            }
        }
        return cfg;
    }
};

// Decode steps that consume their reserve in place keep the generated
// tokens' page hashes, and the finish publishes the frontier 545 -- its
// pages, its tail and its state -- where a prompt continuing the whole
// conversation resumes. With the in-forward checkpoint that finish, past the
// prompt end, publishes no tail and no state (a dead checkpoint), so the
// prompt resumes at the checkpoint 384 instead.
TEST_CASE_METHOD(scheduler_test::Prepared<ReservedDecodeCheckpointSuite>,
                 "ReservedDecodeCheckpointSuite.ReservedStepsKeepGeneratedHashesAndTheFinalStateReusable") {
    for (const bool in_forward : {false, true}) {
        INFO(in_forward);
        config_ = WithHostPackingFromDevice(MakeConfig());
        config_.state_checkpoint_in_forward = in_forward;
        scheduler_ = std::make_unique<Scheduler>(config_);
        std::vector<std::int32_t> tokens = MakeTokens(385);
        auto owner = RequestWithTokens("owner", tokens);
        owner.max_new_tokens = 512;
        Submit(owner);
        const auto chunks = RunPrefill("owner", 385);
        REQUIRE(chunks.size() == 2u);
        CHECK(chunks.back().checkpoint_len == (in_forward ? 128 : 0));
        tokens.push_back(900);

        std::int32_t live_state = 0;
        for (std::int32_t round = 0; round < 80; ++round) {
            const auto row = PlanAndStateRow("owner");
            REQUIRE(row.size() == 2u);
            REQUIRE(row[1] > 0);
            live_state = row[1];
            const std::vector<std::int32_t> accepted{1000 + 2 * round, 1001 + 2 * round};
            SendForwardDone("owner", accepted);
            tokens.insert(tokens.end(), accepted.begin(), accepted.end());
        }
        SendFinish("owner");
        AckWriteBacks(PlanOnce());

        const auto computed_tokens = static_cast<std::int32_t>(tokens.size()) - 1;
        tokens.push_back(2000);
        const auto resumed = Probe("reuse", tokens);
        CHECK(resumed.prefix_tokens == (in_forward ? 384 : computed_tokens));
        REQUIRE(resumed.state_row.size() == 2u);
        CHECK(resumed.state_row[0] == (in_forward ? chunks.back().state_rows[0].at(2) : live_state));
        CHECK(scheduler_->AvailableLcmBlocks() == config_.device_allocator.NumUsableBlocks());
    }
}

// Under the 8-token budget a 22-token prompt keeps its plain chunks 8, 8 and
// 6. The last one spans the boundary 20 and writes the state after its first
// 4 tokens into a third, freshly zeroed block of each State group's row. The
// finish publishes it, so the same prompt sent again, or one that changes
// only its last page, resumes at 20 -- by default both start over, like the
// "miss" probe of TwoSlotsRotateThroughChunksTheFirstDecodeAndLaterDecodes.
TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointInForwardSuite>,
                 "StateCheckpointInForwardSuite.ALongPromptWritesItsCheckpointInsideTheForwardThatSpansIt") {
    for (const bool host_cache : {false, true}) {
        INFO(host_cache);
        Reset(host_cache, /*decode_width=*/1);
        std::vector<std::int32_t> tokens = MakeTokens(22);
        Submit(RequestWithTokens("seed", tokens));
        const std::vector<Chunk> chunks = RunPrefill("seed", 22);
        {
            INFO("no extra chunk");
            REQUIRE(chunks.size() == 3u);
        }
        CHECK(chunks[0].tokens == 8);
        CHECK(chunks[1].tokens == 8);
        CHECK(chunks[2].tokens == 6);
        for (std::size_t i = 0; i < 2; ++i) {
            CHECK(chunks[i].checkpoint_len == 0);
            CHECK(chunks[i].state_rows[0].size() == 2u);
        }
        {
            INFO("the state after position 16 + 4");
            CHECK(chunks[2].checkpoint_len == 4);
        }
        std::vector<std::int32_t> checkpoint_blocks;
        for (const std::vector<std::int32_t>& row : chunks[2].state_rows) {
            REQUIRE(row.size() == 3u);
            CHECK(row[2] > 0);
            CHECK(row[2] != row[0]);
            CHECK(row[2] != row[1]);
            checkpoint_blocks.push_back(row[2]);
        }
        CHECK(std::ranges::count(chunks[2].zeroed_state0, checkpoint_blocks[0]) == 1);
        SendFinish("seed");
        AckWriteBacks(PlanOnce());

        const Resume resent = Probe("resent", tokens);
        CHECK(resent.prefix_tokens == 20);
        {
            INFO("resumes from the in-forward checkpoint");
            CHECK(resent.state_row.at(0) == checkpoint_blocks[0]);
        }
        tokens[20] = 991;
        tokens[21] = 992;
        const Resume changed = Probe("changed", tokens);
        CHECK(changed.prefix_tokens == 20);
        CHECK(changed.state_row.at(0) == checkpoint_blocks[0]);
        if (!host_cache) {
            {
                INFO("every block is cache-only or free");
                CHECK(scheduler_->AvailableLcmBlocks() == config_.device_allocator.NumUsableBlocks());
            }
        }
    }
}

class RetainedCheckpointRetrySuite : public StateCheckpointInForwardSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = StateCheckpointInForwardSuite::MakeConfig();
        // The smallest pool the startup bound admits r on: ten one-token
        // blocks of history, three for a tail handover and three for the
        // copy-in blocks beside it, and two slots per State group.
        cfg.device_allocator.total_pages = 23;
        cfg.host_allocator.total_pages = 23;
        cfg.max_scheduled_tokens = 8;
        cfg.prefix_replay_tokens = 1;
        for (CacheGroupConfig& group : cfg.cache_groups) {
            group.total_pages = cfg.device_allocator.total_pages;
            if (group.attn_kind == AttnKind::kFull) {
                // Allocate within a prefix page so the next decode can need a
                // block without completing another prefix hash.
                group.block_granularity = 1;
            } else {
                group.checkpoint_granularity = kP;
            }
        }
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<RetainedCheckpointRetrySuite>,
                 "RetainedCheckpointRetrySuite.DecodeAdmissionDropsAnOptionalCheckpointHoldWhenCapacityIsTight") {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    RequestSpec request = RequestWithTokens("r", MakeTokens(9));
    request.max_new_tokens = 0;
    Submit(request);

    const std::vector<Chunk> chunks = RunPrefill("r", 9);
    REQUIRE(chunks.size() == 2u);
    CHECK(chunks[0].tokens == 8);
    CHECK(chunks[1].prefix_tokens == 8);
    CHECK(chunks[1].tokens == 1);
    {
        INFO(
            "the prompt and its one-token decode reserve leave at most six blocks free; the checkpoint at 8 makes "
            "the prompt end 9 dead, so no admission holds a copy-in block for it");
        CHECK(scheduler_->AvailableLcmBlocks() <= 6);
    }
    const ExecutionPlan first_decode = PlanOnce();
    REQUIRE(FindForwardBatch(first_decode) != nullptr);
    REQUIRE(FindForwardBatch(first_decode)->request_ids == (std::vector<std::string>{"r"}));
    {
        INFO("the first decode publishes no tail at the dead prompt end");
        CHECK(scheduler_->TailEntries() == 0u);
    }
    SendForwardDone("r", {901});

    // The checkpoint's three State blocks are the cache the decodes reclaim;
    // they leave together once the hold on them is dropped.
    std::uint64_t evicted = scheduler_->GetHostCacheStats().device_evictions.admission.blocks;
    bool retried_after_releasing_checkpoint = false;
    for (std::int32_t round = 0; round < 12; ++round) {
        const ExecutionPlan plan = PlanOnce();
        const ForwardBatch* decode = FindForwardBatch(plan);
        if (decode == nullptr || decode->empty()) {
            continue;
        }
        REQUIRE(decode->request_ids == (std::vector<std::string>{"r"}));
        const std::uint64_t evicted_now = scheduler_->GetHostCacheStats().device_evictions.admission.blocks;
        if (evicted_now - evicted >= 3) {
            retried_after_releasing_checkpoint = true;
            SendForwardDone("r", {902 + round});
            break;
        }
        evicted = evicted_now;
        SendForwardDone("r", {902 + round});
    }
    {
        INFO("the optional checkpoint hold must be dropped before a tight decode allocation can reclaim its cache");
        REQUIRE(retried_after_releasing_checkpoint);
    }

    SendFinish("r");
    PlanOnce();
    std::vector<std::int32_t> changed = MakeTokens(9);
    changed[8] = 991;
    RequestSpec changed_request = RequestWithTokens("changed", changed);
    changed_request.max_new_tokens = 0;
    Submit(changed_request);
    const ExecutionPlan probe = PlanOnce();
    const ForwardBatch* probe_batch = FindForwardBatch(probe);
    REQUIRE(probe_batch != nullptr);
    {
        INFO("the evicted optional checkpoint is not retained as a reusable input");
        CHECK(probe_batch->extend_prefix_lens.at(0) < 8);
    }
    AbortAndRetire("changed");
    PlanOnce();
}

// RetainedCheckpointRetrySuite under the Host write-back policy: Device
// eviction takes whole segments, and blocks leave one by one only as a lone
// request's last resort (docs/design/scheduler.md §1.4).
class LoneRetainedCheckpointSuite : public RetainedCheckpointRetrySuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = RetainedCheckpointRetrySuite::MakeConfig();
        // The startup bound then admits up to 15 tokens: r's 12-token prompt
        // and the decodes that fill the pool.
        cfg.device_allocator.total_pages = 25;
        cfg.host_allocator.total_pages = 25;
        for (CacheGroupConfig& group : cfg.cache_groups) {
            group.total_pages = cfg.device_allocator.total_pages;
        }
        cfg.disable_l2_cache = false;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

// A lone request gives up its optional retained input checkpoint before any
// cache leaves block by block (docs/design/scheduler.md §1.4). r's 12-token
// prompt runs as chunks [0, 8) and [8, 12): the first ends at its in-forward
// checkpoint boundary 8, so r retains the checkpoint at 8, and its first
// decode publishes the state at its prompt end 12. r then decodes alone, one
// full-attention block per token, until the pool is full. The only cache left
// is those two checkpoints, both on r's own path. The one at 12 can leave
// only block by block: its segment holds r's page [8, 12), which r's table
// uses. The one at 8 can leave in the ordinary pass, every State group's at
// once, since the checkpoint at 12 still lies under its page -- but only once
// r stops holding it. When the decode first runs out of room, the ordinary
// admission fails, r lets its retained checkpoint go and retries, and the
// checkpoint at 8 is written back while the one at 12 stays; the one at 12
// leaves block by block only when a later decode runs out of room again.
// Running the block-by-block pass with the hold still on (the order before)
// would admit the first such decode by writing back the checkpoint at 12 and
// keeping the one at 8.
TEST_CASE_METHOD(scheduler_test::Prepared<LoneRetainedCheckpointSuite>,
                 "LoneRetainedCheckpointSuite.ALoneDecodeReleasesItsRetainedCheckpointBeforeEvictingBlockByBlock") {
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    REQUIRE(scheduler_->MaxSingleRequestTokens() == 15);
    RequestSpec request = RequestWithTokens("r", MakeTokens(12));
    request.max_new_tokens = 0;
    Submit(request);
    const std::vector<Chunk> chunks = RunPrefill("r", 12);
    REQUIRE(chunks.size() == 2u);
    REQUIRE(chunks[1].prefix_tokens == 8);
    REQUIRE(chunks[1].tokens == 4);
    // The second chunk reads the checkpoint at 8 from slot 0 and writes the
    // state at 12 into slot 1.
    using Rows = std::vector<std::pair<std::string, std::int32_t>>;
    const std::array<std::string, 4> group_names{"full", "state0", "state1", "state2"};
    Rows checkpoint_at_8;
    Rows checkpoint_at_12;
    for (std::size_t g = 0; g < chunks[1].state_rows.size(); ++g) {
        REQUIRE(chunks[1].state_rows[g].size() == 2u);
        checkpoint_at_8.emplace_back(group_names[g + 1], chunks[1].state_rows[g][0]);
        checkpoint_at_12.emplace_back(group_names[g + 1], chunks[1].state_rows[g][1]);
    }

    // Every decode is admitted; the plans that evict write the victims back.
    std::vector<Rows> written_back;
    for (std::int32_t round = 0; round < 32 && written_back.size() < 2; ++round) {
        const ExecutionPlan plan = PlanOnce();
        Rows rows;
        for (const CacheOperation& operation : ExtractCacheOpsOfKind<WriteBackBatch>(plan)) {
            const WriteBackBatch& store = std::get<WriteBackBatch>(operation);
            for (std::size_t op = 0; op < store.op_ids.size(); ++op) {
                for (std::size_t row = 0; row < store.src_pages[op].size(); ++row) {
                    rows.emplace_back(group_names[store.group_ids[op][row]], store.src_pages[op][row]);
                }
            }
        }
        AckWriteBacks(plan);
        const ForwardBatch* decode = FindForwardBatch(plan);
        {
            INFO("r's decode is admitted in round " << round);
            REQUIRE((decode != nullptr && decode->request_ids == std::vector<std::string>{"r"}));
        }
        SendForwardDone("r", {901 + round});
        if (!rows.empty()) {
            written_back.push_back(std::move(rows));
        }
    }
    {
        INFO("the decodes fill the pool twice");
        REQUIRE(written_back.size() == 2u);
    }
    {
        INFO("the released checkpoint at 8 leaves first, not the checkpoint at 12 a block-by-block pass takes");
        CHECK(written_back[0] == checkpoint_at_8);
    }
    {
        INFO("the checkpoint at 12 stayed until the pool filled again");
        CHECK(written_back[1] == checkpoint_at_12);
    }
    {
        INFO("the two checkpoints are all the decodes evict");
        CHECK(scheduler_->GetHostCacheStats().device_evictions.admission.blocks == 6u);
    }
}

// A 26-token prompt's boundary 24 is a budget chunk end already: that chunk
// leaves the state in slot 1 and the next chunk's admission publishes it as
// a natural checkpoint. No forward carries a third block.
TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointInForwardSuite>,
                 "StateCheckpointInForwardSuite.ABoundaryAtAChunkEndIsPublishedFromTheLiveSlot") {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    const std::vector<std::int32_t> tokens = MakeTokens(26);
    Submit(RequestWithTokens("seed", tokens));
    const std::vector<Chunk> chunks = RunPrefill("seed", 26);
    REQUIRE(chunks.size() == 4u);
    for (const Chunk& chunk : chunks) {
        CHECK(chunk.checkpoint_len == 0);
        CHECK(chunk.state_rows[0].size() == 2u);
    }
    CHECK(chunks[3].prefix_tokens == 24);
    SendFinish("seed");
    AckWriteBacks(PlanOnce());

    const Resume resent = Probe("resent", tokens);
    CHECK(resent.prefix_tokens == 24);
    {
        INFO("the live slot of the chunk ending at 24");
        CHECK(resent.state_row.at(0) == chunks[2].state_rows[0][1]);
    }
}

// Multi-turn traffic where each turn keeps all but the previous prompt's
// final token, as when re-rendering the previous reply re-tokenizes the end
// of its generation prompt. turn2 resumes at the seed's last full page 24,
// and its rest takes one 6-token forward that also writes turn2's own
// checkpoint at 28. Its first decode publishes that (and not the prompt end
// 30, which it covers), so turn3 resumes at 28 while turn2 is still decoding.
TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointInForwardSuite>,
                 "StateCheckpointInForwardSuite.EachTurnResumesAtThePreviousPromptsLastFullPage") {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    const std::vector<std::int32_t> seed = MakeTokens(26);
    Submit(RequestWithTokens("seed", seed));
    RunPrefill("seed", 26);
    SendFinish("seed");
    AckWriteBacks(PlanOnce());

    std::vector<std::int32_t> turn2(seed.begin(), seed.end() - 1);
    for (std::int32_t i = 0; i < 5; ++i) {
        turn2.push_back(500 + i);
    }
    Submit(RequestWithTokens("turn2", turn2));
    const std::vector<Chunk> chunks = RunPrefill("turn2", 30);
    {
        INFO("one forward");
        REQUIRE(chunks.size() == 1u);
    }
    {
        INFO("turn2 resumes at the seed's last full page");
        CHECK(chunks[0].prefix_tokens == 24);
    }
    CHECK(chunks[0].tokens == 6);
    CHECK(chunks[0].checkpoint_len == 4);
    REQUIRE(chunks[0].state_rows[0].size() == 3u);
    const std::int32_t checkpoint_block = chunks[0].state_rows[0][2];

    ExecutionPlan plan;
    PlanAndStateRow("turn2", &plan);
    SendForwardDone("turn2", {901});
    std::vector<std::int32_t> turn3(turn2.begin(), turn2.end() - 1);
    for (std::int32_t i = 0; i < 3; ++i) {
        turn3.push_back(700 + i);
    }
    const Resume resumed = Probe("turn3", turn3);
    {
        INFO("turn3 resumes at turn2's last full page");
        CHECK(resumed.prefix_tokens == 28);
    }
    CHECK(resumed.state_row.at(0) == checkpoint_block);

    // The probe planned a second decode of turn2; it lands before the finish.
    SendForwardDone("turn2", {902});
    SendFinish("turn2");
    AckWriteBacks(PlanOnce());
    {
        INFO("every block is cache-only or free");
        CHECK(scheduler_->AvailableLcmBlocks() == config_.device_allocator.NumUsableBlocks());
    }
}

// A chunk that starts inside a page -- a hit on a published prompt-end tail
// -- has no boundary whole pages past its start. The 6-token seed fits one
// chunk, so no pre-tail checkpoint covers its prompt end and its finish
// publishes the tail at 6 (a covered one is dead, DropDeadCheckpointsSuite).
// The 14-token prompt's first chunk would span its boundary 12 from 6, so it
// ends there instead, as a cut: the next chunk's admission publishes its live
// slot at 12.
TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointInForwardSuite>,
                 "StateCheckpointInForwardSuite.AChunkSpanningTheBoundaryFromInsideAPageEndsAtIt") {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    const std::vector<std::int32_t> seed = MakeTokens(6);
    Submit(RequestWithTokens("seed", seed));
    RunPrefill("seed", 6);
    SendFinish("seed");
    AckWriteBacks(PlanOnce());

    std::vector<std::int32_t> longer = seed;
    for (std::int32_t i = 0; i < 8; ++i) {
        longer.push_back(600 + i);
    }
    Submit(RequestWithTokens("longer", longer));
    const std::vector<Chunk> chunks = RunPrefill("longer", 14);
    REQUIRE(chunks.size() == 2u);
    {
        INFO("resumes at the seed's prompt-end tail");
        CHECK(chunks[0].prefix_tokens == 6);
    }
    {
        INFO("ends at the boundary");
        CHECK(chunks[0].tokens == 6);
    }
    CHECK(chunks[1].tokens == 2);
    for (const Chunk& chunk : chunks) {
        CHECK(chunk.checkpoint_len == 0);
        CHECK(chunk.state_rows[0].size() == 2u);
    }
    SendFinish("longer");
    AckWriteBacks(PlanOnce());

    const Resume resent = Probe("resent", longer);
    CHECK(resent.prefix_tokens == 12);
    {
        INFO("the live slot of the chunk ending at 12");
        CHECK(resent.state_row.at(0) == chunks[0].state_rows[0][1]);
    }
}

// The P role computes prompts for a remote decode and publishes at its
// remote decode's admission and its finish: the 22-token prompt's forward
// [16, 22) writes the checkpoint at 20, and the same prompt sent again to
// this prefill engine resumes there while the first is still handing off its
// KV (before the PD ACK), as a follow-up does while the first decodes.
class StateCheckpointInForwardPrefillRoleSuite : public StateCheckpointInForwardSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = StateCheckpointInForwardSuite::MakeConfig();
        cfg.role = Role::kP;
        for (CacheGroupConfig& group : cfg.cache_groups) {
            group.transfer_policy = group.attn_kind == AttnKind::kState ? CacheTransferPolicy::LatestSnapshot
                                                                        : CacheTransferPolicy::FullSuffix;
        }
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_CASE_METHOD(
    scheduler_test::Prepared<StateCheckpointInForwardPrefillRoleSuite>,
    "StateCheckpointInForwardPrefillRoleSuite.TheNextPromptResumesAtTheCheckpointTheRemoteDecodePublished") {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    const std::vector<std::int32_t> tokens = MakeTokens(22);
    Submit(RequestWithTokens("seed", tokens));
    SendBootstrapped("seed");
    const std::vector<Chunk> chunks = RunPrefill("seed", 22);
    REQUIRE(chunks.size() == 3u);
    CHECK(chunks[2].checkpoint_len == 4);
    REQUIRE(chunks[2].state_rows[0].size() == 3u);
    const ExecutionPlan handoff = PlanOnce();
    REQUIRE(handoff.remote_decode.has_value());
    AckWriteBacks(handoff);

    Submit(RequestWithTokens("resent", tokens));
    SendBootstrapped("resent");
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(plan);
    REQUIRE(batch != nullptr);
    REQUIRE(batch->request_ids == std::vector<std::string>{"resent"});
    CHECK(batch->extend_prefix_lens == std::vector<std::int32_t>{20});
    {
        INFO("resumes from the in-forward checkpoint before the seed's PD ACK");
        CHECK(StateRow(*batch, "state0", "resent").at(0) == chunks[2].state_rows[0][2]);
    }
    AckWriteBacks(plan);
    SendPdSucceeded("seed");
    AckWriteBacks(PlanOnce());
}

// Dead checkpoints on the P role: the 22-token prompt's end lies inside the
// page its pre-tail checkpoint 20 starts, so with the in-forward checkpoint,
// once that checkpoint exists, the finish publishes no prompt-end tail and no
// prompt-end state.
class DropDeadCheckpointsPrefillRoleSuite : public StateCheckpointInForwardPrefillRoleSuite {
protected:
    // Rebuilds the scheduler without Host L2, with one decode token and the
    // in-forward checkpoint as given.
    void ResetWith(bool in_forward) {
        config_ = MakeConfig();
        config_.disable_l2_cache = true;
        config_.decode_input_tokens = 1;
        config_.state_checkpoint_in_forward = in_forward;
        scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
    }

    // Prefills `id` alone to its end; the final forward lands its token.
    std::vector<Chunk> PrefillSeed(const std::string& id, const std::vector<std::int32_t>& tokens) {
        Submit(RequestWithTokens(id, tokens));
        SendBootstrapped(id);
        return RunPrefill(id, static_cast<std::int32_t>(tokens.size()));
    }

    // Where a new prompt's first chunk resumes on this prefill engine, and
    // the state0 row it reads.
    Resume ProbeResume(const std::string& id, std::vector<std::int32_t> tokens) {
        Submit(RequestWithTokens(id, std::move(tokens)));
        SendBootstrapped(id);
        const ExecutionPlan plan = PlanOnce();
        AckWriteBacks(plan);
        const ForwardBatch* batch = FindForwardBatch(plan);
        Resume resume;
        if (batch == nullptr || batch->request_ids != std::vector<std::string>{id}) {
            return resume;
        }
        resume.prefix_tokens = batch->extend_prefix_lens.at(0);
        resume.state_row = StateRow(*batch, "state0", id);
        return resume;
    }
};

// The remote decode publishes the checkpoint 20 the final forward [16, 22)
// wrote; the ACK then finishes the prompt without publishing its end, and a
// longer prompt resumes at the checkpoint. Without the in-forward checkpoint
// no forward writes the state at 20, and the end is a tail the longer prompt
// resumes at.
TEST_CASE_METHOD(scheduler_test::Prepared<DropDeadCheckpointsPrefillRoleSuite>,
                 "DropDeadCheckpointsPrefillRoleSuite.APromptEndInsideTheCheckpointsPageIsNotPublished") {
    for (const bool in_forward : {false, true}) {
        INFO(in_forward);
        ResetWith(in_forward);
        const std::vector<std::int32_t> tokens = MakeTokens(22);
        const std::vector<Chunk> chunks = PrefillSeed("seed", tokens);
        REQUIRE(chunks.size() == 3u);
        CHECK(chunks[2].checkpoint_len == (in_forward ? 4 : 0));
        const ExecutionPlan handoff = PlanOnce();
        REQUIRE(handoff.remote_decode.has_value());
        AckWriteBacks(handoff);
        SendPdSucceeded("seed");
        AckWriteBacks(PlanOnce());
        CHECK(scheduler_->TailEntries() == (in_forward ? 0u : 1u));

        std::vector<std::int32_t> longer = tokens;
        for (std::int32_t i = 0; i < 8; ++i) {
            longer.push_back(600 + i);
        }
        const Resume resumed = ProbeResume("longer", longer);
        CHECK(resumed.prefix_tokens == (in_forward ? 20 : 22));
        if (in_forward) {
            {
                INFO("resumes from the in-forward checkpoint");
                CHECK(resumed.state_row.at(0) == chunks[2].state_rows[0][2]);
            }
        }
    }
}

// The ACK overtakes the remote decode's admission, so the checkpoint the
// final forward wrote is still pending at the finish: it counts as held, and
// the finish publishes it without the prompt end.
TEST_CASE_METHOD(scheduler_test::Prepared<DropDeadCheckpointsPrefillRoleSuite>,
                 "DropDeadCheckpointsPrefillRoleSuite.ACheckpointStillPendingAtTheFinishCountsAsHeld") {
    ResetWith(/*in_forward=*/true);
    const std::vector<std::int32_t> tokens = MakeTokens(22);
    const std::vector<Chunk> chunks = PrefillSeed("seed", tokens);
    REQUIRE(chunks.size() == 3u);
    REQUIRE(chunks[2].checkpoint_len == 4);
    SendPdSucceeded("seed");
    AckWriteBacks(PlanOnce());
    CHECK(scheduler_->TailEntries() == 0u);

    const Resume resent = ProbeResume("resent", tokens);
    CHECK(resent.prefix_tokens == 20);
    {
        INFO("the finish published the pending checkpoint");
        CHECK(resent.state_row.at(0) == chunks[2].state_rows[0][2]);
    }
}

// Dead checkpoints on the fused role. The 22-token prompt's end lies inside
// the page its pre-tail checkpoint 20 starts, which the final forward
// [16, 22) writes. With the in-forward checkpoint the first decode publishes
// no prompt-end tail or state, and the finish neither its tail nor its state.
class DropDeadCheckpointsSuite : public StateCheckpointInForwardSuite {
protected:
    // Rebuilds the scheduler with one decode token, the in-forward checkpoint
    // and Host L2 as given.
    void ResetWith(bool in_forward, bool host_cache) {
        config_ = MakeConfig();
        config_.disable_l2_cache = !host_cache;
        config_.decode_input_tokens = 1;
        config_.state_checkpoint_in_forward = in_forward;
        scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
    }

    // Plans `id`'s next `steps` decodes alone, landing them with the sampled
    // tokens 901, 902, ..., and returns the first one's plan.
    ExecutionPlan Decode(const std::string& id, std::int32_t steps) {
        ExecutionPlan first;
        for (std::int32_t step = 0; step < steps; ++step) {
            ExecutionPlan plan = PlanOnce();
            AckWriteBacks(plan);
            SendForwardDone(id, {901 + step});
            if (step == 0) {
                first = std::move(plan);
            }
        }
        return first;
    }

    // `prompt` followed by `tokens`.
    static std::vector<std::int32_t> Extended(std::vector<std::int32_t> prompt,
                                              std::initializer_list<std::int32_t> tokens) {
        prompt.insert(prompt.end(), tokens);
        return prompt;
    }
};

// An admission reserves the copy-in block of the prompt end's partial page
// [20, 24) only where the first decode publishes the prompt end and moves off
// that page into it. The first admission [0, 8) prepays the 22-token prompt
// and reserves the block with it, unless the in-forward checkpoint at 20
// makes the prompt end dead; a prompt within one chunk has no such
// checkpoint and reserves the block with the in-forward checkpoint too. The
// first decode spends the block; after it the request holds nothing outside
// its table but, at the dead prompt end, its hold on the checkpoint (one
// block per State group).
TEST_CASE_METHOD(scheduler_test::Prepared<DropDeadCheckpointsSuite>,
                 "DropDeadCheckpointsSuite.OnlyAPromptEndTheFirstDecodePublishesHoldsACopyInBlock") {
    struct Case {
        const char* name;
        bool in_forward;
        std::int32_t budget;
        bool dead;
    };
    for (const Case& c :
         {Case{"without the in-forward checkpoint", false, 8, false},
          Case{"covered by the checkpoint at 20", true, 8, true}, Case{"one chunk, no checkpoint", true, 32, false}}) {
        INFO(c.name);
        ResetWith(c.in_forward, /*host_cache=*/false);
        config_.max_scheduled_tokens = c.budget;
        scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
        const std::vector<std::int32_t> tokens = MakeTokens(22);
        Submit(RequestWithTokens("seed", tokens));
        const ExecutionPlan admission = PlanOnce();
        const ForwardBatch* first_chunk = FindForwardBatch(admission);
        REQUIRE(first_chunk != nullptr);
        CHECK(first_chunk->input_lengths.at(0) == (c.budget == 8 ? 8 : 22));
        {
            INFO("the copy-in block of the partial page [20, 24)");
            CHECK(HeldOutsideTables() == (c.dead ? 0 : 1));
        }
        AckWriteBacks(admission);
        if (c.budget == 8) {
            SendForwardDone("seed");
            const std::vector<Chunk> rest = RunPrefill("seed", 22);
            REQUIRE(rest.size() == 2u);
            CHECK(rest[1].checkpoint_len == (c.in_forward ? 4 : 0));
        } else {
            SendForwardDone("seed", {900});
        }

        const ExecutionPlan first = Decode("seed", 1);
        const ForwardBatch* batch = FindForwardBatch(first);
        REQUIRE(batch != nullptr);
        {
            INFO("the owner moves off a published prompt end's partial page");
            CHECK(first.pages_to_copy.at("full").size() == (c.dead ? 0u : 1u));
        }
        CHECK(scheduler_->TailEntries() == (c.dead ? 0u : 1u));
        CHECK(HeldOutsideTables() == (c.dead ? 3 : 0));
        SendFinish("seed");
        AckWriteBacks(PlanOnce());
        {
            INFO("every block is cache-only or free");
            CHECK(scheduler_->AvailableLcmBlocks() == config_.device_allocator.NumUsableBlocks());
        }
    }
}

// The seed decodes 900, 901 and 902 and finishes at 25. With the in-forward
// checkpoint its first decode reads and writes the final forward's live slot
// in place and writes on in its own partial KV page, and the cache keeps
// neither the tails at 22 and 25 nor their states: the same prompt, a longer
// one and one repeating the reply all resume at the checkpoint 20. Without it
// nothing is written at 20, the first decode publishes the prompt end and the
// finish its frontier: the longer prompt resumes at 22, the repeat at 25 and
// the same prompt starts over.
TEST_CASE_METHOD(scheduler_test::Prepared<DropDeadCheckpointsSuite>,
                 "DropDeadCheckpointsSuite.NoTailOrStateIsCachedAtACoveredPromptEndOrAtTheFinish") {
    for (const bool in_forward : {false, true}) {
        INFO(in_forward);
        ResetWith(in_forward, /*host_cache=*/false);
        const std::int32_t empty = scheduler_->EmptyLcmBlocks();
        const std::vector<std::int32_t> tokens = MakeTokens(22);
        Submit(RequestWithTokens("seed", tokens));
        const std::vector<Chunk> chunks = RunPrefill("seed", 22);
        REQUIRE(chunks.size() == 3u);
        REQUIRE(chunks[2].checkpoint_len == (in_forward ? 4 : 0));
        const std::int32_t live = chunks[2].state_rows[0][1];
        const std::int32_t checkpoint = in_forward ? chunks[2].state_rows[0].at(2) : 0;
        const std::int32_t partial = chunks[2].full_row.at(5);  // [20, 24)

        const ExecutionPlan first = Decode("seed", 3);
        const ForwardBatch* batch = FindForwardBatch(first);
        REQUIRE(batch != nullptr);
        const std::vector<std::int32_t> state_row = StateRow(*batch, "state0", "seed");
        const std::int32_t decode_partial = batch->BlockTables().at("full").at(0).at(5);
        if (in_forward) {
            {
                INFO("slot 0 released, the live slot kept");
                CHECK(state_row == (std::vector<std::int32_t>{0, live}));
            }
            {
                INFO("the partial page stays the owner's");
                CHECK(decode_partial == partial);
            }
            CHECK(first.pages_to_copy.at("full").empty());
            {
                INFO("no fresh live slot");
                CHECK(first.pages_to_zero.at("state0").empty());
            }
        } else {
            {
                INFO("the published prompt-end state rotates into slot 0");
                CHECK(state_row.at(0) == live);
            }
            {
                INFO("the owner moves off the published partial page");
                CHECK(first.pages_to_copy.at("full") ==
                      (std::vector<std::pair<std::int32_t, std::int32_t>>{{partial, decode_partial}}));
            }
        }
        CHECK(scheduler_->TailEntries() == (in_forward ? 0u : 1u));
        SendFinish("seed");
        AckWriteBacks(PlanOnce());
        CHECK(scheduler_->TailEntries() == (in_forward ? 0u : 2u));
        {
            INFO("every block is cache-only or free");
            CHECK(scheduler_->AvailableLcmBlocks() == config_.device_allocator.NumUsableBlocks());
        }
        // Six pages and, with the in-forward checkpoint, the checkpoint at 20
        // in each State group; without it the tail blocks at 22 and 25 and the
        // states published there.
        CHECK(empty - scheduler_->EmptyLcmBlocks() == (in_forward ? 6 + 3 : 6 + 2 + 2 * 3));

        const Resume resent = Probe("resent", tokens);
        CHECK(resent.prefix_tokens == (in_forward ? 20 : 0));
        if (in_forward) {
            CHECK(resent.state_row.at(0) == checkpoint);
        }
        const Resume longer = Probe("longer", Extended(tokens, {600, 601, 602, 603}));
        CHECK(longer.prefix_tokens == (in_forward ? 20 : 22));
        CHECK(longer.state_row.at(0) == (in_forward ? checkpoint : live));
        const Resume continued = Probe("continued", Extended(tokens, {900, 901, 902, 77, 78}));
        CHECK(continued.prefix_tokens == (in_forward ? 20 : 25));
        CHECK(continued.state_row.at(0) == (in_forward ? checkpoint : state_row.at(1)));
    }
}

// A prompt that fits one chunk has no pre-tail checkpoint, so nothing covers
// its prompt end, which the first decode publishes. With the in-forward
// checkpoint its finish past the prompt end is dead all the same, and a
// prompt repeating the reply resumes at the prompt end; without it, at the
// finish.
TEST_CASE_METHOD(scheduler_test::Prepared<DropDeadCheckpointsSuite>,
                 "DropDeadCheckpointsSuite.AnUncoveredPromptEndIsCachedButNotTheFinish") {
    for (const bool in_forward : {false, true}) {
        INFO(in_forward);
        config_ = MakeConfig();
        config_.max_scheduled_tokens = 32;
        config_.decode_input_tokens = 1;
        config_.state_checkpoint_in_forward = in_forward;
        scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
        const std::vector<std::int32_t> tokens = MakeTokens(22);
        Submit(RequestWithTokens("seed", tokens));
        const std::vector<Chunk> chunks = RunPrefill("seed", 22);
        REQUIRE(chunks.size() == 1u);
        CHECK(chunks[0].checkpoint_len == 0);
        const ExecutionPlan first = Decode("seed", 3);
        {
            INFO("the prompt end is published");
            CHECK(first.pages_to_copy.at("full").size() == 1u);
        }
        CHECK(scheduler_->TailEntries() == 1u);
        SendFinish("seed");
        AckWriteBacks(PlanOnce());
        CHECK(scheduler_->TailEntries() == (in_forward ? 1u : 2u));
        CHECK(Probe("continued", Extended(tokens, {900, 901, 902, 77, 78})).prefix_tokens == (in_forward ? 22 : 25));
    }
}

// A request that finishes on its prefill's token publishes its prompt end at
// the finish: with the in-forward checkpoint, which covers it, the finish
// publishes the still-pending checkpoint instead; without it the prompt end.
TEST_CASE_METHOD(scheduler_test::Prepared<DropDeadCheckpointsSuite>,
                 "DropDeadCheckpointsSuite.AFinishAtThePromptEndDropsItOnlyWhenCovered") {
    for (const bool in_forward : {false, true}) {
        INFO(in_forward);
        ResetWith(in_forward, /*host_cache=*/false);
        const std::vector<std::int32_t> tokens = MakeTokens(22);
        Submit(RequestWithTokens("seed", tokens));
        const std::vector<Chunk> chunks = RunPrefill("seed", 22);
        REQUIRE(chunks.size() == 3u);
        SendFinish("seed");
        AckWriteBacks(PlanOnce());
        CHECK(scheduler_->TailEntries() == (in_forward ? 0u : 1u));
        const Resume longer = Probe("longer", Extended(tokens, {600, 601, 602, 603}));
        CHECK(longer.prefix_tokens == (in_forward ? 20 : 22));
        if (in_forward) {
            {
                INFO("the finish published the checkpoint");
                CHECK(longer.state_row.at(0) == chunks[2].state_rows[0][2]);
            }
        }
    }
}

// Without the in-forward checkpoint nothing is dropped, even where another
// publication left the state at the boundary: `aligned` finishes at its
// prompt end 20 and publishes the state there, and `seed` -- those 20 tokens
// and two more -- resumes at 20, publishes its prompt end 22 at its first
// decode and its frontier 25 at its finish, where a prompt repeating the
// reply resumes.
TEST_CASE_METHOD(scheduler_test::Prepared<DropDeadCheckpointsSuite>,
                 "DropDeadCheckpointsSuite.WithoutTheInForwardCheckpointACachedBoundaryDropsNothing") {
    ResetWith(/*in_forward=*/false, /*host_cache=*/false);
    const std::vector<std::int32_t> aligned = MakeTokens(20);
    Submit(RequestWithTokens("aligned", aligned));
    RunPrefill("aligned", 20);
    SendFinish("aligned");
    AckWriteBacks(PlanOnce());

    const std::vector<std::int32_t> tokens = Extended(aligned, {500, 501});
    Submit(RequestWithTokens("seed", tokens));
    const std::vector<Chunk> chunks = RunPrefill("seed", 22);
    REQUIRE(chunks.size() == 1u);
    {
        INFO("resumes at the state `aligned` published");
        CHECK(chunks[0].prefix_tokens == 20);
    }
    const ExecutionPlan first = Decode("seed", 3);
    {
        INFO("the prompt end is published");
        CHECK(first.pages_to_copy.at("full").size() == 1u);
    }
    CHECK(scheduler_->TailEntries() == 1u);
    SendFinish("seed");
    AckWriteBacks(PlanOnce());
    CHECK(scheduler_->TailEntries() == 2u);
    CHECK(Probe("continued", Extended(tokens, {900, 901, 902, 77})).prefix_tokens == 25);
}

// Multi-turn traffic whose next turn keeps all but the previous prompt's
// final token, then a new reply and message (as in
// EachTurnResumesAtThePreviousPromptsLastFullPage). With the in-forward
// checkpoint each prompt end is covered: the seed's by the natural checkpoint
// at its chunk end 24, the second turn's by its in-forward checkpoint 28, the
// third turn's by the checkpoint 28 it resumed from. Every turn resumes at
// the previous prompt's last full page, and no tail is ever cached. Without
// it the second turn starts over, cutting a junction at the seed's KV
// boundary 24 where the third turn resumes, and the cache keeps a prompt end
// and a finish per turn that no turn resumes at.
TEST_CASE_METHOD(scheduler_test::Prepared<DropDeadCheckpointsSuite>,
                 "DropDeadCheckpointsSuite.ReRenderedTurnsResumeAtTheCheckpointsWithNoTailCached") {
    for (const bool in_forward : {false, true}) {
        INFO(in_forward);
        ResetWith(in_forward, /*host_cache=*/false);
        std::vector<std::int32_t> prompt = MakeTokens(26);
        const std::vector<std::vector<std::int32_t>> next_tokens{{500, 501, 502, 503, 504}, {700, 701}};
        const std::vector<std::int32_t> resumes =
            in_forward ? std::vector<std::int32_t>{0, 24, 28} : std::vector<std::int32_t>{0, 0, 24};
        for (std::size_t turn = 0; turn < resumes.size(); ++turn) {
            INFO(turn);
            const std::string id = "turn" + std::to_string(turn);
            Submit(RequestWithTokens(id, prompt));
            const std::vector<Chunk> chunks = RunPrefill(id, static_cast<std::int32_t>(prompt.size()));
            REQUIRE_FALSE(chunks.empty());
            CHECK(chunks.front().prefix_tokens == resumes[turn]);
            Decode(id, 3);
            SendFinish(id);
            AckWriteBacks(PlanOnce());
            if (turn + 1 < resumes.size()) {
                prompt.pop_back();
                prompt.insert(prompt.end(), next_tokens[turn].begin(), next_tokens[turn].end());
            }
        }
        CHECK(scheduler_->TailEntries() == (in_forward ? 0u : 6u));
        CHECK(scheduler_->AvailableLcmBlocks() == config_.device_allocator.NumUsableBlocks());
    }
}

// The rule relies on the pre-tail checkpoint only for a request that resumed
// at or below it. Under a 2-token replay tail, `aligned` publishes the state
// at its prompt end 24 and `short` its prompt end 25, which its checkpoint 20
// does not cover. `next` repeats `short` with two more tokens and resumes at
// that tail 25, past its own checkpoint 24: although the state at 24 is
// cached, its first decode publishes its prompt end 27, where a longer prompt
// resumes.
TEST_CASE_METHOD(scheduler_test::Prepared<DropDeadCheckpointsSuite>,
                 "DropDeadCheckpointsSuite.ARequestThatResumedPastItsCheckpointKeepsItsPromptEnd") {
    config_ = MakeConfig();
    config_.disable_l2_cache = true;
    config_.decode_input_tokens = 1;
    config_.prefix_replay_tokens = 2;
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
    const std::vector<std::int32_t> aligned = MakeTokens(24);
    Submit(RequestWithTokens("aligned", aligned));
    RunPrefill("aligned", 24);
    SendFinish("aligned");
    AckWriteBacks(PlanOnce());
    {
        INFO("a page-aligned prompt end has no tail");
        CHECK(scheduler_->TailEntries() == 0u);
    }

    const std::vector<std::int32_t> short_prompt = MakeTokens(25);
    Submit(RequestWithTokens("short", short_prompt));
    const std::vector<Chunk> short_chunks = RunPrefill("short", 25);
    REQUIRE(short_chunks.size() == 1u);
    CHECK(short_chunks[0].prefix_tokens == 20);
    SendFinish("short");
    AckWriteBacks(PlanOnce());
    CHECK(scheduler_->TailEntries() == 1u);

    const std::vector<std::int32_t> next = Extended(short_prompt, {600, 601});
    Submit(RequestWithTokens("next", next));
    const std::vector<Chunk> next_chunks = RunPrefill("next", 27);
    REQUIRE(next_chunks.size() == 1u);
    {
        INFO("resumes at short's prompt-end tail");
        CHECK(next_chunks[0].prefix_tokens == 25);
    }
    const ExecutionPlan first = Decode("next", 1);
    {
        INFO("the prompt end is published");
        CHECK(first.pages_to_copy.at("full").size() == 1u);
    }
    CHECK(scheduler_->TailEntries() == 2u);
    SendFinish("next");
    AckWriteBacks(PlanOnce());
    CHECK(Probe("longer", Extended(next, {602, 603, 604})).prefix_tokens == 27);
}

// A finish at the prompt end publishes in place, so it skips the prompt end
// only while the cache holds the checkpoint; a first decode skips it
// whatever happened to the checkpoint since, as the admissions that reserved
// no copy-in block for it decided. Under a 2-token budget the 23-token
// prompt's chunk [18, 20) ends at its boundary 20; the next chunk's
// admission publishes the live slot there, and the request holds that
// checkpoint while it runs, but only as an optional hold. In the default
// pool the checkpoint stays: the prompt end is skipped either way and a
// longer prompt resumes at 20. In a tight pool where another prompt admitted
// beside the last chunk [22, 23) needs those blocks, the scheduler releases
// seed's optional hold and evicts the checkpoint. A finish on the prefill's
// token then publishes the prompt end, where the longer prompt resumes; a
// first decode still publishes nothing, having no copy-in block to move off
// the prompt end's partial page into, and the longer prompt starts over.
TEST_CASE_METHOD(scheduler_test::Prepared<DropDeadCheckpointsSuite>,
                 "DropDeadCheckpointsSuite.AnEvictedCheckpointRevivesOnlyAPromptEndPublishedInPlace") {
    constexpr std::int32_t kPrompt = 23;
    const std::vector<std::int32_t> tokens = MakeTokens(kPrompt);
    for (const bool evict_checkpoint : {false, true}) {
        for (const bool decodes : {false, true}) {
            INFO("evict_checkpoint " << evict_checkpoint << ", decodes " << decodes);
            config_ = MakeConfig();
            // 22 usable blocks hold seed (14 prepaid KV + 3 live State = 17)
            // plus checkpoint 20 (3 State = 20 total, 2 free) and also fit
            // `longer` resuming at 23 (15 KV + 6 State = 21). A 1-token
            // contender admitted beside seed's final chunk [22, 23) needs 5
            // blocks (1 KV + 1 copy-in + 3 live State > 2 free), dropping
            // seed's optional hold and evicting checkpoint 20.
            const std::int32_t pages = evict_checkpoint ? 23 : 257;
            config_.device_allocator.total_pages = pages;
            for (CacheGroupConfig& group : config_.cache_groups) {
                group.total_pages = pages;
            }
            SetTestSnapshotPool(config_);
            config_.max_scheduled_tokens = 2;
            config_.decode_input_tokens = 1;
            scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
            Submit(RequestWithTokens("seed", tokens));
            std::vector<Chunk> chunks;
            std::int32_t scheduled = 0;
            for (int round = 0; scheduled < kPrompt && round < 16; ++round) {
                if (evict_checkpoint && scheduled == 22) {
                    Submit(RequestSpec{.request_id = "contender", .tokens = {9000}, .max_new_tokens = 1});
                }
                const ExecutionPlan plan = PlanOnce();
                const ForwardBatch* batch = FindForwardBatch(plan);
                {
                    INFO("round " << round);
                    REQUIRE(batch != nullptr);
                }
                const auto it = std::ranges::find(batch->request_ids, "seed");
                REQUIRE(it != batch->request_ids.end());
                const auto row = static_cast<std::size_t>(it - batch->request_ids.begin());
                Chunk chunk{
                    .prefix_tokens = batch->extend_prefix_lens[row],
                    .tokens = batch->input_lengths[row],
                    .checkpoint_len = batch->extend_state_checkpoint_lens[row],
                    .full_row = batch->BlockTables().at("full").at(row),
                };
                for (const std::string group : {"state0", "state1", "state2"}) {
                    chunk.state_rows.push_back(StateRow(*batch, group, "seed"));
                }
                scheduled = chunk.prefix_tokens + chunk.tokens;
                AckWriteBacks(plan);
                for (const std::string& id : batch->request_ids) {
                    const bool done = id == "contender" || scheduled == kPrompt;
                    SendForwardDone(id, done ? std::vector<std::int32_t>{900} : std::vector<std::int32_t>{});
                }
                chunks.push_back(std::move(chunk));
            }
            if (evict_checkpoint) {
                SendAbortEvent("contender");
            }
            REQUIRE(chunks.size() == 12u);
            CHECK(chunks[10].prefix_tokens == 20);
            {
                INFO("the live slot published at 20");
                CHECK(chunks[10].state_rows[0].at(0) == chunks[9].state_rows[0].at(1));
            }
            {
                INFO("the checkpoint's block in each State group");
                CHECK(scheduler_->GetHostCacheStats().device_evictions.admission.blocks ==
                      (evict_checkpoint ? 3u : 0u));
            }

            if (decodes) {
                const ExecutionPlan first = Decode("seed", 1);
                {
                    INFO("the partial page stays the owner's");
                    CHECK(first.pages_to_copy.at("full").empty());
                }
                CHECK(scheduler_->TailEntries() == 0u);
            }
            SendFinish("seed");
            AckWriteBacks(PlanOnce());
            const bool published = evict_checkpoint && !decodes;
            CHECK(scheduler_->TailEntries() == (published ? 1u : 0u));
            CHECK(Probe("longer", Extended(tokens, {600})).prefix_tokens ==
                  (published ? kPrompt : (evict_checkpoint ? 0 : 20)));
        }
    }
}

// With Host L2 neither reaches Host: once the Device cache is cleared, Host
// holds the six pages and the checkpoint, and a longer prompt resumes from it
// at the checkpoint. Without the in-forward checkpoint Host holds the tails
// at 22 and 25 and their states instead, and the longer prompt resumes at 22.
TEST_CASE_METHOD(scheduler_test::Prepared<DropDeadCheckpointsSuite>, "DropDeadCheckpointsSuite.NeitherReachesHost") {
    for (const bool in_forward : {false, true}) {
        INFO(in_forward);
        ResetWith(in_forward, /*host_cache=*/true);
        const std::vector<std::int32_t> tokens = MakeTokens(22);
        Submit(RequestWithTokens("seed", tokens));
        RunPrefill("seed", 22);
        Decode("seed", 3);
        SendFinish("seed");
        AckWriteBacks(PlanOnce());
        REQUIRE(scheduler_->ClearL1Cache());
        CHECK(scheduler_->TailEntries() == (in_forward ? 0u : 2u));
        CHECK(scheduler_->HostPoolCachedBlocks() == (in_forward ? 6 + 3 : 6 + 2 + 2 * 3));
        const Resume longer = Probe("longer", Extended(tokens, {600, 601, 602, 603}));
        CHECK(longer.prefix_tokens == (in_forward ? 20 : 22));
        {
            INFO("a Host hit");
            CHECK(longer.load_rows > 0);
        }
    }
}

// A checkpoint only Host holds covers a prompt end as well. Once the Device
// cache is cleared, `second` -- the seed's first 20 tokens and three new ones
// -- resumes at the checkpoint 20 from Host, and its Device copy is the
// request's private slot 0. Its first decode publishes no prompt end and
// keeps writing its own partial page. A finish on its prefill token instead
// asks whether the checkpoint is still cached, Host answers, and that prompt
// end stays out of the cache as well: a longer prompt resumes at 20, not 23.
TEST_CASE_METHOD(scheduler_test::Prepared<DropDeadCheckpointsSuite>,
                 "DropDeadCheckpointsSuite.ACheckpointOnlyHostHoldsCoversThePromptEnd") {
    for (const bool decodes : {true, false}) {
        INFO(decodes);
        ResetWith(/*in_forward=*/true, /*host_cache=*/true);
        const std::vector<std::int32_t> tokens = MakeTokens(22);
        Submit(RequestWithTokens("seed", tokens));
        RunPrefill("seed", 22);
        Decode("seed", 1);
        SendFinish("seed");
        AckWriteBacks(PlanOnce());
        REQUIRE(scheduler_->ClearL1Cache());

        std::vector<std::int32_t> second(tokens.begin(), tokens.begin() + 20);
        second.insert(second.end(), {700, 701, 702});
        Submit(RequestWithTokens("second", second));
        const ExecutionPlan prefill = PlanOnce();
        const ForwardBatch* batch = FindForwardBatch(prefill);
        REQUIRE(batch != nullptr);
        CHECK(batch->extend_prefix_lens == std::vector<std::int32_t>{20});
        CHECK(batch->input_lengths == std::vector<std::int32_t>{3});
        bool loads = false;
        for (const CacheOperation& operation : ExtractCacheOpsOfKind<LoadBackBatch>(prefill)) {
            for (const std::uint32_t id : std::get<LoadBackBatch>(operation).op_ids) {
                SendLoadBackDone(id);
                loads = true;
            }
        }
        {
            INFO("a Host hit");
            CHECK(loads);
        }
        AckWriteBacks(prefill);
        SendForwardDone("second", {900});

        const std::size_t tails = scheduler_->TailEntries();
        if (decodes) {
            const ExecutionPlan first = Decode("second", 1);
            {
                INFO("the partial page stays the owner's");
                CHECK(first.pages_to_copy.at("full").empty());
            }
            CHECK(scheduler_->TailEntries() == tails);
        }
        SendFinish("second");
        AckWriteBacks(PlanOnce());
        if (!decodes) {
            {
                INFO("the finish at the prompt end publishes no tail");
                CHECK(scheduler_->TailEntries() == tails);
            }
            CHECK(Probe("longer", Extended(second, {600})).prefix_tokens == 20);
        }
    }
}

// Dead checkpoints on a model with a sliding-window group (W = 4) beside the
// State groups: the covered first decode publishes the page [16, 20) and the
// window behind the checkpoint 20 with it, so the same prompt, a longer one
// and one repeating the reply all resume at 20. Without the in-forward
// checkpoint the same prompt starts over, the longer one resumes at the
// prompt end 22 and the repeat at the finish 25.
class DropDeadCheckpointsSlidingWindowSuite : public DropDeadCheckpointsSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = DropDeadCheckpointsSuite::MakeConfig();
        cfg.cache_groups.insert(cfg.cache_groups.begin() + 1,
                                CacheGroupConfig{.group_id = "swa",
                                                 .block_granularity = kP,
                                                 .total_pages = cfg.device_allocator.total_pages,
                                                 .attn_kind = AttnKind::kSlidingWindow,
                                                 .sliding_window_tokens = 4});
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<DropDeadCheckpointsSlidingWindowSuite>,
                 "DropDeadCheckpointsSlidingWindowSuite.EveryTurnResumesAtTheCheckpoint") {
    for (const bool in_forward : {false, true}) {
        INFO(in_forward);
        ResetWith(in_forward, /*host_cache=*/false);
        const std::vector<std::int32_t> tokens = MakeTokens(22);
        Submit(RequestWithTokens("seed", tokens));
        REQUIRE(RunPrefill("seed", 22).size() == 3u);
        Decode("seed", 3);
        SendFinish("seed");
        AckWriteBacks(PlanOnce());
        CHECK(scheduler_->TailEntries() == (in_forward ? 0u : 2u));
        CHECK(scheduler_->AvailableLcmBlocks() == config_.device_allocator.NumUsableBlocks());
        CHECK(Probe("resent", tokens).prefix_tokens == (in_forward ? 20 : 0));
        CHECK(Probe("longer", Extended(tokens, {600, 601, 602, 603})).prefix_tokens == (in_forward ? 20 : 22));
        CHECK(Probe("continued", Extended(tokens, {900, 901, 902, 77, 78})).prefix_tokens == (in_forward ? 20 : 25));
    }
}

// A model without State groups has no checkpoint to drop: its tails are
// resume points of their own, published with the in-forward checkpoint on.
class DropDeadCheckpointsFullOnlySuite : public StateCheckpointSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = StateCheckpointSuite::MakeConfig();
        std::erase_if(cfg.cache_groups,
                      [](const CacheGroupConfig& group) { return group.attn_kind == AttnKind::kState; });
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<DropDeadCheckpointsFullOnlySuite>,
                 "DropDeadCheckpointsFullOnlySuite.AModelWithoutStateGroupsKeepsItsTails") {
    config_ = MakeConfig();
    config_.decode_input_tokens = 1;
    config_.state_checkpoint_in_forward = true;
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
    Submit(RequestWithTokens("r", MakeTokens(6)));
    PlanOnce();
    SendForwardDone("r", {101});
    PlanOnce();  // first decode: the prompt end [4, 6) is published as a tail
    SendForwardDone("r", {102});
    SendFinish("r");  // the frontier 7: the tail [4, 7)
    CHECK(scheduler_->TailEntries() == 2u);

    Submit(RequestWithTokens("hit", {1, 2, 3, 4, 5, 6, 101, 77}));
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(plan);
    REQUIRE(batch != nullptr);
    {
        INFO("resumes at the finish's tail");
        CHECK(batch->extend_prefix_lens == std::vector<std::int32_t>{7});
    }
}

// Dead checkpoints beside aligned State checkpoints (a grain of 4096 over
// 128-token pages), which run with the in-forward checkpoint. The pre-tail
// checkpoint is then the prompt's last segment entrance 4096, which its
// single forward writes, and the State groups publish and match states only
// on the grain: no prompt would resume at an unaligned prompt end or finish
// anyway. The prompt end 4100, inside the page the entrance starts, and a
// finish past the prompt end are skipped; the prompt end 4300 lies further
// into its segment and keeps its tail. The aligned prompt end 8192 is never
// covered: its state is published, and a longer prompt resumes there.
class DropDeadCheckpointsAlignedSuite : public AlignedStateCheckpointSuite {};

TEST_CASE_METHOD(scheduler_test::Prepared<DropDeadCheckpointsAlignedSuite>,
                 "DropDeadCheckpointsAlignedSuite.NoAlignedCheckpointIsSkipped") {
    struct Case {
        std::int32_t prompt;
        std::int32_t decodes;
        std::size_t tails;
        std::int32_t longer_resumes;
    };
    for (const Case& c : {Case{4100, 2, 0, 4096}, Case{4100, 0, 0, 4096}, Case{4300, 2, 1, 4096},
                          Case{4300, 0, 1, 4096}, Case{8192, 2, 0, 8192}, Case{8192, 0, 0, 8192}}) {
        INFO("prompt=" << c.prompt << " decodes=" << c.decodes);
        Reset(/*host_cache=*/false, /*decode_width=*/1);
        const std::vector<std::int32_t> tokens = MakeTokens(c.prompt);
        Submit(RequestWithTokens("seed", tokens));
        {
            INFO("the forward writes the entrance 4096");
            REQUIRE(PlanAndStateRow("seed").size() == 3u);
        }
        SendForwardDone("seed", {900});
        for (std::int32_t step = 0; step < c.decodes; ++step) {
            ExecutionPlan plan;
            PlanAndStateRow("seed", &plan);
            if (step == 0) {
                const bool publishes_tail = c.prompt == 4300;
                {
                    INFO("the owner moves off a published partial page");
                    CHECK(plan.pages_to_copy.at("full").size() == (publishes_tail ? 1u : 0u));
                }
            }
            SendForwardDone("seed", {901 + step});
        }
        SendFinish("seed");
        AckWriteBacks(PlanOnce());
        CHECK(scheduler_->TailEntries() == c.tails);

        CHECK(Probe("resent", tokens).prefix_tokens == 4096);
        std::vector<std::int32_t> longer = tokens;
        longer.insert(longer.end(), {600, 601, 602, 603});
        CHECK(Probe("longer", longer).prefix_tokens == c.longer_resumes);
        std::vector<std::int32_t> continued = tokens;
        continued.insert(continued.end(), {900, 901, 77});
        CHECK(Probe("continued", continued).prefix_tokens == c.longer_resumes);
    }
}

// drop_short_prompt_end_checkpoints on the P role, with the in-forward
// checkpoint. Under the 8-token chunk budget a prompt of 8 tokens or fewer
// has no pre-tail checkpoint to cover its end; with the flag its finish
// publishes that end like a chunk end when it lies inside a page -- its full
// pages, no tail and no state -- and marks no input superseded.
class DropShortPromptEndsSuite : public StateCheckpointInForwardPrefillRoleSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = StateCheckpointInForwardPrefillRoleSuite::MakeConfig();
        cfg.drop_short_prompt_end_checkpoints = drop_;
        cfg.device_allocator.total_pages = device_pages_;
        cfg.host_allocator.total_pages = host_pages_;
        cfg.disable_l2_cache = host_pages_ <= 1;
        cfg.host_write_policy = write_policy_;
        cfg.prefix_replay_tokens = replay_tokens_;
        for (CacheGroupConfig& group : cfg.cache_groups) {
            group.total_pages = device_pages_;
        }
        SetTestSnapshotPool(cfg);
        return cfg;
    }

    // Rebuilds the scheduler with the flag as given and the suite's knobs.
    void ResetWith(bool drop) {
        drop_ = drop;
        config_ = WithHostPackingFromDevice(MakeConfig());
        scheduler_ = std::make_unique<Scheduler>(config_);
    }

    // Acknowledges the plan's Host loads; returns the rows they copy.
    std::int32_t AckLoads(const ExecutionPlan& plan) {
        std::int32_t rows = 0;
        for (const CacheOperation& operation : ExtractCacheOpsOfKind<LoadBackBatch>(plan)) {
            const auto& load = std::get<LoadBackBatch>(operation);
            for (std::size_t i = 0; i < load.op_ids.size(); ++i) {
                rows += static_cast<std::int32_t>(load.src_pages[i].size());
                SendLoadBackDone(load.op_ids[i]);
            }
        }
        return rows;
    }

    // Prefills `id`, already submitted and bootstrapped, alone to its end,
    // every copy acknowledged; returns where its first chunk resumed and adds
    // the rows its Host loads copied to `load_rows`, when given.
    std::int32_t Prefill(const std::string& id, std::int32_t prompt_tokens, std::int32_t* load_rows = nullptr) {
        std::int32_t first_prefix = -1;
        std::int32_t scheduled = 0;
        for (int round = 0; scheduled < prompt_tokens && round < 32; ++round) {
            const ExecutionPlan plan = PlanOnce();
            const std::int32_t loaded = AckLoads(plan);
            if (load_rows != nullptr) {
                *load_rows += loaded;
            }
            AckWriteBacks(plan);
            const ForwardBatch* batch = FindForwardBatch(plan);
            if (batch == nullptr || batch->request_ids.empty()) {
                continue;
            }
            CHECK(batch->request_ids == std::vector<std::string>{id});
            if (first_prefix < 0) {
                first_prefix = batch->extend_prefix_lens.at(0);
            }
            scheduled = batch->extend_prefix_lens.at(0) + batch->input_lengths.at(0);
            SendForwardDone(id,
                            scheduled == prompt_tokens ? std::vector<std::int32_t>{900} : std::vector<std::int32_t>{});
        }
        return first_prefix;
    }

    // The remote decode that hands `id` off, the PD ACK that finishes it, and
    // the plan carrying the finish's stores.
    void HandOff(const std::string& id) {
        const ExecutionPlan handoff = PlanOnce();
        CHECK(handoff.remote_decode.has_value());
        AckWriteBacks(handoff);
        SendPdSucceeded(id);
        AckWriteBacks(PlanOnce());
    }

    // One whole P-role turn; returns where its first chunk resumed (and adds
    // its Host load rows to `load_rows`, as Prefill does).
    std::int32_t Turn(const std::string& id, const std::vector<std::int32_t>& tokens,
                      std::int32_t* load_rows = nullptr) {
        Submit(RequestWithTokens(id, tokens));
        SendBootstrapped(id);
        const std::int32_t resumed = Prefill(id, static_cast<std::int32_t>(tokens.size()), load_rows);
        HandOff(id);
        return resumed;
    }

    // `tokens` followed by `n` tokens from `first` on.
    static std::vector<std::int32_t> Extend(std::vector<std::int32_t> tokens, std::int32_t first, std::int32_t n) {
        for (std::int32_t i = 0; i < n; ++i) {
            tokens.push_back(first + i);
        }
        return tokens;
    }

    bool drop_{false};
    std::int32_t device_pages_{257};
    std::int32_t host_pages_{257};
    SchedulerConfig::HostWritePolicy write_policy_{SchedulerConfig::HostWritePolicy::kWriteThrough};
    std::int32_t replay_tokens_{0};
};

// A 6-token prompt ends inside its second page. Without the flag its finish
// publishes the tail [4, 6) and its state, and streams both to Host; with it
// only the first page, so a longer prompt repeating the 6 tokens starts over.
TEST_CASE_METHOD(scheduler_test::Prepared<DropShortPromptEndsSuite>,
                 "DropShortPromptEndsSuite.AShortPromptEndIsNotPublished") {
    for (const bool drop : {false, true}) {
        INFO(drop);
        ResetWith(drop);
        CHECK(Turn("short", MakeTokens(6)) == 0);
        CHECK(scheduler_->TailEntries() == (drop ? 0u : 1u));
        {
            INFO("the page; or the page, the tail's KV block and three states");
            CHECK(scheduler_->HostPoolCachedBlocks() == (drop ? 1 : 1 + 1 + 3));
        }
        CHECK(Probe("longer", Extend(MakeTokens(6), 70, 4)).prefix_tokens == (drop ? 0 : 6));
        {
            INFO("every block is cache-only or free");
            CHECK(scheduler_->AvailableLcmBlocks() == config_.device_allocator.NumUsableBlocks());
        }
    }
}

// Nothing before the PD ACK depends on the drop: with the flag or without
// it, the admission reserves no copy-in block for the prompt end, which no
// first decode publishes on this role, and the remote decode that hands the
// prompt off publishes no tail. Only the ACK's publication differs.
TEST_CASE_METHOD(scheduler_test::Prepared<DropShortPromptEndsSuite>,
                 "DropShortPromptEndsSuite.OnlyThePdAckDecidesAShortPromptEnd") {
    for (const bool drop : {false, true}) {
        INFO(drop);
        ResetWith(drop);
        Submit(RequestWithTokens("short", MakeTokens(6)));
        SendBootstrapped("short");
        const ExecutionPlan prefill = PlanOnce();
        REQUIRE(FindForwardBatch(prefill) != nullptr);
        {
            INFO("no copy-in block");
            CHECK(HeldOutsideTables() == 0);
        }
        AckWriteBacks(prefill);
        SendForwardDone("short", {900});
        const ExecutionPlan handoff = PlanOnce();
        REQUIRE(handoff.remote_decode.has_value());
        {
            INFO("the hand-off publishes no tail");
            CHECK(scheduler_->TailEntries() == 0u);
        }
        CHECK(HeldOutsideTables() == 0);
        AckWriteBacks(handoff);
        SendPdSucceeded("short");
        AckWriteBacks(PlanOnce());
        CHECK(scheduler_->TailEntries() == (drop ? 0u : 1u));
    }
}

// The same under write-back, where nothing reaches the Host at publication,
// on a Device of nine usable blocks: the 20-token contender's admission
// (6 KV pages including its decode slot + 3 live State blocks = 9) evicts the
// short prompt's cache. Without the flag that is a checkpoint boundary -- the
// tail at 6 with its states, over the first page -- written back whole, so a
// longer prompt still resumes at 6, from the Host. With it the lone page has
// no checkpoint at or under it: it leaves as a dead entry, never written back.
TEST_CASE_METHOD(scheduler_test::Prepared<DropShortPromptEndsSuite>,
                 "DropShortPromptEndsSuite.UnderWriteBackADroppedShortPromptEndWritesNothingBack") {
    device_pages_ = 10;
    write_policy_ = SchedulerConfig::HostWritePolicy::kWriteBack;
    for (const bool drop : {false, true}) {
        INFO(drop);
        ResetWith(drop);
        Turn("short", MakeTokens(6));
        CHECK(scheduler_->TailEntries() == (drop ? 0u : 1u));
        {
            INFO("nothing is stored at publication");
            CHECK(scheduler_->HostPoolCachedBlocks() == 0);
        }
        Turn("contender", MakeTokens(20, 9000));
        const HostCacheStats stats = scheduler_->GetHostCacheStats();
        {
            INFO("the page and the tail's KV block");
            CHECK(stats.eviction_stores.blocks.at(0) == (drop ? 0u : 2u));
        }
        for (std::size_t group = 1; group < 4; ++group) {
            {
                INFO("the tail's state");
                CHECK(stats.eviction_stores.blocks.at(group) == (drop ? 0u : 1u));
            }
        }
        {
            INFO("the lone page");
            CHECK(stats.dead_entries_not_written_back == (drop ? 1u : 0u));
        }
        const Resume longer = Probe("longer", Extend(MakeTokens(6), 70, 1));
        CHECK(longer.prefix_tokens == (drop ? 0 : 6));
        {
            INFO("the page, the tail's KV block and three states");
            CHECK(longer.load_rows == (drop ? 0 : 5));
        }
    }
}

// A page-aligned short prompt end is a chain boundary a longer prompt resumes
// from: the 8-token prompt keeps its state at 8.
TEST_CASE_METHOD(scheduler_test::Prepared<DropShortPromptEndsSuite>,
                 "DropShortPromptEndsSuite.AnAlignedShortPromptEndKeepsItsState") {
    ResetWith(/*drop=*/true);
    Turn("aligned", MakeTokens(8));
    CHECK(Probe("longer", Extend(MakeTokens(8), 70, 4)).prefix_tokens == 8);
}

// A prompt long enough for a pre-tail checkpoint is the dead-checkpoint
// rule's alone: the 22-token prompt's end is covered by its checkpoint 20
// either way, and a longer prompt resumes there.
TEST_CASE_METHOD(scheduler_test::Prepared<DropShortPromptEndsSuite>,
                 "DropShortPromptEndsSuite.ALongPromptIsUnchanged") {
    for (const bool drop : {false, true}) {
        INFO(drop);
        ResetWith(drop);
        Turn("long", MakeTokens(22));
        CHECK(scheduler_->TailEntries() == 0u);
        CHECK(Probe("longer", Extend(MakeTokens(22), 70, 4)).prefix_tokens == 20);
    }
}

// A model without State groups keeps its short prompt ends with the flag:
// its tails are resume points of their own, so a longer prompt resumes at
// the 6-token prompt's end.
class DropShortPromptEndsFullOnlySuite : public DropShortPromptEndsSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = DropShortPromptEndsSuite::MakeConfig();
        std::erase_if(cfg.cache_groups,
                      [](const CacheGroupConfig& group) { return group.attn_kind == AttnKind::kState; });
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<DropShortPromptEndsFullOnlySuite>,
                 "DropShortPromptEndsFullOnlySuite.AModelWithoutStateGroupsKeepsItsShortPromptEnds") {
    ResetWith(/*drop=*/true);
    Turn("short", MakeTokens(6));
    CHECK(scheduler_->TailEntries() == 1u);
    Submit(RequestWithTokens("longer", Extend(MakeTokens(6), 70, 4)));
    SendBootstrapped("longer");
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(plan);
    REQUIRE(batch != nullptr);
    {
        INFO("resumes at the prompt end's tail");
        CHECK(batch->extend_prefix_lens == std::vector<std::int32_t>{6});
    }
}

// The superseded-input mark stands for a long turn. Under a 2-token replay
// tail the 25-token t1 ends past the page its checkpoint 20 starts, so
// nothing covers its end and it publishes its tail at 25. t2, t1 and three
// more tokens, resumes at that tail -- past its own checkpoint 24, so its
// page-aligned end 28 is published as ever -- and its finish marks the tail
// superseded, with the flag or without it, under either Host write policy.
// The contender's first chunk needs the room of one tail: the marked one
// leaves, as t2's reclaim, and a prompt continuing t2 resumes at 28.
TEST_CASE_METHOD(scheduler_test::Prepared<DropShortPromptEndsSuite>,
                 "DropShortPromptEndsSuite.ALongTurnStillSupersedesTheTailItResumedFrom") {
    replay_tokens_ = 2;
    device_pages_ = 23;
    for (const auto policy :
         {SchedulerConfig::HostWritePolicy::kWriteThrough, SchedulerConfig::HostWritePolicy::kWriteBack}) {
        for (const bool drop : {false, true}) {
            INFO("policy " << static_cast<int>(policy) << ", drop " << drop);
            write_policy_ = policy;
            ResetWith(drop);
            const std::vector<std::int32_t> t1 = MakeTokens(25);
            CHECK(Turn("t1", t1) == 0);
            {
                INFO("the uncovered prompt end at 25");
                CHECK(scheduler_->TailEntries() == 1u);
            }
            const std::vector<std::int32_t> t2 = Extend(t1, 100, 3);
            CHECK(Turn("t2", t2) == 25);
            CHECK(scheduler_->GetHostCacheStats().device_evictions.request_reclaim.blocks == 0u);
            Turn("contender", MakeTokens(8, 9000));
            {
                INFO("the tail at 25: its KV block and three states");
                CHECK(scheduler_->GetHostCacheStats().device_evictions.request_reclaim.blocks == 4u);
            }
            CHECK(Probe("t2-next", Extend(t2, 200, 3)).prefix_tokens == 28);
        }
    }
}

// With the flag a short prompt resumes from a tail checkpoint on the Device
// only where a junction cut published one: at a KV tail cached with no state,
// here one L3 brings in without its state objects (another engine stored the
// tail; the state reads fail). s1 finds the KV to 6 and no state there, so
// its first chunk is cut at that junction, and the next chunk's admission
// publishes the states there under the tail's hash; a junction publishes only
// its state, so the tail's KV stays the Host's. s2 resumes at that tail, the
// Device's states over the Host's KV. Without the flag s2 publishes its end
// at 7 and marks the tail superseded; with it s2 drops that end, leaving no
// state past 6, and marks nothing: the tail is still the deepest checkpoint
// the next such prompt can resume at. The contender's admission needs room
// on a Device of twelve blocks: a marked tail leaves first, as s2's reclaim;
// an unmarked one is an admission victim like any other entry.
class DropShortPromptEndsL3Suite : public DropShortPromptEndsSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = DropShortPromptEndsSuite::MakeConfig();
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
        return cfg;
    }

    void Tick(std::int64_t now_us, bool allow_forward, bool allow_storage) {
        ExecutionEvent tick;
        tick.With(cache::StorageTick{now_us, allow_forward, allow_storage, StoragePressure{0, 0, 0}});
        scheduler_->Advance(std::move(tick));
    }
    void StorageDone(std::uint64_t op_id, std::vector<std::uint8_t> success) {
        ExecutionEvent done;
        const std::size_t num_keys = success.size();
        done.With(cache::StorageDone{op_id, std::move(success), true, std::vector<std::uint8_t>(num_keys, 0)});
        scheduler_->Advance(std::move(done));
    }
    static std::vector<StorageOperation> StorageOps(const ExecutionPlan& plan) {
        std::vector<StorageOperation> ops;
        for (const auto& operation : plan.Operations()) {
            if (const auto* cache = std::get_if<CacheOperation>(&operation)) {
                if (const auto* storage = std::get_if<StorageOperation>(cache)) {
                    ops.push_back(*storage);
                }
            }
        }
        return ops;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<DropShortPromptEndsL3Suite>,
                 "DropShortPromptEndsL3Suite.ADroppedShortPromptEndSupersedesNoInput") {
    device_pages_ = 10;
    for (const bool drop : {false, true}) {
        INFO(drop);
        ResetWith(drop);
        Submit(RequestWithTokens("s1", Extend(MakeTokens(6), 70, 1)));
        SendBootstrapped("s1");
        Tick(1, /*allow_forward=*/false, /*allow_storage=*/true);
        const std::vector<StorageOperation> queries = StorageOps(PlanOnce());
        REQUIRE(queries.size() == 1u);
        const auto& query = std::get<StorageQueryOperation>(queries.front());
        StorageDone(query.op_id, std::vector<std::uint8_t>(query.keys.size(), 1));
        const std::vector<StorageOperation> gets = StorageOps(PlanOnce());
        REQUIRE(gets.size() == 1u);
        const auto& get = std::get<StorageGetOperation>(gets.front());
        {
            INFO("the page, the tail's KV block and three states");
            REQUIRE(get.keys.size() == 5u);
        }
        std::vector<std::uint8_t> read;
        for (const CacheKey& key : get.keys) {
            read.push_back(key.group_id == 0 ? 1 : 0);  // the state objects fail
        }
        StorageDone(get.op_id, read);
        Tick(2, /*allow_forward=*/true, /*allow_storage=*/false);
        const ExecutionPlan first = PlanOnce();
        const ForwardBatch* batch = FindForwardBatch(first);
        REQUIRE(batch != nullptr);
        {
            INFO("no state to resume at");
            REQUIRE(batch->extend_prefix_lens.at(0) == 0);
        }
        {
            INFO("cut at the KV junction");
            REQUIRE(batch->input_lengths.at(0) == 6);
        }
        AckLoads(first);
        AckWriteBacks(first);
        SendForwardDone("s1");
        CHECK(Prefill("s1", 7) == 6);
        HandOff("s1");
        {
            INFO("the junction at 6; s1's own end at 7 without the flag");
            REQUIRE(scheduler_->TailEntries() == (drop ? 1u : 2u));
        }

        std::int32_t s2_load_rows = 0;
        {
            INFO("the tail at 6");
            REQUIRE(Turn("s2", Extend(MakeTokens(6), 80, 1), &s2_load_rows) == 6);
        }
        {
            INFO("the tail's KV block, from the Host");
            CHECK(s2_load_rows == 1);
        }
        Turn("contender", MakeTokens(8, 9000));
        const CacheEvictor::DeviceEvictionStats evictions = scheduler_->GetHostCacheStats().device_evictions;
        {
            INFO("the tail at 6: its three states");
            CHECK(evictions.request_reclaim.blocks == (drop ? 0u : 3u));
        }
        CHECK(evictions.admission.blocks > 0u);
    }
}

// prefill_chunk_yield_tokens with in-forward checkpoints: a 3-token prompt
// arriving beside the 22-token seed's first and third chunks makes them give
// way, ending on the page before 8 - 3 -- [0, 4) and [12, 16) -- and the
// chunk after them, [16, 22), still spans the boundary 20 from a page and
// writes the checkpoint in its forward. The same prompt sent again resumes
// there.
class StateCheckpointInForwardYieldSuite : public StateCheckpointInForwardPrefillRoleSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = StateCheckpointInForwardPrefillRoleSuite::MakeConfig();
        cfg.max_batch_size = 4;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.prefill_chunk_yield_tokens = 4;
        return cfg;
    }

    // Plans one round with `id` in its batch, acknowledges the plan's
    // write-backs and hand-offs, lands every row (a completed prompt with a
    // sampled token) and returns `id`'s chunk and checkpoint length. Every
    // other row must complete its prompt, and the completing rows come first.
    std::pair<std::pair<std::int32_t, std::int32_t>, std::int32_t> PlanChunkOf(const std::string& id,
                                                                               ExecutionPlan* plan_out) {
        ExecutionPlan plan = PlanOnce();
        AckWriteBacks(plan);
        if (plan.remote_decode) {
            for (const std::string& handed_off : plan.remote_decode->request_ids) {
                SendPdSucceeded(handed_off);
            }
        }
        const ForwardBatch* batch = FindForwardBatch(plan);
        REQUIRE((batch != nullptr && std::ranges::find(batch->request_ids, id) != batch->request_ids.end()));
        CHECK(CompletingPrefillsFormAPrefix(*batch));
        std::pair<std::pair<std::int32_t, std::int32_t>, std::int32_t> chunk;
        for (std::size_t row = 0; row < batch->NumExtends(); ++row) {
            const std::int32_t end = batch->extend_prefix_lens[row] + batch->input_lengths[row];
            const bool complete = end == batch->prefill_lengths[row];
            if (batch->request_ids[row] == id) {
                chunk = {{batch->extend_prefix_lens[row], end}, batch->extend_state_checkpoint_lens[row]};
            } else {
                {
                    INFO(batch->request_ids[row] << " is carried whole");
                    CHECK(complete);
                }
            }
            SendForwardDone(batch->request_ids[row],
                            complete ? std::vector<std::int32_t>{900} : std::vector<std::int32_t>{});
        }
        if (plan_out != nullptr) {
            *plan_out = std::move(plan);
        }
        return chunk;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointInForwardYieldSuite>,
                 "StateCheckpointInForwardYieldSuite.TheChunkAfterOneThatGaveWayStillWritesTheCheckpoint") {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    const std::vector<std::int32_t> tokens = MakeTokens(22);
    Submit(RequestWithTokens("seed", tokens));
    SendBootstrapped("seed");
    std::vector<std::pair<std::int32_t, std::int32_t>> chunks;
    std::vector<std::int32_t> checkpoint_lens;
    std::int32_t checkpoint_block = 0;
    for (int round = 0; round < 6 && (chunks.empty() || chunks.back().second < 22); ++round) {
        if (round == 0 || round == 2) {
            const std::string id = "short" + std::to_string(round);
            Submit(RequestWithTokens(id, MakeTokens(3, 500 + 10 * round)));
            SendBootstrapped(id);
        }
        ExecutionPlan plan;
        const auto [chunk, checkpoint_len] = PlanChunkOf("seed", &plan);
        chunks.push_back(chunk);
        checkpoint_lens.push_back(checkpoint_len);
        if (checkpoint_len > 0) {
            checkpoint_block = StateRow(*FindForwardBatch(plan), "state0", "seed").at(2);
        }
    }
    CHECK(chunks == (std::vector<std::pair<std::int32_t, std::int32_t>>{{0, 4}, {4, 12}, {12, 16}, {16, 22}}));
    CHECK(checkpoint_lens == (std::vector<std::int32_t>{0, 0, 0, 4}));
    REQUIRE(checkpoint_block > 0);
    const ExecutionPlan handoff = PlanOnce();
    REQUIRE(handoff.remote_decode.has_value());
    AckWriteBacks(handoff);

    Submit(RequestWithTokens("resent", tokens));
    SendBootstrapped("resent");
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(plan);
    REQUIRE(batch != nullptr);
    REQUIRE(batch->request_ids == std::vector<std::string>{"resent"});
    CHECK(batch->extend_prefix_lens == std::vector<std::int32_t>{20});
    {
        INFO("resumes from the in-forward checkpoint");
        CHECK(StateRow(*batch, "state0", "resent").at(0) == checkpoint_block);
    }
    AckWriteBacks(plan);
}

// The same at serving geometry -- 256-token pages, a 16384-token budget and
// at most 4096 tokens yielded -- with a 1000-token prompt arriving every
// round: the 40960-token prompt's chunks that cannot finish end on the page
// before 16384 - 1000 past their start -- at 15360 and 30720 -- each carrying
// that round's prompt whole in a row ahead of its own, and its last chunk
// [30720, 40960) -- which runs first, that round's prompt admitted behind it
// -- still writes the in-forward checkpoint at 40704, where the same prompt
// sent again resumes.
class StateCheckpointInForwardServingYieldSuite : public StateCheckpointInForwardYieldSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = StateCheckpointInForwardYieldSuite::MakeConfig();
        cfg.prefix_granularity = 256;
        cfg.max_scheduled_tokens = 16384;
        cfg.max_batch_size = 8;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.prefill_chunk_yield_tokens = 4096;
        cfg.device_allocator.total_pages = 1025;
        for (CacheGroupConfig& group : cfg.cache_groups) {
            group.total_pages = cfg.device_allocator.total_pages;
            if (group.attn_kind != AttnKind::kState) {
                group.block_granularity = cfg.prefix_granularity;
            }
        }
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointInForwardServingYieldSuite>,
                 "StateCheckpointInForwardServingYieldSuite.ChunksThatGiveWayEndOnPagesBeforeTheCheckpoint") {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    const std::vector<std::int32_t> tokens = MakeTokens(40960);
    Submit(RequestWithTokens("first", tokens));
    SendBootstrapped("first");
    std::vector<std::pair<std::int32_t, std::int32_t>> chunks;
    std::vector<std::int32_t> checkpoint_lens;
    std::vector<std::vector<std::string>> batches;
    for (int round = 0; round < 8 && (chunks.empty() || chunks.back().second < 40960); ++round) {
        const std::string id = "short" + std::to_string(round);
        Submit(RequestWithTokens(id, MakeTokens(1000, 1000000 + 10000 * round)));
        SendBootstrapped(id);
        ExecutionPlan plan;
        const auto [chunk, checkpoint_len] = PlanChunkOf("first", &plan);
        chunks.push_back(chunk);
        checkpoint_lens.push_back(checkpoint_len);
        const ForwardBatch* batch = FindForwardBatch(plan);
        REQUIRE(batch != nullptr);
        batches.push_back(batch->request_ids);
    }
    CHECK(chunks == (std::vector<std::pair<std::int32_t, std::int32_t>>{{0, 15360}, {15360, 30720}, {30720, 40960}}));
    CHECK(checkpoint_lens == (std::vector<std::int32_t>{0, 0, 40704 - 30720}));
    {
        INFO("every round's prompt runs in the same forward");
        CHECK(batches ==
              (std::vector<std::vector<std::string>>{{"short0", "first"}, {"short1", "first"}, {"first", "short2"}}));
    }
    const ExecutionPlan handoff = PlanOnce();
    REQUIRE(handoff.remote_decode.has_value());
    AckWriteBacks(handoff);

    Submit(RequestWithTokens("resent", tokens));
    SendBootstrapped("resent");
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(plan);
    REQUIRE(batch != nullptr);
    REQUIRE(batch->request_ids == std::vector<std::string>{"resent"});
    {
        INFO("resumes from the in-forward checkpoint");
        CHECK(batch->extend_prefix_lens == std::vector<std::int32_t>{40704});
    }
    AckWriteBacks(plan);
}

// Mixed batches beside one decoding request, which takes one token of every
// round's 8 and leaves 7 for the prefill.
class StateCheckpointInForwardMixedSuite : public StateCheckpointInForwardSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = StateCheckpointInForwardSuite::MakeConfig();
        cfg.enable_mixed_prefill_decode = true;
        return cfg;
    }

    void StartDecoding() {
        Submit(RequestWithTokens("decoding", {501, 502, 503}));
        AckWriteBacks(PlanOnce());
        SendForwardDone("decoding", {800});
    }

    struct MixedPrefill {
        std::vector<std::pair<std::int32_t, std::int32_t>> chunks;
        std::int32_t checkpoint_len{0};
        std::int32_t checkpoint_block{0};
    };

    // Plans `id`'s prefill beside the decode to its end, landing every round.
    MixedPrefill RunPrefillBesideTheDecode(const std::string& id, std::int32_t prompt_tokens) {
        MixedPrefill out;
        for (std::int32_t round = 0; round < 12; ++round) {
            const ExecutionPlan plan = PlanOnce();
            const ForwardBatch* batch = FindForwardBatch(plan);
            REQUIRE((batch != nullptr && batch->request_ids.size() == 2u));
            const auto row =
                static_cast<std::size_t>(std::ranges::find(batch->request_ids, id) - batch->request_ids.begin());
            REQUIRE(row < 2u);
            const std::int32_t start = batch->extend_prefix_lens.at(row);
            const std::int32_t end = start + batch->input_lengths.at(row);
            out.chunks.emplace_back(start, end);
            if (batch->extend_state_checkpoint_lens.at(row) > 0) {
                out.checkpoint_len = batch->extend_state_checkpoint_lens.at(row);
                out.checkpoint_block = StateRow(*batch, "state0", id).at(2);
            }
            AckWriteBacks(plan);
            SendForwardDone("decoding", {801 + round});
            SendForwardDone(id, end == prompt_tokens ? std::vector<std::int32_t>{900} : std::vector<std::int32_t>{});
            if (end == prompt_tokens) {
                break;
            }
        }
        return out;
    }
};

// Plain chunks [0, 7), [7, 14), [14, 21) of a 22-token prompt would span its
// boundary 20 from inside a page and write nothing. A chunk ending within a
// chunk of the boundary ends on a page instead -- [7, 12), [12, 16) -- so the
// chunk [16, 22) writes the checkpoint 4 tokens in.
TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointInForwardMixedSuite>,
                 "StateCheckpointInForwardMixedSuite.ChunksNearTheBoundaryEndOnAPageUnderABudgetCutShort") {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    StartDecoding();
    const std::vector<std::int32_t> tokens = MakeTokens(22);
    Submit(RequestWithTokens("seed", tokens));
    const MixedPrefill prefill = RunPrefillBesideTheDecode("seed", 22);
    CHECK(prefill.chunks == (std::vector<std::pair<std::int32_t, std::int32_t>>{{0, 7}, {7, 12}, {12, 16}, {16, 22}}));
    CHECK(prefill.checkpoint_len == 4);
    SendFinish("seed");
    AckWriteBacks(PlanOnce());

    const Resume resent = Probe("resent", tokens);
    CHECK(resent.prefix_tokens == 20);
    {
        INFO("resumes from the in-forward checkpoint");
        CHECK(resent.state_row.at(0) == prefill.checkpoint_block);
    }
}

// A junction before the boundary fixes where a later chunk starts: the
// 22-token prompt shares a cached 24-token prompt's first four pages but no
// state checkpoint below them, so it resumes at 0 with the junction at 16.
// [7, 14) keeps its budget rather than end on the page at 12, the junction
// cuts [14, 16), and the chunk [16, 22) writes the checkpoint.
TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointInForwardMixedSuite>,
                 "StateCheckpointInForwardMixedSuite.AJunctionBeforeTheBoundaryLeavesTheChunksBeforeItWhole") {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    const std::vector<std::int32_t> cached = MakeTokens(24);
    Submit(RequestWithTokens("cached", cached));
    RunPrefill("cached", 24);
    SendFinish("cached");
    AckWriteBacks(PlanOnce());

    StartDecoding();
    std::vector<std::int32_t> tokens(cached.begin(), cached.begin() + 16);
    for (std::int32_t i = 0; i < 6; ++i) {
        tokens.push_back(700 + i);
    }
    Submit(RequestWithTokens("seed", tokens));
    const MixedPrefill prefill = RunPrefillBesideTheDecode("seed", 22);
    CHECK(prefill.chunks == (std::vector<std::pair<std::int32_t, std::int32_t>>{{0, 7}, {7, 14}, {14, 16}, {16, 22}}));
    CHECK(prefill.checkpoint_len == 4);
}

// The checkpoint's block is an extra the pool may not hold right now. When a
// request resumes from a cached State checkpoint (occupying slot 0 beside its
// live slot 1) in a pool with no room for a third State block per group, the
// chunk spanning the boundary instead ends at it, as a cut would: one more
// round, and the next chunk's rotation releases the prior checkpoint and
// publishes the chunk's live slot at 12, which the same prompt sent again
// resumes from.
class StateCheckpointInForwardTightPoolSuite : public StateCheckpointInForwardSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = StateCheckpointInForwardSuite::MakeConfig();
        // Twenty usable blocks: seed resumes at 8 (12 prepaid KV pages + 3
        // slot-0 checkpoint blocks + 3 live slot-1 blocks = 18); the
        // in-forward checkpoint's three blocks (21) do not fit, while cutting
        // at 12 and rotating on the next chunk releases slot 0 and fits.
        cfg.device_allocator.total_pages = 21;
        for (CacheGroupConfig& group : cfg.cache_groups) {
            group.total_pages = cfg.device_allocator.total_pages;
        }
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointInForwardTightPoolSuite>,
                 "StateCheckpointInForwardTightPoolSuite.AChunkEndsAtTheBoundaryWhenTheCheckpointBlockDoesNotFit") {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    Submit(RequestWithTokens("prefix", MakeTokens(8)));
    RunPrefill("prefix", 8);
    SendFinish("prefix");
    AckWriteBacks(PlanOnce());

    const std::vector<std::int32_t> tokens = MakeTokens(14);
    Submit(RequestWithTokens("seed", tokens));
    const std::vector<Chunk> chunks = RunPrefill("seed", 14);
    {
        INFO("no room for the checkpoint's block: a cut at 12");
        REQUIRE(chunks.size() == 2u);
    }
    CHECK(chunks[0].prefix_tokens == 8);
    CHECK(chunks[0].tokens == 4);
    CHECK(chunks[1].tokens == 2);
    for (const Chunk& chunk : chunks) {
        CHECK(chunk.checkpoint_len == 0);
        CHECK(chunk.state_rows[0].size() == 2u);
    }
    SendFinish("seed");
    AckWriteBacks(PlanOnce());

    const Resume resent = Probe("resent", tokens);
    CHECK(resent.prefix_tokens == 12);
    {
        INFO("the live slot of the chunk ending at 12");
        CHECK(resent.state_row.at(0) == chunks[0].state_rows[0][1]);
    }
}

// A retraction right after the forward that wrote the checkpoint is the
// request's next publication point: it publishes the checkpoint, and the
// suspended request holds no Device block. With a 6-token replay tail the
// 26-token prompt's boundary is 20, inside the chunk [16, 24); the knob
// retracts the prefilling request at the fourth plan, once that chunk landed.
class StateCheckpointInForwardRetractionSuite : public StateCheckpointInForwardSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = StateCheckpointInForwardSuite::MakeConfig();
        cfg.prefix_replay_tokens = 6;
        cfg.debug_force_retraction_interval = -4;
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointInForwardRetractionSuite>,
                 "StateCheckpointInForwardRetractionSuite.ARetractionPublishesTheCheckpointAndHoldsNoDeviceBlock") {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    const std::vector<std::int32_t> tokens = MakeTokens(26);
    Submit(RequestWithTokens("seed", tokens));
    std::int32_t checkpoint_block = 0;
    for (const std::int32_t end : {8, 16, 24}) {
        const ExecutionPlan plan = PlanOnce();
        const ForwardBatch* batch = FindForwardBatch(plan);
        REQUIRE(batch != nullptr);
        REQUIRE(batch->request_ids == std::vector<std::string>{"seed"});
        REQUIRE(batch->extend_prefix_lens.at(0) + batch->input_lengths.at(0) == end);
        if (end == 24) {
            {
                INFO("the state after position 16 + 4");
                CHECK(batch->extend_state_checkpoint_lens.at(0) == 4);
            }
            const std::vector<std::int32_t> row = StateRow(*batch, "state0", "seed");
            REQUIRE(row.size() == 3u);
            checkpoint_block = row[2];
        }
        SendForwardDone("seed");
    }

    const ExecutionPlan retraction = PlanOnce();
    REQUIRE(scheduler_->RetractedSize() == 1u);
    AckImageStores(retraction);
    {
        INFO("the suspended request holds no Device block; the index keeps the checkpoint");
        CHECK(scheduler_->AvailableLcmBlocks() == config_.device_allocator.NumUsableBlocks());
    }

    const ExecutionPlan readmit = PlanOnce();
    REQUIRE(FindRestore(readmit) != nullptr);
    AckRestores(readmit);
    const ExecutionPlan last = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(last);
    REQUIRE(batch != nullptr);
    CHECK(batch->extend_prefix_lens == std::vector<std::int32_t>{24});
    CHECK(batch->extend_state_checkpoint_lens == std::vector<std::int32_t>{0});
    SendForwardDone("seed", {900});
    SendFinish("seed");
    AckWriteBacks(PlanOnce());

    const Resume resent = Probe("resent", tokens);
    CHECK(resent.prefix_tokens == 20);
    {
        INFO("resumes from the checkpoint the retraction published");
        CHECK(resent.state_row.at(0) == checkpoint_block);
    }
    {
        INFO("every block is cache-only or free");
        CHECK(scheduler_->AvailableLcmBlocks() == config_.device_allocator.NumUsableBlocks());
    }
}

// A request that finishes right after its prefill (a one-token budget) never
// rotates: finish publishes slot 1 as the prefill wrote it -- the state after
// the prompt -- and the partial KV block in place, and a longer prompt resumes
// from exactly those blocks.
TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointSuite>,
                 "StateCheckpointSuite.FinishRightAfterPrefillPublishesThePrefillsLiveSlotInPlace") {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    Submit(RequestSpec{.request_id = "r", .tokens = MakeTokens(7), .max_new_tokens = 1});
    const ExecutionPlan prefill = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(prefill);
    REQUIRE(batch != nullptr);
    const std::vector<std::int32_t> state_row = StateRow(*batch, "state0", "r");
    const std::vector<std::int32_t> full_row = batch->BlockTables().at("full").at(0);
    REQUIRE(state_row.size() == 2u);
    REQUIRE(full_row.size() == 2u);  // [0,4) [4,8): seven prompt tokens and the decode slot
    SendForwardDone("r", {101});
    SendFinish("r");  // no decode step ran: computed tokens 7, frontier inside block 1
    PlanOnce();
    CHECK(scheduler_->TailEntries() == 1u);

    // [1..7, 77] resumes at 7: slot 0 is the block the prefill wrote as its
    // live slot, and the KV tail copy is made from the prefill's own block.
    Submit(RequestWithTokens("hit", {1, 2, 3, 4, 5, 6, 7, 77}));
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* hit = FindForwardBatch(plan);
    REQUIRE(hit != nullptr);
    CHECK(hit->extend_prefix_lens == std::vector<std::int32_t>{7});
    {
        INFO("the prefill's live slot, not its input");
        CHECK(StateRow(*hit, "state0", "hit").at(0) == state_row.at(1));
    }
    REQUIRE(plan.pages_to_copy.at("full").size() == 1u);
    {
        INFO("the partial block as written");
        CHECK(plan.pages_to_copy.at("full").front().first == full_row.at(1));
    }
    CHECK(hit->BlockTables().at("full").at(0).at(0) == full_row.at(0));
}

// A finish lands on the sampled token while, under the overlap schedule, the
// decode consuming that token is already dispatched. The request parks in
// Finishing with its pages; nothing is published at 8, where the live slot is
// being written. When that decode's result lands the frontier is 9 (102
// consumed, 103 the unconsumed sample) and the request settles there in the
// same advance: the state the decode wrote, the KV tail [8, 9), the pages
// released.
TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointSuite>,
                 "StateCheckpointSuite.FinishWithAForwardInFlightSettlesAtTheFrontierThatForwardLands") {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    Submit(RequestSpec{.request_id = "r", .tokens = MakeTokens(7), .max_new_tokens = 8});
    REQUIRE(FindForwardBatch(PlanOnce()) != nullptr);
    SendForwardDone("r", {101});
    REQUIRE(FindForwardBatch(PlanOnce()) != nullptr);  // first decode: publishes the state at 7, rotates
    SendForwardDone("r", {102});
    const ExecutionPlan second = PlanOnce();  // second decode, in flight: writes slot 1 in place
    const ForwardBatch* batch = FindForwardBatch(second);
    REQUIRE(batch != nullptr);
    const std::vector<std::int32_t> live = StateRow(*batch, "state0", "r");
    const std::int32_t held = scheduler_->AvailableLcmBlocks();
    SendFinish("r");  // decided on 102, which the decode in flight consumes
    PlanOnce();
    {
        INFO("the pages stay held while a forward is out");
        CHECK(scheduler_->AvailableLcmBlocks() == held);
    }
    {
        INFO("only the prompt end's tail; nothing published at 8");
        CHECK(scheduler_->TailEntries() == 1u);
    }

    SendForwardDone("r", {103});  // lands: the request settles at 9
    CHECK(scheduler_->TailEntries() == 2u);
    {
        INFO("every block is cache-only or free");
        CHECK(scheduler_->AvailableLcmBlocks() == config_.device_allocator.NumUsableBlocks());
    }
    const Resume resume = Probe("hit", {1, 2, 3, 4, 5, 6, 7, 101, 102, 77});
    CHECK(resume.prefix_tokens == 9);
    {
        INFO("the live slot the in-flight decode wrote");
        CHECK(resume.state_row.at(0) == live.at(1));
    }
}

// A finish with no forward out settles with the Finish event itself, as it
// always did: the frontier's tail and state are published and the pages
// released before the next plan.
TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointSuite>,
                 "StateCheckpointSuite.AQuiescentFinishSettlesWithTheFinishEvent") {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    Submit(RequestWithTokens("r", MakeTokens(6)));
    PlanOnce();
    SendForwardDone("r", {101});
    PlanOnce();  // first decode
    SendForwardDone("r", {102});
    CHECK(scheduler_->TailEntries() == 1u);
    SendFinish("r");
    {
        INFO("the frontier's tail");
        CHECK(scheduler_->TailEntries() == 2u);
    }
    CHECK(scheduler_->AvailableLcmBlocks() == config_.device_allocator.NumUsableBlocks());
    CHECK(Probe("hit", {1, 2, 3, 4, 5, 6, 101, 77}).prefix_tokens == 7);
}

// Mixed batches under the overlap schedule, in a pool small enough for a long
// prompt to evict what no request holds.
class PaddedFirstDecodeSuite : public StateCheckpointSuite {
protected:
    static constexpr std::int32_t kPages = 28;

    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = StateCheckpointSuite::MakeConfig();
        cfg.device_allocator.total_pages = kPages;
        cfg.host_allocator.total_pages = kPages;
        for (CacheGroupConfig& group : cfg.cache_groups) {
            group.total_pages = kPages;
        }
        cfg.max_scheduled_tokens = 48;
        cfg.max_batch_size = 4;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.overlap_schedule_depth = 1;
        cfg.enable_mixed_prefill_decode = true;
        return cfg;
    }
};

// Two requests prefill the same prompt and both first decodes rotate their
// State slots behind the prefills. "a" publishes the prompt end first, so
// "b" shares the canonical prompt-end state, now in slot 0. b stops on its
// first sampled token: its first decode runs as a padding row and never
// writes the fresh slot 1. a's second decode lets the published copy go and
// a long prompt pressures the cache, but b keeps the shared checkpoint pinned
// until its padded decode lands. Its finish publishes slot 0, so the next
// prompt resumes from the prompt-end state, not an unwritten slot 1.
TEST_CASE_METHOD(scheduler_test::Prepared<PaddedFirstDecodeSuite>,
                 "PaddedFirstDecodeSuite.AFinishBehindAPaddedFirstDecodePublishesThePromptEndFromSlotZero") {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    const std::vector<std::int32_t> prompt = MakeTokens(6);
    Submit(RequestSpec{.request_id = "a", .tokens = prompt, .max_new_tokens = 8});
    Submit(RequestSpec{.request_id = "b", .tokens = prompt, .max_new_tokens = 1});
    REQUIRE(FindForwardBatch(PlanOnce()) != nullptr);  // both prefills
    const ExecutionPlan first_decodes = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(first_decodes);
    REQUIRE(batch != nullptr);
    const std::vector<std::int32_t> a_row = StateRow(*batch, "state0", "a");
    const std::vector<std::int32_t> b_row = StateRow(*batch, "state0", "b");
    {
        INFO("b's prompt-end state, rotated into slot 0");
        REQUIRE(b_row.at(0) > 0);
    }
    {
        INFO("both requests pin the canonical prompt-end checkpoint");
        REQUIRE(b_row.at(0) == a_row.at(0));
    }
    SendForwardDone("a", {101});
    SendForwardDone("b", {102});
    SendFinish("b");  // its first token reached its limit; its first decode is out
    Submit(RequestSpec{.request_id = "long", .tokens = MakeTokens(12, 100), .max_new_tokens = 1});
    const ExecutionPlan evicting = PlanOnce();  // a's second decode and the long prompt
    batch = FindForwardBatch(evicting);
    REQUIRE(batch != nullptr);
    REQUIRE(batch->request_ids == (std::vector<std::string>{"long", "a"}));
    SendForwardDone("a", {103});
    SendForwardDone("b");  // the padding row keeps no token: b settles at the prompt end
    SendForwardDone("long", {104});
    SendAbortEvent("a");
    SendFinish("long");

    std::vector<std::int32_t> next = prompt;
    next.push_back(77);
    const Resume resume = Probe("next", next);
    CHECK(resume.prefix_tokens == 6);
    {
        INFO("b publishes the prompt-end checkpoint, not the fresh slot " << b_row.at(1) << " no forward wrote");
        CHECK(resume.state_row.at(0) == b_row.at(0));
    }
}

// An abort of a finishing request releases its pages without publishing.
TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointSuite>,
                 "StateCheckpointSuite.AnAbortWhileFinishingPublishesNothing") {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    Submit(RequestWithTokens("r", MakeTokens(6)));
    PlanOnce();
    SendForwardDone("r", {101});
    PlanOnce();  // decode in flight
    SendFinish("r");
    AbortAndRetire("r");
    {
        INFO("the prompt end only");
        CHECK(scheduler_->TailEntries() == 1u);
    }
    CHECK(scheduler_->AvailableLcmBlocks() == config_.device_allocator.NumUsableBlocks());
    CHECK(Probe("miss", {1, 2, 3, 4, 5, 6, 101, 77}).prefix_tokens == 6);
}

TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointSuite>,
                 "StateCheckpointSuite.AbortReleasesBothSlotsAndPublishesNothing") {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    const std::int32_t empty = scheduler_->EmptyLcmBlocks();
    Submit(RequestWithTokens("r", MakeTokens(6)));
    PlanOnce();
    SendForwardDone("r", {101});
    PlanOnce();  // first decode: prompt end published (page + tail + state)
    SendForwardDone("r", {102});
    PlanOnce();  // slot 0 released
    AbortAndRetire("r");
    PlanOnce();
    // Only the published entries stay: page [1 2 3 4], the tail [5 6] in the
    // full group, and the prompt-end state in each state group.
    CHECK(scheduler_->EmptyLcmBlocks() == empty - 2 - 3);
    {
        INFO("all of them evictable");
        CHECK(scheduler_->AvailableLcmBlocks() == empty);
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointSuite>,
                 "StateCheckpointSuite.SpeculativeDecodeWritesTheLiveSlotInPlace") {
    Reset(/*host_cache=*/false, /*decode_width=*/3);
    Submit(RequestWithTokens("r", MakeTokens(6)));
    PlanOnce();
    SendForwardDone("r", {101});
    const std::vector<std::int32_t> first = PlanAndStateRow("r");
    REQUIRE(first[0] > 0);
    REQUIRE(first[1] > 0);
    std::int32_t token = 102;
    for (const std::int32_t accepted : {3, 1, 2, 3}) {
        std::vector<std::int32_t> tokens;
        for (std::int32_t i = 0; i < accepted; ++i) {
            tokens.push_back(token++);
        }
        SendForwardDone("r", tokens);
        ExecutionEvent reserve;
        reserve.With(
            forward::UpdateReserveNumTokens{.request_id = "r", .reserve_num_tokens_in_next_schedule_event = 3});
        scheduler_->Advance(reserve);
        {
            INFO("verify widths grow the KV table, never the state table");
            CHECK(PlanAndStateRow("r") == (std::vector<std::int32_t>{0, first[1]}));
        }
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointSuite>,
                 "StateCheckpointSuite.AStateCheckpointLeavesWithItsKvTail") {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    Submit(RequestWithTokens("r", MakeTokens(6)));
    PlanOnce();
    SendForwardDone("r", {101});
    PlanOnce();  // prompt end: tail [5 6] and the state at 6 published
    SendForwardDone("r", {102});
    SendFinish("r");
    PlanOnce();
    REQUIRE(scheduler_->TailEntries() == 2u);
    CHECK(Probe("hit", {1, 2, 3, 4, 5, 6, 77}).prefix_tokens == 6);

    // Flooding the pool evicts the tails' KV blocks; the states published
    // with them go too, so nothing orphaned is ever matched.
    for (std::int32_t i = 0; i < 40; ++i) {
        const std::string id = "flood" + std::to_string(i);
        Submit(RequestWithTokens(id, MakeTokens(24, 1000 * (i + 1))));
        PlanOnce();
        SendForwardDone(id);
        PlanOnce();
        SendForwardDone(id);
        PlanOnce();
        SendForwardDone(id, {7});
        SendFinish(id);
        PlanOnce();
    }
    {
        INFO("r's tails were evicted with their blocks");
        CHECK(scheduler_->TailEntries() == 0u);
    }
    CHECK(Probe("miss", {1, 2, 3, 4, 5, 6, 77}).prefix_tokens == 0);
}

TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointSuite>,
                 "StateCheckpointSuite.AHostCheckpointLoadsIntoSlotZero") {
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    Submit(RequestWithTokens("r", MakeTokens(6)));
    AckWriteBacks(PlanOnce());
    SendForwardDone("r", {101});
    AckWriteBacks(PlanOnce());  // prompt end: page, tail and the three states stream to Host
    SendForwardDone("r", {102});
    SendFinish("r");
    AckWriteBacks(PlanOnce());
    CHECK(scheduler_->HostPoolCachedBlocks() >= 1 + 1 + 3);
    REQUIRE(scheduler_->ClearL1Cache());

    // The Host tier matches the prompt-end checkpoint: the state loads into a
    // fresh slot 0 and the KV tail into private pages.
    const Resume host_hit = Probe("hit", {1, 2, 3, 4, 5, 6, 77});
    CHECK(host_hit.prefix_tokens == 6);
    CHECK(host_hit.state_row.at(0) > 0);
    CHECK(host_hit.state_row.at(1) > 0);
    {
        INFO("page, tail block and one state per group");
        CHECK(host_hit.load_rows == 1 + 1 + 3);
    }
}

// The Host-suffix rule (a hit is a Device KV prefix plus a Host suffix) through
// the scheduler. A Host hit publishes the KV pages it loads on the Device but
// keeps its loaded checkpoint private, so the next prompt finds the KV of h0,
// h1 on the Device and the checkpoint at 8 on the Host alone. It resumes at 8
// and loads only the three checkpoints -- the Device's pages are claimed, not
// reloaded -- and counts as a Host win that loads no KV and gains the whole
// hit.
TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointSuite>,
                 "StateCheckpointSuite.ADeviceKvHitLoadsOnlyTheHostCheckpoint") {
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    Submit(RequestWithTokens("r", MakeTokens(8)));
    AckWriteBacks(PlanOnce());
    SendForwardDone("r", {101});
    AckWriteBacks(PlanOnce());  // prompt end: two pages and the three states stream to Host
    SendForwardDone("r", {102});
    SendFinish("r");
    AckWriteBacks(PlanOnce());
    REQUIRE(scheduler_->ClearL1Cache());

    std::vector<std::int32_t> prompt = MakeTokens(8);
    prompt.push_back(77);
    const Resume warm = Probe("warm", prompt);
    CHECK(warm.prefix_tokens == 8);
    {
        INFO("two pages and one state per group");
        CHECK(warm.load_rows == 2 + 3);
    }
    const HostCacheStats before = scheduler_->GetHostCacheStats();
    const Resume hit = Probe("hit", prompt);
    const HostCacheStats after = scheduler_->GetHostCacheStats();
    CHECK(hit.prefix_tokens == 8);
    CHECK(hit.state_row.at(0) > 0);
    {
        INFO("one state per group");
        CHECK(hit.load_rows == 3);
    }
    CHECK(after.prefix_loads.ops - before.prefix_loads.ops == 1u);
    CHECK(after.prefix_hits.host_hit_tokens - before.prefix_hits.host_hit_tokens == 0u);
    CHECK(after.prefix_hits.host_gain_tokens - before.prefix_hits.host_gain_tokens == 8u);
}

// A Host hit publishes its extension pages on the Device; the next prompt
// resumes on them and loads only the Host pages and checkpoints beyond them
// (BoundaryTreeCoordinatorTest.AHostExtensionKeepsItsPagesLinkedToTheirParents
// checks the tree nodes they leave).
TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointSuite>,
                 "StateCheckpointSuite.AHostHitResumesOnAnEarlierHostHitsPages") {
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    // r1's prompt end publishes pages 0 and 1 with the checkpoint at 8; r2
    // resumes there and its prompt end publishes pages 2 and 3 with the
    // checkpoint at 16. All of it streams to the Host.
    for (const std::int32_t prompt_tokens : {8, 16}) {
        const std::string id = "r" + std::to_string(prompt_tokens);
        Submit(RequestWithTokens(id, MakeTokens(prompt_tokens)));
        AckWriteBacks(PlanOnce());
        SendForwardDone(id, {101});
        AckWriteBacks(PlanOnce());  // prompt end
        SendForwardDone(id, {102});
        SendFinish(id);
        AckWriteBacks(PlanOnce());
    }
    REQUIRE(scheduler_->ClearL1Cache());

    // A Host hit at 8 brings pages 0 and 1 back to the Device; the next
    // prompt resumes at 16 on them plus the Host's pages 2 and 3, which its
    // admission publishes on the Device.
    std::vector<std::int32_t> prompt = MakeTokens(8);
    prompt.push_back(77);
    REQUIRE(Probe("warm", prompt).prefix_tokens == 8);
    prompt = MakeTokens(16);
    prompt.push_back(77);
    const Resume hit = Probe("hit", prompt);
    CHECK(hit.prefix_tokens == 16);
    {
        INFO("pages 2 and 3 and one state per group");
        CHECK(hit.load_rows == 2 + 3);
    }
}

class StateOnlySuite : public StateCheckpointSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = StateCheckpointSuite::MakeConfig();
        std::erase_if(cfg.cache_groups, [](const CacheGroupConfig& group) { return group.group_id == "full"; });
        return cfg;
    }
};

// A model with no KV group has no KV boundary to cut at: a prompt a page
// boundary could be matched at is not a junction, and the first chunk runs
// to the budget.
TEST_CASE_METHOD(scheduler_test::Prepared<StateOnlySuite>, "StateOnlySuite.NoKvGroupMeansNoJunctionCut") {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    Submit(RequestWithTokens("r", MakeTokens(7)));
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(plan);
    REQUIRE(batch != nullptr);
    CHECK(batch->input_lengths == std::vector<std::int32_t>{7});
    const std::vector<std::int32_t> row = StateRow(*batch, "state0", "r");
    {
        INFO("a cold-start chunk leaves slot 0 null");
        CHECK(row.at(0) == 0);
    }
    CHECK(plan.pages_to_zero.at("state0") == std::vector<std::int32_t>{row.at(1)});
    SendForwardDone("r", {101});
    SendFinish("r");
    PlanOnce();

    // The prompt-end checkpoint at 7 is the only one: a longer prompt sharing
    // the seven tokens resumes there, one sharing fewer resumes at zero.
    CHECK(Probe("hit", {1, 2, 3, 4, 5, 6, 7, 88, 89}).prefix_tokens == 7);
    CHECK(Probe("shorter", {1, 2, 3, 4, 5, 66, 67}).prefix_tokens == 0);
}

// A pool sized at two blocks per State group per live request: four one-page
// prompts fill it (2 History pages + 3 x 2 state blocks each).
class StateCapacitySuite : public StateCheckpointSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = StateCheckpointSuite::MakeConfig();
        cfg.device_allocator.total_pages = 1 + 4 * (2 + 3 * 2);
        for (CacheGroupConfig& group : cfg.cache_groups) {
            group.total_pages = cfg.device_allocator.total_pages;
        }
        cfg.max_batch_size = 8;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.decode_input_tokens = 1;
        return cfg;
    }
};

// Admission back-pressures instead of wedging: the zero state is a block the
// request already holds, so the first decode's rotation needs nothing from
// the pool, and every request runs to its end.
TEST_CASE_METHOD(scheduler_test::Prepared<StateCapacitySuite>,
                 "StateCapacitySuite.PromptsFillingThePoolNeverWedgeAtTheirFirstDecode") {
    constexpr std::int32_t kRequests = 6;
    constexpr std::int32_t kMaxNewTokens = 4;
    std::vector<RequestSpec> specs;
    for (std::int32_t i = 0; i < kRequests; ++i) {
        specs.push_back(RequestSpec{.request_id = "r" + std::to_string(i),
                                    .tokens = MakeTokens(kP, 100 * (i + 1)),
                                    .max_new_tokens = kMaxNewTokens});
    }
    Submit(specs);
    std::map<std::string, std::int32_t> generated;
    std::set<std::string> finished;
    std::int32_t idle_rounds = 0;
    for (std::int32_t round = 0; round < 200 && finished.size() < specs.size() && idle_rounds < 10; ++round) {
        const ExecutionPlan plan = PlanOnce();
        const ForwardBatch* batch = FindForwardBatch(plan);
        if (batch == nullptr || batch->request_ids.empty()) {
            ++idle_rounds;
            continue;
        }
        idle_rounds = 0;
        for (const std::string& id : batch->request_ids) {
            const std::int32_t n = ++generated[id];
            SendForwardDone(id, {1000 + n});
            if (n >= kMaxNewTokens) {
                SendFinish(id);
                finished.insert(id);
            }
        }
    }
    {
        INFO("every request finished");
        CHECK(finished.size() == specs.size());
    }
    PlanOnce();
    CHECK(scheduler_->WaitingSize() == 0u);
    CHECK(scheduler_->DecodingSize() == 0u);
    CHECK(scheduler_->ActiveLcmBlocks() == 0);
}

class StateRetractionSuite : public StateCheckpointSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = StateCheckpointSuite::MakeConfig();
        cfg.disable_l2_cache = false;
        cfg.debug_force_retraction_interval = 4;
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<StateRetractionSuite>,
                 "StateRetractionSuite.TheImageCarriesBothSlotsAndRestoresTheLiveOneAsACopy") {
    Submit(RequestWithTokens("r", MakeTokens(6)));
    AckWriteBacks(PlanOnce());  // plan 1: prefill
    SendForwardDone("r", {101});
    ExecutionPlan plan;
    const std::vector<std::int32_t> first = PlanAndStateRow("r", &plan);  // plan 2: first decode
    SendForwardDone("r", {102});
    const std::vector<std::int32_t> second = PlanAndStateRow("r", &plan);  // plan 3: slot 0 released
    CHECK(second == (std::vector<std::int32_t>{0, first[1]}));
    SendForwardDone("r", {103});

    // Plan 4 retracts r = [1..6, 101, 102, 103], frontier 8: the page
    // [101 102] completes, the state the decodes wrote is published as the
    // checkpoint at 8 and rides L2 like the KV pages; the pool carries only
    // the blob.
    const ExecutionPlan retraction = PlanOnce();
    REQUIRE(scheduler_->RetractedSize() == 1u);
    const SnapshotStoreBatch* store = FindSnapshotStore(retraction);
    REQUIRE(store != nullptr);
    CHECK(store->src_pages.at(0).empty());
    AckImageStores(retraction);

    const ExecutionPlan readmit = PlanOnce();
    const SnapshotRestoreBatch* restore = FindRestore(readmit);
    REQUIRE(restore != nullptr);
    REQUIRE(restore->request_ids == std::vector<std::string>{"r"});
    // Every state row is slot 1 restored as a private copy: an unkeyed L2
    // row, since the resumed request keeps writing it.
    std::int32_t state_rows = 0;
    for (std::size_t i = 0; i < restore->group_ids.at(0).size(); ++i) {
        if (restore->group_ids.at(0)[i] == 0) {
            continue;
        }
        ++state_rows;
        CHECK(restore->source_tiers.at(0)[i] == static_cast<std::uint8_t>(HostTier::kL2));
        CHECK(restore->content_hashes.at(0)[i].empty());
    }
    CHECK(state_rows == 3);
    AckRestores(readmit);
    const std::vector<std::int32_t> resumed = PlanAndStateRow("r");
    CHECK(resumed[0] == 0);
    CHECK(resumed[1] > 0);
    {
        INFO("a fresh block, not the published one");
        CHECK(resumed[1] != first[1]);
    }
    SendForwardDone("r", {104});
    CHECK(PlanAndStateRow("r") == resumed);
    SendForwardDone("r", {105});
    {
        INFO("the retraction's checkpoint");
        CHECK(Probe("hit", {1, 2, 3, 4, 5, 6, 101, 102, 77}).prefix_tokens == 8);
    }
}

// A restore whose planned victim is a tail block cascades to the state
// checkpoint published under the same hash -- the very block the image
// resumes on. Claiming before evicting pins it, as an admission's hit is.
class StateRestoreClaimSuite : public StateCheckpointSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = StateCheckpointSuite::MakeConfig();
        cfg.disable_l2_cache = false;
        cfg.debug_force_retraction_interval = 3;
        // One full and one State group over six usable blocks: the retraction
        // leaves five cache-only entries and one empty block, fewer than the
        // restore's two fresh ones.
        std::erase_if(cfg.cache_groups, [](const CacheGroupConfig& group) {
            return group.group_id == "state1" || group.group_id == "state2";
        });
        cfg.device_allocator.total_pages = 7;
        for (CacheGroupConfig& group : cfg.cache_groups) {
            group.total_pages = cfg.device_allocator.total_pages;
        }
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<StateRestoreClaimSuite>,
                 "StateRestoreClaimSuite.TheRestoreClaimsTheCheckpointBeforeEvictingItsTailCompanions") {
    Reset(/*host_cache=*/true, /*decode_width=*/2);
    // r = [1..6]: plan 1 prefills; plan 2 (the first decode) publishes the tail
    // at 6 and the checkpoint at 6, which rotates into slot 0 while the tail's
    // block is copied in; plan 3 retracts r at frontier 7 and publishes the
    // tail at 7 and the checkpoint at 7. The image: page 0 and slot 0 (the
    // checkpoint at 6) are published slots the restore claims from the
    // Device; the tail block and slot 1 are writable and come back as copies.
    // The two-token decode width makes the full group need a growth block
    // beyond the tail copy, so it evicts within its own index.
    Submit(RequestSpec{.request_id = "r", .tokens = MakeTokens(6), .max_new_tokens = 2});
    AckWriteBacks(PlanOnce());
    SendForwardDone("r", {101});
    ExecutionPlan plan;
    const std::vector<std::int32_t> first = PlanAndStateRow("r", &plan);
    {
        INFO("the checkpoint at 6 is the first decode's input");
        REQUIRE(first[0] > 0);
    }
    SendForwardDone("r", {102});
    const ExecutionPlan retraction = PlanOnce();
    REQUIRE(scheduler_->RetractedSize() == 1u);
    AckImageStores(retraction);
    REQUIRE(scheduler_->EmptyLcmBlocks() == 1);
    {
        INFO("five cache-only entries: page 0, the two tails' full blocks, the two checkpoints");
        REQUIRE(scheduler_->AvailableLcmBlocks() == 6);
    }

    // The restore claims page 0 and the checkpoint at 6 and needs fresh blocks
    // for the tail copy, the full group's growth and the live slot: more than
    // the one empty, so each group evicts within its own index -- the full
    // group the tail at 6's block, the oldest. Its cascade reaches the state
    // entry at 6, which the restore has already claimed and pinned; evicting
    // first would have taken it, and slot 0 would have come back as a keyed
    // Host load the plan never counted a block for.
    const ExecutionPlan readmit = PlanOnce();
    const SnapshotRestoreBatch* restore = FindRestore(readmit);
    REQUIRE(restore != nullptr);
    REQUIRE(restore->request_ids == std::vector<std::string>{"r"});
    std::int32_t keyed_state_rows = 0;
    std::int32_t unkeyed_state_rows = 0;
    for (std::size_t i = 0; i < restore->group_ids.at(0).size(); ++i) {
        if (restore->group_ids.at(0)[i] == 0) {
            continue;
        }
        (restore->content_hashes.at(0)[i].empty() ? unkeyed_state_rows : keyed_state_rows) += 1;
    }
    {
        INFO("slot 1 is a private copy");
        CHECK(unkeyed_state_rows == 1);
    }
    {
        INFO("slot 0 was claimed on the Device, not loaded");
        CHECK(keyed_state_rows == 0);
    }
    {
        INFO("the tail copy and the live slot");
        CHECK(restore->group_ids.at(0).size() == 2u);
    }
    // Three blocks count as a restore's: the full group's tail block at 6,
    // whose claimed checkpoint stays and is not counted, the State group's
    // checkpoint at 7, and the tail block at 7 it takes along. The stream to
    // Host and the image's L2 leg left Host holding all three.
    const CacheEvictor::DeviceEvictionCounts restored = scheduler_->GetHostCacheStats().device_evictions.restore;
    CHECK(restored.blocks == 3u);
    CHECK(restored.host_resident == 3u);
    AckRestores(readmit);
    // The resumed decode releases the claimed slot 0 and writes its copy of
    // slot 1 in place.
    const std::vector<std::int32_t> resumed = PlanAndStateRow("r");
    CHECK(resumed[0] == 0);
    CHECK(resumed[1] > 0);
}

// The same geometry under Host write-back, where a victim set leaves whole,
// with a second State group: r = [1..7] is retracted at frontier 8, a page
// boundary. Its restore could claim page 0, page 1 (full, never written
// again) and each State group's checkpoint at the tail 7 from the Device, and
// needs fresh blocks for each group's checkpoint at 8 (written in place) and
// the decode reserve: three, with two empty. The cache left is the tail 7's
// full block, beside the checkpoints at 7, and the checkpoints at 8, beside
// page 1 -- each set holding a block the claims protect, so with the claims
// nothing could leave. The restore claims nothing then: every slot comes back
// as a copy and r's own cache leaves whole. r then runs to its end, and
// nothing is left pinned or in flight.
TEST_CASE_METHOD(scheduler_test::Prepared<StateRestoreClaimSuite>,
                 "StateRestoreClaimSuite.ARetractionAtAPageBoundaryRestoresUnderWriteBack") {
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    config_.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
    // Nine usable blocks: the startup bound charges r's history, a tail
    // handover, the copy-in block beside it and two slots per State group.
    config_.device_allocator.total_pages = 10;
    config_.cache_groups.push_back(CacheGroupConfig{
        .group_id = "state1", .block_granularity = 0, .total_pages = 0, .attn_kind = AttnKind::kState});
    for (CacheGroupConfig& group : config_.cache_groups) {
        group.total_pages = config_.device_allocator.total_pages;
    }
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
    Submit(RequestSpec{.request_id = "r", .tokens = MakeTokens(7), .max_new_tokens = 4});
    AckWriteBacks(PlanOnce());  // plan 1: the prefill
    SendForwardDone("r", {101});
    AckWriteBacks(PlanOnce());  // plan 2: the first decode publishes the tail at 7 and its checkpoints
    SendForwardDone("r", {102});
    const ExecutionPlan retraction = PlanOnce();  // plan 3: the knob retracts r at frontier 8
    REQUIRE(scheduler_->RetractedSize() == 1u);
    AckImageStores(retraction);
    REQUIRE(scheduler_->EmptyLcmBlocks() == 2);
    REQUIRE(scheduler_->AvailableLcmBlocks() == 9);

    const HostCacheStats before = scheduler_->GetHostCacheStats();
    const ExecutionPlan readmit = PlanOnce();
    const SnapshotRestoreBatch* restore = FindRestore(readmit);
    {
        INFO("the restore fits");
        REQUIRE(restore != nullptr);
    }
    {
        INFO("both pages and both slots of each State group: nothing is claimed");
        CHECK(restore->group_ids.at(0).size() == 6u);
    }
    const HostCacheStats after = scheduler_->GetHostCacheStats();
    {
        INFO("r's own cache leaves");
        CHECK(after.device_evictions.restore.blocks - before.device_evictions.restore.blocks == 6u);
    }
    {
        INFO("what the image left on the Device alone");
        CHECK(after.eviction_stores.ops == before.eviction_stores.ops + 1);
    }
    AckWriteBacks(readmit);
    AckRestores(readmit);

    std::int32_t token = 103;
    for (std::int32_t round = 0; round < 16 && token <= 104; ++round) {
        const ExecutionPlan plan = PlanOnce();
        AckImageStores(plan);
        AckRestores(plan);
        const ForwardBatch* batch = FindForwardBatch(plan);
        if (batch == nullptr || batch->request_ids.empty()) {
            continue;
        }
        SendForwardDone("r", {token});
        if (token++ == 104) {
            SendFinish("r");
        }
    }
    AckImageStores(PlanOnce());
    CHECK(scheduler_->RequestTokenSize("r") == -1);
    CHECK(scheduler_->HostPoolPinnedBlocks() == 0);
    CHECK(scheduler_->CanClearCache());
}

// The same geometry with the KV-event feed on, drained after every plan as
// the event loop does. A drain drops the descriptor of a boundary no group
// holds on the Device any more, so the restore of r = [1..7] and r's
// publications after it must register what they mutate again: the tail at 7
// that slot 0's checkpoint (the first decode's input) is keyed under, and the
// pages of r's that came back as private copies. One block more than the
// claim tests: the startup bound charges r's 11-token limit a tail handover
// and the copy-in block beside it.
class StateRestoreKvEventsSuite : public StateRestoreClaimSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = StateRestoreClaimSuite::MakeConfig();
        cfg.enable_kv_cache_events = true;
        cfg.device_allocator.total_pages = 8;
        for (CacheGroupConfig& group : cfg.cache_groups) {
            group.total_pages = cfg.device_allocator.total_pages;
        }
        return cfg;
    }

    // Applies the Device stream to the boundaries it reports stored: a
    // removal names one stored before, and none is stored twice.
    void Drain() {
        for (const KvCacheEvent& event : scheduler_->DrainKvEvents()) {
            if (const auto* removed = std::get_if<KvBlockRemovedEvent>(&event)) {
                if (removed->medium != KvEventMedium::kDevice) continue;
                for (const std::uint64_t hash : removed->block_hashes) {
                    {
                        INFO("a removal names a boundary never stored");
                        CHECK(stored_.erase(hash) == 1u);
                    }
                }
                continue;
            }
            const auto& stored = std::get<KvBlockStoredEvent>(event);
            if (stored.medium != KvEventMedium::kDevice) continue;
            {
                INFO("a boundary is stored twice");
                CHECK(stored_.emplace(stored.block_hashes.front(), stored.token_ids).second);
            }
        }
    }
    ExecutionPlan PlanAndDrain() {
        ExecutionPlan plan = PlanOnce();
        Drain();
        return plan;
    }
    bool Stored(const std::vector<std::int32_t>& tokens) const {
        return std::ranges::any_of(stored_, [&tokens](const auto& entry) { return entry.second == tokens; });
    }
    // Plans 1 to 3: r's prefill, its first decode (the tail at 7 and the
    // checkpoint at 7, which rotates into slot 0) and the knob's retraction
    // at frontier 8 (the page [5 6 7 101] and the checkpoint at 8).
    ExecutionPlan RetractAtEight() {
        Submit(RequestSpec{.request_id = "r", .tokens = MakeTokens(7), .max_new_tokens = 4});
        AckWriteBacks(PlanAndDrain());
        SendForwardDone("r", {101});
        AckWriteBacks(PlanAndDrain());
        CHECK(Stored({5, 6, 7}));
        SendForwardDone("r", {102});
        ExecutionPlan retraction = PlanAndDrain();
        CHECK(scheduler_->RetractedSize() == 1u);
        CHECK(Stored({5, 6, 7, 101}));
        return retraction;
    }
    // Whether the restore copies a State row back from L2 under its key:
    // slot 0, which the ACK republishes.
    static bool RestoresAKeyedStateRow(const SnapshotRestoreBatch& restore) {
        for (std::size_t i = 0; i < restore.group_ids.at(0).size(); ++i) {
            if (restore.group_ids.at(0)[i] != 0 && !restore.content_hashes.at(0)[i].empty()) {
                return true;
            }
        }
        return false;
    }

    std::map<std::uint64_t, std::vector<std::int32_t>> stored_;
};

// Under write-through a prompt admitted before r's image lands evicts r's
// cache-only entries, the tail at 7 among them. The restore copies slot 0
// back from L2 and its ACK republishes the checkpoint under the tail's hash,
// which no page of r's chain names: the retraction kept the tail's boundary
// from its descriptor, and the restore registers it with the chain.
TEST_CASE_METHOD(scheduler_test::Prepared<StateRestoreKvEventsSuite>,
                 "StateRestoreKvEventsSuite.TheRestoreRegistersTheTailItsCheckpointIsKeyedUnder") {
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    const ExecutionPlan retraction = RetractAtEight();
    Submit(RequestSpec{.request_id = "o", .tokens = MakeTokens(8, 200), .max_new_tokens = 1});
    AckWriteBacks(PlanAndDrain());  // plan 4: o's prefill
    {
        INFO("o's admission evicted the tail's blocks");
        REQUIRE_FALSE(Stored({5, 6, 7}));
    }
    AckImageStores(retraction);
    SendForwardDone("o", {300});
    SendFinish("o");
    AckWriteBacks(PlanAndDrain());  // plan 5: o's finish streams its pages, pinned until this ACK
    const ExecutionPlan readmit = PlanAndDrain();
    const SnapshotRestoreBatch* restore = FindRestore(readmit);
    REQUIRE(restore != nullptr);
    REQUIRE(RestoresAKeyedStateRow(*restore));
    AckRestores(readmit);
    Drain();

    REQUIRE(FindForwardBatch(PlanAndDrain())->request_ids == std::vector<std::string>{"r"});
    SendForwardDone("r", {103});
    SendFinish("r");
    AckWriteBacks(PlanAndDrain());
    CHECK(scheduler_->RequestTokenSize("r") == -1);
    CHECK(scheduler_->HostPoolPinnedBlocks() == 0);
}

// Under write-back the restore claims nothing (see the write-back test of
// StateRestoreClaimSuite, whose geometry this takes: nine usable blocks and a
// second State group), so its own admission evicts the tail at 7 before the
// ACK republishes slot 0 there.
TEST_CASE_METHOD(scheduler_test::Prepared<StateRestoreKvEventsSuite>,
                 "StateRestoreKvEventsSuite.AWriteBackRestoreRegistersTheTailItEvictedFirst") {
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    config_.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
    config_.device_allocator.total_pages = 10;
    config_.cache_groups.push_back(CacheGroupConfig{
        .group_id = "state1", .block_granularity = 0, .total_pages = 0, .attn_kind = AttnKind::kState});
    for (CacheGroupConfig& group : config_.cache_groups) {
        group.total_pages = config_.device_allocator.total_pages;
    }
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
    AckImageStores(RetractAtEight());
    const ExecutionPlan readmit = PlanAndDrain();
    const SnapshotRestoreBatch* restore = FindRestore(readmit);
    REQUIRE(restore != nullptr);
    REQUIRE(RestoresAKeyedStateRow(*restore));
    {
        INFO("the restore evicted the tail's blocks");
        REQUIRE_FALSE(Stored({5, 6, 7}));
    }
    AckWriteBacks(readmit);
    AckRestores(readmit);
    Drain();
    REQUIRE(FindForwardBatch(PlanAndDrain())->request_ids == std::vector<std::string>{"r"});
}

// Without a Host pool the image rides the snapshot pool whole: the restore
// copies every slot back as a private copy and republishes nothing. o,
// admitted while r's image is in flight, takes the free blocks and evicts the
// tail at 7, its checkpoint and the checkpoint at 8. The full-history page at
// 8 remains advertised until its own blocks are evicted. o finishes at once, so
// its own entries are newer than r's pages, and the restore evicts both of
// those: with no block of page 1's left on the Device, a drain drops its
// descriptor. The knob retracts r again before it decodes (plan 6), at
// frontier 8 once more: no page is new, but the State checkpoint lands on the
// deepest page [5 6 7 101], whose descriptor that retraction registers.
TEST_CASE_METHOD(scheduler_test::Prepared<StateRestoreKvEventsSuite>,
                 "StateRestoreKvEventsSuite.ARetractionAfterAPoolRestoreRegistersThePageItsCheckpointLandsOn") {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    const ExecutionPlan retraction = RetractAtEight();
    Submit(RequestSpec{.request_id = "o", .tokens = MakeTokens(4, 200), .max_new_tokens = 1});
    PlanAndDrain();  // plan 4: o's prefill; the image's store has not landed
    {
        INFO("evicting State alone preserves the full-history page event");
        REQUIRE(Stored({5, 6, 7, 101}));
    }
    SendForwardDone("o", {300});
    SendFinish("o");
    AckImageStores(retraction);
    const ExecutionPlan readmit = PlanAndDrain();  // plan 5
    const SnapshotRestoreBatch* restore = FindRestore(readmit);
    REQUIRE(restore != nullptr);
    for (const std::string& hash : restore->content_hashes.at(0)) {
        {
            INFO("every row is a private copy");
            CHECK(hash.empty());
        }
    }
    {
        INFO("the restore evicted r's pages and checkpoint");
        REQUIRE(scheduler_->GetHostCacheStats().device_evictions.restore.blocks == 3u);
    }
    AckRestores(readmit);
    Drain();

    const ExecutionPlan again = PlanAndDrain();  // plan 6
    REQUIRE(scheduler_->RetractedSize() == 1u);
    AckImageStores(again);
    const ExecutionPlan resumed = PlanAndDrain();
    REQUIRE(FindRestore(resumed) != nullptr);
    AckRestores(resumed);
    Drain();
    REQUIRE(FindForwardBatch(PlanAndDrain())->request_ids == std::vector<std::string>{"r"});
}

// Retraction after the forward that wrote the in-forward checkpoint, before
// the request's next publication point: the retraction is that point, and the
// Retracted request holds no Device block (fsm::Retracted). Its image carries
// the rest; only the index keeps the published checkpoint.
class StateCheckpointInForwardRetractionPoolSuite : public StateCheckpointInForwardSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = StateCheckpointInForwardSuite::MakeConfig();
        cfg.device_allocator.total_pages = pool_pages_;
        for (CacheGroupConfig& group : cfg.cache_groups) {
            group.total_pages = cfg.device_allocator.total_pages;
        }
        cfg.prefix_replay_tokens = prefix_replay_tokens_;
        cfg.debug_force_retraction_interval = force_retraction_interval_;
        cfg.state_checkpoint_in_forward = in_forward_;
        SetTestSnapshotPool(cfg);
        return cfg;
    }

    struct Outcome {
        bool wrote_checkpoint{false};
        std::int32_t retractions{0};
        std::int32_t restores{0};
        bool finished{false};
        bool stalled{false};
    };

    // Runs one request until it finishes, or until ten rounds pass with no
    // forward, image store or restore: lands every forward (with a sampled
    // token at the prompt's end and at every decode), acknowledges every
    // store and restore, and finishes the request after `finish_after`
    // tokens.
    Outcome DriveOne(const RequestSpec& spec, std::int32_t finish_after) {
        Submit(spec);
        Outcome out;
        std::int32_t generated = 0;
        for (std::int32_t round = 0, idle = 0; round < 60 && !out.finished; ++round) {
            const ExecutionPlan plan = PlanOnce();
            const bool stores = FindSnapshotStore(plan) != nullptr;
            const bool restores = FindRestore(plan) != nullptr;
            out.retractions += stores ? 1 : 0;
            out.restores += restores ? 1 : 0;
            AckImageStores(plan);
            AckRestores(plan);
            const ForwardBatch* batch = FindForwardBatch(plan);
            const bool forwards = batch != nullptr && !batch->request_ids.empty();
            idle = forwards || stores || restores ? 0 : idle + 1;
            if (idle == 10) {
                out.stalled = true;
                break;
            }
            if (!forwards) {
                continue;
            }
            if (!batch->extend_prefix_lens.empty()) {
                out.wrote_checkpoint = out.wrote_checkpoint || batch->extend_state_checkpoint_lens.at(0) > 0;
                if (batch->extend_prefix_lens.at(0) + batch->input_lengths.at(0) < batch->prefill_lengths.at(0)) {
                    SendForwardDone(spec.request_id);
                    continue;
                }
            }
            SendForwardDone(spec.request_id, {5000 + ++generated});
            if (generated == finish_after) {
                SendFinish(spec.request_id);
                out.finished = true;
            }
        }
        AckImageStores(PlanOnce());
        return out;
    }

    // Every Device and snapshot block is free or an unpinned cache entry, and
    // no Host entry is pinned.
    void ExpectEveryBlockFreeOrCacheOnly() {
        CHECK(scheduler_->RetractedSize() == 0u);
        CHECK(scheduler_->ActiveLcmBlocks() == 0);
        CHECK(scheduler_->AvailableLcmBlocks() == config_.device_allocator.NumUsableBlocks());
        CHECK(scheduler_->SnapshotPoolFreeBlocks() == config_.snapshot_allocator.NumUsableBlocks());
        CHECK(scheduler_->HostPoolPinnedBlocks() == 0);
    }

    std::int32_t pool_pages_{257};
    // An 8-token replay tail puts a 30-token prompt's boundary at 20, inside
    // its third chunk [16, 24), which is not its last.
    std::int32_t prefix_replay_tokens_{8};
    std::int32_t force_retraction_interval_{-4};
    bool in_forward_{true};
};

// The 30-token prompt's chunks are [0, 8), [8, 16), [16, 24) -- which writes
// the checkpoint at 20 -- and [24, 30). Plan 4 retracts it in Prefilling after
// [16, 24), so the retraction publishes the checkpoint; the restore resumes it
// at 24.
TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointInForwardRetractionPoolSuite>,
                 "StateCheckpointInForwardRetractionPoolSuite.APrefillingVictimHoldsNoDeviceBlockWhileRetracted") {
    for (const bool host_cache : {false, true}) {
        INFO(host_cache);
        Reset(host_cache, /*decode_width=*/1);
        Submit(RequestWithTokens("r", MakeTokens(30)));
        for (std::int32_t chunk = 0; chunk < 3; ++chunk) {
            const ExecutionPlan plan = PlanOnce();
            const ForwardBatch* batch = FindForwardBatch(plan);
            REQUIRE(batch != nullptr);
            REQUIRE(batch->request_ids == std::vector<std::string>{"r"});
            CHECK(batch->extend_prefix_lens.at(0) == 8 * chunk);
            CHECK(batch->input_lengths.at(0) == 8);
            CHECK(batch->extend_state_checkpoint_lens.at(0) == (chunk == 2 ? 4 : 0));
            AckWriteBacks(plan);
            SendForwardDone("r");
        }

        const ExecutionPlan retraction = PlanOnce();
        {
            INFO("plan 4 retracts r in Prefilling");
            REQUIRE(scheduler_->RetractedSize() == 1u);
        }
        AckImageStores(retraction);
        CHECK(scheduler_->ActiveLcmBlocks() == 0);
        {
            INFO("a Retracted request holds no Device block, so every one is cache-only or free");
            CHECK(scheduler_->AvailableLcmBlocks() == config_.device_allocator.NumUsableBlocks());
        }

        const ExecutionPlan readmit = PlanOnce();
        REQUIRE(FindRestore(readmit) != nullptr);
        AckRestores(readmit);
        const ExecutionPlan resumed = PlanOnce();
        const ForwardBatch* batch = FindForwardBatch(resumed);
        REQUIRE(batch != nullptr);
        REQUIRE(batch->request_ids == std::vector<std::string>{"r"});
        CHECK(batch->extend_prefix_lens.at(0) == 24);
        CHECK(batch->input_lengths.at(0) == 6);
        AckWriteBacks(resumed);
        SendForwardDone("r", {900});
        AckWriteBacks(PlanOnce());
        SendForwardDone("r", {901});
        SendFinish("r");
        AckWriteBacks(PlanOnce());
        ExpectEveryBlockFreeOrCacheOnly();

        std::vector<std::int32_t> changed = MakeTokens(30);
        changed[24] = 991;
        {
            INFO("the retraction published the checkpoint");
            CHECK(Probe("changed", changed).prefix_tokens == 20);
        }
    }
}

// A Decoding victim: the 22-token prompt's last chunk [16, 22) writes the
// checkpoint at 20, the first decode publishes it, and plan 5 retracts r.
TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointInForwardRetractionPoolSuite>,
                 "StateCheckpointInForwardRetractionPoolSuite.ADecodingVictimHoldsNoDeviceBlockWhileRetracted") {
    prefix_replay_tokens_ = 0;
    force_retraction_interval_ = 5;
    for (const bool host_cache : {false, true}) {
        INFO(host_cache);
        Reset(host_cache, /*decode_width=*/1);
        Submit(RequestWithTokens("r", MakeTokens(22)));
        for (std::int32_t chunk = 0; chunk < 3; ++chunk) {
            const ExecutionPlan plan = PlanOnce();
            const ForwardBatch* batch = FindForwardBatch(plan);
            REQUIRE(batch != nullptr);
            CHECK(batch->extend_state_checkpoint_lens.at(0) == (chunk == 2 ? 4 : 0));
            AckWriteBacks(plan);
            SendForwardDone("r", chunk == 2 ? std::vector<std::int32_t>{900} : std::vector<std::int32_t>{});
        }
        AckWriteBacks(PlanOnce());
        SendForwardDone("r", {901});

        const ExecutionPlan retraction = PlanOnce();
        {
            INFO("plan 5 retracts r in Decoding");
            REQUIRE(scheduler_->RetractedSize() == 1u);
        }
        AckImageStores(retraction);
        CHECK(scheduler_->ActiveLcmBlocks() == 0);
        {
            INFO("a Retracted request holds no Device block, so every one is cache-only or free");
            CHECK(scheduler_->AvailableLcmBlocks() == config_.device_allocator.NumUsableBlocks());
        }

        const ExecutionPlan readmit = PlanOnce();
        REQUIRE(FindRestore(readmit) != nullptr);
        AckRestores(readmit);
        AckWriteBacks(PlanOnce());
        SendForwardDone("r", {902});
        SendFinish("r");
        AckWriteBacks(PlanOnce());
        ExpectEveryBlockFreeOrCacheOnly();

        std::vector<std::int32_t> changed = MakeTokens(22);
        changed[21] = 991;
        CHECK(Probe("changed", changed).prefix_tokens == 20);
    }
}

// The same victim's dead checkpoints: its first decode drops the covered
// prompt end and writes the live slot in place, the retraction publishes its
// frontier 23 as ever, and the finish at 24 after the restore publishes the
// page [20, 24) but no state. A prompt repeating the reply resumes at the
// retraction's 23, one changed in its last page at the checkpoint 20.
TEST_CASE_METHOD(
    scheduler_test::Prepared<StateCheckpointInForwardRetractionPoolSuite>,
    "StateCheckpointInForwardRetractionPoolSuite.ADecodingVictimWithADroppedPromptEndRestoresAndFinishes") {
    prefix_replay_tokens_ = 0;
    force_retraction_interval_ = 5;
    for (const bool host_cache : {false, true}) {
        INFO(host_cache);
        Reset(host_cache, /*decode_width=*/1);
        const std::vector<std::int32_t> tokens = MakeTokens(22);
        Submit(RequestWithTokens("r", tokens));
        for (std::int32_t chunk = 0; chunk < 3; ++chunk) {
            const ExecutionPlan plan = PlanOnce();
            REQUIRE(FindForwardBatch(plan) != nullptr);
            AckWriteBacks(plan);
            SendForwardDone("r", chunk == 2 ? std::vector<std::int32_t>{900} : std::vector<std::int32_t>{});
        }
        {
            INFO("the first decode releases slot 0");
            CHECK(PlanAndStateRow("r").at(0) == 0);
        }
        CHECK(scheduler_->TailEntries() == 0u);
        SendForwardDone("r", {901});

        const ExecutionPlan retraction = PlanOnce();
        {
            INFO("plan 5 retracts r in Decoding");
            REQUIRE(scheduler_->RetractedSize() == 1u);
        }
        AckImageStores(retraction);
        CHECK(scheduler_->TailEntries() == 1u);

        const ExecutionPlan readmit = PlanOnce();
        REQUIRE(FindRestore(readmit) != nullptr);
        AckRestores(readmit);
        AckWriteBacks(PlanOnce());
        SendForwardDone("r", {902});
        SendFinish("r");
        AckWriteBacks(PlanOnce());
        ExpectEveryBlockFreeOrCacheOnly();

        std::vector<std::int32_t> continued = tokens;
        continued.insert(continued.end(), {900, 901, 77, 78});
        CHECK(Probe("continued", continued).prefix_tokens == 23);
        std::vector<std::int32_t> changed = tokens;
        changed[21] = 991;
        CHECK(Probe("changed", changed).prefix_tokens == 20);
    }
}

// A restore reserves the copy-in block of the prompt end its victim's first
// decode publishes, like the victim's first admission, and none for a dead
// one. Plan 3 retracts the 22-token prompt in Prefilling after [0, 8) and
// [8, 16), releasing the copy-in block of the partial page [20, 24) it held
// without the in-forward checkpoint; plan 4 restores it. Its last chunk
// [16, 22) then writes the checkpoint at 20 with the in-forward checkpoint,
// and the first decode publishes the prompt end and spends the block only
// without it.
TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointInForwardRetractionPoolSuite>,
                 "StateCheckpointInForwardRetractionPoolSuite.ARestoreReservesNoCopyInBlockForADeadPromptEnd") {
    prefix_replay_tokens_ = 0;
    force_retraction_interval_ = -3;
    for (const bool in_forward : {false, true}) {
        INFO(in_forward);
        in_forward_ = in_forward;
        Reset(/*host_cache=*/false, /*decode_width=*/1);
        Submit(RequestWithTokens("r", MakeTokens(22)));
        for (std::int32_t chunk = 0; chunk < 2; ++chunk) {
            const ExecutionPlan plan = PlanOnce();
            REQUIRE(FindForwardBatch(plan) != nullptr);
            CHECK(HeldOutsideTables() == (in_forward ? 0 : 1));
            AckWriteBacks(plan);
            SendForwardDone("r");
        }

        const ExecutionPlan retraction = PlanOnce();
        {
            INFO("plan 3 retracts r in Prefilling");
            REQUIRE(scheduler_->RetractedSize() == 1u);
        }
        AckImageStores(retraction);
        {
            INFO("the retraction released the copy-in block");
            CHECK(HeldOutsideTables() == 0);
        }
        const ExecutionPlan readmit = PlanOnce();
        REQUIRE(FindRestore(readmit) != nullptr);
        AckRestores(readmit);
        {
            INFO("the copy-in block of the partial page [20, 24)");
            CHECK(HeldOutsideTables() == (in_forward ? 0 : 1));
        }

        const ExecutionPlan last_chunk = PlanOnce();
        const ForwardBatch* batch = FindForwardBatch(last_chunk);
        REQUIRE(batch != nullptr);
        REQUIRE(batch->request_ids == std::vector<std::string>{"r"});
        CHECK(batch->extend_prefix_lens.at(0) == 16);
        CHECK(batch->input_lengths.at(0) == 6);
        CHECK(batch->extend_state_checkpoint_lens.at(0) == (in_forward ? 4 : 0));
        AckWriteBacks(last_chunk);
        SendForwardDone("r", {900});
        const ExecutionPlan first_decode = PlanOnce();
        REQUIRE(FindForwardBatch(first_decode) != nullptr);
        {
            INFO("the owner moves off a published prompt end's partial page");
            CHECK(first_decode.pages_to_copy.at("full").size() == (in_forward ? 0u : 1u));
        }
        CHECK(scheduler_->TailEntries() == (in_forward ? 0u : 1u));
        AckWriteBacks(first_decode);
        SendForwardDone("r", {901});
        SendFinish("r");
        AckWriteBacks(PlanOnce());
        ExpectEveryBlockFreeOrCacheOnly();
    }
}

// A restore after one retraction re-reserves the whole remaining budget (one
// more 4096-token safe-step window than the first admission prepaid), and the
// capacity model promises that a request's limit fits an otherwise empty
// pool. In the smallest pool that admits a 30-token prompt with a 4108-token
// budget, the first admission leaves room for the checkpoint's three blocks
// beside the chunk [16, 24), and plan 4 retracts r after that chunk. Nothing
// else lives, so its restore must follow, with the checkpoint as without it.
TEST_CASE_METHOD(
    scheduler_test::Prepared<StateCheckpointInForwardRetractionPoolSuite>,
    "StateCheckpointInForwardRetractionPoolSuite.ARetractedVictimIsRestoredInTheSmallestPoolThatAdmitsIt") {
    constexpr std::int32_t kPrompt = 30;
    constexpr std::int32_t kBudget = 4108;
    for (const bool in_forward : {false, true}) {
        INFO("in_forward " << in_forward);
        in_forward_ = in_forward;
        for (pool_pages_ = (kPrompt + kBudget) / kP;; ++pool_pages_) {
            Reset(/*host_cache=*/false, /*decode_width=*/1);
            if (scheduler_->MaxSingleRequestTokens() >= kPrompt + kBudget) {
                break;
            }
        }
        const Outcome out =
            DriveOne(RequestSpec{.request_id = "r", .tokens = MakeTokens(kPrompt), .max_new_tokens = kBudget},
                     /*finish_after=*/2);
        CHECK(out.wrote_checkpoint == in_forward);
        CHECK(out.retractions == 1);
        {
            INFO("r is Retracted (RetractedSize "
                 << scheduler_->RetractedSize() << ") and no request holds Device pages (ActiveLcmBlocks "
                 << scheduler_->ActiveLcmBlocks() << "), yet only " << scheduler_->AvailableLcmBlocks() << " of "
                 << config_.device_allocator.NumUsableBlocks() << " blocks are available to its restore");
            CHECK_FALSE(out.stalled);
        }
        CHECK(out.restores == 1);
        CHECK(out.finished);
        ExpectEveryBlockFreeOrCacheOnly();
    }
}

// ---------------------------------------------------------------------------
// The Host write-back policy on the P role, and on the fused role below
// (StateCheckpointFusedHostSuite): nothing streams at publication; what an
// admission or a restore evicts reaches Host L2 in the same plan, by whole
// segments, and publishes there once its copy lands. The full group packs four
// blocks per parent, each State group one. A 22-token session leaves 5 pages, a
// tail of 2 and the three checkpoints at its tail: 9 blocks in 2 + 3 parents.
// The Device has 8 parents, so a second prompt's first chunk (6 State parents)
// needs room the session holds.
// ---------------------------------------------------------------------------
class StateCheckpointPrefillHostSuite : public StateCheckpointInForwardPrefillRoleSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = StateCheckpointInForwardPrefillRoleSuite::MakeConfig();
        cfg.role = role_;
        cfg.state_checkpoint_in_forward = in_forward_;
        cfg.device_allocator.total_pages = device_pages_;
        cfg.host_allocator.total_pages = host_pages_;
        cfg.disable_l2_cache = false;
        cfg.host_write_policy = write_policy_;
        cfg.enable_kv_cache_events = kv_events_;
        cfg.checkpoint_retention_requests = checkpoint_retention_requests_;
        for (CacheGroupConfig& group : cfg.cache_groups) {
            const bool is_state = group.attn_kind == AttnKind::kState;
            group.cache_blocks_per_lcm_block = is_state ? 1 : 4;
            group.total_pages = (cfg.device_allocator.total_pages - 1) * group.cache_blocks_per_lcm_block + 1;
            group.shard_count = is_state ? 1 : kv_shard_count_;
        }
        SetTestSnapshotPool(cfg);
        return cfg;
    }

    // A P request from submission to its PD ACK: bootstrap, prefill (each
    // plan's write-backs acknowledged at once), the remote decode that hands
    // it off, the ACK that finishes it and publishes its prompt end.
    // Returns the hand-off plan.
    ExecutionPlan CompleteSession(const std::string& id, const std::vector<std::int32_t>& tokens) {
        Submit(RequestWithTokens(id, tokens));
        SendBootstrapped(id);
        RunPrefill(id, static_cast<std::int32_t>(tokens.size()));
        ExecutionPlan handoff = PlanOnce();
        CHECK(handoff.remote_decode.has_value());
        AckWriteBacks(handoff);
        SendPdSucceeded(id);
        return handoff;
    }

    std::int32_t device_pages_{9};
    std::int32_t host_pages_{13};
    bool in_forward_{false};
    bool kv_events_{false};
    // KV parallelism: the full group's pages dealt page-cyclically over this
    // many shards (either policy).
    std::int32_t kv_shard_count_{1};
    Role role_{Role::kP};
    SchedulerConfig::HostWritePolicy write_policy_{SchedulerConfig::HostWritePolicy::kWriteBack};
    // Unset keeps the scheduler's default retention of non-leaf checkpoints.
    std::optional<std::int64_t> checkpoint_retention_requests_;
};

// The cases that hold under any shard count, with the full group's pages dealt
// over 1, 2 and 4 KV-parallel shards.
class StateCheckpointPrefillHostShardSuite : public StateCheckpointPrefillHostSuite,
                                             public scheduler_test::Parameter<std::int32_t> {
protected:
    StateCheckpointPrefillHostShardSuite() { kv_shard_count_ = GetParam(); }
};

// The fused role under Host write-back: the geometry of
// StateCheckpointPrefillHostSuite (4-token pages, the full group packed four
// blocks to a parent, three State groups) on an engine that decodes its own
// prompts and retracts into the snapshot pool SetTestSnapshotPool sizes to
// the Device. A session completes by its own forwards: its prefill, its first
// decode, its finish.
class StateCheckpointFusedHostSuite : public StateCheckpointPrefillHostSuite {
protected:
    StateCheckpointFusedHostSuite() { role_ = Role::kFused; }
};

// f1's first chunk needs the room of s1's checkpoints: s1's one segment --
// everything it published, the checkpoints first -- leaves the Device and is
// copied to the Host in the plan that evicts it, stream-ordered, its blocks
// already granted to f1. Its Host entries appear at the ACK.
const auto kStateCheckpointPrefillHostShardSuiteCases =
    scheduler_test::NumberedCases<StateCheckpointPrefillHostShardSuite::ParamType>(std::array{1, 2, 4});

PARAMETERIZED_TEST_CASE(StateCheckpointPrefillHostShardSuite, EvictionWritesBackInTheSamePlan, "KvShards") {
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    CompleteSession("s1", MakeTokens(22));
    {
        INFO("nothing streams at publication");
        CHECK(scheduler_->HostPoolCachedBlocks() == 0);
    }

    // Two 4-token prompts fit the 8-token chunk budget and together need 6
    // State parents (> 3 empty), evicting s1 in the same plan.
    Submit(RequestWithTokens("f1", MakeTokens(4, 1000)));
    SendBootstrapped("f1");
    Submit(RequestWithTokens("f2", MakeTokens(4, 2000)));
    SendBootstrapped("f2");
    const ExecutionPlan plan = PlanOnce();
    const std::vector<CacheOperation> stores = ExtractCacheOpsOfKind<WriteBackBatch>(plan);
    REQUIRE(stores.size() == 1u);
    const WriteBackBatch& store = std::get<WriteBackBatch>(stores.front());
    REQUIRE(store.op_ids.size() == 1u);
    CHECK(store.source_pinned == std::vector<bool>{false});
    std::map<std::uint32_t, std::int32_t> rows_by_group;
    for (const std::uint32_t group : store.group_ids[0]) {
        ++rows_by_group[group];
    }
    CHECK(rows_by_group == (std::map<std::uint32_t, std::int32_t>{{0, 6}, {1, 1}, {2, 1}, {3, 1}}));
    const std::array<std::string, 4> group_names{"full", "state0", "state1", "state2"};
    std::int32_t reused = 0;
    for (std::size_t row = 0; row < store.src_pages[0].size(); ++row) {
        reused += static_cast<std::int32_t>(
            std::ranges::count(plan.pages_to_zero.at(group_names[store.group_ids[0][row]]), store.src_pages[0][row]));
    }
    {
        INFO("the parents s1's checkpoints left hold fresh blocks in the same plan");
        CHECK(reused >= 2);
    }
    const HostCacheStats stats = scheduler_->GetHostCacheStats();
    CHECK(stats.publication_stores.ops + stats.finish_stores.ops == 0u);
    CHECK(stats.eviction_stores.ops == 1u);
    {
        INFO("published at the ACK, not before");
        CHECK(scheduler_->HostPoolCachedBlocks() == 0);
    }
    AckWriteBacks(plan);
    CHECK(scheduler_->HostPoolCachedBlocks() == 9);
}

// After the write-back lands, the session resumes from the Host alone: its
// pages, its tail and its three checkpoints load back.
PARAMETERIZED_TEST_CASE(StateCheckpointPrefillHostShardSuite, AWrittenBackSessionResumesFromHost, "KvShards") {
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    std::vector<std::int32_t> tokens = MakeTokens(22);
    CompleteSession("s1", tokens);
    Submit(RequestWithTokens("f1", MakeTokens(4, 1000)));
    SendBootstrapped("f1");
    Submit(RequestWithTokens("f2", MakeTokens(4, 2000)));
    SendBootstrapped("f2");
    AckWriteBacks(PlanOnce());
    REQUIRE(scheduler_->HostPoolCachedBlocks() == 9);
    AbortAndRetire("f1");
    AbortAndRetire("f2");
    AckWriteBacks(PlanOnce());

    tokens.push_back(77);
    const Resume resumed = Probe("s1-next", tokens);
    CHECK(resumed.prefix_tokens == 22);
    {
        INFO("five pages, the tail block and one checkpoint per State group");
        CHECK(resumed.load_rows == 9);
    }
}

// A and B share an 8-token prompt S; B, published after A, keeps S's pages
// young (B's first chunk is cut at the junction 8, so S's last page also
// holds B's checkpoint). A's segment climbs no further than S, which B's
// checkpoint boundaries still read: only A's own pages, tail and checkpoints go
// to the Host, and A's next turn claims S and the checkpoint at 8 on the Device
// and loads the rest.
PARAMETERIZED_TEST_CASE(StateCheckpointPrefillHostShardSuite, ASharedPromptStaysOnDeviceWhileItsSessionGoesToHost,
                        "KvShards") {
    device_pages_ = 14;
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    std::vector<std::int32_t> a = MakeTokens(22);
    std::vector<std::int32_t> b = MakeTokens(22, 500);
    std::copy_n(a.begin(), 8, b.begin());
    CompleteSession("a", a);
    CompleteSession("b", b);
    const std::vector<std::string> a_pages = scheduler_->PrefixHashesForTokens(a);
    const std::vector<std::string> b_pages = scheduler_->PrefixHashesForTokens(b);

    Submit(RequestWithTokens("f1", MakeTokens(22, 1000)));
    SendBootstrapped("f1");
    const ExecutionPlan plan = PlanOnce();
    const std::vector<CacheOperation> stores = ExtractCacheOpsOfKind<WriteBackBatch>(plan);
    REQUIRE(stores.size() == 1u);
    const WriteBackBatch& store = std::get<WriteBackBatch>(stores.front());
    REQUIRE(store.op_ids.size() == 1u);
    {
        INFO("three pages, the tail block and three checkpoints");
        CHECK(store.src_pages[0].size() == 7u);
    }
    for (const std::string& hash : store.content_hashes[0]) {
        CHECK(hash != a_pages[0]);
        CHECK(hash != a_pages[1]);
        for (const std::string& b_page : b_pages) {
            CHECK(hash != b_page);
        }
    }
    AckWriteBacks(plan);
    AbortAndRetire("f1");
    AckWriteBacks(PlanOnce());

    a.push_back(77);
    const Resume resumed = Probe("a-next", a);
    CHECK(resumed.prefix_tokens == 22);
    {
        INFO("S is claimed on the Device; the rest loads");
        CHECK(resumed.load_rows == 7);
    }
}

// A Device-only clear drops what only the Device held: the session never
// reaches the Host, and nothing resumes it.
PARAMETERIZED_TEST_CASE(StateCheckpointPrefillHostShardSuite, ClearL1CacheDropsDeviceOnlyContent, "KvShards") {
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    std::vector<std::int32_t> tokens = MakeTokens(22);
    CompleteSession("s1", tokens);
    REQUIRE(scheduler_->ClearL1Cache());
    CHECK(ExtractCacheOpsOfKind<WriteBackBatch>(PlanOnce()).empty());
    CHECK(scheduler_->HostPoolCachedBlocks() == 0);
    tokens.push_back(77);
    CHECK(Probe("s1-next", tokens).prefix_tokens == 0);
}

// While the write-back is out, the tail's hint stays, so the ACK publishes a
// tail the probe can still enumerate.
PARAMETERIZED_TEST_CASE(StateCheckpointPrefillHostShardSuite, TailHintSurvivesTheWriteBackWindow, "KvShards") {
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    std::vector<std::int32_t> tokens = MakeTokens(22);
    CompleteSession("s1", tokens);
    REQUIRE(scheduler_->TailEntries() == 1u);
    Submit(RequestWithTokens("f1", MakeTokens(4, 1000)));
    SendBootstrapped("f1");
    Submit(RequestWithTokens("f2", MakeTokens(4, 2000)));
    SendBootstrapped("f2");
    const ExecutionPlan plan = PlanOnce();
    REQUIRE(ExtractCacheOpsOfKind<WriteBackBatch>(plan).size() == 1u);
    {
        INFO("no tier holds the tail now, but a store is bringing it");
        CHECK(scheduler_->TailEntries() == 1u);
    }
    AckWriteBacks(plan);
    CHECK(scheduler_->TailEntries() == 1u);
    AbortAndRetire("f1");
    AbortAndRetire("f2");
    AckWriteBacks(PlanOnce());
    tokens.push_back(77);
    CHECK(Probe("s1-next", tokens).prefix_tokens == 22);
}

// Each plan drains what its own admissions evicted: f1's first chunk evicts
// s1, f2's s2, and no batch after the first carries any of s1's keys.
PARAMETERIZED_TEST_CASE(StateCheckpointPrefillHostShardSuite, NoEvictionRecordCrossesAPlan, "KvShards") {
    device_pages_ = 13;
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    CompleteSession("s1", MakeTokens(22));
    CompleteSession("s2", MakeTokens(22, 500));
    const std::vector<std::string> s1_pages = scheduler_->PrefixHashesForTokens(MakeTokens(22));
    const std::vector<std::string> s2_pages = scheduler_->PrefixHashesForTokens(MakeTokens(22, 500));
    // Per plan with a write-back: the rows of s1's pages and of s2's.
    std::vector<std::pair<std::int32_t, std::int32_t>> rows_by_plan;
    const auto plan_and_ack = [&] {
        ExecutionPlan plan = PlanOnce();
        for (const CacheOperation& operation : ExtractCacheOpsOfKind<WriteBackBatch>(plan)) {
            std::pair<std::int32_t, std::int32_t> rows{0, 0};
            for (const std::vector<std::string>& hashes : std::get<WriteBackBatch>(operation).content_hashes) {
                for (const std::string& hash : hashes) {
                    rows.first += static_cast<std::int32_t>(std::ranges::count(s1_pages, hash));
                    rows.second += static_cast<std::int32_t>(std::ranges::count(s2_pages, hash));
                }
            }
            rows_by_plan.push_back(rows);
        }
        AckWriteBacks(plan);
        return plan;
    };
    for (const auto& [id, start] : {std::pair{"f1", 1000}, std::pair{"f2", 2000}}) {
        Submit(RequestWithTokens(id, MakeTokens(22, start)));
        SendBootstrapped(id);
        for (std::int32_t chunk = 0; chunk < 3; ++chunk) {
            plan_and_ack();
            SendForwardDone(id, chunk == 2 ? std::vector<std::int32_t>{900} : std::vector<std::int32_t>{});
        }
        REQUIRE(plan_and_ack().remote_decode.has_value());
        SendPdSucceeded(id);
    }
    CHECK(rows_by_plan == (std::vector<std::pair<std::int32_t, std::int32_t>>{{5, 0}, {0, 5}}));
}

// h resumes at s1's checkpoint on the Device and prefills [22, 38) in two
// chunks. The second chunk's rotation releases that checkpoint, and with no
// other room in the pool the admission reclaims it -- with its tail's KV
// block, the request's own copy of which it keeps. Its published checkpoint
// remains reusable and is written back as the request releases it.
PARAMETERIZED_TEST_CASE(StateCheckpointPrefillHostShardSuite, RequestReclaimedCheckpointIsWrittenBack, "KvShards") {
    device_pages_ = 10;
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    config_.max_scheduled_tokens = 14;
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
    std::vector<std::int32_t> tokens = MakeTokens(22);
    CompleteSession("s1", tokens);
    for (std::int32_t i = 0; i < 22; ++i) {
        tokens.push_back(600 + i);
    }
    Submit(RequestWithTokens("h", tokens));
    SendBootstrapped("h");
    const std::vector<Chunk> chunks = RunPrefill("h", 44);
    REQUIRE(chunks.size() == 2u);
    CHECK(chunks[0].prefix_tokens == 22);
    const HostCacheStats stats = scheduler_->GetHostCacheStats();
    CHECK(stats.eviction_stores.ops == 1u);
    CHECK(scheduler_->HostPoolCachedBlocks() == 4);
    // The tail's KV block and its three checkpoints.
    CHECK(stats.device_evictions.request_reclaim.blocks == 4u);
    CHECK(stats.device_evictions.request_reclaim_for_write_back == 4u);
    CHECK(stats.device_evictions.admission.blocks == 0u);
}

// A single-chunk turn: h resumes at s1's checkpoint at 22 and computes
// [22, 27). Once the transfer completes, h's finish publishes the prompt end
// at 27, which supersedes that checkpoint. It stays cached while the Device
// has room, so the same prompt sent again -- a retry -- still resumes at 22,
// on the Device.
PARAMETERIZED_TEST_CASE(StateCheckpointPrefillHostShardSuite, AnIdenticalResendResumesAtTheSupersededInput,
                        "KvShards") {
    device_pages_ = 16;
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    std::vector<std::int32_t> tokens = MakeTokens(22);
    CompleteSession("s1", tokens);
    for (std::int32_t i = 0; i < 5; ++i) {
        tokens.push_back(600 + i);
    }
    CompleteSession("h", tokens);
    {
        INFO("s1's tail at 22 and h's at 27");
        CHECK(scheduler_->TailEntries() == 2u);
    }
    const Resume resent = Probe("resent", tokens);
    CHECK(resent.prefix_tokens == 22);
    CHECK(resent.load_rows == 0);
    const CacheEvictor::DeviceEvictionStats evictions = scheduler_->GetHostCacheStats().device_evictions;
    CHECK(evictions.admission.blocks + evictions.request_reclaim.blocks == 0u);
}

// o, then s1 and its next turn h, leave three of the Device's 16 parents
// empty; h's finish marks s1's checkpoint at 22 superseded. f1's first chunk
// needs three more: the checkpoint goes first, ahead of o, the least recently
// used session, and is enough. It leaves with its tail's KV block as h's
// reclaim, under either write policy; o and h still resume on the Device.
// Under write-back it is written back nowhere, so the same prompt as h no
// longer resumes at 22; under write-through its finish stored it on the Host,
// so that prompt loads it back from there.
PARAMETERIZED_TEST_CASE(StateCheckpointPrefillHostShardSuite, TheSupersededInputIsTheFirstVictim, "KvShards") {
    checkpoint_retention_requests_ = 0;  // plain LRU: this scenario ranks entries by use alone
    device_pages_ = 15;
    for (const auto policy :
         {SchedulerConfig::HostWritePolicy::kWriteBack, SchedulerConfig::HostWritePolicy::kWriteThrough}) {
        INFO(static_cast<int>(policy));
        const bool write_back = policy == SchedulerConfig::HostWritePolicy::kWriteBack;
        write_policy_ = policy;
        Reset(/*host_cache=*/true, /*decode_width=*/1);
        std::vector<std::int32_t> o = MakeTokens(22, 3000);
        CompleteSession("o", o);
        std::vector<std::int32_t> tokens = MakeTokens(22);
        CompleteSession("s1", tokens);
        for (std::int32_t i = 0; i < 5; ++i) {
            tokens.push_back(600 + i);
        }
        CompleteSession("h", tokens);
        // f1's admission, not h's finish, takes the marked checkpoint.
        {
            INFO("o's and s1's tails at 22 and h's at 27");
            CHECK(scheduler_->TailEntries() == 3u);
        }

        Submit(RequestWithTokens("f1", MakeTokens(22, 1000)));
        SendBootstrapped("f1");
        const ExecutionPlan plan = PlanOnce();
        REQUIRE(FindForwardBatch(plan) != nullptr);
        const HostCacheStats stats = scheduler_->GetHostCacheStats();
        // The checkpoint's tail: its KV block and three checkpoints.
        CHECK(stats.device_evictions.request_reclaim.blocks == 4u);
        CHECK(stats.device_evictions.admission.blocks == 0u);
        if (write_back) {
            CHECK(ExtractCacheOpsOfKind<WriteBackBatch>(plan).empty());
        }
        AckWriteBacks(plan);
        AbortAndRetire("f1");
        AckWriteBacks(PlanOnce());

        o.push_back(77);
        const Resume o_next = Probe("o-next", o);
        CHECK(o_next.prefix_tokens == 22);
        CHECK(o_next.load_rows == 0);
        std::vector<std::int32_t> next = tokens;
        next.push_back(77);
        const Resume h_next = Probe("h-next", next);
        CHECK(h_next.prefix_tokens == 27);
        CHECK(h_next.load_rows == 0);
        const Resume resent = Probe("resent", tokens);
        CHECK(resent.prefix_tokens == (write_back ? 0 : 22));
        {
            INFO("the tail block and one checkpoint per State group");
            CHECK(resent.load_rows == (write_back ? 0 : 4));
        }
    }
}

// The same sessions under write-through with the default checkpoint retention.
// h's checkpoint at 27 extends s1's at 22, which is then no leaf: when h's
// finish needs Host room, the Host drops s1's before o's older entries. f1
// still takes the Device's copy as h's reclaim, and o and h still resume on
// the Device, but the same prompt as h no longer resumes at 22.
PARAMETERIZED_TEST_CASE(StateCheckpointPrefillHostShardSuite, TheHostDropsACheckpointALaterTurnExtends, "KvShards") {
    device_pages_ = 15;
    write_policy_ = SchedulerConfig::HostWritePolicy::kWriteThrough;
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    std::vector<std::int32_t> o = MakeTokens(22, 3000);
    CompleteSession("o", o);
    std::vector<std::int32_t> tokens = MakeTokens(22);
    CompleteSession("s1", tokens);
    for (std::int32_t i = 0; i < 5; ++i) {
        tokens.push_back(600 + i);
    }
    CompleteSession("h", tokens);

    Submit(RequestWithTokens("f1", MakeTokens(22, 1000)));
    SendBootstrapped("f1");
    const ExecutionPlan plan = PlanOnce();
    REQUIRE(FindForwardBatch(plan) != nullptr);
    const HostCacheStats stats = scheduler_->GetHostCacheStats();
    CHECK(stats.device_evictions.request_reclaim.blocks == 4u);
    CHECK(stats.device_evictions.admission.blocks == 0u);
    AckWriteBacks(plan);
    AbortAndRetire("f1");
    AckWriteBacks(PlanOnce());

    o.push_back(77);
    const Resume o_next = Probe("o-next", o);
    CHECK(o_next.prefix_tokens == 22);
    CHECK(o_next.load_rows == 0);
    std::vector<std::int32_t> next = tokens;
    next.push_back(77);
    const Resume h_next = Probe("h-next", next);
    CHECK(h_next.prefix_tokens == 27);
    CHECK(h_next.load_rows == 0);
    const Resume resent = Probe("resent", tokens);
    CHECK(resent.prefix_tokens == 0);
    CHECK(resent.load_rows == 0);
}

// The tie the mark breaks: h acquires s1's checkpoint at 22 and publishes its
// end state at 27 under one access epoch, so with s1 and h alone on the
// Device the two tails' checkpoints rank level and block location decides,
// here for the one at 27. f1's first chunk needs the room of one tail's
// checkpoints. Under write-through -- with a Host tier or without one, the
// full group sharded (KV parallelism) or not -- h's finish marked the
// checkpoint at 22: it leaves, as h's reclaim, and h's next turn resumes at
// 27 on the Device. (Unmarked, the end state at 27 leaves: that turn loads
// it back from the Host, or without one resumes at 22.) The finish's own
// store lands first: it pins the end state until then.
TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointPrefillHostSuite>,
                 "StateCheckpointPrefillHostSuite.TheEndStateOutlivesTheInputItSupersedesUnderWriteThrough") {
    device_pages_ = 12;
    write_policy_ = SchedulerConfig::HostWritePolicy::kWriteThrough;
    for (const auto& [host_cache, shards] :
         {std::pair{true, 1}, std::pair{false, 1}, std::pair{true, 2}, std::pair{false, 2}}) {
        INFO("host " << host_cache << ", KV shards " << shards);
        kv_shard_count_ = shards;
        Reset(host_cache, /*decode_width=*/1);
        std::vector<std::int32_t> tokens = MakeTokens(22);
        CompleteSession("s1", tokens);
        for (std::int32_t i = 0; i < 5; ++i) {
            tokens.push_back(600 + i);
        }
        CompleteSession("h", tokens);
        AckWriteBacks(PlanOnce());

        Submit(RequestWithTokens("f1", MakeTokens(22, 1000)));
        SendBootstrapped("f1");
        const ExecutionPlan plan = PlanOnce();
        REQUIRE(FindForwardBatch(plan) != nullptr);
        const CacheEvictor::DeviceEvictionStats evictions = scheduler_->GetHostCacheStats().device_evictions;
        // The input's tail: its KV block and three checkpoints.
        CHECK(evictions.request_reclaim.blocks == 4u);
        CHECK(evictions.admission.blocks == 0u);
        AckWriteBacks(plan);
        AbortAndRetire("f1");
        AckWriteBacks(PlanOnce());

        tokens.push_back(77);
        const Resume next = Probe("h-next", tokens);
        CHECK(next.prefix_tokens == 27);
        CHECK(next.load_rows == 0);
    }
}

// On the fused role a turn publishes two tails: its prompt end at its first
// decode and its end state at its finish. s1 ends at 23 (its 22 tokens and a
// decode); h, its next turn, resumes at one of s1's tails -- at s1's end state
// when the client sends the reply back as it was generated, at its prompt end
// when it renders the reply anew -- and publishes its prompt end at 28 and its
// end state at 29, both at the epoch its admission dated that input with.
// Under either write policy, with a Host tier or (write-through) without one,
// h's finish marks the input. f1's first chunk needs the room of two tails'
// checkpoints: the input leaves first, as h's reclaim, then s1's other tail,
// the least recently used; h's next turn resumes at 29 and a prompt that
// leaves h's turn at its prompt end resumes at 28, both on the Device.
// (Unmarked, the input ranks level with h's two tails: after s1's other tail,
// both of h's leave here, and the next turn loads its end state back from the
// Host, or without one resumes at 23.) h's own two tails still rank level with
// each other: which one the next turn resumes at depends on whether the client
// sends the reply back as it was generated. Under write-back the input is
// dropped and s1's other tail, which no turn continued, is written back like
// any cache: a prompt that leaves s1 there loads it back from the Host. Plain
// LRU and the default checkpoint retention agree: h's two tails are one
// request's checkpoints, so neither ages the other.
TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointFusedHostSuite>,
                 "StateCheckpointFusedHostSuite.TheFusedRoleMarksTheInputAheadOfBothTailsOfTheTurn") {
    device_pages_ = 17;
    for (const std::optional<std::int64_t> retention :
         {std::optional<std::int64_t>{0}, std::optional<std::int64_t>{}}) {
        checkpoint_retention_requests_ = retention;
        for (const auto& [policy, host_cache] : {std::pair{SchedulerConfig::HostWritePolicy::kWriteThrough, true},
                                                 std::pair{SchedulerConfig::HostWritePolicy::kWriteThrough, false},
                                                 std::pair{SchedulerConfig::HostWritePolicy::kWriteBack, true}}) {
            for (const bool as_generated : {true, false}) {
                INFO("retention " << retention.value_or(-1) << ", policy " << static_cast<int>(policy) << ", host "
                                  << host_cache << ", reply as generated " << as_generated);
                write_policy_ = policy;
                Reset(host_cache, /*decode_width=*/1);
                const std::vector<std::int32_t> s1 = MakeTokens(22);
                std::vector<std::int32_t> h = s1;
                h.push_back(as_generated ? 900 : 500);
                for (std::int32_t i = 0; i < 5; ++i) {
                    h.push_back(600 + i);
                }
                // The prefill samples 900, the first decode 901; the finish leaves
                // the request quiescent, so it publishes the state after 900.
                for (const auto& [id, tokens] : {std::pair{"s1", s1}, std::pair{"h", h}}) {
                    Submit(RequestWithTokens(id, tokens));
                    const std::vector<Chunk> chunks = RunPrefill(id, static_cast<std::int32_t>(tokens.size()));
                    {
                        INFO(id);
                        REQUIRE_FALSE(chunks.empty());
                    }
                    {
                        INFO(id);
                        CHECK(chunks[0].prefix_tokens == (std::string{id} == "h" ? (as_generated ? 23 : 22) : 0));
                    }
                    AckWriteBacks(PlanOnce());
                    SendForwardDone(id, {901});
                    SendFinish(id);
                    AckWriteBacks(PlanOnce());
                }

                Submit(RequestWithTokens("f1", MakeTokens(22, 1000)));
                const ExecutionPlan plan = PlanOnce();
                REQUIRE(FindForwardBatch(plan) != nullptr);
                // Each tail leaves with its KV block and three checkpoints: the
                // input as h's reclaim, s1's other tail as an admission victim.
                const HostCacheStats stats = scheduler_->GetHostCacheStats();
                CHECK(stats.device_evictions.request_reclaim.blocks == 4u);
                CHECK(stats.device_evictions.admission.blocks == 4u);
                std::uint64_t written_back = 0;
                for (const std::uint64_t blocks : stats.eviction_stores.blocks) {
                    written_back += blocks;
                }
                CHECK(written_back == (policy == SchedulerConfig::HostWritePolicy::kWriteBack ? 4u : 0u));
                AckWriteBacks(plan);
                AbortAndRetire("f1");
                AckWriteBacks(PlanOnce());

                std::vector<std::int32_t> next = h;
                next.push_back(900);
                next.push_back(77);
                const Resume resumed = Probe("h-next", next);
                CHECK(resumed.prefix_tokens == 29);
                CHECK(resumed.load_rows == 0);
                std::vector<std::int32_t> branch = h;
                branch.push_back(555);
                const Resume branched = Probe("branch", branch);
                CHECK(branched.prefix_tokens == 28);
                CHECK(branched.load_rows == 0);
                if (policy == SchedulerConfig::HostWritePolicy::kWriteBack) {
                    std::vector<std::int32_t> other = s1;
                    other.push_back(as_generated ? 555 : 900);
                    other.push_back(77);
                    const Resume left = Probe("other", other);
                    CHECK(left.prefix_tokens == (as_generated ? 22 : 23));
                    {
                        INFO("the tail block and three checkpoints");
                        CHECK(left.load_rows == 4);
                    }
                }
            }
        }
    }
}

// With the in-forward checkpoint a fused finish past the prompt end publishes
// no end state, yet it still marks the input: the prompt end its first decode
// published supersedes it. Under a 32-token budget neither prompt has a
// pre-tail checkpoint to cover its prompt end. s1 publishes its prompt end at
// 22 but not its end state at 23, so h, its next turn, resumes at 22 even
// with the reply sent back as it was generated; h publishes its prompt end at
// 28 at its first decode and nothing at its finish at 29, which completes no
// page. f1's first chunk needs the room of one tail's checkpoints: the input
// leaves, as h's reclaim, and h's next turn, the reply sent back as it was
// generated, resumes at 28 on the Device. (Unmarked, the input ranks level
// with h's prompt end, and both leave as admission victims: that turn starts
// over.)
TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointFusedHostSuite>,
                 "StateCheckpointFusedHostSuite.AFinishThatPublishesNoEndStateStillMarksTheInput") {
    device_pages_ = 14;
    write_policy_ = SchedulerConfig::HostWritePolicy::kWriteThrough;
    in_forward_ = true;
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    config_.max_scheduled_tokens = 32;
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
    const std::vector<std::int32_t> s1 = MakeTokens(22);
    std::vector<std::int32_t> h = s1;
    h.push_back(900);
    for (std::int32_t i = 0; i < 5; ++i) {
        h.push_back(600 + i);
    }
    // The prefill samples 900, the first decode 901; the finish leaves the
    // request quiescent, at the frontier after 900.
    for (const auto& [id, tokens] : {std::pair{"s1", s1}, std::pair{"h", h}}) {
        Submit(RequestWithTokens(id, tokens));
        const std::vector<Chunk> chunks = RunPrefill(id, static_cast<std::int32_t>(tokens.size()));
        {
            INFO(id);
            REQUIRE_FALSE(chunks.empty());
        }
        {
            INFO(id);
            CHECK(chunks[0].prefix_tokens == (std::string{id} == "h" ? 22 : 0));
        }
        AckWriteBacks(PlanOnce());
        SendForwardDone(id, {901});
        SendFinish(id);
        AckWriteBacks(PlanOnce());
    }
    {
        INFO("s1's prompt end only");
        CHECK(scheduler_->TailEntries() == 1u);
    }

    Submit(RequestWithTokens("f1", MakeTokens(22, 1000)));
    const ExecutionPlan plan = PlanOnce();
    REQUIRE(FindForwardBatch(plan) != nullptr);
    const CacheEvictor::DeviceEvictionStats evictions = scheduler_->GetHostCacheStats().device_evictions;
    {
        INFO("the input: its KV block and three checkpoints");
        CHECK(evictions.request_reclaim.blocks == 4u);
    }
    CHECK(evictions.admission.blocks == 0u);
    AckWriteBacks(plan);
    AbortAndRetire("f1");
    AckWriteBacks(PlanOnce());

    std::vector<std::int32_t> next = h;
    next.push_back(900);
    next.push_back(77);
    const Resume resumed = Probe("h-next", next);
    CHECK(resumed.prefix_tokens == 28);
    CHECK(resumed.load_rows == 0);
}

// Only an admission's eviction counts a superseded input as the reclaim of
// the request that superseded it: a clear counts it as flushed, as every
// other entry -- s1's five pages and the tail block at 22, h's page at 20
// and the tail block at 27, and the two tails' checkpoints.
PARAMETERIZED_TEST_CASE(StateCheckpointPrefillHostShardSuite, AClearFlushesTheSupersededInputLikeAnyEntry, "KvShards") {
    device_pages_ = 16;
    for (const auto policy :
         {SchedulerConfig::HostWritePolicy::kWriteBack, SchedulerConfig::HostWritePolicy::kWriteThrough}) {
        INFO(static_cast<int>(policy));
        write_policy_ = policy;
        Reset(/*host_cache=*/true, /*decode_width=*/1);
        std::vector<std::int32_t> tokens = MakeTokens(22);
        CompleteSession("s1", tokens);
        for (std::int32_t i = 0; i < 5; ++i) {
            tokens.push_back(600 + i);
        }
        CompleteSession("h", tokens);
        AckWriteBacks(PlanOnce());
        REQUIRE(scheduler_->ClearL1Cache());
        const CacheEvictor::DeviceEvictionStats evictions = scheduler_->GetHostCacheStats().device_evictions;
        {
            INFO("eight KV blocks and two tails' three checkpoints");
            CHECK(evictions.flush.blocks == 14u);
        }
        CHECK(evictions.request_reclaim.blocks == 0u);
    }
}

// As in TheSupersededInputIsTheFirstVictim, but with one Device parent fewer:
// the marked checkpoint is still chosen first, yet its room is not enough, and
// o, chosen next, makes the room alone. The plan keeps only the victims it
// needs, so the checkpoint stays: o is written back whole, nothing is
// dropped, and the same prompt as h still resumes at 22 on the Device.
PARAMETERIZED_TEST_CASE(StateCheckpointPrefillHostShardSuite, TheSupersededInputStaysWhenTheNextVictimMakesTheRoomAlone,
                        "KvShards") {
    device_pages_ = 15;
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    config_.max_scheduled_tokens = 28;
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
    std::vector<std::int32_t> o = MakeTokens(22, 3000);
    CompleteSession("o", o);
    std::vector<std::int32_t> tokens = MakeTokens(22);
    CompleteSession("s1", tokens);
    for (std::int32_t i = 0; i < 5; ++i) {
        tokens.push_back(600 + i);
    }
    CompleteSession("h", tokens);

    Submit(RequestWithTokens("f1", MakeTokens(28, 1000)));
    SendBootstrapped("f1");
    const ExecutionPlan plan = PlanOnce();
    REQUIRE(FindForwardBatch(plan) != nullptr);
    const std::vector<CacheOperation> stores = ExtractCacheOpsOfKind<WriteBackBatch>(plan);
    REQUIRE(stores.size() == 1u);
    std::map<std::uint32_t, std::int32_t> rows_by_group;
    for (const std::uint32_t group : std::get<WriteBackBatch>(stores.front()).group_ids[0]) {
        ++rows_by_group[group];
    }
    CHECK(rows_by_group == (std::map<std::uint32_t, std::int32_t>{{0, 6}, {1, 1}, {2, 1}, {3, 1}}));
    // The admission's evictions: o's five pages and tail block, and its three
    // checkpoints.
    const CacheEvictor::DeviceEvictionStats evictions = scheduler_->GetHostCacheStats().device_evictions;
    CHECK(evictions.admission.blocks == 9u);
    CHECK(evictions.request_reclaim.blocks == 0u);
    AckWriteBacks(plan);
    AbortAndRetire("f1");
    AckWriteBacks(PlanOnce());

    const Resume resent = Probe("resent", tokens);
    CHECK(resent.prefix_tokens == 22);
    CHECK(resent.load_rows == 0);
    o.push_back(77);
    const Resume o_next = Probe("o-next", o);
    CHECK(o_next.prefix_tokens == 22);
    {
        INFO("five pages, the tail block and one checkpoint per State group");
        CHECK(o_next.load_rows == 9);
    }
}

// A single-chunk turn on a full Device: h resumes at s1's checkpoint at 22,
// computes [22, 27) and marks that checkpoint superseded at its finish. f1's
// first chunk needs more room than the checkpoint holds: the checkpoint
// leaves first, with its tail's KV block, as h's reclaim, and h's own
// segment -- its page at 20 and its tail at 27 with the checkpoints -- is
// written back without it. The climb from 27 stops below s1's five pages,
// which the checkpoint at 22 still hangs under while the plan is chosen, so
// they stay on the Device: h's next turn resumes on them and loads the rest.
TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointPrefillHostSuite>,
                 "StateCheckpointPrefillHostSuite.TheSupersededInputOfASingleChunkTurnIsDroppedWhenEvicted") {
    // h's 27 tokens: the startup bound charges a tail handover and the
    // copy-in blocks beside it.
    device_pages_ = 10;
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    config_.max_scheduled_tokens = 32;
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
    std::vector<std::int32_t> tokens = MakeTokens(22);
    CompleteSession("s1", tokens);
    for (std::int32_t i = 0; i < 5; ++i) {
        tokens.push_back(600 + i);
    }
    CompleteSession("h", tokens);
    CHECK(scheduler_->GetHostCacheStats().device_evictions.request_reclaim.blocks == 0u);
    CHECK(scheduler_->TailEntries() == 2u);

    Submit(RequestWithTokens("f1", MakeTokens(32, 1000)));
    SendBootstrapped("f1");
    const ExecutionPlan plan = PlanOnce();
    const std::vector<CacheOperation> stores = ExtractCacheOpsOfKind<WriteBackBatch>(plan);
    REQUIRE(stores.size() == 1u);
    const WriteBackBatch& store = std::get<WriteBackBatch>(stores.front());
    std::map<std::uint32_t, std::int32_t> rows_by_group;
    for (const std::uint32_t group : store.group_ids[0]) {
        ++rows_by_group[group];
    }
    CHECK(rows_by_group == (std::map<std::uint32_t, std::int32_t>{{0, 2}, {1, 1}, {2, 1}, {3, 1}}));
    {
        INFO("the checkpoint's tail: its KV block and three checkpoints");
        CHECK(scheduler_->GetHostCacheStats().device_evictions.request_reclaim.blocks == 4u);
    }
    AckWriteBacks(plan);
    {
        INFO("only h's tail at 27");
        CHECK(scheduler_->TailEntries() == 1u);
    }
    AbortAndRetire("f1");
    AckWriteBacks(PlanOnce());

    tokens.push_back(77);
    const Resume next = Probe("h-next", tokens);
    CHECK(next.prefix_tokens == 27);
    {
        INFO("h's page at 20, its tail block and one checkpoint per State group");
        CHECK(next.load_rows == 5);
    }
}

// A two-chunk turn: h resumes at s1's checkpoint at 22 and prefills
// [22, 38). The second chunk's rotation releases that checkpoint, and no
// admission needs its room, so it stays cached; h's finish, publishing the
// prompt end at 38, marks it superseded. f1's first chunk needs room: the
// checkpoint goes first, with its tail's KV block, and is enough. Nothing is
// written back, and a prompt that leaves h's turn after s1's 22 tokens finds
// no checkpoint to resume at any more.
PARAMETERIZED_TEST_CASE(StateCheckpointPrefillHostShardSuite, TheSupersededInputOfATwoChunkTurnIsMarkedAtItsFinish,
                        "KvShards") {
    device_pages_ = 11;
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    const std::vector<std::int32_t> s1 = MakeTokens(22);
    CompleteSession("s1", s1);
    std::vector<std::int32_t> tokens = s1;
    for (std::int32_t i = 0; i < 16; ++i) {
        tokens.push_back(600 + i);
    }
    Submit(RequestWithTokens("h", tokens));
    SendBootstrapped("h");
    const std::vector<Chunk> chunks = RunPrefill("h", 38);
    REQUIRE(chunks.size() == 2u);
    CHECK(chunks[0].prefix_tokens == 22);
    const ExecutionPlan handoff = PlanOnce();
    REQUIRE(handoff.remote_decode.has_value());
    AckWriteBacks(handoff);
    SendPdSucceeded("h");
    {
        INFO("nothing needed its room");
        CHECK(scheduler_->GetHostCacheStats().device_evictions.request_reclaim.blocks == 0u);
    }
    {
        INFO("s1's tail at 22 and h's at 38");
        CHECK(scheduler_->TailEntries() == 2u);
    }

    Submit(RequestWithTokens("f1", MakeTokens(22, 1000)));
    SendBootstrapped("f1");
    const ExecutionPlan plan = PlanOnce();
    REQUIRE(FindForwardBatch(plan) != nullptr);
    CHECK(ExtractCacheOpsOfKind<WriteBackBatch>(plan).empty());
    {
        INFO("the checkpoint's tail: its KV block and three checkpoints");
        CHECK(scheduler_->GetHostCacheStats().device_evictions.request_reclaim.blocks == 4u);
    }
    {
        INFO("only h's tail at 38");
        CHECK(scheduler_->TailEntries() == 1u);
    }
    AckWriteBacks(plan);
    AbortAndRetire("f1");
    AckWriteBacks(PlanOnce());
    std::vector<std::int32_t> other = s1;
    other.push_back(77);
    CHECK(Probe("other", other).prefix_tokens == 0);
}

// As in TheSupersededInputIsTheFirstVictim, h's finish marks s1's
// checkpoint at 22. The same prompt as h sent again resumes there, which
// unmarks it: it is an ordinary cache entry again, dated by that admission.
// Aborted, the resend marks nothing, so f1's room comes from o, now the least
// recently used session, written back whole -- its five pages, its tail and
// its checkpoints -- and the checkpoint at 22 stays. Finished, the resend
// supersedes it once more, and f1 drops it and evicts nothing else. (The
// finished resend's first chunk is cut at the junction 24, where h's page at
// 20 ends, and the checkpoint it publishes there -- whose room evicts o --
// is no tail and stays.)
TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointPrefillHostSuite>,
                 "StateCheckpointPrefillHostSuite.AHitUnmarksTheSupersededInputUntilTheHitterFinishes") {
    checkpoint_retention_requests_ = 0;  // plain LRU: this scenario ranks entries by use alone
    device_pages_ = 17;
    for (const bool resend_finishes : {false, true}) {
        INFO(resend_finishes);
        Reset(/*host_cache=*/true, /*decode_width=*/1);
        CompleteSession("o", MakeTokens(22, 3000));
        std::vector<std::int32_t> tokens = MakeTokens(22);
        CompleteSession("s1", tokens);
        for (std::int32_t i = 0; i < 5; ++i) {
            tokens.push_back(600 + i);
        }
        CompleteSession("h", tokens);
        if (resend_finishes) {
            Submit(RequestWithTokens("resent", tokens));
            SendBootstrapped("resent");
            const std::vector<Chunk> chunks = RunPrefill("resent", 27);
            REQUIRE(chunks.size() == 2u);
            CHECK(chunks[0].prefix_tokens == 22);
            CHECK(chunks[1].prefix_tokens == 24);
            const ExecutionPlan handoff = PlanOnce();
            REQUIRE(handoff.remote_decode.has_value());
            AckWriteBacks(handoff);
            SendPdSucceeded("resent");
        } else {
            CHECK(Probe("resent", tokens).prefix_tokens == 22);
        }
        const HostCacheStats before = scheduler_->GetHostCacheStats();

        Submit(RequestWithTokens("f1", MakeTokens(4, 1000)));
        SendBootstrapped("f1");
        Submit(RequestWithTokens("f2", MakeTokens(4, 2000)));
        SendBootstrapped("f2");
        const ExecutionPlan plan = PlanOnce();
        REQUIRE(FindForwardBatch(plan) != nullptr);
        const std::vector<CacheOperation> stores = ExtractCacheOpsOfKind<WriteBackBatch>(plan);
        const HostCacheStats stats = scheduler_->GetHostCacheStats();
        if (resend_finishes) {
            CHECK(stores.empty());
            const CacheEvictor::DeviceEvictionStats& now = stats.device_evictions;
            const CacheEvictor::DeviceEvictionStats& then = before.device_evictions;
            CHECK(now.admission.blocks == then.admission.blocks);
            // The checkpoint's tail, its KV block and three checkpoints, and
            // nothing before.
            CHECK(then.request_reclaim.blocks == 0u);
            CHECK(now.request_reclaim.blocks - then.request_reclaim.blocks == 4u);
        } else {
            REQUIRE(stores.size() == 1u);
            std::map<std::uint32_t, std::int32_t> rows_by_group;
            for (const std::uint32_t group : std::get<WriteBackBatch>(stores.front()).group_ids[0]) {
                ++rows_by_group[group];
            }
            CHECK(rows_by_group == (std::map<std::uint32_t, std::int32_t>{{0, 6}, {1, 1}, {2, 1}, {3, 1}}));
            CHECK(stats.device_evictions.request_reclaim.blocks == 0u);
        }
        AckWriteBacks(plan);
        AbortAndRetire("f1");
        AbortAndRetire("f2");
        AckWriteBacks(PlanOnce());
        const Resume again = Probe("again", tokens);
        CHECK(again.prefix_tokens == (resend_finishes ? 24 : 22));
        CHECK(again.load_rows == 0);
    }
}

// The transfer of a turn that resumed at a tail checkpoint fails: the
// request publishes no prompt end and marks nothing, so the checkpoint it
// resumed from stays an ordinary cache entry. When f1 needs the room, s1's
// whole chain, the checkpoint included, is written back, and the turn tried
// again resumes there from the Host.
TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointPrefillHostSuite>,
                 "StateCheckpointPrefillHostSuite.AFailedTransferMarksNothing") {
    // h's 27 tokens: the startup bound charges a tail handover and the
    // copy-in blocks beside it.
    device_pages_ = 10;
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    config_.max_scheduled_tokens = 24;
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
    std::vector<std::int32_t> tokens = MakeTokens(22);
    CompleteSession("s1", tokens);
    for (std::int32_t i = 0; i < 5; ++i) {
        tokens.push_back(600 + i);
    }
    Submit(RequestWithTokens("h", tokens));
    SendBootstrapped("h");
    RunPrefill("h", 27);
    const ExecutionPlan handoff = PlanOnce();
    REQUIRE(handoff.remote_decode.has_value());
    AckWriteBacks(handoff);
    ExecutionEvent failed;
    failed.With(pd::FailedEvent{"h"});
    failed.With(pd::TransferStoppedEvent{"h"});
    scheduler_->Advance(std::move(failed));

    Submit(RequestWithTokens("f1", MakeTokens(24, 1000)));
    SendBootstrapped("f1");
    const ExecutionPlan plan = PlanOnce();
    const std::vector<CacheOperation> stores = ExtractCacheOpsOfKind<WriteBackBatch>(plan);
    REQUIRE(stores.size() == 1u);
    std::map<std::uint32_t, std::int32_t> rows_by_group;
    for (const std::uint32_t group : std::get<WriteBackBatch>(stores.front()).group_ids[0]) {
        ++rows_by_group[group];
    }
    CHECK(rows_by_group == (std::map<std::uint32_t, std::int32_t>{{0, 6}, {1, 1}, {2, 1}, {3, 1}}));
    CHECK(scheduler_->GetHostCacheStats().device_evictions.request_reclaim.blocks == 0u);
    AckWriteBacks(plan);
    AbortAndRetire("f1");
    AckWriteBacks(PlanOnce());
    const Resume again = Probe("h-again", tokens);
    CHECK(again.prefix_tokens == 22);
    {
        INFO("five pages, the tail block and one checkpoint per State group");
        CHECK(again.load_rows == 9);
    }
}

// h and g, two next turns of s1, both resume at its checkpoint at 22, g
// after h. h's finish comes after g's hit, so it leaves the checkpoint
// unmarked: it is g's input until g finishes. g's transfer fails and marks
// nothing either. f1's first chunk needs room: the oldest entries are h's,
// dated by h's admission before g's hit, and its page at 24 with its tail
// and checkpoints at 27 are written back; the checkpoint at 22 stays on the
// Device for g tried again. Had g finished, its finish would have marked the
// checkpoint, and f1 would have dropped it instead, so the same prompt as g
// sent again would start over. Under write-through, with a Host tier or
// without one, the same holds: f1 evicts h's tail and its checkpoints at 27
// while g's input is unmarked, and the checkpoint at 22 as well, as g's
// reclaim, once g finished -- the same prompt as g then loads it back from
// the Host, or without one starts over.
PARAMETERIZED_TEST_CASE(StateCheckpointPrefillHostShardSuite, AnEarlierFinishLeavesALaterHittersInputUnmarked,
                        "KvShards") {
    checkpoint_retention_requests_ = 0;  // plain LRU: this scenario ranks entries by use alone
    device_pages_ = 14;
    host_pages_ = 32;  // Keep Host LRU pressure out of this Device input-lifetime test.
    for (const auto& [policy, host_cache] : {std::pair{SchedulerConfig::HostWritePolicy::kWriteBack, true},
                                             std::pair{SchedulerConfig::HostWritePolicy::kWriteThrough, true},
                                             std::pair{SchedulerConfig::HostWritePolicy::kWriteThrough, false}}) {
        for (const bool g_finishes : {false, true}) {
            INFO("policy " << static_cast<int>(policy) << ", host " << host_cache << ", g finishes " << g_finishes);
            write_policy_ = policy;
            const bool write_back = policy == SchedulerConfig::HostWritePolicy::kWriteBack;
            Reset(host_cache, /*decode_width=*/1);
            config_.max_scheduled_tokens = 36;
            scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
            const std::vector<std::int32_t> s1 = MakeTokens(22);
            CompleteSession("s1", s1);
            std::vector<std::int32_t> h = s1;
            std::vector<std::int32_t> g = s1;
            for (std::int32_t i = 0; i < 5; ++i) {
                h.push_back(600 + i);
                g.push_back(700 + i);
            }
            for (const auto& [id, tokens] : {std::pair{"h", h}, std::pair{"g", g}}) {
                Submit(RequestWithTokens(id, tokens));
                SendBootstrapped(id);
                const std::vector<Chunk> chunks = RunPrefill(id, 27);
                {
                    INFO(id);
                    REQUIRE(chunks.size() == 1u);
                }
                {
                    INFO(id);
                    CHECK(chunks[0].prefix_tokens == 22);
                }
                const ExecutionPlan handoff = PlanOnce();
                {
                    INFO(id);
                    REQUIRE(handoff.remote_decode.has_value());
                }
                AckWriteBacks(handoff);
            }
            SendPdSucceeded("h");
            if (g_finishes) {
                SendPdSucceeded("g");
            } else {
                ExecutionEvent failed;
                failed.With(pd::FailedEvent{"g"});
                failed.With(pd::TransferStoppedEvent{"g"});
                scheduler_->Advance(std::move(failed));
            }
            // Under write-through the finishes' stores land first: each pins
            // its end state until then.
            AckWriteBacks(PlanOnce());

            Submit(RequestWithTokens("f1", MakeTokens(36, 1000)));
            SendBootstrapped("f1");
            const ExecutionPlan plan = PlanOnce();
            REQUIRE(FindForwardBatch(plan) != nullptr);
            const std::vector<CacheOperation> stores = ExtractCacheOpsOfKind<WriteBackBatch>(plan);
            REQUIRE(stores.size() == (write_back ? 1u : 0u));
            const std::uint64_t reclaimed = scheduler_->GetHostCacheStats().device_evictions.request_reclaim.blocks;
            {
                INFO("the tail's KV block and three checkpoints");
                CHECK(reclaimed == (g_finishes ? 4u : 0u));
            }
            if (write_back && !g_finishes) {
                std::map<std::uint32_t, std::int32_t> rows_by_group;
                for (const std::uint32_t group : std::get<WriteBackBatch>(stores.front()).group_ids[0]) {
                    ++rows_by_group[group];
                }
                CHECK(rows_by_group == (std::map<std::uint32_t, std::int32_t>{{0, 2}, {1, 1}, {2, 1}, {3, 1}}));
            }
            AckWriteBacks(plan);
            AbortAndRetire("f1");
            AckWriteBacks(PlanOnce());
            CHECK(scheduler_->GetHostCacheStats().host_evictions.lru.blocks == 0u);
            const Resume again = Probe("g-again", g);
            const bool from_host = g_finishes && !write_back && host_cache;
            CHECK(again.prefix_tokens == (g_finishes && !from_host ? 0 : 22));
            {
                INFO("the tail block and one checkpoint per State group");
                CHECK(again.load_rows == (from_host ? 4 : 0));
            }
        }
    }
}

// As in AnEarlierFinishLeavesALaterHittersInputUnmarked, h and then g resume
// at s1's checkpoint at 22, g's transfer fails, and h's finish leaves the
// checkpoint unmarked for g tried again -- also when x, s1's prompt sent again
// before h came, publishes that checkpoint again after g's hit and before
// h's finish: x's finish dates it back to x's epoch, below h's, but g's hit
// still counts. Unmarked, it ranks after o's tail, the least recently used:
// f1's prefill evicts o's checkpoints with o's tail block (under write-back
// o's whole segment, written back), nothing as a reclaim, and g tried again
// resumes at 22 on the Device. o's next turn loads its checkpoints back from
// the Host (its whole session under write-back), or without one starts over.
// (Marked, the checkpoint at 22 would leave first, as h's reclaim.)
PARAMETERIZED_TEST_CASE(StateCheckpointPrefillHostShardSuite, AnOlderPublicationLeavesALaterHittersInputUnmarked,
                        "KvShards") {
    checkpoint_retention_requests_ = 0;  // plain LRU: this scenario ranks entries by use alone
    device_pages_ = 24;
    host_pages_ = 40;
    for (const auto& [policy, host_cache] : {std::pair{SchedulerConfig::HostWritePolicy::kWriteBack, true},
                                             std::pair{SchedulerConfig::HostWritePolicy::kWriteThrough, true},
                                             std::pair{SchedulerConfig::HostWritePolicy::kWriteThrough, false}}) {
        INFO("policy " << static_cast<int>(policy) << ", host " << host_cache);
        write_policy_ = policy;
        const bool write_back = policy == SchedulerConfig::HostWritePolicy::kWriteBack;
        Reset(host_cache, /*decode_width=*/1);
        config_.max_batch_size = 3;  // x, h and g in flight together
        config_.max_resident_requests = config_.max_batch_size;
        scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
        std::vector<std::int32_t> o = MakeTokens(22, 3000);
        CompleteSession("o", o);
        const std::vector<std::int32_t> s1 = MakeTokens(22);
        CompleteSession("s1", s1);
        AckWriteBacks(PlanOnce());
        std::vector<std::int32_t> h = s1;
        std::vector<std::int32_t> g = s1;
        for (std::int32_t i = 0; i < 5; ++i) {
            h.push_back(600 + i);
            g.push_back(700 + i);
        }
        for (const auto& [id, tokens] : {std::pair{"x", s1}, std::pair{"h", h}, std::pair{"g", g}}) {
            Submit(RequestWithTokens(id, tokens));
            SendBootstrapped(id);
            const std::vector<Chunk> chunks = RunPrefill(id, static_cast<std::int32_t>(tokens.size()));
            {
                INFO(id);
                REQUIRE_FALSE(chunks.empty());
            }
            {
                INFO(id);
                CHECK(chunks[0].prefix_tokens == (std::string{id} == "x" ? 0 : 22));
            }
            const ExecutionPlan handoff = PlanOnce();
            {
                INFO(id);
                REQUIRE(handoff.remote_decode.has_value());
            }
            AckWriteBacks(handoff);
        }
        SendPdSucceeded("x");
        AckWriteBacks(PlanOnce());
        SendPdSucceeded("h");
        ExecutionEvent failed;
        failed.With(pd::FailedEvent{"g"});
        failed.With(pd::TransferStoppedEvent{"g"});
        scheduler_->Advance(std::move(failed));
        AckWriteBacks(PlanOnce());

        Submit(RequestWithTokens("f1", MakeTokens(22, 1000)));
        SendBootstrapped("f1");
        REQUIRE(RunPrefill("f1", 22).size() == 3u);
        // o's tail: its KV block and three checkpoints, and under write-back
        // the rest of o's segment, its five pages.
        const CacheEvictor::DeviceEvictionStats evictions = scheduler_->GetHostCacheStats().device_evictions;
        CHECK(evictions.admission.blocks == (write_back ? 9u : 4u));
        CHECK(evictions.request_reclaim.blocks == 0u);
        AckWriteBacks(PlanOnce());
        AbortAndRetire("f1");
        AckWriteBacks(PlanOnce());
        const Resume again = Probe("g-again", g);
        CHECK(again.prefix_tokens == 22);
        CHECK(again.load_rows == 0);
        o.push_back(77);
        const Resume o_next = Probe("o-next", o);
        CHECK(o_next.prefix_tokens == (host_cache ? 22 : 0));
        CHECK(o_next.load_rows == (write_back ? 9 : host_cache ? 4 : 0));
    }
}

// On the fused role h resumes at s1's end state at 23 and prefills [23, 39)
// in two chunks. The forced retraction of plan 7 suspends it after the first,
// with that input still in its slot 0, and f0, admitted in the same plan,
// evicts the input from the Device. h's restore loads it back from the Host
// and republishes it dated with h's own access epoch, as its admission dated
// it, so h's finish still marks it superseded: f1's first chunk drops it, as
// h's reclaim, and h's next turn resumes at its end state at 40 on the
// Device. (Dated as a later request's hit, the input would stay unmarked and
// outrank h's tails: f1 would evict two older tails instead, h's end state
// among them, and that turn would load its checkpoints back from the Host.)
TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointPrefillHostSuite>,
                 "StateCheckpointPrefillHostSuite.ARestoredInputIsStillMarkedByItsOwnFinish") {
    checkpoint_retention_requests_ = 0;  // plain LRU: this scenario ranks entries by use alone
    device_pages_ = 15;
    write_policy_ = SchedulerConfig::HostWritePolicy::kWriteThrough;
    role_ = Role::kFused;
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    config_.debug_force_retraction_interval = -7;  // the oldest Prefilling request, every seventh plan
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
    const std::vector<std::int32_t> s1 = MakeTokens(22);
    Submit(RequestWithTokens("s1", s1));
    REQUIRE(RunPrefill("s1", 22).size() == 3u);  // plans 1-3
    AckWriteBacks(PlanOnce());                   // plan 4: the first decode
    SendForwardDone("s1", {901});
    SendFinish("s1");
    AckWriteBacks(PlanOnce());  // plan 5
    std::vector<std::int32_t> h = s1;
    h.push_back(900);
    for (std::int32_t i = 0; i < 16; ++i) {
        h.push_back(600 + i);
    }
    Submit(RequestWithTokens("h", h));
    const ExecutionPlan first = PlanOnce();  // plan 6
    const ForwardBatch* chunk = FindForwardBatch(first);
    REQUIRE(chunk != nullptr);
    CHECK(chunk->extend_prefix_lens == std::vector<std::int32_t>{23});
    AckWriteBacks(first);
    SendForwardDone("h");

    Submit(RequestWithTokens("f0", MakeTokens(30, 1000)));
    const ExecutionPlan retraction = PlanOnce();  // plan 7
    REQUIRE(scheduler_->RetractedSize() == 1u);
    {
        INFO("f0's first chunk");
        REQUIRE(FindForwardBatch(retraction) != nullptr);
    }
    AckImageStores(retraction);
    AckWriteBacks(retraction);
    SendForwardDone("f0");
    AbortAndRetire("f0");
    const ExecutionPlan readmit = PlanOnce();
    REQUIRE(FindRestore(readmit) != nullptr);
    AckRestores(readmit);
    AckWriteBacks(readmit);
    const ExecutionPlan second = PlanOnce();
    chunk = FindForwardBatch(second);
    REQUIRE(chunk != nullptr);
    CHECK(chunk->extend_prefix_lens == std::vector<std::int32_t>{31});
    AckWriteBacks(second);
    SendForwardDone("h", {900});
    AckWriteBacks(PlanOnce());
    SendForwardDone("h", {901});
    SendFinish("h");
    AckWriteBacks(PlanOnce());

    const HostCacheStats before = scheduler_->GetHostCacheStats();
    Submit(RequestWithTokens("f1", MakeTokens(4, 2000)));
    const ExecutionPlan plan = PlanOnce();
    REQUIRE(FindForwardBatch(plan) != nullptr);
    // In f1's plan alone: the input's three checkpoints, as h's reclaim.
    const HostCacheStats after = scheduler_->GetHostCacheStats();
    CHECK(after.device_evictions.admission.blocks - before.device_evictions.admission.blocks == 0u);
    CHECK(after.device_evictions.request_reclaim.blocks - before.device_evictions.request_reclaim.blocks == 3u);
    AckWriteBacks(plan);
    AbortAndRetire("f1");
    AckWriteBacks(PlanOnce());

    std::vector<std::int32_t> next = h;
    next.push_back(900);
    next.push_back(77);
    const Resume resumed = Probe("h-next", next);
    CHECK(resumed.prefix_tokens == 40);
    CHECK(resumed.load_rows == 0);
}

// A junction checkpoint is no superseded input: other prompts resume there.
// B shares A's first 8 tokens, so its first chunk is cut at the junction 8 and
// publishes the checkpoint there, which its second and last chunk [8, 14)
// reads; C resumes at that checkpoint and prefills [8, 14) in one chunk. Each
// finish marks nothing -- the checkpoint read is a page boundary, not a
// turn's tail -- so when f1 needs room the Device evicts by recency, B's own
// page and tail (C read the junction after B), nothing is dropped, and the
// next prompt sharing the 8 tokens still resumes at 8 on the Device.
PARAMETERIZED_TEST_CASE(StateCheckpointPrefillHostShardSuite, AJunctionCheckpointOutlivesTheHandOffsThatReadIt,
                        "KvShards") {
    device_pages_ = 16;
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    const std::vector<std::int32_t> a = MakeTokens(22);
    const auto sharing = [&](std::int32_t start) {
        std::vector<std::int32_t> tokens = MakeTokens(14, start);
        std::copy_n(a.begin(), 8, tokens.begin());
        return tokens;
    };
    CompleteSession("a", a);
    CompleteSession("b", sharing(500));
    CHECK(Probe("after-b", sharing(700)).prefix_tokens == 8);
    CompleteSession("c", sharing(900));
    CHECK(Probe("after-c", sharing(1100)).prefix_tokens == 8);

    Submit(RequestWithTokens("f1", MakeTokens(4, 2000)));
    SendBootstrapped("f1");
    Submit(RequestWithTokens("f2", MakeTokens(4, 3000)));
    SendBootstrapped("f2");
    const ExecutionPlan plan = PlanOnce();
    REQUIRE(FindForwardBatch(plan) != nullptr);
    const std::vector<CacheOperation> stores = ExtractCacheOpsOfKind<WriteBackBatch>(plan);
    REQUIRE(stores.size() == 1u);
    const WriteBackBatch& store = std::get<WriteBackBatch>(stores.front());
    std::map<std::uint32_t, std::int32_t> rows_by_group;
    for (const std::uint32_t group : store.group_ids[0]) {
        ++rows_by_group[group];
    }
    CHECK(rows_by_group == (std::map<std::uint32_t, std::int32_t>{{0, 2}, {1, 1}, {2, 1}, {3, 1}}));
    CHECK(std::ranges::count(store.content_hashes[0], scheduler_->PrefixHashesForTokens(sharing(500)).back()) == 1);
    CHECK(scheduler_->GetHostCacheStats().device_evictions.request_reclaim.blocks == 0u);
    AckWriteBacks(plan);
    AbortAndRetire("f1");
    AbortAndRetire("f2");
    AckWriteBacks(PlanOnce());
    const Resume after = Probe("after-f1", sharing(1300));
    CHECK(after.prefix_tokens == 8);
    CHECK(after.load_rows == 0);
}

// The Host is s1's alone and a load of it is in flight: the segment f2's
// admission evicts from the Device cannot be placed without evicting a
// pinned entry, so it is dropped whole -- no copy, no Host eviction, its tail
// hint dropped -- and the admission proceeds.
PARAMETERIZED_TEST_CASE(StateCheckpointPrefillHostShardSuite, ASegmentHostCannotPlaceIsDroppedWhole, "KvShards") {
    host_pages_ = 6;
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    std::vector<std::int32_t> tokens = MakeTokens(22);
    CompleteSession("s1", tokens);
    Submit(RequestWithTokens("f1", MakeTokens(4, 1000)));
    SendBootstrapped("f1");
    Submit(RequestWithTokens("f2", MakeTokens(4, 1500)));
    SendBootstrapped("f2");
    AckWriteBacks(PlanOnce());
    REQUIRE(scheduler_->HostPoolCachedBlocks() == 9);
    REQUIRE(scheduler_->HostPoolFreeBlocks() == 0);
    AbortAndRetire("f1");
    AbortAndRetire("f2");
    AckWriteBacks(PlanOnce());
    CompleteSession("s2", MakeTokens(22, 2000));
    REQUIRE(scheduler_->TailEntries() == 2u);

    tokens.push_back(77);
    Submit(RequestWithTokens("h", tokens));
    SendBootstrapped("h");
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(plan);
    REQUIRE(batch != nullptr);
    {
        INFO("the admission proceeds");
        CHECK(batch->extend_prefix_lens == std::vector<std::int32_t>{22});
    }
    CHECK(ExtractCacheOpsOfKind<WriteBackBatch>(plan).empty());
    const HostCacheStats stats = scheduler_->GetHostCacheStats();
    CHECK(stats.eviction_stores.no_placement == 9u);
    {
        INFO("s1's only");
        CHECK(stats.eviction_stores.ops == 1u);
    }
    CHECK(scheduler_->HostPoolCachedBlocks() == 9);
    {
        INFO("s2's tail hint left with its blocks");
        CHECK(scheduler_->TailEntries() == 1u);
    }
    for (const CacheOperation& operation : ExtractCacheOpsOfKind<LoadBackBatch>(plan)) {
        for (const std::uint32_t id : std::get<LoadBackBatch>(operation).op_ids) {
            SendLoadBackDone(id);
        }
    }
}

// h is s1's next turn, resumed from the Host: its pages are published on the
// Device again while the Host keeps them. Evicted after h's finish, only what
// h added is copied -- its page at 20, its tail at 26 and its checkpoints --
// and s1's five pages ride as the Host entries they already are.
PARAMETERIZED_TEST_CASE(StateCheckpointPrefillHostShardSuite, ASessionResumedFromHostIsNotCopiedAgain, "KvShards") {
    // h's 26 tokens: the startup bound charges a tail handover and the
    // copy-in blocks beside it.
    device_pages_ = 10;
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    std::vector<std::int32_t> tokens = MakeTokens(22);
    CompleteSession("s1", tokens);
    Submit(RequestWithTokens("f1", MakeTokens(4, 1000)));
    SendBootstrapped("f1");
    Submit(RequestWithTokens("f1b", MakeTokens(4, 1500)));
    SendBootstrapped("f1b");
    AckWriteBacks(PlanOnce());
    AbortAndRetire("f1");
    AbortAndRetire("f1b");
    AckWriteBacks(PlanOnce());

    for (std::int32_t i = 0; i < 4; ++i) {
        tokens.push_back(600 + i);
    }
    Submit(RequestWithTokens("h", tokens));
    SendBootstrapped("h");
    const ExecutionPlan first = PlanOnce();
    std::int32_t load_rows = 0;
    for (const CacheOperation& operation : ExtractCacheOpsOfKind<LoadBackBatch>(first)) {
        for (std::size_t i = 0; i < std::get<LoadBackBatch>(operation).op_ids.size(); ++i) {
            load_rows += static_cast<std::int32_t>(std::get<LoadBackBatch>(operation).src_pages[i].size());
            SendLoadBackDone(std::get<LoadBackBatch>(operation).op_ids[i]);
        }
    }
    REQUIRE(load_rows == 9);
    AckWriteBacks(first);
    SendForwardDone("h", {900});
    REQUIRE(PlanOnce().remote_decode.has_value());
    SendPdSucceeded("h");
    const std::uint64_t host_cached_before = scheduler_->GetHostCacheStats().eviction_stores.host_cached;

    Submit(RequestWithTokens("f2", MakeTokens(4, 2000)));
    SendBootstrapped("f2");
    Submit(RequestWithTokens("f2b", MakeTokens(4, 2500)));
    SendBootstrapped("f2b");
    const ExecutionPlan plan = PlanOnce();
    const std::vector<CacheOperation> stores = ExtractCacheOpsOfKind<WriteBackBatch>(plan);
    REQUIRE(stores.size() == 1u);
    const WriteBackBatch& store = std::get<WriteBackBatch>(stores.front());
    std::map<std::uint32_t, std::int32_t> rows_by_group;
    for (const std::uint32_t group : store.group_ids[0]) {
        ++rows_by_group[group];
    }
    CHECK(rows_by_group == (std::map<std::uint32_t, std::int32_t>{{0, 2}, {1, 1}, {2, 1}, {3, 1}}));
    CHECK(scheduler_->GetHostCacheStats().eviction_stores.host_cached - host_cached_before == 5u);
    AckWriteBacks(plan);
}

// KV events follow each medium: a written-back boundary leaves the Device's
// stream when it leaves the Device, and joins the Host's once its write-back
// lands there.
PARAMETERIZED_TEST_CASE(StateCheckpointPrefillHostShardSuite, KvEventsFollowEachMedium, "KvShards") {
    kv_events_ = true;
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    CompleteSession("s1", MakeTokens(22));
    const std::vector<KvCacheEvent> stored = scheduler_->DrainKvEvents();
    // History pages precede the tail even though only the tail has State.
    REQUIRE(stored.size() == 6u);
    std::set<std::uint64_t> stored_hashes;
    for (const auto& event : stored) {
        const auto& block = std::get<KvBlockStoredEvent>(event);
        CHECK(block.medium == KvEventMedium::kDevice);
        stored_hashes.insert(block.block_hashes.begin(), block.block_hashes.end());
    }
    Submit(RequestWithTokens("f1", MakeTokens(4, 1000)));
    SendBootstrapped("f1");
    Submit(RequestWithTokens("f2", MakeTokens(4, 2000)));
    SendBootstrapped("f2");
    const ExecutionPlan plan = PlanOnce();
    REQUIRE(ExtractCacheOpsOfKind<WriteBackBatch>(plan).size() == 1u);
    const std::vector<KvCacheEvent> removed = scheduler_->DrainKvEvents();
    {
        INFO("the Host copies are not there yet");
        REQUIRE(removed.size() == stored.size());
    }
    std::set<std::uint64_t> removed_hashes;
    for (const auto& event : removed) {
        const auto& block = std::get<KvBlockRemovedEvent>(event);
        CHECK(block.medium == KvEventMedium::kDevice);
        removed_hashes.insert(block.block_hashes.begin(), block.block_hashes.end());
    }
    CHECK(removed_hashes == stored_hashes);
    AckWriteBacks(plan);
    std::set<std::uint64_t> host_hashes;
    for (const auto& event : scheduler_->DrainKvEvents()) {
        const auto& block = std::get<KvBlockStoredEvent>(event);
        CHECK(block.medium == KvEventMedium::kHost);
        host_hashes.insert(block.block_hashes.begin(), block.block_hashes.end());
    }
    CHECK(host_hashes == stored_hashes);
    CHECK(scheduler_->DrainKvEvents().empty());
}

// s1's prompt is handed off and its KV transfer is out: its table pins its
// pages. s2 sends s1's prompt and four tokens more; its third chunk is cut
// at the junction 20, so the checkpoint published there hangs under s1's
// pinned pages. f1's first chunk writes s2's suffix back, the segment's climb
// stopping below them. The junction's checkpoint boundary is then the only
// cache left and cannot leave without a pinned page: neither f1's next chunk
// nor f2's first runs, and nothing is written back. Once the transfer finishes,
// s1's pages go to the Host like any cache. s1's prompt end extends the
// junction and s2's suffix extends both, so the junction's checkpoints rank
// first, by distance: f1's next chunk writes them back, and the plan after it
// s1's prompt end and s1's pages with it.
PARAMETERIZED_TEST_CASE(StateCheckpointPrefillHostShardSuite, PdTransferPinnedPagesAreNeverVictims, "KvShards") {
    device_pages_ = 14;
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    config_.max_scheduled_tokens = 36;
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
    const std::array<std::string, 4> group_names{"full", "state0", "state1", "state2"};
    Submit(RequestWithTokens("s1", MakeTokens(22)));
    SendBootstrapped("s1");
    RunPrefill("s1", 22);
    const ExecutionPlan handoff = PlanOnce();
    REQUIRE(handoff.remote_decode.has_value());
    AckWriteBacks(handoff);
    std::vector<std::int32_t> s2 = MakeTokens(22);
    s2.insert(s2.end(), {500, 501, 502, 503});
    Submit(RequestWithTokens("s2", s2));
    SendBootstrapped("s2");
    const std::vector<Chunk> s2_chunks = RunPrefill("s2", 26);
    const ExecutionPlan s2_handoff = PlanOnce();
    REQUIRE(s2_handoff.remote_decode.has_value());
    AckWriteBacks(s2_handoff);
    SendPdSucceeded("s2");
    // s2's first chunk ends at the junction: the next chunk's admission
    // publishes its live State blocks there.
    REQUIRE(s2_chunks.size() == 2u);
    REQUIRE(s2_chunks[0].prefix_tokens + s2_chunks[0].tokens == 20);
    // Each hand-off's block table by group: the full group's pages and tail
    // block, each State group's end state in slot 1.
    std::map<std::string, std::vector<std::int32_t>> s1_table;
    std::map<std::string, std::vector<std::int32_t>> s2_table;
    for (const std::string& group : group_names) {
        s1_table[group] = handoff.remote_decode->BlockTables().at(group).at(0);
        s2_table[group] = s2_handoff.remote_decode->BlockTables().at(group).at(0);
    }
    REQUIRE(s1_table["full"].size() == 6u);
    REQUIRE(s2_table["full"].size() == 7u);
    // s1 publishes no State checkpoint before its finish, so s2 recomputes
    // s1's five pages from the start. They stay s2's private duplicates
    // through its publications, so its hand-off reads the very blocks its
    // chunks wrote and exported.
    REQUIRE(s2_chunks[0].prefix_tokens == 0);
    REQUIRE(s2_chunks[0].full_row.size() >= 5u);
    for (std::size_t page = 0; page < 5; ++page) {
        {
            INFO("page " << page << " is s2's own");
            CHECK(s2_table["full"][page] != s1_table["full"][page]);
        }
    }
    {
        INFO("publication leaves s2 on the blocks its chunks exported");
        CHECK(std::equal(s2_chunks[0].full_row.begin(), s2_chunks[0].full_row.begin() + 5, s2_table["full"].begin()));
    }

    // By plan: the requests that run, and the rows written back as (group,
    // Device page).
    using Rows = std::vector<std::pair<std::string, std::int32_t>>;
    std::vector<std::vector<std::string>> ran;
    std::vector<Rows> written_back;
    std::map<std::string, std::int32_t> computed;
    for (std::int32_t step = 0; step < 4; ++step) {
        if (step < 2) {
            const std::string id = step == 0 ? "f1" : "f2";
            Submit(RequestWithTokens(id, MakeTokens(80, 1000 * (step + 1))));
            SendBootstrapped(id);
        } else if (step == 2) {
            CHECK(scheduler_->PdTransferPinned("s1"));
            SendPdSucceeded("s1");
        }
        const ExecutionPlan plan = PlanOnce();
        ran.emplace_back();
        if (const ForwardBatch* batch = FindForwardBatch(plan)) {
            ran.back() = batch->request_ids;
            for (std::size_t row = 0; row < batch->request_ids.size(); ++row) {
                const std::string& id = batch->request_ids[row];
                computed[id] = batch->extend_prefix_lens[row] + batch->input_lengths[row];
                SendForwardDone(id, computed[id] == 80 ? std::vector<std::int32_t>{900} : std::vector<std::int32_t>{});
            }
        }
        written_back.emplace_back();
        for (const CacheOperation& operation : ExtractCacheOpsOfKind<WriteBackBatch>(plan)) {
            const WriteBackBatch& store = std::get<WriteBackBatch>(operation);
            for (std::size_t op = 0; op < store.op_ids.size(); ++op) {
                for (std::size_t row = 0; row < store.src_pages[op].size(); ++row) {
                    written_back.back().emplace_back(group_names[store.group_ids[op][row]], store.src_pages[op][row]);
                }
            }
        }
        AckWriteBacks(plan);
    }
    CHECK(ran == (std::vector<std::vector<std::string>>{{"f1"}, {}, {"f1"}, {"f1", "f2"}}));
    // A segment's checkpoints first, a tail's KV block leaving with the first
    // of them, then its pages from the deepest up.
    const Rows s2_suffix{{"state0", s2_table["state0"][1]},
                         {"full", s2_table["full"][6]},
                         {"state1", s2_table["state1"][1]},
                         {"state2", s2_table["state2"][1]},
                         {"full", s2_table["full"][5]}};
    const Rows junction{{"state0", s2_chunks[0].state_rows[0][1]},
                        {"state1", s2_chunks[0].state_rows[1][1]},
                        {"state2", s2_chunks[0].state_rows[2][1]}};
    const Rows s1_prompt_end{
        {"state0", s1_table["state0"][1]}, {"full", s1_table["full"][5]}, {"state1", s1_table["state1"][1]},
        {"state2", s1_table["state2"][1]}, {"full", s1_table["full"][4]}, {"full", s1_table["full"][3]},
        {"full", s1_table["full"][2]},     {"full", s1_table["full"][1]}, {"full", s1_table["full"][0]}};
    {
        INFO("s1's pages leave only once its transfer finished");
        CHECK(written_back == (std::vector<Rows>{s2_suffix, {}, junction, s1_prompt_end}));
    }
}

// s1's 8-token session leaves its prompt-end checkpoint at 8. big sends s1's
// prompt and more, up to the single-request bound of 11 usable parents: it
// resumes at 8, and its last chunk needs every parent, five for its KV and six
// for its State slots. Once big's KV reaches its third parent, the checkpoint
// at 8 is the only cache left, and its segment holds big's own pages at and
// under 8, in use: no whole segment can leave. Alone, big has no release to
// wait for, so the checkpoint leaves block by block -- every State group's at
// once, written back -- the pages big holds stay, and big runs to its hand-off
// with no idle round. The checkpoint lands on the Host, where s1's next turn
// resumes from it over the Device's KV.
TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointPrefillHostSuite>,
                 "StateCheckpointPrefillHostSuite.APromptAloneEvictsTheCheckpointOnItsOwnPathBlockByBlock") {
    device_pages_ = 12;
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    std::vector<std::int32_t> s1 = MakeTokens(8);
    const ExecutionPlan s1_handoff = CompleteSession("s1", s1);
    const std::int32_t prompt = scheduler_->MaxSingleRequestTokens() - 1;
    std::vector<std::int32_t> big = s1;
    const std::vector<std::int32_t> rest = MakeTokens(prompt - 8, 3000);
    big.insert(big.end(), rest.begin(), rest.end());
    Submit(RequestSpec{.request_id = "big", .tokens = big, .max_new_tokens = 1});
    SendBootstrapped("big");

    using Rows = std::vector<std::pair<std::string, std::int32_t>>;
    const std::array<std::string, 4> group_names{"full", "state0", "state1", "state2"};
    Rows written_back;
    std::int32_t resumed_at = -1;
    std::int32_t computed = 0;
    std::optional<ExecutionPlan> handoff;
    for (std::int32_t round = 0; round < 16 && !handoff; ++round) {
        ExecutionPlan plan = PlanOnce();
        for (const CacheOperation& operation : ExtractCacheOpsOfKind<WriteBackBatch>(plan)) {
            const WriteBackBatch& store = std::get<WriteBackBatch>(operation);
            for (std::size_t op = 0; op < store.op_ids.size(); ++op) {
                for (std::size_t row = 0; row < store.src_pages[op].size(); ++row) {
                    written_back.emplace_back(group_names[store.group_ids[op][row]], store.src_pages[op][row]);
                }
            }
        }
        AckWriteBacks(plan);
        if (plan.remote_decode.has_value()) {
            handoff = std::move(plan);
            break;
        }
        const ForwardBatch* batch = FindForwardBatch(plan);
        {
            INFO("big waits at " << computed << " of " << prompt << " tokens");
            REQUIRE((batch != nullptr && batch->request_ids == std::vector<std::string>{"big"}));
        }
        if (resumed_at < 0) {
            resumed_at = batch->extend_prefix_lens[0];
        }
        computed = batch->extend_prefix_lens[0] + batch->input_lengths[0];
        SendForwardDone("big", computed == prompt ? std::vector<std::int32_t>{900} : std::vector<std::int32_t>{});
    }
    REQUIRE(handoff.has_value());
    CHECK(resumed_at == 8);
    const Rows checkpoint{{"state0", s1_handoff.remote_decode->BlockTables().at("state0").at(0)[1]},
                          {"state1", s1_handoff.remote_decode->BlockTables().at("state1").at(0)[1]},
                          {"state2", s1_handoff.remote_decode->BlockTables().at("state2").at(0)[1]}};
    {
        INFO("only the checkpoint at 8 leaves");
        CHECK(written_back == checkpoint);
    }
    SendPdSucceeded("big");
    AckWriteBacks(PlanOnce());

    s1.push_back(77);
    const Resume resumed = Probe("s1-next", s1);
    CHECK(resumed.prefix_tokens == 8);
    {
        INFO("the three checkpoints load from the Host");
        CHECK(resumed.load_rows == 3);
    }
}

// a's prompt is handed off and its transfer is out while s1, s2 and then b
// run: b's prefill needs room, and of the cache it evicts s1 and writes it
// back, writing back no page a's transfer pins. Then a's transfer fails
// and b is aborted after its own hand-off: both free their tables at once
// (their prompt pages stay cached; the prompt ends were never published).
// In the next plan f1 and f2 take every block the two released -- each
// one's KV block after its prompt and its three State blocks -- and the room
// of s2, evicted and written back by a stream-ordered store in that same
// plan, which reads the parents of s2's group-1 and group-2 checkpoints
// while f1 and f2 are granted them. The plan after carries no record.
TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointPrefillHostSuite>,
                 "StateCheckpointPrefillHostSuite.AFailedAndAnAbortedHandOffFreeTheirPagesForTheSamePlansWriteBack") {
    device_pages_ = 15;
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    config_.max_batch_size = 3;
    config_.max_resident_requests = 3;
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
    const std::array<std::string, 4> group_names{"full", "state0", "state1", "state2"};
    // Each hand-off's block table by group: the pages its transfer pins.
    std::map<std::string, std::map<std::string, std::vector<std::int32_t>>> pinned;
    for (const auto& [id, start] : {std::pair{"a", 500}, std::pair{"b", 700}}) {
        if (std::string(id) == "b") {
            CompleteSession("s1", MakeTokens(22));
            CompleteSession("s2", MakeTokens(22, 300));
        }
        Submit(RequestWithTokens(id, MakeTokens(20, start)));
        SendBootstrapped(id);
        std::vector<std::int32_t> written_back;
        for (std::int32_t chunk = 0; chunk < 3; ++chunk) {
            const ExecutionPlan plan = PlanOnce();
            for (const CacheOperation& operation : ExtractCacheOpsOfKind<WriteBackBatch>(plan)) {
                const WriteBackBatch& store = std::get<WriteBackBatch>(operation);
                REQUIRE(store.op_ids.size() == 1u);
                for (std::size_t row = 0; row < store.src_pages[0].size(); ++row) {
                    written_back.push_back(store.src_pages[0][row]);
                    if (pinned.contains("a")) {
                        CHECK(scheduler_->PdTransferPinned("a"));
                        {
                            INFO("b's admission writes back a page a's transfer pins");
                            CHECK(std::ranges::count(pinned["a"][group_names[store.group_ids[0][row]]],
                                                     store.src_pages[0][row]) == 0);
                        }
                    }
                }
            }
            SendForwardDone(id, chunk == 2 ? std::vector<std::int32_t>{900} : std::vector<std::int32_t>{});
            AckWriteBacks(plan);
        }
        const ExecutionPlan handoff = PlanOnce();
        REQUIRE(handoff.remote_decode.has_value());
        for (const std::string& group : group_names) {
            pinned[id][group] = handoff.remote_decode->BlockTables().at(group).at(0);
        }
        AckWriteBacks(handoff);
        {
            INFO("b's prefill writes s1 back");
            CHECK(written_back.size() == (std::string(id) == "a" ? 0u : 9u));
        }
    }
    CHECK(pinned["a"]["full"].size() == 6u);
    CHECK(pinned["b"]["full"].size() == 6u);
    CHECK(scheduler_->PdTransferSize() == 2u);
    CHECK(scheduler_->EmptyLcmBlocks() == 0);

    ExecutionEvent failed;
    failed.With(pd::FailedEvent{"a"});
    scheduler_->Advance(std::move(failed));
    SendAbortEvent("b");
    {
        INFO("both ended, their transfers still stopping");
        CHECK(scheduler_->PdTransferSize() == 2u);
    }
    {
        INFO("the pages wait for the transport");
        CHECK(scheduler_->EmptyLcmBlocks() == 0);
    }
    SendTransferStopped("a");
    SendTransferStopped("b");
    CHECK(scheduler_->PdTransferSize() == 0u);
    {
        INFO("each frees its three State parents");
        CHECK(scheduler_->EmptyLcmBlocks() == 6);
    }

    for (const auto& [id, start] : {std::pair{"f1", 1000}, std::pair{"f2", 2000}, std::pair{"f3", 3000}}) {
        Submit(RequestWithTokens(id, MakeTokens(2, start)));
        SendBootstrapped(id);
    }
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(plan);
    REQUIRE(batch != nullptr);
    CHECK(batch->request_ids == (std::vector<std::string>{"f1", "f2", "f3"}));
    const std::vector<CacheOperation> stores = ExtractCacheOpsOfKind<WriteBackBatch>(plan);
    REQUIRE(stores.size() == 1u);
    const WriteBackBatch& store = std::get<WriteBackBatch>(stores.front());
    REQUIRE(store.op_ids.size() == 1u);
    CHECK(store.source_pinned == std::vector<bool>{false});
    CHECK(store.group_ids[0] == (std::vector<std::uint32_t>{1, 0, 2, 3, 0, 0, 0, 0, 0}));
    {
        INFO("s2: its three checkpoints and six KV blocks");
        CHECK(store.src_pages[0].size() == 9u);
    }
    // Every State block is a parent of its own, so a page id names the
    // parent whichever State group takes it.
    std::set<std::int32_t> state_zeroed;
    for (const std::string group : {"state0", "state1", "state2"}) {
        state_zeroed.insert(plan.pages_to_zero.at(group).begin(), plan.pages_to_zero.at(group).end());
    }
    CHECK(state_zeroed.size() == 9u);
    for (const std::string id : {"a", "b"}) {
        {
            INFO(id);
            CHECK(std::ranges::count(plan.pages_to_zero.at("full"), pinned[id]["full"].back()) == 1);
        }
        for (const std::string group : {"state0", "state1", "state2"}) {
            {
                INFO(id << " " << group);
                CHECK(pinned[id][group].at(0) == 0);
            }
            {
                INFO(id << " " << group);
                CHECK(state_zeroed.contains(pinned[id][group].at(1)));
            }
        }
    }
    {
        INFO("s2's group-1 checkpoint");
        CHECK(state_zeroed.contains(store.src_pages[0][0]));
    }
    {
        INFO("s2's group-2 checkpoint");
        CHECK(state_zeroed.contains(store.src_pages[0][2]));
    }
    {
        INFO("s2's group-3 checkpoint");
        CHECK(state_zeroed.contains(store.src_pages[0][3]));
    }
    const HostCacheStats stats = scheduler_->GetHostCacheStats();
    CHECK(stats.eviction_stores.ops == 2u);
    CHECK(stats.eviction_stores.no_placement == 0u);
    AckWriteBacks(plan);
    {
        INFO("s1 and s2, nine blocks each");
        CHECK(scheduler_->HostPoolCachedBlocks() == 18);
    }

    const ExecutionPlan next = PlanOnce();
    CHECK(ExtractCacheOpsOfKind<WriteBackBatch>(next).empty());
    CHECK(scheduler_->GetHostCacheStats().eviction_stores.ops == 2u);
    CHECK(scheduler_->HostPoolCachedBlocks() == 18);
}

// Two schedulers fed the same sessions and events build the same write-back
// batches, byte for byte: every decision rests on scheduler state alone.
PARAMETERIZED_TEST_CASE(StateCheckpointPrefillHostShardSuite, WriteBackPlansMatchOnMirroredSchedulers, "KvShards") {
    device_pages_ = 16;
    const auto run = [&] {
        Reset(/*host_cache=*/true, /*decode_width=*/1);
        std::vector<WriteBackBatch> batches;
        CompleteSession("a", MakeTokens(22));
        std::vector<std::int32_t> b = MakeTokens(26, 500);
        std::copy_n(MakeTokens(8).begin(), 8, b.begin());
        CompleteSession("b", b);
        for (const auto& [id, start] : {std::pair{"f1", 1000}, std::pair{"f2", 2000}}) {
            Submit(RequestWithTokens(id, MakeTokens(22, start)));
            SendBootstrapped(id);
            for (std::int32_t chunk = 0; chunk < 3; ++chunk) {
                const ExecutionPlan plan = PlanOnce();
                for (const CacheOperation& operation : ExtractCacheOpsOfKind<WriteBackBatch>(plan)) {
                    batches.push_back(std::get<WriteBackBatch>(operation));
                }
                AckWriteBacks(plan);
                SendForwardDone(id, chunk == 2 ? std::vector<std::int32_t>{900} : std::vector<std::int32_t>{});
            }
            AckWriteBacks(PlanOnce());
            SendPdSucceeded(id);
        }
        return batches;
    };
    const std::vector<WriteBackBatch> first = run();
    const std::vector<WriteBackBatch> second = run();
    // P retains private transfer pages instead of deduplicating the source
    // tables; this fixture now produces two write-back batches.
    REQUIRE(first.size() == 2u);
    REQUIRE(second.size() == first.size());
    for (std::size_t i = 0; i < first.size(); ++i) {
        CHECK(second[i].op_ids == first[i].op_ids);
        CHECK(second[i].group_ids == first[i].group_ids);
        CHECK(second[i].src_pages == first[i].src_pages);
        CHECK(second[i].dst_pages == first[i].dst_pages);
        CHECK(second[i].content_hashes == first[i].content_hashes);
        CHECK(second[i].page_offsets == first[i].page_offsets);
        CHECK(second[i].source_pinned == first[i].source_pinned);
    }
}

// Six sessions take turns, each turn its previous prompt plus four tokens,
// over a Device of 22 parents and a Host of 18. Either tier alone holds three
// of them beside the turn running (with write-through, a fourth session's
// growing turns already miss); together they hold seven. So with write-back
// every turn after the first lap resumes exactly where its session's
// previous turn ended, while write-through misses every one of them: its
// Host keeps the newest sessions, a copy of what the Device holds.
PARAMETERIZED_TEST_CASE(StateCheckpointPrefillHostShardSuite, WriteBackHoldsMoreSessionsThanEitherTier, "KvShards") {
    constexpr std::int32_t kSessions = 6;
    constexpr std::int32_t kLaps = 4;
    device_pages_ = 23;
    host_pages_ = 19;
    for (const auto policy :
         {SchedulerConfig::HostWritePolicy::kWriteBack, SchedulerConfig::HostWritePolicy::kWriteThrough}) {
        INFO(static_cast<int>(policy));
        write_policy_ = policy;
        Reset(/*host_cache=*/true, /*decode_width=*/1);
        std::vector<std::vector<std::int32_t>> prompts;
        for (std::int32_t j = 0; j < kSessions; ++j) {
            prompts.push_back(MakeTokens(10, 1000 * (j + 1)));
        }
        // Per turn after the first lap: where it resumed and where its
        // session's previous turn ended.
        std::vector<std::int32_t> hits;
        std::vector<std::int32_t> previous_ends;
        for (std::int32_t lap = 0; lap < kLaps; ++lap) {
            for (std::int32_t j = 0; j < kSessions; ++j) {
                std::vector<std::int32_t>& prompt = prompts[static_cast<std::size_t>(j)];
                const auto previous_end = static_cast<std::int32_t>(prompt.size());
                if (lap > 0) {
                    for (std::int32_t i = 0; i < 4; ++i) {
                        prompt.push_back(100000 * (j + 1) + 10 * lap + i);
                    }
                }
                const std::string id = "s" + std::to_string(j) + "-" + std::to_string(lap);
                Submit(RequestWithTokens(id, prompt));
                SendBootstrapped(id);
                std::optional<std::int32_t> hit;
                // Prefill to the hand-off, every copy acknowledged at once.
                for (std::int32_t round = 0; round < 4; ++round) {
                    const ExecutionPlan plan = PlanOnce();
                    for (const CacheOperation& operation : ExtractCacheOpsOfKind<LoadBackBatch>(plan)) {
                        for (const std::uint32_t op : std::get<LoadBackBatch>(operation).op_ids) {
                            SendLoadBackDone(op);
                        }
                    }
                    AckWriteBacks(plan);
                    if (plan.remote_decode.has_value()) {
                        break;
                    }
                    const ForwardBatch* batch = FindForwardBatch(plan);
                    REQUIRE(batch != nullptr);
                    REQUIRE(batch->request_ids == std::vector<std::string>{id});
                    hit = hit.value_or(batch->extend_prefix_lens.at(0));
                    const bool completes =
                        batch->extend_prefix_lens.at(0) + batch->input_lengths.at(0) == batch->prefill_lengths.at(0);
                    SendForwardDone(id, completes ? std::vector<std::int32_t>{900} : std::vector<std::int32_t>{});
                }
                SendPdSucceeded(id);
                AckWriteBacks(PlanOnce());
                if (lap > 0) {
                    hits.push_back(*hit);
                    previous_ends.push_back(previous_end);
                }
            }
        }
        if (policy == SchedulerConfig::HostWritePolicy::kWriteBack) {
            CHECK(hits == previous_ends);
        } else {
            CHECK(hits == std::vector<std::int32_t>(hits.size(), 0));
        }
    }
}

// s1's first decode publishes its prompt end, 22 -- the tail block and three
// checkpoints -- and nothing streams to the Host. One decode later s1 no
// longer reads those checkpoints, and f1's first chunk, beside s1's decode in
// one mixed batch, takes their room: the plan that evicts the tail copies it
// to the Host, stream-ordered, and the ACK publishes its four blocks there. A
// prompt that leaves s1 at 22 loads them back.
TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointFusedHostSuite>,
                 "StateCheckpointFusedHostSuite.ThePromptEndTheFirstDecodePublishesLeavesWithItsWriteBack") {
    device_pages_ = 15;
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    config_.enable_mixed_prefill_decode = true;
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
    const std::vector<std::int32_t> s1 = MakeTokens(22);
    Submit(RequestWithTokens("s1", s1));
    RunPrefill("s1", 22);
    const ExecutionPlan first_decode = PlanOnce();
    REQUIRE(FindForwardBatch(first_decode) != nullptr);
    REQUIRE(FindForwardBatch(first_decode)->request_ids == std::vector<std::string>{"s1"});
    {
        INFO("nothing streams at publication");
        CHECK(ExtractCacheOpsOfKind<WriteBackBatch>(first_decode).empty());
    }
    SendForwardDone("s1", {901});

    Submit(RequestWithTokens("f1", MakeTokens(4, 1000)));
    const ExecutionPlan plan = PlanOnce();
    REQUIRE(FindForwardBatch(plan) != nullptr);
    CHECK(FindForwardBatch(plan)->request_ids == (std::vector<std::string>{"f1", "s1"}));
    const std::vector<CacheOperation> stores = ExtractCacheOpsOfKind<WriteBackBatch>(plan);
    REQUIRE(stores.size() == 1u);
    const WriteBackBatch& store = std::get<WriteBackBatch>(stores.front());
    REQUIRE(store.op_ids.size() == 1u);
    CHECK(store.source_pinned == std::vector<bool>{false});
    {
        INFO("the tail block and its checkpoints");
        CHECK(store.group_ids[0] == (std::vector<std::uint32_t>{1, 0, 2, 3}));
    }
    const HostCacheStats stats = scheduler_->GetHostCacheStats();
    CHECK(stats.publication_stores.ops + stats.finish_stores.ops == 0u);
    CHECK(stats.eviction_stores.ops == 1u);
    CHECK(stats.device_evictions.admission.blocks == 4u);
    {
        INFO("published at the ACK, not before");
        CHECK(scheduler_->HostPoolCachedBlocks() == 0);
    }
    AckWriteBacks(plan);
    CHECK(scheduler_->HostPoolCachedBlocks() == 4);

    SendForwardDone("s1", {902});
    SendForwardDone("f1", {903});
    SendFinish("s1");
    SendFinish("f1");
    AckWriteBacks(PlanOnce());
    std::vector<std::int32_t> branch = s1;
    branch.push_back(77);
    const Resume resumed = Probe("branch", branch);
    CHECK(resumed.prefix_tokens == 22);
    CHECK(resumed.load_rows == 4);
}

// A decoding request holds the KV pages under its prompt end. s1's prompt ends
// on a page boundary, 20: its first decode publishes the State checkpoints
// there, and one decode later s1 no longer reads them, but under write-back
// they leave only with the pages they need, which s1 holds while it decodes.
// f1's first chunk passes them over though they are older than s0's session,
// which leaves instead; once s1 finishes, f2's first chunk takes the three
// checkpoints at s1's prompt end, with s1's end-state tail, and writes them
// back; the prompt's KV pages stay.
TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointFusedHostSuite>,
                 "StateCheckpointFusedHostSuite.APageAlignedPromptEndLeavesOnlyAfterItsRequestFinishes") {
    device_pages_ = 20;
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    const std::vector<std::int32_t> s1 = MakeTokens(20);
    std::vector<std::int32_t> s1_next = s1;
    s1_next.push_back(77);
    const std::string prompt_end = scheduler_->PrefixHashesForTokens(s1_next).at(4);
    Submit(RequestWithTokens("s1", s1));
    RunPrefill("s1", 20);
    AckWriteBacks(PlanOnce());
    SendForwardDone("s1", {901});
    AckWriteBacks(PlanOnce());
    SendForwardDone("s1", {902});

    // Every plan's copies acknowledged at once; each landed row gets a token,
    // and a request in finish_on_token finishes at it. Returns how many of
    // the plans' write-back rows carry prompt_end.
    std::set<std::string> finish_on_token{"s0"};
    const auto run = [&](std::int32_t plans) {
        std::int64_t at_prompt_end = 0;
        for (std::int32_t i = 0; i < plans; ++i) {
            const ExecutionPlan plan = PlanOnce();
            for (const CacheOperation& operation : ExtractCacheOpsOfKind<WriteBackBatch>(plan)) {
                for (const std::vector<std::string>& hashes : std::get<WriteBackBatch>(operation).content_hashes) {
                    at_prompt_end += std::ranges::count(hashes, prompt_end);
                }
            }
            AckWriteBacks(plan);
            const ForwardBatch* batch = FindForwardBatch(plan);
            for (std::size_t row = 0; batch != nullptr && row < batch->request_ids.size(); ++row) {
                const std::string& id = batch->request_ids[row];
                if (row < batch->NumExtends() &&
                    batch->extend_prefix_lens[row] + batch->input_lengths[row] < batch->prefill_lengths[row]) {
                    SendForwardDone(id);
                    continue;
                }
                SendForwardDone(id, {903});
                if (finish_on_token.contains(id)) {
                    SendFinish(id);
                }
            }
        }
        return at_prompt_end;
    };
    Submit(RequestWithTokens("s0", MakeTokens(6, 500)));
    run(4);
    REQUIRE(scheduler_->RequestTokenSize("s0") == -1);
    const HostCacheStats before = scheduler_->GetHostCacheStats();
    Submit(RequestWithTokens("f1", MakeTokens(8, 1000)));
    {
        INFO("s1 decodes on the pages its checkpoints need");
        CHECK(run(2) == 0);
    }
    const HostCacheStats after = scheduler_->GetHostCacheStats();
    {
        INFO("f1 took s0's room instead");
        CHECK(after.eviction_stores.ops > before.eviction_stores.ops);
    }
    finish_on_token = {"s1", "f1"};
    run(1);
    Submit(RequestWithTokens("f2", MakeTokens(30, 2000)));
    {
        INFO("s1's prompt left with its three checkpoints");
        CHECK(run(1) == 3);
    }
}

// A clear refuses while an eviction write-back is out -- its Host blocks are
// taken and its tree node held until the ACK publishes it -- and goes ahead
// once the ACK lands. f1 took s1's end state at 23, the tail no turn has read
// yet: the Host holds it, and s1's next turn resumes there, loading it. The
// clear drops s1's prompt, which only the Device held, so the Host tail
// continues a prefix no probe reaches and the next turn starts over.
TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointFusedHostSuite>,
                 "StateCheckpointFusedHostSuite.AClearWaitsForTheEvictionWriteBackInFlight") {
    checkpoint_retention_requests_ = 0;  // plain LRU: this scenario ranks entries by use alone
    device_pages_ = 15;
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    const std::vector<std::int32_t> s1 = MakeTokens(22);
    Submit(RequestWithTokens("s1", s1));
    RunPrefill("s1", 22);
    AckWriteBacks(PlanOnce());
    SendForwardDone("s1", {901});
    SendFinish("s1");
    AckWriteBacks(PlanOnce());

    // Touch s1's prompt end at 22 so LRU unambiguously selects s1's unread end
    // state at 23 as f1's victim rather than relying on block-id tie-breaking.
    std::vector<std::int32_t> prompt_branch = s1;
    prompt_branch.push_back(555);
    REQUIRE(Probe("touch-prompt-end", prompt_branch).prefix_tokens == 22);

    Submit(RequestWithTokens("f1", MakeTokens(22, 1000)));
    const ExecutionPlan eviction = PlanOnce();
    REQUIRE(ExtractCacheOpsOfKind<WriteBackBatch>(eviction).size() == 1u);
    SendForwardDone("f1");
    AbortAndRetire("f1");
    const ExecutionPlan after_abort = PlanOnce();
    CHECK_FALSE(scheduler_->CanClearCache());
    {
        INFO("the eviction write-back is in flight");
        CHECK_FALSE(scheduler_->ClearL1Cache());
    }
    AckWriteBacks(eviction);
    AckWriteBacks(after_abort);
    {
        INFO("the tail block and three checkpoints");
        CHECK(scheduler_->HostPoolCachedBlocks() == 4);
    }
    std::vector<std::int32_t> next = s1;
    next.push_back(900);
    next.push_back(77);
    const Resume before_clear = Probe("s1-next", next);
    CHECK(before_clear.prefix_tokens == 23);
    CHECK(before_clear.load_rows == 4);

    CHECK(scheduler_->ClearL1Cache());
    {
        INFO("a Device-only clear leaves the Host as it is");
        CHECK(scheduler_->HostPoolCachedBlocks() == 4);
    }
    const Resume after_clear = Probe("s1-next-again", next);
    CHECK(after_clear.prefix_tokens == 0);
    CHECK(after_clear.load_rows == 0);
}

// A request as long as the Device holds, behind a finished session's cache:
// its admissions evict that cache, written back plan by plan, and it runs to
// its last token without a retraction or an abort; then nothing is pinned
// or in flight.
TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointFusedHostSuite>,
                 "StateCheckpointFusedHostSuite.ARequestTheSizeOfTheDeviceRunsToItsEnd") {
    device_pages_ = 16;
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    Submit(RequestWithTokens("s1", MakeTokens(22)));
    RunPrefill("s1", 22);
    AckWriteBacks(PlanOnce());
    SendForwardDone("s1", {901});
    SendFinish("s1");
    AckWriteBacks(PlanOnce());

    // The prompt and its 32 generated tokens fill the request token limit.
    const std::int32_t prompt = scheduler_->MaxSingleRequestTokens() - 32;
    Submit(RequestWithTokens("big", MakeTokens(prompt, 3000)));
    std::int32_t generated = 0;
    for (std::int32_t round = 0; round < 64 && generated < 32; ++round) {
        const ExecutionPlan plan = PlanOnce();
        CHECK(plan.aborts.empty());
        {
            INFO("nothing is retracted");
            CHECK(FindSnapshotStore(plan) == nullptr);
        }
        AckWriteBacks(plan);
        const ForwardBatch* batch = FindForwardBatch(plan);
        REQUIRE(batch != nullptr);
        REQUIRE(batch->request_ids == std::vector<std::string>{"big"});
        if (batch->NumExtends() == 1 &&
            batch->extend_prefix_lens[0] + batch->input_lengths[0] < batch->prefill_lengths[0]) {
            SendForwardDone("big");
            continue;
        }
        SendForwardDone("big", {4000 + generated});
        if (++generated == 32) {
            SendFinish("big");
        }
    }
    CHECK(generated == 32);
    AckWriteBacks(PlanOnce());
    CHECK(scheduler_->RequestTokenSize("big") == -1);
    CHECK(scheduler_->GetHostCacheStats().eviction_stores.ops > 0u);
    CHECK(scheduler_->HostPoolPinnedBlocks() == 0);
    CHECK(scheduler_->CanClearCache());
}

// The in-forward checkpoint's block is optional, and alone under write-back
// it never makes blocks leave one by one: a chunk that could hold it only so
// ends at the boundary instead, as in a pool with no room for it
// (AChunkEndsAtTheBoundaryWhenTheCheckpointBlockDoesNotFit). s0's 24-token
// session leaves its checkpoints at 20 and 24 on a 14-parent Device; its
// finish at 25, past the prompt end, publishes no end state (a dead
// checkpoint). big sends s0's prompt and more, 46 tokens, and resumes at 24;
// its chunks at 24 and 32 evict the checkpoint at 20, a set of its own. The
// chunk at 40 spans the boundary 44, and its checkpoint's blocks could only
// be the checkpoint at 24, whose segment holds big's pages under it: the
// chunk ends at 44, nothing more leaves, and a prompt continuing s0's still
// resumes at 24 on the Device.
TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointFusedHostSuite>,
                 "StateCheckpointFusedHostSuite.AnInForwardCheckpointNeverEvictsBlockByBlock") {
    in_forward_ = true;
    device_pages_ = 12;
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    std::vector<std::int32_t> s0 = MakeTokens(24);
    Submit(RequestSpec{.request_id = "s0", .tokens = s0, .max_new_tokens = 2});
    RunPrefill("s0", 24);
    AckWriteBacks(PlanOnce());
    SendForwardDone("s0", {901});
    SendFinish("s0");
    AckWriteBacks(PlanOnce());

    Submit(RequestSpec{.request_id = "big", .tokens = MakeTokens(46), .max_new_tokens = 4});
    const HostCacheStats before = scheduler_->GetHostCacheStats();
    const std::vector<Chunk> chunks = RunPrefill("big", 46);
    std::vector<std::array<std::int32_t, 3>> shapes;
    for (const Chunk& chunk : chunks) {
        shapes.push_back({chunk.prefix_tokens, chunk.tokens, chunk.checkpoint_len});
    }
    {
        INFO("{prefix, tokens, checkpoint} per chunk: a cut at 44");
        CHECK(shapes == (std::vector<std::array<std::int32_t, 3>>{{24, 8, 0}, {32, 8, 0}, {40, 4, 0}, {44, 2, 0}}));
    }
    const HostCacheStats after = scheduler_->GetHostCacheStats();
    CHECK(after.eviction_stores.ops - before.eviction_stores.ops == 1u);
    {
        INFO("the checkpoint at 20");
        CHECK(after.device_evictions.admission.blocks - before.device_evictions.admission.blocks == 3u);
    }
    AbortAndRetire("big");
    AckWriteBacks(PlanOnce());

    s0.push_back(77);
    const Resume resumed = Probe("s0-next", s0);
    CHECK(resumed.prefix_tokens == 24);
    {
        INFO("the checkpoint at 24 stayed on the Device");
        CHECK(resumed.load_rows == 0);
    }
}

// A restore that evicts cache only the Device holds writes it back in its own
// plan, the store placed ahead of the restore that reuses its pages: the
// runtime runs a plan's stores before its loads. r is retracted by the knob
// (every fifth plan) and its image held; s's session finishes while r is
// out, leaving Device-only cache, and q runs. When r's image lands, r's
// restore takes s's pages beside q's decode.
TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointFusedHostSuite>,
                 "StateCheckpointFusedHostSuite.ARestoresEvictionStoreRunsBeforeTheRestoreInTheSamePlan") {
    device_pages_ = 16;
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    config_.debug_force_retraction_interval = 5;
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
    Submit(RequestWithTokens("r", MakeTokens(14)));
    std::optional<ExecutionPlan> image;
    std::optional<ExecutionPlan> restore;
    for (std::int32_t round = 0; round < 12 && !restore; ++round) {
        if (round == 5) {
            Submit(RequestWithTokens("s", MakeTokens(10, 700)));
        }
        if (round == 9) {
            Submit(RequestWithTokens("q", MakeTokens(4, 900)));
        }
        if (round == 11) {
            {
                INFO("the knob retracted r");
                REQUIRE(image.has_value());
            }
            AckImageStores(*image);
        }
        const HostCacheStats before = scheduler_->GetHostCacheStats();
        ExecutionPlan plan = PlanOnce();
        const ForwardBatch* batch = FindForwardBatch(plan);
        for (std::size_t row = 0; batch != nullptr && row < batch->request_ids.size(); ++row) {
            const std::string& id = batch->request_ids[row];
            const bool chunk_left =
                row < batch->NumExtends() &&
                batch->extend_prefix_lens[row] + batch->input_lengths[row] < batch->prefill_lengths[row];
            SendForwardDone(id, chunk_left ? std::vector<std::int32_t>{} : std::vector<std::int32_t>{903});
            if (!chunk_left && id == "s") {
                SendFinish("s");
            }
        }
        if (FindSnapshotStore(plan) != nullptr) {
            REQUIRE(FindSnapshotStore(plan)->request_ids == std::vector<std::string>{"r"});
            image = std::move(plan);
            continue;
        }
        AckWriteBacks(plan);
        if (FindRestore(plan) != nullptr) {
            const HostCacheStats after = scheduler_->GetHostCacheStats();
            CHECK(after.device_evictions.restore.blocks > before.device_evictions.restore.blocks);
            CHECK(after.eviction_stores.ops == before.eviction_stores.ops + 1);
            restore = std::move(plan);
        }
    }
    REQUIRE(restore.has_value());
    CHECK(FindRestore(*restore)->request_ids == std::vector<std::string>{"r"});
    std::optional<std::size_t> store_at;
    std::optional<std::size_t> restore_at;
    for (std::size_t i = 0; i < restore->Operations().size(); ++i) {
        if (const auto* cache = std::get_if<CacheOperation>(&restore->Operations()[i])) {
            if (std::holds_alternative<WriteBackBatch>(*cache)) {
                store_at = i;
            } else if (std::holds_alternative<SnapshotRestoreBatch>(*cache)) {
                restore_at = i;
            }
        }
    }
    REQUIRE((store_at.has_value() && restore_at.has_value()));
    CHECK(*store_at < *restore_at);
    const WriteBackBatch& store = std::get<WriteBackBatch>(std::get<CacheOperation>(restore->Operations()[*store_at]));
    REQUIRE(store.op_ids.size() == 1u);
    CHECK(store.source_pinned == std::vector<bool>{false});
    // Some restored page is one the store reads.
    std::set<std::pair<std::uint32_t, std::int32_t>> read;
    for (std::size_t row = 0; row < store.src_pages[0].size(); ++row) {
        read.emplace(store.group_ids[0][row], store.src_pages[0][row]);
    }
    const SnapshotRestoreBatch& restored = *FindRestore(*restore);
    bool reused = false;
    for (std::size_t row = 0; row < restored.dst_pages[0].size(); ++row) {
        reused = reused || read.contains({restored.group_ids[0][row], restored.dst_pages[0][row]});
    }
    CHECK(reused);
}

class ActiveInputCheckpointSuite : public StateCheckpointSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = StateCheckpointSuite::MakeConfig();
        cfg.device_allocator.total_pages = 128;
        cfg.host_allocator.total_pages = 32;
        cfg.disable_l2_cache = false;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteBack;
        cfg.state_checkpoint_in_forward = true;
        cfg.max_scheduled_tokens = 16;
        for (CacheGroupConfig& group : cfg.cache_groups) {
            group.total_pages = cfg.device_allocator.total_pages;
            if (group.attn_kind == AttnKind::kState) {
                group.checkpoint_granularity = kP;
            }
        }
        cfg.cache_groups.push_back(CacheGroupConfig{
            .group_id = "recent",
            .block_granularity = kP,
            .total_pages = cfg.device_allocator.total_pages,
            .attn_kind = AttnKind::kSlidingWindow,
            .sliding_window_tokens = kP,
        });
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<ActiveInputCheckpointSuite>,
                 "ActiveInputCheckpointSuite.AnInteriorCheckpointPublishesItsOwnRecentWindow") {
    for (const bool host_cache : {false, true}) {
        for (const std::int32_t grain : {1, kP, 2 * kP}) {
            for (const std::int32_t prompt_tokens : {1, 4, 5, 8, 31, 32, 35, 37, 40}) {
                INFO(host_cache);
                INFO(grain);
                INFO(prompt_tokens);
                config_ = WithHostPackingFromDevice(MakeConfig());
                config_.disable_l2_cache = !host_cache;
                config_.host_write_policy = host_cache ? SchedulerConfig::HostWritePolicy::kWriteBack
                                                       : SchedulerConfig::HostWritePolicy::kWriteThrough;
                config_.decode_input_tokens = 1;
                for (CacheGroupConfig& group : config_.cache_groups) {
                    if (group.attn_kind == AttnKind::kState) {
                        group.checkpoint_granularity = grain;
                    }
                }
                scheduler_ = std::make_unique<Scheduler>(config_);
                const std::vector<std::int32_t> prompt = MakeTokens(prompt_tokens);
                Submit(RequestWithTokens("live", prompt));
                for (std::int32_t step = 0; step < 8 && scheduler_->DecodingSize() == 0; ++step) {
                    const ExecutionPlan plan = PlanOnce();
                    AckWriteBacks(plan);
                    const ForwardBatch* batch = FindForwardBatch(plan);
                    REQUIRE(batch != nullptr);
                    REQUIRE(batch->request_ids == std::vector<std::string>{"live"});
                    const bool prefill_left =
                        batch->NumExtends() > 0 &&
                        batch->extend_prefix_lens[0] + batch->input_lengths[0] < batch->prefill_lengths[0];
                    SendForwardDone("live",
                                    prefill_left ? std::vector<std::int32_t>{} : std::vector<std::int32_t>{900});
                }
                REQUIRE(scheduler_->DecodingSize() == 1u);
                SendFinish("live");
                PlanOnce();
                // Diverging in the last input page needs the interior
                // checkpoint's window, which can precede the endpoint window.
                std::vector<std::int32_t> next = prompt;
                next.back() = 777;
                next.push_back(778);
                const std::int32_t boundary_grain = std::max(kP, grain);
                // Unrestricted State only saves an interior checkpoint for
                // prompts longer than one chunk's budget.
                const std::int32_t expected = grain == 1 && prompt_tokens <= config_.max_scheduled_tokens
                                                  ? 0
                                                  : (prompt_tokens - 1) / boundary_grain * boundary_grain;
                const auto prefix_tokens = Probe("next", std::move(next)).prefix_tokens;
                CHECK(prefix_tokens == expected);
                CHECK(scheduler_->GetHostCacheStats().host_evictions.lru.blocks == 0u);
                CHECK(scheduler_->AvailableLcmBlocks() == config_.device_allocator.NumUsableBlocks());
                CHECK(scheduler_->HostPoolPinnedBlocks() == 0);
            }
        }
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<ActiveInputCheckpointSuite>,
                 "ActiveInputCheckpointSuite.ALongDecodeKeepsAnInputCheckpointForTheNextTurn") {
    // The 31-token prompt writes its checkpoint inside a forward; the
    // 35-token prompt reaches the boundary at a prefill chunk end instead.
    for (const std::int32_t prompt_tokens : {31, 32, 35, 36}) {
        INFO(prompt_tokens);
        Reset(/*host_cache=*/true, /*decode_width=*/1);
        const std::vector<std::int32_t> prompt = MakeTokens(prompt_tokens);
        Submit(RequestSpec{.request_id = "live", .tokens = prompt, .max_new_tokens = 192});
        const auto run_step = [&]() {
            const ExecutionPlan plan = PlanOnce();
            AckWriteBacks(plan);
            for (const CacheOperation& operation : ExtractCacheOpsOfKind<LoadBackBatch>(plan)) {
                for (const std::uint32_t id : std::get<LoadBackBatch>(operation).op_ids) {
                    SendLoadBackDone(id);
                }
            }
            const ForwardBatch* batch = FindForwardBatch(plan);
            for (std::size_t row = 0; batch != nullptr && row < batch->request_ids.size(); ++row) {
                const std::string& id = batch->request_ids[row];
                if (row < batch->NumExtends() &&
                    batch->extend_prefix_lens[row] + batch->input_lengths[row] < batch->prefill_lengths[row]) {
                    SendForwardDone(id);
                } else {
                    SendForwardDone(id, {900});
                    if (id != "live") {
                        SendFinish(id);
                    }
                }
            }
            CHECK(scheduler_->RetractedSize() == 0u);
        };
        for (std::int32_t i = 0; i < 4; ++i) {
            run_step();
        }
        REQUIRE(scheduler_->RequestTokenSize("live") > prompt_tokens);
        for (std::int32_t i = 0; i < 80; ++i) {
            INFO(i);
            const std::string id = "pressure-" + std::to_string(i);
            Submit(RequestWithTokens(id, MakeTokens(12, 1000 + i * 32)));
            for (std::int32_t step = 0; step < 8 && scheduler_->RequestTokenSize(id) >= 0; ++step) {
                run_step();
            }
            REQUIRE(scheduler_->RequestTokenSize(id) == -1);
        }
        REQUIRE(scheduler_->GetHostCacheStats().host_evictions.lru.blocks > 0u);
        REQUIRE(scheduler_->RequestTokenSize("live") > prompt_tokens + 20);
        SendFinish("live");
        run_step();
        for (std::int32_t i = 0; i < 2; ++i) {
            const std::string id = "between-turns-" + std::to_string(i);
            Submit(RequestWithTokens(id, MakeTokens(12, 10000 + i * 32)));
            for (std::int32_t step = 0; step < 8 && scheduler_->RequestTokenSize(id) >= 0; ++step) {
                run_step();
            }
            REQUIRE(scheduler_->RequestTokenSize(id) == -1);
        }
        std::vector<std::int32_t> next = prompt;
        next.back() = 777;
        next.push_back(778);
        CHECK(Probe("next", next).prefix_tokens == (prompt_tokens - 1) / kP * kP);
        CHECK(scheduler_->AvailableLcmBlocks() == config_.device_allocator.NumUsableBlocks());
        CHECK(scheduler_->HostPoolPinnedBlocks() == 0);
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<StateCheckpointInForwardRetractionPoolSuite>,
                 "StateCheckpointInForwardRetractionPoolSuite.RetainingAnInputCannotBlockItsOwnersGeneration") {
    // The smallest pool the startup bound admits r on: its 54-token limit in
    // the full group, a tail handover and the copy-in block beside it, and
    // two slots per State group.
    pool_pages_ = 23;
    prefix_replay_tokens_ = 0;
    force_retraction_interval_ = 0;
    for (const bool host_cache : {false, true}) {
        INFO(host_cache);
        Reset(host_cache, /*decode_width=*/1);
        const Outcome out = DriveOne(RequestWithTokens("r", MakeTokens(22)), /*finish_after=*/32);
        CHECK(out.finished);
        CHECK_FALSE(out.stalled);
        CHECK(out.retractions == 0);
        ExpectEveryBlockFreeOrCacheOnly();
    }
}

TEST_CASE("InputCheckpointRetention.HoldsCompleteDependenciesAcrossTiersAndReleasesIncompleteOnes") {
    // The cached window crosses a prefix boundary. The replayable group has
    // no cached blocks and must not prevent retaining the complete input.
    for (const std::int32_t missing : {-1, 0, 4}) {
        INFO(missing);
        BlockPool device(16, {1, 1, 1, 1, 1});
        BlockPool host(16, {1, 1, 1, 1, 1});
        const std::vector<CacheGroupSpec> specs{
            {.attn_kind = AttnKind::kFull, .block_granularity = 4},
            {.attn_kind = AttnKind::kState},
            {.attn_kind = AttnKind::kState},
            {.attn_kind = AttnKind::kSlidingWindow, .sliding_window = 6, .block_granularity = 2},
            {.attn_kind = AttnKind::kSlidingWindow, .sliding_window = 6, .replayable = true, .block_granularity = 2},
        };
        auto coordinator = MakeCoordinator(specs, 4, device, false, &host, /*disk_pool=*/nullptr, nullptr, false, true,
                                           /*checkpoint_retention_requests=*/0);
        const std::vector<std::string> hashes{"first", "second"};
        const std::vector<CacheKey> keys{
            {.group_id = 1, .content_hash = ContentHash{hashes[1]}},
            {.group_id = 2, .content_hash = ContentHash{hashes[1]}},
            {.group_id = 3, .content_hash = ContentHash{hashes[0]}, .page_offset = 1},
            {.group_id = 3, .content_hash = ContentHash{hashes[1]}, .page_offset = 0},
            {.group_id = 3, .content_hash = ContentHash{hashes[1]}, .page_offset = 1},
        };
        std::vector<std::uint64_t> epochs;
        for (std::size_t i = 0; i < keys.size(); ++i) {
            if (static_cast<std::int32_t>(i) == missing) {
                epochs.push_back(0);
                continue;
            }
            BlockPool& pool = i % 2 == 0 ? device : host;
            auto blocks = pool.AcquireBlocks(keys[i].group_id, 1);
            REQUIRE(blocks.size() == 1u);
            if (&pool == &device) {
                coordinator.CacheDeviceBlock(blocks[0], keys[i], 1, CacheBoundaryKind::kEndpoint, 0);
            } else {
                coordinator.Host().CacheHostBlock(blocks[0], keys[i], std::nullopt);
            }
            epochs.push_back(coordinator.GroupPrefixIndex(keys[i].group_id)
                                 .Inspect(pool, keys[i])
                                 ->metadata.eviction.last_access_epoch);
        }
        auto retained = coordinator.RetainInputCheckpoint(hashes, 8);
        CHECK(retained.size() == (missing == -1 ? keys.size() : 0u));
        coordinator.RefreshRetainedCheckpoint(retained, /*request_access_epoch=*/0);
        for (std::size_t i = 0; i < keys.size(); ++i) {
            if (static_cast<std::int32_t>(i) == missing) {
                continue;
            }
            const BlockPool& pool = i % 2 == 0 ? device : host;
            const auto entry = coordinator.GroupPrefixIndex(keys[i].group_id).Inspect(pool, keys[i]);
            REQUIRE(entry);
            CHECK(entry->pinned == (missing == -1));
            {
                INFO("retention is not a prefix hit");
                CHECK_FALSE(entry->metadata.eviction.was_acquired);
            }
            if (missing == -1) {
                CHECK(entry->metadata.eviction.last_access_epoch > epochs[i]);
            } else {
                CHECK(entry->metadata.eviction.last_access_epoch == epochs[i]);
            }
        }
        retained.clear();
        for (std::size_t i = 0; i < keys.size(); ++i) {
            if (static_cast<std::int32_t>(i) != missing) {
                const BlockPool& pool = i % 2 == 0 ? device : host;
                CHECK_FALSE(coordinator.GroupPrefixIndex(keys[i].group_id).Inspect(pool, keys[i])->pinned);
            }
        }
    }
}

TEST_CASE("InputCheckpointRetention.RefreshPreservesSessionOwnershipAcrossTiers") {
    BlockPool device(16, {1, 1});
    BlockPool host(16, {1, 1});
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kState},
        {.attn_kind = AttnKind::kState},
    };
    auto coordinator = MakeCoordinator(specs, 4, device, false, &host, /*disk_pool=*/nullptr, nullptr, false, true,
                                       /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(2);
    const std::vector<GroupDemand> demands{
        {.table = &tables[0], .extent = StateStep{StateStep::Kind::kRotate}},
        {.table = &tables[1], .extent = StateStep{StateStep::Kind::kRotate}},
    };
    auto outcome = coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{},
                                     /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt, "session",
                                     /*cache_group_id=*/{});
    auto* admitted = std::get_if<AdmissionResult>(&outcome);
    REQUIRE(admitted != nullptr);
    const std::vector<std::string> hashes{"checkpoint"};
    const CacheKey device_key{.group_id = 0, .content_hash = ContentHash{hashes[0]}};
    const CacheKey host_key{.group_id = 1, .content_hash = ContentHash{hashes[0]}};
    {
        auto block = device.AcquireBlock(0);
        coordinator.CacheDeviceBlock(block, device_key, 0, CacheBoundaryKind::kEndpoint, admitted->access_epoch);
        auto metadata = coordinator.GroupPrefixIndex(0).Inspect(device, device_key)->metadata;
        auto host_block = host.AcquireBlock(1);
        coordinator.Host().CacheHostBlock(host_block, host_key, metadata);
    }
    auto retained = coordinator.RetainInputCheckpoint(hashes, 4);
    REQUIRE(retained.size() == 2u);
    coordinator.RefreshRetainedCheckpoint(retained, admitted->access_epoch);
    coordinator.Free(tables);
    admitted->session_access = {};
    // A retained checkpoint remains pinned until the finishing request drops
    // its hold, then the same session hint must age both cache tiers.
    CHECK(coordinator.DemoteSession("session", false) == 0u);
    retained.clear();
    CHECK(coordinator.DemoteSession("session", false) == 2u);
    CHECK(coordinator.GroupPrefixIndex(0).Inspect(device, device_key)->metadata.eviction.last_access_epoch == 0u);
    CHECK(coordinator.GroupPrefixIndex(1).Inspect(host, host_key)->metadata.eviction.last_access_epoch == 0u);
    CHECK(coordinator.DemoteSession("session", false) == 0u);
}

// A State group that defers its decode state (CacheGroupConfig::
// deferred_decode_state) keeps a decoding request's accepted records in its
// request slot, outside the live block its decode steps write in place, until
// the runtime folds them in where a plan says (ExecutionPlan::state_folds).
class StateFoldSuite : public StateCheckpointSuite {
protected:
    using Folds = std::map<std::string, std::vector<StateFold>>;

    // `snapshot_pages` 0 keeps the suite's pool, which holds any image.
    void Start(bool deferred, std::int32_t snapshot_pages, std::int32_t force_retraction_interval) {
        config_ = WithHostPackingFromDevice(MakeConfig());
        for (CacheGroupConfig& group : config_.cache_groups) {
            group.deferred_decode_state = deferred && group.attn_kind == AttnKind::kState;
        }
        if (snapshot_pages > 0) {
            config_.snapshot_allocator.total_pages = snapshot_pages;
        }
        config_.debug_force_retraction_interval = force_retraction_interval;
        scheduler_ = std::make_unique<Scheduler>(config_);
    }

    // Per deferred group, `id`'s live block (slot 1) and execution slot in
    // `plan`'s batch: what its retraction lists for the fold.
    Folds LiveBlocks(const ExecutionPlan& plan, const std::string& id) const {
        const ForwardBatch* batch = FindForwardBatch(plan);
        REQUIRE(batch != nullptr);
        const auto it = std::ranges::find(batch->request_ids, id);
        REQUIRE(it != batch->request_ids.end());
        const auto row = static_cast<std::size_t>(it - batch->request_ids.begin());
        const auto tables = batch->BlockTables();
        Folds folds;
        for (const CacheGroupConfig& group : config_.cache_groups) {
            if (group.deferred_decode_state) {
                folds[group.group_id].push_back(StateFold{
                    .page = tables.at(group.group_id).at(row).at(1),
                    .execution_slot = batch->execution_slots.at(row),
                });
            }
        }
        return folds;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<StateFoldSuite>,
                 "StateFoldSuite.ARetractionListsTheDecodingVictimsLiveBlocksToFold") {
    for (const bool deferred : {false, true}) {
        INFO("deferred=" << deferred);
        Start(deferred, /*snapshot_pages=*/0, /*force_retraction_interval=*/1);
        Submit(RequestWithTokens("r", MakeTokens(6)));
        PlanOnce();
        SendForwardDone("r", {101});
        const Folds live = LiveBlocks(PlanOnce(), "r");
        CHECK(live.size() == (deferred ? 3u : 0u));
        SendForwardDone("r", {102});
        std::optional<ExecutionPlan> retraction;
        for (int round = 0; round < 3 && scheduler_->RetractedSize() == 0; ++round) {
            retraction = PlanOnce();
        }
        REQUIRE(scheduler_->RetractedSize() == 1u);
        // The image reads these blocks; no peer is configured, and the fold
        // does not depend on one.
        CHECK(retraction->state_folds == live);
        CHECK_FALSE(retraction->state_commit_fence.has_value());
    }
}

// A snapshot pool of one usable page and no Host tier: the image the split
// plans after the publication cannot be held, so the victim is aborted, but
// its publication stands and a later prompt resumes from its endpoint. The
// plan still lists the block for the fold, which completes that endpoint.
TEST_CASE_METHOD(scheduler_test::Prepared<StateFoldSuite>,
                 "StateFoldSuite.ARefusedImageStillFoldsTheEndpointItsRetractionPublished") {
    Start(/*deferred=*/true, /*snapshot_pages=*/2, /*force_retraction_interval=*/0);
    Submit(RequestWithTokens("r", MakeTokens(6)));
    PlanOnce();
    SendForwardDone("r", {101});
    const Folds live = LiveBlocks(PlanOnce(), "r");
    REQUIRE(live.size() == 3u);
    SendForwardDone("r", {102});

    ExecutionPlan plan;
    REQUIRE(SchedulerTestAccess::RetractVictim(*scheduler_, "r", plan).has_value());
    REQUIRE(plan.aborts.size() == 1u);
    CHECK(plan.aborts.front().request_id == "r");
    CHECK(plan.state_folds == live);

    const Resume hit = Probe("hit", {1, 2, 3, 4, 5, 6, 101, 77});
    CHECK(hit.prefix_tokens == 7);
    {
        INFO("the hit reads the folded block");
        CHECK(hit.state_row.at(0) == live.at("state0").front().page);
    }
}

// "a" finishes at 9 computed tokens and publishes that endpoint; "b" extends
// the same tokens to the same point and is retracted there. b's publication
// swaps its live blocks for a's equal entries, which hold the complete state,
// so nothing is folded into them.
TEST_CASE_METHOD(scheduler_test::Prepared<StateFoldSuite>,
                 "StateFoldSuite.ABlockThePublicationSwappedForAnEqualEntryIsNotFolded") {
    Start(/*deferred=*/true, /*snapshot_pages=*/2, /*force_retraction_interval=*/0);
    Submit(RequestWithTokens("a", MakeTokens(6)));
    PlanOnce();
    for (const std::int32_t token : {101, 102, 103}) {
        SendForwardDone("a", {token});
        PlanOnce();
    }
    SendForwardDone("a", {104});
    SendFinish("a");
    PlanOnce();

    Submit(RequestWithTokens("b", {1, 2, 3, 4, 5, 6, 101, 102}));
    PlanOnce();
    SendForwardDone("b", {103});
    REQUIRE(LiveBlocks(PlanOnce(), "b").size() == 3u);
    SendForwardDone("b", {104});

    ExecutionPlan plan;
    REQUIRE(SchedulerTestAccess::RetractVictim(*scheduler_, "b", plan).has_value());
    CHECK(plan.state_folds.empty());
}

// On Role::kD with extra residents, a victim's request row can differ from its
// decode permit. Retraction folds the permit (column 3) and the same plan
// regrants that permit to the waiting request as fresh.
TEST_CASE_METHOD(scheduler_test::Prepared<StateFoldSuite>,
                 "StateFoldSuite.ADecodeRoleRetractionFoldsThePermitAndRegrantsItFresh") {
    config_ = MakeConfig();
    config_.role = Role::kD;
    config_.max_batch_size = 1;
    config_.max_resident_requests = 2;
    config_.debug_force_retraction_interval = 5;
    for (CacheGroupConfig& group : config_.cache_groups) {
        const bool stateful = group.attn_kind == AttnKind::kState;
        group.deferred_decode_state = stateful;
        group.transfer_policy = stateful ? CacheTransferPolicy::LatestSnapshot : CacheTransferPolicy::FullSuffix;
    }
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));

    Submit(RequestWithTokens("next", MakeTokens(4)));
    Submit(RequestWithTokens("victim", MakeTokens(4, 100)));
    for (const std::string id : {"next", "victim"}) {
        SendBootstrapped(id);
        REQUIRE(PlanOnce().remote_prefill.has_value());  // plans 1, 2
    }
    auto send_ready = [&](const std::string& id) {
        ExecutionEvent event;
        event.With(pd::RemotePrefillDoneEvent{id, 42});
        scheduler_->Advance(std::move(event));
    };
    send_ready("victim");
    const ExecutionPlan first = PlanOnce();  // plan 3: victim gets permit 1
    const ForwardBatch* first_batch = FindForwardBatch(first);
    REQUIRE(first_batch != nullptr);
    CHECK(first_batch->request_ids == (std::vector<std::string>{"victim"}));
    CHECK(first_batch->request_pool_indices == (std::vector<std::int32_t>{2}));
    CHECK(first_batch->execution_slots == (std::vector<std::int32_t>{1}));
    CHECK(first_batch->execution_slot_fresh == (std::vector<bool>{true}));
    SendForwardDone("victim", {43});
    const Folds live = LiveBlocks(PlanOnce(), "victim");  // plan 4
    REQUIRE(live.size() == 3u);
    SendForwardDone("victim", {44});
    send_ready("next");

    const ExecutionPlan retract = PlanOnce();  // plan 5
    CHECK(retract.state_folds == live);
    const ForwardBatch* regranted = FindForwardBatch(retract);
    REQUIRE(regranted != nullptr);
    CHECK(regranted->request_ids == (std::vector<std::string>{"next"}));
    CHECK(regranted->execution_slots == (std::vector<std::int32_t>{1}));
    CHECK(regranted->execution_slot_fresh == (std::vector<bool>{true}));
}

// A restored request's live block already holds its folded state, while its
// execution slot has not run a forward for it yet (and may still hold another
// owner's records). Retracting it before that first resumed forward must emit
// no fold.
TEST_CASE_METHOD(scheduler_test::Prepared<StateFoldSuite>,
                 "StateFoldSuite.ARestoredVictimRetractedBeforeItsFirstResumedForwardIsNotFolded") {
    Start(/*deferred=*/true, /*snapshot_pages=*/0, /*force_retraction_interval=*/1);
    Submit(RequestWithTokens("r", MakeTokens(6)));
    PlanOnce();
    SendForwardDone("r", {101});
    const Folds live = LiveBlocks(PlanOnce(), "r");
    REQUIRE(live.size() == 3u);
    SendForwardDone("r", {102});
    std::optional<ExecutionPlan> retraction;
    for (int round = 0; round < 3 && scheduler_->RetractedSize() == 0; ++round) {
        retraction = PlanOnce();
    }
    REQUIRE(scheduler_->RetractedSize() == 1u);
    CHECK(retraction->state_folds == live);
    AckImageStores(*retraction);
    const ExecutionPlan restore = PlanOnce();
    REQUIRE(FindRestore(restore) != nullptr);
    AckRestores(restore);

    ExecutionPlan before_forward;
    REQUIRE_FALSE(SchedulerTestAccess::RetractVictim(*scheduler_, "r", before_forward).has_value());
    CHECK(before_forward.state_folds.empty());
}

// ---------------------------------------------------------------------------
// Single-slot State lifecycle and graceful fallbacks:
//  * cold-start allocates only slot 1 (slot 0 stays null);
//  * non-publishing intermediate chunks evolve slot 1 in place via kRelease
//    (including with an in-forward checkpoint riding slot 2);
//  * optional chunk-end and first-decode rotations degrade cleanly to in-place
//    kRelease when no spare State block exists;
//  * a lone request on a 1-State-block pool falls back to cold start instead
//    of deadlocking when a cached checkpoint matches its prefix;
//  * optional retained_input_checkpoint holds on peer residents are dropped
//    oldest-first before failing admission.
// ---------------------------------------------------------------------------
class StateSingleSlotSuite : public StateCheckpointInForwardSuite {
protected:
    SchedulerConfig MakeTightConfig(std::int32_t total_pages, Role role, std::int32_t max_batch_size, bool in_forward) {
        // The grandparent's config on purpose: in_forward below replaces the
        // only setting StateCheckpointInForwardSuite::MakeConfig adds.
        SchedulerConfig cfg = StateCheckpointSuite::MakeConfig();  // NOLINT(bugprone-parent-virtual-call)
        cfg.role = role;
        cfg.state_checkpoint_in_forward = in_forward;
        cfg.device_allocator.total_pages = total_pages;
        cfg.max_batch_size = max_batch_size;
        cfg.max_resident_requests = max_batch_size;
        cfg.decode_input_tokens = 1;
        for (CacheGroupConfig& group : cfg.cache_groups) {
            group.total_pages = total_pages;
            if (role != Role::kFused) {
                group.transfer_policy = group.attn_kind == AttnKind::kState ? CacheTransferPolicy::LatestSnapshot
                                                                            : CacheTransferPolicy::FullSuffix;
            }
        }
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<StateSingleSlotSuite>,
                 "StateSingleSlotSuite.ColdStartAllocatesOneStateSlotAndIntermediateChunksEvolveInPlace") {
    config_ = MakeTightConfig(/*total_pages=*/257, Role::kFused, /*max_batch_size=*/2, /*in_forward=*/false);
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));

    const std::int32_t empty_before = scheduler_->EmptyLcmBlocks();
    const std::vector<std::int32_t> first_prompt = MakeTokens(20);
    Submit(RequestSpec{.request_id = "cold", .tokens = first_prompt, .max_new_tokens = 4});
    const std::vector<Chunk> cold_chunks = RunPrefill("cold", 20);
    REQUIRE(cold_chunks.size() == 3u);

    // Cold-start first chunk: slot 0 is null, slot 1 is freshly allocated and
    // zeroed; 6 KV pages (20 + 4) + 3 State live blocks = 9 total blocks.
    const std::int32_t live = cold_chunks[0].state_rows[0].at(1);
    CHECK(cold_chunks[0].state_rows[0] == (std::vector<std::int32_t>{0, live}));
    CHECK(live > 0);
    CHECK(cold_chunks[0].zeroed_state0 == (std::vector<std::int32_t>{live}));
    CHECK(empty_before - scheduler_->EmptyLcmBlocks() == 6 + 3);

    // Non-publishing intermediate chunks keep slot 0 null and evolve slot 1 in place.
    for (std::size_t i = 1; i < cold_chunks.size(); ++i) {
        {
            INFO("chunk " << i);
            CHECK(cold_chunks[i].state_rows[0] == (std::vector<std::int32_t>{0, live}));
        }
        {
            INFO("chunk " << i);
            CHECK(cold_chunks[i].zeroed_state0.empty());
        }
    }
    SendFinish("cold");
    AckWriteBacks(PlanOnce());

    // A prefix-hit request starts with [cached_checkpoint, fresh_live] on chunk 0,
    // then releases slot 0 on chunk 1 while keeping slot 1 in place.
    const std::vector<std::int32_t> extended = MakeTokens(36);
    Submit(RequestSpec{.request_id = "hit", .tokens = extended, .max_new_tokens = 4});
    const std::vector<Chunk> hit_chunks = RunPrefill("hit", 36);
    REQUIRE(hit_chunks.size() == 2u);
    CHECK(hit_chunks[0].prefix_tokens == 20);
    {
        INFO("reads cold's published checkpoint");
        CHECK(hit_chunks[0].state_rows[0].at(0) == live);
    }
    const std::int32_t hit_live = hit_chunks[0].state_rows[0].at(1);
    CHECK(hit_live > 0);
    CHECK(hit_live != live);
    CHECK(hit_chunks[0].zeroed_state0 == (std::vector<std::int32_t>{hit_live}));
    {
        INFO("chunk 1 releases slot 0 and evolves slot 1 in place");
        CHECK(hit_chunks[1].state_rows[0] == (std::vector<std::int32_t>{0, hit_live}));
    }
    CHECK(hit_chunks[1].zeroed_state0.empty());
    SendFinish("hit");
    AckWriteBacks(PlanOnce());
}

TEST_CASE_METHOD(scheduler_test::Prepared<StateSingleSlotSuite>,
                 "StateSingleSlotSuite.InForwardCheckpointRidesInPlaceIntermediateChunk") {
    config_ = MakeTightConfig(/*total_pages=*/257, Role::kFused, /*max_batch_size=*/2, /*in_forward=*/true);
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));

    const std::vector<std::int32_t> tokens = MakeTokens(22);
    Submit(RequestSpec{.request_id = "r", .tokens = tokens, .max_new_tokens = 4});
    const std::vector<Chunk> chunks = RunPrefill("r", 22);
    REQUIRE(chunks.size() == 3u);
    const std::int32_t live = chunks[0].state_rows[0].at(1);
    CHECK(chunks[0].state_rows[0] == (std::vector<std::int32_t>{0, live}));
    CHECK(chunks[1].state_rows[0] == (std::vector<std::int32_t>{0, live}));
    // Chunk 2 [16, 22) spans boundary 20 on an in-place kRelease step and
    // materializes the checkpoint into slot 2 without rotating slot 1.
    REQUIRE(chunks[2].state_rows[0].size() == 3u);
    CHECK(chunks[2].state_rows[0].at(0) == 0);
    CHECK(chunks[2].state_rows[0].at(1) == live);
    const std::int32_t checkpoint = chunks[2].state_rows[0].at(2);
    CHECK(checkpoint > 0);
    CHECK(checkpoint != live);
    CHECK(chunks[2].checkpoint_len == 4);
    CHECK(chunks[2].zeroed_state0 == (std::vector<std::int32_t>{checkpoint}));
    SendFinish("r");
    AckWriteBacks(PlanOnce());

    const Resume resumed = Probe("next", tokens);
    CHECK(resumed.prefix_tokens == 20);
    CHECK(resumed.state_row.at(0) == checkpoint);
}

TEST_CASE_METHOD(scheduler_test::Prepared<StateSingleSlotSuite>,
                 "StateSingleSlotSuite.ChunkEndRotationDegradesToInPlaceWhenNoSpareStateBlockExists") {
    // 14 usable blocks:
    //  * earlier (12 tokens) caches 3 KV + 3 State = 6 blocks (evictable).
    //  * peer (4 tokens, max_new=2 -> 2 KV + 3 live State = 5 blocks) runs
    //    ahead of holder in the same prefill batch.
    //  * holder (20 tokens, max_new=1 -> 6 KV + 3 live State = 9 blocks) cuts
    //    its first chunk at junction 8, filling all 5 + 9 = 14 usable blocks
    //    (0 spare State blocks).
    // On the next mixed batch, holder's chunk 1 [8, 20) starts at junction 8:
    // kRotate cannot acquire 3 State blocks, so it degrades cleanly to in-place
    // kRelease and finishes without stalling or retracting.
    config_ = MakeTightConfig(/*total_pages=*/15, Role::kFused, /*max_batch_size=*/2, /*in_forward=*/false);
    config_.max_scheduled_tokens = 13;
    config_.enable_mixed_prefill_decode = true;
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));

    const std::vector<std::int32_t> earlier = MakeTokens(12, 100);
    Submit(RequestSpec{.request_id = "earlier", .tokens = earlier, .max_new_tokens = 1});
    RunPrefill("earlier", 12);
    SendFinish("earlier");
    AckWriteBacks(PlanOnce());

    // holder shares earlier's first 8 tokens (junction at 8) and diverges at 8.
    std::vector<std::int32_t> holder(earlier.begin(), earlier.begin() + 8);
    for (std::int32_t i = 0; i < 12; ++i) {
        holder.push_back(500 + i);
    }
    Submit(RequestSpec{.request_id = "peer", .tokens = MakeTokens(4, 900), .max_new_tokens = 2});
    Submit(RequestSpec{.request_id = "holder", .tokens = holder, .max_new_tokens = 1});

    const ExecutionPlan p0 = PlanOnce();
    const ForwardBatch* b0 = FindForwardBatch(p0);
    REQUIRE(b0 != nullptr);
    REQUIRE(b0->request_ids == (std::vector<std::string>{"peer", "holder"}));
    {
        INFO("holder cut at junction 8");
        CHECK(b0->input_lengths == (std::vector<std::int32_t>{4, 8}));
    }
    const std::int32_t holder_live = StateRow(*b0, "state0", "holder").at(1);
    CHECK(StateRow(*b0, "state0", "holder") == (std::vector<std::int32_t>{0, holder_live}));
    {
        INFO("both active requests fill every usable block");
        CHECK(scheduler_->EmptyLcmBlocks() == 0);
    }
    AckWriteBacks(p0);
    SendForwardDone("peer", {901});
    SendForwardDone("holder");

    // Next plan: holder [8, 20) starts at junction 8 with 0 spare State blocks;
    // it degrades from kRotate to in-place kRelease instead of stalling.
    const ExecutionPlan p1 = PlanOnce();
    {
        INFO("no retraction needed");
        CHECK(FindSnapshotStore(p1) == nullptr);
    }
    const ForwardBatch* b1 = FindForwardBatch(p1);
    REQUIRE(b1 != nullptr);
    const auto holder_it = std::ranges::find(b1->request_ids, "holder");
    REQUIRE(holder_it != b1->request_ids.end());
    const auto holder_row = static_cast<std::size_t>(holder_it - b1->request_ids.begin());
    CHECK(b1->extend_prefix_lens[holder_row] == 8);
    CHECK(b1->input_lengths[holder_row] == 12);
    {
        INFO("junction rotation degraded to in-place kRelease");
        CHECK(StateRow(*b1, "state0", "holder") == (std::vector<std::int32_t>{0, holder_live}));
    }
    CHECK(p1.pages_to_zero.at("state0").empty());
    AckWriteBacks(p1);
    SendForwardDone("holder", {902});
    SendForwardDone("peer", {903});
    SendFinish("holder");
    SendFinish("peer");
    AckWriteBacks(PlanOnce());
    CHECK(scheduler_->AvailableLcmBlocks() == config_.device_allocator.NumUsableBlocks());
}

TEST_CASE_METHOD(scheduler_test::Prepared<StateSingleSlotSuite>,
                 "StateSingleSlotSuite.FirstDecodeDegradesToInPlaceWhenConcurrentRequestsFillStateSlots") {
    // Two unaligned 6-token prompts (max_new=2 -> 2 KV pages + 1 prompt-end
    // copy-in block + 3 live State blocks = 6 blocks each, 12 total).
    //  * extra_state == 0 (12 usable blocks, pure 1x State): both requests
    //    prefill concurrently, both degrade first_decode from kRotate to
    //    in-place kRelease, skip prompt-end publication, release their unused
    //    copy-in blocks, and finish decoding without deadlock or retraction.
    //  * extra_state == 3 (15 usable blocks, 1 spare State slot per group):
    //    the first request rotates and publishes its prompt end while the
    //    second degrades to in-place.
    for (const std::int32_t extra_state : {0, 3}) {
        INFO("extra_state=" << extra_state);
        config_ =
            MakeTightConfig(/*total_pages=*/13 + extra_state, Role::kFused, /*max_batch_size=*/2, /*in_forward=*/false);
        config_.max_scheduled_tokens = 16;
        scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));

        Submit(RequestSpec{.request_id = "r1", .tokens = MakeTokens(6, 100), .max_new_tokens = 2});
        Submit(RequestSpec{.request_id = "r2", .tokens = MakeTokens(6, 200), .max_new_tokens = 2});

        const ExecutionPlan prefill = PlanOnce();
        const ForwardBatch* pb = FindForwardBatch(prefill);
        REQUIRE(pb != nullptr);
        {
            INFO("pure 1x State capacity admits both requests concurrently");
            REQUIRE(pb->request_ids == (std::vector<std::string>{"r1", "r2"}));
        }
        const std::int32_t r1_live = StateRow(*pb, "state0", "r1").at(1);
        const std::int32_t r2_live = StateRow(*pb, "state0", "r2").at(1);
        {
            INFO("one reserved prompt-end copy-in block per request");
            CHECK(HeldOutsideTables() == 2);
        }
        AckWriteBacks(prefill);
        SendForwardDone("r1", {901});
        SendForwardDone("r2", {902});

        const ExecutionPlan d1 = PlanOnce();
        {
            INFO("no retraction");
            CHECK(FindSnapshotStore(d1) == nullptr);
        }
        const ForwardBatch* db1 = FindForwardBatch(d1);
        REQUIRE(db1 != nullptr);
        REQUIRE(db1->request_ids == (std::vector<std::string>{"r1", "r2"}));
        if (extra_state == 0) {
            CHECK(StateRow(*db1, "state0", "r1") == (std::vector<std::int32_t>{0, r1_live}));
            CHECK(StateRow(*db1, "state0", "r2") == (std::vector<std::int32_t>{0, r2_live}));
            {
                INFO("no prompt-end tail published");
                CHECK(d1.pages_to_copy.at("full").empty());
            }
            CHECK(scheduler_->TailEntries() == 0u);
        } else {
            {
                INFO("r1 rotated into the spare State block");
                CHECK(StateRow(*db1, "state0", "r1").at(0) == r1_live);
            }
            CHECK(StateRow(*db1, "state0", "r1").at(1) != r1_live);
            {
                INFO("r2 degraded cleanly after r1 took the spare State block");
                CHECK(StateRow(*db1, "state0", "r2") == (std::vector<std::int32_t>{0, r2_live}));
            }
            CHECK(d1.pages_to_copy.at("full").size() == 1u);
            CHECK(scheduler_->TailEntries() == 1u);
        }
        {
            INFO("unused copy-in blocks were released immediately");
            CHECK(HeldOutsideTables() == 0);
        }
        AckWriteBacks(d1);
        SendForwardDone("r1", {903});
        SendForwardDone("r2", {904});

        // Second decode continues cleanly in place for both requests.
        const std::int32_t r1_d1_live = StateRow(*db1, "state0", "r1").at(1);
        const ExecutionPlan d2 = PlanOnce();
        const ForwardBatch* db2 = FindForwardBatch(d2);
        REQUIRE(db2 != nullptr);
        REQUIRE(db2->request_ids == (std::vector<std::string>{"r1", "r2"}));
        CHECK(StateRow(*db2, "state0", "r1") == (std::vector<std::int32_t>{0, r1_d1_live}));
        CHECK(StateRow(*db2, "state0", "r2") == (std::vector<std::int32_t>{0, r2_live}));
        AckWriteBacks(d2);
        SendForwardDone("r1", {905});
        SendForwardDone("r2", {906});
        SendFinish("r1");
        SendFinish("r2");
        AckWriteBacks(PlanOnce());
        CHECK(scheduler_->AvailableLcmBlocks() == config_.device_allocator.NumUsableBlocks());
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<StateSingleSlotSuite>,
                 "StateSingleSlotSuite.LoneRequestOnOneStateBlockPoolFallsBackToColdStartOnPrefixHit") {
    // Fused role on the smallest pool that admits a 16-token request (12
    // prompt + 4 budget = 16 -> 4 KV + 1 handover + 1 copy-in + 3 State = 9
    // usable blocks, total_pages = 10). After r1 finishes, its cached prompt
    // takes 4 KV + 3 State = 7 blocks; r2 matches r1's checkpoint (which would
    // need 4 KV + 6 State = 10 > 9 usable blocks), so lone cold-start fallback
    // evicts r1's checkpoint and admits r2 at prefix 0.
    {
        config_ = MakeTightConfig(/*total_pages=*/10, Role::kFused, /*max_batch_size=*/1, /*in_forward=*/false);
        config_.max_scheduled_tokens = 16;
        scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
        REQUIRE(scheduler_->MaxSingleRequestTokens() >= 16);

        const std::vector<std::int32_t> p1 = MakeTokens(12);
        Submit(RequestSpec{.request_id = "r1", .tokens = p1, .max_new_tokens = 4});
        const ExecutionPlan p1_plan = PlanOnce();
        REQUIRE(FindForwardBatch(p1_plan) != nullptr);
        AckWriteBacks(p1_plan);
        SendForwardDone("r1", {901});
        SendFinish("r1");
        AckWriteBacks(PlanOnce());

        std::vector<std::int32_t> p2 = p1;
        p2.push_back(77);
        Submit(RequestSpec{.request_id = "r2", .tokens = p2, .max_new_tokens = 3});
        // The one-token early estimate must not authorize a cold 13-token
        // prefill after the prefix-hit admission falls back to cold start.
        const auto early = scheduler_->NextExecutionPlan(
            {.allow_prefill = true, .apply_prefill_watermark = true, .max_early_tokens = 1});
        CHECK(early.aborts.empty());
        const ForwardBatch* early_batch = FindForwardBatch(early);
        CHECK((early_batch == nullptr || early_batch->request_ids.empty()));
        AckWriteBacks(early);

        const ExecutionPlan p2_plan = PlanOnce();
        CHECK(p2_plan.aborts.empty());
        const ForwardBatch* b2 = FindForwardBatch(p2_plan);
        REQUIRE(b2 != nullptr);
        REQUIRE(b2->request_ids == std::vector<std::string>{"r2"});
        {
            INFO("fell back to cold start");
            CHECK(b2->extend_prefix_lens == std::vector<std::int32_t>{0});
        }
        CHECK(StateRow(*b2, "state0", "r2").at(0) == 0);
        CHECK(StateRow(*b2, "state0", "r2").at(1) > 0);
        AckWriteBacks(p2_plan);
        SendForwardDone("r2", {902});
        SendFinish("r2");
        AckWriteBacks(PlanOnce());
        CHECK(scheduler_->AvailableLcmBlocks() == config_.device_allocator.NumUsableBlocks());
    }

    // D role on the smallest pool that admits a 12-token request (8 prompt +
    // 4 budget = 12 -> 3 KV + 3 State = 6 usable blocks, total_pages = 7).
    // r1 lands, decodes, and finishes, caching its prompt-end checkpoint at 8.
    // r2 sends the same 8-token prompt (matching state_at_prompt_end, which
    // would need 3 KV + 6 State = 9 > 6 usable blocks): lone cold-start
    // fallback evicts r1's checkpoint and lands r2 with slot 0 == 0 and no
    // state copy.
    {
        config_ = MakeTightConfig(/*total_pages=*/7, Role::kD, /*max_batch_size=*/1, /*in_forward=*/false);
        config_.max_scheduled_tokens = 16;
        scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
        REQUIRE(scheduler_->MaxSingleRequestTokens() >= 12);

        const std::vector<std::int32_t> prompt = MakeTokens(8);
        Submit(RequestSpec{.request_id = "d1", .tokens = prompt, .max_new_tokens = 4});
        SendBootstrapped("d1");
        const ExecutionPlan land1 = PlanOnce();
        REQUIRE(land1.remote_prefill.has_value());
        ExecutionEvent ready1;
        ready1.With(pd::RemotePrefillDoneEvent{"d1", 901});
        scheduler_->Advance(std::move(ready1));
        REQUIRE(FindForwardBatch(PlanOnce()) != nullptr);
        SendForwardDone("d1", {902});
        SendFinish("d1");
        PlanOnce();

        Submit(RequestSpec{.request_id = "d2", .tokens = prompt, .max_new_tokens = 4});
        SendBootstrapped("d2");
        const ExecutionPlan land2 = PlanOnce();
        CHECK(land2.aborts.empty());
        REQUIRE(land2.remote_prefill.has_value());
        {
            INFO("cold-start fallback omits the cached prompt-end state input");
            CHECK(StateRow(*land2.remote_prefill, "state0", "d2").at(0) == 0);
        }
        CHECK(StateRow(*land2.remote_prefill, "state0", "d2").at(1) > 0);
        CHECK(land2.pages_to_copy.at("state0").empty());
        ExecutionEvent ready2;
        ready2.With(pd::RemotePrefillDoneEvent{"d2", 903});
        scheduler_->Advance(std::move(ready2));
        REQUIRE(FindForwardBatch(PlanOnce()) != nullptr);
        SendForwardDone("d2", {904});
        SendFinish("d2");
        PlanOnce();
        CHECK(scheduler_->AvailableLcmBlocks() == config_.device_allocator.NumUsableBlocks());
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<StateSingleSlotSuite>,
                 "StateSingleSlotSuite.EarlyColdPromptDoesNotAbortAfterNoProgressStall") {
    config_ = MakeTightConfig(/*total_pages=*/10, Role::kFused, /*max_batch_size=*/1, /*in_forward=*/true);
    config_.max_scheduled_tokens = 16;
    for (CacheGroupConfig& group : config_.cache_groups) {
        if (group.attn_kind == AttnKind::kState) {
            group.checkpoint_granularity = 4;
        }
    }
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));

    Submit(RequestSpec{.request_id = "r1", .admission_id = 1, .tokens = MakeTokens(13), .max_new_tokens = 3});
    REQUIRE(scheduler_->SoleLocalPrefill(13, true) == 1u);
    for (std::int64_t i = 0; i < Scheduler::kNoProgressAbortPlans - 1; ++i) {
        const auto closed = scheduler_->NextExecutionPlan({.allow_prefill = false, .apply_prefill_watermark = true});
        INFO("closed plan " << i);
        CHECK(closed.aborts.empty());
        AckWriteBacks(closed);
    }

    const auto early =
        scheduler_->NextExecutionPlan({.allow_prefill = true, .apply_prefill_watermark = true, .max_early_tokens = 13});
    CHECK(early.aborts.empty());
    const ForwardBatch* early_batch = FindForwardBatch(early);
    CHECK((early_batch == nullptr || early_batch->request_ids.empty()));
    AckWriteBacks(early);

    const auto regular = PlanOnce();
    CHECK(regular.aborts.empty());
    const ForwardBatch* regular_batch = FindForwardBatch(regular);
    REQUIRE(regular_batch != nullptr);
    CHECK(regular_batch->request_ids == (std::vector<std::string>{"r1"}));
}

TEST_CASE_METHOD(scheduler_test::Prepared<StateSingleSlotSuite>,
                 "StateSingleSlotSuite.LoneColdStartFallbackClearsHostPrefixStatsAndSkipsLoadBack") {
    // Fused role on a 1-State-block pool (9 usable Device blocks) with Host L2
    // enabled. r1 warms both tiers, then Device L1 is cleared so r2 matches
    // r1's 12-token prefix purely on Host L2 (which would need 4 KV + 6 State
    // = 10 > 9 usable blocks). Lone cold-start fallback must admit r2 at
    // prefix 0 without emitting a LoadBackBatch or charging Host/Device hit
    // stats from the discarded probe.
    config_ = MakeTightConfig(/*total_pages=*/10, Role::kFused, /*max_batch_size=*/1, /*in_forward=*/false);
    config_.max_scheduled_tokens = 16;
    config_.disable_l2_cache = false;
    config_.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
    config_.host_allocator.total_pages = 20;
    config_.enable_kv_cache_events = true;
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
    REQUIRE(scheduler_->MaxSingleRequestTokens() >= 16);

    const std::vector<std::int32_t> p1 = MakeTokens(12, 300);
    Submit(RequestSpec{.request_id = "r1", .tokens = p1, .max_new_tokens = 4});
    const ExecutionPlan p1_plan = PlanOnce();
    REQUIRE(FindForwardBatch(p1_plan) != nullptr);
    AckWriteBacks(p1_plan);
    SendForwardDone("r1", {901});
    SendFinish("r1");
    AckWriteBacks(PlanOnce());
    REQUIRE(scheduler_->HostPoolCachedBlocks() > 0);
    REQUIRE(scheduler_->ClearL1Cache());

    const PrefixHitStats hits_before = scheduler_->GetHostCacheStats().prefix_hits;
    std::vector<std::int32_t> p2 = p1;
    p2.push_back(77);
    Submit(RequestSpec{.request_id = "r2", .tokens = p2, .max_new_tokens = 3});
    const ExecutionPlan p2_plan = PlanOnce();
    CHECK(p2_plan.aborts.empty());
    {
        INFO("cold-start fallback must not emit a Host load-back from the discarded probe");
        CHECK(ExtractCacheOpsOfKind<LoadBackBatch>(p2_plan).empty());
    }
    const ForwardBatch* b2 = FindForwardBatch(p2_plan);
    REQUIRE(b2 != nullptr);
    REQUIRE(b2->request_ids == std::vector<std::string>{"r2"});
    CHECK(b2->extend_prefix_lens == std::vector<std::int32_t>{0});
    CHECK(b2->input_lengths == std::vector<std::int32_t>{static_cast<std::int32_t>(p2.size())});
    CHECK(StateRow(*b2, "state0", "r2").at(0) == 0);
    CHECK(StateRow(*b2, "state0", "r2").at(1) > 0);

    const PrefixHitStats hits_after = scheduler_->GetHostCacheStats().prefix_hits;
    CHECK(hits_after.prompt_tokens - hits_before.prompt_tokens == p2.size());
    CHECK(hits_after.device_hit_tokens == hits_before.device_hit_tokens);
    CHECK(hits_after.host_hit_tokens == hits_before.host_hit_tokens);
    CHECK(hits_after.host_gain_tokens == hits_before.host_gain_tokens);
    CHECK(hits_after.unresumable_kv_tokens == hits_before.unresumable_kv_tokens);

    AckWriteBacks(p2_plan);
    SendForwardDone("r2", {902});
    SendFinish("r2");
    AckWriteBacks(PlanOnce());
    CHECK(scheduler_->AvailableLcmBlocks() == config_.device_allocator.NumUsableBlocks());
}

TEST_CASE_METHOD(scheduler_test::Prepared<StateSingleSlotSuite>,
                 "StateSingleSlotSuite.PeerHoldsUnpinnedForRetryRestoreSurvivorsAfterFailedAdmission") {
    // Two decoding residents r1 (older access_epoch) and r2 (newer), each with
    // a 22-token prompt and an optional retained_input_checkpoint at 20 (3
    // State blocks each). By the time r3 arrives on the mixed batch, r1 (8 KV
    // + 3 live + 3 retained = 14) and r2 (7 KV + 3 live + 3 retained = 13)
    // occupy 27 of 29 usable blocks (2 free). r3 (4 tokens, max_new=1 -> 2 KV
    // + 3 live State = 5 blocks > 2 free) needs 3 blocks: the retry admission
    // unpins both peer holds, evicts r1's (oldest) checkpoint (3 blocks ->
    // 2 + 3 = 5) and admits r3; the guard restores r2's surviving hold, while
    // r1's is lost with its checkpoint.
    config_ = MakeTightConfig(/*total_pages=*/30, Role::kFused, /*max_batch_size=*/3, /*in_forward=*/true);
    config_.enable_mixed_prefill_decode = true;
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));

    const std::vector<std::int32_t> p1 = MakeTokens(22, 100);
    const std::vector<std::int32_t> p2 = MakeTokens(22, 500);
    for (const auto& [id, tokens] : {std::pair{"r1", p1}, std::pair{"r2", p2}}) {
        Submit(RequestSpec{.request_id = id, .tokens = tokens, .max_new_tokens = 2});
        std::int32_t computed = 0;
        for (int round = 0; round < 8 && computed < 22; ++round) {
            const ExecutionPlan plan = PlanOnce();
            const ForwardBatch* batch = FindForwardBatch(plan);
            REQUIRE(batch != nullptr);
            AckWriteBacks(plan);
            for (std::size_t row = 0; row < batch->request_ids.size(); ++row) {
                const std::string& rid = batch->request_ids[row];
                if (rid == id) {
                    computed = batch->extend_prefix_lens[row] + batch->input_lengths[row];
                    SendForwardDone(rid, computed == 22 ? std::vector<std::int32_t>{900} : std::vector<std::int32_t>{});
                } else {
                    SendForwardDone(rid, {901});
                }
            }
        }
        // First decode publishes the in-forward checkpoint at 20 and retains
        // it as an optional retained_input_checkpoint.
        const ExecutionPlan decode = PlanOnce();
        const ForwardBatch* db = FindForwardBatch(decode);
        REQUIRE(db != nullptr);
        AckWriteBacks(decode);
        for (const std::string& rid : db->request_ids) {
            SendForwardDone(rid, {902});
        }
    }
    {
        INFO("r1 and r2 each hold their 3-block retained checkpoint");
        CHECK(HeldOutsideTables() == 6);
    }

    Submit(RequestSpec{.request_id = "r3", .tokens = MakeTokens(4, 900), .max_new_tokens = 1});
    const ExecutionPlan mixed = PlanOnce();
    {
        INFO("no retraction");
        CHECK(FindSnapshotStore(mixed) == nullptr);
    }
    const ForwardBatch* mb = FindForwardBatch(mixed);
    REQUIRE(mb != nullptr);
    {
        INFO("r3 admitted");
        CHECK(std::ranges::find(mb->request_ids, "r3") != mb->request_ids.end());
    }
    {
        INFO("r2's hold was restored; only r1's was lost");
        CHECK(HeldOutsideTables() == 3);
    }
    {
        INFO("only r1's checkpoint at 20 was evicted");
        CHECK(scheduler_->GetHostCacheStats().device_evictions.admission.blocks == 3u);
    }
    AckWriteBacks(mixed);
    for (const std::string& rid : mb->request_ids) {
        SendForwardDone(rid, {903});
    }
    for (const std::string rid : {"r1", "r2", "r3"}) {
        SendFinish(rid);
    }
    AckWriteBacks(PlanOnce());

    {
        INFO("r2's newer checkpoint survived on Device");
        CHECK(Probe("p2-check", p2).prefix_tokens == 20);
    }
    {
        INFO("r1's older checkpoint was evicted");
        CHECK(Probe("p1-check", p1).prefix_tokens == 0);
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<StateSingleSlotSuite>,
                 "StateSingleSlotSuite.EarlyPrefixHitColdFallbackWaitsOnlyForInteriorCheckpoint") {
    for (const bool in_forward : {true, false}) {
        INFO("in_forward=" << in_forward);
        config_ = MakeTightConfig(/*total_pages=*/10, Role::kFused, /*max_batch_size=*/1, in_forward);
        config_.max_scheduled_tokens = 16;
        if (in_forward) {
            for (CacheGroupConfig& group : config_.cache_groups) {
                if (group.attn_kind == AttnKind::kState) {
                    group.checkpoint_granularity = 4;
                }
            }
        }
        scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));

        // The cached prompt must reach its completion boundary before the
        // longer request probes the prefix. In-forward checkpoints may take
        // more than one scheduler turn.
        const std::vector<std::int32_t> cached_prompt = MakeTokens(12);
        Submit(RequestSpec{.request_id = "r1", .tokens = cached_prompt, .max_new_tokens = 4});
        const std::vector<Chunk> cached_chunks = RunPrefill("r1", 12);
        REQUIRE_FALSE(cached_chunks.empty());
        SendFinish("r1");
        AckWriteBacks(PlanOnce());

        std::vector<std::int32_t> longer_prompt = cached_prompt;
        longer_prompt.push_back(77);
        Submit(RequestSpec{.request_id = "r2", .tokens = longer_prompt, .max_new_tokens = 3});
        const ExecutionPlan early = scheduler_->NextExecutionPlan(
            {.allow_prefill = true, .apply_prefill_watermark = true, .max_early_tokens = 13});
        REQUIRE(early.aborts.empty());
        const ForwardBatch* early_batch = FindForwardBatch(early);
        if (in_forward) {
            CHECK((early_batch == nullptr || early_batch->request_ids.empty()));
        } else {
            REQUIRE(early_batch != nullptr);
            REQUIRE(early_batch->request_ids == std::vector<std::string>{"r2"});
            CHECK(early_batch->extend_prefix_lens == std::vector<std::int32_t>{0});
        }
        AckWriteBacks(early);

        if (!in_forward) {
            SendForwardDone("r2", {902});
            SendFinish("r2");
            AckWriteBacks(PlanOnce());
            continue;
        }

        // The early vote waits at the interior checkpoint. The regular window
        // then cold-starts r2. Bound retries so an abort or missing row fails
        // the test immediately instead of looping on empty plans.
        ExecutionPlan plan = PlanOnce();
        bool complete = false;
        for (int round = 0; round < 4 && !complete; ++round) {
            REQUIRE(plan.aborts.empty());
            const ForwardBatch* batch = FindForwardBatch(plan);
            REQUIRE(batch != nullptr);
            REQUIRE(batch->request_ids == std::vector<std::string>{"r2"});
            if (round == 0) {
                CHECK(batch->extend_prefix_lens == std::vector<std::int32_t>{0});
            }
            complete = batch->extend_prefix_lens.at(0) + batch->input_lengths.at(0) >= batch->prefill_lengths.at(0);
            AckWriteBacks(plan);
            SendForwardDone("r2", complete ? std::vector<std::int32_t>{902} : std::vector<std::int32_t>{});
            if (complete) {
                SendFinish("r2");
                break;
            }
            plan = PlanOnce();
        }
        REQUIRE(complete);
        AckWriteBacks(PlanOnce());
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<StateSingleSlotSuite>,
                 "StateSingleSlotSuite.LoneColdStartFallbackWaitsWhilePinnedStoreIsInFlight") {
    // P role on 10 usable blocks with WriteThrough L2 and 4-token chunks.
    // r0 (4 tokens) finishes and leaves a pinned WriteThrough store holding 4
    // Device blocks (1 KV + 3 State). r1 (8 tokens) then runs in the remaining
    // 6 blocks, finishes, and ACKs its write-back, caching 5 blocks (2 KV + 3
    // State). When r2 (r1 + 1 token, matching 8 tokens) arrives alone while r0's
    // store is still pinned:
    //  * r2's hit admission needs 9 blocks (5 hit + 1 KV + 3 live) > 6 unpinned;
    //  * a cold-start chunk 1 would fit in 4 blocks (1 KV + 3 live <= 6),
    //    so without the quiescence gate the fallback would wrongly discard r2's
    //    8-token hit.
    // With the gate, r2 waits while r0's pinned store is in flight and admits
    // with its full 8-token hit once the store ACKs.
    config_ = MakeTightConfig(/*total_pages=*/11, Role::kP, /*max_batch_size=*/1, /*in_forward=*/false);
    config_.max_scheduled_tokens = 4;
    config_.disable_l2_cache = false;
    config_.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
    config_.host_allocator.total_pages = 20;
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));

    const auto run_p_request = [&](const std::string& id, const std::vector<std::int32_t>& tokens,
                                   bool ack_write_backs) -> std::vector<ExecutionPlan> {
        std::vector<ExecutionPlan> unacked;
        Submit(RequestSpec{.request_id = id, .tokens = tokens, .max_new_tokens = 1});
        SendBootstrapped(id);
        std::int32_t computed = 0;
        for (int round = 0; round < 8 && computed < static_cast<std::int32_t>(tokens.size()); ++round) {
            const ExecutionPlan plan = PlanOnce();
            const ForwardBatch* batch = FindForwardBatch(plan);
            CHECK(batch != nullptr);
            if (batch == nullptr) {
                return unacked;
            }
            computed = batch->extend_prefix_lens.at(0) + batch->input_lengths.at(0);
            if (ack_write_backs) {
                AckWriteBacks(plan);
            } else {
                unacked.push_back(plan);
            }
            SendForwardDone(id, computed == static_cast<std::int32_t>(tokens.size()) ? std::vector<std::int32_t>{900}
                                                                                     : std::vector<std::int32_t>{});
        }
        const ExecutionPlan handoff = PlanOnce();
        CHECK(handoff.remote_decode.has_value());
        if (ack_write_backs) {
            AckWriteBacks(handoff);
        } else {
            unacked.push_back(handoff);
        }
        ExecutionEvent pd_done;
        pd_done.With(pd::SucceededEvent{id});
        scheduler_->Advance(std::move(pd_done));
        const ExecutionPlan post = PlanOnce();
        if (ack_write_backs) {
            AckWriteBacks(post);
        } else {
            unacked.push_back(post);
        }
        return unacked;
    };

    const std::vector<ExecutionPlan> r0_unacked = run_p_request("r0", MakeTokens(4, 500), /*ack_write_backs=*/false);
    {
        INFO("r0 left a pinned WriteThrough store in flight");
        REQUIRE(std::ranges::any_of(
            r0_unacked, [](const ExecutionPlan& p) { return !ExtractCacheOpsOfKind<WriteBackBatch>(p).empty(); }));
    }

    const std::vector<std::int32_t> p1 = MakeTokens(8, 100);
    run_p_request("r1", p1, /*ack_write_backs=*/true);

    std::vector<std::int32_t> p2 = p1;
    p2.push_back(77);
    Submit(RequestSpec{.request_id = "r2", .tokens = p2, .max_new_tokens = 1});
    SendBootstrapped("r2");

    const ExecutionPlan while_pinned = PlanOnce();
    const ForwardBatch* blocked_batch = FindForwardBatch(while_pinned);
    {
        INFO("lone cold-start fallback must wait while a pinned store is in flight");
        CHECK((blocked_batch == nullptr || blocked_batch->empty()));
    }

    for (const ExecutionPlan& plan : r0_unacked) {
        AckWriteBacks(plan);
    }

    const ExecutionPlan after_ack = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(after_ack);
    REQUIRE(batch != nullptr);
    REQUIRE(batch->request_ids == std::vector<std::string>{"r2"});
    {
        INFO("r2 kept its full 8-token prefix hit once the pinned store ACKed");
        CHECK(batch->extend_prefix_lens == std::vector<std::int32_t>{8});
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<StateSingleSlotSuite>,
                 "StateSingleSlotSuite.QueuedAdmissionFailurePreservesPeerRetainedInputCheckpoints") {
    // Two decoding residents r1 and r2 each hold a 3-block optional
    // retained_input_checkpoint (6 held blocks, 2 free blocks). A queued prompt
    // r3 needing more blocks than free + all peer holds fails admission and
    // must leave both peers' optional holds intact.
    config_ = MakeTightConfig(/*total_pages=*/30, Role::kFused, /*max_batch_size=*/3, /*in_forward=*/true);
    config_.enable_mixed_prefill_decode = true;
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));

    const std::vector<std::int32_t> p1 = MakeTokens(22, 100);
    const std::vector<std::int32_t> p2 = MakeTokens(22, 500);
    for (const auto& [id, tokens] : {std::pair{"r1", p1}, std::pair{"r2", p2}}) {
        Submit(RequestSpec{.request_id = id, .tokens = tokens, .max_new_tokens = 2});
        std::int32_t computed = 0;
        for (int round = 0; round < 8 && computed < 22; ++round) {
            const ExecutionPlan plan = PlanOnce();
            const ForwardBatch* batch = FindForwardBatch(plan);
            REQUIRE(batch != nullptr);
            AckWriteBacks(plan);
            for (std::size_t row = 0; row < batch->request_ids.size(); ++row) {
                const std::string& rid = batch->request_ids[row];
                if (rid == id) {
                    computed = batch->extend_prefix_lens[row] + batch->input_lengths[row];
                    SendForwardDone(rid, computed == 22 ? std::vector<std::int32_t>{900} : std::vector<std::int32_t>{});
                } else {
                    SendForwardDone(rid, {901});
                }
            }
        }
        const ExecutionPlan decode = PlanOnce();
        const ForwardBatch* db = FindForwardBatch(decode);
        REQUIRE(db != nullptr);
        AckWriteBacks(decode);
        for (const std::string& rid : db->request_ids) {
            SendForwardDone(rid, {902});
        }
    }
    REQUIRE(HeldOutsideTables() == 6);

    // 32-token prompt + 1 decode -> 9 KV + 3 State = 12 blocks > 2 free + 6 held.
    Submit(RequestSpec{.request_id = "r3", .tokens = MakeTokens(32, 900), .max_new_tokens = 1});
    const ExecutionPlan blocked = PlanOnce();
    const ForwardBatch* bb = FindForwardBatch(blocked);
    REQUIRE(bb != nullptr);
    {
        INFO("r3 stays queued");
        CHECK(std::ranges::find(bb->request_ids, "r3") == bb->request_ids.end());
    }
    {
        INFO("failed queued admission must not drop peers' optional retained holds");
        CHECK(HeldOutsideTables() == 6);
    }
    CHECK(scheduler_->GetHostCacheStats().device_evictions.admission.blocks == 0u);
    AckWriteBacks(blocked);
    for (const std::string& rid : bb->request_ids) {
        SendForwardDone(rid, {903});
    }
    SendAbortEvent("r3");
    for (const std::string rid : {"r1", "r2"}) {
        SendFinish(rid);
    }
    AckWriteBacks(PlanOnce());

    {
        INFO("r1's checkpoint survived queued admission failure");
        CHECK(Probe("p1-check", p1).prefix_tokens == 20);
    }
    {
        INFO("r2's checkpoint survived queued admission failure");
        CHECK(Probe("p2-check", p2).prefix_tokens == 20);
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<StateSingleSlotSuite>,
                 "StateSingleSlotSuite.OptionalFirstDecodeRotationReleasesPeerRetainedHoldBeforeDegrading") {
    // r1 decodes with a 3-block optional retained_input_checkpoint at 20.
    // r2 (unaligned 6-token prompt, max_new=2) prefills into the remaining 6
    // blocks, leaving 0 free blocks. On r2's first decode, prompt-end rotation
    // tries releasing r1's optional hold before degrading to kRelease, so r2
    // rotates and publishes its prompt end while evicting r1's retained hold.
    config_ = MakeTightConfig(/*total_pages=*/20, Role::kFused, /*max_batch_size=*/2, /*in_forward=*/true);
    config_.enable_mixed_prefill_decode = true;
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));

    const std::vector<std::int32_t> p1 = MakeTokens(22, 100);
    Submit(RequestSpec{.request_id = "r1", .tokens = p1, .max_new_tokens = 4});
    RunPrefill("r1", 22);
    // r1's first decode publishes and retains its in-forward checkpoint at 20.
    const ExecutionPlan r1_d1 = PlanOnce();
    REQUIRE(FindForwardBatch(r1_d1) != nullptr);
    AckWriteBacks(r1_d1);
    SendForwardDone("r1", {901});
    {
        INFO("r1 holds its 3-block retained checkpoint");
        REQUIRE(HeldOutsideTables() == 3);
    }

    Submit(RequestSpec{.request_id = "r2", .tokens = MakeTokens(6, 500), .max_new_tokens = 2});
    const ExecutionPlan r2_prefill = PlanOnce();
    const ForwardBatch* pb = FindForwardBatch(r2_prefill);
    REQUIRE(pb != nullptr);
    REQUIRE(std::ranges::find(pb->request_ids, "r2") != pb->request_ids.end());
    const std::int32_t r2_live = StateRow(*pb, "state0", "r2").at(1);
    {
        INFO("pool is full; only r1's optional hold can fund r2's rotation");
        CHECK(scheduler_->EmptyLcmBlocks() == 0);
    }
    AckWriteBacks(r2_prefill);
    for (const std::string& rid : pb->request_ids) {
        SendForwardDone(rid, {902});
    }

    const ExecutionPlan r2_d1 = PlanOnce();
    {
        INFO("no retraction");
        CHECK(FindSnapshotStore(r2_d1) == nullptr);
    }
    const ForwardBatch* db = FindForwardBatch(r2_d1);
    REQUIRE(db != nullptr);
    REQUIRE(std::ranges::find(db->request_ids, "r2") != db->request_ids.end());
    {
        INFO("r2 rotated instead of degrading");
        CHECK(StateRow(*db, "state0", "r2").at(0) == r2_live);
    }
    CHECK(StateRow(*db, "state0", "r2").at(1) != r2_live);
    {
        INFO("r2 published its prompt-end tail");
        CHECK(scheduler_->TailEntries() == 1u);
    }
    {
        INFO("r1's optional retained hold was released to fund the rotation");
        CHECK(HeldOutsideTables() == 0);
    }
    CHECK(scheduler_->GetHostCacheStats().device_evictions.admission.blocks == 3u);
    AckWriteBacks(r2_d1);
    for (const std::string& rid : db->request_ids) {
        SendForwardDone(rid, {903});
    }
    SendFinish("r1");
    SendFinish("r2");
    AckWriteBacks(PlanOnce());
    CHECK(scheduler_->AvailableLcmBlocks() == config_.device_allocator.NumUsableBlocks());
}

}  // namespace tokenspeed::test
