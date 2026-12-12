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

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "cache_test_access.h"
#include "integration_test_helper.h"

namespace tokenspeed::test {

#define ASSERT_TRUE_OR_RETURN(cond, ret) \
    do {                                 \
        EXPECT_TRUE(cond);               \
        if (!(cond)) return ret;         \
    } while (false)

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
        EXPECT_FALSE(scheduler_->PdTransferPinned(id));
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
        for (const std::string& id : {"full", "state0", "state1", "state2"}) {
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
        ASSERT_TRUE_OR_RETURN(it != batch.request_ids.end(), {});
        return batch.BlockTables().at(group).at(static_cast<std::size_t>(it - batch.request_ids.begin()));
    }

    // Plans one round and returns the state0 row of `id`, which must be in
    // the batch.
    std::vector<std::int32_t> PlanAndStateRow(const std::string& id, ExecutionPlan* plan_out = nullptr) {
        ExecutionPlan plan = PlanOnce();
        AckWriteBacks(plan);
        const ForwardBatch* batch = FindForwardBatch(plan);
        ASSERT_TRUE_OR_RETURN(batch != nullptr, {});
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

TEST_F(AlignedStateCheckpointSuite, FullPromptAlwaysRecomputesTheLastSegmentAndNeverHitsATail) {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    Submit(RequestWithTokens("seed", MakeTokens(8192)));
    std::map<std::int32_t, std::int32_t> checkpoints;
    {
        ExecutionPlan plan;
        auto state = PlanAndStateRow("seed", &plan);
        const auto* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr);
        ASSERT_EQ(batch->extend_prefix_lens.size(), 1u);
        EXPECT_EQ(batch->extend_prefix_lens[0], 0);
        EXPECT_EQ(batch->input_lengths[0], 8192);
        ASSERT_EQ(state.size(), 3u);
        EXPECT_NE(state[2], state[0]);
        EXPECT_NE(state[2], state[1]);
        EXPECT_EQ(std::ranges::count(plan.pages_to_zero.at("state0"), state[2]), 1);
        checkpoints[4096] = state.at(2);
        checkpoints[8192] = state.at(1);
        SendForwardDone("seed", {99});
    }
    SendFinish("seed");
    PlanOnce();
    // Cache lookup is real: no manufactured hits or injected checkpoint keys.
    for (const auto [length, expected] : std::vector<std::pair<int, int>>{
             {4096, 0}, {4097, 4096}, {8191, 4096}, {8192, 4096}, {8193, 8192}, {12288, 8192}}) {
        const Resume hit = Probe("probe-" + std::to_string(length), MakeTokens(length));
        EXPECT_EQ(hit.prefix_tokens, expected) << "prompt=" << length;
        if (expected != 0) {
            EXPECT_EQ(hit.state_row.at(0), checkpoints.at(expected));
        }
    }
}

TEST_F(AlignedStateCheckpointSuite, OnlyTheLastSegmentEntranceIsPublishedBeforeThePromptEnd) {
    for (const std::int32_t budget : {4096, 16384, 32768}) {
        SCOPED_TRACE(budget);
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
            ASSERT_NE(batch, nullptr);
            EXPECT_EQ(batch->extend_prefix_lens, std::vector<std::int32_t>{begin});
            const std::int32_t length = std::min(budget, 16385 - begin);
            EXPECT_EQ(batch->input_lengths, std::vector<std::int32_t>{length});
            begin += length;
            if (begin >= 16384 && saved_state < 0) {
                saved_state = state.at(begin == 16384 ? 1 : 2);
            }
            SendForwardDone("seed", begin == 16385 ? std::vector<std::int32_t>{99} : std::vector<std::int32_t>{});
        }
        SendFinish("seed");
        PlanOnce();
        for (const auto [length, expected] : std::vector<std::pair<int, int>>{
                 {4097, 0}, {8193, 0}, {12289, 0}, {16384, 0}, {16385, 16384}, {20480, 16384}}) {
            const Resume hit = Probe("probe-" + std::to_string(length), MakeTokens(length));
            EXPECT_EQ(hit.prefix_tokens, expected) << "prompt=" << length;
            if (expected != 0) {
                EXPECT_EQ(hit.state_row.at(0), saved_state);
            }
        }
    }
}

TEST_F(AlignedStateCheckpointSuite, A4097TokenRequestSavesItsInteriorCheckpointInOneForward) {
    config_ = MakeConfig();
    config_.max_scheduled_tokens = 8192;
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
    Submit(RequestWithTokens("a", MakeTokens(1808)));
    Submit(RequestWithTokens("b", MakeTokens(4097, 100000)));
    const ExecutionPlan first = PlanOnce();
    const auto* batch = FindForwardBatch(first);
    ASSERT_NE(batch, nullptr);
    EXPECT_EQ(batch->request_ids, std::vector<std::string>({"a", "b"}));
    EXPECT_EQ(batch->input_lengths, std::vector<std::int32_t>({1808, 4097}));
    EXPECT_LE(StateRow(*batch, "state0", "a").at(2), 0) << "padding is not an allocated checkpoint";
    const auto checkpoint = StateRow(*batch, "state0", "b").at(2);
    SendForwardDone("a", {99});
    SendFinish("a");
    SendForwardDone("b", {99});
    SendFinish("b");
    PlanOnce();
    const Resume hit = Probe("probe", MakeTokens(4097, 100000));
    EXPECT_EQ(hit.prefix_tokens, 4096);
    EXPECT_EQ(hit.state_row.at(0), checkpoint);
}

TEST_F(AlignedStateCheckpointSuite, RejectsGdsWithoutPrefixCacheBeforeBuildingPools) {
    auto cfg = MakeConfig();
    cfg.state_checkpoint_in_forward = false;
    cfg.disable_prefix_cache = true;
    cfg.prefix_cache_evict_policy = "gds";
    cfg.prefix_cache_gds_prefill_cost = std::array<double, 2>{1, 0};
    try {
        Scheduler scheduler{cfg};
        FAIL() << "GDS cannot retain unpublished prefixes";
    } catch (const std::invalid_argument& error) {
        EXPECT_NE(std::string{error.what()}.find("gds requires prefix caching"), std::string::npos);
    }
}

TEST_F(AlignedStateCheckpointSuite, RejectsBudgetSmallerThanOneSegment) {
    auto cfg = MakeConfig();
    cfg.max_scheduled_tokens = 4095;
    EXPECT_THROW(Scheduler{cfg}, std::invalid_argument);
}

TEST_F(AlignedStateCheckpointSuite, InteriorCheckpointSurvivesRotationAndHostOffload) {
    for (const bool host_cache : {false, true}) {
        Reset(host_cache, /*decode_width=*/1);
        Submit(RequestWithTokens("seed", MakeTokens(8192)));
        ExecutionPlan plan;
        const auto first = PlanAndStateRow("seed", &plan);
        ASSERT_EQ(first.size(), 3u);
        SendForwardDone("seed", {99});
        const auto decode = PlanAndStateRow("seed", &plan);
        ASSERT_EQ(decode.size(), 2u) << "the transient output leaves the request after publication";
        EXPECT_EQ(decode[0], first[1]);
        EXPECT_NE(decode[1], first[2]) << "the published checkpoint is immutable";
        SendForwardDone("seed", {100});
        SendFinish("seed");
        AckWriteBacks(PlanOnce());
        if (host_cache) {
            ASSERT_TRUE(scheduler_->ClearL1Cache());
        }
        const Resume hit = Probe("hit", MakeTokens(8192));
        EXPECT_EQ(hit.prefix_tokens, 4096);
        if (host_cache) {
            EXPECT_GE(hit.load_rows, 32 + 3) << "KV pages plus the interior state of every group";
        } else {
            EXPECT_EQ(hit.state_row.at(0), first[2]);
        }
    }
}

TEST_F(AlignedStateCheckpointSuite, AbortDoesNotPublishTheInteriorOutput) {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    const auto empty = scheduler_->EmptyLcmBlocks();
    Submit(RequestWithTokens("seed", MakeTokens(8192)));
    ASSERT_EQ(PlanAndStateRow("seed").size(), 3u);
    SendForwardDone("seed", {99});
    AbortAndRetire("seed");
    PlanOnce();
    EXPECT_EQ(scheduler_->EmptyLcmBlocks(), empty);
    EXPECT_EQ(Probe("miss", MakeTokens(8192)).prefix_tokens, 0);
}

TEST_F(AlignedStateCheckpointSuite, PrefillResultsDoNotPublishWithoutAFollowingAdmission) {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    Submit(RequestWithTokens("seed", MakeTokens(8192)));
    ASSERT_EQ(PlanAndStateRow("seed").size(), 3u);
    SendForwardDone("seed", {8193});
    // A result advances the request, but publication remains in admission.
    // Abort before the next admission drops the still-private checkpoint.
    AbortAndRetire("seed");
    PlanOnce();
    EXPECT_EQ(Probe("miss", MakeTokens(8193)).prefix_tokens, 0);
}

TEST_F(AlignedStateCheckpointSuite, FirstDecodeAdmissionDeliversThePrecedingPrefillCheckpoints) {
    for (const bool prefill_landed : {false, true}) {
        SCOPED_TRACE(prefill_landed);
        Reset(/*host_cache=*/false, /*decode_width=*/1);
        Submit(RequestWithTokens("seed", MakeTokens(8192)));
        const auto prefill_state = PlanAndStateRow("seed");
        ASSERT_EQ(prefill_state.size(), 3u);
        if (prefill_landed) {
            SendForwardDone("seed", {8193});
        }
        const auto decode_state = PlanAndStateRow("seed");
        ASSERT_EQ(decode_state.size(), 2u);
        EXPECT_EQ(decode_state[0], prefill_state[1]);
        EXPECT_NE(decode_state[1], prefill_state[1]);
        // Stream order permits publication of the previous plan's outputs
        // before its CPU result lands. No checkpoint travels on that result.
        AbortAndRetire("seed");
        PlanOnce();
        const Resume interior = Probe("interior", MakeTokens(8192));
        EXPECT_EQ(interior.prefix_tokens, 4096);
        ASSERT_FALSE(interior.state_row.empty());
        EXPECT_EQ(interior.state_row[0], prefill_state[2]);
        const Resume endpoint = Probe("endpoint", MakeTokens(8193));
        EXPECT_EQ(endpoint.prefix_tokens, 8192);
        ASSERT_FALSE(endpoint.state_row.empty());
        EXPECT_EQ(endpoint.state_row[0], prefill_state[1]);
    }
}

TEST_F(AlignedStateCheckpointSuite, DecodeRoleDoesNotPublishTheTransferredPromptState) {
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
    ASSERT_TRUE(PlanOnce().remote_prefill.has_value());
    ExecutionEvent remote_done;
    remote_done.With(pd::RemotePrefillDoneEvent{"seed", 8193});
    scheduler_->Advance(std::move(remote_done));
    ASSERT_NE(FindForwardBatch(PlanOnce()), nullptr);
    SendForwardDone("seed", {8194});
    SendFinish("seed");
    PlanOnce();
    Submit(RequestWithTokens("probe", MakeTokens(8192)));
    ExecutionEvent probe_bootstrap;
    probe_bootstrap.With(pd::BootstrappedEvent{"probe"});
    scheduler_->Advance(std::move(probe_bootstrap));
    const ExecutionPlan probe = PlanOnce();
    ASSERT_TRUE(probe.remote_prefill.has_value());
    // D may still reuse KV pages. A cached prompt-end State would instead
    // appear in slot 0 and cause that group's transfer to be omitted.
    EXPECT_LE(StateRow(*probe.remote_prefill, "state0", "probe").at(0), 0);
}

TEST_F(AlignedStateCheckpointSuite, DecodeCannotPublishAnAlignedFrontierAtFinish) {
    for (const bool host_cache : {false, true}) {
        for (const bool finish_in_flight : {false, true}) {
            for (const std::int32_t prompt : {4095, 8191}) {
                SCOPED_TRACE(::testing::Message()
                             << "host=" << host_cache << " in_flight=" << finish_in_flight << " prompt=" << prompt);
                config_ = MakeConfig();
                config_.disable_l2_cache = !host_cache;
                config_.enable_mixed_prefill_decode = true;
                config_.decode_input_tokens = 1;
                scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
                Submit(RequestWithTokens("seed", MakeTokens(prompt)));
                const ExecutionPlan prefill = PlanOnce();
                ASSERT_NE(FindForwardBatch(prefill), nullptr);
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
                    ASSERT_TRUE(scheduler_->ClearL1Cache());
                }
                EXPECT_EQ(Probe("hit", MakeTokens(prompt + 2)).prefix_tokens, prompt / 4096 * 4096)
                    << "only the prefill-created entrance may be reused, not the aligned decode state";
            }
        }
    }
}

TEST_F(AlignedStateCheckpointSuite, RetractedDecodeStateRestoresPrivatelyWithoutBecomingAPrefixHit) {
    config_ = MakeConfig();
    config_.disable_l2_cache = false;
    config_.debug_force_retraction_interval = 3;
    config_.decode_input_tokens = 1;
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
    Submit(RequestWithTokens("seed", MakeTokens(4095)));
    const ExecutionPlan prefill = PlanOnce();  // plan 1: prefill
    ASSERT_NE(FindForwardBatch(prefill), nullptr);
    AckWriteBacks(prefill);
    SendForwardDone("seed", {4096});
    const ExecutionPlan decode = PlanOnce();  // plan 2: decode consumes token 4096
    ASSERT_NE(FindForwardBatch(decode), nullptr);
    AckWriteBacks(decode);
    SendForwardDone("seed", {4097});
    const ExecutionPlan retraction = PlanOnce();  // plan 3: frontier 4096
    ASSERT_EQ(scheduler_->RetractedSize(), 1u);
    ASSERT_NE(FindSnapshotStore(retraction), nullptr);
    AckImageStores(retraction);
    const ExecutionPlan readmit = PlanOnce();
    ASSERT_NE(FindRestore(readmit), nullptr);
    AckRestores(readmit);
    const auto restored_state = PlanAndStateRow("seed");
    ASSERT_GT(restored_state.at(1), 0) << "the request can still resume its private decode state";
    SendForwardDone("seed", {4098});
    AbortAndRetire("seed");
    EXPECT_EQ(Probe("miss", MakeTokens(4097)).prefix_tokens, 0)
        << "the decode image is not a canonical prefill checkpoint";
}

TEST_F(AlignedStateCheckpointSuite, AFinalTailDoesNotAlignTheNextRequestsPackedOffset) {
    for (const bool resumed : {false, true}) {
        for (const std::int32_t budget : {4096, 8192}) {
            for (const std::int32_t tail : {1, 63, 64, 65, 1808, 4095, 4096}) {
                SCOPED_TRACE(::testing::Message() << "resumed=" << resumed << " budget=" << budget << " tail=" << tail);
                config_ = MakeConfig();
                config_.max_scheduled_tokens = budget;
                scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
                if (resumed) {
                    Submit(RequestWithTokens("seed", MakeTokens(4096)));
                    const ExecutionPlan first = PlanOnce();
                    const auto* batch = FindForwardBatch(first);
                    ASSERT_NE(batch, nullptr);
                    EXPECT_EQ(batch->request_ids, std::vector<std::string>{"seed"});
                    EXPECT_EQ(batch->input_lengths, std::vector<std::int32_t>{4096});
                    SendForwardDone("seed", {99});
                    SendFinish("seed");
                    PlanOnce();
                }
                Submit(RequestWithTokens("a", MakeTokens((resumed ? 4096 : 0) + tail)));
                Submit(RequestWithTokens("b", MakeTokens(8193, 100000)));
                const ExecutionPlan plan = PlanOnce();
                const auto* batch = FindForwardBatch(plan);
                ASSERT_NE(batch, nullptr);
                const bool b_fits = budget - tail >= 4096;
                EXPECT_EQ(batch->request_ids,
                          b_fits ? std::vector<std::string>({"a", "b"}) : std::vector<std::string>({"a"}));
                EXPECT_EQ(batch->input_lengths,
                          b_fits ? std::vector<std::int32_t>({tail, 4096}) : std::vector<std::int32_t>({tail}));
                EXPECT_EQ(batch->extend_prefix_lens, b_fits ? std::vector<std::int32_t>({resumed ? 4096 : 0, 0})
                                                            : std::vector<std::int32_t>({resumed ? 4096 : 0}));
                auto expected_ids = MakeTokens(tail, resumed ? 4097 : 1);
                if (b_fits) {
                    const auto b_ids = MakeTokens(4096, 100000);
                    expected_ids.insert(expected_ids.end(), b_ids.begin(), b_ids.end());
                }
                EXPECT_EQ(batch->input_ids, expected_ids);
                const std::string key = std::string(resumed ? "resumed" : "cold") + "_budget_" +
                                        std::to_string(budget) + "_tail_" + std::to_string(tail);
                RecordProperty(key, b_fits ? "a=" + std::to_string(tail) +
                                                 ",b=4096,b_packed_offset=" + std::to_string(tail) + ",b_prefix=0"
                                           : "a=" + std::to_string(tail) + ",b=wait");
                // There is no batch padding after A. B waits only when its
                // complete next segment cannot fit in the remaining budget.
                SendForwardDone("a", {99});
                SendFinish("a");
                if (b_fits) {
                    SendForwardDone("b");
                }
                const ExecutionPlan next = PlanOnce();
                const auto* next_batch = FindForwardBatch(next);
                ASSERT_NE(next_batch, nullptr);
                EXPECT_EQ(next_batch->request_ids, std::vector<std::string>{"b"});
                const std::int32_t next_length = b_fits && budget == 8192 ? 4097 : (budget == 8192 ? 8192 : 4096);
                EXPECT_EQ(next_batch->input_lengths, std::vector<std::int32_t>{next_length});
                EXPECT_EQ(next_batch->extend_prefix_lens, std::vector<std::int32_t>{b_fits ? 4096 : 0});
                EXPECT_EQ(next_batch->input_ids, MakeTokens(next_length, b_fits ? 104096 : 100000));
                AbortAndRetire("b");
                PlanOnce();
            }
        }
    }
}

TEST_F(StateCheckpointSuite, TwoSlotsRotateThroughChunksTheFirstDecodeAndLaterDecodes) {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    // A 10-token prompt under an 8-token chunk: chunk [0, 8), chunk [8, 10),
    // then decode steps.
    Submit(RequestWithTokens("r", MakeTokens(10)));
    ExecutionPlan plan;
    const std::vector<std::int32_t> chunk1 = PlanAndStateRow("r", &plan);
    ASSERT_EQ(chunk1.size(), 2u);
    EXPECT_EQ(chunk1[0], 0) << "no checkpoint: the first chunk leaves slot 0 null (zero state)";
    EXPECT_GT(chunk1[1], 0);
    EXPECT_EQ(plan.pages_to_zero.at("state0"), std::vector<std::int32_t>{chunk1[1]})
        << "only the live slot is allocated on cold start";
    SendForwardDone("r");

    // An ordinary intermediate chunk evolves slot 1 in place (kRelease) without
    // allocating a second State block.
    const std::vector<std::int32_t> chunk2 = PlanAndStateRow("r", &plan);
    EXPECT_EQ(chunk2, (std::vector<std::int32_t>{0, chunk1[1]}))
        << "an ordinary intermediate chunk evolves slot 1 in place";
    EXPECT_TRUE(plan.pages_to_zero.at("state0").empty());
    EXPECT_TRUE(plan.pages_to_copy.at("full").empty()) << "an ordinary chunk end publishes nothing";
    EXPECT_EQ(scheduler_->TailEntries(), 0u);
    SendForwardDone("r", {101});

    // The first decode is the prompt end: the state the second chunk wrote
    // is published and rotated into slot 0, the decode writes a fresh slot
    // 1, and the partial KV page is published with a copy-in.
    const std::vector<std::int32_t> decode1 = PlanAndStateRow("r", &plan);
    EXPECT_EQ(decode1[0], chunk2[1]) << "the prompt-end state is the first decode's input";
    EXPECT_GT(decode1[1], 0);
    EXPECT_NE(decode1[1], decode1[0]);
    EXPECT_EQ(plan.pages_to_copy.at("full").size(), 1u) << "the partial page [8, 10) moves to a private copy";
    EXPECT_TRUE(plan.pages_to_copy.at("state0").empty()) << "a state block is never copied";
    EXPECT_EQ(scheduler_->TailEntries(), 1u);
    SendForwardDone("r", {102});

    // Every later decode writes slot 1 in place; slot 0 is released.
    const std::vector<std::int32_t> decode2 = PlanAndStateRow("r", &plan);
    EXPECT_EQ(decode2, (std::vector<std::int32_t>{0, decode1[1]}));
    EXPECT_TRUE(plan.pages_to_zero.at("state0").empty());
    SendForwardDone("r", {103});
    EXPECT_EQ(PlanAndStateRow("r"), decode2);
    SendForwardDone("r", {104});

    // Another prompt sharing the ten prompt tokens resumes at the published
    // prompt-end state; one sharing only the first chunk finds no
    // checkpoint at 8 and starts over (with the junction at 8).
    const Resume at_prompt_end = Probe("hit", {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 77, 78});
    EXPECT_EQ(at_prompt_end.prefix_tokens, 10);
    EXPECT_EQ(at_prompt_end.state_row.at(0), decode1[0]) << "resumes from the published checkpoint";
    const Resume at_chunk_end = Probe("miss", {1, 2, 3, 4, 5, 6, 7, 8, 77, 78, 79, 80});
    EXPECT_EQ(at_chunk_end.prefix_tokens, 0);
    EXPECT_NE(at_chunk_end.state_row.at(0), decode1[0]) << "a fresh zero state, not a checkpoint";

    // The two probes above each planned a decode of r; both land before the
    // finish, which publishes the frontier (15 computed tokens: the prompt
    // and the five consumed generated tokens) and its state.
    SendForwardDone("r", {105});
    SendForwardDone("r", {106});
    SendFinish("r");
    PlanOnce();
    EXPECT_EQ(scheduler_->TailEntries(), 2u);
    const Resume at_finish = Probe("finish-hit", {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 101, 102, 103, 104, 105, 77});
    EXPECT_EQ(at_finish.prefix_tokens, 15);
    EXPECT_EQ(at_finish.state_row.at(0), decode1[1]) << "the live slot published at finish";
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), config_.device_allocator.NumUsableBlocks())
        << "every block is cache-only or free";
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
            ASSERT_TRUE_OR_RETURN(batch != nullptr && batch->request_ids == std::vector<std::string>{id}, chunks);
            Chunk chunk{.prefix_tokens = batch->extend_prefix_lens.at(0),
                        .tokens = batch->input_lengths.at(0),
                        .checkpoint_len = batch->extend_state_checkpoint_lens.at(0),
                        .zeroed_state0 = plan.pages_to_zero.at("state0"),
                        .full_row = batch->BlockTables().at("full").at(0)};
            for (const std::string& group : {"state0", "state1", "state2"}) {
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
TEST_F(ReservedDecodeCheckpointSuite, ReservedStepsKeepGeneratedHashesAndTheFinalStateReusable) {
    for (const bool in_forward : {false, true}) {
        SCOPED_TRACE(in_forward);
        config_ = WithHostPackingFromDevice(MakeConfig());
        config_.state_checkpoint_in_forward = in_forward;
        scheduler_ = std::make_unique<Scheduler>(config_);
        std::vector<std::int32_t> tokens = MakeTokens(385);
        auto owner = RequestWithTokens("owner", tokens);
        owner.max_new_tokens = 512;
        Submit(owner);
        const auto chunks = RunPrefill("owner", 385);
        ASSERT_EQ(chunks.size(), 2u);
        EXPECT_EQ(chunks.back().checkpoint_len, in_forward ? 128 : 0);
        tokens.push_back(900);

        std::int32_t live_state = 0;
        for (std::int32_t round = 0; round < 80; ++round) {
            const auto row = PlanAndStateRow("owner");
            ASSERT_EQ(row.size(), 2u);
            ASSERT_GT(row[1], 0);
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
        EXPECT_EQ(resumed.prefix_tokens, in_forward ? 384 : computed_tokens);
        ASSERT_EQ(resumed.state_row.size(), 2u);
        EXPECT_EQ(resumed.state_row[0], in_forward ? chunks.back().state_rows[0].at(2) : live_state);
        EXPECT_EQ(scheduler_->AvailableLcmBlocks(), config_.device_allocator.NumUsableBlocks());
    }
}

// Under the 8-token budget a 22-token prompt keeps its plain chunks 8, 8 and
// 6. The last one spans the boundary 20 and writes the state after its first
// 4 tokens into a third, freshly zeroed block of each State group's row. The
// finish publishes it, so the same prompt sent again, or one that changes
// only its last page, resumes at 20 -- by default both start over, like the
// "miss" probe of TwoSlotsRotateThroughChunksTheFirstDecodeAndLaterDecodes.
TEST_F(StateCheckpointInForwardSuite, ALongPromptWritesItsCheckpointInsideTheForwardThatSpansIt) {
    for (const bool host_cache : {false, true}) {
        SCOPED_TRACE(host_cache);
        Reset(host_cache, /*decode_width=*/1);
        std::vector<std::int32_t> tokens = MakeTokens(22);
        Submit(RequestWithTokens("seed", tokens));
        const std::vector<Chunk> chunks = RunPrefill("seed", 22);
        ASSERT_EQ(chunks.size(), 3u) << "no extra chunk";
        EXPECT_EQ(chunks[0].tokens, 8);
        EXPECT_EQ(chunks[1].tokens, 8);
        EXPECT_EQ(chunks[2].tokens, 6);
        for (std::size_t i = 0; i < 2; ++i) {
            EXPECT_EQ(chunks[i].checkpoint_len, 0);
            EXPECT_EQ(chunks[i].state_rows[0].size(), 2u);
        }
        EXPECT_EQ(chunks[2].checkpoint_len, 4) << "the state after position 16 + 4";
        std::vector<std::int32_t> checkpoint_blocks;
        for (const std::vector<std::int32_t>& row : chunks[2].state_rows) {
            ASSERT_EQ(row.size(), 3u);
            EXPECT_GT(row[2], 0);
            EXPECT_NE(row[2], row[0]);
            EXPECT_NE(row[2], row[1]);
            checkpoint_blocks.push_back(row[2]);
        }
        EXPECT_EQ(std::ranges::count(chunks[2].zeroed_state0, checkpoint_blocks[0]), 1);
        SendFinish("seed");
        AckWriteBacks(PlanOnce());

        const Resume resent = Probe("resent", tokens);
        EXPECT_EQ(resent.prefix_tokens, 20);
        EXPECT_EQ(resent.state_row.at(0), checkpoint_blocks[0]) << "resumes from the in-forward checkpoint";
        tokens[20] = 991;
        tokens[21] = 992;
        const Resume changed = Probe("changed", tokens);
        EXPECT_EQ(changed.prefix_tokens, 20);
        EXPECT_EQ(changed.state_row.at(0), checkpoint_blocks[0]);
        if (!host_cache) {
            EXPECT_EQ(scheduler_->AvailableLcmBlocks(), config_.device_allocator.NumUsableBlocks())
                << "every block is cache-only or free";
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

TEST_F(RetainedCheckpointRetrySuite, DecodeAdmissionDropsAnOptionalCheckpointHoldWhenCapacityIsTight) {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    RequestSpec request = RequestWithTokens("r", MakeTokens(9));
    request.max_new_tokens = 0;
    Submit(request);

    const std::vector<Chunk> chunks = RunPrefill("r", 9);
    ASSERT_EQ(chunks.size(), 2u);
    EXPECT_EQ(chunks[0].tokens, 8);
    EXPECT_EQ(chunks[1].prefix_tokens, 8);
    EXPECT_EQ(chunks[1].tokens, 1);
    EXPECT_LE(scheduler_->AvailableLcmBlocks(), 6)
        << "the prompt and its one-token decode reserve leave at most six blocks free; the checkpoint at 8 makes "
           "the prompt end 9 dead, so no admission holds a copy-in block for it";
    const ExecutionPlan first_decode = PlanOnce();
    ASSERT_NE(FindForwardBatch(first_decode), nullptr);
    ASSERT_EQ(FindForwardBatch(first_decode)->request_ids, (std::vector<std::string>{"r"}));
    EXPECT_EQ(scheduler_->TailEntries(), 0u) << "the first decode publishes no tail at the dead prompt end";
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
        ASSERT_EQ(decode->request_ids, (std::vector<std::string>{"r"}));
        const std::uint64_t evicted_now = scheduler_->GetHostCacheStats().device_evictions.admission.blocks;
        if (evicted_now - evicted >= 3) {
            retried_after_releasing_checkpoint = true;
            SendForwardDone("r", {902 + round});
            break;
        }
        evicted = evicted_now;
        SendForwardDone("r", {902 + round});
    }
    ASSERT_TRUE(retried_after_releasing_checkpoint)
        << "the optional checkpoint hold must be dropped before a tight decode allocation can reclaim its cache";

    SendFinish("r");
    PlanOnce();
    std::vector<std::int32_t> changed = MakeTokens(9);
    changed[8] = 991;
    RequestSpec changed_request = RequestWithTokens("changed", changed);
    changed_request.max_new_tokens = 0;
    Submit(changed_request);
    const ExecutionPlan probe = PlanOnce();
    const ForwardBatch* probe_batch = FindForwardBatch(probe);
    ASSERT_NE(probe_batch, nullptr);
    EXPECT_LT(probe_batch->extend_prefix_lens.at(0), 8)
        << "the evicted optional checkpoint is not retained as a reusable input";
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
TEST_F(LoneRetainedCheckpointSuite, ALoneDecodeReleasesItsRetainedCheckpointBeforeEvictingBlockByBlock) {
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    ASSERT_EQ(scheduler_->MaxSingleRequestTokens(), 15);
    RequestSpec request = RequestWithTokens("r", MakeTokens(12));
    request.max_new_tokens = 0;
    Submit(request);
    const std::vector<Chunk> chunks = RunPrefill("r", 12);
    ASSERT_EQ(chunks.size(), 2u);
    ASSERT_EQ(chunks[1].prefix_tokens, 8);
    ASSERT_EQ(chunks[1].tokens, 4);
    // The second chunk reads the checkpoint at 8 from slot 0 and writes the
    // state at 12 into slot 1.
    using Rows = std::vector<std::pair<std::string, std::int32_t>>;
    const std::array<std::string, 4> group_names{"full", "state0", "state1", "state2"};
    Rows checkpoint_at_8;
    Rows checkpoint_at_12;
    for (std::size_t g = 0; g < chunks[1].state_rows.size(); ++g) {
        ASSERT_EQ(chunks[1].state_rows[g].size(), 2u);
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
        ASSERT_TRUE(decode != nullptr && decode->request_ids == std::vector<std::string>{"r"})
            << "r's decode is admitted in round " << round;
        SendForwardDone("r", {901 + round});
        if (!rows.empty()) {
            written_back.push_back(std::move(rows));
        }
    }
    ASSERT_EQ(written_back.size(), 2u) << "the decodes fill the pool twice";
    EXPECT_EQ(written_back[0], checkpoint_at_8)
        << "the released checkpoint at 8 leaves first, not the checkpoint at 12 a block-by-block pass takes";
    EXPECT_EQ(written_back[1], checkpoint_at_12) << "the checkpoint at 12 stayed until the pool filled again";
    EXPECT_EQ(scheduler_->GetHostCacheStats().device_evictions.admission.blocks, 6u)
        << "the two checkpoints are all the decodes evict";
}

// A 26-token prompt's boundary 24 is a budget chunk end already: that chunk
// leaves the state in slot 1 and the next chunk's admission publishes it as
// a natural checkpoint. No forward carries a third block.
TEST_F(StateCheckpointInForwardSuite, ABoundaryAtAChunkEndIsPublishedFromTheLiveSlot) {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    const std::vector<std::int32_t> tokens = MakeTokens(26);
    Submit(RequestWithTokens("seed", tokens));
    const std::vector<Chunk> chunks = RunPrefill("seed", 26);
    ASSERT_EQ(chunks.size(), 4u);
    for (const Chunk& chunk : chunks) {
        EXPECT_EQ(chunk.checkpoint_len, 0);
        EXPECT_EQ(chunk.state_rows[0].size(), 2u);
    }
    EXPECT_EQ(chunks[3].prefix_tokens, 24);
    SendFinish("seed");
    AckWriteBacks(PlanOnce());

    const Resume resent = Probe("resent", tokens);
    EXPECT_EQ(resent.prefix_tokens, 24);
    EXPECT_EQ(resent.state_row.at(0), chunks[2].state_rows[0][1]) << "the live slot of the chunk ending at 24";
}

// Multi-turn traffic where each turn keeps all but the previous prompt's
// final token, as when re-rendering the previous reply re-tokenizes the end
// of its generation prompt. turn2 resumes at the seed's last full page 24,
// and its rest takes one 6-token forward that also writes turn2's own
// checkpoint at 28. Its first decode publishes that (and not the prompt end
// 30, which it covers), so turn3 resumes at 28 while turn2 is still decoding.
TEST_F(StateCheckpointInForwardSuite, EachTurnResumesAtThePreviousPromptsLastFullPage) {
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
    ASSERT_EQ(chunks.size(), 1u) << "one forward";
    EXPECT_EQ(chunks[0].prefix_tokens, 24) << "turn2 resumes at the seed's last full page";
    EXPECT_EQ(chunks[0].tokens, 6);
    EXPECT_EQ(chunks[0].checkpoint_len, 4);
    ASSERT_EQ(chunks[0].state_rows[0].size(), 3u);
    const std::int32_t checkpoint_block = chunks[0].state_rows[0][2];

    ExecutionPlan plan;
    PlanAndStateRow("turn2", &plan);
    SendForwardDone("turn2", {901});
    std::vector<std::int32_t> turn3(turn2.begin(), turn2.end() - 1);
    for (std::int32_t i = 0; i < 3; ++i) {
        turn3.push_back(700 + i);
    }
    const Resume resumed = Probe("turn3", turn3);
    EXPECT_EQ(resumed.prefix_tokens, 28) << "turn3 resumes at turn2's last full page";
    EXPECT_EQ(resumed.state_row.at(0), checkpoint_block);

    // The probe planned a second decode of turn2; it lands before the finish.
    SendForwardDone("turn2", {902});
    SendFinish("turn2");
    AckWriteBacks(PlanOnce());
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), config_.device_allocator.NumUsableBlocks())
        << "every block is cache-only or free";
}

// A chunk that starts inside a page -- a hit on a published prompt-end tail
// -- has no boundary whole pages past its start. The 6-token seed fits one
// chunk, so no pre-tail checkpoint covers its prompt end and its finish
// publishes the tail at 6 (a covered one is dead, DropDeadCheckpointsSuite).
// The 14-token prompt's first chunk would span its boundary 12 from 6, so it
// ends there instead, as a cut: the next chunk's admission publishes its live
// slot at 12.
TEST_F(StateCheckpointInForwardSuite, AChunkSpanningTheBoundaryFromInsideAPageEndsAtIt) {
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
    ASSERT_EQ(chunks.size(), 2u);
    EXPECT_EQ(chunks[0].prefix_tokens, 6) << "resumes at the seed's prompt-end tail";
    EXPECT_EQ(chunks[0].tokens, 6) << "ends at the boundary";
    EXPECT_EQ(chunks[1].tokens, 2);
    for (const Chunk& chunk : chunks) {
        EXPECT_EQ(chunk.checkpoint_len, 0);
        EXPECT_EQ(chunk.state_rows[0].size(), 2u);
    }
    SendFinish("longer");
    AckWriteBacks(PlanOnce());

    const Resume resent = Probe("resent", longer);
    EXPECT_EQ(resent.prefix_tokens, 12);
    EXPECT_EQ(resent.state_row.at(0), chunks[0].state_rows[0][1]) << "the live slot of the chunk ending at 12";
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

TEST_F(StateCheckpointInForwardPrefillRoleSuite, TheNextPromptResumesAtTheCheckpointTheRemoteDecodePublished) {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    const std::vector<std::int32_t> tokens = MakeTokens(22);
    Submit(RequestWithTokens("seed", tokens));
    SendBootstrapped("seed");
    const std::vector<Chunk> chunks = RunPrefill("seed", 22);
    ASSERT_EQ(chunks.size(), 3u);
    EXPECT_EQ(chunks[2].checkpoint_len, 4);
    ASSERT_EQ(chunks[2].state_rows[0].size(), 3u);
    const ExecutionPlan handoff = PlanOnce();
    ASSERT_TRUE(handoff.remote_decode.has_value());
    AckWriteBacks(handoff);

    Submit(RequestWithTokens("resent", tokens));
    SendBootstrapped("resent");
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(plan);
    ASSERT_NE(batch, nullptr);
    ASSERT_EQ(batch->request_ids, std::vector<std::string>{"resent"});
    EXPECT_EQ(batch->extend_prefix_lens, std::vector<std::int32_t>{20});
    EXPECT_EQ(StateRow(*batch, "state0", "resent").at(0), chunks[2].state_rows[0][2])
        << "resumes from the in-forward checkpoint before the seed's PD ACK";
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
TEST_F(DropDeadCheckpointsPrefillRoleSuite, APromptEndInsideTheCheckpointsPageIsNotPublished) {
    for (const bool in_forward : {false, true}) {
        SCOPED_TRACE(in_forward);
        ResetWith(in_forward);
        const std::vector<std::int32_t> tokens = MakeTokens(22);
        const std::vector<Chunk> chunks = PrefillSeed("seed", tokens);
        ASSERT_EQ(chunks.size(), 3u);
        EXPECT_EQ(chunks[2].checkpoint_len, in_forward ? 4 : 0);
        const ExecutionPlan handoff = PlanOnce();
        ASSERT_TRUE(handoff.remote_decode.has_value());
        AckWriteBacks(handoff);
        SendPdSucceeded("seed");
        AckWriteBacks(PlanOnce());
        EXPECT_EQ(scheduler_->TailEntries(), in_forward ? 0u : 1u);

        std::vector<std::int32_t> longer = tokens;
        for (std::int32_t i = 0; i < 8; ++i) {
            longer.push_back(600 + i);
        }
        const Resume resumed = ProbeResume("longer", longer);
        EXPECT_EQ(resumed.prefix_tokens, in_forward ? 20 : 22);
        if (in_forward) {
            EXPECT_EQ(resumed.state_row.at(0), chunks[2].state_rows[0][2]) << "resumes from the in-forward checkpoint";
        }
    }
}

// The ACK overtakes the remote decode's admission, so the checkpoint the
// final forward wrote is still pending at the finish: it counts as held, and
// the finish publishes it without the prompt end.
TEST_F(DropDeadCheckpointsPrefillRoleSuite, ACheckpointStillPendingAtTheFinishCountsAsHeld) {
    ResetWith(/*in_forward=*/true);
    const std::vector<std::int32_t> tokens = MakeTokens(22);
    const std::vector<Chunk> chunks = PrefillSeed("seed", tokens);
    ASSERT_EQ(chunks.size(), 3u);
    ASSERT_EQ(chunks[2].checkpoint_len, 4);
    SendPdSucceeded("seed");
    AckWriteBacks(PlanOnce());
    EXPECT_EQ(scheduler_->TailEntries(), 0u);

    const Resume resent = ProbeResume("resent", tokens);
    EXPECT_EQ(resent.prefix_tokens, 20);
    EXPECT_EQ(resent.state_row.at(0), chunks[2].state_rows[0][2]) << "the finish published the pending checkpoint";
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
TEST_F(DropDeadCheckpointsSuite, OnlyAPromptEndTheFirstDecodePublishesHoldsACopyInBlock) {
    struct Case {
        const char* name;
        bool in_forward;
        std::int32_t budget;
        bool dead;
    };
    for (const Case& c :
         {Case{"without the in-forward checkpoint", false, 8, false},
          Case{"covered by the checkpoint at 20", true, 8, true}, Case{"one chunk, no checkpoint", true, 32, false}}) {
        SCOPED_TRACE(c.name);
        ResetWith(c.in_forward, /*host_cache=*/false);
        config_.max_scheduled_tokens = c.budget;
        scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
        const std::vector<std::int32_t> tokens = MakeTokens(22);
        Submit(RequestWithTokens("seed", tokens));
        const ExecutionPlan admission = PlanOnce();
        const ForwardBatch* first_chunk = FindForwardBatch(admission);
        ASSERT_NE(first_chunk, nullptr);
        EXPECT_EQ(first_chunk->input_lengths.at(0), c.budget == 8 ? 8 : 22);
        EXPECT_EQ(HeldOutsideTables(), c.dead ? 0 : 1) << "the copy-in block of the partial page [20, 24)";
        AckWriteBacks(admission);
        if (c.budget == 8) {
            SendForwardDone("seed");
            const std::vector<Chunk> rest = RunPrefill("seed", 22);
            ASSERT_EQ(rest.size(), 2u);
            EXPECT_EQ(rest[1].checkpoint_len, c.in_forward ? 4 : 0);
        } else {
            SendForwardDone("seed", {900});
        }

        const ExecutionPlan first = Decode("seed", 1);
        const ForwardBatch* batch = FindForwardBatch(first);
        ASSERT_NE(batch, nullptr);
        EXPECT_EQ(first.pages_to_copy.at("full").size(), c.dead ? 0u : 1u)
            << "the owner moves off a published prompt end's partial page";
        EXPECT_EQ(scheduler_->TailEntries(), c.dead ? 0u : 1u);
        EXPECT_EQ(HeldOutsideTables(), c.dead ? 3 : 0);
        SendFinish("seed");
        AckWriteBacks(PlanOnce());
        EXPECT_EQ(scheduler_->AvailableLcmBlocks(), config_.device_allocator.NumUsableBlocks())
            << "every block is cache-only or free";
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
TEST_F(DropDeadCheckpointsSuite, NoTailOrStateIsCachedAtACoveredPromptEndOrAtTheFinish) {
    for (const bool in_forward : {false, true}) {
        SCOPED_TRACE(in_forward);
        ResetWith(in_forward, /*host_cache=*/false);
        const std::int32_t empty = scheduler_->EmptyLcmBlocks();
        const std::vector<std::int32_t> tokens = MakeTokens(22);
        Submit(RequestWithTokens("seed", tokens));
        const std::vector<Chunk> chunks = RunPrefill("seed", 22);
        ASSERT_EQ(chunks.size(), 3u);
        ASSERT_EQ(chunks[2].checkpoint_len, in_forward ? 4 : 0);
        const std::int32_t live = chunks[2].state_rows[0][1];
        const std::int32_t checkpoint = in_forward ? chunks[2].state_rows[0].at(2) : 0;
        const std::int32_t partial = chunks[2].full_row.at(5);  // [20, 24)

        const ExecutionPlan first = Decode("seed", 3);
        const ForwardBatch* batch = FindForwardBatch(first);
        ASSERT_NE(batch, nullptr);
        const std::vector<std::int32_t> state_row = StateRow(*batch, "state0", "seed");
        const std::int32_t decode_partial = batch->BlockTables().at("full").at(0).at(5);
        if (in_forward) {
            EXPECT_EQ(state_row, (std::vector<std::int32_t>{0, live})) << "slot 0 released, the live slot kept";
            EXPECT_EQ(decode_partial, partial) << "the partial page stays the owner's";
            EXPECT_TRUE(first.pages_to_copy.at("full").empty());
            EXPECT_TRUE(first.pages_to_zero.at("state0").empty()) << "no fresh live slot";
        } else {
            EXPECT_EQ(state_row.at(0), live) << "the published prompt-end state rotates into slot 0";
            EXPECT_EQ(first.pages_to_copy.at("full"),
                      (std::vector<std::pair<std::int32_t, std::int32_t>>{{partial, decode_partial}}))
                << "the owner moves off the published partial page";
        }
        EXPECT_EQ(scheduler_->TailEntries(), in_forward ? 0u : 1u);
        SendFinish("seed");
        AckWriteBacks(PlanOnce());
        EXPECT_EQ(scheduler_->TailEntries(), in_forward ? 0u : 2u);
        EXPECT_EQ(scheduler_->AvailableLcmBlocks(), config_.device_allocator.NumUsableBlocks())
            << "every block is cache-only or free";
        // Six pages and, with the in-forward checkpoint, the checkpoint at 20
        // in each State group; without it the tail blocks at 22 and 25 and the
        // states published there.
        EXPECT_EQ(empty - scheduler_->EmptyLcmBlocks(), in_forward ? 6 + 3 : 6 + 2 + 2 * 3);

        const Resume resent = Probe("resent", tokens);
        EXPECT_EQ(resent.prefix_tokens, in_forward ? 20 : 0);
        if (in_forward) {
            EXPECT_EQ(resent.state_row.at(0), checkpoint);
        }
        const Resume longer = Probe("longer", Extended(tokens, {600, 601, 602, 603}));
        EXPECT_EQ(longer.prefix_tokens, in_forward ? 20 : 22);
        EXPECT_EQ(longer.state_row.at(0), in_forward ? checkpoint : live);
        const Resume continued = Probe("continued", Extended(tokens, {900, 901, 902, 77, 78}));
        EXPECT_EQ(continued.prefix_tokens, in_forward ? 20 : 25);
        EXPECT_EQ(continued.state_row.at(0), in_forward ? checkpoint : state_row.at(1));
    }
}

// A prompt that fits one chunk has no pre-tail checkpoint, so nothing covers
// its prompt end, which the first decode publishes. With the in-forward
// checkpoint its finish past the prompt end is dead all the same, and a
// prompt repeating the reply resumes at the prompt end; without it, at the
// finish.
TEST_F(DropDeadCheckpointsSuite, AnUncoveredPromptEndIsCachedButNotTheFinish) {
    for (const bool in_forward : {false, true}) {
        SCOPED_TRACE(in_forward);
        config_ = MakeConfig();
        config_.max_scheduled_tokens = 32;
        config_.decode_input_tokens = 1;
        config_.state_checkpoint_in_forward = in_forward;
        scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
        const std::vector<std::int32_t> tokens = MakeTokens(22);
        Submit(RequestWithTokens("seed", tokens));
        const std::vector<Chunk> chunks = RunPrefill("seed", 22);
        ASSERT_EQ(chunks.size(), 1u);
        EXPECT_EQ(chunks[0].checkpoint_len, 0);
        const ExecutionPlan first = Decode("seed", 3);
        EXPECT_EQ(first.pages_to_copy.at("full").size(), 1u) << "the prompt end is published";
        EXPECT_EQ(scheduler_->TailEntries(), 1u);
        SendFinish("seed");
        AckWriteBacks(PlanOnce());
        EXPECT_EQ(scheduler_->TailEntries(), in_forward ? 1u : 2u);
        EXPECT_EQ(Probe("continued", Extended(tokens, {900, 901, 902, 77, 78})).prefix_tokens, in_forward ? 22 : 25);
    }
}

// A request that finishes on its prefill's token publishes its prompt end at
// the finish: with the in-forward checkpoint, which covers it, the finish
// publishes the still-pending checkpoint instead; without it the prompt end.
TEST_F(DropDeadCheckpointsSuite, AFinishAtThePromptEndDropsItOnlyWhenCovered) {
    for (const bool in_forward : {false, true}) {
        SCOPED_TRACE(in_forward);
        ResetWith(in_forward, /*host_cache=*/false);
        const std::vector<std::int32_t> tokens = MakeTokens(22);
        Submit(RequestWithTokens("seed", tokens));
        const std::vector<Chunk> chunks = RunPrefill("seed", 22);
        ASSERT_EQ(chunks.size(), 3u);
        SendFinish("seed");
        AckWriteBacks(PlanOnce());
        EXPECT_EQ(scheduler_->TailEntries(), in_forward ? 0u : 1u);
        const Resume longer = Probe("longer", Extended(tokens, {600, 601, 602, 603}));
        EXPECT_EQ(longer.prefix_tokens, in_forward ? 20 : 22);
        if (in_forward) {
            EXPECT_EQ(longer.state_row.at(0), chunks[2].state_rows[0][2]) << "the finish published the checkpoint";
        }
    }
}

// Without the in-forward checkpoint nothing is dropped, even where another
// publication left the state at the boundary: `aligned` finishes at its
// prompt end 20 and publishes the state there, and `seed` -- those 20 tokens
// and two more -- resumes at 20, publishes its prompt end 22 at its first
// decode and its frontier 25 at its finish, where a prompt repeating the
// reply resumes.
TEST_F(DropDeadCheckpointsSuite, WithoutTheInForwardCheckpointACachedBoundaryDropsNothing) {
    ResetWith(/*in_forward=*/false, /*host_cache=*/false);
    const std::vector<std::int32_t> aligned = MakeTokens(20);
    Submit(RequestWithTokens("aligned", aligned));
    RunPrefill("aligned", 20);
    SendFinish("aligned");
    AckWriteBacks(PlanOnce());

    const std::vector<std::int32_t> tokens = Extended(aligned, {500, 501});
    Submit(RequestWithTokens("seed", tokens));
    const std::vector<Chunk> chunks = RunPrefill("seed", 22);
    ASSERT_EQ(chunks.size(), 1u);
    EXPECT_EQ(chunks[0].prefix_tokens, 20) << "resumes at the state `aligned` published";
    const ExecutionPlan first = Decode("seed", 3);
    EXPECT_EQ(first.pages_to_copy.at("full").size(), 1u) << "the prompt end is published";
    EXPECT_EQ(scheduler_->TailEntries(), 1u);
    SendFinish("seed");
    AckWriteBacks(PlanOnce());
    EXPECT_EQ(scheduler_->TailEntries(), 2u);
    EXPECT_EQ(Probe("continued", Extended(tokens, {900, 901, 902, 77})).prefix_tokens, 25);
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
TEST_F(DropDeadCheckpointsSuite, ReRenderedTurnsResumeAtTheCheckpointsWithNoTailCached) {
    for (const bool in_forward : {false, true}) {
        SCOPED_TRACE(in_forward);
        ResetWith(in_forward, /*host_cache=*/false);
        std::vector<std::int32_t> prompt = MakeTokens(26);
        const std::vector<std::vector<std::int32_t>> next_tokens{{500, 501, 502, 503, 504}, {700, 701}};
        const std::vector<std::int32_t> resumes =
            in_forward ? std::vector<std::int32_t>{0, 24, 28} : std::vector<std::int32_t>{0, 0, 24};
        for (std::size_t turn = 0; turn < resumes.size(); ++turn) {
            SCOPED_TRACE(turn);
            const std::string id = "turn" + std::to_string(turn);
            Submit(RequestWithTokens(id, prompt));
            const std::vector<Chunk> chunks = RunPrefill(id, static_cast<std::int32_t>(prompt.size()));
            ASSERT_FALSE(chunks.empty());
            EXPECT_EQ(chunks.front().prefix_tokens, resumes[turn]);
            Decode(id, 3);
            SendFinish(id);
            AckWriteBacks(PlanOnce());
            if (turn + 1 < resumes.size()) {
                prompt.pop_back();
                prompt.insert(prompt.end(), next_tokens[turn].begin(), next_tokens[turn].end());
            }
        }
        EXPECT_EQ(scheduler_->TailEntries(), in_forward ? 0u : 6u);
        EXPECT_EQ(scheduler_->AvailableLcmBlocks(), config_.device_allocator.NumUsableBlocks());
    }
}

// The rule relies on the pre-tail checkpoint only for a request that resumed
// at or below it. Under a 2-token replay tail, `aligned` publishes the state
// at its prompt end 24 and `short` its prompt end 25, which its checkpoint 20
// does not cover. `next` repeats `short` with two more tokens and resumes at
// that tail 25, past its own checkpoint 24: although the state at 24 is
// cached, its first decode publishes its prompt end 27, where a longer prompt
// resumes.
TEST_F(DropDeadCheckpointsSuite, ARequestThatResumedPastItsCheckpointKeepsItsPromptEnd) {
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
    EXPECT_EQ(scheduler_->TailEntries(), 0u) << "a page-aligned prompt end has no tail";

    const std::vector<std::int32_t> short_prompt = MakeTokens(25);
    Submit(RequestWithTokens("short", short_prompt));
    const std::vector<Chunk> short_chunks = RunPrefill("short", 25);
    ASSERT_EQ(short_chunks.size(), 1u);
    EXPECT_EQ(short_chunks[0].prefix_tokens, 20);
    SendFinish("short");
    AckWriteBacks(PlanOnce());
    EXPECT_EQ(scheduler_->TailEntries(), 1u);

    const std::vector<std::int32_t> next = Extended(short_prompt, {600, 601});
    Submit(RequestWithTokens("next", next));
    const std::vector<Chunk> next_chunks = RunPrefill("next", 27);
    ASSERT_EQ(next_chunks.size(), 1u);
    EXPECT_EQ(next_chunks[0].prefix_tokens, 25) << "resumes at short's prompt-end tail";
    const ExecutionPlan first = Decode("next", 1);
    EXPECT_EQ(first.pages_to_copy.at("full").size(), 1u) << "the prompt end is published";
    EXPECT_EQ(scheduler_->TailEntries(), 2u);
    SendFinish("next");
    AckWriteBacks(PlanOnce());
    EXPECT_EQ(Probe("longer", Extended(next, {602, 603, 604})).prefix_tokens, 27);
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
TEST_F(DropDeadCheckpointsSuite, AnEvictedCheckpointRevivesOnlyAPromptEndPublishedInPlace) {
    constexpr std::int32_t kPrompt = 23;
    const std::vector<std::int32_t> tokens = MakeTokens(kPrompt);
    for (const bool evict_checkpoint : {false, true}) {
        for (const bool decodes : {false, true}) {
            SCOPED_TRACE(testing::Message() << "evict_checkpoint " << evict_checkpoint << ", decodes " << decodes);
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
                ASSERT_NE(batch, nullptr) << "round " << round;
                const auto it = std::ranges::find(batch->request_ids, "seed");
                ASSERT_NE(it, batch->request_ids.end());
                const auto row = static_cast<std::size_t>(it - batch->request_ids.begin());
                Chunk chunk{
                    .prefix_tokens = batch->extend_prefix_lens[row],
                    .tokens = batch->input_lengths[row],
                    .checkpoint_len = batch->extend_state_checkpoint_lens[row],
                    .full_row = batch->BlockTables().at("full").at(row),
                };
                for (const std::string& group : {"state0", "state1", "state2"}) {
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
            ASSERT_EQ(chunks.size(), 12u);
            EXPECT_EQ(chunks[10].prefix_tokens, 20);
            EXPECT_EQ(chunks[10].state_rows[0].at(0), chunks[9].state_rows[0].at(1)) << "the live slot published at 20";
            EXPECT_EQ(scheduler_->GetHostCacheStats().device_evictions.admission.blocks, evict_checkpoint ? 3u : 0u)
                << "the checkpoint's block in each State group";

            if (decodes) {
                const ExecutionPlan first = Decode("seed", 1);
                EXPECT_TRUE(first.pages_to_copy.at("full").empty()) << "the partial page stays the owner's";
                EXPECT_EQ(scheduler_->TailEntries(), 0u);
            }
            SendFinish("seed");
            AckWriteBacks(PlanOnce());
            const bool published = evict_checkpoint && !decodes;
            EXPECT_EQ(scheduler_->TailEntries(), published ? 1u : 0u);
            EXPECT_EQ(Probe("longer", Extended(tokens, {600})).prefix_tokens,
                      published ? kPrompt : (evict_checkpoint ? 0 : 20));
        }
    }
}

// With Host L2 neither reaches Host: once the Device cache is cleared, Host
// holds the six pages and the checkpoint, and a longer prompt resumes from it
// at the checkpoint. Without the in-forward checkpoint Host holds the tails
// at 22 and 25 and their states instead, and the longer prompt resumes at 22.
TEST_F(DropDeadCheckpointsSuite, NeitherReachesHost) {
    for (const bool in_forward : {false, true}) {
        SCOPED_TRACE(in_forward);
        ResetWith(in_forward, /*host_cache=*/true);
        const std::vector<std::int32_t> tokens = MakeTokens(22);
        Submit(RequestWithTokens("seed", tokens));
        RunPrefill("seed", 22);
        Decode("seed", 3);
        SendFinish("seed");
        AckWriteBacks(PlanOnce());
        ASSERT_TRUE(scheduler_->ClearL1Cache());
        EXPECT_EQ(scheduler_->TailEntries(), in_forward ? 0u : 2u);
        EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), in_forward ? 6 + 3 : 6 + 2 + 2 * 3);
        const Resume longer = Probe("longer", Extended(tokens, {600, 601, 602, 603}));
        EXPECT_EQ(longer.prefix_tokens, in_forward ? 20 : 22);
        EXPECT_GT(longer.load_rows, 0) << "a Host hit";
    }
}

// A checkpoint only Host holds covers a prompt end as well. Once the Device
// cache is cleared, `second` -- the seed's first 20 tokens and three new ones
// -- resumes at the checkpoint 20 from Host, and its Device copy is the
// request's private slot 0. Its first decode publishes no prompt end and
// keeps writing its own partial page. A finish on its prefill token instead
// asks whether the checkpoint is still cached, Host answers, and that prompt
// end stays out of the cache as well: a longer prompt resumes at 20, not 23.
TEST_F(DropDeadCheckpointsSuite, ACheckpointOnlyHostHoldsCoversThePromptEnd) {
    for (const bool decodes : {true, false}) {
        SCOPED_TRACE(decodes);
        ResetWith(/*in_forward=*/true, /*host_cache=*/true);
        const std::vector<std::int32_t> tokens = MakeTokens(22);
        Submit(RequestWithTokens("seed", tokens));
        RunPrefill("seed", 22);
        Decode("seed", 1);
        SendFinish("seed");
        AckWriteBacks(PlanOnce());
        ASSERT_TRUE(scheduler_->ClearL1Cache());

        std::vector<std::int32_t> second(tokens.begin(), tokens.begin() + 20);
        second.insert(second.end(), {700, 701, 702});
        Submit(RequestWithTokens("second", second));
        const ExecutionPlan prefill = PlanOnce();
        const ForwardBatch* batch = FindForwardBatch(prefill);
        ASSERT_NE(batch, nullptr);
        EXPECT_EQ(batch->extend_prefix_lens, std::vector<std::int32_t>{20});
        EXPECT_EQ(batch->input_lengths, std::vector<std::int32_t>{3});
        bool loads = false;
        for (const CacheOperation& operation : ExtractCacheOpsOfKind<LoadBackBatch>(prefill)) {
            for (const std::uint32_t id : std::get<LoadBackBatch>(operation).op_ids) {
                SendLoadBackDone(id);
                loads = true;
            }
        }
        EXPECT_TRUE(loads) << "a Host hit";
        AckWriteBacks(prefill);
        SendForwardDone("second", {900});

        const std::size_t tails = scheduler_->TailEntries();
        if (decodes) {
            const ExecutionPlan first = Decode("second", 1);
            EXPECT_TRUE(first.pages_to_copy.at("full").empty()) << "the partial page stays the owner's";
            EXPECT_EQ(scheduler_->TailEntries(), tails);
        }
        SendFinish("second");
        AckWriteBacks(PlanOnce());
        if (!decodes) {
            EXPECT_EQ(scheduler_->TailEntries(), tails) << "the finish at the prompt end publishes no tail";
            EXPECT_EQ(Probe("longer", Extended(second, {600})).prefix_tokens, 20);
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

TEST_F(DropDeadCheckpointsSlidingWindowSuite, EveryTurnResumesAtTheCheckpoint) {
    for (const bool in_forward : {false, true}) {
        SCOPED_TRACE(in_forward);
        ResetWith(in_forward, /*host_cache=*/false);
        const std::vector<std::int32_t> tokens = MakeTokens(22);
        Submit(RequestWithTokens("seed", tokens));
        ASSERT_EQ(RunPrefill("seed", 22).size(), 3u);
        Decode("seed", 3);
        SendFinish("seed");
        AckWriteBacks(PlanOnce());
        EXPECT_EQ(scheduler_->TailEntries(), in_forward ? 0u : 2u);
        EXPECT_EQ(scheduler_->AvailableLcmBlocks(), config_.device_allocator.NumUsableBlocks());
        EXPECT_EQ(Probe("resent", tokens).prefix_tokens, in_forward ? 20 : 0);
        EXPECT_EQ(Probe("longer", Extended(tokens, {600, 601, 602, 603})).prefix_tokens, in_forward ? 20 : 22);
        EXPECT_EQ(Probe("continued", Extended(tokens, {900, 901, 902, 77, 78})).prefix_tokens, in_forward ? 20 : 25);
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

TEST_F(DropDeadCheckpointsFullOnlySuite, AModelWithoutStateGroupsKeepsItsTails) {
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
    EXPECT_EQ(scheduler_->TailEntries(), 2u);

    Submit(RequestWithTokens("hit", {1, 2, 3, 4, 5, 6, 101, 77}));
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(plan);
    ASSERT_NE(batch, nullptr);
    EXPECT_EQ(batch->extend_prefix_lens, std::vector<std::int32_t>{7}) << "resumes at the finish's tail";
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

TEST_F(DropDeadCheckpointsAlignedSuite, NoAlignedCheckpointIsSkipped) {
    struct Case {
        std::int32_t prompt;
        std::int32_t decodes;
        std::size_t tails;
        std::int32_t longer_resumes;
    };
    for (const Case& c : {Case{4100, 2, 0, 4096}, Case{4100, 0, 0, 4096}, Case{4300, 2, 1, 4096},
                          Case{4300, 0, 1, 4096}, Case{8192, 2, 0, 8192}, Case{8192, 0, 0, 8192}}) {
        SCOPED_TRACE(::testing::Message() << "prompt=" << c.prompt << " decodes=" << c.decodes);
        Reset(/*host_cache=*/false, /*decode_width=*/1);
        const std::vector<std::int32_t> tokens = MakeTokens(c.prompt);
        Submit(RequestWithTokens("seed", tokens));
        ASSERT_EQ(PlanAndStateRow("seed").size(), 3u) << "the forward writes the entrance 4096";
        SendForwardDone("seed", {900});
        for (std::int32_t step = 0; step < c.decodes; ++step) {
            ExecutionPlan plan;
            PlanAndStateRow("seed", &plan);
            if (step == 0) {
                const bool publishes_tail = c.prompt == 4300;
                EXPECT_EQ(plan.pages_to_copy.at("full").size(), publishes_tail ? 1u : 0u)
                    << "the owner moves off a published partial page";
            }
            SendForwardDone("seed", {901 + step});
        }
        SendFinish("seed");
        AckWriteBacks(PlanOnce());
        EXPECT_EQ(scheduler_->TailEntries(), c.tails);

        EXPECT_EQ(Probe("resent", tokens).prefix_tokens, 4096);
        std::vector<std::int32_t> longer = tokens;
        longer.insert(longer.end(), {600, 601, 602, 603});
        EXPECT_EQ(Probe("longer", longer).prefix_tokens, c.longer_resumes);
        std::vector<std::int32_t> continued = tokens;
        continued.insert(continued.end(), {900, 901, 77});
        EXPECT_EQ(Probe("continued", continued).prefix_tokens, c.longer_resumes);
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
            EXPECT_EQ(batch->request_ids, std::vector<std::string>{id});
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
        EXPECT_TRUE(handoff.remote_decode.has_value());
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
TEST_F(DropShortPromptEndsSuite, AShortPromptEndIsNotPublished) {
    for (const bool drop : {false, true}) {
        SCOPED_TRACE(drop);
        ResetWith(drop);
        EXPECT_EQ(Turn("short", MakeTokens(6)), 0);
        EXPECT_EQ(scheduler_->TailEntries(), drop ? 0u : 1u);
        EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), drop ? 1 : 1 + 1 + 3)
            << "the page; or the page, the tail's KV block and three states";
        EXPECT_EQ(Probe("longer", Extend(MakeTokens(6), 70, 4)).prefix_tokens, drop ? 0 : 6);
        EXPECT_EQ(scheduler_->AvailableLcmBlocks(), config_.device_allocator.NumUsableBlocks())
            << "every block is cache-only or free";
    }
}

// Nothing before the PD ACK depends on the drop: with the flag or without
// it, the admission reserves no copy-in block for the prompt end, which no
// first decode publishes on this role, and the remote decode that hands the
// prompt off publishes no tail. Only the ACK's publication differs.
TEST_F(DropShortPromptEndsSuite, OnlyThePdAckDecidesAShortPromptEnd) {
    for (const bool drop : {false, true}) {
        SCOPED_TRACE(drop);
        ResetWith(drop);
        Submit(RequestWithTokens("short", MakeTokens(6)));
        SendBootstrapped("short");
        const ExecutionPlan prefill = PlanOnce();
        ASSERT_NE(FindForwardBatch(prefill), nullptr);
        EXPECT_EQ(HeldOutsideTables(), 0) << "no copy-in block";
        AckWriteBacks(prefill);
        SendForwardDone("short", {900});
        const ExecutionPlan handoff = PlanOnce();
        ASSERT_TRUE(handoff.remote_decode.has_value());
        EXPECT_EQ(scheduler_->TailEntries(), 0u) << "the hand-off publishes no tail";
        EXPECT_EQ(HeldOutsideTables(), 0);
        AckWriteBacks(handoff);
        SendPdSucceeded("short");
        AckWriteBacks(PlanOnce());
        EXPECT_EQ(scheduler_->TailEntries(), drop ? 0u : 1u);
    }
}

// The same under write-back, where nothing reaches the Host at publication,
// on a Device of nine usable blocks: the 20-token contender's admission
// (6 KV pages including its decode slot + 3 live State blocks = 9) evicts the
// short prompt's cache. Without the flag that is a checkpoint boundary -- the
// tail at 6 with its states, over the first page -- written back whole, so a
// longer prompt still resumes at 6, from the Host. With it the lone page has
// no checkpoint at or under it: it leaves as a dead entry, never written back.
TEST_F(DropShortPromptEndsSuite, UnderWriteBackADroppedShortPromptEndWritesNothingBack) {
    device_pages_ = 10;
    write_policy_ = SchedulerConfig::HostWritePolicy::kWriteBack;
    for (const bool drop : {false, true}) {
        SCOPED_TRACE(drop);
        ResetWith(drop);
        Turn("short", MakeTokens(6));
        EXPECT_EQ(scheduler_->TailEntries(), drop ? 0u : 1u);
        EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), 0) << "nothing is stored at publication";
        Turn("contender", MakeTokens(20, 9000));
        const HostCacheStats stats = scheduler_->GetHostCacheStats();
        EXPECT_EQ(stats.eviction_stores.blocks.at(0), drop ? 0u : 2u) << "the page and the tail's KV block";
        for (std::size_t group = 1; group < 4; ++group) {
            EXPECT_EQ(stats.eviction_stores.blocks.at(group), drop ? 0u : 1u) << "the tail's state";
        }
        EXPECT_EQ(stats.dead_entries_not_written_back, drop ? 1u : 0u) << "the lone page";
        const Resume longer = Probe("longer", Extend(MakeTokens(6), 70, 1));
        EXPECT_EQ(longer.prefix_tokens, drop ? 0 : 6);
        EXPECT_EQ(longer.load_rows, drop ? 0 : 5) << "the page, the tail's KV block and three states";
    }
}

// A page-aligned short prompt end is a chain boundary a longer prompt resumes
// from: the 8-token prompt keeps its state at 8.
TEST_F(DropShortPromptEndsSuite, AnAlignedShortPromptEndKeepsItsState) {
    ResetWith(/*drop=*/true);
    Turn("aligned", MakeTokens(8));
    EXPECT_EQ(Probe("longer", Extend(MakeTokens(8), 70, 4)).prefix_tokens, 8);
}

// A prompt long enough for a pre-tail checkpoint is the dead-checkpoint
// rule's alone: the 22-token prompt's end is covered by its checkpoint 20
// either way, and a longer prompt resumes there.
TEST_F(DropShortPromptEndsSuite, ALongPromptIsUnchanged) {
    for (const bool drop : {false, true}) {
        SCOPED_TRACE(drop);
        ResetWith(drop);
        Turn("long", MakeTokens(22));
        EXPECT_EQ(scheduler_->TailEntries(), 0u);
        EXPECT_EQ(Probe("longer", Extend(MakeTokens(22), 70, 4)).prefix_tokens, 20);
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

TEST_F(DropShortPromptEndsFullOnlySuite, AModelWithoutStateGroupsKeepsItsShortPromptEnds) {
    ResetWith(/*drop=*/true);
    Turn("short", MakeTokens(6));
    EXPECT_EQ(scheduler_->TailEntries(), 1u);
    Submit(RequestWithTokens("longer", Extend(MakeTokens(6), 70, 4)));
    SendBootstrapped("longer");
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(plan);
    ASSERT_NE(batch, nullptr);
    EXPECT_EQ(batch->extend_prefix_lens, std::vector<std::int32_t>{6}) << "resumes at the prompt end's tail";
}

// The superseded-input mark stands for a long turn. Under a 2-token replay
// tail the 25-token t1 ends past the page its checkpoint 20 starts, so
// nothing covers its end and it publishes its tail at 25. t2, t1 and three
// more tokens, resumes at that tail -- past its own checkpoint 24, so its
// page-aligned end 28 is published as ever -- and its finish marks the tail
// superseded, with the flag or without it, under either Host write policy.
// The contender's first chunk needs the room of one tail: the marked one
// leaves, as t2's reclaim, and a prompt continuing t2 resumes at 28.
TEST_F(DropShortPromptEndsSuite, ALongTurnStillSupersedesTheTailItResumedFrom) {
    replay_tokens_ = 2;
    device_pages_ = 23;
    for (const auto policy :
         {SchedulerConfig::HostWritePolicy::kWriteThrough, SchedulerConfig::HostWritePolicy::kWriteBack}) {
        for (const bool drop : {false, true}) {
            SCOPED_TRACE(testing::Message() << "policy " << static_cast<int>(policy) << ", drop " << drop);
            write_policy_ = policy;
            ResetWith(drop);
            const std::vector<std::int32_t> t1 = MakeTokens(25);
            EXPECT_EQ(Turn("t1", t1), 0);
            EXPECT_EQ(scheduler_->TailEntries(), 1u) << "the uncovered prompt end at 25";
            const std::vector<std::int32_t> t2 = Extend(t1, 100, 3);
            EXPECT_EQ(Turn("t2", t2), 25);
            EXPECT_EQ(scheduler_->GetHostCacheStats().device_evictions.request_reclaim.blocks, 0u);
            Turn("contender", MakeTokens(8, 9000));
            EXPECT_EQ(scheduler_->GetHostCacheStats().device_evictions.request_reclaim.blocks, 4u)
                << "the tail at 25: its KV block and three states";
            EXPECT_EQ(Probe("t2-next", Extend(t2, 200, 3)).prefix_tokens, 28);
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

TEST_F(DropShortPromptEndsL3Suite, ADroppedShortPromptEndSupersedesNoInput) {
    device_pages_ = 10;
    for (const bool drop : {false, true}) {
        SCOPED_TRACE(drop);
        ResetWith(drop);
        Submit(RequestWithTokens("s1", Extend(MakeTokens(6), 70, 1)));
        SendBootstrapped("s1");
        Tick(1, /*allow_forward=*/false, /*allow_storage=*/true);
        const std::vector<StorageOperation> queries = StorageOps(PlanOnce());
        ASSERT_EQ(queries.size(), 1u);
        const auto& query = std::get<StorageQueryOperation>(queries.front());
        StorageDone(query.op_id, std::vector<std::uint8_t>(query.keys.size(), 1));
        const std::vector<StorageOperation> gets = StorageOps(PlanOnce());
        ASSERT_EQ(gets.size(), 1u);
        const auto& get = std::get<StorageGetOperation>(gets.front());
        ASSERT_EQ(get.keys.size(), 5u) << "the page, the tail's KV block and three states";
        std::vector<std::uint8_t> read;
        for (const CacheKey& key : get.keys) {
            read.push_back(key.group_id == 0 ? 1 : 0);  // the state objects fail
        }
        StorageDone(get.op_id, read);
        Tick(2, /*allow_forward=*/true, /*allow_storage=*/false);
        const ExecutionPlan first = PlanOnce();
        const ForwardBatch* batch = FindForwardBatch(first);
        ASSERT_NE(batch, nullptr);
        ASSERT_EQ(batch->extend_prefix_lens.at(0), 0) << "no state to resume at";
        ASSERT_EQ(batch->input_lengths.at(0), 6) << "cut at the KV junction";
        AckLoads(first);
        AckWriteBacks(first);
        SendForwardDone("s1");
        EXPECT_EQ(Prefill("s1", 7), 6);
        HandOff("s1");
        ASSERT_EQ(scheduler_->TailEntries(), drop ? 1u : 2u) << "the junction at 6; s1's own end at 7 without the flag";

        std::int32_t s2_load_rows = 0;
        ASSERT_EQ(Turn("s2", Extend(MakeTokens(6), 80, 1), &s2_load_rows), 6) << "the tail at 6";
        EXPECT_EQ(s2_load_rows, 1) << "the tail's KV block, from the Host";
        Turn("contender", MakeTokens(8, 9000));
        const CacheEvictor::DeviceEvictionStats evictions = scheduler_->GetHostCacheStats().device_evictions;
        EXPECT_EQ(evictions.request_reclaim.blocks, drop ? 0u : 3u) << "the tail at 6: its three states";
        EXPECT_GT(evictions.admission.blocks, 0u);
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
        ASSERT_TRUE_OR_RETURN(batch != nullptr && std::ranges::find(batch->request_ids, id) != batch->request_ids.end(),
                              {});
        EXPECT_TRUE(CompletingPrefillsFormAPrefix(*batch));
        std::pair<std::pair<std::int32_t, std::int32_t>, std::int32_t> chunk;
        for (std::size_t row = 0; row < batch->NumExtends(); ++row) {
            const std::int32_t end = batch->extend_prefix_lens[row] + batch->input_lengths[row];
            const bool complete = end == batch->prefill_lengths[row];
            if (batch->request_ids[row] == id) {
                chunk = {{batch->extend_prefix_lens[row], end}, batch->extend_state_checkpoint_lens[row]};
            } else {
                EXPECT_TRUE(complete) << batch->request_ids[row] << " is carried whole";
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

TEST_F(StateCheckpointInForwardYieldSuite, TheChunkAfterOneThatGaveWayStillWritesTheCheckpoint) {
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
    EXPECT_EQ(chunks, (std::vector<std::pair<std::int32_t, std::int32_t>>{{0, 4}, {4, 12}, {12, 16}, {16, 22}}));
    EXPECT_EQ(checkpoint_lens, (std::vector<std::int32_t>{0, 0, 0, 4}));
    ASSERT_GT(checkpoint_block, 0);
    const ExecutionPlan handoff = PlanOnce();
    ASSERT_TRUE(handoff.remote_decode.has_value());
    AckWriteBacks(handoff);

    Submit(RequestWithTokens("resent", tokens));
    SendBootstrapped("resent");
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(plan);
    ASSERT_NE(batch, nullptr);
    ASSERT_EQ(batch->request_ids, std::vector<std::string>{"resent"});
    EXPECT_EQ(batch->extend_prefix_lens, std::vector<std::int32_t>{20});
    EXPECT_EQ(StateRow(*batch, "state0", "resent").at(0), checkpoint_block) << "resumes from the in-forward checkpoint";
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

TEST_F(StateCheckpointInForwardServingYieldSuite, ChunksThatGiveWayEndOnPagesBeforeTheCheckpoint) {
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
        ASSERT_NE(batch, nullptr);
        batches.push_back(batch->request_ids);
    }
    EXPECT_EQ(chunks, (std::vector<std::pair<std::int32_t, std::int32_t>>{{0, 15360}, {15360, 30720}, {30720, 40960}}));
    EXPECT_EQ(checkpoint_lens, (std::vector<std::int32_t>{0, 0, 40704 - 30720}));
    EXPECT_EQ(batches,
              (std::vector<std::vector<std::string>>{{"short0", "first"}, {"short1", "first"}, {"first", "short2"}}))
        << "every round's prompt runs in the same forward";
    const ExecutionPlan handoff = PlanOnce();
    ASSERT_TRUE(handoff.remote_decode.has_value());
    AckWriteBacks(handoff);

    Submit(RequestWithTokens("resent", tokens));
    SendBootstrapped("resent");
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(plan);
    ASSERT_NE(batch, nullptr);
    ASSERT_EQ(batch->request_ids, std::vector<std::string>{"resent"});
    EXPECT_EQ(batch->extend_prefix_lens, std::vector<std::int32_t>{40704}) << "resumes from the in-forward checkpoint";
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
            ASSERT_TRUE_OR_RETURN(batch != nullptr && batch->request_ids.size() == 2u, out);
            const auto row =
                static_cast<std::size_t>(std::ranges::find(batch->request_ids, id) - batch->request_ids.begin());
            ASSERT_TRUE_OR_RETURN(row < 2u, out);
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
TEST_F(StateCheckpointInForwardMixedSuite, ChunksNearTheBoundaryEndOnAPageUnderABudgetCutShort) {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    StartDecoding();
    const std::vector<std::int32_t> tokens = MakeTokens(22);
    Submit(RequestWithTokens("seed", tokens));
    const MixedPrefill prefill = RunPrefillBesideTheDecode("seed", 22);
    EXPECT_EQ(prefill.chunks,
              (std::vector<std::pair<std::int32_t, std::int32_t>>{{0, 7}, {7, 12}, {12, 16}, {16, 22}}));
    EXPECT_EQ(prefill.checkpoint_len, 4);
    SendFinish("seed");
    AckWriteBacks(PlanOnce());

    const Resume resent = Probe("resent", tokens);
    EXPECT_EQ(resent.prefix_tokens, 20);
    EXPECT_EQ(resent.state_row.at(0), prefill.checkpoint_block) << "resumes from the in-forward checkpoint";
}

// A junction before the boundary fixes where a later chunk starts: the
// 22-token prompt shares a cached 24-token prompt's first four pages but no
// state checkpoint below them, so it resumes at 0 with the junction at 16.
// [7, 14) keeps its budget rather than end on the page at 12, the junction
// cuts [14, 16), and the chunk [16, 22) writes the checkpoint.
TEST_F(StateCheckpointInForwardMixedSuite, AJunctionBeforeTheBoundaryLeavesTheChunksBeforeItWhole) {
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
    EXPECT_EQ(prefill.chunks,
              (std::vector<std::pair<std::int32_t, std::int32_t>>{{0, 7}, {7, 14}, {14, 16}, {16, 22}}));
    EXPECT_EQ(prefill.checkpoint_len, 4);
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

TEST_F(StateCheckpointInForwardTightPoolSuite, AChunkEndsAtTheBoundaryWhenTheCheckpointBlockDoesNotFit) {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    Submit(RequestWithTokens("prefix", MakeTokens(8)));
    RunPrefill("prefix", 8);
    SendFinish("prefix");
    AckWriteBacks(PlanOnce());

    const std::vector<std::int32_t> tokens = MakeTokens(14);
    Submit(RequestWithTokens("seed", tokens));
    const std::vector<Chunk> chunks = RunPrefill("seed", 14);
    ASSERT_EQ(chunks.size(), 2u) << "no room for the checkpoint's block: a cut at 12";
    EXPECT_EQ(chunks[0].prefix_tokens, 8);
    EXPECT_EQ(chunks[0].tokens, 4);
    EXPECT_EQ(chunks[1].tokens, 2);
    for (const Chunk& chunk : chunks) {
        EXPECT_EQ(chunk.checkpoint_len, 0);
        EXPECT_EQ(chunk.state_rows[0].size(), 2u);
    }
    SendFinish("seed");
    AckWriteBacks(PlanOnce());

    const Resume resent = Probe("resent", tokens);
    EXPECT_EQ(resent.prefix_tokens, 12);
    EXPECT_EQ(resent.state_row.at(0), chunks[0].state_rows[0][1]) << "the live slot of the chunk ending at 12";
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

TEST_F(StateCheckpointInForwardRetractionSuite, ARetractionPublishesTheCheckpointAndHoldsNoDeviceBlock) {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    const std::vector<std::int32_t> tokens = MakeTokens(26);
    Submit(RequestWithTokens("seed", tokens));
    std::int32_t checkpoint_block = 0;
    for (const std::int32_t end : {8, 16, 24}) {
        const ExecutionPlan plan = PlanOnce();
        const ForwardBatch* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr);
        ASSERT_EQ(batch->request_ids, std::vector<std::string>{"seed"});
        ASSERT_EQ(batch->extend_prefix_lens.at(0) + batch->input_lengths.at(0), end);
        if (end == 24) {
            EXPECT_EQ(batch->extend_state_checkpoint_lens.at(0), 4) << "the state after position 16 + 4";
            const std::vector<std::int32_t> row = StateRow(*batch, "state0", "seed");
            ASSERT_EQ(row.size(), 3u);
            checkpoint_block = row[2];
        }
        SendForwardDone("seed");
    }

    const ExecutionPlan retraction = PlanOnce();
    ASSERT_EQ(scheduler_->RetractedSize(), 1u);
    AckImageStores(retraction);
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), config_.device_allocator.NumUsableBlocks())
        << "the suspended request holds no Device block; the index keeps the checkpoint";

    const ExecutionPlan readmit = PlanOnce();
    ASSERT_NE(FindRestore(readmit), nullptr);
    AckRestores(readmit);
    const ExecutionPlan last = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(last);
    ASSERT_NE(batch, nullptr);
    EXPECT_EQ(batch->extend_prefix_lens, std::vector<std::int32_t>{24});
    EXPECT_EQ(batch->extend_state_checkpoint_lens, std::vector<std::int32_t>{0});
    SendForwardDone("seed", {900});
    SendFinish("seed");
    AckWriteBacks(PlanOnce());

    const Resume resent = Probe("resent", tokens);
    EXPECT_EQ(resent.prefix_tokens, 20);
    EXPECT_EQ(resent.state_row.at(0), checkpoint_block) << "resumes from the checkpoint the retraction published";
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), config_.device_allocator.NumUsableBlocks())
        << "every block is cache-only or free";
}

// A request that finishes right after its prefill (a one-token budget) never
// rotates: finish publishes slot 1 as the prefill wrote it -- the state after
// the prompt -- and the partial KV block in place, and a longer prompt resumes
// from exactly those blocks.
TEST_F(StateCheckpointSuite, FinishRightAfterPrefillPublishesThePrefillsLiveSlotInPlace) {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    Submit(RequestSpec{.request_id = "r", .tokens = MakeTokens(7), .max_new_tokens = 1});
    const ExecutionPlan prefill = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(prefill);
    ASSERT_NE(batch, nullptr);
    const std::vector<std::int32_t> state_row = StateRow(*batch, "state0", "r");
    const std::vector<std::int32_t> full_row = batch->BlockTables().at("full").at(0);
    ASSERT_EQ(state_row.size(), 2u);
    ASSERT_EQ(full_row.size(), 2u);  // [0,4) [4,8): seven prompt tokens and the decode slot
    SendForwardDone("r", {101});
    SendFinish("r");  // no decode step ran: computed tokens 7, frontier inside block 1
    PlanOnce();
    EXPECT_EQ(scheduler_->TailEntries(), 1u);

    // [1..7, 77] resumes at 7: slot 0 is the block the prefill wrote as its
    // live slot, and the KV tail copy is made from the prefill's own block.
    Submit(RequestWithTokens("hit", {1, 2, 3, 4, 5, 6, 7, 77}));
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* hit = FindForwardBatch(plan);
    ASSERT_NE(hit, nullptr);
    EXPECT_EQ(hit->extend_prefix_lens, std::vector<std::int32_t>{7});
    EXPECT_EQ(StateRow(*hit, "state0", "hit").at(0), state_row.at(1)) << "the prefill's live slot, not its input";
    ASSERT_EQ(plan.pages_to_copy.at("full").size(), 1u);
    EXPECT_EQ(plan.pages_to_copy.at("full").front().first, full_row.at(1)) << "the partial block as written";
    EXPECT_EQ(hit->BlockTables().at("full").at(0).at(0), full_row.at(0));
}

// A finish lands on the sampled token while, under the overlap schedule, the
// decode consuming that token is already dispatched. The request parks in
// Finishing with its pages; nothing is published at 8, where the live slot is
// being written. When that decode's result lands the frontier is 9 (102
// consumed, 103 the unconsumed sample) and the request settles there in the
// same advance: the state the decode wrote, the KV tail [8, 9), the pages
// released.
TEST_F(StateCheckpointSuite, FinishWithAForwardInFlightSettlesAtTheFrontierThatForwardLands) {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    Submit(RequestSpec{.request_id = "r", .tokens = MakeTokens(7), .max_new_tokens = 8});
    ASSERT_NE(FindForwardBatch(PlanOnce()), nullptr);
    SendForwardDone("r", {101});
    ASSERT_NE(FindForwardBatch(PlanOnce()), nullptr);  // first decode: publishes the state at 7, rotates
    SendForwardDone("r", {102});
    const ExecutionPlan second = PlanOnce();  // second decode, in flight: writes slot 1 in place
    const ForwardBatch* batch = FindForwardBatch(second);
    ASSERT_NE(batch, nullptr);
    const std::vector<std::int32_t> live = StateRow(*batch, "state0", "r");
    const std::int32_t held = scheduler_->AvailableLcmBlocks();
    SendFinish("r");  // decided on 102, which the decode in flight consumes
    PlanOnce();
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), held) << "the pages stay held while a forward is out";
    EXPECT_EQ(scheduler_->TailEntries(), 1u) << "only the prompt end's tail; nothing published at 8";

    SendForwardDone("r", {103});  // lands: the request settles at 9
    EXPECT_EQ(scheduler_->TailEntries(), 2u);
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), config_.device_allocator.NumUsableBlocks())
        << "every block is cache-only or free";
    const Resume resume = Probe("hit", {1, 2, 3, 4, 5, 6, 7, 101, 102, 77});
    EXPECT_EQ(resume.prefix_tokens, 9);
    EXPECT_EQ(resume.state_row.at(0), live.at(1)) << "the live slot the in-flight decode wrote";
}

// A finish with no forward out settles with the Finish event itself, as it
// always did: the frontier's tail and state are published and the pages
// released before the next plan.
TEST_F(StateCheckpointSuite, AQuiescentFinishSettlesWithTheFinishEvent) {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    Submit(RequestWithTokens("r", MakeTokens(6)));
    PlanOnce();
    SendForwardDone("r", {101});
    PlanOnce();  // first decode
    SendForwardDone("r", {102});
    EXPECT_EQ(scheduler_->TailEntries(), 1u);
    SendFinish("r");
    EXPECT_EQ(scheduler_->TailEntries(), 2u) << "the frontier's tail";
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), config_.device_allocator.NumUsableBlocks());
    EXPECT_EQ(Probe("hit", {1, 2, 3, 4, 5, 6, 101, 77}).prefix_tokens, 7);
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
TEST_F(PaddedFirstDecodeSuite, AFinishBehindAPaddedFirstDecodePublishesThePromptEndFromSlotZero) {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    const std::vector<std::int32_t> prompt = MakeTokens(6);
    Submit(RequestSpec{.request_id = "a", .tokens = prompt, .max_new_tokens = 8});
    Submit(RequestSpec{.request_id = "b", .tokens = prompt, .max_new_tokens = 1});
    ASSERT_NE(FindForwardBatch(PlanOnce()), nullptr);  // both prefills
    const ExecutionPlan first_decodes = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(first_decodes);
    ASSERT_NE(batch, nullptr);
    const std::vector<std::int32_t> a_row = StateRow(*batch, "state0", "a");
    const std::vector<std::int32_t> b_row = StateRow(*batch, "state0", "b");
    ASSERT_GT(b_row.at(0), 0) << "b's prompt-end state, rotated into slot 0";
    ASSERT_EQ(b_row.at(0), a_row.at(0)) << "both requests pin the canonical prompt-end checkpoint";
    SendForwardDone("a", {101});
    SendForwardDone("b", {102});
    SendFinish("b");  // its first token reached its limit; its first decode is out
    Submit(RequestSpec{.request_id = "long", .tokens = MakeTokens(12, 100), .max_new_tokens = 1});
    const ExecutionPlan evicting = PlanOnce();  // a's second decode and the long prompt
    batch = FindForwardBatch(evicting);
    ASSERT_NE(batch, nullptr);
    ASSERT_EQ(batch->request_ids, (std::vector<std::string>{"long", "a"}));
    SendForwardDone("a", {103});
    SendForwardDone("b");  // the padding row keeps no token: b settles at the prompt end
    SendForwardDone("long", {104});
    SendAbortEvent("a");
    SendFinish("long");

    std::vector<std::int32_t> next = prompt;
    next.push_back(77);
    const Resume resume = Probe("next", next);
    EXPECT_EQ(resume.prefix_tokens, 6);
    EXPECT_EQ(resume.state_row.at(0), b_row.at(0))
        << "b publishes the prompt-end checkpoint, not the fresh slot " << b_row.at(1) << " no forward wrote";
}

// An abort of a finishing request releases its pages without publishing.
TEST_F(StateCheckpointSuite, AnAbortWhileFinishingPublishesNothing) {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    Submit(RequestWithTokens("r", MakeTokens(6)));
    PlanOnce();
    SendForwardDone("r", {101});
    PlanOnce();  // decode in flight
    SendFinish("r");
    AbortAndRetire("r");
    EXPECT_EQ(scheduler_->TailEntries(), 1u) << "the prompt end only";
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), config_.device_allocator.NumUsableBlocks());
    EXPECT_EQ(Probe("miss", {1, 2, 3, 4, 5, 6, 101, 77}).prefix_tokens, 6);
}

TEST_F(StateCheckpointSuite, AbortReleasesBothSlotsAndPublishesNothing) {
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
    EXPECT_EQ(scheduler_->EmptyLcmBlocks(), empty - 2 - 3);
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), empty) << "all of them evictable";
}

TEST_F(StateCheckpointSuite, SpeculativeDecodeWritesTheLiveSlotInPlace) {
    Reset(/*host_cache=*/false, /*decode_width=*/3);
    Submit(RequestWithTokens("r", MakeTokens(6)));
    PlanOnce();
    SendForwardDone("r", {101});
    const std::vector<std::int32_t> first = PlanAndStateRow("r");
    ASSERT_GT(first[0], 0);
    ASSERT_GT(first[1], 0);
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
        EXPECT_EQ(PlanAndStateRow("r"), (std::vector<std::int32_t>{0, first[1]}))
            << "verify widths grow the KV table, never the state table";
    }
}

TEST_F(StateCheckpointSuite, AStateCheckpointLeavesWithItsKvTail) {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    Submit(RequestWithTokens("r", MakeTokens(6)));
    PlanOnce();
    SendForwardDone("r", {101});
    PlanOnce();  // prompt end: tail [5 6] and the state at 6 published
    SendForwardDone("r", {102});
    SendFinish("r");
    PlanOnce();
    ASSERT_EQ(scheduler_->TailEntries(), 2u);
    EXPECT_EQ(Probe("hit", {1, 2, 3, 4, 5, 6, 77}).prefix_tokens, 6);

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
    EXPECT_EQ(scheduler_->TailEntries(), 0u) << "r's tails were evicted with their blocks";
    EXPECT_EQ(Probe("miss", {1, 2, 3, 4, 5, 6, 77}).prefix_tokens, 0);
}

TEST_F(StateCheckpointSuite, AHostCheckpointLoadsIntoSlotZero) {
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    Submit(RequestWithTokens("r", MakeTokens(6)));
    AckWriteBacks(PlanOnce());
    SendForwardDone("r", {101});
    AckWriteBacks(PlanOnce());  // prompt end: page, tail and the three states stream to Host
    SendForwardDone("r", {102});
    SendFinish("r");
    AckWriteBacks(PlanOnce());
    EXPECT_GE(scheduler_->HostPoolCachedBlocks(), 1 + 1 + 3);
    ASSERT_TRUE(scheduler_->ClearL1Cache());

    // The Host tier matches the prompt-end checkpoint: the state loads into a
    // fresh slot 0 and the KV tail into private pages.
    const Resume host_hit = Probe("hit", {1, 2, 3, 4, 5, 6, 77});
    EXPECT_EQ(host_hit.prefix_tokens, 6);
    EXPECT_GT(host_hit.state_row.at(0), 0);
    EXPECT_GT(host_hit.state_row.at(1), 0);
    EXPECT_EQ(host_hit.load_rows, 1 + 1 + 3) << "page, tail block and one state per group";
}

// The Host-suffix rule (a hit is a Device KV prefix plus a Host suffix) through
// the scheduler. A Host hit publishes the KV pages it loads on the Device but
// keeps its loaded checkpoint private, so the next prompt finds the KV of h0,
// h1 on the Device and the checkpoint at 8 on the Host alone. It resumes at 8
// and loads only the three checkpoints -- the Device's pages are claimed, not
// reloaded -- and counts as a Host win that loads no KV and gains the whole
// hit.
TEST_F(StateCheckpointSuite, ADeviceKvHitLoadsOnlyTheHostCheckpoint) {
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    Submit(RequestWithTokens("r", MakeTokens(8)));
    AckWriteBacks(PlanOnce());
    SendForwardDone("r", {101});
    AckWriteBacks(PlanOnce());  // prompt end: two pages and the three states stream to Host
    SendForwardDone("r", {102});
    SendFinish("r");
    AckWriteBacks(PlanOnce());
    ASSERT_TRUE(scheduler_->ClearL1Cache());

    std::vector<std::int32_t> prompt = MakeTokens(8);
    prompt.push_back(77);
    const Resume warm = Probe("warm", prompt);
    EXPECT_EQ(warm.prefix_tokens, 8);
    EXPECT_EQ(warm.load_rows, 2 + 3) << "two pages and one state per group";
    const HostCacheStats before = scheduler_->GetHostCacheStats();
    const Resume hit = Probe("hit", prompt);
    const HostCacheStats after = scheduler_->GetHostCacheStats();
    EXPECT_EQ(hit.prefix_tokens, 8);
    EXPECT_GT(hit.state_row.at(0), 0);
    EXPECT_EQ(hit.load_rows, 3) << "one state per group";
    EXPECT_EQ(after.prefix_loads.ops - before.prefix_loads.ops, 1u);
    EXPECT_EQ(after.prefix_hits.host_hit_tokens - before.prefix_hits.host_hit_tokens, 0u);
    EXPECT_EQ(after.prefix_hits.host_gain_tokens - before.prefix_hits.host_gain_tokens, 8u);
}

// A Host hit publishes its extension pages on the Device; the next prompt
// resumes on them and loads only the Host pages and checkpoints beyond them
// (BoundaryTreeCoordinatorTest.AHostExtensionKeepsItsPagesLinkedToTheirParents
// checks the tree nodes they leave).
TEST_F(StateCheckpointSuite, AHostHitResumesOnAnEarlierHostHitsPages) {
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
    ASSERT_TRUE(scheduler_->ClearL1Cache());

    // A Host hit at 8 brings pages 0 and 1 back to the Device; the next
    // prompt resumes at 16 on them plus the Host's pages 2 and 3, which its
    // admission publishes on the Device.
    std::vector<std::int32_t> prompt = MakeTokens(8);
    prompt.push_back(77);
    ASSERT_EQ(Probe("warm", prompt).prefix_tokens, 8);
    prompt = MakeTokens(16);
    prompt.push_back(77);
    const Resume hit = Probe("hit", prompt);
    EXPECT_EQ(hit.prefix_tokens, 16);
    EXPECT_EQ(hit.load_rows, 2 + 3) << "pages 2 and 3 and one state per group";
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
TEST_F(StateOnlySuite, NoKvGroupMeansNoJunctionCut) {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    Submit(RequestWithTokens("r", MakeTokens(7)));
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(plan);
    ASSERT_NE(batch, nullptr);
    EXPECT_EQ(batch->input_lengths, std::vector<std::int32_t>{7});
    const std::vector<std::int32_t> row = StateRow(*batch, "state0", "r");
    EXPECT_EQ(row.at(0), 0) << "a cold-start chunk leaves slot 0 null";
    EXPECT_EQ(plan.pages_to_zero.at("state0"), std::vector<std::int32_t>{row.at(1)});
    SendForwardDone("r", {101});
    SendFinish("r");
    PlanOnce();

    // The prompt-end checkpoint at 7 is the only one: a longer prompt sharing
    // the seven tokens resumes there, one sharing fewer resumes at zero.
    EXPECT_EQ(Probe("hit", {1, 2, 3, 4, 5, 6, 7, 88, 89}).prefix_tokens, 7);
    EXPECT_EQ(Probe("shorter", {1, 2, 3, 4, 5, 66, 67}).prefix_tokens, 0);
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
TEST_F(StateCapacitySuite, PromptsFillingThePoolNeverWedgeAtTheirFirstDecode) {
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
    EXPECT_EQ(finished.size(), specs.size()) << "every request finished";
    PlanOnce();
    EXPECT_EQ(scheduler_->WaitingSize(), 0u);
    EXPECT_EQ(scheduler_->DecodingSize(), 0u);
    EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);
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

TEST_F(StateRetractionSuite, TheImageCarriesBothSlotsAndRestoresTheLiveOneAsACopy) {
    Submit(RequestWithTokens("r", MakeTokens(6)));
    AckWriteBacks(PlanOnce());  // plan 1: prefill
    SendForwardDone("r", {101});
    ExecutionPlan plan;
    const std::vector<std::int32_t> first = PlanAndStateRow("r", &plan);  // plan 2: first decode
    SendForwardDone("r", {102});
    const std::vector<std::int32_t> second = PlanAndStateRow("r", &plan);  // plan 3: slot 0 released
    EXPECT_EQ(second, (std::vector<std::int32_t>{0, first[1]}));
    SendForwardDone("r", {103});

    // Plan 4 retracts r = [1..6, 101, 102, 103], frontier 8: the page
    // [101 102] completes, the state the decodes wrote is published as the
    // checkpoint at 8 and rides L2 like the KV pages; the pool carries only
    // the blob.
    const ExecutionPlan retraction = PlanOnce();
    ASSERT_EQ(scheduler_->RetractedSize(), 1u);
    const SnapshotStoreBatch* store = FindSnapshotStore(retraction);
    ASSERT_NE(store, nullptr);
    EXPECT_TRUE(store->src_pages.at(0).empty());
    AckImageStores(retraction);

    const ExecutionPlan readmit = PlanOnce();
    const SnapshotRestoreBatch* restore = FindRestore(readmit);
    ASSERT_NE(restore, nullptr);
    ASSERT_EQ(restore->request_ids, std::vector<std::string>{"r"});
    // Every state row is slot 1 restored as a private copy: an unkeyed L2
    // row, since the resumed request keeps writing it.
    std::int32_t state_rows = 0;
    for (std::size_t i = 0; i < restore->group_ids.at(0).size(); ++i) {
        if (restore->group_ids.at(0)[i] == 0) {
            continue;
        }
        ++state_rows;
        EXPECT_EQ(restore->source_tiers.at(0)[i], static_cast<std::uint8_t>(HostTier::kL2));
        EXPECT_TRUE(restore->content_hashes.at(0)[i].empty());
    }
    EXPECT_EQ(state_rows, 3);
    AckRestores(readmit);
    const std::vector<std::int32_t> resumed = PlanAndStateRow("r");
    EXPECT_EQ(resumed[0], 0);
    EXPECT_GT(resumed[1], 0);
    EXPECT_NE(resumed[1], first[1]) << "a fresh block, not the published one";
    SendForwardDone("r", {104});
    EXPECT_EQ(PlanAndStateRow("r"), resumed);
    SendForwardDone("r", {105});
    EXPECT_EQ(Probe("hit", {1, 2, 3, 4, 5, 6, 101, 102, 77}).prefix_tokens, 8) << "the retraction's checkpoint";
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

TEST_F(StateRestoreClaimSuite, TheRestoreClaimsTheCheckpointBeforeEvictingItsTailCompanions) {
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
    ASSERT_GT(first[0], 0) << "the checkpoint at 6 is the first decode's input";
    SendForwardDone("r", {102});
    const ExecutionPlan retraction = PlanOnce();
    ASSERT_EQ(scheduler_->RetractedSize(), 1u);
    AckImageStores(retraction);
    ASSERT_EQ(scheduler_->EmptyLcmBlocks(), 1);
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), 6)
        << "five cache-only entries: page 0, the two tails' full blocks, the two checkpoints";

    // The restore claims page 0 and the checkpoint at 6 and needs fresh blocks
    // for the tail copy, the full group's growth and the live slot: more than
    // the one empty, so each group evicts within its own index -- the full
    // group the tail at 6's block, the oldest. Its cascade reaches the state
    // entry at 6, which the restore has already claimed and pinned; evicting
    // first would have taken it, and slot 0 would have come back as a keyed
    // Host load the plan never counted a block for.
    const ExecutionPlan readmit = PlanOnce();
    const SnapshotRestoreBatch* restore = FindRestore(readmit);
    ASSERT_NE(restore, nullptr);
    ASSERT_EQ(restore->request_ids, std::vector<std::string>{"r"});
    std::int32_t keyed_state_rows = 0;
    std::int32_t unkeyed_state_rows = 0;
    for (std::size_t i = 0; i < restore->group_ids.at(0).size(); ++i) {
        if (restore->group_ids.at(0)[i] == 0) {
            continue;
        }
        (restore->content_hashes.at(0)[i].empty() ? unkeyed_state_rows : keyed_state_rows) += 1;
    }
    EXPECT_EQ(unkeyed_state_rows, 1) << "slot 1 is a private copy";
    EXPECT_EQ(keyed_state_rows, 0) << "slot 0 was claimed on the Device, not loaded";
    EXPECT_EQ(restore->group_ids.at(0).size(), 2u) << "the tail copy and the live slot";
    // Three blocks count as a restore's: the full group's tail block at 6,
    // whose claimed checkpoint stays and is not counted, the State group's
    // checkpoint at 7, and the tail block at 7 it takes along. The stream to
    // Host and the image's L2 leg left Host holding all three.
    const CacheEvictor::DeviceEvictionCounts restored = scheduler_->GetHostCacheStats().device_evictions.restore;
    EXPECT_EQ(restored.blocks, 3u);
    EXPECT_EQ(restored.host_resident, 3u);
    AckRestores(readmit);
    // The resumed decode releases the claimed slot 0 and writes its copy of
    // slot 1 in place.
    const std::vector<std::int32_t> resumed = PlanAndStateRow("r");
    EXPECT_EQ(resumed[0], 0);
    EXPECT_GT(resumed[1], 0);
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
TEST_F(StateRestoreClaimSuite, ARetractionAtAPageBoundaryRestoresUnderWriteBack) {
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
    ASSERT_EQ(scheduler_->RetractedSize(), 1u);
    AckImageStores(retraction);
    ASSERT_EQ(scheduler_->EmptyLcmBlocks(), 2);
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), 9);

    const HostCacheStats before = scheduler_->GetHostCacheStats();
    const ExecutionPlan readmit = PlanOnce();
    const SnapshotRestoreBatch* restore = FindRestore(readmit);
    ASSERT_NE(restore, nullptr) << "the restore fits";
    EXPECT_EQ(restore->group_ids.at(0).size(), 6u)
        << "both pages and both slots of each State group: nothing is claimed";
    const HostCacheStats after = scheduler_->GetHostCacheStats();
    EXPECT_EQ(after.device_evictions.restore.blocks - before.device_evictions.restore.blocks, 6u)
        << "r's own cache leaves";
    EXPECT_EQ(after.eviction_stores.ops, before.eviction_stores.ops + 1) << "what the image left on the Device alone";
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
    EXPECT_EQ(scheduler_->RequestTokenSize("r"), -1);
    EXPECT_EQ(scheduler_->HostPoolPinnedBlocks(), 0);
    EXPECT_TRUE(scheduler_->CanClearCache());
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
                    EXPECT_EQ(stored_.erase(hash), 1u) << "a removal names a boundary never stored";
                }
                continue;
            }
            const auto& stored = std::get<KvBlockStoredEvent>(event);
            if (stored.medium != KvEventMedium::kDevice) continue;
            EXPECT_TRUE(stored_.emplace(stored.block_hashes.front(), stored.token_ids).second)
                << "a boundary is stored twice";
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
        EXPECT_TRUE(Stored({5, 6, 7}));
        SendForwardDone("r", {102});
        ExecutionPlan retraction = PlanAndDrain();
        EXPECT_EQ(scheduler_->RetractedSize(), 1u);
        EXPECT_TRUE(Stored({5, 6, 7, 101}));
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
TEST_F(StateRestoreKvEventsSuite, TheRestoreRegistersTheTailItsCheckpointIsKeyedUnder) {
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    const ExecutionPlan retraction = RetractAtEight();
    Submit(RequestSpec{.request_id = "o", .tokens = MakeTokens(8, 200), .max_new_tokens = 1});
    AckWriteBacks(PlanAndDrain());  // plan 4: o's prefill
    ASSERT_FALSE(Stored({5, 6, 7})) << "o's admission evicted the tail's blocks";
    AckImageStores(retraction);
    SendForwardDone("o", {300});
    SendFinish("o");
    AckWriteBacks(PlanAndDrain());  // plan 5: o's finish streams its pages, pinned until this ACK
    const ExecutionPlan readmit = PlanAndDrain();
    const SnapshotRestoreBatch* restore = FindRestore(readmit);
    ASSERT_NE(restore, nullptr);
    ASSERT_TRUE(RestoresAKeyedStateRow(*restore));
    AckRestores(readmit);
    Drain();

    ASSERT_EQ(FindForwardBatch(PlanAndDrain())->request_ids, std::vector<std::string>{"r"});
    SendForwardDone("r", {103});
    SendFinish("r");
    AckWriteBacks(PlanAndDrain());
    EXPECT_EQ(scheduler_->RequestTokenSize("r"), -1);
    EXPECT_EQ(scheduler_->HostPoolPinnedBlocks(), 0);
}

// Under write-back the restore claims nothing (see the write-back test of
// StateRestoreClaimSuite, whose geometry this takes: nine usable blocks and a
// second State group), so its own admission evicts the tail at 7 before the
// ACK republishes slot 0 there.
TEST_F(StateRestoreKvEventsSuite, AWriteBackRestoreRegistersTheTailItEvictedFirst) {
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
    ASSERT_NE(restore, nullptr);
    ASSERT_TRUE(RestoresAKeyedStateRow(*restore));
    ASSERT_FALSE(Stored({5, 6, 7})) << "the restore evicted the tail's blocks";
    AckWriteBacks(readmit);
    AckRestores(readmit);
    Drain();
    ASSERT_EQ(FindForwardBatch(PlanAndDrain())->request_ids, std::vector<std::string>{"r"});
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
TEST_F(StateRestoreKvEventsSuite, ARetractionAfterAPoolRestoreRegistersThePageItsCheckpointLandsOn) {
    Reset(/*host_cache=*/false, /*decode_width=*/1);
    const ExecutionPlan retraction = RetractAtEight();
    Submit(RequestSpec{.request_id = "o", .tokens = MakeTokens(4, 200), .max_new_tokens = 1});
    PlanAndDrain();  // plan 4: o's prefill; the image's store has not landed
    ASSERT_TRUE(Stored({5, 6, 7, 101})) << "evicting State alone preserves the full-history page event";
    SendForwardDone("o", {300});
    SendFinish("o");
    AckImageStores(retraction);
    const ExecutionPlan readmit = PlanAndDrain();  // plan 5
    const SnapshotRestoreBatch* restore = FindRestore(readmit);
    ASSERT_NE(restore, nullptr);
    for (const std::string& hash : restore->content_hashes.at(0)) {
        EXPECT_TRUE(hash.empty()) << "every row is a private copy";
    }
    ASSERT_EQ(scheduler_->GetHostCacheStats().device_evictions.restore.blocks, 3u)
        << "the restore evicted r's pages and checkpoint";
    AckRestores(readmit);
    Drain();

    const ExecutionPlan again = PlanAndDrain();  // plan 6
    ASSERT_EQ(scheduler_->RetractedSize(), 1u);
    AckImageStores(again);
    const ExecutionPlan resumed = PlanAndDrain();
    ASSERT_NE(FindRestore(resumed), nullptr);
    AckRestores(resumed);
    Drain();
    ASSERT_EQ(FindForwardBatch(PlanAndDrain())->request_ids, std::vector<std::string>{"r"});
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
        EXPECT_EQ(scheduler_->RetractedSize(), 0u);
        EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);
        EXPECT_EQ(scheduler_->AvailableLcmBlocks(), config_.device_allocator.NumUsableBlocks());
        EXPECT_EQ(scheduler_->SnapshotPoolFreeBlocks(), config_.snapshot_allocator.NumUsableBlocks());
        EXPECT_EQ(scheduler_->HostPoolPinnedBlocks(), 0);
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
TEST_F(StateCheckpointInForwardRetractionPoolSuite, APrefillingVictimHoldsNoDeviceBlockWhileRetracted) {
    for (const bool host_cache : {false, true}) {
        SCOPED_TRACE(host_cache);
        Reset(host_cache, /*decode_width=*/1);
        Submit(RequestWithTokens("r", MakeTokens(30)));
        for (std::int32_t chunk = 0; chunk < 3; ++chunk) {
            const ExecutionPlan plan = PlanOnce();
            const ForwardBatch* batch = FindForwardBatch(plan);
            ASSERT_NE(batch, nullptr);
            ASSERT_EQ(batch->request_ids, std::vector<std::string>{"r"});
            EXPECT_EQ(batch->extend_prefix_lens.at(0), 8 * chunk);
            EXPECT_EQ(batch->input_lengths.at(0), 8);
            EXPECT_EQ(batch->extend_state_checkpoint_lens.at(0), chunk == 2 ? 4 : 0);
            AckWriteBacks(plan);
            SendForwardDone("r");
        }

        const ExecutionPlan retraction = PlanOnce();
        ASSERT_EQ(scheduler_->RetractedSize(), 1u) << "plan 4 retracts r in Prefilling";
        AckImageStores(retraction);
        EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);
        EXPECT_EQ(scheduler_->AvailableLcmBlocks(), config_.device_allocator.NumUsableBlocks())
            << "a Retracted request holds no Device block, so every one is cache-only or free";

        const ExecutionPlan readmit = PlanOnce();
        ASSERT_NE(FindRestore(readmit), nullptr);
        AckRestores(readmit);
        const ExecutionPlan resumed = PlanOnce();
        const ForwardBatch* batch = FindForwardBatch(resumed);
        ASSERT_NE(batch, nullptr);
        ASSERT_EQ(batch->request_ids, std::vector<std::string>{"r"});
        EXPECT_EQ(batch->extend_prefix_lens.at(0), 24);
        EXPECT_EQ(batch->input_lengths.at(0), 6);
        AckWriteBacks(resumed);
        SendForwardDone("r", {900});
        AckWriteBacks(PlanOnce());
        SendForwardDone("r", {901});
        SendFinish("r");
        AckWriteBacks(PlanOnce());
        ExpectEveryBlockFreeOrCacheOnly();

        std::vector<std::int32_t> changed = MakeTokens(30);
        changed[24] = 991;
        EXPECT_EQ(Probe("changed", changed).prefix_tokens, 20) << "the retraction published the checkpoint";
    }
}

// A Decoding victim: the 22-token prompt's last chunk [16, 22) writes the
// checkpoint at 20, the first decode publishes it, and plan 5 retracts r.
TEST_F(StateCheckpointInForwardRetractionPoolSuite, ADecodingVictimHoldsNoDeviceBlockWhileRetracted) {
    prefix_replay_tokens_ = 0;
    force_retraction_interval_ = 5;
    for (const bool host_cache : {false, true}) {
        SCOPED_TRACE(host_cache);
        Reset(host_cache, /*decode_width=*/1);
        Submit(RequestWithTokens("r", MakeTokens(22)));
        for (std::int32_t chunk = 0; chunk < 3; ++chunk) {
            const ExecutionPlan plan = PlanOnce();
            const ForwardBatch* batch = FindForwardBatch(plan);
            ASSERT_NE(batch, nullptr);
            EXPECT_EQ(batch->extend_state_checkpoint_lens.at(0), chunk == 2 ? 4 : 0);
            AckWriteBacks(plan);
            SendForwardDone("r", chunk == 2 ? std::vector<std::int32_t>{900} : std::vector<std::int32_t>{});
        }
        AckWriteBacks(PlanOnce());
        SendForwardDone("r", {901});

        const ExecutionPlan retraction = PlanOnce();
        ASSERT_EQ(scheduler_->RetractedSize(), 1u) << "plan 5 retracts r in Decoding";
        AckImageStores(retraction);
        EXPECT_EQ(scheduler_->ActiveLcmBlocks(), 0);
        EXPECT_EQ(scheduler_->AvailableLcmBlocks(), config_.device_allocator.NumUsableBlocks())
            << "a Retracted request holds no Device block, so every one is cache-only or free";

        const ExecutionPlan readmit = PlanOnce();
        ASSERT_NE(FindRestore(readmit), nullptr);
        AckRestores(readmit);
        AckWriteBacks(PlanOnce());
        SendForwardDone("r", {902});
        SendFinish("r");
        AckWriteBacks(PlanOnce());
        ExpectEveryBlockFreeOrCacheOnly();

        std::vector<std::int32_t> changed = MakeTokens(22);
        changed[21] = 991;
        EXPECT_EQ(Probe("changed", changed).prefix_tokens, 20);
    }
}

// The same victim's dead checkpoints: its first decode drops the covered
// prompt end and writes the live slot in place, the retraction publishes its
// frontier 23 as ever, and the finish at 24 after the restore publishes the
// page [20, 24) but no state. A prompt repeating the reply resumes at the
// retraction's 23, one changed in its last page at the checkpoint 20.
TEST_F(StateCheckpointInForwardRetractionPoolSuite, ADecodingVictimWithADroppedPromptEndRestoresAndFinishes) {
    prefix_replay_tokens_ = 0;
    force_retraction_interval_ = 5;
    for (const bool host_cache : {false, true}) {
        SCOPED_TRACE(host_cache);
        Reset(host_cache, /*decode_width=*/1);
        const std::vector<std::int32_t> tokens = MakeTokens(22);
        Submit(RequestWithTokens("r", tokens));
        for (std::int32_t chunk = 0; chunk < 3; ++chunk) {
            const ExecutionPlan plan = PlanOnce();
            ASSERT_NE(FindForwardBatch(plan), nullptr);
            AckWriteBacks(plan);
            SendForwardDone("r", chunk == 2 ? std::vector<std::int32_t>{900} : std::vector<std::int32_t>{});
        }
        EXPECT_EQ(PlanAndStateRow("r").at(0), 0) << "the first decode releases slot 0";
        EXPECT_EQ(scheduler_->TailEntries(), 0u);
        SendForwardDone("r", {901});

        const ExecutionPlan retraction = PlanOnce();
        ASSERT_EQ(scheduler_->RetractedSize(), 1u) << "plan 5 retracts r in Decoding";
        AckImageStores(retraction);
        EXPECT_EQ(scheduler_->TailEntries(), 1u);

        const ExecutionPlan readmit = PlanOnce();
        ASSERT_NE(FindRestore(readmit), nullptr);
        AckRestores(readmit);
        AckWriteBacks(PlanOnce());
        SendForwardDone("r", {902});
        SendFinish("r");
        AckWriteBacks(PlanOnce());
        ExpectEveryBlockFreeOrCacheOnly();

        std::vector<std::int32_t> continued = tokens;
        continued.insert(continued.end(), {900, 901, 77, 78});
        EXPECT_EQ(Probe("continued", continued).prefix_tokens, 23);
        std::vector<std::int32_t> changed = tokens;
        changed[21] = 991;
        EXPECT_EQ(Probe("changed", changed).prefix_tokens, 20);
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
TEST_F(StateCheckpointInForwardRetractionPoolSuite, ARestoreReservesNoCopyInBlockForADeadPromptEnd) {
    prefix_replay_tokens_ = 0;
    force_retraction_interval_ = -3;
    for (const bool in_forward : {false, true}) {
        SCOPED_TRACE(in_forward);
        in_forward_ = in_forward;
        Reset(/*host_cache=*/false, /*decode_width=*/1);
        Submit(RequestWithTokens("r", MakeTokens(22)));
        for (std::int32_t chunk = 0; chunk < 2; ++chunk) {
            const ExecutionPlan plan = PlanOnce();
            ASSERT_NE(FindForwardBatch(plan), nullptr);
            EXPECT_EQ(HeldOutsideTables(), in_forward ? 0 : 1);
            AckWriteBacks(plan);
            SendForwardDone("r");
        }

        const ExecutionPlan retraction = PlanOnce();
        ASSERT_EQ(scheduler_->RetractedSize(), 1u) << "plan 3 retracts r in Prefilling";
        AckImageStores(retraction);
        EXPECT_EQ(HeldOutsideTables(), 0) << "the retraction released the copy-in block";
        const ExecutionPlan readmit = PlanOnce();
        ASSERT_NE(FindRestore(readmit), nullptr);
        AckRestores(readmit);
        EXPECT_EQ(HeldOutsideTables(), in_forward ? 0 : 1) << "the copy-in block of the partial page [20, 24)";

        const ExecutionPlan last_chunk = PlanOnce();
        const ForwardBatch* batch = FindForwardBatch(last_chunk);
        ASSERT_NE(batch, nullptr);
        ASSERT_EQ(batch->request_ids, std::vector<std::string>{"r"});
        EXPECT_EQ(batch->extend_prefix_lens.at(0), 16);
        EXPECT_EQ(batch->input_lengths.at(0), 6);
        EXPECT_EQ(batch->extend_state_checkpoint_lens.at(0), in_forward ? 4 : 0);
        AckWriteBacks(last_chunk);
        SendForwardDone("r", {900});
        const ExecutionPlan first_decode = PlanOnce();
        ASSERT_NE(FindForwardBatch(first_decode), nullptr);
        EXPECT_EQ(first_decode.pages_to_copy.at("full").size(), in_forward ? 0u : 1u)
            << "the owner moves off a published prompt end's partial page";
        EXPECT_EQ(scheduler_->TailEntries(), in_forward ? 0u : 1u);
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
TEST_F(StateCheckpointInForwardRetractionPoolSuite, ARetractedVictimIsRestoredInTheSmallestPoolThatAdmitsIt) {
    constexpr std::int32_t kPrompt = 30;
    constexpr std::int32_t kBudget = 4108;
    for (const bool in_forward : {false, true}) {
        SCOPED_TRACE(testing::Message() << "in_forward " << in_forward);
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
        EXPECT_EQ(out.wrote_checkpoint, in_forward);
        EXPECT_EQ(out.retractions, 1);
        EXPECT_FALSE(out.stalled) << "r is Retracted (RetractedSize " << scheduler_->RetractedSize()
                                  << ") and no request holds Device pages (ActiveLcmBlocks "
                                  << scheduler_->ActiveLcmBlocks() << "), yet only " << scheduler_->AvailableLcmBlocks()
                                  << " of " << config_.device_allocator.NumUsableBlocks()
                                  << " blocks are available to its restore";
        EXPECT_EQ(out.restores, 1);
        EXPECT_TRUE(out.finished);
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
        EXPECT_TRUE(handoff.remote_decode.has_value());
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
                                             public ::testing::WithParamInterface<std::int32_t> {
protected:
    StateCheckpointPrefillHostShardSuite() { kv_shard_count_ = GetParam(); }
};

INSTANTIATE_TEST_SUITE_P(KvShards, StateCheckpointPrefillHostShardSuite, ::testing::Values(1, 2, 4));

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
TEST_P(StateCheckpointPrefillHostShardSuite, EvictionWritesBackInTheSamePlan) {
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    CompleteSession("s1", MakeTokens(22));
    EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), 0) << "nothing streams at publication";

    // Two 4-token prompts fit the 8-token chunk budget and together need 6
    // State parents (> 3 empty), evicting s1 in the same plan.
    Submit(RequestWithTokens("f1", MakeTokens(4, 1000)));
    SendBootstrapped("f1");
    Submit(RequestWithTokens("f2", MakeTokens(4, 2000)));
    SendBootstrapped("f2");
    const ExecutionPlan plan = PlanOnce();
    const std::vector<CacheOperation> stores = ExtractCacheOpsOfKind<WriteBackBatch>(plan);
    ASSERT_EQ(stores.size(), 1u);
    const WriteBackBatch& store = std::get<WriteBackBatch>(stores.front());
    ASSERT_EQ(store.op_ids.size(), 1u);
    EXPECT_EQ(store.source_pinned, std::vector<bool>{false});
    std::map<std::uint32_t, std::int32_t> rows_by_group;
    for (const std::uint32_t group : store.group_ids[0]) {
        ++rows_by_group[group];
    }
    EXPECT_EQ(rows_by_group, (std::map<std::uint32_t, std::int32_t>{{0, 6}, {1, 1}, {2, 1}, {3, 1}}));
    const std::array<std::string, 4> group_names{"full", "state0", "state1", "state2"};
    std::int32_t reused = 0;
    for (std::size_t row = 0; row < store.src_pages[0].size(); ++row) {
        reused += static_cast<std::int32_t>(
            std::ranges::count(plan.pages_to_zero.at(group_names[store.group_ids[0][row]]), store.src_pages[0][row]));
    }
    EXPECT_GE(reused, 2) << "the parents s1's checkpoints left hold fresh blocks in the same plan";
    const HostCacheStats stats = scheduler_->GetHostCacheStats();
    EXPECT_EQ(stats.publication_stores.ops + stats.finish_stores.ops, 0u);
    EXPECT_EQ(stats.eviction_stores.ops, 1u);
    EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), 0) << "published at the ACK, not before";
    AckWriteBacks(plan);
    EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), 9);
}

// After the write-back lands, the session resumes from the Host alone: its
// pages, its tail and its three checkpoints load back.
TEST_P(StateCheckpointPrefillHostShardSuite, AWrittenBackSessionResumesFromHost) {
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    std::vector<std::int32_t> tokens = MakeTokens(22);
    CompleteSession("s1", tokens);
    Submit(RequestWithTokens("f1", MakeTokens(4, 1000)));
    SendBootstrapped("f1");
    Submit(RequestWithTokens("f2", MakeTokens(4, 2000)));
    SendBootstrapped("f2");
    AckWriteBacks(PlanOnce());
    ASSERT_EQ(scheduler_->HostPoolCachedBlocks(), 9);
    AbortAndRetire("f1");
    AbortAndRetire("f2");
    AckWriteBacks(PlanOnce());

    tokens.push_back(77);
    const Resume resumed = Probe("s1-next", tokens);
    EXPECT_EQ(resumed.prefix_tokens, 22);
    EXPECT_EQ(resumed.load_rows, 9) << "five pages, the tail block and one checkpoint per State group";
}

// A and B share an 8-token prompt S; B, published after A, keeps S's pages
// young (B's first chunk is cut at the junction 8, so S's last page also
// holds B's checkpoint). A's segment climbs no further than S, which B's
// checkpoint boundaries still read: only A's own pages, tail and checkpoints go
// to the Host, and A's next turn claims S and the checkpoint at 8 on the Device
// and loads the rest.
TEST_P(StateCheckpointPrefillHostShardSuite, ASharedPromptStaysOnDeviceWhileItsSessionGoesToHost) {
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
    ASSERT_EQ(stores.size(), 1u);
    const WriteBackBatch& store = std::get<WriteBackBatch>(stores.front());
    ASSERT_EQ(store.op_ids.size(), 1u);
    EXPECT_EQ(store.src_pages[0].size(), 7u) << "three pages, the tail block and three checkpoints";
    for (const std::string& hash : store.content_hashes[0]) {
        EXPECT_NE(hash, a_pages[0]);
        EXPECT_NE(hash, a_pages[1]);
        for (const std::string& b_page : b_pages) {
            EXPECT_NE(hash, b_page);
        }
    }
    AckWriteBacks(plan);
    AbortAndRetire("f1");
    AckWriteBacks(PlanOnce());

    a.push_back(77);
    const Resume resumed = Probe("a-next", a);
    EXPECT_EQ(resumed.prefix_tokens, 22);
    EXPECT_EQ(resumed.load_rows, 7) << "S is claimed on the Device; the rest loads";
}

// A Device-only clear drops what only the Device held: the session never
// reaches the Host, and nothing resumes it.
TEST_P(StateCheckpointPrefillHostShardSuite, ClearL1CacheDropsDeviceOnlyContent) {
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    std::vector<std::int32_t> tokens = MakeTokens(22);
    CompleteSession("s1", tokens);
    ASSERT_TRUE(scheduler_->ClearL1Cache());
    EXPECT_TRUE(ExtractCacheOpsOfKind<WriteBackBatch>(PlanOnce()).empty());
    EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), 0);
    tokens.push_back(77);
    EXPECT_EQ(Probe("s1-next", tokens).prefix_tokens, 0);
}

// While the write-back is out, the tail's hint stays, so the ACK publishes a
// tail the probe can still enumerate.
TEST_P(StateCheckpointPrefillHostShardSuite, TailHintSurvivesTheWriteBackWindow) {
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    std::vector<std::int32_t> tokens = MakeTokens(22);
    CompleteSession("s1", tokens);
    ASSERT_EQ(scheduler_->TailEntries(), 1u);
    Submit(RequestWithTokens("f1", MakeTokens(4, 1000)));
    SendBootstrapped("f1");
    Submit(RequestWithTokens("f2", MakeTokens(4, 2000)));
    SendBootstrapped("f2");
    const ExecutionPlan plan = PlanOnce();
    ASSERT_EQ(ExtractCacheOpsOfKind<WriteBackBatch>(plan).size(), 1u);
    EXPECT_EQ(scheduler_->TailEntries(), 1u) << "no tier holds the tail now, but a store is bringing it";
    AckWriteBacks(plan);
    EXPECT_EQ(scheduler_->TailEntries(), 1u);
    AbortAndRetire("f1");
    AbortAndRetire("f2");
    AckWriteBacks(PlanOnce());
    tokens.push_back(77);
    EXPECT_EQ(Probe("s1-next", tokens).prefix_tokens, 22);
}

// Each plan drains what its own admissions evicted: f1's first chunk evicts
// s1, f2's s2, and no batch after the first carries any of s1's keys.
TEST_P(StateCheckpointPrefillHostShardSuite, NoEvictionRecordCrossesAPlan) {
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
        ASSERT_TRUE(plan_and_ack().remote_decode.has_value());
        SendPdSucceeded(id);
    }
    EXPECT_EQ(rows_by_plan, (std::vector<std::pair<std::int32_t, std::int32_t>>{{5, 0}, {0, 5}}));
}

// h resumes at s1's checkpoint on the Device and prefills [22, 38) in two
// chunks. The second chunk's rotation releases that checkpoint, and with no
// other room in the pool the admission reclaims it -- with its tail's KV
// block, the request's own copy of which it keeps. Its published checkpoint
// remains reusable and is written back as the request releases it.
TEST_P(StateCheckpointPrefillHostShardSuite, RequestReclaimedCheckpointIsWrittenBack) {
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
    ASSERT_EQ(chunks.size(), 2u);
    EXPECT_EQ(chunks[0].prefix_tokens, 22);
    const HostCacheStats stats = scheduler_->GetHostCacheStats();
    EXPECT_EQ(stats.eviction_stores.ops, 1u);
    EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), 4);
    // The tail's KV block and its three checkpoints.
    EXPECT_EQ(stats.device_evictions.request_reclaim.blocks, 4u);
    EXPECT_EQ(stats.device_evictions.request_reclaim_for_write_back, 4u);
    EXPECT_EQ(stats.device_evictions.admission.blocks, 0u);
}

// A single-chunk turn: h resumes at s1's checkpoint at 22 and computes
// [22, 27). Once the transfer completes, h's finish publishes the prompt end
// at 27, which supersedes that checkpoint. It stays cached while the Device
// has room, so the same prompt sent again -- a retry -- still resumes at 22,
// on the Device.
TEST_P(StateCheckpointPrefillHostShardSuite, AnIdenticalResendResumesAtTheSupersededInput) {
    device_pages_ = 16;
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    std::vector<std::int32_t> tokens = MakeTokens(22);
    CompleteSession("s1", tokens);
    for (std::int32_t i = 0; i < 5; ++i) {
        tokens.push_back(600 + i);
    }
    CompleteSession("h", tokens);
    EXPECT_EQ(scheduler_->TailEntries(), 2u) << "s1's tail at 22 and h's at 27";
    const Resume resent = Probe("resent", tokens);
    EXPECT_EQ(resent.prefix_tokens, 22);
    EXPECT_EQ(resent.load_rows, 0);
    const CacheEvictor::DeviceEvictionStats evictions = scheduler_->GetHostCacheStats().device_evictions;
    EXPECT_EQ(evictions.admission.blocks + evictions.request_reclaim.blocks, 0u);
}

// o, then s1 and its next turn h, leave three of the Device's 16 parents
// empty; h's finish marks s1's checkpoint at 22 superseded. f1's first chunk
// needs three more: the checkpoint goes first, ahead of o, the least recently
// used session, and is enough. It leaves with its tail's KV block as h's
// reclaim, under either write policy; o and h still resume on the Device.
// Under write-back it is written back nowhere, so the same prompt as h no
// longer resumes at 22; under write-through its finish stored it on the Host,
// so that prompt loads it back from there.
TEST_P(StateCheckpointPrefillHostShardSuite, TheSupersededInputIsTheFirstVictim) {
    checkpoint_retention_requests_ = 0;  // plain LRU: this scenario ranks entries by use alone
    device_pages_ = 15;
    for (const auto policy :
         {SchedulerConfig::HostWritePolicy::kWriteBack, SchedulerConfig::HostWritePolicy::kWriteThrough}) {
        SCOPED_TRACE(static_cast<int>(policy));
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
        EXPECT_EQ(scheduler_->TailEntries(), 3u) << "o's and s1's tails at 22 and h's at 27";

        Submit(RequestWithTokens("f1", MakeTokens(22, 1000)));
        SendBootstrapped("f1");
        const ExecutionPlan plan = PlanOnce();
        ASSERT_NE(FindForwardBatch(plan), nullptr);
        const HostCacheStats stats = scheduler_->GetHostCacheStats();
        // The checkpoint's tail: its KV block and three checkpoints.
        EXPECT_EQ(stats.device_evictions.request_reclaim.blocks, 4u);
        EXPECT_EQ(stats.device_evictions.admission.blocks, 0u);
        if (write_back) {
            EXPECT_TRUE(ExtractCacheOpsOfKind<WriteBackBatch>(plan).empty());
        }
        AckWriteBacks(plan);
        AbortAndRetire("f1");
        AckWriteBacks(PlanOnce());

        o.push_back(77);
        const Resume o_next = Probe("o-next", o);
        EXPECT_EQ(o_next.prefix_tokens, 22);
        EXPECT_EQ(o_next.load_rows, 0);
        std::vector<std::int32_t> next = tokens;
        next.push_back(77);
        const Resume h_next = Probe("h-next", next);
        EXPECT_EQ(h_next.prefix_tokens, 27);
        EXPECT_EQ(h_next.load_rows, 0);
        const Resume resent = Probe("resent", tokens);
        EXPECT_EQ(resent.prefix_tokens, write_back ? 0 : 22);
        EXPECT_EQ(resent.load_rows, write_back ? 0 : 4) << "the tail block and one checkpoint per State group";
    }
}

// The same sessions under write-through with the default checkpoint retention.
// h's checkpoint at 27 extends s1's at 22, which is then no leaf: when h's
// finish needs Host room, the Host drops s1's before o's older entries. f1
// still takes the Device's copy as h's reclaim, and o and h still resume on
// the Device, but the same prompt as h no longer resumes at 22.
TEST_P(StateCheckpointPrefillHostShardSuite, TheHostDropsACheckpointALaterTurnExtends) {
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
    ASSERT_NE(FindForwardBatch(plan), nullptr);
    const HostCacheStats stats = scheduler_->GetHostCacheStats();
    EXPECT_EQ(stats.device_evictions.request_reclaim.blocks, 4u);
    EXPECT_EQ(stats.device_evictions.admission.blocks, 0u);
    AckWriteBacks(plan);
    AbortAndRetire("f1");
    AckWriteBacks(PlanOnce());

    o.push_back(77);
    const Resume o_next = Probe("o-next", o);
    EXPECT_EQ(o_next.prefix_tokens, 22);
    EXPECT_EQ(o_next.load_rows, 0);
    std::vector<std::int32_t> next = tokens;
    next.push_back(77);
    const Resume h_next = Probe("h-next", next);
    EXPECT_EQ(h_next.prefix_tokens, 27);
    EXPECT_EQ(h_next.load_rows, 0);
    const Resume resent = Probe("resent", tokens);
    EXPECT_EQ(resent.prefix_tokens, 0);
    EXPECT_EQ(resent.load_rows, 0);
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
TEST_F(StateCheckpointPrefillHostSuite, TheEndStateOutlivesTheInputItSupersedesUnderWriteThrough) {
    device_pages_ = 12;
    write_policy_ = SchedulerConfig::HostWritePolicy::kWriteThrough;
    for (const auto& [host_cache, shards] :
         {std::pair{true, 1}, std::pair{false, 1}, std::pair{true, 2}, std::pair{false, 2}}) {
        SCOPED_TRACE(testing::Message() << "host " << host_cache << ", KV shards " << shards);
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
        ASSERT_NE(FindForwardBatch(plan), nullptr);
        const CacheEvictor::DeviceEvictionStats evictions = scheduler_->GetHostCacheStats().device_evictions;
        // The input's tail: its KV block and three checkpoints.
        EXPECT_EQ(evictions.request_reclaim.blocks, 4u);
        EXPECT_EQ(evictions.admission.blocks, 0u);
        AckWriteBacks(plan);
        AbortAndRetire("f1");
        AckWriteBacks(PlanOnce());

        tokens.push_back(77);
        const Resume next = Probe("h-next", tokens);
        EXPECT_EQ(next.prefix_tokens, 27);
        EXPECT_EQ(next.load_rows, 0);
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
TEST_F(StateCheckpointFusedHostSuite, TheFusedRoleMarksTheInputAheadOfBothTailsOfTheTurn) {
    device_pages_ = 17;
    for (const std::optional<std::int64_t> retention :
         {std::optional<std::int64_t>{0}, std::optional<std::int64_t>{}}) {
        checkpoint_retention_requests_ = retention;
        for (const auto& [policy, host_cache] : {std::pair{SchedulerConfig::HostWritePolicy::kWriteThrough, true},
                                                 std::pair{SchedulerConfig::HostWritePolicy::kWriteThrough, false},
                                                 std::pair{SchedulerConfig::HostWritePolicy::kWriteBack, true}}) {
            for (const bool as_generated : {true, false}) {
                SCOPED_TRACE(testing::Message()
                             << "retention " << retention.value_or(-1) << ", policy " << static_cast<int>(policy)
                             << ", host " << host_cache << ", reply as generated " << as_generated);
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
                    ASSERT_FALSE(chunks.empty()) << id;
                    EXPECT_EQ(chunks[0].prefix_tokens, std::string{id} == "h" ? (as_generated ? 23 : 22) : 0) << id;
                    AckWriteBacks(PlanOnce());
                    SendForwardDone(id, {901});
                    SendFinish(id);
                    AckWriteBacks(PlanOnce());
                }

                Submit(RequestWithTokens("f1", MakeTokens(22, 1000)));
                const ExecutionPlan plan = PlanOnce();
                ASSERT_NE(FindForwardBatch(plan), nullptr);
                // Each tail leaves with its KV block and three checkpoints: the
                // input as h's reclaim, s1's other tail as an admission victim.
                const HostCacheStats stats = scheduler_->GetHostCacheStats();
                EXPECT_EQ(stats.device_evictions.request_reclaim.blocks, 4u);
                EXPECT_EQ(stats.device_evictions.admission.blocks, 4u);
                std::uint64_t written_back = 0;
                for (const std::uint64_t blocks : stats.eviction_stores.blocks) {
                    written_back += blocks;
                }
                EXPECT_EQ(written_back, policy == SchedulerConfig::HostWritePolicy::kWriteBack ? 4u : 0u);
                AckWriteBacks(plan);
                AbortAndRetire("f1");
                AckWriteBacks(PlanOnce());

                std::vector<std::int32_t> next = h;
                next.push_back(900);
                next.push_back(77);
                const Resume resumed = Probe("h-next", next);
                EXPECT_EQ(resumed.prefix_tokens, 29);
                EXPECT_EQ(resumed.load_rows, 0);
                std::vector<std::int32_t> branch = h;
                branch.push_back(555);
                const Resume branched = Probe("branch", branch);
                EXPECT_EQ(branched.prefix_tokens, 28);
                EXPECT_EQ(branched.load_rows, 0);
                if (policy == SchedulerConfig::HostWritePolicy::kWriteBack) {
                    std::vector<std::int32_t> other = s1;
                    other.push_back(as_generated ? 555 : 900);
                    other.push_back(77);
                    const Resume left = Probe("other", other);
                    EXPECT_EQ(left.prefix_tokens, as_generated ? 22 : 23);
                    EXPECT_EQ(left.load_rows, 4) << "the tail block and three checkpoints";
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
TEST_F(StateCheckpointFusedHostSuite, AFinishThatPublishesNoEndStateStillMarksTheInput) {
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
        ASSERT_FALSE(chunks.empty()) << id;
        EXPECT_EQ(chunks[0].prefix_tokens, std::string{id} == "h" ? 22 : 0) << id;
        AckWriteBacks(PlanOnce());
        SendForwardDone(id, {901});
        SendFinish(id);
        AckWriteBacks(PlanOnce());
    }
    EXPECT_EQ(scheduler_->TailEntries(), 1u) << "s1's prompt end only";

    Submit(RequestWithTokens("f1", MakeTokens(22, 1000)));
    const ExecutionPlan plan = PlanOnce();
    ASSERT_NE(FindForwardBatch(plan), nullptr);
    const CacheEvictor::DeviceEvictionStats evictions = scheduler_->GetHostCacheStats().device_evictions;
    EXPECT_EQ(evictions.request_reclaim.blocks, 4u) << "the input: its KV block and three checkpoints";
    EXPECT_EQ(evictions.admission.blocks, 0u);
    AckWriteBacks(plan);
    AbortAndRetire("f1");
    AckWriteBacks(PlanOnce());

    std::vector<std::int32_t> next = h;
    next.push_back(900);
    next.push_back(77);
    const Resume resumed = Probe("h-next", next);
    EXPECT_EQ(resumed.prefix_tokens, 28);
    EXPECT_EQ(resumed.load_rows, 0);
}

// Only an admission's eviction counts a superseded input as the reclaim of
// the request that superseded it: a clear counts it as flushed, as every
// other entry -- s1's five pages and the tail block at 22, h's page at 20
// and the tail block at 27, and the two tails' checkpoints.
TEST_P(StateCheckpointPrefillHostShardSuite, AClearFlushesTheSupersededInputLikeAnyEntry) {
    device_pages_ = 16;
    for (const auto policy :
         {SchedulerConfig::HostWritePolicy::kWriteBack, SchedulerConfig::HostWritePolicy::kWriteThrough}) {
        SCOPED_TRACE(static_cast<int>(policy));
        write_policy_ = policy;
        Reset(/*host_cache=*/true, /*decode_width=*/1);
        std::vector<std::int32_t> tokens = MakeTokens(22);
        CompleteSession("s1", tokens);
        for (std::int32_t i = 0; i < 5; ++i) {
            tokens.push_back(600 + i);
        }
        CompleteSession("h", tokens);
        AckWriteBacks(PlanOnce());
        ASSERT_TRUE(scheduler_->ClearL1Cache());
        const CacheEvictor::DeviceEvictionStats evictions = scheduler_->GetHostCacheStats().device_evictions;
        EXPECT_EQ(evictions.flush.blocks, 14u) << "eight KV blocks and two tails' three checkpoints";
        EXPECT_EQ(evictions.request_reclaim.blocks, 0u);
    }
}

// As in TheSupersededInputIsTheFirstVictim, but with one Device parent fewer:
// the marked checkpoint is still chosen first, yet its room is not enough, and
// o, chosen next, makes the room alone. The plan keeps only the victims it
// needs, so the checkpoint stays: o is written back whole, nothing is
// dropped, and the same prompt as h still resumes at 22 on the Device.
TEST_P(StateCheckpointPrefillHostShardSuite, TheSupersededInputStaysWhenTheNextVictimMakesTheRoomAlone) {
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
    ASSERT_NE(FindForwardBatch(plan), nullptr);
    const std::vector<CacheOperation> stores = ExtractCacheOpsOfKind<WriteBackBatch>(plan);
    ASSERT_EQ(stores.size(), 1u);
    std::map<std::uint32_t, std::int32_t> rows_by_group;
    for (const std::uint32_t group : std::get<WriteBackBatch>(stores.front()).group_ids[0]) {
        ++rows_by_group[group];
    }
    EXPECT_EQ(rows_by_group, (std::map<std::uint32_t, std::int32_t>{{0, 6}, {1, 1}, {2, 1}, {3, 1}}));
    // The admission's evictions: o's five pages and tail block, and its three
    // checkpoints.
    const CacheEvictor::DeviceEvictionStats evictions = scheduler_->GetHostCacheStats().device_evictions;
    EXPECT_EQ(evictions.admission.blocks, 9u);
    EXPECT_EQ(evictions.request_reclaim.blocks, 0u);
    AckWriteBacks(plan);
    AbortAndRetire("f1");
    AckWriteBacks(PlanOnce());

    const Resume resent = Probe("resent", tokens);
    EXPECT_EQ(resent.prefix_tokens, 22);
    EXPECT_EQ(resent.load_rows, 0);
    o.push_back(77);
    const Resume o_next = Probe("o-next", o);
    EXPECT_EQ(o_next.prefix_tokens, 22);
    EXPECT_EQ(o_next.load_rows, 9) << "five pages, the tail block and one checkpoint per State group";
}

// A single-chunk turn on a full Device: h resumes at s1's checkpoint at 22,
// computes [22, 27) and marks that checkpoint superseded at its finish. f1's
// first chunk needs more room than the checkpoint holds: the checkpoint
// leaves first, with its tail's KV block, as h's reclaim, and h's own
// segment -- its page at 20 and its tail at 27 with the checkpoints -- is
// written back without it. The climb from 27 stops below s1's five pages,
// which the checkpoint at 22 still hangs under while the plan is chosen, so
// they stay on the Device: h's next turn resumes on them and loads the rest.
TEST_F(StateCheckpointPrefillHostSuite, TheSupersededInputOfASingleChunkTurnIsDroppedWhenEvicted) {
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
    EXPECT_EQ(scheduler_->GetHostCacheStats().device_evictions.request_reclaim.blocks, 0u);
    EXPECT_EQ(scheduler_->TailEntries(), 2u);

    Submit(RequestWithTokens("f1", MakeTokens(32, 1000)));
    SendBootstrapped("f1");
    const ExecutionPlan plan = PlanOnce();
    const std::vector<CacheOperation> stores = ExtractCacheOpsOfKind<WriteBackBatch>(plan);
    ASSERT_EQ(stores.size(), 1u);
    const WriteBackBatch& store = std::get<WriteBackBatch>(stores.front());
    std::map<std::uint32_t, std::int32_t> rows_by_group;
    for (const std::uint32_t group : store.group_ids[0]) {
        ++rows_by_group[group];
    }
    EXPECT_EQ(rows_by_group, (std::map<std::uint32_t, std::int32_t>{{0, 2}, {1, 1}, {2, 1}, {3, 1}}));
    EXPECT_EQ(scheduler_->GetHostCacheStats().device_evictions.request_reclaim.blocks, 4u)
        << "the checkpoint's tail: its KV block and three checkpoints";
    AckWriteBacks(plan);
    EXPECT_EQ(scheduler_->TailEntries(), 1u) << "only h's tail at 27";
    AbortAndRetire("f1");
    AckWriteBacks(PlanOnce());

    tokens.push_back(77);
    const Resume next = Probe("h-next", tokens);
    EXPECT_EQ(next.prefix_tokens, 27);
    EXPECT_EQ(next.load_rows, 5) << "h's page at 20, its tail block and one checkpoint per State group";
}

// A two-chunk turn: h resumes at s1's checkpoint at 22 and prefills
// [22, 38). The second chunk's rotation releases that checkpoint, and no
// admission needs its room, so it stays cached; h's finish, publishing the
// prompt end at 38, marks it superseded. f1's first chunk needs room: the
// checkpoint goes first, with its tail's KV block, and is enough. Nothing is
// written back, and a prompt that leaves h's turn after s1's 22 tokens finds
// no checkpoint to resume at any more.
TEST_P(StateCheckpointPrefillHostShardSuite, TheSupersededInputOfATwoChunkTurnIsMarkedAtItsFinish) {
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
    ASSERT_EQ(chunks.size(), 2u);
    EXPECT_EQ(chunks[0].prefix_tokens, 22);
    const ExecutionPlan handoff = PlanOnce();
    ASSERT_TRUE(handoff.remote_decode.has_value());
    AckWriteBacks(handoff);
    SendPdSucceeded("h");
    EXPECT_EQ(scheduler_->GetHostCacheStats().device_evictions.request_reclaim.blocks, 0u) << "nothing needed its room";
    EXPECT_EQ(scheduler_->TailEntries(), 2u) << "s1's tail at 22 and h's at 38";

    Submit(RequestWithTokens("f1", MakeTokens(22, 1000)));
    SendBootstrapped("f1");
    const ExecutionPlan plan = PlanOnce();
    ASSERT_NE(FindForwardBatch(plan), nullptr);
    EXPECT_TRUE(ExtractCacheOpsOfKind<WriteBackBatch>(plan).empty());
    EXPECT_EQ(scheduler_->GetHostCacheStats().device_evictions.request_reclaim.blocks, 4u)
        << "the checkpoint's tail: its KV block and three checkpoints";
    EXPECT_EQ(scheduler_->TailEntries(), 1u) << "only h's tail at 38";
    AckWriteBacks(plan);
    AbortAndRetire("f1");
    AckWriteBacks(PlanOnce());
    std::vector<std::int32_t> other = s1;
    other.push_back(77);
    EXPECT_EQ(Probe("other", other).prefix_tokens, 0);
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
TEST_F(StateCheckpointPrefillHostSuite, AHitUnmarksTheSupersededInputUntilTheHitterFinishes) {
    checkpoint_retention_requests_ = 0;  // plain LRU: this scenario ranks entries by use alone
    device_pages_ = 17;
    for (const bool resend_finishes : {false, true}) {
        SCOPED_TRACE(resend_finishes);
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
            ASSERT_EQ(chunks.size(), 2u);
            EXPECT_EQ(chunks[0].prefix_tokens, 22);
            EXPECT_EQ(chunks[1].prefix_tokens, 24);
            const ExecutionPlan handoff = PlanOnce();
            ASSERT_TRUE(handoff.remote_decode.has_value());
            AckWriteBacks(handoff);
            SendPdSucceeded("resent");
        } else {
            EXPECT_EQ(Probe("resent", tokens).prefix_tokens, 22);
        }
        const HostCacheStats before = scheduler_->GetHostCacheStats();

        Submit(RequestWithTokens("f1", MakeTokens(4, 1000)));
        SendBootstrapped("f1");
        Submit(RequestWithTokens("f2", MakeTokens(4, 2000)));
        SendBootstrapped("f2");
        const ExecutionPlan plan = PlanOnce();
        ASSERT_NE(FindForwardBatch(plan), nullptr);
        const std::vector<CacheOperation> stores = ExtractCacheOpsOfKind<WriteBackBatch>(plan);
        const HostCacheStats stats = scheduler_->GetHostCacheStats();
        if (resend_finishes) {
            EXPECT_TRUE(stores.empty());
            const CacheEvictor::DeviceEvictionStats& now = stats.device_evictions;
            const CacheEvictor::DeviceEvictionStats& then = before.device_evictions;
            EXPECT_EQ(now.admission.blocks, then.admission.blocks);
            // The checkpoint's tail, its KV block and three checkpoints, and
            // nothing before.
            EXPECT_EQ(then.request_reclaim.blocks, 0u);
            EXPECT_EQ(now.request_reclaim.blocks - then.request_reclaim.blocks, 4u);
        } else {
            ASSERT_EQ(stores.size(), 1u);
            std::map<std::uint32_t, std::int32_t> rows_by_group;
            for (const std::uint32_t group : std::get<WriteBackBatch>(stores.front()).group_ids[0]) {
                ++rows_by_group[group];
            }
            EXPECT_EQ(rows_by_group, (std::map<std::uint32_t, std::int32_t>{{0, 6}, {1, 1}, {2, 1}, {3, 1}}));
            EXPECT_EQ(stats.device_evictions.request_reclaim.blocks, 0u);
        }
        AckWriteBacks(plan);
        AbortAndRetire("f1");
        AbortAndRetire("f2");
        AckWriteBacks(PlanOnce());
        const Resume again = Probe("again", tokens);
        EXPECT_EQ(again.prefix_tokens, resend_finishes ? 24 : 22);
        EXPECT_EQ(again.load_rows, 0);
    }
}

// The transfer of a turn that resumed at a tail checkpoint fails: the
// request publishes no prompt end and marks nothing, so the checkpoint it
// resumed from stays an ordinary cache entry. When f1 needs the room, s1's
// whole chain, the checkpoint included, is written back, and the turn tried
// again resumes there from the Host.
TEST_F(StateCheckpointPrefillHostSuite, AFailedTransferMarksNothing) {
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
    ASSERT_TRUE(handoff.remote_decode.has_value());
    AckWriteBacks(handoff);
    ExecutionEvent failed;
    failed.With(pd::FailedEvent{"h"});
    failed.With(pd::TransferStoppedEvent{"h"});
    scheduler_->Advance(std::move(failed));

    Submit(RequestWithTokens("f1", MakeTokens(24, 1000)));
    SendBootstrapped("f1");
    const ExecutionPlan plan = PlanOnce();
    const std::vector<CacheOperation> stores = ExtractCacheOpsOfKind<WriteBackBatch>(plan);
    ASSERT_EQ(stores.size(), 1u);
    std::map<std::uint32_t, std::int32_t> rows_by_group;
    for (const std::uint32_t group : std::get<WriteBackBatch>(stores.front()).group_ids[0]) {
        ++rows_by_group[group];
    }
    EXPECT_EQ(rows_by_group, (std::map<std::uint32_t, std::int32_t>{{0, 6}, {1, 1}, {2, 1}, {3, 1}}));
    EXPECT_EQ(scheduler_->GetHostCacheStats().device_evictions.request_reclaim.blocks, 0u);
    AckWriteBacks(plan);
    AbortAndRetire("f1");
    AckWriteBacks(PlanOnce());
    const Resume again = Probe("h-again", tokens);
    EXPECT_EQ(again.prefix_tokens, 22);
    EXPECT_EQ(again.load_rows, 9) << "five pages, the tail block and one checkpoint per State group";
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
TEST_P(StateCheckpointPrefillHostShardSuite, AnEarlierFinishLeavesALaterHittersInputUnmarked) {
    checkpoint_retention_requests_ = 0;  // plain LRU: this scenario ranks entries by use alone
    device_pages_ = 14;
    host_pages_ = 32;  // Keep Host LRU pressure out of this Device input-lifetime test.
    for (const auto& [policy, host_cache] : {std::pair{SchedulerConfig::HostWritePolicy::kWriteBack, true},
                                             std::pair{SchedulerConfig::HostWritePolicy::kWriteThrough, true},
                                             std::pair{SchedulerConfig::HostWritePolicy::kWriteThrough, false}}) {
        for (const bool g_finishes : {false, true}) {
            SCOPED_TRACE(testing::Message() << "policy " << static_cast<int>(policy) << ", host " << host_cache
                                            << ", g finishes " << g_finishes);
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
                ASSERT_EQ(chunks.size(), 1u) << id;
                EXPECT_EQ(chunks[0].prefix_tokens, 22) << id;
                const ExecutionPlan handoff = PlanOnce();
                ASSERT_TRUE(handoff.remote_decode.has_value()) << id;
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
            ASSERT_NE(FindForwardBatch(plan), nullptr);
            const std::vector<CacheOperation> stores = ExtractCacheOpsOfKind<WriteBackBatch>(plan);
            ASSERT_EQ(stores.size(), write_back ? 1u : 0u);
            const std::uint64_t reclaimed = scheduler_->GetHostCacheStats().device_evictions.request_reclaim.blocks;
            EXPECT_EQ(reclaimed, g_finishes ? 4u : 0u) << "the tail's KV block and three checkpoints";
            if (write_back && !g_finishes) {
                std::map<std::uint32_t, std::int32_t> rows_by_group;
                for (const std::uint32_t group : std::get<WriteBackBatch>(stores.front()).group_ids[0]) {
                    ++rows_by_group[group];
                }
                EXPECT_EQ(rows_by_group, (std::map<std::uint32_t, std::int32_t>{{0, 2}, {1, 1}, {2, 1}, {3, 1}}));
            }
            AckWriteBacks(plan);
            AbortAndRetire("f1");
            AckWriteBacks(PlanOnce());
            EXPECT_EQ(scheduler_->GetHostCacheStats().host_evictions.lru.blocks, 0u);
            const Resume again = Probe("g-again", g);
            const bool from_host = g_finishes && !write_back && host_cache;
            EXPECT_EQ(again.prefix_tokens, g_finishes && !from_host ? 0 : 22);
            EXPECT_EQ(again.load_rows, from_host ? 4 : 0) << "the tail block and one checkpoint per State group";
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
TEST_P(StateCheckpointPrefillHostShardSuite, AnOlderPublicationLeavesALaterHittersInputUnmarked) {
    checkpoint_retention_requests_ = 0;  // plain LRU: this scenario ranks entries by use alone
    device_pages_ = 24;
    host_pages_ = 40;
    for (const auto& [policy, host_cache] : {std::pair{SchedulerConfig::HostWritePolicy::kWriteBack, true},
                                             std::pair{SchedulerConfig::HostWritePolicy::kWriteThrough, true},
                                             std::pair{SchedulerConfig::HostWritePolicy::kWriteThrough, false}}) {
        SCOPED_TRACE(testing::Message() << "policy " << static_cast<int>(policy) << ", host " << host_cache);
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
            ASSERT_FALSE(chunks.empty()) << id;
            EXPECT_EQ(chunks[0].prefix_tokens, std::string{id} == "x" ? 0 : 22) << id;
            const ExecutionPlan handoff = PlanOnce();
            ASSERT_TRUE(handoff.remote_decode.has_value()) << id;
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
        ASSERT_EQ(RunPrefill("f1", 22).size(), 3u);
        // o's tail: its KV block and three checkpoints, and under write-back
        // the rest of o's segment, its five pages.
        const CacheEvictor::DeviceEvictionStats evictions = scheduler_->GetHostCacheStats().device_evictions;
        EXPECT_EQ(evictions.admission.blocks, write_back ? 9u : 4u);
        EXPECT_EQ(evictions.request_reclaim.blocks, 0u);
        AckWriteBacks(PlanOnce());
        AbortAndRetire("f1");
        AckWriteBacks(PlanOnce());
        const Resume again = Probe("g-again", g);
        EXPECT_EQ(again.prefix_tokens, 22);
        EXPECT_EQ(again.load_rows, 0);
        o.push_back(77);
        const Resume o_next = Probe("o-next", o);
        EXPECT_EQ(o_next.prefix_tokens, host_cache ? 22 : 0);
        EXPECT_EQ(o_next.load_rows, write_back ? 9 : host_cache ? 4 : 0);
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
TEST_F(StateCheckpointPrefillHostSuite, ARestoredInputIsStillMarkedByItsOwnFinish) {
    checkpoint_retention_requests_ = 0;  // plain LRU: this scenario ranks entries by use alone
    device_pages_ = 15;
    write_policy_ = SchedulerConfig::HostWritePolicy::kWriteThrough;
    role_ = Role::kFused;
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    config_.debug_force_retraction_interval = -7;  // the oldest Prefilling request, every seventh plan
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
    const std::vector<std::int32_t> s1 = MakeTokens(22);
    Submit(RequestWithTokens("s1", s1));
    ASSERT_EQ(RunPrefill("s1", 22).size(), 3u);  // plans 1-3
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
    ASSERT_NE(chunk, nullptr);
    EXPECT_EQ(chunk->extend_prefix_lens, std::vector<std::int32_t>{23});
    AckWriteBacks(first);
    SendForwardDone("h");

    Submit(RequestWithTokens("f0", MakeTokens(30, 1000)));
    const ExecutionPlan retraction = PlanOnce();  // plan 7
    ASSERT_EQ(scheduler_->RetractedSize(), 1u);
    ASSERT_NE(FindForwardBatch(retraction), nullptr) << "f0's first chunk";
    AckImageStores(retraction);
    AckWriteBacks(retraction);
    SendForwardDone("f0");
    AbortAndRetire("f0");
    const ExecutionPlan readmit = PlanOnce();
    ASSERT_NE(FindRestore(readmit), nullptr);
    AckRestores(readmit);
    AckWriteBacks(readmit);
    const ExecutionPlan second = PlanOnce();
    chunk = FindForwardBatch(second);
    ASSERT_NE(chunk, nullptr);
    EXPECT_EQ(chunk->extend_prefix_lens, std::vector<std::int32_t>{31});
    AckWriteBacks(second);
    SendForwardDone("h", {900});
    AckWriteBacks(PlanOnce());
    SendForwardDone("h", {901});
    SendFinish("h");
    AckWriteBacks(PlanOnce());

    const HostCacheStats before = scheduler_->GetHostCacheStats();
    Submit(RequestWithTokens("f1", MakeTokens(4, 2000)));
    const ExecutionPlan plan = PlanOnce();
    ASSERT_NE(FindForwardBatch(plan), nullptr);
    // In f1's plan alone: the input's three checkpoints, as h's reclaim.
    const HostCacheStats after = scheduler_->GetHostCacheStats();
    EXPECT_EQ(after.device_evictions.admission.blocks - before.device_evictions.admission.blocks, 0u);
    EXPECT_EQ(after.device_evictions.request_reclaim.blocks - before.device_evictions.request_reclaim.blocks, 3u);
    AckWriteBacks(plan);
    AbortAndRetire("f1");
    AckWriteBacks(PlanOnce());

    std::vector<std::int32_t> next = h;
    next.push_back(900);
    next.push_back(77);
    const Resume resumed = Probe("h-next", next);
    EXPECT_EQ(resumed.prefix_tokens, 40);
    EXPECT_EQ(resumed.load_rows, 0);
}

// A junction checkpoint is no superseded input: other prompts resume there.
// B shares A's first 8 tokens, so its first chunk is cut at the junction 8 and
// publishes the checkpoint there, which its second and last chunk [8, 14)
// reads; C resumes at that checkpoint and prefills [8, 14) in one chunk. Each
// finish marks nothing -- the checkpoint read is a page boundary, not a
// turn's tail -- so when f1 needs room the Device evicts by recency, B's own
// page and tail (C read the junction after B), nothing is dropped, and the
// next prompt sharing the 8 tokens still resumes at 8 on the Device.
TEST_P(StateCheckpointPrefillHostShardSuite, AJunctionCheckpointOutlivesTheHandOffsThatReadIt) {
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
    EXPECT_EQ(Probe("after-b", sharing(700)).prefix_tokens, 8);
    CompleteSession("c", sharing(900));
    EXPECT_EQ(Probe("after-c", sharing(1100)).prefix_tokens, 8);

    Submit(RequestWithTokens("f1", MakeTokens(4, 2000)));
    SendBootstrapped("f1");
    Submit(RequestWithTokens("f2", MakeTokens(4, 3000)));
    SendBootstrapped("f2");
    const ExecutionPlan plan = PlanOnce();
    ASSERT_NE(FindForwardBatch(plan), nullptr);
    const std::vector<CacheOperation> stores = ExtractCacheOpsOfKind<WriteBackBatch>(plan);
    ASSERT_EQ(stores.size(), 1u);
    const WriteBackBatch& store = std::get<WriteBackBatch>(stores.front());
    std::map<std::uint32_t, std::int32_t> rows_by_group;
    for (const std::uint32_t group : store.group_ids[0]) {
        ++rows_by_group[group];
    }
    EXPECT_EQ(rows_by_group, (std::map<std::uint32_t, std::int32_t>{{0, 2}, {1, 1}, {2, 1}, {3, 1}}));
    EXPECT_EQ(std::ranges::count(store.content_hashes[0], scheduler_->PrefixHashesForTokens(sharing(500)).back()), 1);
    EXPECT_EQ(scheduler_->GetHostCacheStats().device_evictions.request_reclaim.blocks, 0u);
    AckWriteBacks(plan);
    AbortAndRetire("f1");
    AbortAndRetire("f2");
    AckWriteBacks(PlanOnce());
    const Resume after = Probe("after-f1", sharing(1300));
    EXPECT_EQ(after.prefix_tokens, 8);
    EXPECT_EQ(after.load_rows, 0);
}

// The Host is s1's alone and a load of it is in flight: the segment f2's
// admission evicts from the Device cannot be placed without evicting a
// pinned entry, so it is dropped whole -- no copy, no Host eviction, its tail
// hint dropped -- and the admission proceeds.
TEST_P(StateCheckpointPrefillHostShardSuite, ASegmentHostCannotPlaceIsDroppedWhole) {
    host_pages_ = 6;
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    std::vector<std::int32_t> tokens = MakeTokens(22);
    CompleteSession("s1", tokens);
    Submit(RequestWithTokens("f1", MakeTokens(4, 1000)));
    SendBootstrapped("f1");
    Submit(RequestWithTokens("f2", MakeTokens(4, 1500)));
    SendBootstrapped("f2");
    AckWriteBacks(PlanOnce());
    ASSERT_EQ(scheduler_->HostPoolCachedBlocks(), 9);
    ASSERT_EQ(scheduler_->HostPoolFreeBlocks(), 0);
    AbortAndRetire("f1");
    AbortAndRetire("f2");
    AckWriteBacks(PlanOnce());
    CompleteSession("s2", MakeTokens(22, 2000));
    ASSERT_EQ(scheduler_->TailEntries(), 2u);

    tokens.push_back(77);
    Submit(RequestWithTokens("h", tokens));
    SendBootstrapped("h");
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(plan);
    ASSERT_NE(batch, nullptr);
    EXPECT_EQ(batch->extend_prefix_lens, std::vector<std::int32_t>{22}) << "the admission proceeds";
    EXPECT_TRUE(ExtractCacheOpsOfKind<WriteBackBatch>(plan).empty());
    const HostCacheStats stats = scheduler_->GetHostCacheStats();
    EXPECT_EQ(stats.eviction_stores.no_placement, 9u);
    EXPECT_EQ(stats.eviction_stores.ops, 1u) << "s1's only";
    EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), 9);
    EXPECT_EQ(scheduler_->TailEntries(), 1u) << "s2's tail hint left with its blocks";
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
TEST_P(StateCheckpointPrefillHostShardSuite, ASessionResumedFromHostIsNotCopiedAgain) {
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
    ASSERT_EQ(load_rows, 9);
    AckWriteBacks(first);
    SendForwardDone("h", {900});
    ASSERT_TRUE(PlanOnce().remote_decode.has_value());
    SendPdSucceeded("h");
    const std::uint64_t host_cached_before = scheduler_->GetHostCacheStats().eviction_stores.host_cached;

    Submit(RequestWithTokens("f2", MakeTokens(4, 2000)));
    SendBootstrapped("f2");
    Submit(RequestWithTokens("f2b", MakeTokens(4, 2500)));
    SendBootstrapped("f2b");
    const ExecutionPlan plan = PlanOnce();
    const std::vector<CacheOperation> stores = ExtractCacheOpsOfKind<WriteBackBatch>(plan);
    ASSERT_EQ(stores.size(), 1u);
    const WriteBackBatch& store = std::get<WriteBackBatch>(stores.front());
    std::map<std::uint32_t, std::int32_t> rows_by_group;
    for (const std::uint32_t group : store.group_ids[0]) {
        ++rows_by_group[group];
    }
    EXPECT_EQ(rows_by_group, (std::map<std::uint32_t, std::int32_t>{{0, 2}, {1, 1}, {2, 1}, {3, 1}}));
    EXPECT_EQ(scheduler_->GetHostCacheStats().eviction_stores.host_cached - host_cached_before, 5u);
    AckWriteBacks(plan);
}

// KV events follow each medium: a written-back boundary leaves the Device's
// stream when it leaves the Device, and joins the Host's once its write-back
// lands there.
TEST_P(StateCheckpointPrefillHostShardSuite, KvEventsFollowEachMedium) {
    kv_events_ = true;
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    CompleteSession("s1", MakeTokens(22));
    const std::vector<KvCacheEvent> stored = scheduler_->DrainKvEvents();
    // History pages precede the tail even though only the tail has State.
    ASSERT_EQ(stored.size(), 6u);
    std::set<std::uint64_t> stored_hashes;
    for (const auto& event : stored) {
        const auto& block = std::get<KvBlockStoredEvent>(event);
        EXPECT_EQ(block.medium, KvEventMedium::kDevice);
        stored_hashes.insert(block.block_hashes.begin(), block.block_hashes.end());
    }
    Submit(RequestWithTokens("f1", MakeTokens(4, 1000)));
    SendBootstrapped("f1");
    Submit(RequestWithTokens("f2", MakeTokens(4, 2000)));
    SendBootstrapped("f2");
    const ExecutionPlan plan = PlanOnce();
    ASSERT_EQ(ExtractCacheOpsOfKind<WriteBackBatch>(plan).size(), 1u);
    const std::vector<KvCacheEvent> removed = scheduler_->DrainKvEvents();
    ASSERT_EQ(removed.size(), stored.size()) << "the Host copies are not there yet";
    std::set<std::uint64_t> removed_hashes;
    for (const auto& event : removed) {
        const auto& block = std::get<KvBlockRemovedEvent>(event);
        EXPECT_EQ(block.medium, KvEventMedium::kDevice);
        removed_hashes.insert(block.block_hashes.begin(), block.block_hashes.end());
    }
    EXPECT_EQ(removed_hashes, stored_hashes);
    AckWriteBacks(plan);
    std::set<std::uint64_t> host_hashes;
    for (const auto& event : scheduler_->DrainKvEvents()) {
        const auto& block = std::get<KvBlockStoredEvent>(event);
        EXPECT_EQ(block.medium, KvEventMedium::kHost);
        host_hashes.insert(block.block_hashes.begin(), block.block_hashes.end());
    }
    EXPECT_EQ(host_hashes, stored_hashes);
    EXPECT_TRUE(scheduler_->DrainKvEvents().empty());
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
TEST_P(StateCheckpointPrefillHostShardSuite, PdTransferPinnedPagesAreNeverVictims) {
    device_pages_ = 14;
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    config_.max_scheduled_tokens = 36;
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
    const std::array<std::string, 4> group_names{"full", "state0", "state1", "state2"};
    Submit(RequestWithTokens("s1", MakeTokens(22)));
    SendBootstrapped("s1");
    RunPrefill("s1", 22);
    const ExecutionPlan handoff = PlanOnce();
    ASSERT_TRUE(handoff.remote_decode.has_value());
    AckWriteBacks(handoff);
    std::vector<std::int32_t> s2 = MakeTokens(22);
    s2.insert(s2.end(), {500, 501, 502, 503});
    Submit(RequestWithTokens("s2", s2));
    SendBootstrapped("s2");
    const std::vector<Chunk> s2_chunks = RunPrefill("s2", 26);
    const ExecutionPlan s2_handoff = PlanOnce();
    ASSERT_TRUE(s2_handoff.remote_decode.has_value());
    AckWriteBacks(s2_handoff);
    SendPdSucceeded("s2");
    // s2's first chunk ends at the junction: the next chunk's admission
    // publishes its live State blocks there.
    ASSERT_EQ(s2_chunks.size(), 2u);
    ASSERT_EQ(s2_chunks[0].prefix_tokens + s2_chunks[0].tokens, 20);
    // Each hand-off's block table by group: the full group's pages and tail
    // block, each State group's end state in slot 1.
    std::map<std::string, std::vector<std::int32_t>> s1_table;
    std::map<std::string, std::vector<std::int32_t>> s2_table;
    for (const std::string& group : group_names) {
        s1_table[group] = handoff.remote_decode->BlockTables().at(group).at(0);
        s2_table[group] = s2_handoff.remote_decode->BlockTables().at(group).at(0);
    }
    ASSERT_EQ(s1_table["full"].size(), 6u);
    ASSERT_EQ(s2_table["full"].size(), 7u);
    // s1 publishes no State checkpoint before its finish, so s2 recomputes
    // s1's five pages from the start. They stay s2's private duplicates
    // through its publications, so its hand-off reads the very blocks its
    // chunks wrote and exported.
    ASSERT_EQ(s2_chunks[0].prefix_tokens, 0);
    ASSERT_GE(s2_chunks[0].full_row.size(), 5u);
    for (std::size_t page = 0; page < 5; ++page) {
        EXPECT_NE(s2_table["full"][page], s1_table["full"][page]) << "page " << page << " is s2's own";
    }
    EXPECT_TRUE(std::equal(s2_chunks[0].full_row.begin(), s2_chunks[0].full_row.begin() + 5, s2_table["full"].begin()))
        << "publication leaves s2 on the blocks its chunks exported";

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
            EXPECT_TRUE(scheduler_->PdTransferPinned("s1"));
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
    EXPECT_EQ(ran, (std::vector<std::vector<std::string>>{{"f1"}, {}, {"f1"}, {"f1", "f2"}}));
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
    EXPECT_EQ(written_back, (std::vector<Rows>{s2_suffix, {}, junction, s1_prompt_end}))
        << "s1's pages leave only once its transfer finished";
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
TEST_F(StateCheckpointPrefillHostSuite, APromptAloneEvictsTheCheckpointOnItsOwnPathBlockByBlock) {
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
        ASSERT_TRUE(batch != nullptr && batch->request_ids == std::vector<std::string>{"big"})
            << "big waits at " << computed << " of " << prompt << " tokens";
        if (resumed_at < 0) {
            resumed_at = batch->extend_prefix_lens[0];
        }
        computed = batch->extend_prefix_lens[0] + batch->input_lengths[0];
        SendForwardDone("big", computed == prompt ? std::vector<std::int32_t>{900} : std::vector<std::int32_t>{});
    }
    ASSERT_TRUE(handoff.has_value());
    EXPECT_EQ(resumed_at, 8);
    const Rows checkpoint{{"state0", s1_handoff.remote_decode->BlockTables().at("state0").at(0)[1]},
                          {"state1", s1_handoff.remote_decode->BlockTables().at("state1").at(0)[1]},
                          {"state2", s1_handoff.remote_decode->BlockTables().at("state2").at(0)[1]}};
    EXPECT_EQ(written_back, checkpoint) << "only the checkpoint at 8 leaves";
    SendPdSucceeded("big");
    AckWriteBacks(PlanOnce());

    s1.push_back(77);
    const Resume resumed = Probe("s1-next", s1);
    EXPECT_EQ(resumed.prefix_tokens, 8);
    EXPECT_EQ(resumed.load_rows, 3) << "the three checkpoints load from the Host";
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
TEST_F(StateCheckpointPrefillHostSuite, AFailedAndAnAbortedHandOffFreeTheirPagesForTheSamePlansWriteBack) {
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
                ASSERT_EQ(store.op_ids.size(), 1u);
                for (std::size_t row = 0; row < store.src_pages[0].size(); ++row) {
                    written_back.push_back(store.src_pages[0][row]);
                    if (pinned.contains("a")) {
                        EXPECT_TRUE(scheduler_->PdTransferPinned("a"));
                        EXPECT_EQ(std::ranges::count(pinned["a"][group_names[store.group_ids[0][row]]],
                                                     store.src_pages[0][row]),
                                  0)
                            << "b's admission writes back a page a's transfer pins";
                    }
                }
            }
            SendForwardDone(id, chunk == 2 ? std::vector<std::int32_t>{900} : std::vector<std::int32_t>{});
            AckWriteBacks(plan);
        }
        const ExecutionPlan handoff = PlanOnce();
        ASSERT_TRUE(handoff.remote_decode.has_value());
        for (const std::string& group : group_names) {
            pinned[id][group] = handoff.remote_decode->BlockTables().at(group).at(0);
        }
        AckWriteBacks(handoff);
        EXPECT_EQ(written_back.size(), std::string(id) == "a" ? 0u : 9u) << "b's prefill writes s1 back";
    }
    EXPECT_EQ(pinned["a"]["full"].size(), 6u);
    EXPECT_EQ(pinned["b"]["full"].size(), 6u);
    EXPECT_EQ(scheduler_->PdTransferSize(), 2u);
    EXPECT_EQ(scheduler_->EmptyLcmBlocks(), 0);

    ExecutionEvent failed;
    failed.With(pd::FailedEvent{"a"});
    scheduler_->Advance(std::move(failed));
    SendAbortEvent("b");
    EXPECT_EQ(scheduler_->PdTransferSize(), 2u) << "both ended, their transfers still stopping";
    EXPECT_EQ(scheduler_->EmptyLcmBlocks(), 0) << "the pages wait for the transport";
    SendTransferStopped("a");
    SendTransferStopped("b");
    EXPECT_EQ(scheduler_->PdTransferSize(), 0u);
    EXPECT_EQ(scheduler_->EmptyLcmBlocks(), 6) << "each frees its three State parents";

    for (const auto& [id, start] : {std::pair{"f1", 1000}, std::pair{"f2", 2000}, std::pair{"f3", 3000}}) {
        Submit(RequestWithTokens(id, MakeTokens(2, start)));
        SendBootstrapped(id);
    }
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(plan);
    ASSERT_NE(batch, nullptr);
    EXPECT_EQ(batch->request_ids, (std::vector<std::string>{"f1", "f2", "f3"}));
    const std::vector<CacheOperation> stores = ExtractCacheOpsOfKind<WriteBackBatch>(plan);
    ASSERT_EQ(stores.size(), 1u);
    const WriteBackBatch& store = std::get<WriteBackBatch>(stores.front());
    ASSERT_EQ(store.op_ids.size(), 1u);
    EXPECT_EQ(store.source_pinned, std::vector<bool>{false});
    EXPECT_EQ(store.group_ids[0], (std::vector<std::uint32_t>{1, 0, 2, 3, 0, 0, 0, 0, 0}));
    EXPECT_EQ(store.src_pages[0].size(), 9u) << "s2: its three checkpoints and six KV blocks";
    // Every State block is a parent of its own, so a page id names the
    // parent whichever State group takes it.
    std::set<std::int32_t> state_zeroed;
    for (const std::string& group : {"state0", "state1", "state2"}) {
        state_zeroed.insert(plan.pages_to_zero.at(group).begin(), plan.pages_to_zero.at(group).end());
    }
    EXPECT_EQ(state_zeroed.size(), 9u);
    for (const std::string& id : {"a", "b"}) {
        EXPECT_EQ(std::ranges::count(plan.pages_to_zero.at("full"), pinned[id]["full"].back()), 1) << id;
        for (const std::string& group : {"state0", "state1", "state2"}) {
            EXPECT_EQ(pinned[id][group].at(0), 0) << id << " " << group;
            EXPECT_TRUE(state_zeroed.contains(pinned[id][group].at(1))) << id << " " << group;
        }
    }
    EXPECT_TRUE(state_zeroed.contains(store.src_pages[0][0])) << "s2's group-1 checkpoint";
    EXPECT_TRUE(state_zeroed.contains(store.src_pages[0][2])) << "s2's group-2 checkpoint";
    EXPECT_TRUE(state_zeroed.contains(store.src_pages[0][3])) << "s2's group-3 checkpoint";
    const HostCacheStats stats = scheduler_->GetHostCacheStats();
    EXPECT_EQ(stats.eviction_stores.ops, 2u);
    EXPECT_EQ(stats.eviction_stores.no_placement, 0u);
    AckWriteBacks(plan);
    EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), 18) << "s1 and s2, nine blocks each";

    const ExecutionPlan next = PlanOnce();
    EXPECT_TRUE(ExtractCacheOpsOfKind<WriteBackBatch>(next).empty());
    EXPECT_EQ(scheduler_->GetHostCacheStats().eviction_stores.ops, 2u);
    EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), 18);
}

// Two schedulers fed the same sessions and events build the same write-back
// batches, byte for byte: every decision rests on scheduler state alone.
TEST_P(StateCheckpointPrefillHostShardSuite, WriteBackPlansMatchOnMirroredSchedulers) {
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
    ASSERT_EQ(first.size(), 2u);
    ASSERT_EQ(second.size(), first.size());
    for (std::size_t i = 0; i < first.size(); ++i) {
        EXPECT_EQ(second[i].op_ids, first[i].op_ids);
        EXPECT_EQ(second[i].group_ids, first[i].group_ids);
        EXPECT_EQ(second[i].src_pages, first[i].src_pages);
        EXPECT_EQ(second[i].dst_pages, first[i].dst_pages);
        EXPECT_EQ(second[i].content_hashes, first[i].content_hashes);
        EXPECT_EQ(second[i].page_offsets, first[i].page_offsets);
        EXPECT_EQ(second[i].source_pinned, first[i].source_pinned);
    }
}

// Six sessions take turns, each turn its previous prompt plus four tokens,
// over a Device of 22 parents and a Host of 18. Either tier alone holds three
// of them beside the turn running (with write-through, a fourth session's
// growing turns already miss); together they hold seven. So with write-back
// every turn after the first lap resumes exactly where its session's
// previous turn ended, while write-through misses every one of them: its
// Host keeps the newest sessions, a copy of what the Device holds.
TEST_P(StateCheckpointPrefillHostShardSuite, WriteBackHoldsMoreSessionsThanEitherTier) {
    constexpr std::int32_t kSessions = 6;
    constexpr std::int32_t kLaps = 4;
    device_pages_ = 23;
    host_pages_ = 19;
    for (const auto policy :
         {SchedulerConfig::HostWritePolicy::kWriteBack, SchedulerConfig::HostWritePolicy::kWriteThrough}) {
        SCOPED_TRACE(static_cast<int>(policy));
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
                    ASSERT_NE(batch, nullptr);
                    ASSERT_EQ(batch->request_ids, std::vector<std::string>{id});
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
            EXPECT_EQ(hits, previous_ends);
        } else {
            EXPECT_EQ(hits, std::vector<std::int32_t>(hits.size(), 0));
        }
    }
}

// s1's first decode publishes its prompt end, 22 -- the tail block and three
// checkpoints -- and nothing streams to the Host. One decode later s1 no
// longer reads those checkpoints, and f1's first chunk, beside s1's decode in
// one mixed batch, takes their room: the plan that evicts the tail copies it
// to the Host, stream-ordered, and the ACK publishes its four blocks there. A
// prompt that leaves s1 at 22 loads them back.
TEST_F(StateCheckpointFusedHostSuite, ThePromptEndTheFirstDecodePublishesLeavesWithItsWriteBack) {
    device_pages_ = 15;
    Reset(/*host_cache=*/true, /*decode_width=*/1);
    config_.enable_mixed_prefill_decode = true;
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
    const std::vector<std::int32_t> s1 = MakeTokens(22);
    Submit(RequestWithTokens("s1", s1));
    RunPrefill("s1", 22);
    const ExecutionPlan first_decode = PlanOnce();
    ASSERT_NE(FindForwardBatch(first_decode), nullptr);
    ASSERT_EQ(FindForwardBatch(first_decode)->request_ids, std::vector<std::string>{"s1"});
    EXPECT_TRUE(ExtractCacheOpsOfKind<WriteBackBatch>(first_decode).empty()) << "nothing streams at publication";
    SendForwardDone("s1", {901});

    Submit(RequestWithTokens("f1", MakeTokens(4, 1000)));
    const ExecutionPlan plan = PlanOnce();
    ASSERT_NE(FindForwardBatch(plan), nullptr);
    EXPECT_EQ(FindForwardBatch(plan)->request_ids, (std::vector<std::string>{"f1", "s1"}));
    const std::vector<CacheOperation> stores = ExtractCacheOpsOfKind<WriteBackBatch>(plan);
    ASSERT_EQ(stores.size(), 1u);
    const WriteBackBatch& store = std::get<WriteBackBatch>(stores.front());
    ASSERT_EQ(store.op_ids.size(), 1u);
    EXPECT_EQ(store.source_pinned, std::vector<bool>{false});
    EXPECT_EQ(store.group_ids[0], (std::vector<std::uint32_t>{1, 0, 2, 3})) << "the tail block and its checkpoints";
    const HostCacheStats stats = scheduler_->GetHostCacheStats();
    EXPECT_EQ(stats.publication_stores.ops + stats.finish_stores.ops, 0u);
    EXPECT_EQ(stats.eviction_stores.ops, 1u);
    EXPECT_EQ(stats.device_evictions.admission.blocks, 4u);
    EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), 0) << "published at the ACK, not before";
    AckWriteBacks(plan);
    EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), 4);

    SendForwardDone("s1", {902});
    SendForwardDone("f1", {903});
    SendFinish("s1");
    SendFinish("f1");
    AckWriteBacks(PlanOnce());
    std::vector<std::int32_t> branch = s1;
    branch.push_back(77);
    const Resume resumed = Probe("branch", branch);
    EXPECT_EQ(resumed.prefix_tokens, 22);
    EXPECT_EQ(resumed.load_rows, 4);
}

// A decoding request holds the KV pages under its prompt end. s1's prompt ends
// on a page boundary, 20: its first decode publishes the State checkpoints
// there, and one decode later s1 no longer reads them, but under write-back
// they leave only with the pages they need, which s1 holds while it decodes.
// f1's first chunk passes them over though they are older than s0's session,
// which leaves instead; once s1 finishes, f2's first chunk takes the three
// checkpoints at s1's prompt end, with s1's end-state tail, and writes them
// back; the prompt's KV pages stay.
TEST_F(StateCheckpointFusedHostSuite, APageAlignedPromptEndLeavesOnlyAfterItsRequestFinishes) {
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
    ASSERT_EQ(scheduler_->RequestTokenSize("s0"), -1);
    const HostCacheStats before = scheduler_->GetHostCacheStats();
    Submit(RequestWithTokens("f1", MakeTokens(8, 1000)));
    EXPECT_EQ(run(2), 0) << "s1 decodes on the pages its checkpoints need";
    const HostCacheStats after = scheduler_->GetHostCacheStats();
    EXPECT_GT(after.eviction_stores.ops, before.eviction_stores.ops) << "f1 took s0's room instead";
    finish_on_token = {"s1", "f1"};
    run(1);
    Submit(RequestWithTokens("f2", MakeTokens(30, 2000)));
    EXPECT_EQ(run(1), 3) << "s1's prompt left with its three checkpoints";
}

// A clear refuses while an eviction write-back is out -- its Host blocks are
// taken and its tree node held until the ACK publishes it -- and goes ahead
// once the ACK lands. f1 took s1's end state at 23, the tail no turn has read
// yet: the Host holds it, and s1's next turn resumes there, loading it. The
// clear drops s1's prompt, which only the Device held, so the Host tail
// continues a prefix no probe reaches and the next turn starts over.
TEST_F(StateCheckpointFusedHostSuite, AClearWaitsForTheEvictionWriteBackInFlight) {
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
    ASSERT_EQ(Probe("touch-prompt-end", prompt_branch).prefix_tokens, 22);

    Submit(RequestWithTokens("f1", MakeTokens(22, 1000)));
    const ExecutionPlan eviction = PlanOnce();
    ASSERT_EQ(ExtractCacheOpsOfKind<WriteBackBatch>(eviction).size(), 1u);
    SendForwardDone("f1");
    AbortAndRetire("f1");
    const ExecutionPlan after_abort = PlanOnce();
    EXPECT_FALSE(scheduler_->CanClearCache());
    EXPECT_FALSE(scheduler_->ClearL1Cache()) << "the eviction write-back is in flight";
    AckWriteBacks(eviction);
    AckWriteBacks(after_abort);
    EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), 4) << "the tail block and three checkpoints";
    std::vector<std::int32_t> next = s1;
    next.push_back(900);
    next.push_back(77);
    const Resume before_clear = Probe("s1-next", next);
    EXPECT_EQ(before_clear.prefix_tokens, 23);
    EXPECT_EQ(before_clear.load_rows, 4);

    EXPECT_TRUE(scheduler_->ClearL1Cache());
    EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), 4) << "a Device-only clear leaves the Host as it is";
    const Resume after_clear = Probe("s1-next-again", next);
    EXPECT_EQ(after_clear.prefix_tokens, 0);
    EXPECT_EQ(after_clear.load_rows, 0);
}

// A request as long as the Device holds, behind a finished session's cache:
// its admissions evict that cache, written back plan by plan, and it runs to
// its last token without a retraction or an abort; then nothing is pinned
// or in flight.
TEST_F(StateCheckpointFusedHostSuite, ARequestTheSizeOfTheDeviceRunsToItsEnd) {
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
        EXPECT_TRUE(plan.aborts.empty());
        EXPECT_EQ(FindSnapshotStore(plan), nullptr) << "nothing is retracted";
        AckWriteBacks(plan);
        const ForwardBatch* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr);
        ASSERT_EQ(batch->request_ids, std::vector<std::string>{"big"});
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
    EXPECT_EQ(generated, 32);
    AckWriteBacks(PlanOnce());
    EXPECT_EQ(scheduler_->RequestTokenSize("big"), -1);
    EXPECT_GT(scheduler_->GetHostCacheStats().eviction_stores.ops, 0u);
    EXPECT_EQ(scheduler_->HostPoolPinnedBlocks(), 0);
    EXPECT_TRUE(scheduler_->CanClearCache());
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
TEST_F(StateCheckpointFusedHostSuite, AnInForwardCheckpointNeverEvictsBlockByBlock) {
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
    EXPECT_EQ(shapes, (std::vector<std::array<std::int32_t, 3>>{{24, 8, 0}, {32, 8, 0}, {40, 4, 0}, {44, 2, 0}}))
        << "{prefix, tokens, checkpoint} per chunk: a cut at 44";
    const HostCacheStats after = scheduler_->GetHostCacheStats();
    EXPECT_EQ(after.eviction_stores.ops - before.eviction_stores.ops, 1u);
    EXPECT_EQ(after.device_evictions.admission.blocks - before.device_evictions.admission.blocks, 3u)
        << "the checkpoint at 20";
    AbortAndRetire("big");
    AckWriteBacks(PlanOnce());

    s0.push_back(77);
    const Resume resumed = Probe("s0-next", s0);
    EXPECT_EQ(resumed.prefix_tokens, 24);
    EXPECT_EQ(resumed.load_rows, 0) << "the checkpoint at 24 stayed on the Device";
}

// A restore that evicts cache only the Device holds writes it back in its own
// plan, the store placed ahead of the restore that reuses its pages: the
// runtime runs a plan's stores before its loads. r is retracted by the knob
// (every fifth plan) and its image held; s's session finishes while r is
// out, leaving Device-only cache, and q runs. When r's image lands, r's
// restore takes s's pages beside q's decode.
TEST_F(StateCheckpointFusedHostSuite, ARestoresEvictionStoreRunsBeforeTheRestoreInTheSamePlan) {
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
            ASSERT_TRUE(image.has_value()) << "the knob retracted r";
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
            ASSERT_EQ(FindSnapshotStore(plan)->request_ids, std::vector<std::string>{"r"});
            image = std::move(plan);
            continue;
        }
        AckWriteBacks(plan);
        if (FindRestore(plan) != nullptr) {
            const HostCacheStats after = scheduler_->GetHostCacheStats();
            EXPECT_GT(after.device_evictions.restore.blocks, before.device_evictions.restore.blocks);
            EXPECT_EQ(after.eviction_stores.ops, before.eviction_stores.ops + 1);
            restore = std::move(plan);
        }
    }
    ASSERT_TRUE(restore.has_value());
    EXPECT_EQ(FindRestore(*restore)->request_ids, std::vector<std::string>{"r"});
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
    ASSERT_TRUE(store_at.has_value() && restore_at.has_value());
    EXPECT_LT(*store_at, *restore_at);
    const WriteBackBatch& store = std::get<WriteBackBatch>(std::get<CacheOperation>(restore->Operations()[*store_at]));
    ASSERT_EQ(store.op_ids.size(), 1u);
    EXPECT_EQ(store.source_pinned, std::vector<bool>{false});
    // Some restored physical LCM parent is one the store reads (even if the
    // freed parent rebound to another group).
    std::set<std::int32_t> read_parents;
    for (std::size_t row = 0; row < store.src_pages[0].size(); ++row) {
        const std::int32_t packing = store.group_ids[0][row] == 0 ? 4 : 1;
        read_parents.insert((store.src_pages[0][row] - 1) / packing + 1);
    }
    const SnapshotRestoreBatch& restored = *FindRestore(*restore);
    bool reused = false;
    for (std::size_t row = 0; row < restored.dst_pages[0].size(); ++row) {
        const std::int32_t packing = restored.group_ids[0][row] == 0 ? 4 : 1;
        reused = reused || read_parents.contains((restored.dst_pages[0][row] - 1) / packing + 1);
    }
    for (const CacheOperation& op : ExtractCacheOpsOfKind<LoadBackBatch>(*restore)) {
        const LoadBackBatch& load = std::get<LoadBackBatch>(op);
        for (std::size_t row = 0; row < load.dst_pages[0].size(); ++row) {
            const std::int32_t packing = load.group_ids[0][row] == 0 ? 4 : 1;
            reused = reused || read_parents.contains((load.dst_pages[0][row] - 1) / packing + 1);
        }
    }
    EXPECT_TRUE(reused);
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

TEST_F(ActiveInputCheckpointSuite, AnInteriorCheckpointPublishesItsOwnRecentWindow) {
    for (const bool host_cache : {false, true}) {
        for (const std::int32_t grain : {1, kP, 2 * kP}) {
            for (const std::int32_t prompt_tokens : {1, 4, 5, 8, 31, 32, 35, 37, 40}) {
                SCOPED_TRACE(host_cache);
                SCOPED_TRACE(grain);
                SCOPED_TRACE(prompt_tokens);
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
                    ASSERT_NE(batch, nullptr);
                    ASSERT_EQ(batch->request_ids, std::vector<std::string>{"live"});
                    const bool prefill_left =
                        batch->NumExtends() > 0 &&
                        batch->extend_prefix_lens[0] + batch->input_lengths[0] < batch->prefill_lengths[0];
                    SendForwardDone("live",
                                    prefill_left ? std::vector<std::int32_t>{} : std::vector<std::int32_t>{900});
                }
                ASSERT_EQ(scheduler_->DecodingSize(), 1u);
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
                EXPECT_EQ(Probe("next", std::move(next)).prefix_tokens, expected);
                EXPECT_EQ(scheduler_->GetHostCacheStats().host_evictions.lru.blocks, 0u);
                EXPECT_EQ(scheduler_->AvailableLcmBlocks(), config_.device_allocator.NumUsableBlocks());
                EXPECT_EQ(scheduler_->HostPoolPinnedBlocks(), 0);
            }
        }
    }
}

TEST_F(ActiveInputCheckpointSuite, ALongDecodeKeepsAnInputCheckpointForTheNextTurn) {
    // The 31-token prompt writes its checkpoint inside a forward; the
    // 35-token prompt reaches the boundary at a prefill chunk end instead.
    for (const std::int32_t prompt_tokens : {31, 32, 35, 36}) {
        SCOPED_TRACE(prompt_tokens);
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
            EXPECT_EQ(scheduler_->RetractedSize(), 0u);
        };
        for (std::int32_t i = 0; i < 4; ++i) {
            run_step();
        }
        ASSERT_GT(scheduler_->RequestTokenSize("live"), prompt_tokens);
        for (std::int32_t i = 0; i < 80; ++i) {
            SCOPED_TRACE(i);
            const std::string id = "pressure-" + std::to_string(i);
            Submit(RequestWithTokens(id, MakeTokens(12, 1000 + i * 32)));
            for (std::int32_t step = 0; step < 8 && scheduler_->RequestTokenSize(id) >= 0; ++step) {
                run_step();
            }
            ASSERT_EQ(scheduler_->RequestTokenSize(id), -1);
        }
        ASSERT_GT(scheduler_->GetHostCacheStats().host_evictions.lru.blocks, 0u);
        ASSERT_GT(scheduler_->RequestTokenSize("live"), prompt_tokens + 20);
        SendFinish("live");
        run_step();
        for (std::int32_t i = 0; i < 2; ++i) {
            const std::string id = "between-turns-" + std::to_string(i);
            Submit(RequestWithTokens(id, MakeTokens(12, 10000 + i * 32)));
            for (std::int32_t step = 0; step < 8 && scheduler_->RequestTokenSize(id) >= 0; ++step) {
                run_step();
            }
            ASSERT_EQ(scheduler_->RequestTokenSize(id), -1);
        }
        std::vector<std::int32_t> next = prompt;
        next.back() = 777;
        next.push_back(778);
        EXPECT_EQ(Probe("next", next).prefix_tokens, (prompt_tokens - 1) / kP * kP);
        EXPECT_EQ(scheduler_->AvailableLcmBlocks(), config_.device_allocator.NumUsableBlocks());
        EXPECT_EQ(scheduler_->HostPoolPinnedBlocks(), 0);
    }
}

TEST_F(StateCheckpointInForwardRetractionPoolSuite, RetainingAnInputCannotBlockItsOwnersGeneration) {
    // The smallest pool the startup bound admits r on: its 54-token limit in
    // the full group, a tail handover and the copy-in block beside it, and
    // two slots per State group.
    pool_pages_ = 23;
    prefix_replay_tokens_ = 0;
    force_retraction_interval_ = 0;
    for (const bool host_cache : {false, true}) {
        SCOPED_TRACE(host_cache);
        Reset(host_cache, /*decode_width=*/1);
        const Outcome out = DriveOne(RequestWithTokens("r", MakeTokens(22)), /*finish_after=*/32);
        EXPECT_TRUE(out.finished);
        EXPECT_FALSE(out.stalled);
        EXPECT_EQ(out.retractions, 0);
        ExpectEveryBlockFreeOrCacheOnly();
    }
}

TEST(InputCheckpointRetention, HoldsCompleteDependenciesAcrossTiersAndReleasesIncompleteOnes) {
    // The cached window crosses a prefix boundary. The replayable group has
    // no cached blocks and must not prevent retaining the complete input.
    for (const std::int32_t missing : {-1, 0, 4}) {
        SCOPED_TRACE(missing);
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
            ASSERT_EQ(blocks.size(), 1u);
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
        EXPECT_EQ(retained.size(), missing == -1 ? keys.size() : 0u);
        coordinator.RefreshRetainedCheckpoint(retained, /*request_access_epoch=*/0);
        for (std::size_t i = 0; i < keys.size(); ++i) {
            if (static_cast<std::int32_t>(i) == missing) {
                continue;
            }
            const BlockPool& pool = i % 2 == 0 ? device : host;
            const auto entry = coordinator.GroupPrefixIndex(keys[i].group_id).Inspect(pool, keys[i]);
            ASSERT_TRUE(entry);
            EXPECT_EQ(entry->pinned, missing == -1);
            EXPECT_FALSE(entry->metadata.eviction.was_acquired) << "retention is not a prefix hit";
            if (missing == -1) {
                EXPECT_GT(entry->metadata.eviction.last_access_epoch, epochs[i]);
            } else {
                EXPECT_EQ(entry->metadata.eviction.last_access_epoch, epochs[i]);
            }
        }
        retained.clear();
        for (std::size_t i = 0; i < keys.size(); ++i) {
            if (static_cast<std::int32_t>(i) != missing) {
                const BlockPool& pool = i % 2 == 0 ? device : host;
                EXPECT_FALSE(coordinator.GroupPrefixIndex(keys[i].group_id).Inspect(pool, keys[i])->pinned);
            }
        }
    }
}

TEST(InputCheckpointRetention, RefreshPreservesSessionOwnershipAcrossTiers) {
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
    auto admitted = coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{},
                                      /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt, "session",
                                      /*cache_group_id=*/{});
    ASSERT_TRUE(admitted);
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
    ASSERT_EQ(retained.size(), 2u);
    coordinator.RefreshRetainedCheckpoint(retained, admitted->access_epoch);
    coordinator.Free(tables);
    admitted->session_access = {};
    // A retained checkpoint remains pinned until the finishing request drops
    // its hold, then the same session hint must age both cache tiers.
    EXPECT_EQ(coordinator.DemoteSession("session", false), 0u);
    retained.clear();
    EXPECT_EQ(coordinator.DemoteSession("session", false), 2u);
    EXPECT_EQ(coordinator.GroupPrefixIndex(0).Inspect(device, device_key)->metadata.eviction.last_access_epoch, 0u);
    EXPECT_EQ(coordinator.GroupPrefixIndex(1).Inspect(host, host_key)->metadata.eviction.last_access_epoch, 0u);
    EXPECT_EQ(coordinator.DemoteSession("session", false), 0u);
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
        ASSERT_TRUE_OR_RETURN(batch != nullptr, {});
        const auto it = std::ranges::find(batch->request_ids, id);
        ASSERT_TRUE_OR_RETURN(it != batch->request_ids.end(), {});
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

TEST_F(StateFoldSuite, ARetractionListsTheDecodingVictimsLiveBlocksToFold) {
    for (const bool deferred : {false, true}) {
        SCOPED_TRACE(::testing::Message() << "deferred=" << deferred);
        Start(deferred, /*snapshot_pages=*/0, /*force_retraction_interval=*/1);
        Submit(RequestWithTokens("r", MakeTokens(6)));
        PlanOnce();
        SendForwardDone("r", {101});
        const Folds live = LiveBlocks(PlanOnce(), "r");
        EXPECT_EQ(live.size(), deferred ? 3u : 0u);
        SendForwardDone("r", {102});
        std::optional<ExecutionPlan> retraction;
        for (int round = 0; round < 3 && scheduler_->RetractedSize() == 0; ++round) {
            retraction = PlanOnce();
        }
        ASSERT_EQ(scheduler_->RetractedSize(), 1u);
        // The image reads these blocks; no peer is configured, and the fold
        // does not depend on one.
        EXPECT_EQ(retraction->state_folds, live);
        EXPECT_FALSE(retraction->state_commit_fence.has_value());
    }
}

// A snapshot pool of one usable page and no Host tier: the image the split
// plans after the publication cannot be held, so the victim is aborted, but
// its publication stands and a later prompt resumes from its endpoint. The
// plan still lists the block for the fold, which completes that endpoint.
TEST_F(StateFoldSuite, ARefusedImageStillFoldsTheEndpointItsRetractionPublished) {
    Start(/*deferred=*/true, /*snapshot_pages=*/2, /*force_retraction_interval=*/0);
    Submit(RequestWithTokens("r", MakeTokens(6)));
    PlanOnce();
    SendForwardDone("r", {101});
    const Folds live = LiveBlocks(PlanOnce(), "r");
    ASSERT_EQ(live.size(), 3u);
    SendForwardDone("r", {102});

    ExecutionPlan plan;
    ASSERT_TRUE(SchedulerTestAccess::RetractVictim(*scheduler_, "r", plan).has_value());
    ASSERT_EQ(plan.aborts.size(), 1u);
    EXPECT_EQ(plan.aborts.front().request_id, "r");
    EXPECT_EQ(plan.state_folds, live);

    const Resume hit = Probe("hit", {1, 2, 3, 4, 5, 6, 101, 77});
    EXPECT_EQ(hit.prefix_tokens, 7);
    EXPECT_EQ(hit.state_row.at(0), live.at("state0").front().page) << "the hit reads the folded block";
}

// "a" finishes at 9 computed tokens and publishes that endpoint; "b" extends
// the same tokens to the same point and is retracted there. b's publication
// swaps its live blocks for a's equal entries, which hold the complete state,
// so nothing is folded into them.
TEST_F(StateFoldSuite, ABlockThePublicationSwappedForAnEqualEntryIsNotFolded) {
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
    ASSERT_EQ(LiveBlocks(PlanOnce(), "b").size(), 3u);
    SendForwardDone("b", {104});

    ExecutionPlan plan;
    ASSERT_TRUE(SchedulerTestAccess::RetractVictim(*scheduler_, "b", plan).has_value());
    EXPECT_TRUE(plan.state_folds.empty());
}

// On Role::kD with extra residents, a victim's request row can differ from its
// decode permit. Retraction folds the permit (column 3) and the same plan
// regrants that permit to the waiting request as fresh.
TEST_F(StateFoldSuite, ADecodeRoleRetractionFoldsThePermitAndRegrantsItFresh) {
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
    for (const std::string& id : {"next", "victim"}) {
        SendBootstrapped(id);
        ASSERT_TRUE(PlanOnce().remote_prefill.has_value());  // plans 1, 2
    }
    auto send_ready = [&](const std::string& id) {
        ExecutionEvent event;
        event.With(pd::RemotePrefillDoneEvent{id, 42});
        scheduler_->Advance(std::move(event));
    };
    send_ready("victim");
    const ExecutionPlan first = PlanOnce();  // plan 3: victim gets permit 1
    const ForwardBatch* first_batch = FindForwardBatch(first);
    ASSERT_NE(first_batch, nullptr);
    EXPECT_EQ(first_batch->request_ids, (std::vector<std::string>{"victim"}));
    EXPECT_EQ(first_batch->request_pool_indices, (std::vector<std::int32_t>{2}));
    EXPECT_EQ(first_batch->execution_slots, (std::vector<std::int32_t>{1}));
    EXPECT_EQ(first_batch->execution_slot_fresh, (std::vector<bool>{true}));
    SendForwardDone("victim", {43});
    const Folds live = LiveBlocks(PlanOnce(), "victim");  // plan 4
    ASSERT_EQ(live.size(), 3u);
    SendForwardDone("victim", {44});
    send_ready("next");

    const ExecutionPlan retract = PlanOnce();  // plan 5
    EXPECT_EQ(retract.state_folds, live);
    const ForwardBatch* regranted = FindForwardBatch(retract);
    ASSERT_NE(regranted, nullptr);
    EXPECT_EQ(regranted->request_ids, (std::vector<std::string>{"next"}));
    EXPECT_EQ(regranted->execution_slots, (std::vector<std::int32_t>{1}));
    EXPECT_EQ(regranted->execution_slot_fresh, (std::vector<bool>{true}));
}

// A restored request's live block already holds its folded state, while its
// execution slot has not run a forward for it yet (and may still hold another
// owner's records). Retracting it before that first resumed forward must emit
// no fold.
TEST_F(StateFoldSuite, ARestoredVictimRetractedBeforeItsFirstResumedForwardIsNotFolded) {
    Start(/*deferred=*/true, /*snapshot_pages=*/0, /*force_retraction_interval=*/1);
    Submit(RequestWithTokens("r", MakeTokens(6)));
    PlanOnce();
    SendForwardDone("r", {101});
    const Folds live = LiveBlocks(PlanOnce(), "r");
    ASSERT_EQ(live.size(), 3u);
    SendForwardDone("r", {102});
    std::optional<ExecutionPlan> retraction;
    for (int round = 0; round < 3 && scheduler_->RetractedSize() == 0; ++round) {
        retraction = PlanOnce();
    }
    ASSERT_EQ(scheduler_->RetractedSize(), 1u);
    EXPECT_EQ(retraction->state_folds, live);
    AckImageStores(*retraction);
    const ExecutionPlan restore = PlanOnce();
    ASSERT_NE(FindRestore(restore), nullptr);
    AckRestores(restore);

    ExecutionPlan before_forward;
    ASSERT_FALSE(SchedulerTestAccess::RetractVictim(*scheduler_, "r", before_forward).has_value());
    EXPECT_TRUE(before_forward.state_folds.empty());
}

// Request-aware placement on hybrid full-attention + recurrent-state layouts
// (one packed full-attention group with block_granularity == prefix_granularity
// == 128 and packing 12 or 6, alongside three packing-1 state groups).
class HybridFullAndStateRequestAwareSuite : public SchedulerTestSuite {
protected:
    static constexpr std::int32_t kP = 128;

    SchedulerConfig MakeHybridConfig(std::int32_t total_lcm_pages, std::int32_t full_packing, std::int32_t full_shards,
                                     bool disable_prefix_cache, bool enable_host_and_snapshot,
                                     std::int32_t state_packing = 1) {
        SchedulerConfig cfg{};
        cfg.prefix_granularity = kP;
        cfg.device_allocator.total_pages = total_lcm_pages + 1;
        cfg.host_allocator.total_pages = enable_host_and_snapshot ? (total_lcm_pages + 1) * 2 : 0;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.disable_l2_cache = !enable_host_and_snapshot;
        cfg.disable_prefix_cache = disable_prefix_cache;
        cfg.max_scheduled_tokens = 2048;
        cfg.max_batch_size = 16;
        cfg.max_resident_requests = 16;
        cfg.decode_input_tokens = 1;
        cfg.overlap_schedule_depth = 0;
        cfg.role = Role::kFused;
        cfg.block_placement_policy = BlockPlacementPolicy::kRequestAware;
        cfg.cache_groups.push_back(CacheGroupConfig{
            .group_id = "full",
            .block_granularity = kP,
            .total_pages = (total_lcm_pages + 1) * full_packing,
            .cache_blocks_per_lcm_block = full_packing,
            .attn_kind = AttnKind::kFull,
            .shard_count = full_shards,
        });
        for (const std::string& id : {"state0", "state1", "state2"}) {
            cfg.cache_groups.push_back(CacheGroupConfig{
                .group_id = id,
                .block_granularity = 0,
                .total_pages = (total_lcm_pages + 1) * state_packing,
                .cache_blocks_per_lcm_block = state_packing,
                .attn_kind = AttnKind::kState,
            });
        }
        if (enable_host_and_snapshot) {
            SetTestSnapshotPool(cfg);
            cfg.max_retracted_requests = 8;
        } else {
            cfg.snapshot_allocator.total_pages = 1;
            cfg.max_retracted_requests = 0;
        }
        return WithHostPackingFromDevice(cfg);
    }

    SchedulerConfig MakeConfig() override {
        return MakeHybridConfig(/*total_lcm_pages=*/64, /*full_packing=*/12, /*full_shards=*/1,
                                /*disable_prefix_cache=*/false, /*enable_host_and_snapshot=*/false);
    }

    static std::int32_t ParentOf(std::int32_t page, std::int32_t packing) { return (page - 1) / packing + 1; }

    static std::set<std::int32_t> ParentsOf(const std::vector<std::int32_t>& pages, std::int32_t packing) {
        std::set<std::int32_t> parents;
        for (const std::int32_t page : pages) {
            if (page > 0) {
                parents.insert(ParentOf(page, packing));
            }
        }
        return parents;
    }

    static std::vector<std::int32_t> RowOf(const ForwardBatch& batch, const std::string& group,
                                           const std::string& req_id) {
        const auto it = std::ranges::find(batch.request_ids, req_id);
        ASSERT_TRUE_OR_RETURN(it != batch.request_ids.end(), {});
        return batch.BlockTables().at(group).at(static_cast<std::size_t>(it - batch.request_ids.begin()));
    }

    static std::vector<std::int32_t> NonZeroRowOf(const ForwardBatch& batch, const std::string& group,
                                                  const std::string& req_id) {
        std::vector<std::int32_t> pages = RowOf(batch, group, req_id);
        std::erase_if(pages, [](std::int32_t page) { return page <= 0; });
        return pages;
    }

    void LandBatch(const ExecutionPlan& plan, std::int32_t& tok) {
        const ForwardBatch* batch = FindForwardBatch(plan);
        if (batch == nullptr) {
            return;
        }
        ExecutionEvent results;
        for (const std::string& id : batch->request_ids) {
            results.With(forward::ExtendResult{.request_id = id, .tokens = {++tok}});
        }
        scheduler_->Advance(results);
    }
};

TEST_F(HybridFullAndStateRequestAwareSuite, InterleavedDecodeIsolatesParentsAndReclaimsWholeParentsForState) {
    for (const std::int32_t packing : {12, 6}) {
        SCOPED_TRACE(::testing::Message() << "packing=" << packing);
        config_ = MakeHybridConfig(/*total_lcm_pages=*/36, packing, /*full_shards=*/1, /*disable_prefix_cache=*/true,
                                   /*enable_host_and_snapshot=*/false);
        scheduler_ = std::make_unique<Scheduler>(config_);

        // Four concurrent requests start with a 1-page prompt and decode
        // interleaved across three additional pages (4 blocks each <= packing).
        const std::vector<std::string> ids{"r0", "r1", "r2", "r3"};
        for (std::size_t i = 0; i < ids.size(); ++i) {
            Submit(RequestSpec{.request_id = ids[i],
                               .tokens = MakeTokens(kP, static_cast<std::int32_t>(1000 * (i + 1))),
                               .max_new_tokens = 0});
        }
        std::map<std::string, std::vector<std::int32_t>> rows;
        std::int32_t token_seed = 90000;
        for (std::int32_t step = 0; step < 3 * kP; ++step) {
            const ExecutionPlan plan = PlanOnce();
            const ForwardBatch* batch = FindForwardBatch(plan);
            ASSERT_NE(batch, nullptr) << step;
            ASSERT_EQ(batch->request_ids.size(), ids.size()) << step;
            ExecutionEvent results;
            for (const std::string& id : batch->request_ids) {
                if (step + 1 == 3 * kP) {
                    rows[id] = NonZeroRowOf(*batch, "full", id);
                }
                results.With(forward::ExtendResult{.request_id = id, .tokens = {++token_seed}});
            }
            scheduler_->Advance(results);
        }

        // Every request's 4+ KV blocks stay confined to a single dedicated LCM
        // parent, pairwise disjoint across the four concurrent requests.
        std::set<std::int32_t> all_parents;
        for (const std::string& id : ids) {
            const std::set<std::int32_t> parents = ParentsOf(rows.at(id), packing);
            EXPECT_EQ(parents.size(), 1u) << id;
            for (const std::int32_t parent : parents) {
                EXPECT_TRUE(all_parents.insert(parent).second) << "shared parent " << parent << " on " << id;
            }
        }
        const std::int32_t empty_before_finish = scheduler_->EmptyLcmBlocks();

        // Finishing r0 and r1 immediately returns BOTH of their whole KV
        // parents plus their 3 live State parents each (2 * (1 + 3) = 8).
        ExecutionEvent finish;
        finish.With(forward::Finish{.request_id = "r0"});
        finish.With(forward::Finish{.request_id = "r1"});
        scheduler_->Advance(finish);
        const ExecutionPlan after_finish = PlanOnce();
        ASSERT_NE(FindForwardBatch(after_finish), nullptr);
        EXPECT_EQ(scheduler_->RequestTokenSize("r0"), -1);
        EXPECT_EQ(scheduler_->RequestTokenSize("r1"), -1);
        EXPECT_EQ(scheduler_->EmptyLcmBlocks(), empty_before_finish + 8);
    }
}

TEST_F(HybridFullAndStateRequestAwareSuite, TightCapacityReservesEmptyParentsForThreeStateGroupsWithoutStarvation) {
    // 11 usable LCM parents: seed leaves 1 [cached | 11 holes] KV parent + 3
    // pinned State parents (4 used, 7 empty). r1 holds 1 KV parent + 3 live
    // State parents (4 used, leaving 3 empty). r2 then prefills needing 3 KV
    // blocks + 3 live State parents: empty == 3 == reserved_empty_parents, so
    // full must fall back to existing holes instead of stealing empty parents
    // needed by state0/state1/state2.
    config_ = MakeHybridConfig(/*total_lcm_pages=*/11, /*full_packing=*/12, /*full_shards=*/1,
                               /*disable_prefix_cache=*/false, /*enable_host_and_snapshot=*/false);
    scheduler_ = std::make_unique<Scheduler>(config_);

    Submit(RequestSpec{.request_id = "seed", .tokens = MakeTokens(kP, 100), .max_new_tokens = 1});
    const ExecutionPlan seed_plan = PlanOnce();
    const ForwardBatch* seed_batch = FindForwardBatch(seed_plan);
    ASSERT_NE(seed_batch, nullptr);
    const std::int32_t seed_kv_parent = *ParentsOf(NonZeroRowOf(*seed_batch, "full", "seed"), 12).begin();
    {
        ExecutionEvent done;
        done.With(forward::ExtendResult{.request_id = "seed", .tokens = {50001}});
        done.With(forward::Finish{.request_id = "seed"});
        scheduler_->Advance(done);
    }
    PlanOnce();
    ASSERT_EQ(scheduler_->RequestTokenSize("seed"), -1);
    ASSERT_EQ(scheduler_->EmptyLcmBlocks(), 7);

    // Pin seed's 3 State checkpoints so r2 cannot satisfy its State demand by
    // evicting seed; it must rely on the 3 remaining empty parents.
    CacheCoordinator& coordinator = SchedulerTestAccess::Coordinator(*scheduler_);
    const BlockPool& pool = SchedulerTestAccess::Pool(*scheduler_);
    const std::vector<CacheKey> seed_keys =
        scheduler_->ExpandPrefixKeys(scheduler_->PrefixHashesForTokens(MakeTokens(kP + 1, 100)));
    std::vector<CacheBlockRef> held_seed_state;
    for (const CacheKey& key : seed_keys) {
        if (key.group_id > 0) {
            CacheBlockRef ref = coordinator.GroupPrefixIndex(static_cast<std::int32_t>(key.group_id)).Find(pool, key);
            if (ref) {
                held_seed_state.push_back(std::move(ref));
            }
        }
    }
    ASSERT_EQ(held_seed_state.size(), 3u);

    // Admit r1 (takes 1 KV parent + 3 live State parents -> 3 empty parents left).
    Submit(RequestSpec{.request_id = "r1", .tokens = MakeTokens(kP, 2000), .max_new_tokens = 16});
    const ExecutionPlan p1 = PlanOnce();
    ASSERT_EQ(FindForwardBatch(p1)->request_ids, std::vector<std::string>{"r1"});
    const std::int32_t r1_kv_parent = *ParentsOf(NonZeroRowOf(*FindForwardBatch(p1), "full", "r1"), 12).begin();
    ASSERT_EQ(scheduler_->EmptyLcmBlocks(), 3);
    SendForwardDone("r1", {50002});

    // Admit r2 alongside r1: only 3 empty parents remain, exactly matching
    // r2's 3 State groups (1 live slot each). Admission must succeed without
    // stealing any of the 3 reserved empty parents.
    Submit(RequestSpec{.request_id = "r2", .tokens = MakeTokens(3 * kP, 4000), .max_new_tokens = 16});
    const ExecutionPlan p2 = PlanOnce();
    const ForwardBatch* b2 = FindForwardBatch(p2);
    ASSERT_NE(b2, nullptr);
    EXPECT_EQ(std::ranges::count(b2->request_ids, "r2"), 1);
    EXPECT_EQ(scheduler_->EmptyLcmBlocks(), 0);
    const std::set<std::int32_t> r2_parents = ParentsOf(NonZeroRowOf(*b2, "full", "r2"), 12);
    EXPECT_FALSE(r2_parents.empty());
    for (const std::int32_t parent : r2_parents) {
        EXPECT_TRUE(parent == r1_kv_parent || parent == seed_kv_parent);
    }
    EXPECT_TRUE(CacheCoordinatorTestAccess::BoundaryTreeMismatches(coordinator).empty());
}

TEST_F(HybridFullAndStateRequestAwareSuite, MidPageStateCheckpointHitPrivatizeTailClustersWithGrowthAndDecode) {
    constexpr std::int32_t kPacking = 12;
    config_ = MakeHybridConfig(/*total_lcm_pages=*/32, kPacking, /*full_shards=*/1, /*disable_prefix_cache=*/false,
                               /*enable_host_and_snapshot=*/false);
    scheduler_ = std::make_unique<Scheduler>(config_);

    // Seed finishes at 150 tokens (1 full page + 22-token tail), publishing
    // natural State checkpoints and a Device KV tail at token 150.
    const std::vector<std::int32_t> seed_tokens = MakeTokens(150, 1000);
    Submit(RequestSpec{.request_id = "seed", .tokens = seed_tokens, .max_new_tokens = 1});
    const ExecutionPlan seed_plan = PlanOnce();
    const ForwardBatch* seed_batch = FindForwardBatch(seed_plan);
    ASSERT_NE(seed_batch, nullptr);
    const std::int32_t seed_parent = *ParentsOf(RowOf(*seed_batch, "full", "seed"), kPacking).begin();
    {
        ExecutionEvent done;
        done.With(forward::ExtendResult{.request_id = "seed", .tokens = {60001}});
        done.With(forward::Finish{.request_id = "seed"});
        scheduler_->Advance(done);
    }
    PlanOnce();
    ASSERT_EQ(scheduler_->RequestTokenSize("seed"), -1);

    // Case A: prompt hits seed's 150-token tail and crosses page boundaries
    // (+300 tokens -> 450 tokens = 4 pages). Privatized tail (slot 1) and newly
    // acquired pages (slots 2, 3) cluster into one fresh parent != seed_parent.
    std::vector<std::int32_t> cross_tokens = seed_tokens;
    const std::vector<std::int32_t> cross_extra = MakeTokens(300, 10000);
    cross_tokens.insert(cross_tokens.end(), cross_extra.begin(), cross_extra.end());

    // Case B: prompt hits seed's 150-token tail and ends inside the SAME page
    // (+10 tokens -> 160 tokens, so Round 1 calls privatize_slot and Acquire(0)).
    std::vector<std::int32_t> same_page_tokens = seed_tokens;
    const std::vector<std::int32_t> sp_extra = MakeTokens(10, 20000);
    same_page_tokens.insert(same_page_tokens.end(), sp_extra.begin(), sp_extra.end());

    // Case C: third concurrent request hitting the exact same seed prefix with
    // another suffix stays isolated from both Case A and Case B.
    std::vector<std::int32_t> peer_tokens = seed_tokens;
    const std::vector<std::int32_t> peer_extra = MakeTokens(200, 30000);
    peer_tokens.insert(peer_tokens.end(), peer_extra.begin(), peer_extra.end());

    Submit(RequestSpec{.request_id = "cross", .tokens = cross_tokens, .max_new_tokens = 0});
    Submit(RequestSpec{.request_id = "same_page", .tokens = same_page_tokens, .max_new_tokens = 0});
    Submit(RequestSpec{.request_id = "peer", .tokens = peer_tokens, .max_new_tokens = 0});

    const ExecutionPlan p1 = PlanOnce();
    const ForwardBatch* b1 = FindForwardBatch(p1);
    ASSERT_NE(b1, nullptr);
    ASSERT_EQ(b1->request_ids.size(), 3u);

    const std::vector<std::int32_t> cross_row = NonZeroRowOf(*b1, "full", "cross");
    const std::vector<std::int32_t> sp_row = NonZeroRowOf(*b1, "full", "same_page");
    const std::vector<std::int32_t> peer_row = NonZeroRowOf(*b1, "full", "peer");
    ASSERT_GE(cross_row.size(), 4u);
    ASSERT_EQ(sp_row.size(), 2u);
    ASSERT_GE(peer_row.size(), 3u);

    // Slot 0 is seed's shared cached page 0 in seed_parent.
    EXPECT_EQ(ParentOf(cross_row[0], kPacking), seed_parent);
    EXPECT_EQ(ParentOf(sp_row[0], kPacking), seed_parent);
    EXPECT_EQ(ParentOf(peer_row[0], kPacking), seed_parent);

    // Case A: privatized tail (slot 1) and subsequent pages (slots 2, 3) share
    // one dedicated fresh parent != seed_parent.
    const std::int32_t cross_parent = ParentOf(cross_row[1], kPacking);
    EXPECT_NE(cross_parent, seed_parent);
    for (std::size_t slot = 1; slot < cross_row.size(); ++slot) {
        EXPECT_EQ(ParentOf(cross_row[slot], kPacking), cross_parent) << "cross slot " << slot;
    }

    // Case C: peer's privatized tail + new pages share their own distinct parent.
    const std::int32_t peer_parent = ParentOf(peer_row[1], kPacking);
    EXPECT_NE(peer_parent, seed_parent);
    EXPECT_NE(peer_parent, cross_parent);
    for (std::size_t slot = 1; slot < peer_row.size(); ++slot) {
        EXPECT_EQ(ParentOf(peer_row[slot], kPacking), peer_parent) << "peer slot " << slot;
    }

    // Case B Round 1: privatized tail lands in its own fresh parent != seed/cross/peer.
    const std::int32_t sp_parent = ParentOf(sp_row[1], kPacking);
    EXPECT_NE(sp_parent, seed_parent);
    EXPECT_NE(sp_parent, cross_parent);
    EXPECT_NE(sp_parent, peer_parent);

    // Finish cross & peer, then decode same_page past token 256 (into page 2):
    // Round 2+ Acquire derives PreferredParent(table) == sp_parent and keeps
    // page 2 in sp_parent.
    {
        ExecutionEvent results;
        results.With(forward::ExtendResult{.request_id = "cross", .tokens = {60002}});
        results.With(forward::Finish{.request_id = "cross"});
        results.With(forward::ExtendResult{.request_id = "peer", .tokens = {60003}});
        results.With(forward::Finish{.request_id = "peer"});
        results.With(forward::ExtendResult{.request_id = "same_page", .tokens = {60004}});
        scheduler_->Advance(results);
    }
    std::int32_t tok = 60010;
    std::vector<std::int32_t> sp_after_cross;
    for (std::int32_t step = 0; step < 100; ++step) {
        const ExecutionPlan plan = PlanOnce();
        const ForwardBatch* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr);
        sp_after_cross = RowOf(*batch, "full", "same_page");
        SendForwardDone("same_page", {++tok});
        if (sp_after_cross.size() >= 3u) {
            break;
        }
    }
    ASSERT_GE(sp_after_cross.size(), 3u);
    EXPECT_EQ(ParentOf(sp_after_cross[1], kPacking), sp_parent);
    EXPECT_EQ(ParentOf(sp_after_cross[2], kPacking), sp_parent);
    EXPECT_TRUE(
        CacheCoordinatorTestAccess::BoundaryTreeMismatches(SchedulerTestAccess::Coordinator(*scheduler_)).empty());
}

TEST_F(HybridFullAndStateRequestAwareSuite, KvParallelShardedHybridBalancesShardsAndIsolatesRequests) {
    constexpr std::int32_t kPacking = 12;
    for (const std::int32_t shards : {2, 4}) {
        SCOPED_TRACE(::testing::Message() << "shards=" << shards);
        config_ = MakeHybridConfig(/*total_lcm_pages=*/32, kPacking, shards, /*disable_prefix_cache=*/true,
                                   /*enable_host_and_snapshot=*/false);
        scheduler_ = std::make_unique<Scheduler>(config_);

        const std::vector<std::string> ids{"r0", "r1", "r2"};
        for (std::size_t i = 0; i < ids.size(); ++i) {
            Submit(RequestSpec{.request_id = ids[i],
                               .tokens = MakeTokens(3 * kP, static_cast<std::int32_t>(5000 * (i + 1))),
                               .max_new_tokens = 0});
        }
        std::map<std::string, std::vector<std::int32_t>> rows;
        std::int32_t tok = 70000;
        for (std::int32_t step = 0; step < 4 * kP; ++step) {
            const ExecutionPlan plan = PlanOnce();
            const ForwardBatch* batch = FindForwardBatch(plan);
            ASSERT_NE(batch, nullptr);
            ASSERT_EQ(batch->request_ids.size(), ids.size());
            ExecutionEvent results;
            for (const std::string& id : batch->request_ids) {
                if (step + 1 == 4 * kP) {
                    rows[id] = RowOf(*batch, "full", id);
                }
                results.With(forward::ExtendResult{.request_id = id, .tokens = {++tok}});
            }
            scheduler_->Advance(results);
        }

        std::set<std::int32_t> all_parents;
        for (const std::string& id : ids) {
            const std::vector<std::int32_t>& row = rows.at(id);
            ASSERT_GE(row.size(), 7u);
            // All blocks of each request fit inside a single dedicated parent.
            const std::set<std::int32_t> parents = ParentsOf(row, kPacking);
            EXPECT_EQ(parents.size(), 1u) << id;
            EXPECT_TRUE(all_parents.insert(*parents.begin()).second) << id;
            // Shard load across KV-parallel buckets is balanced (diff <= 1).
            std::vector<std::int32_t> counts(static_cast<std::size_t>(shards), 0);
            for (const std::int32_t page : row) {
                ++counts[static_cast<std::size_t>((page - 1) % shards)];
            }
            const auto [min_it, max_it] = std::ranges::minmax_element(counts);
            EXPECT_LE(*max_it - *min_it, 1) << id;
        }
        EXPECT_TRUE(
            CacheCoordinatorTestAccess::BoundaryTreeMismatches(SchedulerTestAccess::Coordinator(*scheduler_)).empty());
    }
}

TEST_F(HybridFullAndStateRequestAwareSuite, HybridRetractionRestorePacksDedicatedParentAndContinuesAffinity) {
    constexpr std::int32_t kPacking = 6;
    for (const bool with_l2 : {false, true}) {
        SCOPED_TRACE(with_l2 ? "with_l2" : "snapshot_only");
        // With L2 disabled, every KV block of victim retracts to the snapshot
        // pool and restores fresh into one dedicated parent. With L2 enabled,
        // completed prefix pages stay claimed in victim's original parent while
        // the writable tail restores into a fresh dedicated parent != bg_parent
        // and subsequent decode growth stays in that restored tail parent.
        config_ = MakeHybridConfig(/*total_lcm_pages=*/32, kPacking, /*full_shards=*/1,
                                   /*disable_prefix_cache=*/!with_l2, /*enable_host_and_snapshot=*/true);
        if (!with_l2) {
            config_.disable_l2_cache = true;
            config_.host_allocator.total_pages = 0;
            config_ = WithHostPackingFromDevice(config_);
        }
        // debug_force_retraction_interval > 0 arms the oldest Decoding request:
        // Plan 1: victim prefill; Plan 2: bg prefill; Plan 3: decode (both
        // enter Decoding); Plan 4: retract oldest Decoding (victim) while bg
        // stays live holding its partial KV parent.
        config_.debug_force_retraction_interval = 4;
        config_.debug_force_retraction_max_per_request = 1;
        scheduler_ = std::make_unique<Scheduler>(config_);

        // Submit victim first with 2 full pages + 123 tokens (379 tokens -> 3
        // KV blocks + optional copy-in <= packing 6): sits close enough to the
        // 384-token boundary to cross into page 3 right after restore while bg
        // still holds bg_parent.
        Submit(RequestSpec{.request_id = "victim", .tokens = MakeTokens(2 * kP + 123, 5000), .max_new_tokens = 0});
        std::int32_t tok = 80001;
        const ExecutionPlan prefill_plan = PlanOnce();  // plan 1: victim prefill
        AckWriteBacks(prefill_plan);
        const std::vector<std::int32_t> initial_victim_row =
            NonZeroRowOf(*FindForwardBatch(prefill_plan), "full", "victim");
        const std::set<std::int32_t> initial_victim_parents = ParentsOf(initial_victim_row, kPacking);
        ASSERT_EQ(initial_victim_parents.size(), 1u) << "non-page-aligned prompt + copy-in packs into one parent";
        const std::int32_t initial_victim_parent = *initial_victim_parents.begin();
        LandBatch(prefill_plan, tok);

        // Submit bg second so it holds a partial KV parent (3 blocks in a
        // packing-6 parent -> 3 free holes) separate from victim.
        Submit(RequestSpec{.request_id = "bg", .tokens = MakeTokens(2 * kP, 100), .max_new_tokens = 0});
        const ExecutionPlan bg_plan = PlanOnce();  // plan 2: bg prefill
        AckWriteBacks(bg_plan);
        const std::int32_t bg_parent =
            *ParentsOf(NonZeroRowOf(*FindForwardBatch(bg_plan), "full", "bg"), kPacking).begin();
        EXPECT_NE(bg_parent, initial_victim_parent);
        LandBatch(bg_plan, tok);

        const ExecutionPlan decode_plan = PlanOnce();  // plan 3: decode (victim enters Decoding)
        AckWriteBacks(decode_plan);
        LandBatch(decode_plan, tok);

        const ExecutionPlan retract_plan = PlanOnce();  // plan 4: retract oldest Decoding (victim)
        ASSERT_EQ(scheduler_->RetractedSize(), 1u);
        const SnapshotStoreBatch* store = FindSnapshotStore(retract_plan);
        ASSERT_NE(store, nullptr);
        ASSERT_EQ(store->request_ids, std::vector<std::string>{"victim"});
        AckImageStores(retract_plan);
        LandBatch(retract_plan, tok);

        const ExecutionPlan readmit_plan = PlanOnce();  // plan 5: restore victim
        const SnapshotRestoreBatch* restore = FindRestore(readmit_plan);
        ASSERT_NE(restore, nullptr);
        ASSERT_EQ(restore->request_ids, std::vector<std::string>{"victim"});
        AckRestores(readmit_plan);
        AckWriteBacks(readmit_plan);
        LandBatch(readmit_plan, tok);

        const ExecutionPlan resumed_plan = PlanOnce();  // plan 6: victim resumes
        const ForwardBatch* resumed_batch = FindForwardBatch(resumed_plan);
        ASSERT_NE(resumed_batch, nullptr);
        ASSERT_NE(std::ranges::find(resumed_batch->request_ids, "victim"), resumed_batch->request_ids.end());
        const std::vector<std::int32_t> restored_row = NonZeroRowOf(*resumed_batch, "full", "victim");
        ASSERT_EQ(restored_row.size(), 3u);
        const std::set<std::int32_t> victim_parents = ParentsOf(restored_row, kPacking);
        EXPECT_FALSE(victim_parents.contains(bg_parent)) << "restore does not scatter into bg's partial parent";
        const std::int32_t restored_tail_parent = ParentOf(restored_row.back(), kPacking);
        if (!with_l2) {
            EXPECT_EQ(victim_parents, (std::set<std::int32_t>{restored_tail_parent}))
                << "snapshot-only restore packs entire KV history into one dedicated parent";
        } else {
            EXPECT_EQ(ParentOf(restored_row[0], kPacking), initial_victim_parent);
            EXPECT_EQ(ParentOf(restored_row[1], kPacking), initial_victim_parent);
            EXPECT_NE(restored_tail_parent, initial_victim_parent);
            EXPECT_NE(restored_tail_parent, bg_parent);
        }
        AckWriteBacks(resumed_plan);
        LandBatch(resumed_plan, tok);

        // Continuing to decode victim past token 384 (page 3) stays in the
        // restored tail parent (PreferredParent derived from live restored tail).
        std::vector<std::int32_t> grown_row;
        for (std::int32_t step = 0; step < 8; ++step) {
            const ExecutionPlan plan = PlanOnce();
            AckImageStores(plan);
            if (FindRestore(plan) != nullptr) {
                AckRestores(plan);
            }
            const ForwardBatch* batch = FindForwardBatch(plan);
            if (batch != nullptr && std::ranges::find(batch->request_ids, "victim") != batch->request_ids.end()) {
                grown_row = NonZeroRowOf(*batch, "full", "victim");
            }
            LandBatch(plan, tok);
            if (grown_row.size() > restored_row.size()) {
                break;
            }
        }
        ASSERT_GT(grown_row.size(), restored_row.size());
        EXPECT_EQ(ParentOf(grown_row.back(), kPacking), restored_tail_parent);
        EXPECT_EQ(ParentsOf(grown_row, kPacking), victim_parents);
        EXPECT_TRUE(
            CacheCoordinatorTestAccess::BoundaryTreeMismatches(SchedulerTestAccess::Coordinator(*scheduler_)).empty());
    }
}

TEST_F(HybridFullAndStateRequestAwareSuite, PackedStateGroupStaysCompactHoleFirstWhileFullIsolates) {
    // Regression guard: even when a State group itself has packing > 1,
    // State allocations remain compact hole-first while full-attention stays
    // request-aware.
    constexpr std::int32_t kFullPacking = 6;
    constexpr std::int32_t kStatePacking = 4;
    config_ = MakeHybridConfig(/*total_lcm_pages=*/16, kFullPacking, /*full_shards=*/1, /*disable_prefix_cache=*/true,
                               /*enable_host_and_snapshot=*/false, kStatePacking);
    scheduler_ = std::make_unique<Scheduler>(config_);

    Submit(RequestSpec{.request_id = "r0", .tokens = MakeTokens(kP, 100), .max_new_tokens = 16});
    Submit(RequestSpec{.request_id = "r1", .tokens = MakeTokens(kP, 2000), .max_new_tokens = 16});
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(plan);
    ASSERT_NE(batch, nullptr);
    ASSERT_EQ(batch->request_ids, (std::vector<std::string>{"r0", "r1"}));

    // Full-attention isolates r0 and r1 into distinct parents.
    const std::int32_t full_p0 = *ParentsOf(RowOf(*batch, "full", "r0"), kFullPacking).begin();
    const std::int32_t full_p1 = *ParentsOf(RowOf(*batch, "full", "r1"), kFullPacking).begin();
    EXPECT_NE(full_p0, full_p1);

    // State groups pack r0 and r1's live state blocks into the same parent.
    for (const std::string& group : {"state0", "state1", "state2"}) {
        const std::vector<std::int32_t> s0 = RowOf(*batch, group, "r0");
        const std::vector<std::int32_t> s1 = RowOf(*batch, group, "r1");
        EXPECT_EQ(ParentOf(s0.at(1), kStatePacking), ParentOf(s1.at(1), kStatePacking)) << group;
    }
}

TEST_F(HybridFullAndStateRequestAwareSuite, PageAlignedClaimedRestoreOpensFreshParentForPrivateReserve) {
    // Regression guard: when a request retracts right on a page boundary and
    // restore claims its completed pages from the Device prefix index, the
    // newly acquired decode reserve block must open a fresh parent instead of
    // appending beside the claimed prefix parent.
    constexpr std::int32_t kPacking = 6;
    config_ = MakeHybridConfig(/*total_lcm_pages=*/32, kPacking, /*full_shards=*/1, /*disable_prefix_cache=*/false,
                               /*enable_host_and_snapshot=*/true);
    config_.debug_force_retraction_interval = 4;
    config_.debug_force_retraction_max_per_request = 1;
    scheduler_ = std::make_unique<Scheduler>(config_);

    // 255-token prompt + 1 decode step -> NumComputedTokens() == 256 (2 * kP)
    // when Plan 4 retracts victim, so both imaged KV slots are claimable from
    // the Device prefix index on restore and Acquire appends slot 2 for decode.
    Submit(RequestSpec{.request_id = "victim", .tokens = MakeTokens(2 * kP - 1, 9000), .max_new_tokens = 0});
    std::int32_t tok = 90001;
    const ExecutionPlan p1 = PlanOnce();  // victim prefill (255 computed -> 256 tokens)
    AckWriteBacks(p1);
    const std::int32_t prefix_parent =
        *ParentsOf(NonZeroRowOf(*FindForwardBatch(p1), "full", "victim"), kPacking).begin();
    LandBatch(p1, tok);

    Submit(RequestSpec{.request_id = "bg", .tokens = MakeTokens(2 * kP, 100), .max_new_tokens = 0});
    const ExecutionPlan p2 = PlanOnce();  // bg prefill
    AckWriteBacks(p2);
    const std::int32_t bg_parent = *ParentsOf(NonZeroRowOf(*FindForwardBatch(p2), "full", "bg"), kPacking).begin();
    LandBatch(p2, tok);

    const ExecutionPlan p3 = PlanOnce();  // decode: victim computes token 256 (exact page boundary)
    AckWriteBacks(p3);
    LandBatch(p3, tok);

    const ExecutionPlan p4 = PlanOnce();  // retract victim at 256 computed tokens
    const SnapshotStoreBatch* store = FindSnapshotStore(p4);
    ASSERT_NE(store, nullptr);
    ASSERT_EQ(store->request_ids, std::vector<std::string>{"victim"});
    AckImageStores(p4);
    LandBatch(p4, tok);

    const ExecutionPlan p5 = PlanOnce();  // restore victim (claims slots 0..1, acquires reserve slot 2)
    const SnapshotRestoreBatch* restore = FindRestore(p5);
    ASSERT_NE(restore, nullptr);
    ASSERT_EQ(restore->request_ids, std::vector<std::string>{"victim"});
    AckRestores(p5);
    AckWriteBacks(p5);
    LandBatch(p5, tok);

    const ExecutionPlan p6 = PlanOnce();  // victim resumes
    const ForwardBatch* resumed = FindForwardBatch(p6);
    ASSERT_NE(resumed, nullptr);
    const std::vector<std::int32_t> row = NonZeroRowOf(*resumed, "full", "victim");
    ASSERT_EQ(row.size(), 3u);
    EXPECT_EQ(ParentOf(row[0], kPacking), prefix_parent);
    EXPECT_EQ(ParentOf(row[1], kPacking), prefix_parent);
    EXPECT_NE(ParentOf(row[2], kPacking), prefix_parent)
        << "private decode reserve must not append into the claimed Device prefix parent";
    EXPECT_NE(ParentOf(row[2], kPacking), bg_parent);
}

TEST_F(HybridFullAndStateRequestAwareSuite, GroupUsesParentAffinityPredicateCoversBoundariesAndOverflow) {
    // Direct boundary check for CacheStore::GroupUsesParentAffinity across
    // virtual packing, State, sliding window (including W=1, sink blocks,
    // replayable, and near-INT32_MAX overflow bound), and KV-parallel shards.
    constexpr std::int32_t kGranularity = 64;
    constexpr std::int32_t kMaxInt32Window = std::numeric_limits<std::int32_t>::max();
    const std::vector<CacheGroupSpec> specs{
        // 0: full, packing == 1 -> false
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kP},
        // 1: full, packing == 2 -> true
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = kP},
        // 2: full, packing == 64 (ceiling inclusive) -> true
        CacheGroupSpec{.attn_kind = AttnKind::kFull,
                       .cache_blocks_per_lcm_block = CacheStore::kMaxRequestAwarePacking,
                       .block_granularity = kP},
        // 3: full, packing == 65 (above ceiling) -> false
        CacheGroupSpec{.attn_kind = AttnKind::kFull,
                       .cache_blocks_per_lcm_block = CacheStore::kMaxRequestAwarePacking + 1,
                       .block_granularity = kP},
        // 4: State, packing == 4 -> false
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 4, .block_granularity = 0},
        // 5: sliding, W=1, G=128 -> steady-state 1 < packing 2 -> false
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = 1,
                       .cache_blocks_per_lcm_block = 2,
                       .block_granularity = kP},
        // 6: sliding, G=64, W=256 -> steady-state 5 == packing 5 -> true
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = 256,
                       .cache_blocks_per_lcm_block = 5,
                       .block_granularity = kGranularity},
        // 7: sliding, G=64, W=256 -> steady-state 5 < packing 6 -> false
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = 256,
                       .cache_blocks_per_lcm_block = 6,
                       .block_granularity = kGranularity},
        // 8: sliding with sink=64 -> steady-state 5 + 1 = 6 == packing 6 -> true
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = 256,
                       .sink_tokens = 64,
                       .cache_blocks_per_lcm_block = 6,
                       .block_granularity = kGranularity},
        // 9: sliding with sink=64 -> steady-state 6 < packing 7 -> false
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = 256,
                       .sink_tokens = 64,
                       .cache_blocks_per_lcm_block = 7,
                       .block_granularity = kGranularity},
        // 10: replayable sliding, G=64, W=256 -> steady-state 5 == packing 5 -> true
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = 256,
                       .replayable = true,
                       .cache_blocks_per_lcm_block = 5,
                       .block_granularity = kGranularity},
        // 11: replayable sliding, G=64, W=256 -> steady-state 5 < packing 6 -> false
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = 256,
                       .replayable = true,
                       .cache_blocks_per_lcm_block = 6,
                       .block_granularity = kGranularity},
        // 12: sharded full, physical 8 * 8 shards = virtual 64 <= 64 -> true
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 64, .block_granularity = kP, .shard_count = 8},
        // 13: sharded full, physical 16 * 8 shards = virtual 128 > 64 -> false
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 128, .block_granularity = kP, .shard_count = 8},
        // 14: sliding at INT32_MAX (naive int32 (W - 1 + G - 1) / G overflows) -> no overflow, >= packing 64 -> true
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = kMaxInt32Window,
                       .cache_blocks_per_lcm_block = CacheStore::kMaxRequestAwarePacking,
                       .block_granularity = kGranularity},
    };
    std::vector<std::int32_t> packings;
    packings.reserve(specs.size());
    for (const CacheGroupSpec& spec : specs) {
        packings.push_back(spec.cache_blocks_per_lcm_block);
    }
    BlockPool pool(/*num_lcm_blocks=*/4, packings);
    CacheCoordinator coordinator =
        MakeCoordinator(specs, /*prefix_granularity=*/kP, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr,
                        /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    EXPECT_EQ(coordinator.PlacementPolicy(), BlockPlacementPolicy::kHoleFirst);
    for (std::size_t i = 0; i < specs.size(); ++i) {
        EXPECT_FALSE(coordinator.Store().GroupUsesParentAffinity(i)) << "default hole-first group index " << i;
    }
    coordinator.ConfigureBlockPlacement(BlockPlacementPolicy::kRequestAware);
    EXPECT_EQ(coordinator.PlacementPolicy(), BlockPlacementPolicy::kRequestAware);
    const std::array<bool, 15> expected{
        false, true, true, false, false, false, true, false, true, false, true, false, true, false, true,
    };
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(coordinator.Store().GroupUsesParentAffinity(i), expected[i]) << "group index " << i;
    }
}

TEST_F(HybridFullAndStateRequestAwareSuite, HighPackingGroupStaysCompactHoleFirstWhileNormalFullIsolates) {
    // Regression guard for CacheStore::kMaxRequestAwarePacking: full-history
    // groups up to virtual packing 64 isolate concurrent requests into
    // dedicated parents, while wider-packing groups (65, 1350, and sharded
    // virtual packing 128) stay compact hole-first.
    struct Case {
        std::int32_t wide_packing;
        std::int32_t wide_shards;
    };
    for (const Case& tc : {Case{CacheStore::kMaxRequestAwarePacking + 1, 1}, Case{1350, 1}, Case{128, 8}}) {
        SCOPED_TRACE(::testing::Message() << "wide_packing=" << tc.wide_packing << " shards=" << tc.wide_shards);
        constexpr std::int32_t kTotalLcmPages = 48;
        constexpr std::int32_t kFullPacking = 12;
        constexpr std::int32_t kBoundaryPacking = CacheStore::kMaxRequestAwarePacking;
        SchedulerConfig cfg = MakeHybridConfig(kTotalLcmPages, kFullPacking, /*full_shards=*/1,
                                               /*disable_prefix_cache=*/true, /*enable_host_and_snapshot=*/false);
        cfg.cache_groups.push_back(CacheGroupConfig{
            .group_id = "boundary_full",
            .block_granularity = kP,
            .total_pages = (kTotalLcmPages + 1) * kBoundaryPacking,
            .cache_blocks_per_lcm_block = kBoundaryPacking,
            .attn_kind = AttnKind::kFull,
        });
        cfg.cache_groups.push_back(CacheGroupConfig{
            .group_id = "wide_index",
            .block_granularity = kP,
            .total_pages = (kTotalLcmPages + 1) * tc.wide_packing,
            .cache_blocks_per_lcm_block = tc.wide_packing,
            .attn_kind = AttnKind::kFull,
            .shard_count = tc.wide_shards,
        });
        cfg = WithHostPackingFromDevice(cfg);
        Scheduler local_scheduler(cfg);

        const std::vector<std::string> ids{"r0", "r1", "r2"};
        for (std::size_t i = 0; i < ids.size(); ++i) {
            local_scheduler.SubmitRequests(
                {RequestSpec{.request_id = ids[i],
                             .tokens = MakeTokens(kP, static_cast<std::int32_t>(1000 * (i + 1))),
                             .max_new_tokens = 16}});
        }
        const ExecutionPlan plan = local_scheduler.NextExecutionPlan(
            Scheduler::PlanOptions{.allow_prefill = true, .apply_prefill_watermark = false});
        const ForwardBatch* batch = FindForwardBatch(plan);
        ASSERT_NE(batch, nullptr);
        ASSERT_EQ(batch->request_ids, ids);

        std::set<std::int32_t> full_parents;
        std::set<std::int32_t> boundary_parents;
        std::set<std::int32_t> wide_parents;
        for (const std::string& id : ids) {
            const std::set<std::int32_t> fp = ParentsOf(NonZeroRowOf(*batch, "full", id), kFullPacking);
            const std::set<std::int32_t> bp = ParentsOf(NonZeroRowOf(*batch, "boundary_full", id), kBoundaryPacking);
            const std::set<std::int32_t> wp = ParentsOf(NonZeroRowOf(*batch, "wide_index", id), tc.wide_packing);
            ASSERT_FALSE(fp.empty()) << id;
            ASSERT_FALSE(bp.empty()) << id;
            ASSERT_FALSE(wp.empty()) << id;
            full_parents.insert(fp.begin(), fp.end());
            boundary_parents.insert(bp.begin(), bp.end());
            wide_parents.insert(wp.begin(), wp.end());
        }
        EXPECT_EQ(full_parents.size(), 3u);
        EXPECT_EQ(boundary_parents.size(), 3u) << "virtual packing == kMaxRequestAwarePacking stays request-aware";
        EXPECT_EQ(wide_parents.size(), 1u) << "virtual packing > kMaxRequestAwarePacking stays compact hole-first";
    }
}

TEST_F(HybridFullAndStateRequestAwareSuite, SmallWindowSlidingGroupStaysCompactHoleFirstWhileFullSizedWindowIsolates) {
    // Regression guard: with a 128-token prompt (+1 decode reserve = 3 blocks
    // at G=64), 3 concurrent requests hold 9 blocks total: hole-first packs
    // them into ceil(9/5)=2 or ceil(9/6)=2 parents, while request-aware
    // affinity isolates them into 3 pairwise-disjoint parents.
    constexpr std::int32_t kTotalLcmPages = 64;
    constexpr std::int32_t kFullPacking = 12;
    constexpr std::int32_t kSmallTailPacking = 16;
    constexpr std::int32_t kDraftSwaPacking = 16;
    constexpr std::int32_t kExactWindowPacking = 5;  // G=64, W=256 -> ceil(255/64) + 1 = 5
    constexpr std::int32_t kJustBelowPacking = 6;    // G=64, W=256, no sink -> 5 < 6
    constexpr std::int32_t kSinkBoostPacking = 6;    // G=64, W=256, sink=64 -> 5 + 1 = 6
    config_ = MakeHybridConfig(kTotalLcmPages, kFullPacking, /*full_shards=*/1, /*disable_prefix_cache=*/true,
                               /*enable_host_and_snapshot=*/false);
    // Keep one state group so 3 concurrent requests across all test groups fit easily.
    config_.cache_groups.resize(2);
    // Small tail window (G=128, W=8 -> steady-state 2 < 16): hole-first.
    config_.cache_groups.push_back(CacheGroupConfig{
        .group_id = "small_tail_swa",
        .block_granularity = kP,
        .total_pages = (kTotalLcmPages + 1) * kSmallTailPacking,
        .cache_blocks_per_lcm_block = kSmallTailPacking,
        .attn_kind = AttnKind::kSlidingWindow,
        .sliding_window_tokens = 8,
    });
    // Draft SWA window (G=128, W=1025 -> steady-state 9 < 16): hole-first.
    config_.cache_groups.push_back(CacheGroupConfig{
        .group_id = "draft_swa",
        .block_granularity = kP,
        .total_pages = (kTotalLcmPages + 1) * kDraftSwaPacking,
        .cache_blocks_per_lcm_block = kDraftSwaPacking,
        .attn_kind = AttnKind::kSlidingWindow,
        .sliding_window_tokens = 1025,
    });
    // Window matching packing exactly (G=64, W=256 -> steady-state 5 == 5): request-aware.
    config_.cache_groups.push_back(CacheGroupConfig{
        .group_id = "exact_window_swa",
        .block_granularity = 64,
        .total_pages = (kTotalLcmPages + 1) * kExactWindowPacking,
        .cache_blocks_per_lcm_block = kExactWindowPacking,
        .attn_kind = AttnKind::kSlidingWindow,
        .sliding_window_tokens = 256,
    });
    // Same window with packing 6 and no sink (5 < 6): hole-first (2 parents for 9 blocks).
    config_.cache_groups.push_back(CacheGroupConfig{
        .group_id = "just_below_swa",
        .block_granularity = 64,
        .total_pages = (kTotalLcmPages + 1) * kJustBelowPacking,
        .cache_blocks_per_lcm_block = kJustBelowPacking,
        .attn_kind = AttnKind::kSlidingWindow,
        .sliding_window_tokens = 256,
    });
    // Sink blocks push steady-state from 5 to 6 == packing 6: request-aware.
    config_.cache_groups.push_back(CacheGroupConfig{
        .group_id = "sink_boost_swa",
        .block_granularity = 64,
        .total_pages = (kTotalLcmPages + 1) * kSinkBoostPacking,
        .cache_blocks_per_lcm_block = kSinkBoostPacking,
        .attn_kind = AttnKind::kSlidingWindow,
        .sliding_window_tokens = 256,
        .sink_tokens = 64,
    });
    config_ = WithHostPackingFromDevice(config_);
    scheduler_ = std::make_unique<Scheduler>(config_);

    const std::vector<std::string> ids{"r0", "r1", "r2"};
    for (std::size_t i = 0; i < ids.size(); ++i) {
        Submit(RequestSpec{.request_id = ids[i],
                           .tokens = MakeTokens(kP, static_cast<std::int32_t>(3000 * (i + 1))),
                           .max_new_tokens = 16});
    }
    const ExecutionPlan plan = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(plan);
    ASSERT_NE(batch, nullptr);
    ASSERT_EQ(batch->request_ids, ids);

    const auto expect_pairwise_disjoint_single_parent = [&](const std::string& group, std::int32_t packing) {
        std::set<std::int32_t> union_parents;
        for (const std::string& id : ids) {
            const std::set<std::int32_t> p = ParentsOf(NonZeroRowOf(*batch, group, id), packing);
            ASSERT_EQ(p.size(), 1u) << group << " " << id;
            EXPECT_TRUE(union_parents.insert(*p.begin()).second) << group << " shared parent on " << id;
        }
        EXPECT_EQ(union_parents.size(), 3u) << group;
    };
    const auto collect_parents = [&](const std::string& group, std::int32_t packing) {
        std::set<std::int32_t> parents;
        for (const std::string& id : ids) {
            const std::set<std::int32_t> p = ParentsOf(NonZeroRowOf(*batch, group, id), packing);
            EXPECT_FALSE(p.empty()) << group << " " << id;
            parents.insert(p.begin(), p.end());
        }
        return parents;
    };
    expect_pairwise_disjoint_single_parent("full", kFullPacking);
    expect_pairwise_disjoint_single_parent("exact_window_swa", kExactWindowPacking);
    expect_pairwise_disjoint_single_parent("sink_boost_swa", kSinkBoostPacking);
    EXPECT_EQ(collect_parents("small_tail_swa", kSmallTailPacking).size(), 1u);
    EXPECT_EQ(collect_parents("draft_swa", kDraftSwaPacking).size(), 1u);
    EXPECT_EQ(collect_parents("just_below_swa", kJustBelowPacking).size(), 2u);
}

TEST_F(HybridFullAndStateRequestAwareSuite, HighPackingAndSmallWindowPrefixHitAndHostExtensionStayHoleFirst) {
    // Regression guard with prefix caching + Host L2 enabled: non-affinity
    // groups (wide packing and small-window SWA) pass nullopt affinity through
    // tail privatization, copy-in reservation, Host extension, and dense growth,
    // packing concurrent hitters into one shared parent while normal full
    // isolates each hitter into its own parent.
    constexpr std::int32_t kTotalLcmPages = 48;
    constexpr std::int32_t kFullPacking = 12;
    constexpr std::int32_t kWidePacking = 128;
    constexpr std::int32_t kSmallSwaPacking = 16;
    config_ = MakeHybridConfig(kTotalLcmPages, kFullPacking, /*full_shards=*/1, /*disable_prefix_cache=*/false,
                               /*enable_host_and_snapshot=*/true);
    config_.cache_groups.resize(2);
    config_.cache_groups.push_back(CacheGroupConfig{
        .group_id = "wide_index",
        .block_granularity = kP,
        .total_pages = (kTotalLcmPages + 1) * kWidePacking,
        .cache_blocks_per_lcm_block = kWidePacking,
        .attn_kind = AttnKind::kFull,
    });
    config_.cache_groups.push_back(CacheGroupConfig{
        .group_id = "small_swa",
        .block_granularity = kP,
        .total_pages = (kTotalLcmPages + 1) * kSmallSwaPacking,
        .cache_blocks_per_lcm_block = kSmallSwaPacking,
        .attn_kind = AttnKind::kSlidingWindow,
        .sliding_window_tokens = 8,
    });
    config_ = WithHostPackingFromDevice(config_);
    scheduler_ = std::make_unique<Scheduler>(config_);

    // Seed finishes at 150 tokens (mid-page tail), publishing to Device + Host L2.
    const std::vector<std::int32_t> seed_tokens = MakeTokens(150, 7000);
    Submit(RequestSpec{.request_id = "seed", .tokens = seed_tokens, .max_new_tokens = 1});
    const ExecutionPlan seed_plan = PlanOnce();
    AckWriteBacks(seed_plan);
    const ForwardBatch* seed_batch = FindForwardBatch(seed_plan);
    ASSERT_NE(seed_batch, nullptr);
    const std::set<std::int32_t> seed_full_parents = ParentsOf(NonZeroRowOf(*seed_batch, "full", "seed"), kFullPacking);
    const std::set<std::int32_t> seed_wide_parents =
        ParentsOf(NonZeroRowOf(*seed_batch, "wide_index", "seed"), kWidePacking);
    const std::set<std::int32_t> seed_swa_parents =
        ParentsOf(NonZeroRowOf(*seed_batch, "small_swa", "seed"), kSmallSwaPacking);
    ASSERT_EQ(seed_full_parents.size(), 1u);
    ASSERT_EQ(seed_wide_parents.size(), 1u);
    ASSERT_EQ(seed_swa_parents.size(), 1u);
    const std::int32_t seed_full_parent = *seed_full_parents.begin();
    const std::int32_t seed_wide_parent = *seed_wide_parents.begin();
    const std::int32_t seed_swa_parent = *seed_swa_parents.begin();
    {
        ExecutionEvent done;
        done.With(forward::ExtendResult{.request_id = "seed", .tokens = {81001}});
        done.With(forward::Finish{.request_id = "seed"});
        scheduler_->Advance(done);
    }
    const ExecutionPlan finish_plan = PlanOnce();
    AckWriteBacks(finish_plan);
    ASSERT_EQ(scheduler_->RequestTokenSize("seed"), -1);

    // Part A: two concurrent mid-page hitters exercising privatize_slot (copy-in
    // and dense growth with unset preferred parent are guarded by Part B and
    // the no-hit tests).
    std::vector<std::int32_t> h0_tokens = seed_tokens;
    const std::vector<std::int32_t> h0_extra = MakeTokens(200, 11000);
    h0_tokens.insert(h0_tokens.end(), h0_extra.begin(), h0_extra.end());
    std::vector<std::int32_t> h1_tokens = seed_tokens;
    const std::vector<std::int32_t> h1_extra = MakeTokens(200, 22000);
    h1_tokens.insert(h1_tokens.end(), h1_extra.begin(), h1_extra.end());

    Submit(RequestSpec{.request_id = "h0", .tokens = h0_tokens, .max_new_tokens = 4});
    Submit(RequestSpec{.request_id = "h1", .tokens = h1_tokens, .max_new_tokens = 4});
    const ExecutionPlan hit_plan = PlanOnce();
    const ForwardBatch* hit_batch = FindForwardBatch(hit_plan);
    ASSERT_NE(hit_batch, nullptr);
    ASSERT_EQ(hit_batch->request_ids, (std::vector<std::string>{"h0", "h1"}));

    const std::vector<std::int32_t> h0_full = NonZeroRowOf(*hit_batch, "full", "h0");
    const std::vector<std::int32_t> h1_full = NonZeroRowOf(*hit_batch, "full", "h1");
    ASSERT_GE(h0_full.size(), 3u);
    ASSERT_GE(h1_full.size(), 3u);
    EXPECT_NE(ParentOf(h0_full[1], kFullPacking), seed_full_parent);
    EXPECT_NE(ParentOf(h1_full[1], kFullPacking), seed_full_parent);
    EXPECT_NE(ParentOf(h0_full[1], kFullPacking), ParentOf(h1_full[1], kFullPacking));

    // Wide full-history and small-window SWA pack privatized tails, copy-ins,
    // and growth back into seed's single partial parent (hole-first).
    EXPECT_EQ(ParentsOf(NonZeroRowOf(*hit_batch, "wide_index", "h0"), kWidePacking),
              (std::set<std::int32_t>{seed_wide_parent}));
    EXPECT_EQ(ParentsOf(NonZeroRowOf(*hit_batch, "wide_index", "h1"), kWidePacking),
              (std::set<std::int32_t>{seed_wide_parent}));
    EXPECT_EQ(ParentsOf(NonZeroRowOf(*hit_batch, "small_swa", "h0"), kSmallSwaPacking),
              (std::set<std::int32_t>{seed_swa_parent}));
    EXPECT_EQ(ParentsOf(NonZeroRowOf(*hit_batch, "small_swa", "h1"), kSmallSwaPacking),
              (std::set<std::int32_t>{seed_swa_parent}));

    // Finish h0/h1, flush Device L1 so seed survives only in Host L2, then
    // verify Host L2 extension (AppendHostExtension) packs wide_index and
    // small_swa hole-first into one shared parent across two concurrent loaders.
    {
        ExecutionEvent done;
        done.With(forward::ExtendResult{.request_id = "h0", .tokens = {81002}});
        done.With(forward::Finish{.request_id = "h0"});
        done.With(forward::ExtendResult{.request_id = "h1", .tokens = {81003}});
        done.With(forward::Finish{.request_id = "h1"});
        scheduler_->Advance(done);
    }
    AckWriteBacks(PlanOnce());
    ASSERT_TRUE(SchedulerTestAccess::Coordinator(*scheduler_).ClearDeviceCache());

    std::vector<std::int32_t> l0_tokens = seed_tokens;
    const std::vector<std::int32_t> l0_extra = MakeTokens(150, 33000);
    l0_tokens.insert(l0_tokens.end(), l0_extra.begin(), l0_extra.end());
    std::vector<std::int32_t> l1_tokens = seed_tokens;
    const std::vector<std::int32_t> l1_extra = MakeTokens(150, 44000);
    l1_tokens.insert(l1_tokens.end(), l1_extra.begin(), l1_extra.end());
    Submit(RequestSpec{.request_id = "l0", .tokens = l0_tokens, .max_new_tokens = 2});
    Submit(RequestSpec{.request_id = "l1", .tokens = l1_tokens, .max_new_tokens = 2});
    const ExecutionPlan load_plan = PlanOnce();
    std::map<std::string, std::set<std::int32_t>> load_full_parents;
    std::set<std::int32_t> load_dst_wide_parents;
    std::set<std::int32_t> load_dst_swa_parents;
    std::int32_t load_rows = 0;
    for (const CacheOperation& operation : ExtractCacheOpsOfKind<LoadBackBatch>(load_plan)) {
        const auto& load = std::get<LoadBackBatch>(operation);
        for (std::size_t i = 0; i < load.op_ids.size(); ++i) {
            const std::string& req_id = load.request_ids[i];
            for (std::size_t r = 0; r < load.dst_pages[i].size(); ++r) {
                const std::uint32_t gid = load.group_ids[i][r];
                const std::int32_t dst = load.dst_pages[i][r];
                if (gid == 0) {
                    load_full_parents[req_id].insert(ParentOf(dst, kFullPacking));
                } else if (gid == 2) {
                    load_dst_wide_parents.insert(ParentOf(dst, kWidePacking));
                } else if (gid == 3) {
                    load_dst_swa_parents.insert(ParentOf(dst, kSmallSwaPacking));
                }
            }
            load_rows += static_cast<std::int32_t>(load.src_pages[i].size());
            SendLoadBackDone(load.op_ids[i]);
        }
    }
    ASSERT_GT(load_rows, 0) << "l0/l1 must load seed from Host L2 via AppendHostExtension";
    ASSERT_EQ(load_full_parents["l0"].size(), 1u);
    ASSERT_EQ(load_full_parents["l1"].size(), 1u);
    EXPECT_NE(*load_full_parents["l0"].begin(), *load_full_parents["l1"].begin());
    EXPECT_EQ(load_dst_wide_parents.size(), 1u);
    EXPECT_EQ(load_dst_swa_parents.size(), 1u);

    const ExecutionPlan run_plan = PlanOnce();
    const ForwardBatch* load_batch = FindForwardBatch(run_plan);
    ASSERT_NE(load_batch, nullptr);
    ASSERT_EQ(load_batch->request_ids, (std::vector<std::string>{"l0", "l1"}));

    // After Host-load publish dedup on the shared full page, each request's
    // private suffix growth still sits in its own dedicated parent (disjoint
    // from the other request and from both Host-load parents), while wide_index
    // and small_swa keep all loaded + grown blocks in one shared parent.
    const std::vector<std::int32_t> l0_full = NonZeroRowOf(*load_batch, "full", "l0");
    const std::vector<std::int32_t> l1_full = NonZeroRowOf(*load_batch, "full", "l1");
    ASSERT_GE(l0_full.size(), 3u);
    ASSERT_GE(l1_full.size(), 3u);
    const std::int32_t l0_growth_parent = ParentOf(l0_full.back(), kFullPacking);
    const std::int32_t l1_growth_parent = ParentOf(l1_full.back(), kFullPacking);
    EXPECT_NE(l0_growth_parent, l1_growth_parent);
    EXPECT_NE(l0_growth_parent, *load_full_parents["l0"].begin());
    EXPECT_NE(l1_growth_parent, *load_full_parents["l1"].begin());

    std::set<std::int32_t> load_wide_parents = ParentsOf(NonZeroRowOf(*load_batch, "wide_index", "l0"), kWidePacking);
    const std::set<std::int32_t> l1_wide = ParentsOf(NonZeroRowOf(*load_batch, "wide_index", "l1"), kWidePacking);
    load_wide_parents.insert(l1_wide.begin(), l1_wide.end());
    EXPECT_EQ(load_wide_parents, load_dst_wide_parents);

    std::set<std::int32_t> load_swa_parents = ParentsOf(NonZeroRowOf(*load_batch, "small_swa", "l0"), kSmallSwaPacking);
    const std::set<std::int32_t> l1_swa = ParentsOf(NonZeroRowOf(*load_batch, "small_swa", "l1"), kSmallSwaPacking);
    load_swa_parents.insert(l1_swa.begin(), l1_swa.end());
    EXPECT_EQ(load_swa_parents, load_dst_swa_parents);
    EXPECT_TRUE(
        CacheCoordinatorTestAccess::BoundaryTreeMismatches(SchedulerTestAccess::Coordinator(*scheduler_)).empty());
}

TEST_F(HybridFullAndStateRequestAwareSuite, HighPackingAndSmallWindowRestoreStaysCompactHoleFirst) {
    // Regression guard: restore honors CacheStore::GroupUsesParentAffinity too,
    // packing high-packing and small-window groups hole-first beside live
    // background requests while isolating normal full-attention blocks.
    constexpr std::int32_t kTotalLcmPages = 40;
    constexpr std::int32_t kFullPacking = 6;
    constexpr std::int32_t kWidePacking = 128;
    constexpr std::int32_t kSmallSwaPacking = 16;
    config_ = MakeHybridConfig(kTotalLcmPages, kFullPacking, /*full_shards=*/1, /*disable_prefix_cache=*/true,
                               /*enable_host_and_snapshot=*/true);
    config_.disable_l2_cache = true;
    config_.host_allocator.total_pages = 0;
    config_.cache_groups.push_back(CacheGroupConfig{
        .group_id = "wide_index",
        .block_granularity = kP,
        .total_pages = (kTotalLcmPages + 1) * kWidePacking,
        .cache_blocks_per_lcm_block = kWidePacking,
        .attn_kind = AttnKind::kFull,
    });
    config_.cache_groups.push_back(CacheGroupConfig{
        .group_id = "small_swa",
        .block_granularity = kP,
        .total_pages = (kTotalLcmPages + 1) * kSmallSwaPacking,
        .cache_blocks_per_lcm_block = kSmallSwaPacking,
        .attn_kind = AttnKind::kSlidingWindow,
        .sliding_window_tokens = 8,
    });
    config_ = WithHostPackingFromDevice(config_);
    config_.debug_force_retraction_interval = 4;
    config_.debug_force_retraction_max_per_request = 1;
    scheduler_ = std::make_unique<Scheduler>(config_);

    Submit(RequestSpec{.request_id = "victim", .tokens = MakeTokens(2 * kP, 5000), .max_new_tokens = 0});
    std::int32_t tok = 95001;
    const ExecutionPlan p1 = PlanOnce();  // victim prefill
    LandBatch(p1, tok);

    Submit(RequestSpec{.request_id = "bg", .tokens = MakeTokens(2 * kP, 100), .max_new_tokens = 0});
    const ExecutionPlan p2 = PlanOnce();  // bg prefill
    const ForwardBatch* bg_batch = FindForwardBatch(p2);
    ASSERT_NE(bg_batch, nullptr);
    const std::set<std::int32_t> bg_full_parents = ParentsOf(NonZeroRowOf(*bg_batch, "full", "bg"), kFullPacking);
    const std::set<std::int32_t> bg_wide_parents = ParentsOf(NonZeroRowOf(*bg_batch, "wide_index", "bg"), kWidePacking);
    const std::set<std::int32_t> bg_swa_parents =
        ParentsOf(NonZeroRowOf(*bg_batch, "small_swa", "bg"), kSmallSwaPacking);
    ASSERT_EQ(bg_full_parents.size(), 1u);
    ASSERT_EQ(bg_wide_parents.size(), 1u);
    ASSERT_EQ(bg_swa_parents.size(), 1u);
    const std::int32_t bg_full_parent = *bg_full_parents.begin();
    const std::int32_t bg_wide_parent = *bg_wide_parents.begin();
    const std::int32_t bg_swa_parent = *bg_swa_parents.begin();
    LandBatch(p2, tok);

    const ExecutionPlan p3 = PlanOnce();  // decode
    LandBatch(p3, tok);

    const ExecutionPlan p4 = PlanOnce();  // retract victim
    ASSERT_EQ(scheduler_->RetractedSize(), 1u);
    AckImageStores(p4);
    LandBatch(p4, tok);

    const ExecutionPlan p5 = PlanOnce();  // restore victim
    ASSERT_NE(FindRestore(p5), nullptr);
    AckRestores(p5);
    LandBatch(p5, tok);

    const ExecutionPlan p6 = PlanOnce();  // victim resumes
    const ForwardBatch* resumed = FindForwardBatch(p6);
    ASSERT_NE(resumed, nullptr);
    EXPECT_FALSE(ParentsOf(NonZeroRowOf(*resumed, "full", "victim"), kFullPacking).contains(bg_full_parent));
    EXPECT_EQ(ParentsOf(NonZeroRowOf(*resumed, "wide_index", "victim"), kWidePacking),
              (std::set<std::int32_t>{bg_wide_parent}));
    EXPECT_EQ(ParentsOf(NonZeroRowOf(*resumed, "small_swa", "victim"), kSmallSwaPacking),
              (std::set<std::int32_t>{bg_swa_parent}));
}

TEST_F(HybridFullAndStateRequestAwareSuite, BlockPlacementPolicyDefaultsToHoleFirstAndValidatesEnum) {
    // Default SchedulerConfig uses hole-first placement; request-aware
    // placement is opt-in, and invalid enum values are rejected at both
    // SchedulerConfig::Validate() and CacheCoordinator::ConfigureBlockPlacement.
    const SchedulerConfig defaults{};
    EXPECT_EQ(defaults.block_placement_policy, BlockPlacementPolicy::kHoleFirst);

    SchedulerConfig bad = MakeHybridConfig(/*total_lcm_pages=*/32, /*full_packing=*/6, /*full_shards=*/1,
                                           /*disable_prefix_cache=*/true, /*enable_host_and_snapshot=*/false);
    bad.block_placement_policy = static_cast<BlockPlacementPolicy>(99);
    EXPECT_THROW(bad.Validate(), std::invalid_argument);
    EXPECT_THROW((void)Scheduler(bad), std::invalid_argument);

    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 6, .block_granularity = kP},
    };
    BlockPool pool(/*num_lcm_blocks=*/4, {6});
    CacheCoordinator coordinator =
        MakeCoordinator(specs, /*prefix_granularity=*/kP, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr,
                        /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    EXPECT_THROW(coordinator.ConfigureBlockPlacement(static_cast<BlockPlacementPolicy>(99)), std::invalid_argument);

    // Compare default hole-first against opt-in request-aware on the same
    // two-request hybrid workload (packing 6, 2 blocks per request).
    for (const BlockPlacementPolicy policy : {BlockPlacementPolicy::kHoleFirst, BlockPlacementPolicy::kRequestAware}) {
        SCOPED_TRACE(policy == BlockPlacementPolicy::kHoleFirst ? "hole-first" : "request-aware");
        config_ = MakeHybridConfig(/*total_lcm_pages=*/32, /*full_packing=*/6, /*full_shards=*/1,
                                   /*disable_prefix_cache=*/true, /*enable_host_and_snapshot=*/false);
        config_.block_placement_policy = policy;
        scheduler_ = std::make_unique<Scheduler>(config_);

        Submit(RequestSpec{.request_id = "r1", .tokens = MakeTokens(kP, 1000), .max_new_tokens = 4});
        Submit(RequestSpec{.request_id = "r2", .tokens = MakeTokens(kP, 2000), .max_new_tokens = 4});
        const ExecutionPlan p1 = PlanOnce();
        const ForwardBatch* b1 = FindForwardBatch(p1);
        ASSERT_NE(b1, nullptr);
        const std::set<std::int32_t> r1_parents = ParentsOf(NonZeroRowOf(*b1, "full", "r1"), /*packing=*/6);
        const std::set<std::int32_t> r2_parents = ParentsOf(NonZeroRowOf(*b1, "full", "r2"), /*packing=*/6);
        ASSERT_EQ(r1_parents.size(), 1u);
        ASSERT_EQ(r2_parents.size(), 1u);

        const std::int32_t empty_before_finish = scheduler_->EmptyLcmBlocks();
        if (policy == BlockPlacementPolicy::kHoleFirst) {
            EXPECT_EQ(r1_parents, r2_parents) << "hole-first shares one partial full parent across r1 and r2";
        } else {
            EXPECT_NE(r1_parents, r2_parents) << "request-aware isolates r1 and r2 onto disjoint full parents";
        }

        ExecutionEvent done;
        done.With(forward::ExtendResult{.request_id = "r1", .tokens = {5001}});
        done.With(forward::Finish{.request_id = "r1"});
        done.With(forward::ExtendResult{.request_id = "r2", .tokens = {5002}});
        scheduler_->Advance(done);
        // Finishing r1 frees its 3 live State parents (3 groups * 1 slot); only
        // request-aware also reclaims r1's dedicated full-attention parent.
        const std::int32_t expected_reclaimed = policy == BlockPlacementPolicy::kRequestAware ? 4 : 3;
        EXPECT_EQ(scheduler_->EmptyLcmBlocks() - empty_before_finish, expected_reclaimed);
    }
}

TEST_F(HybridFullAndStateRequestAwareSuite, HoleFirstPolicyKeepsRestoreCompactWhileRequestAwareIsolates) {
    // Compare default kHoleFirst against opt-in kRequestAware on retraction
    // restore: with packing 12 (leaving free holes in bg's partial parent even
    // while victim's published retraction pages sit beside bg), kHoleFirst
    // restores victim back into bg's partial parent while kRequestAware opens
    // a dedicated parent for victim.
    constexpr std::int32_t kTotalLcmPages = 40;
    constexpr std::int32_t kFullPacking = 12;
    for (const BlockPlacementPolicy policy : {BlockPlacementPolicy::kHoleFirst, BlockPlacementPolicy::kRequestAware}) {
        SCOPED_TRACE(policy == BlockPlacementPolicy::kHoleFirst ? "hole-first" : "request-aware");
        config_ = MakeHybridConfig(kTotalLcmPages, kFullPacking, /*full_shards=*/1, /*disable_prefix_cache=*/true,
                                   /*enable_host_and_snapshot=*/true);
        config_.block_placement_policy = policy;
        config_.disable_l2_cache = true;
        config_.host_allocator.total_pages = 0;
        config_ = WithHostPackingFromDevice(config_);
        config_.debug_force_retraction_interval = 4;
        config_.debug_force_retraction_max_per_request = 1;
        scheduler_ = std::make_unique<Scheduler>(config_);

        Submit(RequestSpec{.request_id = "victim", .tokens = MakeTokens(2 * kP, 5000), .max_new_tokens = 0});
        std::int32_t tok = 96001;
        LandBatch(PlanOnce(), tok);  // victim prefill

        Submit(RequestSpec{.request_id = "bg", .tokens = MakeTokens(2 * kP, 100), .max_new_tokens = 0});
        const ExecutionPlan p2 = PlanOnce();  // bg prefill
        const ForwardBatch* bg_batch = FindForwardBatch(p2);
        ASSERT_NE(bg_batch, nullptr);
        const std::set<std::int32_t> bg_parents = ParentsOf(NonZeroRowOf(*bg_batch, "full", "bg"), kFullPacking);
        ASSERT_EQ(bg_parents.size(), 1u);
        const std::int32_t bg_parent = *bg_parents.begin();
        LandBatch(p2, tok);

        LandBatch(PlanOnce(), tok);  // decode

        const ExecutionPlan p4 = PlanOnce();  // retract victim
        ASSERT_EQ(scheduler_->RetractedSize(), 1u);
        AckImageStores(p4);
        LandBatch(p4, tok);

        const ExecutionPlan p5 = PlanOnce();  // restore victim
        ASSERT_NE(FindRestore(p5), nullptr);
        AckRestores(p5);
        LandBatch(p5, tok);

        const ExecutionPlan p6 = PlanOnce();  // victim resumes
        const ForwardBatch* resumed = FindForwardBatch(p6);
        ASSERT_NE(resumed, nullptr);
        const std::set<std::int32_t> resumed_parents =
            ParentsOf(NonZeroRowOf(*resumed, "full", "victim"), kFullPacking);
        if (policy == BlockPlacementPolicy::kHoleFirst) {
            EXPECT_EQ(resumed_parents, (std::set<std::int32_t>{bg_parent}))
                << "hole-first restore packs victim into bg's partial parent";
        } else {
            EXPECT_FALSE(resumed_parents.contains(bg_parent))
                << "request-aware restore isolates victim from bg's parent";
        }
    }
}

TEST_F(HybridFullAndStateRequestAwareSuite, LoneRequestCompactionCompletesUnderRequestAware) {
    // Regression guard: enabling BlockPlacementPolicy::kRequestAware preserves
    // the MaxSingleRequestTokens lone-request compaction backstop when cached
    // holes still fragment a lone request's admission.
    constexpr std::int32_t kCompactP = 8;
    SchedulerConfig cfg{};
    cfg.prefix_granularity = kCompactP;
    cfg.max_scheduled_tokens = 64;
    cfg.max_batch_size = 64;
    cfg.max_resident_requests = 64;
    cfg.decode_input_tokens = 1;
    cfg.device_allocator.total_pages = 29;
    cfg.snapshot_allocator.total_pages = 1;
    cfg.disable_l2_cache = true;
    cfg.block_placement_policy = BlockPlacementPolicy::kRequestAware;
    cfg.cache_groups = {
        CacheGroupConfig{.group_id = "full_attention",
                         .block_granularity = kCompactP,
                         .total_pages = 29 * 2,
                         .cache_blocks_per_lcm_block = 2,
                         .attn_kind = AttnKind::kFull},
        CacheGroupConfig{.group_id = "sliding",
                         .block_granularity = kCompactP,
                         .total_pages = 29,
                         .cache_blocks_per_lcm_block = 1,
                         .attn_kind = AttnKind::kSlidingWindow,
                         .sliding_window_tokens = 64},
    };
    scheduler_ = std::make_unique<Scheduler>(cfg);
    ASSERT_EQ(scheduler_->MaxSingleRequestTokens(), 128);

    std::vector<RequestSpec> seeds;
    for (std::int32_t i = 0; i < 8; ++i) {
        seeds.push_back(RequestSpec{
            .request_id = "a" + std::to_string(i), .tokens = MakeTokens(kCompactP, 100 + 50 * i), .max_new_tokens = 1});
    }
    scheduler_->SubmitRequests(seeds);
    const ExecutionPlan seed_plan = PlanOnce();
    const ForwardBatch* seed_batch = FindForwardBatch(seed_plan);
    ASSERT_NE(seed_batch, nullptr);
    ExecutionEvent seed_done;
    for (std::size_t i = 0; i < seed_batch->request_ids.size(); ++i) {
        seed_done.With(forward::ExtendResult{.request_id = seed_batch->request_ids[i],
                                             .tokens = {static_cast<std::int32_t>(7000 + i)}});
        seed_done.With(forward::Finish{.request_id = seed_batch->request_ids[i]});
    }
    scheduler_->Advance(seed_done);

    Submit(RequestSpec{.request_id = "R", .tokens = MakeTokens(126, 3000), .max_new_tokens = 1});
    const ExecutionPlan first = PlanOnce();
    ASSERT_EQ(FindForwardBatch(first)->request_ids, (std::vector<std::string>{"R"}));
    EXPECT_EQ(scheduler_->GetHostCacheStats().lone_compactions, 0u);
    {
        ExecutionEvent chunk_done;
        chunk_done.With(forward::ExtendResult{.request_id = "R", .tokens = {}});
        scheduler_->Advance(chunk_done);
    }

    const ExecutionPlan second = PlanOnce();
    ASSERT_EQ(FindForwardBatch(second)->request_ids, (std::vector<std::string>{"R"}));
    EXPECT_EQ(FindForwardBatch(second)->extend_prefix_lens, (std::vector<std::int32_t>{64}));
    EXPECT_EQ(scheduler_->GetHostCacheStats().lone_compactions, 1u);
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
        SchedulerConfig cfg = StateCheckpointSuite::MakeConfig();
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

TEST_F(StateSingleSlotSuite, ColdStartAllocatesOneStateSlotAndIntermediateChunksEvolveInPlace) {
    config_ = MakeTightConfig(/*total_pages=*/257, Role::kFused, /*max_batch_size=*/2, /*in_forward=*/false);
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));

    const std::int32_t empty_before = scheduler_->EmptyLcmBlocks();
    const std::vector<std::int32_t> first_prompt = MakeTokens(20);
    Submit(RequestSpec{.request_id = "cold", .tokens = first_prompt, .max_new_tokens = 4});
    const std::vector<Chunk> cold_chunks = RunPrefill("cold", 20);
    ASSERT_EQ(cold_chunks.size(), 3u);

    // Cold-start first chunk: slot 0 is null, slot 1 is freshly allocated and
    // zeroed; 6 KV pages (20 + 4) + 3 State live blocks = 9 total blocks.
    const std::int32_t live = cold_chunks[0].state_rows[0].at(1);
    EXPECT_EQ(cold_chunks[0].state_rows[0], (std::vector<std::int32_t>{0, live}));
    EXPECT_GT(live, 0);
    EXPECT_EQ(cold_chunks[0].zeroed_state0, (std::vector<std::int32_t>{live}));
    EXPECT_EQ(empty_before - scheduler_->EmptyLcmBlocks(), 6 + 3);

    // Non-publishing intermediate chunks keep slot 0 null and evolve slot 1 in place.
    for (std::size_t i = 1; i < cold_chunks.size(); ++i) {
        EXPECT_EQ(cold_chunks[i].state_rows[0], (std::vector<std::int32_t>{0, live})) << "chunk " << i;
        EXPECT_TRUE(cold_chunks[i].zeroed_state0.empty()) << "chunk " << i;
    }
    SendFinish("cold");
    AckWriteBacks(PlanOnce());

    // A prefix-hit request starts with [cached_checkpoint, fresh_live] on chunk 0,
    // then releases slot 0 on chunk 1 while keeping slot 1 in place.
    const std::vector<std::int32_t> extended = MakeTokens(36);
    Submit(RequestSpec{.request_id = "hit", .tokens = extended, .max_new_tokens = 4});
    const std::vector<Chunk> hit_chunks = RunPrefill("hit", 36);
    ASSERT_EQ(hit_chunks.size(), 2u);
    EXPECT_EQ(hit_chunks[0].prefix_tokens, 20);
    EXPECT_EQ(hit_chunks[0].state_rows[0].at(0), live) << "reads cold's published checkpoint";
    const std::int32_t hit_live = hit_chunks[0].state_rows[0].at(1);
    EXPECT_GT(hit_live, 0);
    EXPECT_NE(hit_live, live);
    EXPECT_EQ(hit_chunks[0].zeroed_state0, (std::vector<std::int32_t>{hit_live}));
    EXPECT_EQ(hit_chunks[1].state_rows[0], (std::vector<std::int32_t>{0, hit_live}))
        << "chunk 1 releases slot 0 and evolves slot 1 in place";
    EXPECT_TRUE(hit_chunks[1].zeroed_state0.empty());
    SendFinish("hit");
    AckWriteBacks(PlanOnce());
}

TEST_F(StateSingleSlotSuite, InForwardCheckpointRidesInPlaceIntermediateChunk) {
    config_ = MakeTightConfig(/*total_pages=*/257, Role::kFused, /*max_batch_size=*/2, /*in_forward=*/true);
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));

    const std::vector<std::int32_t> tokens = MakeTokens(22);
    Submit(RequestSpec{.request_id = "r", .tokens = tokens, .max_new_tokens = 4});
    const std::vector<Chunk> chunks = RunPrefill("r", 22);
    ASSERT_EQ(chunks.size(), 3u);
    const std::int32_t live = chunks[0].state_rows[0].at(1);
    EXPECT_EQ(chunks[0].state_rows[0], (std::vector<std::int32_t>{0, live}));
    EXPECT_EQ(chunks[1].state_rows[0], (std::vector<std::int32_t>{0, live}));
    // Chunk 2 [16, 22) spans boundary 20 on an in-place kRelease step and
    // materializes the checkpoint into slot 2 without rotating slot 1.
    ASSERT_EQ(chunks[2].state_rows[0].size(), 3u);
    EXPECT_EQ(chunks[2].state_rows[0].at(0), 0);
    EXPECT_EQ(chunks[2].state_rows[0].at(1), live);
    const std::int32_t checkpoint = chunks[2].state_rows[0].at(2);
    EXPECT_GT(checkpoint, 0);
    EXPECT_NE(checkpoint, live);
    EXPECT_EQ(chunks[2].checkpoint_len, 4);
    EXPECT_EQ(chunks[2].zeroed_state0, (std::vector<std::int32_t>{checkpoint}));
    SendFinish("r");
    AckWriteBacks(PlanOnce());

    const Resume resumed = Probe("next", tokens);
    EXPECT_EQ(resumed.prefix_tokens, 20);
    EXPECT_EQ(resumed.state_row.at(0), checkpoint);
}

TEST_F(StateSingleSlotSuite, ChunkEndRotationDegradesToInPlaceWhenNoSpareStateBlockExists) {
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
    ASSERT_NE(b0, nullptr);
    ASSERT_EQ(b0->request_ids, (std::vector<std::string>{"peer", "holder"}));
    EXPECT_EQ(b0->input_lengths, (std::vector<std::int32_t>{4, 8})) << "holder cut at junction 8";
    const std::int32_t holder_live = StateRow(*b0, "state0", "holder").at(1);
    EXPECT_EQ(StateRow(*b0, "state0", "holder"), (std::vector<std::int32_t>{0, holder_live}));
    EXPECT_EQ(scheduler_->EmptyLcmBlocks(), 0) << "both active requests fill every usable block";
    AckWriteBacks(p0);
    SendForwardDone("peer", {901});
    SendForwardDone("holder");

    // Next plan: holder [8, 20) starts at junction 8 with 0 spare State blocks;
    // it degrades from kRotate to in-place kRelease instead of stalling.
    const ExecutionPlan p1 = PlanOnce();
    EXPECT_EQ(FindSnapshotStore(p1), nullptr) << "no retraction needed";
    const ForwardBatch* b1 = FindForwardBatch(p1);
    ASSERT_NE(b1, nullptr);
    const auto holder_it = std::ranges::find(b1->request_ids, "holder");
    ASSERT_NE(holder_it, b1->request_ids.end());
    const auto holder_row = static_cast<std::size_t>(holder_it - b1->request_ids.begin());
    EXPECT_EQ(b1->extend_prefix_lens[holder_row], 8);
    EXPECT_EQ(b1->input_lengths[holder_row], 12);
    EXPECT_EQ(StateRow(*b1, "state0", "holder"), (std::vector<std::int32_t>{0, holder_live}))
        << "junction rotation degraded to in-place kRelease";
    EXPECT_TRUE(p1.pages_to_zero.at("state0").empty());
    AckWriteBacks(p1);
    SendForwardDone("holder", {902});
    SendForwardDone("peer", {903});
    SendFinish("holder");
    SendFinish("peer");
    AckWriteBacks(PlanOnce());
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), config_.device_allocator.NumUsableBlocks());
}

TEST_F(StateSingleSlotSuite, FirstDecodeDegradesToInPlaceWhenConcurrentRequestsFillStateSlots) {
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
        SCOPED_TRACE(testing::Message() << "extra_state=" << extra_state);
        config_ =
            MakeTightConfig(/*total_pages=*/13 + extra_state, Role::kFused, /*max_batch_size=*/2, /*in_forward=*/false);
        config_.max_scheduled_tokens = 16;
        scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));

        Submit(RequestSpec{.request_id = "r1", .tokens = MakeTokens(6, 100), .max_new_tokens = 2});
        Submit(RequestSpec{.request_id = "r2", .tokens = MakeTokens(6, 200), .max_new_tokens = 2});

        const ExecutionPlan prefill = PlanOnce();
        const ForwardBatch* pb = FindForwardBatch(prefill);
        ASSERT_NE(pb, nullptr);
        ASSERT_EQ(pb->request_ids, (std::vector<std::string>{"r1", "r2"}))
            << "pure 1x State capacity admits both requests concurrently";
        const std::int32_t r1_live = StateRow(*pb, "state0", "r1").at(1);
        const std::int32_t r2_live = StateRow(*pb, "state0", "r2").at(1);
        EXPECT_EQ(HeldOutsideTables(), 2) << "one reserved prompt-end copy-in block per request";
        AckWriteBacks(prefill);
        SendForwardDone("r1", {901});
        SendForwardDone("r2", {902});

        const ExecutionPlan d1 = PlanOnce();
        EXPECT_EQ(FindSnapshotStore(d1), nullptr) << "no retraction";
        const ForwardBatch* db1 = FindForwardBatch(d1);
        ASSERT_NE(db1, nullptr);
        ASSERT_EQ(db1->request_ids, (std::vector<std::string>{"r1", "r2"}));
        if (extra_state == 0) {
            EXPECT_EQ(StateRow(*db1, "state0", "r1"), (std::vector<std::int32_t>{0, r1_live}));
            EXPECT_EQ(StateRow(*db1, "state0", "r2"), (std::vector<std::int32_t>{0, r2_live}));
            EXPECT_TRUE(d1.pages_to_copy.at("full").empty()) << "no prompt-end tail published";
            EXPECT_EQ(scheduler_->TailEntries(), 0u);
        } else {
            EXPECT_EQ(StateRow(*db1, "state0", "r1").at(0), r1_live) << "r1 rotated into the spare State block";
            EXPECT_NE(StateRow(*db1, "state0", "r1").at(1), r1_live);
            EXPECT_EQ(StateRow(*db1, "state0", "r2"), (std::vector<std::int32_t>{0, r2_live}))
                << "r2 degraded cleanly after r1 took the spare State block";
            EXPECT_EQ(d1.pages_to_copy.at("full").size(), 1u);
            EXPECT_EQ(scheduler_->TailEntries(), 1u);
        }
        EXPECT_EQ(HeldOutsideTables(), 0) << "unused copy-in blocks were released immediately";
        AckWriteBacks(d1);
        SendForwardDone("r1", {903});
        SendForwardDone("r2", {904});

        // Second decode continues cleanly in place for both requests.
        const std::int32_t r1_d1_live = StateRow(*db1, "state0", "r1").at(1);
        const ExecutionPlan d2 = PlanOnce();
        const ForwardBatch* db2 = FindForwardBatch(d2);
        ASSERT_NE(db2, nullptr);
        ASSERT_EQ(db2->request_ids, (std::vector<std::string>{"r1", "r2"}));
        EXPECT_EQ(StateRow(*db2, "state0", "r1"), (std::vector<std::int32_t>{0, r1_d1_live}));
        EXPECT_EQ(StateRow(*db2, "state0", "r2"), (std::vector<std::int32_t>{0, r2_live}));
        AckWriteBacks(d2);
        SendForwardDone("r1", {905});
        SendForwardDone("r2", {906});
        SendFinish("r1");
        SendFinish("r2");
        AckWriteBacks(PlanOnce());
        EXPECT_EQ(scheduler_->AvailableLcmBlocks(), config_.device_allocator.NumUsableBlocks());
    }
}

TEST_F(StateSingleSlotSuite, LoneRequestOnOneStateBlockPoolFallsBackToColdStartOnPrefixHit) {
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
        ASSERT_GE(scheduler_->MaxSingleRequestTokens(), 16);

        const std::vector<std::int32_t> p1 = MakeTokens(12);
        Submit(RequestSpec{.request_id = "r1", .tokens = p1, .max_new_tokens = 4});
        const ExecutionPlan p1_plan = PlanOnce();
        ASSERT_NE(FindForwardBatch(p1_plan), nullptr);
        AckWriteBacks(p1_plan);
        SendForwardDone("r1", {901});
        SendFinish("r1");
        AckWriteBacks(PlanOnce());

        std::vector<std::int32_t> p2 = p1;
        p2.push_back(77);
        Submit(RequestSpec{.request_id = "r2", .tokens = p2, .max_new_tokens = 3});
        const ExecutionPlan p2_plan = PlanOnce();
        EXPECT_TRUE(p2_plan.aborts.empty());
        const ForwardBatch* b2 = FindForwardBatch(p2_plan);
        ASSERT_NE(b2, nullptr);
        ASSERT_EQ(b2->request_ids, std::vector<std::string>{"r2"});
        EXPECT_EQ(b2->extend_prefix_lens, std::vector<std::int32_t>{0}) << "fell back to cold start";
        EXPECT_EQ(StateRow(*b2, "state0", "r2").at(0), 0);
        EXPECT_GT(StateRow(*b2, "state0", "r2").at(1), 0);
        AckWriteBacks(p2_plan);
        SendForwardDone("r2", {902});
        SendFinish("r2");
        AckWriteBacks(PlanOnce());
        EXPECT_EQ(scheduler_->AvailableLcmBlocks(), config_.device_allocator.NumUsableBlocks());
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
        ASSERT_GE(scheduler_->MaxSingleRequestTokens(), 12);

        const std::vector<std::int32_t> prompt = MakeTokens(8);
        Submit(RequestSpec{.request_id = "d1", .tokens = prompt, .max_new_tokens = 4});
        SendBootstrapped("d1");
        const ExecutionPlan land1 = PlanOnce();
        ASSERT_TRUE(land1.remote_prefill.has_value());
        ExecutionEvent ready1;
        ready1.With(pd::RemotePrefillDoneEvent{"d1", 901});
        scheduler_->Advance(std::move(ready1));
        ASSERT_NE(FindForwardBatch(PlanOnce()), nullptr);
        SendForwardDone("d1", {902});
        SendFinish("d1");
        PlanOnce();

        Submit(RequestSpec{.request_id = "d2", .tokens = prompt, .max_new_tokens = 4});
        SendBootstrapped("d2");
        const ExecutionPlan land2 = PlanOnce();
        EXPECT_TRUE(land2.aborts.empty());
        ASSERT_TRUE(land2.remote_prefill.has_value());
        EXPECT_EQ(StateRow(*land2.remote_prefill, "state0", "d2").at(0), 0)
            << "cold-start fallback omits the cached prompt-end state input";
        EXPECT_GT(StateRow(*land2.remote_prefill, "state0", "d2").at(1), 0);
        EXPECT_TRUE(land2.pages_to_copy.at("state0").empty());
        ExecutionEvent ready2;
        ready2.With(pd::RemotePrefillDoneEvent{"d2", 903});
        scheduler_->Advance(std::move(ready2));
        ASSERT_NE(FindForwardBatch(PlanOnce()), nullptr);
        SendForwardDone("d2", {904});
        SendFinish("d2");
        PlanOnce();
        EXPECT_EQ(scheduler_->AvailableLcmBlocks(), config_.device_allocator.NumUsableBlocks());
    }
}

TEST_F(StateSingleSlotSuite, PeerHoldsUnpinnedForRetryRestoreSurvivorsAfterFailedAdmission) {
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
            ASSERT_NE(batch, nullptr);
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
        ASSERT_NE(db, nullptr);
        AckWriteBacks(decode);
        for (const std::string& rid : db->request_ids) {
            SendForwardDone(rid, {902});
        }
    }
    EXPECT_EQ(HeldOutsideTables(), 6) << "r1 and r2 each hold their 3-block retained checkpoint";

    Submit(RequestSpec{.request_id = "r3", .tokens = MakeTokens(4, 900), .max_new_tokens = 1});
    const ExecutionPlan mixed = PlanOnce();
    EXPECT_EQ(FindSnapshotStore(mixed), nullptr) << "no retraction";
    const ForwardBatch* mb = FindForwardBatch(mixed);
    ASSERT_NE(mb, nullptr);
    EXPECT_NE(std::ranges::find(mb->request_ids, "r3"), mb->request_ids.end()) << "r3 admitted";
    EXPECT_EQ(HeldOutsideTables(), 3) << "r2's hold was restored; only r1's was lost";
    EXPECT_EQ(scheduler_->GetHostCacheStats().device_evictions.admission.blocks, 3u)
        << "only r1's checkpoint at 20 was evicted";
    AckWriteBacks(mixed);
    for (const std::string& rid : mb->request_ids) {
        SendForwardDone(rid, {903});
    }
    for (const std::string& rid : {"r1", "r2", "r3"}) {
        SendFinish(rid);
    }
    AckWriteBacks(PlanOnce());

    EXPECT_EQ(Probe("p2-check", p2).prefix_tokens, 20) << "r2's newer checkpoint survived on Device";
    EXPECT_EQ(Probe("p1-check", p1).prefix_tokens, 0) << "r1's older checkpoint was evicted";
}

TEST_F(StateSingleSlotSuite, LoneColdStartFallbackWaitsWhilePinnedStoreIsInFlight) {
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
            EXPECT_NE(batch, nullptr);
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
        EXPECT_TRUE(handoff.remote_decode.has_value());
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
    ASSERT_TRUE(std::ranges::any_of(r0_unacked, [](const ExecutionPlan& p) {
        return !ExtractCacheOpsOfKind<WriteBackBatch>(p).empty();
    })) << "r0 left a pinned WriteThrough store in flight";

    const std::vector<std::int32_t> p1 = MakeTokens(8, 100);
    run_p_request("r1", p1, /*ack_write_backs=*/true);

    std::vector<std::int32_t> p2 = p1;
    p2.push_back(77);
    Submit(RequestSpec{.request_id = "r2", .tokens = p2, .max_new_tokens = 1});
    SendBootstrapped("r2");

    const ExecutionPlan while_pinned = PlanOnce();
    const ForwardBatch* blocked_batch = FindForwardBatch(while_pinned);
    EXPECT_TRUE(blocked_batch == nullptr || blocked_batch->empty())
        << "lone cold-start fallback must wait while a pinned store is in flight";

    for (const ExecutionPlan& plan : r0_unacked) {
        AckWriteBacks(plan);
    }

    const ExecutionPlan after_ack = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(after_ack);
    ASSERT_NE(batch, nullptr);
    ASSERT_EQ(batch->request_ids, std::vector<std::string>{"r2"});
    EXPECT_EQ(batch->extend_prefix_lens, std::vector<std::int32_t>{8})
        << "r2 kept its full 8-token prefix hit once the pinned store ACKed";
}

TEST_F(StateSingleSlotSuite, QueuedAdmissionFailurePreservesPeerRetainedInputCheckpoints) {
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
            ASSERT_NE(batch, nullptr);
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
        ASSERT_NE(db, nullptr);
        AckWriteBacks(decode);
        for (const std::string& rid : db->request_ids) {
            SendForwardDone(rid, {902});
        }
    }
    ASSERT_EQ(HeldOutsideTables(), 6);

    // 32-token prompt + 1 decode -> 9 KV + 3 State = 12 blocks > 2 free + 6 held.
    Submit(RequestSpec{.request_id = "r3", .tokens = MakeTokens(32, 900), .max_new_tokens = 1});
    const ExecutionPlan blocked = PlanOnce();
    const ForwardBatch* bb = FindForwardBatch(blocked);
    ASSERT_NE(bb, nullptr);
    EXPECT_EQ(std::ranges::find(bb->request_ids, "r3"), bb->request_ids.end()) << "r3 stays queued";
    EXPECT_EQ(HeldOutsideTables(), 6) << "failed queued admission must not drop peers' optional retained holds";
    EXPECT_EQ(scheduler_->GetHostCacheStats().device_evictions.admission.blocks, 0u);
    AckWriteBacks(blocked);
    for (const std::string& rid : bb->request_ids) {
        SendForwardDone(rid, {903});
    }
    SendAbortEvent("r3");
    for (const std::string& rid : {"r1", "r2"}) {
        SendFinish(rid);
    }
    AckWriteBacks(PlanOnce());

    EXPECT_EQ(Probe("p1-check", p1).prefix_tokens, 20) << "r1's checkpoint survived queued admission failure";
    EXPECT_EQ(Probe("p2-check", p2).prefix_tokens, 20) << "r2's checkpoint survived queued admission failure";
}

TEST_F(StateSingleSlotSuite, OptionalFirstDecodeRotationReleasesPeerRetainedHoldBeforeDegrading) {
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
    ASSERT_NE(FindForwardBatch(r1_d1), nullptr);
    AckWriteBacks(r1_d1);
    SendForwardDone("r1", {901});
    ASSERT_EQ(HeldOutsideTables(), 3) << "r1 holds its 3-block retained checkpoint";

    Submit(RequestSpec{.request_id = "r2", .tokens = MakeTokens(6, 500), .max_new_tokens = 2});
    const ExecutionPlan r2_prefill = PlanOnce();
    const ForwardBatch* pb = FindForwardBatch(r2_prefill);
    ASSERT_NE(pb, nullptr);
    ASSERT_NE(std::ranges::find(pb->request_ids, "r2"), pb->request_ids.end());
    const std::int32_t r2_live = StateRow(*pb, "state0", "r2").at(1);
    EXPECT_EQ(scheduler_->EmptyLcmBlocks(), 0) << "pool is full; only r1's optional hold can fund r2's rotation";
    AckWriteBacks(r2_prefill);
    for (const std::string& rid : pb->request_ids) {
        SendForwardDone(rid, {902});
    }

    const ExecutionPlan r2_d1 = PlanOnce();
    EXPECT_EQ(FindSnapshotStore(r2_d1), nullptr) << "no retraction";
    const ForwardBatch* db = FindForwardBatch(r2_d1);
    ASSERT_NE(db, nullptr);
    ASSERT_NE(std::ranges::find(db->request_ids, "r2"), db->request_ids.end());
    EXPECT_EQ(StateRow(*db, "state0", "r2").at(0), r2_live) << "r2 rotated instead of degrading";
    EXPECT_NE(StateRow(*db, "state0", "r2").at(1), r2_live);
    EXPECT_EQ(scheduler_->TailEntries(), 1u) << "r2 published its prompt-end tail";
    EXPECT_EQ(HeldOutsideTables(), 0) << "r1's optional retained hold was released to fund the rotation";
    EXPECT_EQ(scheduler_->GetHostCacheStats().device_evictions.admission.blocks, 3u);
    AckWriteBacks(r2_d1);
    for (const std::string& rid : db->request_ids) {
        SendForwardDone(rid, {903});
    }
    SendFinish("r1");
    SendFinish("r2");
    AckWriteBacks(PlanOnce());
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), config_.device_allocator.NumUsableBlocks());
}

}  // namespace tokenspeed::test
