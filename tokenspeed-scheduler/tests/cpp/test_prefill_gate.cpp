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

// The prefill-delay gate's scheduler half (docs/design/prefill-delay.md):
// ProbePrefillGate's answers, and PlanOptions::allow_prefill holding the fused
// role's prefill work while decode continues.

#include "parameterized_test.h"
#include <array>
#include <optional>
#include <string>
#include <vector>

#include "scheduler_test.h"

#include "integration_test_helper.h"

namespace tokenspeed::test {
namespace {

class PrefillGateSuite : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        auto cfg = SchedulerTestSuite::MakeConfig();
        // Decode and prefill share a plan, so "held" and "scheduled" are
        // distinguishable within one round. A small token budget leaves a
        // prompt resident across rounds, which the gate must hold too.
        cfg.enable_mixed_prefill_decode = true;
        cfg.max_scheduled_tokens = 8;
        return cfg;
    }

    ExecutionPlan Plan(bool allow_prefill) {
        return scheduler_->NextExecutionPlan(
            Scheduler::PlanOptions{.allow_prefill = allow_prefill, .apply_prefill_watermark = true});
    }

    static std::optional<ForwardBatch> Batch(const ExecutionPlan& plan) {
        for (const auto& op : plan.Operations()) {
            if (const auto* batch = std::get_if<ForwardBatch>(&op)) {
                return *batch;
            }
        }
        return std::nullopt;
    }

    static bool InBatch(const std::optional<ForwardBatch>& batch, const std::string& request_id) {
        if (!batch) {
            return false;
        }
        for (const auto& id : batch->request_ids) {
            if (id == request_id) {
                return true;
            }
        }
        return false;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<PrefillGateSuite>,
                 "PrefillGateSuite.ShortLocalPromptNeedsNoPeerAndReusedIdsGetANewVote") {
    auto first = MakeRequestSpec("repeat", 2);
    first.admission_id = 17;
    Submit(first);
    CHECK(scheduler_->SoleLocalPrefill(3, false) == 0u);
    CHECK(scheduler_->SoleLocalPrefill(4, false) == 17u);
    CHECK(scheduler_->SoleLocalPrefill(4, true) == 17u);
    CHECK(scheduler_->SolePeerPrefill(4) == 0u);
    SendAbortEvent("repeat");
    Plan(false);
    first.admission_id = 18;
    Submit(first);
    CHECK(scheduler_->SoleLocalPrefill(4, true) == 18u);
    Submit(MakeRequestSpec("second", 1));
    CHECK(scheduler_->SoleLocalPrefill(4, true) == 0u);
}

TEST_CASE_METHOD(scheduler_test::Prepared<PrefillGateSuite>,
                 "PrefillGateSuite.EarlyLocalWindowChecksTheRemainingPrompt") {
    auto seed = MakeRequestSpec("seed", 3);
    seed.admission_id = 20;
    Submit(seed);
    REQUIRE(InBatch(Batch(Plan(true)), "seed"));
    SendForwardDone("seed", {60});
    SendFinish("seed");
    Plan(false);

    auto capped = MakeRequestSpec("capped", 4);
    capped.admission_id = 22;
    capped.max_cached_prefix_tokens = 2;
    Submit(capped);
    CHECK(scheduler_->SoleLocalPrefill(2, false) == 0u);
    CHECK(scheduler_->SoleLocalPrefill(2, true) == 0u);
    SendAbortEvent("capped");
    Plan(false);

    auto next = MakeRequestSpec("next", 4);
    next.admission_id = 21;
    Submit(next);
    REQUIRE(scheduler_->SoleLocalPrefill(2, false) == 21u);
    CHECK(scheduler_->SoleLocalPrefill(1, true) == 0u);
    CHECK(scheduler_->SoleLocalPrefill(2, true) == 21u);
    CHECK(InBatch(Batch(Plan(true)), "next"));
}

TEST_CASE_METHOD(scheduler_test::Prepared<PrefillGateSuite>,
                 "PrefillGateSuite.EarlyLocalWindowRechecksAfterPrefixEviction") {
    auto seed = MakeRequestSpec("seed", 3);
    seed.admission_id = 20;
    Submit(seed);
    REQUIRE(InBatch(Batch(Plan(true)), "seed"));
    SendForwardDone("seed", {60});
    SendFinish("seed");
    const auto finished = Plan(false);
    AckWriteBacks(finished);

    auto candidate = MakeRequestSpec("candidate", 4);
    candidate.admission_id = 22;
    Submit(candidate);
    REQUIRE(scheduler_->SoleLocalPrefill(2, false) == 22u);
    REQUIRE(scheduler_->CanClearCache());
    REQUIRE(scheduler_->ClearCache());
    CHECK(scheduler_->SoleLocalPrefill(2, true) == 0u);
    const auto plan = scheduler_->NextEarlyPrefillPlan(2);
    CHECK((!Batch(plan) || Batch(plan)->request_ids.empty()));
}

TEST_CASE_METHOD(scheduler_test::Prepared<PrefillGateSuite>,
                 "PrefillGateSuite.EarlyLocalWindowCannotBorrowAPeerVoteOrAChunk") {
    auto spec = MakeRequestSpec("long", 6);
    spec.admission_id = 31;
    spec.peer_holder = "remote";
    Submit(spec);
    CHECK(scheduler_->SoleLocalPrefill(12, true) == 0u);
    SendAbortEvent("long");
    Plan(false);

    spec.peer_holder.clear();
    spec.admission_id = 32;
    Submit(spec);
    CHECK(scheduler_->SoleLocalPrefill(11, true) == 0u);
    REQUIRE(InBatch(Batch(Plan(true)), "long"));
    CHECK(scheduler_->SoleLocalPrefill(12, true) == 0u);
}

TEST_CASE_METHOD(scheduler_test::Prepared<PrefillGateSuite>,
                 "PrefillGateSuite.NextEarlyPrefillPlanAdmitsOnlyASoleSubmittedPrompt") {
    // Two waiting Submitted prompts: early plan refuses to admit either.
    Submit(MakeRequestSpec("first", 1, /*start=*/1));
    Submit(MakeRequestSpec("second", 1, /*start=*/50));
    const auto two_waiting = Batch(scheduler_->NextEarlyPrefillPlan(10));
    CHECK((!two_waiting || two_waiting->request_ids.empty()));

    // A resident Prefilling chunk is also held back by NextEarlyPrefillPlan.
    config_.max_scheduled_tokens = 2;
    scheduler_ = std::make_unique<Scheduler>(config_);
    Submit(MakeRequestSpec("chunked", 2, /*start=*/1));
    REQUIRE(InBatch(Batch(Plan(true)), "chunked"));
    SendForwardDone("chunked", {});
    const auto resident_chunk = Batch(scheduler_->NextEarlyPrefillPlan(10));
    CHECK((!resident_chunk || resident_chunk->request_ids.empty()));
}

TEST_CASE_METHOD(scheduler_test::Prepared<PrefillGateSuite>, "PrefillGateSuite.ProbeReportsTheRanksOwnWork") {
    // A submitted prompt, nothing decoding.
    Submit(MakeRequestSpec("r0", /*num_pages=*/2, /*start=*/1));
    Scheduler::PrefillGateProbe probe = scheduler_->ProbePrefillGate();
    CHECK(probe.wants_prefill);
    CHECK_FALSE(probe.has_decode_work);

    // Its prompt lands: the request owes a first decode, nothing to prefill.
    Plan(true);
    SendForwardDone("r0", {42});
    probe = scheduler_->ProbePrefillGate();
    CHECK_FALSE(probe.wants_prefill);
    CHECK(probe.has_decode_work);

    // A second prompt arrives beside the decode: the rank wants both.
    Submit(MakeRequestSpec("r1", /*num_pages=*/2, /*start=*/100));
    probe = scheduler_->ProbePrefillGate();
    CHECK(probe.wants_prefill);
    CHECK(probe.has_decode_work);
}

TEST_CASE_METHOD(scheduler_test::Prepared<PrefillGateSuite>,
                 "PrefillGateSuite.ClosedGateKeepsDecodingAndHoldsPrefill") {
    Submit(MakeRequestSpec("r0", /*num_pages=*/2, /*start=*/1));
    Plan(true);
    SendForwardDone("r0", {42});

    Submit(MakeRequestSpec("r1", /*num_pages=*/2, /*start=*/100));

    // A closed gate schedules the running decode and nothing else: the prompt
    // is neither admitted nor allowed to displace the decode batch.
    ExecutionPlan held = Plan(false);
    std::optional<ForwardBatch> held_batch = Batch(held);
    CHECK(InBatch(held_batch, "r0"));
    CHECK_FALSE(InBatch(held_batch, "r1"));

    // The next open round admits it.
    ExecutionPlan open = Plan(true);
    std::optional<ForwardBatch> open_batch = Batch(open);
    CHECK(InBatch(open_batch, "r1"));
    REQUIRE(open_batch.has_value());
    CHECK(open_batch->NumExtends() == 1u);
}

TEST_CASE_METHOD(scheduler_test::Prepared<PrefillGateSuite>, "PrefillGateSuite.ClosedGateHoldsAResidentChunkToo") {
    // A prompt longer than the token budget (8) leaves a resident Prefilling
    // request after its first chunk; the gate holds its next chunk as well,
    // so a long prompt's chunks cluster instead of spreading over rounds.
    Submit(MakeRequestSpec("long", /*num_pages=*/6, /*start=*/1));
    ExecutionPlan first = Plan(true);
    REQUIRE(Batch(first).has_value());
    CHECK(Batch(first)->NumExtends() == 1u);

    ExecutionPlan held = Plan(false);
    CHECK_FALSE(InBatch(Batch(held), "long"));

    ExecutionPlan resumed = Plan(true);
    CHECK(InBatch(Batch(resumed), "long"));
}

class PrefillWatermarkSuite : public PrefillGateSuite, public scheduler_test::Parameter<bool> {
protected:
    SchedulerConfig MakeConfig() override {
        auto cfg = PrefillGateSuite::MakeConfig();
        cfg.enable_mixed_prefill_decode = GetParam();
        return cfg;
    }
};

const auto kPrefillWatermarkSuiteCases =
    scheduler_test::NumberedCases<PrefillWatermarkSuite::ParamType>(std::array{false, true});

PARAMETERIZED_TEST_CASE(PrefillWatermarkSuite, ResidentReservationCannotBlockItsOwnChunks, "MixedAndSeparate") {
    auto spec = MakeRequestSpec("long", /*num_pages=*/28);
    spec.max_new_tokens = 2;
    Submit(spec);
    REQUIRE(scheduler_->ProbePrefillGate().wants_prefill);
    auto first = Batch(Plan(true));
    REQUIRE(first.has_value());
    CHECK(first->input_lengths == std::vector<std::int32_t>{8});
    SendForwardDone("long");
    // 56 prompt tokens plus two decode slots occupy 29 of 31 usable pages.
    CHECK(scheduler_->ActiveLcmBlocks() == 29);
    CHECK_FALSE(scheduler_->ProbePrefillGate().has_decode_work);
    CHECK_FALSE(InBatch(Batch(Plan(false)), "long"));

    for (std::int32_t prefix = 8; prefix < 56; prefix += 8) {
        INFO(prefix);
        const auto probe = scheduler_->ProbePrefillGate();
        REQUIRE(probe.wants_prefill);
        auto chunk = Batch(Plan(probe.wants_prefill));
        REQUIRE(chunk.has_value());
        CHECK(chunk->request_ids == std::vector<std::string>{"long"});
        CHECK(chunk->extend_prefix_lens == std::vector<std::int32_t>{prefix});
        CHECK(chunk->input_lengths == std::vector<std::int32_t>{8});
        SendForwardDone("long", prefix == 48 ? std::vector<std::int32_t>{42} : std::vector<std::int32_t>{});
    }
    CHECK_FALSE(scheduler_->ProbePrefillGate().wants_prefill);
    CHECK(scheduler_->ProbePrefillGate().has_decode_work);
    auto decode = Batch(Plan(false));
    REQUIRE(decode.has_value());
    CHECK(decode->NumExtends() == 0u);
    SendForwardDone("long", {43});
    SendFinish("long");
    AckWriteBacks(Plan(false));
    CHECK(scheduler_->ActiveLcmBlocks() == 0);
}

PARAMETERIZED_TEST_CASE(PrefillWatermarkSuite, ResidentFinalChunkDoesNotAdmitNewPromptsAboveWatermark,
                        "MixedAndSeparate") {
    auto spec = MakeRequestSpec("long", /*num_pages=*/26);
    spec.max_new_tokens = 4;
    auto queued = MakeRequestSpec("queued", /*num_pages=*/1, /*start=*/100);
    queued.max_new_tokens = 1;
    Submit({spec, queued});
    for (std::int32_t prefix = 0; prefix < 52; prefix += 8) {
        INFO(prefix);
        REQUIRE(scheduler_->ProbePrefillGate().wants_prefill);
        auto plan = Plan(true);
        auto batch = Batch(plan);
        REQUIRE(batch.has_value());
        CHECK(batch->request_ids == std::vector<std::string>{"long"});
        CHECK(batch->extend_prefix_lens == std::vector<std::int32_t>{prefix});
        CHECK(batch->input_lengths == std::vector<std::int32_t>{std::min(52 - prefix, 8)});
        CHECK(plan.aborts.empty());
        CHECK(scheduler_->RetractedSize() == 0u);
        SendForwardDone("long", prefix == 48 ? std::vector<std::int32_t>{42} : std::vector<std::int32_t>{});
    }
    // The final chunk leaves budget for "queued", and its two-page demand
    // fits the three free pages, but 28/31 is already above the watermark.
    CHECK(scheduler_->ActiveLcmBlocks() == 28);
    CHECK_FALSE(scheduler_->ProbePrefillGate().wants_prefill);
    auto decode = Batch(Plan(true));  // A peer can open the group's window.
    REQUIRE(decode.has_value());
    CHECK(decode->request_ids == std::vector<std::string>{"long"});
    CHECK(decode->NumExtends() == 0u);
    SendForwardDone("long", {43});
    SendFinish("long");
    AckWriteBacks(Plan(false));
    CHECK(scheduler_->ProbePrefillGate().wants_prefill);
    CHECK(InBatch(Batch(Plan(true)), "queued"));
}

PARAMETERIZED_TEST_CASE(PrefillWatermarkSuite, WatermarkIsInclusiveAndRecheckedBetweenNewPrompts, "MixedAndSeparate") {
    auto cfg = Config();
    cfg.device_allocator.total_pages = 31;
    cfg.cache_groups[0].total_pages = 31;
    SetTestSnapshotPool(cfg);
    scheduler_ = std::make_unique<Scheduler>(cfg);
    auto spec = MakeRequestSpec("long", /*num_pages=*/25);
    spec.max_new_tokens = 4;
    Submit(spec);
    for (std::int32_t prefix = 0; prefix < 50; prefix += 8) {
        REQUIRE(InBatch(Batch(Plan(true)), "long"));
        SendForwardDone("long", prefix == 48 ? std::vector<std::int32_t>{42} : std::vector<std::int32_t>{});
    }
    REQUIRE(scheduler_->ActiveLcmBlocks() == 27);  // Exactly 90% of 30 usable pages.
    auto first = MakeRequestSpec("first", /*num_pages=*/1, /*start=*/100);
    auto second = MakeRequestSpec("second", /*num_pages=*/1, /*start=*/200);
    first.max_new_tokens = second.max_new_tokens = 1;
    Submit({first, second});
    CHECK(scheduler_->ProbePrefillGate().wants_prefill);
    auto batch = Batch(Plan(true));
    CHECK(InBatch(batch, "first"));
    CHECK_FALSE(InBatch(batch, "second"));
    CHECK(scheduler_->ActiveLcmBlocks() == 29);
}

PARAMETERIZED_TEST_CASE(PrefillWatermarkSuite, DisabledDelayAdmitsNewPromptsAboveWatermark, "MixedAndSeparate") {
    auto spec = MakeRequestSpec("long", /*num_pages=*/26);
    spec.max_new_tokens = 4;
    auto queued = MakeRequestSpec("queued", /*num_pages=*/1, /*start=*/100);
    queued.max_new_tokens = 1;
    Submit({spec, queued});
    for (std::int32_t prefix = 0; prefix < 48; prefix += 8) {
        REQUIRE(InBatch(Batch(Plan(true)), "long"));
        SendForwardDone("long");
    }
    CHECK(scheduler_->ActiveLcmBlocks() == 28);
    // Ordinary plans can batch the finishing chunk and the fresh prompt.
    auto batch = Batch(PlanOnce());
    CHECK(InBatch(batch, "long"));
    CHECK(InBatch(batch, "queued"));
}

PARAMETERIZED_TEST_CASE(PrefillWatermarkSuite, CapacityRetryDoesNotBypassThePrefillGate, "MixedAndSeparate") {
    auto cfg = Config();
    cfg.device_allocator.total_pages = 8;
    cfg.cache_groups[0].total_pages = 8;
    cfg.disable_l2_cache = true;
    SetTestSnapshotPool(cfg);
    scheduler_ = std::make_unique<Scheduler>(WithNoStoreHold(cfg));
    Submit(MakeRequestSpec("decode", /*num_pages=*/1));  // No declared generation reserve.
    REQUIRE(InBatch(Batch(Plan(true)), "decode"));
    SendForwardDone("decode", {42});

    // Fill the pool until the decode itself needs a page that cannot fit.
    bool blocked = false;
    for (std::int32_t step = 0; step < 16; ++step) {
        auto plan = Plan(false);
        if (!InBatch(Batch(plan), "decode")) {
            blocked = true;
            break;
        }
        SendForwardDone("decode", {1000 + step});
    }
    REQUIRE(blocked);
    REQUIRE(scheduler_->ActiveLcmBlocks() == 7);
    auto queued = MakeRequestSpec("queued", /*num_pages=*/1, /*start=*/100);
    queued.max_new_tokens = 1;
    Submit(queued);
    for (const bool allow_prefill : {false, true}) {
        auto plan = Plan(allow_prefill);
        CHECK_FALSE(InBatch(Batch(plan), "queued"));
        CHECK(plan.aborts.empty());
        CHECK(scheduler_->RetractedSize() == 0u);
    }
    // The ordinary recovery policy can retract the grower for the newcomer;
    // neither a closed window nor a pressure-held admission may use it.
    auto plan = PlanOnce();
    CHECK(InBatch(Batch(plan), "queued"));
    CHECK(scheduler_->RetractedSize() == 1u);
}

}  // namespace
}  // namespace tokenspeed::test
