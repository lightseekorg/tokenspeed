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

// End-to-end scenario tests for cache retraction, readmission, retraction
// headroom, prefill/decode yield capacity, cache progress, and junction cuts.

#include "parameterized_test.h"
#include <array>
#include "cache_scenarios_test_fixture.h"

#include <map>
#include <set>
#include <stdexcept>
#include <tuple>

namespace tokenspeed::test {

// ---------------------------------------------------------------------------
// Cache retract: a blocked round picks the decoding request that frees the
// most and has streamed least, releases every page and suspends it with its
// image; the restore continues it where it stopped. Accepted request lengths
// must obey Scheduler::MaxSingleRequestTokens().
// ---------------------------------------------------------------------------
class RetractSuite : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.prefix_granularity = 2;
        // 15 physical pages -> 14 usable: "a" (3-page prompt) charges
        // 2*ceil(7/2) = 8 and "b" (2-page prompt) 2*ceil(5/2) = 6 = the pool.
        cfg.device_allocator.total_pages = 15;
        cfg.host_allocator.total_pages = 16;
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

    // Drives "a" (6-token prompt) and "b" (4-token prompt) into the exact-fit
    // capacity block that retracts "a".
    // Post: "a" Retracted with 9 tokens (8 computed), "b" Decoding with 7
    // tokens, free = 8; a's image store rides retract_round_.
    void DriveToRetractOfA() {
        REQUIRE(scheduler_->AvailableLcmBlocks() == 14);
        Submit(MakeRequestSpec("a", /*num_pages=*/3));
        Submit(MakeRequestSpec("b", /*num_pages=*/2, /*start=*/101));

        ExecutionPlan prefill = PlanOnce();
        const ForwardBatch* prefill_op = FindForwardBatch(prefill);
        REQUIRE(prefill_op != nullptr);
        REQUIRE(prefill_op->request_ids.size() == 2u);
        REQUIRE(scheduler_->AvailableLcmBlocks() == 0);
        SendForwardDone("a", {42});
        SendForwardDone("b", {142});

        // Both decode transitions consume their reservations: free 0.
        ExecutionPlan decode = PlanOnce();
        const ForwardBatch* decode_op = FindForwardBatch(decode);
        REQUIRE(decode_op != nullptr);
        REQUIRE(decode_op->request_ids.size() == 2u);
        REQUIRE(scheduler_->AvailableLcmBlocks() == 0);
        SendForwardDone("a", {43});   // 8 tokens = a's capacity
        SendForwardDone("b", {143});  // 6 tokens = b's capacity

        // Both next steps still fit their tail pages (0 fresh blocks).
        ExecutionPlan tail_round = PlanOnce();
        const ForwardBatch* tail_op = FindForwardBatch(tail_round);
        REQUIRE(tail_op != nullptr);
        REQUIRE(tail_op->request_ids.size() == 2u);
        SendForwardDone("a", {44});   // 9 tokens: past capacity
        SendForwardDone("b", {144});  // 7 tokens: past capacity

        // The first fully blocked round retracts "a" (4 pages x 2 groups free
        // 8 blocks against b's 6) and, a being the blocker itself, grants a
        // page pair to the other blocked decode, b, in the same round.
        retract_round_ = PlanOnce();
        const ForwardBatch* retract_op = FindForwardBatch(retract_round_);
        REQUIRE(retract_op != nullptr);
        REQUIRE(retract_op->request_ids == std::vector<std::string>{"b"});
        {
            INFO("a's 4 pages x 2 groups return; b takes a pair");
            REQUIRE(scheduler_->AvailableLcmBlocks() == 8 - 2);
        }
        {
            INFO("a is suspended with its image");
            REQUIRE(scheduler_->WaitingSize() == 1u);
        }
        REQUIRE(scheduler_->DecodingSize() == 1u);
        REQUIRE(FindSnapshotStore(retract_round_) != nullptr);
        SendForwardDone("b", {145});  // 8 tokens; b is quiescent again
    }

    ExecutionPlan retract_round_;
};

TEST_CASE_METHOD(scheduler_test::Prepared<RetractSuite>,
                 "RetractSuite.DecodingVictimResumesDecodingWithTheSameTokens") {
    DriveToRetractOfA();
    CHECK(scheduler_->RequestTokenSize("a") == 9);
    {
        INFO("8 computed tokens = 4 pages x 2 groups imaged");
        CHECK(scheduler_->SnapshotPoolFreeBlocks() == 14 - 8);
    }

    // The survivor proceeds on the freed pages while a waits; its image is
    // acknowledged meanwhile.
    ExecutionPlan resumed = PlanOnce();
    const ForwardBatch* resumed_op = FindForwardBatch(resumed);
    REQUIRE(resumed_op != nullptr);
    REQUIRE(resumed_op->request_ids == std::vector<std::string>{"b"});
    AckImageStores(retract_round_);
    SendForwardDone("b", {146});
    SendFinish("b");

    // b reaped -> a is restored: no forward, one restore op for its 8 pages
    // plus the decode slot it needs next.
    ExecutionPlan readmit = PlanOnce();
    REQUIRE(FindForwardBatch(readmit)->request_ids.empty());
    const SnapshotRestoreBatch* restore = FindRestore(readmit);
    REQUIRE(restore != nullptr);
    REQUIRE(restore->request_ids == std::vector<std::string>{"a"});
    CHECK(restore->src_pages.at(0).size() == 8u);
    {
        INFO("4 imaged pages + 1 decode slot, per group");
        CHECK(scheduler_->AvailableLcmBlocks() == 14 - 10);
    }
    AckRestores(readmit);
    CHECK(scheduler_->SnapshotPoolFreeBlocks() == 14);

    ExecutionPlan decode = PlanOnce();
    const ForwardBatch* decode_op = FindForwardBatch(decode);
    REQUIRE(decode_op != nullptr);
    REQUIRE(decode_op->request_ids == std::vector<std::string>{"a"});
    {
        INFO("a decoding victim resumes with a decode step");
        CHECK(decode_op->NumExtends() == 0u);
    }
    {
        INFO("the prompt window is not rebased");
        CHECK(decode_op->prefill_lengths.at(0) == 6);
    }
    CHECK(decode_op->input_lengths.at(0) == 1);
    {
        INFO("the first decode after a restore carries its input: the new slot holds no in-flight capture");
        CHECK(decode_op->decode_input_ids.at(0) == 44);
    }
    SendForwardDone("a", {45});
    ExecutionPlan second = PlanOnce();
    const ForwardBatch* second_op = FindForwardBatch(second);
    REQUIRE(second_op != nullptr);
    REQUIRE(second_op->request_ids == std::vector<std::string>{"a"});
    {
        INFO("from then on the fused decode reads its own capture");
        CHECK(second_op->decode_input_ids.at(0) == -1);
    }
    SendForwardDone("a", {46});
    SendFinish("a");
    PlanOnce();
    {
        INFO("pool balances after the full retract cycle");
        CHECK(scheduler_->AvailableLcmBlocks() == 14);
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<RetractSuite>,
                 "RetractSuite.ARestoreWaitsForBothStoreAcksAndNeverRunsAPrefill") {
    DriveToRetractOfA();
    SendFinish("b");
    REQUIRE(scheduler_->AvailableLcmBlocks() == 14);

    // The pool is free, but a's image has not landed: no restore yet, and no
    // prefill of a's tokens either.
    for (int round = 0; round < 3; ++round) {
        ExecutionPlan waiting = PlanOnce();
        CHECK(FindForwardBatch(waiting)->request_ids.empty());
        {
            INFO("round " << round);
            CHECK(FindRestore(waiting) == nullptr);
        }
        CHECK(scheduler_->WaitingSize() == 1u);
    }
    AckImageStores(retract_round_);
    ExecutionPlan readmit = PlanOnce();
    REQUIRE(FindRestore(readmit) != nullptr);
    CHECK(FindForwardBatch(readmit)->request_ids.empty());
}

TEST_CASE_METHOD(scheduler_test::Prepared<RetractSuite>,
                 "RetractSuite.AFlushIsRefusedWhileARequestIsSuspendedWithASnapshotOnlyImage") {
    // Without a Host cache the whole image rides the snapshot pool, which no
    // prefix index sees: once the stores are acknowledged and the survivor
    // is gone, nothing is in flight and no cached block is pinned -- only the
    // suspended request itself stands between a flush and KV that would be
    // restored under new weights.
    DriveToRetractOfA();
    AckImageStores(retract_round_);
    SendFinish("b");
    REQUIRE(scheduler_->RetractedSize() == 1u);
    {
        INFO("no Host cache: the image is visible through no pin");
        REQUIRE(scheduler_->HostPoolPinnedBlocks() == 0);
    }
    CHECK_FALSE(scheduler_->CanClearCache());
    CHECK_FALSE(scheduler_->ClearCache());
    CHECK_FALSE(scheduler_->ClearL1Cache());

    // Restoring counts as suspended too: the image is still the request's KV.
    ExecutionPlan readmit = PlanOnce();
    REQUIRE(FindRestore(readmit) != nullptr);
    CHECK_FALSE(scheduler_->CanClearCache());
    AckRestores(readmit);
    REQUIRE(scheduler_->RetractedSize() == 0u);

    // With the request resumed and then finished, the flush goes through.
    SendFinish("a");
    PlanOnce();
    CHECK(scheduler_->CanClearCache());
    CHECK(scheduler_->ClearCache());
}

TEST_CASE_METHOD(scheduler_test::Prepared<RetractSuite>, "RetractSuite.AbortWhileRetractedReleasesTheImage") {
    DriveToRetractOfA();
    CHECK(scheduler_->SnapshotPoolFreeBlocks() == 14 - 8);
    SendAbortEvent("a");
    CHECK(scheduler_->WaitingSize() == 0u);
    {
        INFO("the in-flight store still pins its destinations");
        CHECK(scheduler_->SnapshotPoolFreeBlocks() == 14 - 8);
    }
    AckImageStores(retract_round_);
    {
        INFO("the ACK of an aborted victim's store frees the pool");
        CHECK(scheduler_->SnapshotPoolFreeBlocks() == 14);
    }
    {
        INFO("an aborted victim is never restored");
        CHECK(FindRestore(PlanOnce()) == nullptr);
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<RetractSuite>,
                 "RetractSuite.AbortWhileRestoringFreesPagesOnceTheCopyIsAcknowledged") {
    DriveToRetractOfA();
    AckImageStores(retract_round_);
    SendFinish("b");
    ExecutionPlan readmit = PlanOnce();
    REQUIRE(FindRestore(readmit) != nullptr);
    REQUIRE(scheduler_->AvailableLcmBlocks() == 14 - 10);

    SendAbortEvent("a");
    CHECK(scheduler_->WaitingSize() == 0u);
    // The copy may still be writing the pages: the op pins both ends until
    // its ACK, so the pages are not re-granted meanwhile.
    {
        INFO("the decode slot freed; the 8 copy destinations are pinned");
        CHECK(scheduler_->AvailableLcmBlocks() == 14 - 8);
    }
    CHECK(scheduler_->SnapshotPoolFreeBlocks() == 14 - 8);
    AckRestores(readmit);
    CHECK(scheduler_->AvailableLcmBlocks() == 14);
    CHECK(scheduler_->SnapshotPoolFreeBlocks() == 14);
    PlanOnce();
    CHECK(scheduler_->WaitingSize() == 0u);
}

// The slot-state blob slot and the request-pool row an image op uses belong
// to the op until its ACK, whatever the request does meanwhile: one blob
// slot and two request rows, so a held slot or row is observable.
class SlotPinSuite : public RetractSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = RetractSuite::MakeConfig();
        cfg.max_batch_size = 2;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.max_retracted_requests = 1;
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<SlotPinSuite>,
                 "SlotPinSuite.AnAbortWhileRestoringKeepsTheRowAndSlotUntilTheAck") {
    DriveToRetractOfA();
    AckImageStores(retract_round_);
    SendFinish("b");
    const ExecutionPlan readmit = PlanOnce();
    const SnapshotRestoreBatch* restore = FindRestore(readmit);
    REQUIRE(restore != nullptr);
    const std::int32_t restored_row = restore->request_pool_indices.at(0);
    {
        INFO("the one blob slot");
        REQUIRE(restore->snapshot_slots.at(0) == 1);
    }

    // The client gives up while the import is still writing row and slot:
    // both stay with the op. A newcomer takes the other row; a second one
    // finds none until the ACK.
    const std::int32_t device_free_restoring = scheduler_->AvailableLcmBlocks();
    SendAbortEvent("a");
    CHECK(scheduler_->WaitingSize() == 0u);
    {
        INFO("the image's pool blocks are the copy's sources");
        CHECK(scheduler_->SnapshotPoolFreeBlocks() == 14 - 8);
    }
    {
        INFO("only the decode slots return now; the 8 copy destinations stay pinned");
        CHECK(scheduler_->AvailableLcmBlocks() == device_free_restoring + 2);
    }
    Submit(MakeRequestSpec("c", /*num_pages=*/1, /*start=*/201));
    const ExecutionPlan admit_c = PlanOnce();
    const ForwardBatch* c_op = FindForwardBatch(admit_c);
    REQUIRE(c_op != nullptr);
    REQUIRE(c_op->request_ids == std::vector<std::string>{"c"});
    {
        INFO("the row being imported into is not re-granted");
        CHECK(c_op->request_pool_indices.at(0) != restored_row);
    }
    SendForwardDone("c", {207});
    Submit(MakeRequestSpec("d", /*num_pages=*/1, /*start=*/301));
    const ExecutionPlan no_row = PlanOnce();
    {
        INFO("d waits for a row");
        CHECK(FindForwardBatch(no_row)->request_ids == std::vector<std::string>{"c"});
    }
    SendForwardDone("c", {208});

    AckRestores(readmit);
    const ExecutionPlan admit_d = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(admit_d);
    REQUIRE(batch != nullptr);
    const auto d_row = std::ranges::find(batch->request_ids, "d");
    {
        INFO("the ACK returned the row");
        REQUIRE(d_row != batch->request_ids.end());
    }
    CHECK(batch->request_pool_indices.at(static_cast<std::size_t>(std::distance(batch->request_ids.begin(), d_row))) ==
          restored_row);
    {
        INFO("the image is gone with the ACK");
        CHECK(scheduler_->SnapshotPoolFreeBlocks() == 14);
    }
}

class SlotPinKnobSuite : public SlotPinSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = SlotPinSuite::MakeConfig();
        cfg.debug_force_retraction_interval = 5;  // plan 5 strikes right after DriveToRetractOfA's plan 4
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<SlotPinKnobSuite>,
                 "SlotPinKnobSuite.AnAbortWhileRetractedKeepsTheBlobSlotUntilTheStoreAck") {
    DriveToRetractOfA();  // a is Retracted on the one blob slot; its tail store is in flight
    SendAbortEvent("a");
    CHECK(scheduler_->RetractedSize() == 0u);

    // Plan 5: the knob arms b, but the slot is still the in-flight store's,
    // so the forced retraction is refused and b decodes on.
    const ExecutionPlan p5 = PlanOnce();
    {
        INFO("no blob slot: the export into it has not been acknowledged");
        CHECK(scheduler_->RetractedSize() == 0u);
    }
    CHECK(FindSnapshotStore(p5) == nullptr);
    {
        INFO("a forced retraction refused before its publication aborts nobody");
        CHECK(p5.aborts.empty());
    }
    REQUIRE(FindForwardBatch(p5)->request_ids == std::vector<std::string>{"b"});
    SendForwardDone("b", {146});

    // The ACK returns the slot; the knob's next strike retracts b onto it.
    AckImageStores(retract_round_);
    for (int plan = 6; plan < 10; ++plan) {
        const ExecutionPlan decode = PlanOnce();
        REQUIRE(FindForwardBatch(decode)->request_ids == std::vector<std::string>{"b"});
        SendForwardDone("b", {140 + plan});
    }
    const ExecutionPlan p10 = PlanOnce();
    CHECK(scheduler_->RetractedSize() == 1u);
    const SnapshotStoreBatch* store = FindSnapshotStore(p10);
    REQUIRE(store != nullptr);
    CHECK(store->request_ids == std::vector<std::string>{"b"});
    {
        INFO("the slot the aborted image held");
        CHECK(store->snapshot_slots.at(0) == 1);
    }
}

// The host side is finite: when no candidate's image fits the snapshot pool
// (or no blob slot is free), the capacity retraction aborts the newest
// retractable resident instead of imaging anyone -- its pages free in the
// same round and the blocked grant proceeds. RetractSuite's pool arithmetic:
// "a" (3-page prompt, decoding at 9 tokens) images 4 pages x 2 groups = 8
// blocks, "b" (2-page prompt, at 7 tokens) 3 x 2 = 6.
class ImageDoesNotFitSuite : public RetractSuite {
protected:
    virtual std::int32_t SnapshotPoolBlocks() const = 0;

    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = RetractSuite::MakeConfig();
        cfg.snapshot_allocator.total_pages = SnapshotPoolBlocks() + 1;
        // The null page alone takes no blob slots (Validate ties the two).
        cfg.max_retracted_requests = SnapshotPoolBlocks() == 0 ? 0 : cfg.max_batch_size;
        return cfg;
    }

    // Both residents decode to the exact-fit capacity block (RetractSuite's
    // DriveToRetractOfA up to the blocked round), without asserting who gives
    // way. Post: a at 9 tokens and b at 7, both quiescent, the pool full.
    void DriveToTheBlockedRound() {
        Submit(MakeRequestSpec("a", /*num_pages=*/3));
        Submit(MakeRequestSpec("b", /*num_pages=*/2, /*start=*/101));
        PlanOnce();
        SendForwardDone("a", {42});
        SendForwardDone("b", {142});
        PlanOnce();
        SendForwardDone("a", {43});
        SendForwardDone("b", {143});
        PlanOnce();
        SendForwardDone("a", {44});
        SendForwardDone("b", {144});
        REQUIRE(scheduler_->AvailableLcmBlocks() == 0);
    }
};

// Six pool blocks: b's image fits, a's does not.
class SmallerCandidateFitsSuite : public ImageDoesNotFitSuite {
protected:
    std::int32_t SnapshotPoolBlocks() const override { return 6; }
};

// One pool block: no image fits.
class NoImageFitsSuite : public ImageDoesNotFitSuite {
protected:
    std::int32_t SnapshotPoolBlocks() const override { return 1; }
};

TEST_CASE_METHOD(scheduler_test::Prepared<SmallerCandidateFitsSuite>,
                 "SmallerCandidateFitsSuite.ACandidateWhoseImageFitsIsRetractedInsteadOfAbortingTheNewest") {
    DriveToTheBlockedRound();
    // The victim policy would take a (8 releasable blocks against b's 6),
    // but a's image does not fit the six-block pool and b's does: b is
    // retracted, nobody is aborted, and a's blocked decode gets b's pages.
    const ExecutionPlan round = PlanOnce();
    CHECK(round.aborts.empty());
    CHECK(scheduler_->RetractedSize() == 1u);
    {
        INFO("b is the one suspended");
        CHECK(scheduler_->RequestTokenSize("b") == 7);
    }
    const SnapshotStoreBatch* store = FindSnapshotStore(round);
    REQUIRE(store != nullptr);
    CHECK(store->request_ids == std::vector<std::string>{"b"});
    {
        INFO("b's six blocks fill the pool exactly");
        CHECK(scheduler_->SnapshotPoolFreeBlocks() == 0);
    }
    const ForwardBatch* granted = FindForwardBatch(round);
    REQUIRE(granted != nullptr);
    {
        INFO("the blocked decode runs on b's pages");
        CHECK(granted->request_ids == std::vector<std::string>{"a"});
    }
    CHECK(scheduler_->DecodingSize() == 1u);
}

TEST_CASE_METHOD(scheduler_test::Prepared<NoImageFitsSuite>,
                 "NoImageFitsSuite.WhenNoImageFitsTheNewestResidentIsAbortedAndTheGrantProceeds") {
    DriveToTheBlockedRound();
    // Neither image fits one pool block: the newest resident, b, is aborted
    // in this very round -- recorded on the plan for the runtime, its pages
    // granted to a's blocked decode -- and nothing is imaged.
    const ExecutionPlan round = PlanOnce();
    REQUIRE(round.aborts.size() == 1u);
    CHECK(round.aborts.front().request_id == "b");
    CHECK(round.aborts.front().reason == AbortReason::kImageDoesNotFit);
    {
        INFO(round.aborts.front().detail);
        CHECK(round.aborts.front().detail.find("--retraction-snapshot-host-gb") != std::string::npos);
    }
    CHECK(scheduler_->RetractedSize() == 0u);
    CHECK(FindSnapshotStore(round) == nullptr);
    CHECK(ExtractCacheOps(round).empty());
    CHECK(scheduler_->SnapshotPoolFreeBlocks() == 1);
    const ForwardBatch* granted = FindForwardBatch(round);
    REQUIRE(granted != nullptr);
    {
        INFO("the grant proceeds as after a retraction");
        CHECK(granted->request_ids == std::vector<std::string>{"a"});
    }
    CHECK(scheduler_->DecodingSize() == 1u);
    CHECK(scheduler_->WaitingSize() == 0u);

    // A late client abort for the same id is harmless, and the next plan
    // reaps the finished request.
    SendAbortEvent("b");
    SendForwardDone("a", {45});
    PlanOnce();
    {
        INFO("b is gone once the plan reaped it");
        CHECK(scheduler_->RequestTokenSize("b") == -1);
    }
    SendForwardDone("a", {46});
    SendFinish("a");
    PlanOnce();
    {
        INFO("the pool balances after the abort");
        CHECK(scheduler_->AvailableLcmBlocks() == 14);
    }
}

// With Host L2 the published pages leave the pool to the tail alone. A
// decode victim that completed a prefix page since its last admission has
// not hashed it yet; the retraction publishes it first and sends it to L2, so
// the fit probe must not count it against the pool.
class L2TailOnlyPoolSuite : public ImageDoesNotFitSuite {
protected:
    std::int32_t SnapshotPoolBlocks() const override { return 1; }

    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = ImageDoesNotFitSuite::MakeConfig();
        cfg.disable_l2_cache = false;
        // The prompts' pages are published, and so written through, only with
        // prefix caching.
        cfg.disable_prefix_cache = false;
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<L2TailOnlyPoolSuite>,
                 "L2TailOnlyPoolSuite.AnUnhashedCompletedPageRidesL2AndTheVictimIsRetractedNotAborted") {
    // The prefill publication streams the prompt pages to Host (pinned
    // stores); acknowledge them as they appear so the blocked round may
    // retract.
    Submit(MakeRequestSpec("a", /*num_pages=*/3));
    Submit(MakeRequestSpec("b", /*num_pages=*/2, /*start=*/101));
    AckWriteBacks(PlanOnce());
    SendForwardDone("a", {42});
    SendForwardDone("b", {142});
    AckWriteBacks(PlanOnce());
    SendForwardDone("a", {43});
    SendForwardDone("b", {143});
    AckWriteBacks(PlanOnce());
    SendForwardDone("a", {44});
    SendForwardDone("b", {144});
    REQUIRE(scheduler_->AvailableLcmBlocks() == 0);

    // a = [1..6 42 43 44]: 8 computed tokens, four whole pages; page 3
    // ([43 44]) completed since a's last admission and is unhashed. All four
    // ride L2 once published, so the one-block pool holds a's (empty) tail:
    // a is imaged, not aborted.
    const ExecutionPlan round = PlanOnce();
    {
        INFO("nothing is aborted while an image fits");
        CHECK(round.aborts.empty());
    }
    CHECK(scheduler_->RetractedSize() == 1u);
    {
        INFO("a, the ranked victim, is the one suspended");
        CHECK(scheduler_->RequestTokenSize("a") == 9);
    }
    const SnapshotStoreBatch* store = FindSnapshotStore(round);
    REQUIRE(store != nullptr);
    CHECK(store->request_ids == std::vector<std::string>{"a"});
    {
        INFO("no tail: the pool holds only the blob");
        CHECK(store->src_pages.at(0).empty());
    }
    const auto write_backs = ExtractCacheOpsOfKind<WriteBackBatch>(round);
    {
        INFO("the unhashed page goes to Host with the L2 leg");
        REQUIRE_FALSE(write_backs.empty());
    }
    const ForwardBatch* granted = FindForwardBatch(round);
    REQUIRE(granted != nullptr);
    {
        INFO("the blocked decode runs on a's pages");
        CHECK(granted->request_ids == std::vector<std::string>{"b"});
    }
}

// The probe plans the L2 leg as the retraction places it, so a published
// page the Host cannot take counts against the pool, and a candidate whose
// pool cannot hold those pages fails the probe -- before anything is acquired
// or evicted for it -- under write-through as under write-back. One usable
// Host block: neither a's eight published blocks nor b's six fit beside the
// one-block pool.
class L2LegFallbackSuite : public L2TailOnlyPoolSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = L2TailOnlyPoolSuite::MakeConfig();
        cfg.host_allocator.total_pages = 2;  // one usable Host block: the L2 leg cannot hold a prefix
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<L2LegFallbackSuite>,
                 "L2LegFallbackSuite.WhenNoL2LegFitsTheAbortNamesTheHostSize") {
    Submit(MakeRequestSpec("a", /*num_pages=*/3));
    Submit(MakeRequestSpec("b", /*num_pages=*/2, /*start=*/101));
    AckWriteBacks(PlanOnce());
    SendForwardDone("a", {42});
    SendForwardDone("b", {142});
    AckWriteBacks(PlanOnce());
    SendForwardDone("a", {43});
    SendForwardDone("b", {143});
    AckWriteBacks(PlanOnce());
    SendForwardDone("a", {44});
    SendForwardDone("b", {144});
    REQUIRE(scheduler_->AvailableLcmBlocks() == 0);
    const std::int32_t host_cached = scheduler_->HostPoolCachedBlocks();
    {
        INFO("the prompts' write-through filled the one Host block");
        REQUIRE(host_cached == 1);
    }

    // Neither image fits, so the newest resident, b, is aborted -- not a,
    // the victim the policy ranks first -- and the abort names the Host's
    // size; the Host is as it was.
    const ExecutionPlan round = PlanOnce();
    REQUIRE(round.aborts.size() == 1u);
    CHECK(round.aborts.front().request_id == "b");
    CHECK(round.aborts.front().reason == AbortReason::kImageDoesNotFit);
    const std::string& detail = round.aborts.front().detail;
    {
        INFO(detail);
        CHECK(detail.find("--kvstore-size") != std::string::npos);
    }
    {
        INFO(detail);
        CHECK(detail.find("num_host_pages=2") != std::string::npos);
    }
    CHECK(scheduler_->RetractedSize() == 0u);
    CHECK(FindSnapshotStore(round) == nullptr);
    const ForwardBatch* granted = FindForwardBatch(round);
    REQUIRE(granted != nullptr);
    CHECK(granted->request_ids == std::vector<std::string>{"a"});
    CHECK(scheduler_->HostPoolCachedBlocks() == host_cached);
    const HostCacheStats stats = scheduler_->GetHostCacheStats();
    {
        INFO("nothing was evicted for either probe");
        CHECK(stats.host_evictions.lru.blocks == 0u);
    }
    CHECK(stats.retraction_stores.ops == 0u);
    CHECK(stats.retraction_stores.snapshot_fallback == 0u);
    CHECK(stats.retraction_stores.image_refused == 0u);
}

// Seven Host pages: the write-through fills six usable Host blocks with a's
// prompt pages, which a's own image would pin, so a's last completed page
// finds no Host block and its two blocks do not fit the one-block pool. b's
// six published blocks take the Host blocks a's prompt pages leave.
class L2LegOfTheSecondCandidateFitsSuite : public L2LegFallbackSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = L2LegFallbackSuite::MakeConfig();
        cfg.host_allocator.total_pages = 7;
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<L2LegOfTheSecondCandidateFitsSuite>,
                 "L2LegOfTheSecondCandidateFitsSuite.TheVictimRuleSkipsACandidateWhoseL2LegTheHostCannotHold") {
    Submit(MakeRequestSpec("a", /*num_pages=*/3));
    Submit(MakeRequestSpec("b", /*num_pages=*/2, /*start=*/101));
    AckWriteBacks(PlanOnce());
    SendForwardDone("a", {42});
    SendForwardDone("b", {142});
    AckWriteBacks(PlanOnce());
    SendForwardDone("a", {43});
    SendForwardDone("b", {143});
    AckWriteBacks(PlanOnce());
    SendForwardDone("a", {44});
    SendForwardDone("b", {144});
    REQUIRE(scheduler_->AvailableLcmBlocks() == 0);
    REQUIRE(scheduler_->HostPoolCachedBlocks() == 6);
    REQUIRE(scheduler_->HostPoolFreeBlocks() == 0);

    // a ranks first but its L2 leg does not fit: b is retracted instead,
    // nobody is aborted, and a's blocked decode runs on b's pages.
    const ExecutionPlan round = PlanOnce();
    CHECK(round.aborts.empty());
    CHECK(scheduler_->RetractedSize() == 1u);
    const SnapshotStoreBatch* store = FindSnapshotStore(round);
    REQUIRE(store != nullptr);
    CHECK(store->request_ids == std::vector<std::string>{"b"});
    const ForwardBatch* granted = FindForwardBatch(round);
    REQUIRE(granted != nullptr);
    CHECK(granted->request_ids == std::vector<std::string>{"a"});
    const HostCacheStats stats = scheduler_->GetHostCacheStats();
    {
        INFO("b's three pages in both groups");
        CHECK(stats.retraction_stores.blocks == (std::vector<std::uint64_t>{3, 3}));
    }
    CHECK(stats.retraction_stores.snapshot_fallback == 0u);
    CHECK(stats.retraction_stores.image_refused == 0u);
    // Write-through places the leg block by block: a's prompt pages, still
    // on the Device, leave the Host as lru, where segments would count them
    // as duplicates.
    CHECK(stats.host_evictions.lru.blocks == 6u);
    CHECK(stats.host_evictions.duplicate.blocks == 0u);
}

// The knob's victim takes the same probe, which plans the L2 leg: a victim
// whose published pages the Host cannot take beside a too small pool is
// refused before the retraction publishes anything, so it runs on.
class ForcedL2LegFallbackSuite : public L2LegFallbackSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = L2LegFallbackSuite::MakeConfig();
        cfg.debug_force_retraction_interval = 3;
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<ForcedL2LegFallbackSuite>,
                 "ForcedL2LegFallbackSuite.AForcedVictimWhoseL2LegTheHostCannotTakeRunsOnWithNothingPublished") {
    Submit(MakeRequestSpec("a", /*num_pages=*/2));
    AckWriteBacks(PlanOnce());  // plan 1: prefill
    SendForwardDone("a", {42});
    AckWriteBacks(PlanOnce());  // plan 2: the first decode
    SendForwardDone("a", {43});

    // Plan 3 arms a = [1 2 3 4 42 43], quiescent: 5 computed tokens, the
    // partial page [42]. Of its six published blocks at most one gets a Host
    // block and the rest do not fit a pool of one block: the probe refuses
    // a, nothing is published, and a decodes on.
    const ExecutionPlan forced = PlanOnce();
    CHECK(forced.aborts.empty());
    CHECK(scheduler_->RetractedSize() == 0u);
    CHECK(FindSnapshotStore(forced) == nullptr);
    {
        INFO("the partial page is not published");
        CHECK(scheduler_->TailEntries() == 0u);
    }
    {
        INFO("a keeps its pages and runs");
        REQUIRE(FindForwardBatch(forced)->request_ids == std::vector<std::string>{"a"});
    }
    {
        INFO("nothing was evicted for the probe");
        CHECK(scheduler_->GetHostCacheStats().host_evictions.lru.blocks == 0u);
    }
    SendForwardDone("a", {44});

    // Plan 4 publishes the page [42 43] a completed on its own block.
    const ExecutionPlan next = PlanOnce();
    REQUIRE(FindForwardBatch(next)->request_ids == std::vector<std::string>{"a"});
    AckWriteBacks(next);
    SendForwardDone("a", {45});
    SendFinish("a");
    AckWriteBacks(PlanOnce());
    CHECK(scheduler_->AvailableLcmBlocks() == 14);
}

// The null page alone: the engine never images, and says so.
class NoPoolSuite : public ImageDoesNotFitSuite {
protected:
    std::int32_t SnapshotPoolBlocks() const override { return 0; }
};

TEST_CASE_METHOD(scheduler_test::Prepared<NoPoolSuite>,
                 "NoPoolSuite.WithoutAPoolACapacityBlockAbortsAndNamesThePoolKnobNotTheSlots") {
    REQUIRE_FALSE(Config().HasSnapshotPool());
    REQUIRE(Config().max_retracted_requests == 0);
    DriveToTheBlockedRound();
    const ExecutionPlan round = PlanOnce();
    REQUIRE(round.aborts.size() == 1u);
    CHECK(round.aborts.front().request_id == "b");
    CHECK(round.aborts.front().reason == AbortReason::kImageDoesNotFit);
    const std::string& detail = round.aborts.front().detail;
    {
        INFO(detail);
        CHECK(detail.find("--retraction-snapshot-ratio") != std::string::npos);
    }
    {
        INFO(detail);
        CHECK(detail.find("--retraction-snapshot-host-gb") != std::string::npos);
    }
    {
        INFO("slots are not the shortfall when no pool exists: " << detail);
        CHECK(detail.find("--retraction-snapshot-max-requests") == std::string::npos);
    }
    CHECK(scheduler_->RetractedSize() == 0u);
    const ForwardBatch* granted = FindForwardBatch(round);
    REQUIRE(granted != nullptr);
    CHECK(granted->request_ids == std::vector<std::string>{"a"});
}

TEST_CASE_METHOD(scheduler_test::Prepared<NoImageFitsSuite>,
                 "NoImageFitsSuite.TheDebugKnobLeavesAVictimItCannotImageRunningWithNothingPublished") {
    // Forced retraction is not capacity pressure: a victim it cannot image
    // keeps running. The knob probes the image before the retraction
    // publishes anything: that publication would register a's partial page
    // as a tail on the block a writes next, and the page's own publication
    // would later find that block under the tail's key.
    config_.debug_force_retraction_interval = 3;
    scheduler_ = std::make_unique<Scheduler>(WithHostPackingFromDevice(config_));
    Submit(MakeRequestSpec("a", /*num_pages=*/2));
    PlanOnce();  // plan 1: prefill
    SendForwardDone("a", {42});
    PlanOnce();  // plan 2: the first decode
    SendForwardDone("a", {43});

    // Plan 3 arms a = [1 2 3 4 42 43], quiescent: 5 computed tokens, the
    // partial page [42]. Its 3 pages x 2 groups do not fit one pool block.
    const ExecutionPlan forced = PlanOnce();
    CHECK(forced.aborts.empty());
    CHECK(scheduler_->RetractedSize() == 0u);
    CHECK(FindSnapshotStore(forced) == nullptr);
    {
        INFO("the partial page is not published");
        CHECK(scheduler_->TailEntries() == 0u);
    }
    {
        INFO("a keeps its pages and runs");
        REQUIRE(FindForwardBatch(forced)->request_ids == std::vector<std::string>{"a"});
    }
    SendForwardDone("a", {44});

    // Plan 4 publishes the page [42 43] a completed on its own block.
    REQUIRE(FindForwardBatch(PlanOnce())->request_ids == std::vector<std::string>{"a"});
    SendForwardDone("a", {45});
    SendFinish("a");
    PlanOnce();
    CHECK(scheduler_->AvailableLcmBlocks() == 14);
}

// Head-of-line among readmissions: a 60K-token image that does not fit must
// not seal the queue while a 2K image behind it would. 1024-token pages, 64
// usable Device blocks, one full-attention group; the debug knob retracts
// the oldest quiescent decode every third plan.
class ReadmissionScanSuite : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.prefix_granularity = 1024;
        cfg.device_allocator.total_pages = 65;
        cfg.host_allocator.total_pages = 0;
        cfg.max_scheduled_tokens = 65536;  // every prompt is one chunk
        cfg.max_batch_size = 8;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.disable_l2_cache = true;
        cfg.disable_prefix_cache = true;
        cfg.cache_groups = {
            MakeGroup("full", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kFull)};
        SetTestSnapshotPool(cfg);
        cfg.debug_force_retraction_interval = 3;
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<ReadmissionScanSuite>,
                 "ReadmissionScanSuite.ASmallerLandedImageRestoresBehindALargeOneThatDoesNotFit") {
    // big: 60 pages (61440 tokens) -> 61 blocks with its decode slot; small:
    // 2 pages -> 3 blocks. Together exactly the pool.
    Submit(MakeRequestSpec("big", /*num_pages=*/60));
    Submit(MakeRequestSpec("small", /*num_pages=*/2, /*start=*/70001));
    const ExecutionPlan p1 = PlanOnce();
    REQUIRE(FindForwardBatch(p1)->request_ids == (std::vector<std::string>{"big", "small"}));
    REQUIRE(scheduler_->AvailableLcmBlocks() == 0);
    SendForwardDone("big", {7});
    SendForwardDone("small", {8});
    const ExecutionPlan p2 = PlanOnce();  // first decodes
    REQUIRE(FindForwardBatch(p2)->request_ids.size() == 2u);
    SendForwardDone("big", {7});
    SendForwardDone("small", {8});

    // Plan 3: the knob retracts big (the oldest decode); small decodes on.
    const ExecutionPlan p3 = PlanOnce();
    REQUIRE(scheduler_->RetractedSize() == 1u);
    REQUIRE(FindSnapshotStore(p3) != nullptr);
    REQUIRE(FindSnapshotStore(p3)->request_ids == std::vector<std::string>{"big"});
    REQUIRE(FindForwardBatch(p3)->request_ids == std::vector<std::string>{"small"});
    SendForwardDone("small", {8});
    for (const ExecutionPlan& plan : {PlanOnce(), PlanOnce()}) {  // plans 4 and 5
        REQUIRE(FindForwardBatch(plan)->request_ids == std::vector<std::string>{"small"});
        SendForwardDone("small", {8});
    }

    // Plan 6: the knob retracts small too; filler (58 pages -> 59 blocks) is
    // admitted on the freed pool while neither image has landed. Five blocks
    // stay free: room for small's 3-block image, not for big's 61.
    Submit(MakeRequestSpec("filler", /*num_pages=*/58, /*start=*/80001));
    const ExecutionPlan p6 = PlanOnce();
    REQUIRE(scheduler_->RetractedSize() == 2u);
    REQUIRE(FindSnapshotStore(p6) != nullptr);
    REQUIRE(FindSnapshotStore(p6)->request_ids == std::vector<std::string>{"small"});
    REQUIRE(FindForwardBatch(p6)->request_ids == std::vector<std::string>{"filler"});
    REQUIRE(scheduler_->AvailableLcmBlocks() == 5);
    AckImageStores(p3);
    AckImageStores(p6);
    SendForwardDone("filler", {9});

    // Plan 7: big ranks first (oldest epoch) and does not fit; the scan goes
    // on to small, which does. big's wait still seals new prompts: the
    // 1-page newcomer, which would fit the two remaining blocks, is not
    // admitted beside filler's first decode.
    Submit(MakeRequestSpec("newcomer", /*num_pages=*/1, /*start=*/90001));
    const ExecutionPlan p7 = PlanOnce();
    const SnapshotRestoreBatch* restore = FindRestore(p7);
    REQUIRE(restore != nullptr);
    {
        INFO("the image that fits restores");
        CHECK(restore->request_ids == std::vector<std::string>{"small"});
    }
    CHECK(restore->src_pages.at(0).size() == 3u);
    {
        INFO("the newcomer is sealed out while big waits");
        CHECK(FindForwardBatch(p7)->request_ids == std::vector<std::string>{"filler"});
    }
    CHECK(scheduler_->AvailableLcmBlocks() == 2);
    {
        INFO("big (Retracted), small (Restoring), newcomer (Submitted)");
        CHECK(scheduler_->WaitingSize() == 3u);
    }
    AckRestores(p7);
    CHECK(scheduler_->RequestTokenSize("small") == 2048 + 5);
    {
        INFO("small resumed beside filler");
        CHECK(scheduler_->DecodingSize() == 2u);
    }
}

// The no-progress abort of a landed image takes the one the restore phase
// tries first -- the head of the readmission order, whose restore failed --
// not the first in submission order. The knob retracts a at plan 3, which
// restores at plan 4; with that restore out, b is the oldest decode and is
// retracted at plan 6, then a again at plan 9, so b's image is the older one
// and ranks first. Both land, and with every page the retractions freed held
// outside any request (as store tickets would hold them) neither fits even
// claiming nothing; nothing else holds pages or is in flight, and every plan
// runs nothing: b is aborted at the kNoProgressAbortPlans-th, and a, on a
// streak of its own, after as many again.
TEST_CASE_METHOD(scheduler_test::Prepared<ReadmissionScanSuite>,
                 "ReadmissionScanSuite.TheNoProgressAbortTakesTheImageTheRestorePhaseTriesFirst") {
    Submit(MakeRequestSpec("a", /*num_pages=*/2));
    Submit(MakeRequestSpec("b", /*num_pages=*/2, /*start=*/70001));
    REQUIRE(FindForwardBatch(PlanOnce())->request_ids == (std::vector<std::string>{"a", "b"}));
    SendForwardDone("a", {7});
    SendForwardDone("b", {8});
    REQUIRE(FindForwardBatch(PlanOnce())->request_ids.size() == 2u);  // first decodes
    SendForwardDone("a", {7});
    SendForwardDone("b", {8});

    const ExecutionPlan p3 = PlanOnce();
    REQUIRE(FindSnapshotStore(p3) != nullptr);
    REQUIRE(FindSnapshotStore(p3)->request_ids == std::vector<std::string>{"a"});
    SendForwardDone("b", {8});
    AckImageStores(p3);
    const ExecutionPlan p4 = PlanOnce();
    REQUIRE(FindRestore(p4) != nullptr);
    REQUIRE(FindRestore(p4)->request_ids == std::vector<std::string>{"a"});
    SendForwardDone("b", {8});
    REQUIRE(FindForwardBatch(PlanOnce())->request_ids == std::vector<std::string>{"b"});  // plan 5
    SendForwardDone("b", {8});
    const ExecutionPlan p6 = PlanOnce();
    REQUIRE(FindSnapshotStore(p6) != nullptr);
    REQUIRE(FindSnapshotStore(p6)->request_ids == std::vector<std::string>{"b"});
    AckRestores(p4);
    for (int plan = 7; plan <= 8; ++plan) {
        {
            INFO(plan);
            REQUIRE(FindForwardBatch(PlanOnce())->request_ids == std::vector<std::string>{"a"});
        }
        SendForwardDone("a", {7});
    }
    const ExecutionPlan p9 = PlanOnce();
    REQUIRE(FindSnapshotStore(p9) != nullptr);
    REQUIRE(FindSnapshotStore(p9)->request_ids == std::vector<std::string>{"a"});
    AckImageStores(p6);
    AckImageStores(p9);
    REQUIRE(scheduler_->RetractedSize() == 2u);
    // Every page the two retractions freed, held outside any request as raw
    // block refs, the way a store ticket pins them: an admitted table would
    // bind to the active-parent gauge the scheduler's debug build checks
    // against a walk of the requests' tables, and this holder is no request.
    // Raw refs take only free parents, so the evictable cache entries the
    // frees published go first (the prefix cache is disabled, the restores
    // claim nothing either way).
    CacheCoordinator& coordinator = SchedulerTestAccess::Coordinator(*scheduler_);
    REQUIRE(coordinator.ClearDeviceCache());
    BlockPool& pool = SchedulerTestAccess::Pool(*scheduler_);
    const std::int32_t available = scheduler_->AvailableLcmBlocks();
    const std::vector<CacheBlockRef> held = pool.AcquireBlocks(/*group_id=*/0, available);
    REQUIRE(static_cast<std::int32_t>(held.size()) == available);
    REQUIRE(scheduler_->AvailableLcmBlocks() == 0);

    for (const std::string expected : {"b", "a"}) {
        INFO(expected);
        for (std::int64_t stalled = 1; stalled < Scheduler::kNoProgressAbortPlans; ++stalled) {
            const ExecutionPlan next = PlanOnce();
            {
                INFO(stalled);
                REQUIRE(FindRestore(next) == nullptr);
            }
            {
                INFO(stalled);
                REQUIRE(next.aborts.empty());
            }
        }
        const ExecutionPlan last = PlanOnce();
        REQUIRE(last.aborts.size() == 1u);
        CHECK(last.aborts.front().request_id == expected);
        CHECK(last.aborts.front().reason == AbortReason::kNoProgress);
        CHECK(last.aborts.front().detail.find("its restore needs Device pages") != std::string::npos);
    }
    CHECK(scheduler_->RetractedSize() == 0u);
}

// A mid-prefill victim resumes its next chunk: with max_scheduled_tokens = 4
// the 6-token prompt of "a" takes two chunks, and "a" is retracted between
// them.
class RetractMidPrefillSuite : public RetractSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = RetractSuite::MakeConfig();
        cfg.max_scheduled_tokens = 4;
        // 11 physical pages -> 10 usable: "holder" (2-page prompt) charges 6
        // and the first 4-token chunk of "half" (no declared budget, so no
        // headroom) 4 = the pool.
        cfg.device_allocator.total_pages = 11;
        for (auto& g : cfg.cache_groups) {
            g.total_pages = cfg.device_allocator.total_pages;
        }
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<RetractMidPrefillSuite>,
                 "RetractMidPrefillSuite.MidPrefillVictimResumesItsNextChunk") {
    REQUIRE(scheduler_->AvailableLcmBlocks() == 10);
    // "holder" takes 6 blocks and decodes; "half" gets its first chunk (4
    // blocks) -- exactly the pool.
    Submit(MakeRequestSpec("holder", /*num_pages=*/2, /*start=*/201));
    ExecutionPlan h1 = PlanOnce();
    REQUIRE(FindForwardBatch(h1)->request_ids == std::vector<std::string>{"holder"});
    SendForwardDone("holder", {242});
    Submit(MakeRequestSpec("half", /*num_pages=*/3, /*start=*/301));
    ExecutionPlan c1 = PlanOnce();
    const ForwardBatch* chunk = FindForwardBatch(c1);
    REQUIRE(chunk != nullptr);
    const auto half_row = std::ranges::find(chunk->request_ids, "half");
    REQUIRE(half_row != chunk->request_ids.end());
    const auto index = static_cast<std::size_t>(std::distance(chunk->request_ids.begin(), half_row));
    {
        INFO("the first chunk");
        REQUIRE(chunk->input_lengths.at(index) == 4);
    }
    {
        INFO("outside mixed mode a prefill round carries no decode");
        REQUIRE(chunk->request_ids.size() == 1u);
    }
    REQUIRE(scheduler_->AvailableLcmBlocks() == 0);
    SendForwardDone("half");

    // half's second chunk needs a page it cannot get, but nobody else does:
    // retracting it would serve no one, so it waits while holder spends its
    // decode reserve (two steps).
    for (const std::int32_t token : {243, 244}) {
        ExecutionPlan decode = PlanOnce();
        REQUIRE(FindForwardBatch(decode)->request_ids == std::vector<std::string>{"holder"});
        {
            INFO("a stalled prefill with nobody to serve is not retracted");
            CHECK(scheduler_->RetractedSize() == 0u);
        }
        SendForwardDone("holder", {token});
    }

    // holder's next decode needs a page too: the blocked round retracts the
    // incomplete prefill (tier 1) and grants the page to holder.
    ExecutionPlan retract_round = PlanOnce();
    REQUIRE(FindForwardBatch(retract_round)->request_ids == std::vector<std::string>{"holder"});
    {
        INFO("half is suspended");
        REQUIRE(scheduler_->WaitingSize() == 1u);
    }
    const SnapshotStoreBatch* store = FindSnapshotStore(retract_round);
    REQUIRE(store != nullptr);
    {
        INFO("only the 4 computed tokens (2 pages x 2 groups) are imaged");
        CHECK(store->src_pages.at(0).size() == 4u);
    }
    AckImageStores(retract_round);
    SendForwardDone("holder", {245});
    SendFinish("holder");

    // Restored, "half" runs its SECOND chunk: positions [4, 6), no recompute
    // of the first.
    ExecutionPlan readmit = PlanOnce();
    REQUIRE(FindRestore(readmit) != nullptr);
    REQUIRE(FindForwardBatch(readmit)->request_ids.empty());
    AckRestores(readmit);
    ExecutionPlan next_chunk = PlanOnce();
    const ForwardBatch* op = FindForwardBatch(next_chunk);
    REQUIRE(op != nullptr);
    REQUIRE(op->request_ids == std::vector<std::string>{"half"});
    {
        INFO("the computed chunk is not redone");
        CHECK(op->extend_prefix_lens.at(0) == 4);
    }
    CHECK(op->input_lengths.at(0) == 2);
    CHECK(op->prefill_lengths.at(0) == 6);
    SendForwardDone("half", {345});
    SendFinish("half");
    PlanOnce();
    CHECK(scheduler_->AvailableLcmBlocks() == 10);
    CHECK(scheduler_->SnapshotPoolFreeBlocks() == 10);
}

class PrefillHeadOfLineSuite : public RetractSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = RetractSuite::MakeConfig();
        // 19 physical pages -> 18 usable. "holder" owns 6 parents and the
        // first chunk of "active" owns 8, leaving just enough for "queued".
        cfg.device_allocator.total_pages = 19;
        cfg.host_allocator.total_pages = 20;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.max_scheduled_tokens = 8;
        for (auto& group : cfg.cache_groups) {
            group.total_pages = cfg.device_allocator.total_pages;
        }
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<PrefillHeadOfLineSuite>,
                 "PrefillHeadOfLineSuite.RetractingAnIncompletePrefillPublishesOnlyComputedPagesAndResumesAfterThem") {
    // The victim is a prefill that has been through some chunks but not all.
    // Only those chunks may reach the prefix cache: publishing the whole
    // prompt would hand later requests pages that were never computed. And
    // the restore continues exactly after them.
    Submit(MakeRequestSpec("done", /*num_pages=*/2));
    ExecutionPlan p1 = PlanOnce();
    REQUIRE(FindForwardBatch(p1)->request_ids == std::vector<std::string>{"done"});
    SendForwardDone("done", {42});

    Submit(MakeRequestSpec("half", /*num_pages=*/8, /*start=*/101));
    ExecutionPlan p2 = PlanOnce();
    const ForwardBatch* chunk = FindForwardBatch(p2);
    REQUIRE(chunk->request_ids == std::vector<std::string>{"half"});
    const std::int32_t computed = chunk->extend_prefix_lens.at(0) + chunk->input_lengths.at(0);
    {
        INFO("the victim is mid-prefill");
        REQUIRE(computed < chunk->prefill_lengths.at(0));
    }
    SendForwardDone("half");  // the chunk landed, so the victim is retractable

    // "waiting" cannot be admitted beside the stalled prefill (head of line),
    // so the incomplete prefill gives way for it; outside mixed mode the
    // grant itself waits for the next prefill round.
    Submit(MakeRequestSpec("waiting", /*num_pages=*/1, /*start=*/201));
    ExecutionPlan retract_round = PlanOnce();
    {
        INFO("the incomplete prefill gave way; waiting is not admitted yet");
        REQUIRE(scheduler_->WaitingSize() == 2u);
    }
    REQUIRE(FindForwardBatch(retract_round)->request_ids == std::vector<std::string>{"done"});
    const SnapshotStoreBatch* store = FindSnapshotStore(retract_round);
    REQUIRE(store != nullptr);
    {
        INFO("only the computed pages are imaged, two groups each");
        CHECK(store->src_pages.at(0).size() == static_cast<std::size_t>(computed / PrefixGranularity() * 2));
    }
    AckImageStores(retract_round);
    SendForwardDone("done", {43});

    // The restore comes first and takes the computed pages back; "waiting"
    // is admitted beside it. half's next chunk then does not fit while both
    // residents hold the pool -- and since nobody else waits for capacity,
    // nothing is retracted for it: it waits.
    ExecutionPlan readmit = PlanOnce();
    REQUIRE(FindRestore(readmit) != nullptr);
    REQUIRE(FindRestore(readmit)->request_ids == std::vector<std::string>{"half"});
    REQUIRE(FindForwardBatch(readmit)->request_ids == std::vector<std::string>{"waiting"});
    AckRestores(readmit);
    SendForwardDone("waiting", {207});
    ExecutionPlan blocked = PlanOnce();
    {
        INFO("a stalled prefill with nobody to serve is not re-retracted");
        CHECK(scheduler_->RetractedSize() == 0u);
    }
    for (const std::string& id : FindForwardBatch(blocked)->request_ids) {
        CHECK(id != "half");
        SendForwardDone(id, {7});
    }
    SendFinish("done");
    SendFinish("waiting");

    // With the pool free, half runs its NEXT chunk: positions from the
    // computed ones on, never redoing them.
    ExecutionPlan resumed = PlanOnce();
    const ForwardBatch* op = FindForwardBatch(resumed);
    REQUIRE(op != nullptr);
    REQUIRE(op->request_ids == std::vector<std::string>{"half"});
    {
        INFO("the next chunk starts after the computed ones");
        CHECK(op->extend_prefix_lens.at(0) == computed);
    }
    CHECK(op->input_lengths.at(0) == 8);
}

TEST_CASE("ExtendResultEvent.AwaitingResultAbsorbsEmptyIntermediateResults") {
    // Under the PP chunk pipeline, older intermediate chunk results (empty
    // by contract) can land AFTER the final chunk was scheduled, i.e. while
    // the request already sits in PrefillAwaitingResult. Only the final
    // chunk's result carries a token; an empty arrival must keep waiting,
    // or the handoff batch goes out before the bootstrap token is real.
    BlockPool pool(/*num_lcm_blocks=*/8, {1});
    std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    ReqPoolAllocator req_pool{4};

    RequestSpec spec{.request_id = "r", .tokens = MakeAlignedTokens(/*num_pages=*/2, /*granularity=*/2)};
    Request request{spec, /*prefix_granularity=*/2, /*awaits_bootstrap=*/false};
    std::vector<BlockTable> tables(coordinator.NumGroups());
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/4));
    request.Apply(fsm::SchedulePrefillFirstChunkEvent{/*tokens_this_round=*/4,
                                                      /*reserve_num_tokens_in_next_schedule_event=*/1, &req_pool,
                                                      fsm::PrefillSource::kLocal, &coordinator, std::move(tables),
                                                      /*hit_tokens=*/0, fsm::CacheProgress{},
                                                      /*copy_in_blocks=*/{},
                                                      /*load_pairs=*/{},
                                                      /*awaits_result=*/true});
    REQUIRE(request.Is<fsm::PrefillAwaitingResult>());

    // Reject a handoff before the bootstrap token exists, even if a caller
    // bypasses the planner. The real result must still be accepted afterwards.
    CHECK_THROWS_AS(request.Apply(fsm::ScheduleDecodeEvent{1, DecodeSlotIndex{}}), std::logic_error);
    CHECK_THROWS_AS(request.Apply(fsm::FinishEvent{&coordinator}), std::logic_error);
    REQUIRE(request.Is<fsm::PrefillAwaitingResult>());

    // An older intermediate chunk's empty result.
    request.Apply(fsm::ExtendResultEvent{{}, /*deferred_destination=*/false});
    {
        INFO("an empty result must not end the wait");
        CHECK(request.Is<fsm::PrefillAwaitingResult>());
    }

    request.Apply(fsm::ExtendResultEvent{{42}, /*deferred_destination=*/false});  // the final chunk's token
    CHECK(request.Is<fsm::PrefillDone>());
    CHECK(request.LastToken() == 42);
}

TEST_CASE("ExtendResultEvent.AwaitingResultCarriesForwardsInFlightIntoPrefillDone") {
    // The mirror image of the test above: the final chunk's token lands
    // FIRST, while an older intermediate chunk's forward is still out. The
    // transition to PrefillDone must keep that forward on the books -- it is
    // still writing KV into these pages -- so the late empty result can land
    // (ResultLanded fatally rejects a result nobody is waiting for) and the
    // retraction policy keeps treating the pages as busy.
    BlockPool pool(/*num_lcm_blocks=*/8, {1});
    std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    ReqPoolAllocator req_pool{4};

    RequestSpec spec{.request_id = "r", .tokens = MakeAlignedTokens(/*num_pages=*/2, /*granularity=*/2)};
    Request request{spec, /*prefix_granularity=*/2, /*awaits_bootstrap=*/false};
    std::vector<BlockTable> tables(coordinator.NumGroups());
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/4));
    request.Apply(fsm::SchedulePrefillFirstChunkEvent{/*tokens_this_round=*/2,
                                                      /*reserve_num_tokens_in_next_schedule_event=*/1, &req_pool,
                                                      fsm::PrefillSource::kLocal, &coordinator, std::move(tables),
                                                      /*hit_tokens=*/0, fsm::CacheProgress{},
                                                      /*copy_in_blocks=*/{},
                                                      /*load_pairs=*/{},
                                                      /*awaits_result=*/true});
    request.TrackScheduledForward();
    REQUIRE(request.Is<fsm::Prefilling>());
    request.Apply(fsm::SchedulePrefillEvent{/*tokens_this_round=*/2, /*reserve_num_tokens_in_next_schedule_event=*/1,
                                            /*awaits_result=*/true});
    request.TrackScheduledForward();
    REQUIRE(request.Is<fsm::PrefillAwaitingResult>());
    REQUIRE(request.ResultsInFlight() == 2);

    request.NoteResultLanded();
    // The final chunk's token, ahead of chunk 1's result.
    request.Apply(fsm::ExtendResultEvent{{42}, /*deferred_destination=*/false});
    CHECK(request.Is<fsm::PrefillDone>());
    {
        INFO("chunk 1's forward is still out against these pages");
        CHECK(request.ResultsInFlight() == 1);
    }

    request.NoteResultLanded();
    request.Apply(fsm::ExtendResultEvent{{}, /*deferred_destination=*/false});  // chunk 1's empty result, late
    CHECK(request.Is<fsm::PrefillDone>());
    CHECK(request.ResultsInFlight() == 0);
}

TEST_CASE("SnapshotRetractEvent.StampsResumePriorityAndKeepsTheResumePoint") {
    // The readmission order is derived off the Retracted states: a victim
    // with generated output a client is reading resumes ahead of one that
    // had produced nothing, whatever their retraction epochs say
    // (nextReadmission reads resumes_generation first, then the epoch). The
    // state also records exactly where the victim stopped.
    BlockPool pool(/*num_lcm_blocks=*/8, {1});
    BlockPool snapshot_pool(/*num_lcm_blocks=*/8, {1});
    std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
    };
    CacheCoordinator coordinator = MakeCoordinator(
        specs, 2, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr, &snapshot_pool,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    ReqPoolAllocator req_pool{4};
    SnapshotSlotAllocator slots{4};

    RequestSpec spec{.request_id = "r1", .tokens = MakeAlignedTokens(/*num_pages=*/2, /*granularity=*/2)};
    Request request{spec, /*prefix_granularity=*/2, /*awaits_bootstrap=*/false};
    std::vector<BlockTable> tables(coordinator.NumGroups());
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/4));
    request.Apply(fsm::SchedulePrefillFirstChunkEvent{/*tokens_this_round=*/2,
                                                      /*reserve_num_tokens_in_next_schedule_event=*/1, &req_pool,
                                                      fsm::PrefillSource::kLocal, &coordinator, std::move(tables),
                                                      /*hit_tokens=*/0, fsm::CacheProgress{},
                                                      /*copy_in_blocks=*/{},
                                                      /*load_pairs=*/{}, /*awaits_result=*/false});
    REQUIRE(request.Is<fsm::Prefilling>());
    request.TrackScheduledForward();
    request.NoteResultLanded();
    request.Apply(fsm::ExtendResultEvent{{}, /*deferred_destination=*/false});  // the first chunk landed

    // The FSM itself must release checkpoint pins even when a caller has
    // not cleared them during prefix publication.
    request.CacheProgressRef().published_state_checkpoint_blocks.push_back(pool.AcquireBlock(0));
    request.CacheProgressRef().retained_input_checkpoint.push_back(pool.AcquireBlock(0));
    request.CacheProgressRef().junction_tokens = 4;
    request.NotePrefillDeferred();
    ++request.GetIf<fsm::Prefilling>()->prefill.pacing.rounds_given_way;
    RetractForTest(request, coordinator, slots, /*epoch=*/1);
    const auto* retracted = request.GetIf<fsm::Retracted>();
    REQUIRE(retracted != nullptr);
    {
        INFO("no output yet: it resumes behind decode-origin victims");
        CHECK_FALSE(retracted->ResumesGeneration());
    }
    {
        INFO("no store op is pending in this test");
        CHECK(retracted->ImageLanded());
    }
    const auto* shape = std::get_if<fsm::ResumePrefilling>(&retracted->shape);
    {
        INFO("a mid-prefill victim resumes its next chunk");
        REQUIRE(shape != nullptr);
    }
    request.NotePrefillDeferred();  // the last round is charged after retraction
    CHECK(retracted->cache_progress.junction_tokens == 4);
    CHECK(shape->window.begin == 0);
    CHECK(shape->window.size == 2);
    {
        INFO("nothing is rebased");
        CHECK(request.PrefillSize() == 4);
    }
    {
        INFO("the Device pages are released");
        CHECK(pool.NumEmptyLcmBlocks() == 8);
    }
    {
        INFO("one computed page is imaged");
        CHECK(snapshot_pool.NumEmptyLcmBlocks() == 7);
    }
    {
        INFO("the blob slot is taken");
        CHECK(slots.AvailableSlots() == 3);
    }
    std::vector<BlockTable> restored(coordinator.NumGroups());
    std::vector<GroupDemand> demands{GroupDemand{.table = &restored[0], .extent = DenseGrowth{0}}};
    REQUIRE(std::holds_alternative<AdmissionResult>(
        coordinator.Restore(retracted->image, demands, std::nullopt, /*request_access_epoch=*/1)));
    request.Apply(fsm::ScheduleRestoreEvent{&coordinator, std::move(restored), {}, /*restore_op=*/7});
    request.Apply(fsm::RestoreDoneEvent{req_pool.Allocate(), DecodeSlotIndex{}});
    REQUIRE(request.Is<fsm::Prefilling>());
    CHECK(request.PrefillPacing().deferred_rounds == 2);
    CHECK(request.PrefillPacing().rounds_given_way == 1);
    CHECK(request.CacheProgress().junction_tokens == 4);
}

TEST_CASE("RetractionHeadroom.EscalatesPerRetractionAndStopsAtTheGenerationBudget") {
    // Every admission secures one safe-step window of decode headroom up
    // front; each retraction raises the bar -- the previous admission was
    // still too optimistic -- until it reaches the budget the request could
    // ever use.
    RequestSpec spec;
    spec.request_id = "r";
    spec.tokens = {1, 2, 3, 4};
    spec.max_new_tokens = 6000;
    Request request{spec, /*prefix_granularity=*/2, /*awaits_bootstrap=*/false};

    constexpr std::int32_t kSafeSteps = 4096;
    {
        INFO("a fresh request secures one window");
        CHECK(request.AdmissionHeadroom(kSafeSteps) == 4096);
    }

    request.NoteRetracted();
    {
        INFO("capped by the generation budget, so the escalation terminates");
        CHECK(request.AdmissionHeadroom(kSafeSteps) == 6000);
    }

    request.NoteRetracted();
    {
        INFO("and stays there");
        CHECK(request.AdmissionHeadroom(kSafeSteps) == 6000);
    }
}

TEST_CASE("RetractionHeadroom.KeepsEscalatingPastInt32Windows") {
    // 2^19 - 1 retractions grant 2^19 windows of 4096 steps, 2^31 tokens:
    // more than a two-billion-token budget, which the headroom then stops at
    // and the reserve covers.
    RequestSpec spec;
    spec.request_id = "r";
    spec.tokens = {1, 2, 3, 4};
    spec.max_new_tokens = 2'000'000'000;
    Request request{spec, /*prefix_granularity=*/2, /*awaits_bootstrap=*/false};
    constexpr std::int32_t kSafeSteps = 4096;
    for (std::int32_t retraction = 1; retraction < (1 << 19); ++retraction) {
        request.NoteRetracted();
    }
    CHECK(request.AdmissionHeadroom(kSafeSteps) == 2'000'000'000);
    CHECK(request.ReserveCoversGeneration(kSafeSteps));
}

TEST_CASE("RetractionHeadroom.ReservesOnlyTheRemainingGenerationBudget") {
    // A restore re-reserves on top of the tokens already generated. A
    // readmission that still reserved the full declared budget would demand
    // prompt + generated + max_new -- more than the request can ever write,
    // and near the single-request limit more than the pool holds, leaving it
    // Retracted forever.
    BlockPool pool(/*num_lcm_blocks=*/16, {1});
    BlockPool snapshot_pool(/*num_lcm_blocks=*/16, {1});
    std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
    };
    CacheCoordinator coordinator = MakeCoordinator(
        specs, 2, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr, &snapshot_pool,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    ReqPoolAllocator req_pool{4};
    SnapshotSlotAllocator slots{4};

    RequestSpec spec{.request_id = "r", .tokens = MakeAlignedTokens(/*num_pages=*/2, /*granularity=*/2)};
    spec.max_new_tokens = 6000;
    Request request{spec, /*prefix_granularity=*/2, /*awaits_bootstrap=*/false};
    std::vector<BlockTable> tables(coordinator.NumGroups());
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/4));
    request.Apply(fsm::SchedulePrefillFirstChunkEvent{/*tokens_this_round=*/4,
                                                      /*reserve_num_tokens_in_next_schedule_event=*/1, &req_pool,
                                                      fsm::PrefillSource::kLocal, &coordinator, std::move(tables),
                                                      /*hit_tokens=*/0, fsm::CacheProgress{},
                                                      /*copy_in_blocks=*/{},
                                                      /*load_pairs=*/{}, /*awaits_result=*/false});
    request.Apply(fsm::ExtendResultEvent{{42}, /*deferred_destination=*/false});
    request.Apply(fsm::ScheduleDecodeEvent{/*decode_input_tokens=*/1, DecodeSlotIndex{}});
    request.Apply(fsm::ExtendResultEvent{std::vector<std::int32_t>(999, 7), /*deferred_destination=*/false});
    REQUIRE(request.GeneratedTokens() == 1000);

    constexpr std::int32_t kSafeSteps = 4096;
    CHECK(request.RemainingNewTokens() == 5000);
    {
        INFO("the budget the admission saw, before any decode");
        CHECK(request.RemainingNewTokensAtAdmission() == 6000);
    }
    {
        INFO("one window, not yet the remaining budget");
        CHECK(request.AdmissionHeadroom(kSafeSteps) == 4096);
    }
    {
        INFO("one window did not cover the 6000 open then");
        CHECK_FALSE(request.ReserveCoversGeneration(kSafeSteps));
    }
    request.NoteRetracted();
    {
        INFO("capped by the REMAINING budget: the generated 1000 are already held");
        CHECK(request.AdmissionHeadroom(kSafeSteps) == 5000);
    }

    // Retract and restore: the prefill window is untouched, and the restore
    // is the admission that records the budget open at that point.
    RetractForTest(request, coordinator, slots, /*epoch=*/1);
    {
        INFO("a snapshot retraction never rebases");
        CHECK(request.PrefillSize() == 4);
    }
    CHECK(request.RemainingNewTokens() == 5000);
    {
        INFO("the suspended request still carries its admission");
        CHECK(request.RemainingNewTokensAtAdmission() == 6000);
    }
    std::vector<BlockTable> restored(coordinator.NumGroups());
    std::vector<GroupDemand> demands{GroupDemand{.table = &restored[0], .extent = DenseGrowth{0}, .reserve_tokens = 1}};
    REQUIRE(std::holds_alternative<AdmissionResult>(coordinator.Restore(
        request.GetIf<fsm::Retracted>()->image, demands, /*copy_in_point=*/std::nullopt, /*request_access_epoch=*/1)));
    request.Apply(
        fsm::ScheduleRestoreEvent{&coordinator, std::move(restored), /*copy_in_blocks=*/{}, /*restore_op=*/7});
    REQUIRE(request.Is<fsm::Restoring>());
    {
        INFO("what the readmission saw as open");
        CHECK(request.RemainingNewTokensAtAdmission() == 5000);
    }
    {
        INFO("two windows cover it: the readmission is exempt");
        CHECK(request.ReserveCoversGeneration(kSafeSteps));
    }
    request.Apply(fsm::RestoreDoneEvent{req_pool.Allocate(), DecodeSlotIndex{}});
    CHECK(request.Is<fsm::Decoding>());
    {
        INFO("the same tokens, resumed where they stopped");
        CHECK(request.TokenSize() == 1004);
    }
}

TEST_CASE("RetractionHeadroom.SpendingTheWindowNeverMakesItCoverTheRemainder") {
    // A 6000-token budget admitted behind one 4096 window is not covered, and
    // must stay uncovered while decode spends that window: the remainder
    // shrinks in step with the headroom, so holding the window against the
    // CURRENT remainder would call the request covered the moment the
    // remainder dipped under 4096 -- exactly when the spent window forces it
    // to ask for a new page. With every resident request misjudged that way
    // retraction has no victim and the pool never frees.
    BlockPool pool(/*num_lcm_blocks=*/16, {1});
    std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
    };
    CacheCoordinator coordinator = MakeCoordinator(specs, 2, pool, /*enable_l3_storage=*/false,
                                                   /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                                                   /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    ReqPoolAllocator req_pool{4};

    RequestSpec spec{.request_id = "r", .tokens = MakeAlignedTokens(/*num_pages=*/2, /*granularity=*/2)};
    spec.max_new_tokens = 6000;
    Request request{spec, /*prefix_granularity=*/2, /*awaits_bootstrap=*/false};
    std::vector<BlockTable> tables(coordinator.NumGroups());
    REQUIRE(AdmitForTest(coordinator, tables, /*num_tokens=*/4));
    request.Apply(fsm::SchedulePrefillFirstChunkEvent{/*tokens_this_round=*/4,
                                                      /*reserve_num_tokens_in_next_schedule_event=*/1, &req_pool,
                                                      fsm::PrefillSource::kLocal, &coordinator, std::move(tables),
                                                      /*hit_tokens=*/0, fsm::CacheProgress{},
                                                      /*copy_in_blocks=*/{},
                                                      /*load_pairs=*/{}, /*awaits_result=*/false});
    request.Apply(fsm::ExtendResultEvent{{42}, /*deferred_destination=*/false});
    request.Apply(fsm::ScheduleDecodeEvent{/*decode_input_tokens=*/1, DecodeSlotIndex{}});
    request.Apply(fsm::ExtendResultEvent{std::vector<std::int32_t>(4096, 7), /*deferred_destination=*/false});
    REQUIRE(request.GeneratedTokens() == 4097);

    constexpr std::int32_t kSafeSteps = 4096;
    {
        INFO("the remainder has dipped under one window");
        CHECK(request.RemainingNewTokens() == 1903);
    }
    {
        INFO("but the admission's budget has not moved");
        CHECK(request.RemainingNewTokensAtAdmission() == 6000);
    }
    {
        INFO("the window it holds is spent, not covering");
        CHECK_FALSE(request.ReserveCoversGeneration(kSafeSteps));
    }
}

TEST_CASE("RetractionHeadroom.AnUndeclaredGenerationBudgetDemandsNone") {
    // max_new_tokens == 0 is the opt-out: with no declared budget there is
    // nothing to prepay, and no cap either -- an escalation without a cap
    // could demand more than the pool holds and make the request
    // unreadmittable, which is worse than admitting it optimistically. So it
    // stays optimistic and relies on the victim policy for progress.
    RequestSpec spec;
    spec.request_id = "r";
    spec.tokens = {1, 2, 3, 4};
    Request request{spec, /*prefix_granularity=*/2, /*awaits_bootstrap=*/false};

    constexpr std::int32_t kSafeSteps = 4096;
    CHECK(request.AdmissionHeadroom(kSafeSteps) == 0);
    {
        INFO("an undeclared budget never qualifies for exemption");
        CHECK_FALSE(request.ReserveCoversGeneration(kSafeSteps));
    }
    request.NoteRetracted();
    {
        INFO("even after a retraction");
        CHECK(request.AdmissionHeadroom(kSafeSteps) == 0);
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<RetractSuite>, "RetractSuite.AFreshAdmissionPrepaysItsGenerationBudget") {
    // Without declared budgets "a" (6 tokens) and "b" (4 tokens) pack into
    // one round: 2*ceil(7/2) + 2*ceil(5/2) = 14 = the pool. A 5-token budget
    // on "a" is prepaid at admission -- 2*ceil((6+5)/2) = 12 -- so "b"
    // (needing 6) no longer fits beside it and waits.
    RequestSpec a = MakeRequestSpec("a", /*num_pages=*/3);
    a.max_new_tokens = 5;
    Submit(a);
    Submit(MakeRequestSpec("b", /*num_pages=*/2, /*start=*/101));

    ExecutionPlan plan = PlanOnce();
    const ForwardBatch* op = FindForwardBatch(plan);
    REQUIRE(op != nullptr);
    CHECK(op->request_ids == std::vector<std::string>{"a"});
    CHECK(scheduler_->AvailableLcmBlocks() == 2);
}

class AdmissionHeadroomPrefillRoleSuite : public RetractSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = RetractSuite::MakeConfig();
        cfg.role = Role::kP;
        for (CacheGroupConfig& group : cfg.cache_groups) {
            group.transfer_policy = CacheTransferPolicy::FullSuffix;
        }
        SetTestSnapshotPool(cfg);
        return cfg;
    }

    void SendBootstrapped(const std::string& request_id) {
        ExecutionEvent event;
        event.With(pd::BootstrappedEvent{request_id});
        scheduler_->Advance(std::move(event));
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<AdmissionHeadroomPrefillRoleSuite>,
                 "AdmissionHeadroomPrefillRoleSuite.ThePrefillRoleDoesNotPrepayDecodeHeadroom") {
    // The P role never retracts, so a declared generation budget -- even one
    // far beyond this pool -- charges nothing at admission. What the
    // completing chunk does hold is the same decode slot every role reserves
    // (the drafter writes its first candidate block there): the prompt plus
    // one token, 2*ceil(7/2) = 8 blocks, exactly the fused charge for "a".
    RequestSpec heavy = MakeRequestSpec("heavy", /*num_pages=*/3);
    heavy.max_new_tokens = 6000;
    Submit(heavy);
    SendBootstrapped("heavy");

    ExecutionPlan plan = PlanOnce();
    const ForwardBatch* op = FindForwardBatch(plan);
    REQUIRE(op != nullptr);
    CHECK(op->request_ids == std::vector<std::string>{"heavy"});
    CHECK(scheduler_->AvailableLcmBlocks() == 6);
}

TEST_CASE_METHOD(scheduler_test::Prepared<PrefillHeadOfLineSuite>,
                 "PrefillHeadOfLineSuite.AnIncompletePrefillGivesWayBeforeACompletedOne") {
    // Two retraction candidates: "done" finished its prefill and owns a
    // sampled token a client is waiting on; "half" has produced nothing. The
    // one with no committed output gives way, even though it is larger.
    Submit(MakeRequestSpec("done", /*num_pages=*/2));
    ExecutionPlan p1 = PlanOnce();
    REQUIRE(FindForwardBatch(p1)->request_ids == std::vector<std::string>{"done"});
    SendForwardDone("done", {42});

    Submit(MakeRequestSpec("half", /*num_pages=*/8, /*start=*/101));
    ExecutionPlan p2 = PlanOnce();
    REQUIRE(FindForwardBatch(p2)->request_ids == std::vector<std::string>{"half"});
    SendForwardDone("half");  // its chunk landed; the pages are no longer in use

    // "half" cannot get its next chunk, so capacity must be freed.
    Submit(MakeRequestSpec("waiting", /*num_pages=*/1, /*start=*/201));
    PlanOnce();

    {
        INFO("the completed request kept its pages and took its first decode step");
        CHECK(scheduler_->DecodingSize() == 1u);
    }
    {
        INFO("the incomplete prefill was the victim");
        CHECK(scheduler_->WaitingSize() == 2u);
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<PrefillHeadOfLineSuite>,
                 "PrefillHeadOfLineSuite.AnIncompletePrefillIsNotRetractedWhileItsChunkIsInFlight") {
    // Regression pin: an incomplete prefill is the preferred victim, but a
    // chunk forward writes KV into its pages. Retract it before that write
    // lands and the result hits pages another request now owns -- which the
    // attention backend sees as a batch whose metadata does not match.
    Submit(MakeRequestSpec("done", /*num_pages=*/2));
    ExecutionPlan p1 = PlanOnce();
    REQUIRE(FindForwardBatch(p1)->request_ids == std::vector<std::string>{"done"});
    SendForwardDone("done", {42});

    Submit(MakeRequestSpec("half", /*num_pages=*/8, /*start=*/101));
    ExecutionPlan p2 = PlanOnce();
    REQUIRE(FindForwardBatch(p2)->request_ids == std::vector<std::string>{"half"});
    // Deliberately do NOT report the chunk: it is still on the GPU.

    Submit(MakeRequestSpec("waiting", /*num_pages=*/1, /*start=*/201));
    const std::int32_t waiting_before = static_cast<std::int32_t>(scheduler_->WaitingSize());
    PlanOnce();
    {
        INFO("nothing may be retracted while a forward is out against its pages");
        CHECK(static_cast<std::int32_t>(scheduler_->WaitingSize()) == waiting_before);
    }

    // Once the chunk lands, the same round retracts as before.
    SendForwardDone("half");
    PlanOnce();
    {
        INFO("the completed request kept its pages");
        CHECK(scheduler_->DecodingSize() == 1u);
    }
    {
        INFO("the incomplete prefill was the victim");
        CHECK(scheduler_->WaitingSize() == 2u);
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<PrefillHeadOfLineSuite>,
                 "PrefillHeadOfLineSuite.BlockedLaterChunkDoesNotStartSubmittedRequest") {
    REQUIRE(scheduler_->AvailableLcmBlocks() == 18);

    Submit(MakeRequestSpec("holder", /*num_pages=*/2));
    ExecutionPlan holder_prefill = PlanOnce();
    REQUIRE(FindForwardBatch(holder_prefill)->request_ids == std::vector<std::string>{"holder"});
    SendForwardDone("holder", {42});

    Submit(MakeRequestSpec("active", /*num_pages=*/8, /*start=*/101));
    ExecutionPlan first_chunk = PlanOnce();
    REQUIRE(FindForwardBatch(first_chunk)->request_ids == std::vector<std::string>{"active"});
    REQUIRE(FindForwardBatch(first_chunk)->input_lengths.at(0) == 8);
    REQUIRE(scheduler_->AvailableLcmBlocks() == 4);
    SendForwardDone("active");  // the chunk landed; its pages are retractable

    Submit(MakeRequestSpec("queued", /*num_pages=*/1, /*start=*/201));
    ExecutionPlan blocked = PlanOnce();
    // The stalled resident prefill seals new-prompt admission ("queued"
    // must not strand it further), but the completed "holder" still takes
    // its decode step: decodes are never hostage to a stalled prefill.
    {
        INFO("a blocked active prefill must prevent lower-priority admission");
        REQUIRE(FindForwardBatch(blocked)->request_ids == std::vector<std::string>{"holder"});
    }
    // The stalled prefill is the victim, not the completed "holder": it has
    // produced no output a client is reading, so it gives way and retries
    // once the capacity is there.
    {
        INFO("the incomplete prefill released its pages");
        CHECK(scheduler_->AvailableLcmBlocks() == 12);
    }
    {
        INFO("the retracted prefill and the untouched submitted request wait");
        CHECK(scheduler_->WaitingSize() == 2u);
    }
    {
        INFO("the completed request keeps its pages");
        CHECK(scheduler_->DecodingSize() == 1u);
    }
}

// The head of line on the P role with prefill_chunk_yield_tokens, in a tight
// pool: 33 physical pages -> 32 usable, two full-attention groups of 2-token
// pages (a page of prompt takes a block of each), 8-token chunks and at most
// 4 tokens yielded; two completed prompts whose transfers are never
// acknowledged pin 16 blocks. The resident chunk that gives way is admitted
// before the prompts it carries, though its row runs after theirs; a carried
// prompt that does not fit ends the fill; and when the chunk itself does not
// fit, nothing behind it is admitted.
class PrefillChunkYieldCapacitySuite : public RetractSuite {
protected:
    using Rows = std::vector<std::tuple<std::string, std::int32_t, std::int32_t>>;

    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = RetractSuite::MakeConfig();
        cfg.role = Role::kP;
        cfg.device_allocator.total_pages = 33;
        cfg.max_scheduled_tokens = 8;
        cfg.prefill_chunk_yield_tokens = 4;
        for (CacheGroupConfig& group : cfg.cache_groups) {
            group.total_pages = cfg.device_allocator.total_pages;
            group.transfer_policy = CacheTransferPolicy::FullSuffix;
        }
        SetTestSnapshotPool(cfg);
        return cfg;
    }

    void SubmitBootstrapped(const std::string& id, std::vector<std::int32_t> tokens) {
        Submit(RequestSpec{.request_id = id, .tokens = std::move(tokens)});
        ExecutionEvent event;
        event.With(pd::BootstrappedEvent{id});
        scheduler_->Advance(std::move(event));
    }

    void SendPdSucceeded(const std::string& request_id) {
        ExecutionEvent event;
        event.With(pd::SucceededEvent{request_id});
        scheduler_->Advance(std::move(event));
    }

    // The plan's prefill rows: the request and the prompt positions computed.
    // The completing ones come first.
    static Rows PrefillRows(const ExecutionPlan& plan) {
        Rows rows;
        if (const ForwardBatch* batch = FindForwardBatch(plan)) {
            for (std::size_t i = 0; i < batch->NumExtends(); ++i) {
                rows.emplace_back(batch->request_ids[i], batch->extend_prefix_lens[i],
                                  batch->extend_prefix_lens[i] + batch->input_lengths[i]);
            }
            CHECK(CompletingPrefillsFormAPrefix(*batch));
        }
        return rows;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<PrefillChunkYieldCapacitySuite>,
                 "PrefillChunkYieldCapacitySuite.InflightCountsOnlyFinalResultsAwaitingTransferCompletion") {
    SubmitBootstrapped("prompt", MakeTokens(14, 1000));
    CHECK(scheduler_->PrefillInflightSize() == 0u);
    CHECK(PrefillRows(PlanOnce()) == (Rows{{"prompt", 0, 8}}));
    {
        INFO("intermediate prefill is still computation");
        CHECK(scheduler_->PrefillInflightSize() == 0u);
    }
    {
        INFO("page pinning already starts during prefill");
        CHECK(scheduler_->PdTransferSize() == 1u);
    }
    SendForwardDone("prompt");
    CHECK(PrefillRows(PlanOnce()) == (Rows{{"prompt", 8, 14}}));
    {
        INFO("the final forward result has not landed");
        CHECK(scheduler_->PrefillInflightSize() == 0u);
    }
    SendForwardDone("prompt", {900});
    {
        INFO("ready before remote dispatch");
        CHECK(scheduler_->PrefillInflightSize() == 1u);
    }
    PlanOnce();
    CHECK(scheduler_->DecodingSize() == 1u);
    {
        INFO("transfer dispatched, still awaiting ACK");
        CHECK(scheduler_->PrefillInflightSize() == 1u);
    }
    SendPdSucceeded("prompt");
    CHECK(scheduler_->PrefillInflightSize() == 0u);
}

TEST_CASE_METHOD(
    scheduler_test::Prepared<PrefillChunkYieldCapacitySuite>,
    "PrefillChunkYieldCapacitySuite.AFailedCarriedPromptEndsTheFillAndTheChunkThatGaveWayIsAdmittedFirst") {
    REQUIRE(scheduler_->AvailableLcmBlocks() == 32);
    // Each 7-token prompt holds 4 pages (with the decode slot) until its
    // transfer is acknowledged.
    for (const std::string id : {"pinned0", "pinned1"}) {
        SubmitBootstrapped(id, MakeTokens(7, id == "pinned0" ? 500 : 600));
        CHECK(PrefillRows(PlanOnce()) == (Rows{{id, 0, 7}}));
        SendForwardDone(id, {900});
    }
    SubmitBootstrapped("long", MakeTokens(24, 1000));
    CHECK(PrefillRows(PlanOnce()) == (Rows{{"long", 0, 8}}));
    REQUIRE(scheduler_->AvailableLcmBlocks() == 8);
    SendForwardDone("long");

    // s1, s2 and s3 take 1, 2 and 1 tokens, the 4 the long chunk gives up:
    // [8, 12) takes 2 pages and s1 one (its token and the decode slot), and
    // then s2's 2 pages do not fit. That ends the fill: the page s3 would take
    // stays free. s1 runs ahead of the long chunk.
    SubmitBootstrapped("s1", {2001});
    SubmitBootstrapped("s2", {2101, 2102});
    SubmitBootstrapped("s3", {2201});
    CHECK(PrefillRows(PlanOnce()) == (Rows{{"s1", 0, 1}, {"long", 8, 12}}));
    CHECK(scheduler_->AvailableLcmBlocks() == 2);
    SendForwardDone("long");
    SendForwardDone("s1", {900});

    // The long chunk is admitted first again, giving s2 and s3 their 3
    // tokens: [12, 16) needs 2 pages while s1's transfer still pins its page,
    // so nothing is admitted, s3 included, though its page would fit.
    const ExecutionPlan blocked = PlanOnce();
    REQUIRE(blocked.remote_decode.has_value());
    CHECK(blocked.remote_decode->request_ids == std::vector<std::string>{"s1"});
    CHECK(PrefillRows(blocked).empty());
    CHECK(scheduler_->AvailableLcmBlocks() == 2);

    // The ACK frees s1's page: the long chunk is admitted first and takes the
    // pool, and s2 waits again.
    SendPdSucceeded("s1");
    CHECK(PrefillRows(PlanOnce()) == (Rows{{"long", 12, 16}}));
    CHECK(scheduler_->AvailableLcmBlocks() == 0);
}

// Two prompts mid-prefill hold every Device page while a retracted request
// waits to restore: 13 physical pages -> 12 usable, one full-attention group
// of 2-token pages, 8-token chunks, and the knob retracting the oldest decode
// every sixth plan, under each Host write policy.
class PrefillsHoldingTheDeviceSuite : public SchedulerTestSuite,
                                      public scheduler_test::Parameter<SchedulerConfig::HostWritePolicy> {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = SchedulerTestSuite::MakeConfig();
        cfg.device_allocator.total_pages = 14;
        cfg.cache_groups.front().total_pages = cfg.device_allocator.total_pages;
        cfg.host_write_policy = GetParam();
        cfg.max_scheduled_tokens = 8;
        cfg.debug_force_retraction_interval = 6;
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

// h, the head of line, blocks on its own next chunk and, as the largest
// incomplete prefill, is the victim. Its admission is the only one that
// failed: the head-of-line rule kept x from trying, and r's waiting restore
// seals new prompts. No decode, no chunk and no copy is left to run, so a
// completion never comes: h gives way to x.
const auto kPrefillsHoldingTheDeviceSuiteCases =
    scheduler_test::NumberedCases<PrefillsHoldingTheDeviceSuite::ParamType>(
        std::array{SchedulerConfig::HostWritePolicy::kWriteThrough, SchedulerConfig::HostWritePolicy::kWriteBack});

PARAMETERIZED_TEST_CASE(PrefillsHoldingTheDeviceSuite, ABlockedPrefillGivesWayToThePrefillItHoldsBack,
                        "HostWritePolicies") {
    // r decodes on 5 pages: its 4-page prompt and the decode page. Every
    // Host store is acknowledged in the plan after its own: a pinned one in
    // flight would hold off any retraction.
    Submit(MakeRequestSpec("r", /*num_pages=*/4));
    AckWriteBacks(PlanOnce());
    SendForwardDone("r", {7});
    AckWriteBacks(PlanOnce());
    SendForwardDone("r", {7});

    // h, a 10-page prompt, runs two chunks beside r; x, 9 pages, arrives.
    Submit(MakeRequestSpec("h", /*num_pages=*/10, /*start=*/1001));
    const ExecutionPlan h_first = PlanOnce();
    REQUIRE(FindForwardBatch(h_first)->request_ids == std::vector<std::string>{"h"});
    SendForwardDone("h");
    AckWriteBacks(h_first);
    Submit(MakeRequestSpec("x", /*num_pages=*/9, /*start=*/2001));
    const ExecutionPlan h_second = PlanOnce();
    REQUIRE(FindForwardBatch(h_second)->request_ids == std::vector<std::string>{"h"});
    SendForwardDone("h");
    AckWriteBacks(h_second);
    REQUIRE(scheduler_->AvailableLcmBlocks() == 0);

    // h's last chunk does not fit beside r: h gives way to x, whose grant
    // waits for the next prefill round (r's decode runs alone outside mixed
    // mode).
    const ExecutionPlan h_retracted = PlanOnce();
    REQUIRE(FindSnapshotStore(h_retracted) != nullptr);
    REQUIRE(FindSnapshotStore(h_retracted)->request_ids == std::vector<std::string>{"h"});
    REQUIRE(FindForwardBatch(h_retracted)->request_ids == std::vector<std::string>{"r"});
    SendForwardDone("r", {7});
    AckImageStores(h_retracted);

    // The knob retracts r; h restores onto its pages still cached; x runs
    // its first chunk.
    const ExecutionPlan h_restored = PlanOnce();
    REQUIRE(FindSnapshotStore(h_restored) != nullptr);
    REQUIRE(FindSnapshotStore(h_restored)->request_ids == std::vector<std::string>{"r"});
    REQUIRE(FindRestore(h_restored) != nullptr);
    REQUIRE(FindRestore(h_restored)->request_ids == std::vector<std::string>{"h"});
    REQUIRE(FindForwardBatch(h_restored)->request_ids == std::vector<std::string>{"x"});
    SendForwardDone("x");
    AckImageStores(h_restored);
    AckRestores(h_restored);
    {
        INFO("h and x mid-prefill");
        REQUIRE(scheduler_->PrefillSize() == 2u);
    }
    {
        INFO("r waits to restore");
        REQUIRE(scheduler_->RetractedSize() == 1u);
    }
    {
        INFO("h's last chunk needs three");
        REQUIRE(scheduler_->AvailableLcmBlocks() == 1);
    }

    const ExecutionPlan gave_way = PlanOnce();
    REQUIRE(FindSnapshotStore(gave_way) != nullptr);
    CHECK(FindSnapshotStore(gave_way)->request_ids == std::vector<std::string>{"h"});
    REQUIRE(FindForwardBatch(gave_way) != nullptr);
    REQUIRE(FindForwardBatch(gave_way)->request_ids == std::vector<std::string>{"x"});
    SendForwardDone("x");
    AckImageStores(gave_way);

    // From here every request finishes at the token its prompt ends with (r
    // at its next decode), each copy acknowledged in the plan after its own.
    for (std::int32_t round = 0;
         round < 32 && (scheduler_->RequestTokenSize("h") != -1 || scheduler_->RequestTokenSize("x") != -1 ||
                        scheduler_->RequestTokenSize("r") != -1);
         ++round) {
        const ExecutionPlan plan = PlanOnce();
        if (const ForwardBatch* batch = FindForwardBatch(plan)) {
            for (std::size_t row = 0; row < batch->request_ids.size(); ++row) {
                const std::string& id = batch->request_ids[row];
                if (row < batch->NumExtends() &&
                    batch->extend_prefix_lens[row] + batch->input_lengths[row] < batch->prefill_lengths[row]) {
                    SendForwardDone(id);
                    continue;
                }
                SendForwardDone(id, {7});
                SendFinish(id);
            }
        }
        AckImageStores(plan);
        AckRestores(plan);
    }
    CHECK(scheduler_->RequestTokenSize("h") == -1);
    CHECK(scheduler_->RequestTokenSize("x") == -1);
    CHECK(scheduler_->RequestTokenSize("r") == -1);
}

// Four decodes with declared budgets fill an 8-token budget at 2 tokens a
// step beside d1, which declares none and so is the only request the victim
// policy may take, and p, a 16-token prompt mid-prefill: 44 physical pages
// -> 43 usable, one full-attention group of 2-token pages, mixed batches,
// under each Host write policy. The first round admits every prompt, the
// four one-token ones with the copy-in blocks of their prompt ends.
class DecodesFillingTheBatchSuite : public SchedulerTestSuite,
                                    public scheduler_test::Parameter<SchedulerConfig::HostWritePolicy> {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = SchedulerTestSuite::MakeConfig();
        cfg.device_allocator.total_pages = 44;
        cfg.cache_groups.front().total_pages = cfg.device_allocator.total_pages;
        cfg.host_write_policy = GetParam();
        cfg.max_scheduled_tokens = 8;
        cfg.decode_input_tokens = 2;
        cfg.enable_mixed_prefill_decode = true;
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

// d1 blocks on its next page while e1-e4 fill the batch, so the prefill
// phases never run: the full batch, not the head-of-line rule, leaves p out,
// and p could not run this round anyway. Nobody else's admission failed and
// no prompt waits, so d1 waits for a completion instead of giving way to p.
// (d1 decodes until the pool runs out: the tails e1-e4 publish at their
// prompt ends stay cached, and d1 evicts them first.)
const auto kDecodesFillingTheBatchSuiteCases = scheduler_test::NumberedCases<DecodesFillingTheBatchSuite::ParamType>(
    std::array{SchedulerConfig::HostWritePolicy::kWriteThrough, SchedulerConfig::HostWritePolicy::kWriteBack});

PARAMETERIZED_TEST_CASE(DecodesFillingTheBatchSuite, ABlockedDecodeDoesNotGiveWayToAPrefillTheFullBatchLeftOut,
                        "HostWritePolicies") {
    const std::map<std::string, std::int32_t> limits = {{"d1", 16}, {"e1", 12}, {"e2", 12},
                                                        {"e3", 12}, {"e4", 12}, {"p", 2}};
    Submit(RequestSpec{.request_id = "d1", .tokens = MakeTokens(2)});
    for (std::int32_t i = 1; i <= 4; ++i) {
        const std::string id = "e" + std::to_string(i);
        Submit(
            RequestSpec{.request_id = id, .tokens = MakeTokens(1, 1001 + 1000 * i), .max_new_tokens = limits.at(id)});
    }
    Submit(RequestSpec{.request_id = "p", .tokens = MakeTokens(16, 1001), .max_new_tokens = limits.at("p")});

    // Lands every row of the plan; a request finishes at its limit (d1 at
    // one it never declared).
    std::map<std::string, std::int32_t> generated;
    const auto land = [&](const ExecutionPlan& plan) {
        if (const ForwardBatch* batch = FindForwardBatch(plan)) {
            for (std::size_t row = 0; row < batch->request_ids.size(); ++row) {
                const std::string& id = batch->request_ids[row];
                if (row < batch->NumExtends() &&
                    batch->extend_prefix_lens[row] + batch->input_lengths[row] < batch->prefill_lengths[row]) {
                    SendForwardDone(id);
                    continue;
                }
                SendForwardDone(id, {7});
                if (++generated[id] == limits.at(id)) {
                    SendFinish(id);
                }
            }
        }
        AckImageStores(plan);
        AckRestores(plan);
    };

    // Every prompt prefills, p by its first chunk; then d1 and e1-e3 decode,
    // e4 and p left out of the full batch, until d1's next page does not fit.
    ExecutionPlan blocked = PlanOnce();
    REQUIRE(FindForwardBatch(blocked)->request_ids == (std::vector<std::string>{"d1", "e1", "e2", "e3", "e4", "p"}));
    for (std::int32_t round = 1; round < 12; ++round) {
        land(blocked);
        blocked = PlanOnce();
        REQUIRE(FindSnapshotStore(blocked) == nullptr);
        if (FindForwardBatch(blocked)->request_ids.front() != "d1") {
            break;
        }
        REQUIRE(FindForwardBatch(blocked)->request_ids == (std::vector<std::string>{"d1", "e1", "e2", "e3"}));
    }
    {
        INFO("d1 is still running");
        REQUIRE(scheduler_->RequestTokenSize("d1") != -1);
    }
    {
        INFO("d1 blocks on its next page");
        REQUIRE(FindForwardBatch(blocked)->request_ids == (std::vector<std::string>{"e1", "e2", "e3", "e4"}));
    }
    {
        INFO("p mid-prefill");
        REQUIRE(scheduler_->PrefillSize() == 1u);
    }
    {
        INFO("d1 gave way to p, which the full batch keeps out of the round");
        CHECK(FindSnapshotStore(blocked) == nullptr);
    }
    CHECK(blocked.aborts.empty());
    CHECK(scheduler_->RetractedSize() == 0u);
    land(blocked);

    // Then every request runs to its limit.
    for (std::int32_t round = 0;
         round < 32 &&
         std::ranges::any_of(limits,
                             [this](const auto& limit) { return scheduler_->RequestTokenSize(limit.first) != -1; });
         ++round) {
        land(PlanOnce());
    }
    for (const auto& [id, limit] : limits) {
        {
            INFO(id);
            CHECK(scheduler_->RequestTokenSize(id) == -1);
        }
    }
}

// Exact-fit re-admission after a retract: the whole freed budget (pages AND any
// stale decode reserve) must be spendable by the next request.
class RetractExactFitSuite : public RetractSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = RetractSuite::MakeConfig();
        // 9 physical pages -> 8 usable: one 3-page prompt charges exactly the pool.
        cfg.device_allocator.total_pages = 9;
        cfg.host_allocator.total_pages = 10;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        for (auto& g : cfg.cache_groups) {
            g.total_pages = cfg.device_allocator.total_pages;
        }
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<RetractExactFitSuite>,
                 "RetractExactFitSuite.ReportsSingleRequestTokenCapacity") {
    // Two full-history groups share eight usable parents. Each group needs
    // ceil(tokens / 2) parents, so one request can address eight tokens.
    CHECK(scheduler_->MaxSingleRequestTokens() == 8);
}

TEST_CASE_METHOD(scheduler_test::Prepared<RetractExactFitSuite>,
                 "RetractExactFitSuite.ReportsCapacityUsingEachGroupsBlockGranularity") {
    SchedulerConfig config = MakeConfig();
    config.cache_groups[1].block_granularity = 1;
    SetTestSnapshotPool(config);
    Scheduler scheduler{WithHostPackingFromDevice(std::move(config))};

    // Eight parents fit ceil(tokens / 2) pages for the first group and one
    // page per token for the second group. Five tokens use 3 + 5 parents.
    CHECK(scheduler.MaxSingleRequestTokens() == 5);
}

TEST_CASE_METHOD(scheduler_test::Prepared<RetractExactFitSuite>,
                 "RetractExactFitSuite.IncludesOverlapDecodeReserveInTokenCapacity") {
    SchedulerConfig config = MakeConfig();
    config.overlap_schedule_depth = 1;
    SetTestSnapshotPool(config);
    Scheduler scheduler{WithHostPackingFromDevice(std::move(config))};
    // The extra decode token shares the fourth page with token seven. Counting
    // it as a separately rounded page would incorrectly report only six.
    CHECK(scheduler.MaxSingleRequestTokens() == 7);
}

TEST_CASE("PdSlidingCapacityTest.CountsPrefixIslandPhasePageAndGroupPacking") {
    SchedulerConfig cfg{};
    cfg.prefix_granularity = 4;
    cfg.device_allocator.total_pages = 3;  // null + two usable LCM parents
    cfg.host_allocator.total_pages = 0;
    cfg.max_scheduled_tokens = 16;
    cfg.max_batch_size = 1;
    cfg.max_resident_requests = cfg.max_batch_size;
    cfg.decode_input_tokens = 1;
    cfg.role = Role::kD;
    cfg.disable_l2_cache = true;

    CacheGroupConfig sliding;
    sliding.group_id = "sliding";
    sliding.block_granularity = 2;  // group q=2 while scheduler P=4
    sliding.total_pages = 5;        // null + two parents packing two children each
    sliding.cache_blocks_per_lcm_block = 2;
    sliding.attn_kind = AttnKind::kSlidingWindow;
    sliding.sliding_window_tokens = 4;
    sliding.transfer_policy = CacheTransferPolicy::FullSuffix;
    cfg.cache_groups = {sliding};

    SetTestSnapshotPool(cfg);
    Scheduler scheduler{WithHostPackingFromDevice(std::move(cfg))};

    // W=4, q=2 and a one-token decode reserve can require two cached
    // lookback pages plus a three-page phase-shifted remote tail, capped by
    // a dense table; one more child page is pinned while the hit's full tail
    // block is copied. Six is the exact maximum with four child pages.
    CHECK(scheduler.MaxSingleRequestTokens() == 6);
}

TEST_CASE_METHOD(scheduler_test::Prepared<RetractExactFitSuite>, "RetractExactFitSuite.ReserveRefundBalances") {
    REQUIRE(scheduler_->AvailableLcmBlocks() == 8);
    Submit(MakeRequestSpec("a", /*num_pages=*/3));  // charge 2*ceil(7/2) = 8: exact fit
    ExecutionPlan prefill = PlanOnce();
    REQUIRE(FindForwardBatch(prefill)->request_ids.size() == 1u);
    SendForwardDone("a", {42});
    PlanOnce();  // decode transition consumes the reserve: free 0
    REQUIRE(scheduler_->AvailableLcmBlocks() == 0);
    SendForwardDone("a", {43});  // 8 tokens = capacity
    PlanOnce();                  // tail-page decode (0 fresh blocks)
    SendForwardDone("a", {44});  // 9 tokens: past capacity

    // "d" needs EXACTLY the released capacity: a leaked reservation from a
    // would make this admission fail. The blocked round retracts a for d and
    // grants d its pages in the same round.
    Submit(MakeRequestSpec("d", /*num_pages=*/3, /*start=*/201));
    ExecutionPlan retract_round = PlanOnce();
    {
        INFO("a is suspended");
        REQUIRE(scheduler_->WaitingSize() == 1u);
    }
    const ForwardBatch* op = FindForwardBatch(retract_round);
    REQUIRE(op != nullptr);
    {
        INFO("exact-fit admission proves the full budget was refunded");
        REQUIRE(op->request_ids == std::vector<std::string>{"d"});
    }
    REQUIRE(scheduler_->AvailableLcmBlocks() == 0);

    // Once a's image lands, its restore does not fit beside d and WAITS: d
    // keeps decoding and is never retracted for a readmission.
    AckImageStores(retract_round);
    SendForwardDone("d", {99});
    ExecutionPlan d_decodes = PlanOnce();
    REQUIRE(FindForwardBatch(d_decodes)->request_ids == std::vector<std::string>{"d"});
    CHECK(FindRestore(d_decodes) == nullptr);
    CHECK(scheduler_->WaitingSize() == 1u);
    SendForwardDone("d", {100});
    SendFinish("d");
    SendAbort(*scheduler_, "a");
    PlanOnce();
    CHECK(scheduler_->AvailableLcmBlocks() == 8);
    CHECK(scheduler_->WaitingSize() == 0u);
    CHECK(scheduler_->SnapshotPoolFreeBlocks() == 8);
}

// Two capacity-block cycles on one pool: each cycle retracts a different
// request, and a suspended request's restore waits for capacity rather than
// retracting a resident for it.
class RetractTrioSuite : public RetractSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = RetractSuite::MakeConfig();
        // 25 physical pages -> 24 usable: r1 charges 10, r2 8, r3 6 = the pool.
        cfg.device_allocator.total_pages = 25;
        cfg.host_allocator.total_pages = 26;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        for (auto& g : cfg.cache_groups) {
            g.total_pages = cfg.device_allocator.total_pages;
        }
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<RetractTrioSuite>,
                 "RetractTrioSuite.TwoCapacityBlocksRetractDifferentRequestsAndTheRestoreWaits") {
    REQUIRE(scheduler_->AvailableLcmBlocks() == 24);
    Submit(MakeRequestSpec("r1", /*num_pages=*/4));
    Submit(MakeRequestSpec("r2", /*num_pages=*/3, /*start=*/101));
    Submit(MakeRequestSpec("r3", /*num_pages=*/2, /*start=*/201));

    ExecutionPlan prefill = PlanOnce();
    REQUIRE(FindForwardBatch(prefill)->request_ids.size() == 3u);
    SendForwardDone("r1", {42});
    SendForwardDone("r2", {142});
    SendForwardDone("r3", {242});

    ExecutionPlan decode = PlanOnce();  // all three consume their reserves
    REQUIRE(FindForwardBatch(decode)->request_ids.size() == 3u);
    REQUIRE(scheduler_->AvailableLcmBlocks() == 0);
    SendForwardDone("r1", {43});   // 10 = capacity
    SendForwardDone("r2", {143});  // 8 = capacity
    SendForwardDone("r3", {243});  // 6 = capacity
    PlanOnce();                    // tail-page decodes (0 fresh blocks)
    SendForwardDone("r1", {44});   // 11: past capacity
    SendForwardDone("r2", {144});  // 9: past capacity
    SendForwardDone("r3", {244});  // 7: past capacity

    // Cycle 1 retracts r1 -- all three tie at two generated tokens and r1
    // frees the most (5 pages x 2 groups) -- and, r1 being the blocker
    // itself, grants the freed pages to the next blocked decode, r2, in the
    // same round.
    ExecutionPlan first_retract = PlanOnce();
    CHECK(FindForwardBatch(first_retract)->request_ids == std::vector<std::string>{"r2"});
    REQUIRE(scheduler_->WaitingSize() == 1u);
    REQUIRE(scheduler_->RequestTokenSize("r1") == 11);
    AckImageStores(first_retract);
    SendForwardDone("r2", {145});

    // r2 and r3 ride the freed pages until capacity blocks again. r1's
    // restore (10 imaged blocks + 2 for its decode slot) never fits
    // meanwhile and waits without retracting anyone, until a second victim
    // is taken for the residents' own growth.
    std::int32_t next_r2 = 146;
    std::int32_t next_r3 = 245;
    bool second_retraction = false;
    for (int round = 0; round < 32 && !second_retraction; ++round) {
        ExecutionPlan plan = PlanOnce();
        {
            INFO("r1's restore must wait for capacity, round " << round);
            CHECK(FindRestore(plan) == nullptr);
        }
        AckImageStores(plan);
        second_retraction = scheduler_->WaitingSize() == 2u;
        for (const std::string& id : FindForwardBatch(plan)->request_ids) {
            SendForwardDone(id, {id == "r2" ? next_r2++ : next_r3++});
        }
    }
    {
        INFO("a second capacity block retracts a second request");
        REQUIRE(second_retraction);
    }
    // The second victim is a DIFFERENT request -- the cycles must not keep
    // picking the same one -- and the first is still suspended.
    CHECK(scheduler_->RetractedSize() == 2u);
    CHECK(scheduler_->DecodingSize() == 1u);

    // The second victim is r2: it holds more pages than r3 and frees the
    // most. Its pages serve r1's restore -- the older victim first -- beside
    // r3's decode in the next round; r2's own restore waits for r3 to finish.
    const std::int32_t r1_tokens_before = scheduler_->RequestTokenSize("r1");
    const std::int32_t r2_tokens_before = scheduler_->RequestTokenSize("r2");
    ExecutionPlan restore_r1 = PlanOnce();
    REQUIRE(FindRestore(restore_r1) != nullptr);
    {
        INFO("the older victim first");
        CHECK(FindRestore(restore_r1)->request_ids == std::vector<std::string>{"r1"});
    }
    {
        INFO("r3 is the survivor");
        CHECK(FindForwardBatch(restore_r1)->request_ids == std::vector<std::string>{"r3"});
    }
    AckRestores(restore_r1);
    SendForwardDone("r3", {next_r3++});
    ExecutionPlan waiting = PlanOnce();
    {
        INFO("r2's restore does not fit beside r1 and r3");
        CHECK(FindRestore(waiting) == nullptr);
    }
    for (const std::string& id : FindForwardBatch(waiting)->request_ids) {
        SendForwardDone(id, {7});
    }
    SendFinish("r3");
    {
        INFO("r1 resumed decoding where it stopped");
        CHECK(scheduler_->RequestTokenSize("r1") == r1_tokens_before + 1);
    }
    // r2's 16-block restore (7 imaged pages + a decode slot, two groups) does
    // not fit beside r1 either: it keeps waiting until r1 is gone.
    ExecutionPlan still_waiting = PlanOnce();
    CHECK(FindRestore(still_waiting) == nullptr);
    CHECK(FindForwardBatch(still_waiting)->request_ids == std::vector<std::string>{"r1"});
    SendForwardDone("r1", {45});
    SendAbort(*scheduler_, "r1");
    ExecutionPlan restore_r2 = PlanOnce();
    REQUIRE(FindRestore(restore_r2) != nullptr);
    CHECK(FindRestore(restore_r2)->request_ids == std::vector<std::string>{"r2"});
    AckRestores(restore_r2);
    CHECK(scheduler_->WaitingSize() == 0u);
    CHECK(scheduler_->DecodingSize() == 1u);
    {
        INFO("resumed with the same tokens");
        CHECK(scheduler_->RequestTokenSize("r2") == r2_tokens_before);
    }
    CHECK(scheduler_->SnapshotPoolFreeBlocks() == 24);

    SendAbort(*scheduler_, "r2");
    PlanOnce();
    CHECK(scheduler_->AvailableLcmBlocks() == 24);
}

// A retracted request whose config carries a mamba-style state group
// (family=State, FullHistory retention) must release state pages too.
class RetractStateGroupSuite : public RetractSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = RetractSuite::MakeConfig();
        cfg.device_allocator.total_pages = 9;  // 8 usable
        cfg.host_allocator.total_pages = 10;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.cache_groups = {
            MakeGroup("full", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kFull),
            MakeGroup("state", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kState),
        };
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<RetractStateGroupSuite>,
                 "RetractStateGroupSuite.StateGroupRequestRetractsCleanly") {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();
    Submit(MakeRequestSpec("a", /*num_pages=*/2));
    ExecutionPlan prefill = PlanOnce();
    const ForwardBatch* prefill_op = FindForwardBatch(prefill);
    REQUIRE(prefill_op != nullptr);
    {
        INFO("the prompt must admit into the state-group config");
        REQUIRE(prefill_op->request_ids.size() == 1u);
    }
    REQUIRE(prefill_op->BlockTables().count("state") == 1u);
    SendForwardDone("a", {1000});

    // A prompt that does not fit beside a waits for it. a keeps decoding
    // (a request with a forward out is never retracted) until its own next
    // page is refused as well; that round retracts it for b -- every one of
    // its pages, full-history AND state, returns to the pool and its image
    // goes to the snapshot pool -- and b is admitted on them.
    Submit(MakeRequestSpec("b", /*num_pages=*/4, /*start=*/101));
    std::int32_t tok = 1001;
    ExecutionPlan retract_round;
    bool retracted = false;
    for (int round = 0; round < 64 && !retracted; ++round) {
        retract_round = PlanOnce();
        retracted = scheduler_->RetractedSize() == 1u;
        if (!retracted) {
            {
                INFO("round " << round);
                REQUIRE(FindForwardBatch(retract_round)->request_ids == std::vector<std::string>{"a"});
            }
            SendForwardDone("a", {tok++});
        }
    }
    {
        INFO("the grower must exhaust capacity and give way");
        REQUIRE(retracted);
    }
    {
        INFO("b admits on a's pages");
        REQUIRE(FindForwardBatch(retract_round)->request_ids == std::vector<std::string>{"b"});
    }
    CHECK(scheduler_->DecodingSize() == 0u);
    {
        INFO("history pages and the live state are imaged");
        CHECK(scheduler_->SnapshotPoolFreeBlocks() < free_at_start);
    }
    const SnapshotStoreBatch* store = FindSnapshotStore(retract_round);
    REQUIRE(store != nullptr);
    {
        INFO("the state group's live checkpoint is imaged");
        CHECK(std::ranges::count(store->group_ids.at(0), 1u) >= 1);
    }

    SendForwardDone("b", {2000});
    SendAbort(*scheduler_, "a");
    SendAbort(*scheduler_, "b");
    AckImageStores(retract_round);
    PlanOnce();
    CHECK(scheduler_->AvailableLcmBlocks() == free_at_start);
    {
        INFO("the aborted victim's image is released");
        CHECK(scheduler_->SnapshotPoolFreeBlocks() == free_at_start);
    }
}

TEST_CASE("CacheProgressTest.JunctionSurvivesPrefillRounds") {
    BlockPool pool(/*num_lcm_blocks=*/8, {1, 1});
    std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kState,
                       .sliding_window = 0,
                       .cache_blocks_per_lcm_block = 1,
                       .block_granularity = 0},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    ReqPoolAllocator req_pool{4};

    RequestSpec spec{.request_id = "r1", .tokens = MakeAlignedTokens(/*num_pages=*/6, /*granularity=*/2)};
    Request request{spec, /*prefix_granularity=*/2, /*awaits_bootstrap=*/false};
    std::vector<BlockTable> tables(coordinator.NumGroups());
    const std::optional<AdmissionResult> admission = AdmitForTest(coordinator, tables, /*num_tokens=*/4);
    REQUIRE(admission);

    request.Apply(fsm::SchedulePrefillFirstChunkEvent{/*tokens_this_round=*/4,
                                                      /*reserve_num_tokens_in_next_schedule_event=*/0, &req_pool,
                                                      fsm::PrefillSource::kLocal, &coordinator, std::move(tables),
                                                      /*hit_tokens=*/0,
                                                      fsm::CacheProgress{fsm::CacheHistory{
                                                          .access_epoch = admission->access_epoch,
                                                          .junction_tokens = 8,
                                                      }},
                                                      /*copy_in_blocks=*/{},
                                                      /*load_pairs=*/{}, /*awaits_result=*/false});
    REQUIRE(request.Is<fsm::Prefilling>());
    CHECK(request.CacheProgress().junction_tokens == 8);

    request.Apply(fsm::SchedulePrefillEvent{
        /*tokens_this_round=*/4,
        /*reserve_num_tokens_in_next_schedule_event=*/1,
        /*awaits_result=*/false,
    });
    REQUIRE(request.Is<fsm::Prefilling>());
    CHECK(request.CacheProgress().junction_tokens == 8);
}

// A scheduling attempt advances the request's progress in place. A failed one
// leaves the request as it found it -- the retry must see the same pages,
// junction and pending checkpoint as due -- except for an input checkpoint
// hold admission released for capacity.
TEST_CASE("CacheProgressTest.AnAttemptThatDoesNotCommitRestoresWhatItAdvanced") {
    BlockPool pool(/*num_lcm_blocks=*/4, {1});
    const CacheBlockRef checkpoint = pool.AcquireBlock(0);
    const CacheBlockRef published = pool.AcquireBlock(0);
    fsm::CacheProgress progress{fsm::CacheHistory{
        .prefix_hashes = {"page0", "page1"},
        .access_epoch = 7,
        .junction_tokens = 6,
        .resumed_tail_hash = "tail",
    }};
    progress.state_checkpoint_tokens = 4;
    progress.state_checkpoint_blocks = {checkpoint};
    progress.published_state_checkpoint_blocks = {published};
    progress.retained_input_checkpoint = {pool.AcquireBlock(0)};
    {
        StagedCacheProgress staged{progress};
        // What AdvanceRequestProgress and the chunk planner change...
        progress.prefix_hashes.push_back("page2");
        progress.junction_tokens = 0;
        progress.published_state_checkpoint_blocks = std::move(progress.state_checkpoint_blocks);
        progress.state_checkpoint_blocks.clear();
        progress.state_checkpoint_tokens = 0;
        // ...fields no attempt changes today, restored all the same...
        progress.access_epoch = 8;
        progress.resumed_tail_hash.reset();
        // ...and admission's release of the optional hold before its retry.
        progress.retained_input_checkpoint.clear();
    }

    CHECK(progress.prefix_hashes == (std::vector<std::string>{"page0", "page1"}));
    CHECK(progress.access_epoch == 7u);
    CHECK(progress.junction_tokens == 6);
    CHECK(progress.resumed_tail_hash == std::optional<std::string>{"tail"});
    CHECK(progress.state_checkpoint_tokens == 4);
    CHECK(progress.state_checkpoint_blocks == std::vector<CacheBlockRef>{checkpoint});
    CHECK(progress.published_state_checkpoint_blocks == std::vector<CacheBlockRef>{published});
    {
        INFO("a released hold stays released");
        CHECK(progress.retained_input_checkpoint.empty());
    }
    {
        INFO("the released hold's block went back to the pool");
        CHECK(pool.NumOccupiedSlots() == 2);
    }
}

TEST_CASE("CacheProgressTest.ACommittedAttemptKeepsWhatItAdvanced") {
    fsm::CacheProgress progress{fsm::CacheHistory{.prefix_hashes = {"page0"}, .junction_tokens = 2}};
    {
        StagedCacheProgress staged{progress};
        progress.prefix_hashes.push_back("page1");
        progress.junction_tokens = 0;
        staged.Commit();
    }

    CHECK(progress.prefix_hashes == (std::vector<std::string>{"page0", "page1"}));
    CHECK(progress.junction_tokens == 0);
}

// A hybrid prompt whose KV is cached further than any state checkpoint is cut
// at the junction: its first chunk ends where the KV coverage ends, the next
// admission publishes the natural checkpoint there, and later prompts sharing
// that prefix resume at the junction.
class JunctionCutSuite : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.prefix_granularity = 2;
        cfg.device_allocator.total_pages = 64;
        cfg.host_allocator.total_pages = 64;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.max_scheduled_tokens = 8;
        cfg.max_batch_size = 8;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.enable_l3_storage = false;
        cfg.disable_l2_cache = true;
        cfg.disable_prefix_cache = false;
        cfg.cache_groups = {
            MakeGroup("full", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kFull),
            MakeGroup("state", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kState),
        };
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<JunctionCutSuite>,
                 "JunctionCutSuite.CutsTheFirstChunkAtTheJunctionAndPublishesTheCheckpointThere") {
    RequestSpec seed = MakeRequestSpec("seed", /*num_pages=*/6);
    Submit(seed);
    PlanOnce();  // chunk end at token 8: KV pages published, no state
    PlanOnce();  // prompt end at token 12
    SendForwardDone("seed", {42});
    PlanOnce();  // first decode: the prompt-end checkpoint (state@12) is published
    SendForwardDone("seed", {43});
    SendFinish("seed");
    PlanOnce();
    REQUIRE(scheduler_->WaitingSize() == 0u);
    REQUIRE(scheduler_->DecodingSize() == 0u);

    // `first` shares the seed's first six tokens: the KV hit reaches 6, no
    // state checkpoint lies at or below it, so it resumes at 0 with the
    // junction at 6 -- and, incomplete, holds the head of line.
    RequestSpec first = seed;
    first.request_id = "first";
    for (std::size_t i = 6; i < first.tokens.size(); ++i) {
        first.tokens[i] += 1000;
    }
    RequestSpec second = MakeRequestSpec("second", /*num_pages=*/6, /*start=*/2001);
    Submit({first, second});
    REQUIRE(scheduler_->WaitingSize() == 2u);

    ExecutionPlan plan = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(plan);
    REQUIRE(batch != nullptr);
    REQUIRE(batch->request_ids == std::vector<std::string>{"first"});
    CHECK(batch->extend_prefix_lens == std::vector<std::int32_t>{0});
    {
        INFO("the chunk ends at the junction");
        CHECK(batch->input_lengths == std::vector<std::int32_t>{6});
    }
    const std::vector<std::int32_t> state_row = batch->BlockTables().at("state").at(0);
    REQUIRE(state_row.size() == 2u);
    {
        INFO("no checkpoint: a cold-start chunk leaves slot 0 null");
        CHECK(state_row[0] == 0);
    }
    CHECK(state_row[1] != 0);
    CHECK(plan.pages_to_zero.at("state") == std::vector<std::int32_t>{state_row[1]});
    SendForwardDone("first");
    const PrefixHitStats at_first = scheduler_->GetHostCacheStats().prefix_hits;
    {
        INFO("first's six cached KV tokens are recomputed");
        CHECK(at_first.unresumable_kv_tokens == 6u);
    }
    CHECK(at_first.device_hit_tokens == 0u);

    // The next chunk's admission publishes the junction's natural checkpoint
    // (state@6 under the sixth token's page hash) and rotates the slots. The
    // chunk completes the prompt, so `second` joins the round behind it.
    plan = PlanOnce();
    batch = FindForwardBatch(plan);
    REQUIRE(batch != nullptr);
    REQUIRE(batch->request_ids == (std::vector<std::string>{"first", "second"}));
    CHECK(batch->extend_prefix_lens.at(0) == 6);
    const std::vector<std::int32_t> rotated = batch->BlockTables().at("state").at(0);
    {
        INFO("the previous chunk's output is this chunk's input");
        CHECK(rotated[0] == state_row[1]);
    }
    CHECK(rotated[1] != 0);
    CHECK(rotated[1] != rotated[0]);
    SendForwardDone("first", {7});
    SendForwardDone("second");

    // `third` shares the same six tokens and resumes at the junction.
    RequestSpec third = seed;
    third.request_id = "third";
    for (std::size_t i = 6; i < third.tokens.size(); ++i) {
        third.tokens[i] += 3000;
    }
    Submit(third);
    for (int round = 0; round < 4; ++round) {
        plan = PlanOnce();
        batch = FindForwardBatch(plan);
        REQUIRE(batch != nullptr);
        const auto it = std::ranges::find(batch->request_ids, "third");
        if (it == batch->request_ids.end()) {
            continue;
        }
        const auto row = static_cast<std::size_t>(it - batch->request_ids.begin());
        {
            INFO("the junction checkpoint is a hit");
            CHECK(batch->extend_prefix_lens.at(row) == 6);
        }
        {
            INFO("resumes from the published checkpoint");
            CHECK(batch->BlockTables().at("state").at(row)[0] == rotated[0]);
        }
        const PrefixHitStats at_third = scheduler_->GetHostCacheStats().prefix_hits;
        CHECK(at_third.device_hit_tokens == 6u);
        {
            INFO("third's KV ends at its hit");
            CHECK(at_third.unresumable_kv_tokens == 6u);
        }
        {
            INFO("no Host pool");
            CHECK(at_third.host_hit_tokens == 0u);
        }
        return;
    }
    FAIL("third was never scheduled");
}

// With a sliding-window group whose window at the junction was never cached, the cut there writes and publishes it.
class JunctionCutSlidingSuite : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.prefix_granularity = 2;
        cfg.device_allocator.total_pages = 64;
        cfg.host_allocator.total_pages = 64;
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.max_scheduled_tokens = 8;
        cfg.max_batch_size = 8;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.enable_l3_storage = false;
        cfg.disable_l2_cache = true;
        cfg.disable_prefix_cache = false;
        cfg.cache_groups = {
            MakeGroup("full", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kFull),
            MakeGroup("swa", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kSlidingWindow,
                      /*sliding_window_tokens=*/2),
            MakeGroup("state", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kState),
        };
        SetTestSnapshotPool(cfg);
        return cfg;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<JunctionCutSlidingSuite>,
                 "JunctionCutSlidingSuite.CutsAtTheFullHistoryCoverageWhenTheWindowThereIsGone") {
    RequestSpec seed = MakeRequestSpec("seed", /*num_pages=*/6);
    Submit(seed);
    PlanOnce();  // tokens 0..8: the window behind 6 slides out inside the chunk
    SendForwardDone("seed");
    PlanOnce();  // prompt end at token 12
    SendForwardDone("seed", {42});
    PlanOnce();  // first decode: the prompt-end checkpoint is published
    SendForwardDone("seed", {43});
    SendFinish("seed");
    PlanOnce();
    REQUIRE(scheduler_->WaitingSize() == 0u);
    REQUIRE(scheduler_->DecodingSize() == 0u);

    RequestSpec first = seed;
    first.request_id = "first";
    for (std::size_t i = 6; i < first.tokens.size(); ++i) {
        first.tokens[i] += 1000;
    }
    Submit(first);
    ExecutionPlan plan = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(plan);
    REQUIRE(batch != nullptr);
    REQUIRE(batch->request_ids == std::vector<std::string>{"first"});
    CHECK(batch->extend_prefix_lens == std::vector<std::int32_t>{0});
    {
        INFO("the chunk ends at the full-history coverage");
        CHECK(batch->input_lengths == std::vector<std::int32_t>{6});
    }
    SendForwardDone("first");
    plan = PlanOnce();  // publishes state@6 and first's window behind it
    batch = FindForwardBatch(plan);
    REQUIRE(batch != nullptr);
    REQUIRE(batch->request_ids == std::vector<std::string>{"first"});
    CHECK(batch->extend_prefix_lens.at(0) == 6);
    SendForwardDone("first", {7});

    RequestSpec third = seed;
    third.request_id = "third";
    for (std::size_t i = 6; i < third.tokens.size(); ++i) {
        third.tokens[i] += 3000;
    }
    Submit(third);
    for (int round = 0; round < 4; ++round) {
        plan = PlanOnce();
        batch = FindForwardBatch(plan);
        REQUIRE(batch != nullptr);
        const auto it = std::ranges::find(batch->request_ids, "third");
        if (it == batch->request_ids.end()) {
            continue;
        }
        const auto row = static_cast<std::size_t>(it - batch->request_ids.begin());
        {
            INFO("the junction's checkpoint and window are a hit");
            CHECK(batch->extend_prefix_lens.at(row) == 6);
        }
        return;
    }
    FAIL("third was never scheduled");
}

class JunctionCutSlidingHostSuite : public JunctionCutSlidingSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = JunctionCutSlidingSuite::MakeConfig();
        cfg.disable_l2_cache = false;
        return cfg;
    }
};

// The seed on the Host alone: its full-history run reaches 6 without a window, so `first` still cuts at 6.
TEST_CASE_METHOD(scheduler_test::Prepared<JunctionCutSlidingHostSuite>,
                 "JunctionCutSlidingHostSuite.HostOnlyFullHistoryCutsTheFirstChunkWhenTheWindowThereIsGone") {
    RequestSpec seed = MakeRequestSpec("seed", /*num_pages=*/6);
    Submit(seed);
    AckWriteBacks(PlanOnce());  // tokens 0..8
    SendForwardDone("seed");
    AckWriteBacks(PlanOnce());  // prompt end at token 12
    SendForwardDone("seed", {42});
    SendFinish("seed");
    AckWriteBacks(PlanOnce());
    REQUIRE(scheduler_->ClearL1Cache());

    RequestSpec first = seed;
    first.request_id = "first";
    for (std::size_t i = 6; i < first.tokens.size(); ++i) {
        first.tokens[i] += 1000;
    }
    Submit(first);
    ExecutionPlan plan = PlanOnce();
    AckWriteBacks(plan);
    const ForwardBatch* batch = FindForwardBatch(plan);
    REQUIRE(batch != nullptr);
    REQUIRE(batch->request_ids == std::vector<std::string>{"first"});
    CHECK(batch->extend_prefix_lens == std::vector<std::int32_t>{0});
    {
        INFO("the chunk ends at the Host's full-history run");
        CHECK(batch->input_lengths == std::vector<std::int32_t>{6});
    }
    SendForwardDone("first");
    plan = PlanOnce();  // publishes state@6 and first's window behind it
    AckWriteBacks(plan);
    batch = FindForwardBatch(plan);
    REQUIRE(batch != nullptr);
    REQUIRE(batch->request_ids == std::vector<std::string>{"first"});
    CHECK(batch->extend_prefix_lens.at(0) == 6);
    SendForwardDone("first", {7});

    RequestSpec third = seed;
    third.request_id = "third";
    for (std::size_t i = 6; i < third.tokens.size(); ++i) {
        third.tokens[i] += 3000;
    }
    Submit(third);
    for (int round = 0; round < 4; ++round) {
        plan = PlanOnce();
        AckWriteBacks(plan);
        batch = FindForwardBatch(plan);
        REQUIRE(batch != nullptr);
        const auto it = std::ranges::find(batch->request_ids, "third");
        if (it == batch->request_ids.end()) {
            continue;
        }
        const auto row = static_cast<std::size_t>(it - batch->request_ids.begin());
        {
            INFO("a later prompt resumes at the Host-reached junction");
            CHECK(batch->extend_prefix_lens.at(row) == 6);
        }
        return;
    }
    FAIL("third was never scheduled");
}

// A seed prefilled in chunks of 8 (windows cached only at 8 and its end), then `first` and `third` diverging from it.
class JunctionReachSuite : public SchedulerTestSuite {
protected:
    virtual bool WithState() const { return true; }
    virtual std::int32_t Window() const { return 2; }
    virtual std::int32_t Grain() const { return 1; }
    virtual Role ServingRole() const { return Role::kFused; }
    // The seed on the Host alone: L2 write-through on, and Run clears the Device cache after the seed.
    virtual bool HostOnlySeed() const { return false; }
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.role = ServingRole();
        cfg.prefix_granularity = 2;
        cfg.device_allocator.total_pages = 64;
        cfg.host_allocator.total_pages = 64;
        cfg.max_scheduled_tokens = 8;
        cfg.max_batch_size = 8;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.enable_l3_storage = false;
        cfg.disable_l2_cache = !HostOnlySeed();
        cfg.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        cfg.disable_prefix_cache = false;
        cfg.cache_groups = {
            MakeGroup("full", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kFull),
            MakeGroup("swa", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kSlidingWindow,
                      Window()),
        };
        if (WithState()) {
            cfg.cache_groups.push_back(
                MakeGroup("state", cfg.prefix_granularity, cfg.device_allocator.total_pages, AttnKind::kState));
            if (Grain() > 1) {
                cfg.cache_groups.back().checkpoint_granularity = Grain();
                cfg.state_checkpoint_in_forward = true;
            }
        }
        if (cfg.role != Role::kFused) {
            for (CacheGroupConfig& group : cfg.cache_groups) {
                group.transfer_policy = group.attn_kind == AttnKind::kState ? CacheTransferPolicy::LatestSnapshot
                                                                            : CacheTransferPolicy::FullSuffix;
            }
        }
        SetTestSnapshotPool(cfg);
        return cfg;
    }

    static RequestSpec Diverging(const RequestSpec& seed, const std::string& id, std::size_t diverge,
                                 std::int32_t offset) {
        RequestSpec spec = seed;
        spec.request_id = id;
        for (std::size_t i = diverge; i < spec.tokens.size(); ++i) {
            spec.tokens[i] += offset;
        }
        return spec;
    }

    // Prefills `id` to its prompt end, returning its chunks as {resumed, input} pairs.
    std::vector<std::pair<std::int32_t, std::int32_t>> PrefillAll(const std::string& id) {
        std::vector<std::pair<std::int32_t, std::int32_t>> chunks;
        for (int round = 0; round < 8; ++round) {
            const ExecutionPlan plan = PlanOnce();
            AckWriteBacks(plan);
            const ForwardBatch* batch = FindForwardBatch(plan);
            if (batch == nullptr || batch->NumExtends() == 0) {
                continue;
            }
            chunks.emplace_back(batch->extend_prefix_lens.at(0), batch->input_lengths.at(0));
            const bool left = batch->extend_prefix_lens[0] + batch->input_lengths[0] < batch->prefill_lengths[0];
            SendForwardDone(id, left ? std::vector<std::int32_t>{} : std::vector<std::int32_t>{42});
            if (!left) {
                break;
            }
        }
        return chunks;
    }

    // The seed, finished; then `first` prefilled; then the prefix `third` resumes at.
    struct Outcome {
        std::vector<std::pair<std::int32_t, std::int32_t>> first_chunks;
        std::int32_t third_resumed{-1};
        std::uint64_t unresumable_kv{0};
    };
    Outcome Run(std::int32_t seed_pages, std::size_t diverge) {
        const RequestSpec seed = MakeRequestSpec("seed", seed_pages);
        Submit(seed);
        PrefillAll("seed");
        AckWriteBacks(PlanOnce());
        SendForwardDone("seed", {43});
        SendFinish("seed");
        AckWriteBacks(PlanOnce());
        if (HostOnlySeed()) {
            CHECK(scheduler_->ClearL1Cache());
        }
        Outcome out;
        Submit(Diverging(seed, "first", diverge, 1000));
        out.first_chunks = PrefillAll("first");
        Submit(Diverging(seed, "third", diverge, 3000));
        for (int round = 0; round < 6 && out.third_resumed < 0; ++round) {
            const ExecutionPlan plan = PlanOnce();
            AckWriteBacks(plan);
            const ForwardBatch* batch = FindForwardBatch(plan);
            if (batch == nullptr) {
                continue;
            }
            const auto it = std::ranges::find(batch->request_ids, "third");
            if (it != batch->request_ids.end() && batch->NumExtends() > 0) {
                out.third_resumed =
                    batch->extend_prefix_lens.at(static_cast<std::size_t>(it - batch->request_ids.begin()));
            }
        }
        out.unresumable_kv = scheduler_->GetHostCacheStats().prefix_hits.unresumable_kv_tokens;
        return out;
    }
    using Chunks = std::vector<std::pair<std::int32_t, std::int32_t>>;
};

// A sliding-only model has no checkpoint to publish, so no junction reaches past the missing window.
class JunctionReachSlidingOnlySuite : public JunctionReachSuite {
protected:
    bool WithState() const override { return false; }
};

TEST_CASE_METHOD(scheduler_test::Prepared<JunctionReachSlidingOnlySuite>,
                 "JunctionReachSlidingOnlySuite.AMissingWindowCutsNothingWithoutAStateGroup") {
    const Outcome out = Run(/*seed_pages=*/6, /*diverge=*/6);
    CHECK(out.first_chunks == (Chunks{{0, 8}, {8, 4}}));
    CHECK(out.third_resumed == 0);
    CHECK(out.unresumable_kv == 0u);
}

// A window wider than a page: first resumes at the seed's chunk end 8 and needs no extra cut at 10.
class JunctionReachSlidingOnlyWideSuite : public JunctionReachSlidingOnlySuite {
protected:
    std::int32_t Window() const override { return 4; }
};

TEST_CASE_METHOD(scheduler_test::Prepared<JunctionReachSlidingOnlyWideSuite>,
                 "JunctionReachSlidingOnlyWideSuite.AWideWindowAddsNoPrefillRoundWithoutAStateGroup") {
    const Outcome out = Run(/*seed_pages=*/8, /*diverge=*/10);
    CHECK(out.first_chunks == (Chunks{{8, 8}}));
    CHECK(out.third_resumed == 8);
    CHECK(out.unresumable_kv == 0u);
}

// A restricted State group (G = 4): the coverage 10 is off the grid, so the junction stays at 8.
class JunctionReachRestrictedSuite : public JunctionReachSuite {
protected:
    std::int32_t Grain() const override { return 4; }
};

TEST_CASE_METHOD(scheduler_test::Prepared<JunctionReachRestrictedSuite>,
                 "JunctionReachRestrictedSuite.TheJunctionStaysOnTheCheckpointGrid") {
    const Outcome out = Run(/*seed_pages=*/8, /*diverge=*/10);
    CHECK(out.first_chunks == (Chunks{{0, 8}, {8, 8}}));
    CHECK(out.third_resumed == 8);
    CHECK(out.unresumable_kv == 8u);
}

// The same with the seed on the Host alone: the Host's reach stays on the grid at 8 too.
class JunctionReachRestrictedHostSuite : public JunctionReachRestrictedSuite {
protected:
    bool HostOnlySeed() const override { return true; }
};

TEST_CASE_METHOD(scheduler_test::Prepared<JunctionReachRestrictedHostSuite>,
                 "JunctionReachRestrictedHostSuite.TheHostReachStaysOnTheCheckpointGrid") {
    const Outcome out = Run(/*seed_pages=*/8, /*diverge=*/10);
    CHECK(out.third_resumed == 8);
    CHECK(out.unresumable_kv == 8u);
}

// A sliding-only model with the seed on the Host alone makes no junction past a missing window either.
class JunctionReachSlidingOnlyHostSuite : public JunctionReachSlidingOnlySuite {
protected:
    bool HostOnlySeed() const override { return true; }
};

TEST_CASE_METHOD(scheduler_test::Prepared<JunctionReachSlidingOnlyHostSuite>,
                 "JunctionReachSlidingOnlyHostSuite.AHostMissingWindowCutsNothingWithoutAStateGroup") {
    const Outcome out = Run(/*seed_pages=*/6, /*diverge=*/6);
    CHECK(out.first_chunks == (Chunks{{0, 8}, {8, 4}}));
    CHECK(out.third_resumed == 0);
    CHECK(out.unresumable_kv == 0u);
}

// The D role's probe leaves the State groups out, so a missing window makes no junction there either.
class JunctionReachDecodeRoleSuite : public JunctionReachSuite {
protected:
    Role ServingRole() const override { return Role::kD; }
    void SubmitBootstrapped(const RequestSpec& spec) {
        Submit(spec);
        ExecutionEvent event;
        event.With(pd::BootstrappedEvent{spec.request_id});
        scheduler_->Advance(std::move(event));
    }
    void Land(const std::string& id) {
        ExecutionEvent event;
        event.With(pd::RemotePrefillDoneEvent{id, 30000});
        scheduler_->Advance(std::move(event));
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<JunctionReachDecodeRoleSuite>,
                 "JunctionReachDecodeRoleSuite.AMissingWindowMakesNoJunctionOnTheDecodeRole") {
    const RequestSpec seed = MakeRequestSpec("seed", /*num_pages=*/6);
    SubmitBootstrapped(seed);
    ExecutionPlan plan = PlanOnce();
    REQUIRE(FindRemoteAdmission(plan) != nullptr);
    Land("seed");
    PlanOnce();
    SendForwardDone("seed", {43});
    SendFinish("seed");
    PlanOnce();
    REQUIRE(scheduler_->DecodingSize() == 0u);

    SubmitBootstrapped(Diverging(seed, "first", 6, 1000));
    plan = PlanOnce();
    const ForwardBatch* admission = FindRemoteAdmission(plan);
    REQUIRE(admission != nullptr);
    REQUIRE(admission->request_ids == std::vector<std::string>{"first"});
    CHECK(scheduler_->GetHostCacheStats().prefix_hits.unresumable_kv_tokens == 0u);
}

class JunctionCutHostSuite : public JunctionCutSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = JunctionCutSuite::MakeConfig();
        cfg.disable_l2_cache = false;
        return cfg;
    }
};

// The same prompts with the seed on Host alone: the Host's KV reaches 6 but
// it holds no state checkpoint there, so `first` resumes at the Device's
// empty match, its first chunk is cut at the Host's KV reach, and `third`
// resumes at the checkpoint published there.
TEST_CASE_METHOD(scheduler_test::Prepared<JunctionCutHostSuite>,
                 "JunctionCutHostSuite.HostOnlyKvCutsTheFirstChunkAtTheJunction") {
    RequestSpec seed = MakeRequestSpec("seed", /*num_pages=*/6);
    Submit(seed);
    AckWriteBacks(PlanOnce());  // chunk end at token 8
    SendForwardDone("seed");
    AckWriteBacks(PlanOnce());  // prompt end at token 12
    SendForwardDone("seed", {42});
    SendFinish("seed");
    AckWriteBacks(PlanOnce());
    {
        INFO("six KV pages and state@12");
        REQUIRE(scheduler_->HostPoolCachedBlocks() == 7);
    }
    REQUIRE(scheduler_->ClearL1Cache());
    // The clear evicts the six pages and state@12; Host holds all seven.
    const CacheEvictor::DeviceEvictionCounts flushed = scheduler_->GetHostCacheStats().device_evictions.flush;
    CHECK(flushed.blocks == 7u);
    CHECK(flushed.host_resident == 7u);

    RequestSpec first = seed;
    first.request_id = "first";
    for (std::size_t i = 6; i < first.tokens.size(); ++i) {
        first.tokens[i] += 1000;
    }
    Submit(first);
    ExecutionPlan plan = PlanOnce();
    AckWriteBacks(plan);
    const ForwardBatch* batch = FindForwardBatch(plan);
    REQUIRE(batch != nullptr);
    REQUIRE(batch->request_ids == std::vector<std::string>{"first"});
    CHECK(batch->extend_prefix_lens == std::vector<std::int32_t>{0});
    {
        INFO("the chunk ends at the junction");
        CHECK(batch->input_lengths == std::vector<std::int32_t>{6});
    }
    SendForwardDone("first");
    const PrefixHitStats at_first = scheduler_->GetHostCacheStats().prefix_hits;
    {
        INFO("first's six Host KV tokens are recomputed");
        CHECK(at_first.unresumable_kv_tokens == 6u);
    }
    CHECK(at_first.host_hit_tokens == 0u);

    // The next chunk's admission publishes the junction's natural checkpoint
    // (state@6) over the KV the Host already holds.
    plan = PlanOnce();
    AckWriteBacks(plan);
    batch = FindForwardBatch(plan);
    REQUIRE(batch != nullptr);
    REQUIRE(batch->request_ids == std::vector<std::string>{"first"});
    CHECK(batch->extend_prefix_lens.at(0) == 6);
    const std::int32_t checkpoint = batch->BlockTables().at("state").at(0)[0];
    SendForwardDone("first", {7});

    // `third` shares the same six tokens and resumes at the junction.
    RequestSpec third = seed;
    third.request_id = "third";
    for (std::size_t i = 6; i < third.tokens.size(); ++i) {
        third.tokens[i] += 3000;
    }
    Submit(third);
    for (int round = 0; round < 4; ++round) {
        plan = PlanOnce();
        AckWriteBacks(plan);
        batch = FindForwardBatch(plan);
        REQUIRE(batch != nullptr);
        const auto it = std::ranges::find(batch->request_ids, "third");
        if (it == batch->request_ids.end()) {
            continue;
        }
        const auto row = static_cast<std::size_t>(it - batch->request_ids.begin());
        {
            INFO("the junction checkpoint is a hit");
            CHECK(batch->extend_prefix_lens.at(row) == 6);
        }
        {
            INFO("resumes from the published checkpoint");
            CHECK(batch->BlockTables().at("state").at(row)[0] == checkpoint);
        }
        const PrefixHitStats at_third = scheduler_->GetHostCacheStats().prefix_hits;
        CHECK(at_third.device_hit_tokens == 6u);
        {
            INFO("the Device holds the junction's KV and checkpoint");
            CHECK(at_third.host_hit_tokens == 0u);
        }
        return;
    }
    FAIL("third was never scheduled");
}

TEST_CASE("CacheProgressTest.RemotePrefillPreservesDecodeReserve") {
    BlockPool pool(/*num_lcm_blocks=*/8, {1});
    std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    ReqPoolAllocator req_pool{4};

    RequestSpec spec{.request_id = "r1", .tokens = MakeAlignedTokens(/*num_pages=*/2, /*granularity=*/2)};
    Request request{spec, /*prefix_granularity=*/2, /*awaits_bootstrap=*/true};
    request.Apply(fsm::BootstrappedEvent{});
    std::vector<BlockTable> tables(coordinator.NumGroups());
    const std::optional<AdmissionResult> admission =
        AdmitForTest(coordinator, tables, GroupDemand{.extent = DenseGrowth{4}, .reserve_tokens = 3});
    REQUIRE(admission);

    request.Apply(fsm::SchedulePrefillFirstChunkEvent{
        /*tokens_this_round=*/4,
        /*reserve_num_tokens_in_next_schedule_event=*/3, &req_pool, fsm::PrefillSource::kRemote, &coordinator,
        std::move(tables),
        /*hit_tokens=*/0, fsm::CacheProgress{fsm::CacheHistory{.access_epoch = admission->access_epoch}},
        /*copy_in_blocks=*/{},
        /*load_pairs=*/{}, /*awaits_result=*/false});
    REQUIRE(request.Is<fsm::RemotePrefilling>());

    request.Apply(fsm::RemotePrefillDoneEvent{/*token=*/42});

    REQUIRE(request.Is<fsm::PrefillDone>());
    CHECK(request.ReserveNumTokensInNextScheduleEvent() == 3);
}

TEST_CASE("RetractionStateFsmTest.ADecodingVictimSuspendsAndResumesDecodingWithTheSameTokens") {
    BlockPool device_pool(/*num_lcm_blocks=*/12, {1});
    BlockPool snapshot_pool(/*num_lcm_blocks=*/12, {1});
    std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
    };
    CacheCoordinator coordinator = MakeCoordinator(specs, 2, device_pool, /*enable_l3_storage=*/false,
                                                   /*host_pool=*/nullptr, /*disk_pool=*/nullptr, &snapshot_pool,
                                                   /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    ReqPoolAllocator req_pool{4};
    SnapshotSlotAllocator slots{4};
    RequestSpec spec{.request_id = "r1", .tokens = MakeAlignedTokens(/*num_pages=*/2, /*granularity=*/2)};
    Request request{spec, /*prefix_granularity=*/2, /*awaits_bootstrap=*/true};
    request.Apply(fsm::BootstrappedEvent{});
    std::vector<BlockTable> tables(coordinator.NumGroups());
    auto admission = AdmitForTest(coordinator, tables, GroupDemand{.extent = DenseGrowth{4}, .reserve_tokens = 1});
    REQUIRE(admission);
    request.Apply(fsm::SchedulePrefillFirstChunkEvent{
        /*tokens_this_round=*/4,
        /*reserve_num_tokens_in_next_schedule_event=*/1,
        &req_pool,
        fsm::PrefillSource::kRemote,
        &coordinator,
        std::move(tables),
        /*hit_tokens=*/0,
        fsm::CacheProgress{fsm::CacheHistory{.access_epoch = admission->access_epoch}},
        /*copy_in_blocks=*/{},
        /*load_pairs=*/{},
        /*awaits_result=*/false,
    });
    request.Apply(fsm::RemotePrefillDoneEvent{/*token=*/42});
    request.Apply(fsm::ScheduleDecodeEvent{/*decode_input_tokens=*/1, DecodeSlotIndex{}});
    coordinator.ConsumeReservedTokens(request.BlockTablesRef(), 1);
    REQUIRE(request.Is<fsm::Decoding>());
    REQUIRE(request.TokenSize() == 5);

    RetractForTest(request, coordinator, slots, /*epoch=*/1);
    REQUIRE(request.Is<fsm::Retracted>());
    {
        INFO("no rebase: the prompt window is intact");
        CHECK(request.PrefillSize() == 4);
    }
    CHECK(request.TokenSize() == 5);
    CHECK_FALSE(request.HoldsPages());
    CHECK(device_pool.NumEmptyLcmBlocks() == device_pool.NumLcmBlocks());
    {
        INFO("the request pool slot is released");
        CHECK(req_pool.AvailableSlots() == 4);
    }
    const auto* retracted = request.GetIf<fsm::Retracted>();
    REQUIRE(std::holds_alternative<fsm::ResumeDecoding>(retracted->shape));
    CHECK_NOTHROW(request.NotePrefillDeferred());
    CHECK(retracted->ResumesGeneration());
    {
        INFO("the progress survives");
        CHECK(retracted->cache_progress.access_epoch == admission->access_epoch);
    }

    // The restore rebuilds the tables and takes a request pool slot again;
    // the request is not schedulable until the copy's ACK.
    std::vector<BlockTable> restored(coordinator.NumGroups());
    std::vector<GroupDemand> demands{GroupDemand{.table = &restored[0], .extent = DenseGrowth{0}, .reserve_tokens = 1}};
    const AdmissionOutcome outcome =
        coordinator.Restore(retracted->image, demands, /*copy_in_point=*/std::nullopt, admission->access_epoch);
    const auto* restore = std::get_if<AdmissionResult>(&outcome);
    REQUIRE(restore != nullptr);
    {
        INFO("the 4 computed prompt tokens; the decode input has no KV yet");
        REQUIRE(restore->snapshot_pairs.size() == 2u);
    }
    request.Apply(
        fsm::ScheduleRestoreEvent{&coordinator, std::move(restored), /*copy_in_blocks=*/{}, /*restore_op=*/3});
    REQUIRE(request.Is<fsm::Restoring>());
    CHECK(request.HoldsPages());
    CHECK(request.ResultsInFlight() == 0);
    CHECK(request.GetIf<fsm::Restoring>()->restore_op == 3u);
    {
        INFO("the image lives until the ACK");
        CHECK(snapshot_pool.NumEmptyLcmBlocks() == 12 - 2);
    }

    request.Apply(fsm::RestoreDoneEvent{req_pool.Allocate(), DecodeSlotIndex{}});
    REQUIRE(request.Is<fsm::Decoding>());
    CHECK(request.TokenSize() == 5);
    CHECK(request.NumComputedTokens() == 4);
    CHECK(request.ReserveNumTokensInNextScheduleEvent() == 1);
    {
        INFO("the imaged pages plus the re-reserved decode slot");
        CHECK(request.BlockTablesRef()[0].NumBlocks() == 3);
    }
    {
        INFO("the blob slot returns with the image");
        CHECK(slots.AvailableSlots() == 4);
    }
    {
        INFO("the first decode must carry its token: the new slot has no capture");
        CHECK(request.ResumedByRestore());
    }
    request.Apply(fsm::ScheduleDecodeEvent{/*decode_input_tokens=*/1, DecodeSlotIndex{}});
    {
        INFO("consumed by the first decode");
        CHECK_FALSE(request.ResumedByRestore());
    }
    // The restore op's pairs (held by the transfer manager in production) are
    // the last owners of the image blocks.
    CHECK(snapshot_pool.NumEmptyLcmBlocks() == 12 - 2);
}

// Drive the FSM directly to pin the PrefillDone retract overload.
TEST_CASE("SnapshotRetractEvent.APrefillDoneVictimResumesAsPrefillDone") {
    BlockPool pool(/*num_lcm_blocks=*/8, {1, 1});
    BlockPool snapshot_pool(/*num_lcm_blocks=*/8, {1, 1});
    std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = 4,
                       .cache_blocks_per_lcm_block = 1,
                       .block_granularity = 2},
    };
    CacheCoordinator coordinator = MakeCoordinator(
        specs, 2, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr, &snapshot_pool,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    ReqPoolAllocator req_pool{4};
    SnapshotSlotAllocator slots{4};

    RequestSpec spec{.request_id = "r1", .tokens = MakeAlignedTokens(/*num_pages=*/2, /*granularity=*/2)};
    Request request{spec, /*prefix_granularity=*/2, /*awaits_bootstrap=*/false};
    std::vector<BlockTable> tables(coordinator.NumGroups());
    const std::optional<AdmissionResult> admission = AdmitForTest(coordinator, tables, /*num_tokens=*/4);
    REQUIRE(admission);

    // Whole 4-token prompt in one chunk -> PrefillDone: holds pages, no decode yet.
    request.Apply(fsm::SchedulePrefillFirstChunkEvent{
        /*tokens_this_round=*/4,
        /*reserve_num_tokens_in_next_schedule_event=*/1, &req_pool, fsm::PrefillSource::kLocal, &coordinator,
        std::move(tables),
        /*hit_tokens=*/0, fsm::CacheProgress{fsm::CacheHistory{.access_epoch = admission->access_epoch}},
        /*copy_in_blocks=*/{},
        /*load_pairs=*/{}, /*awaits_result=*/false});
    REQUIRE(request.Is<fsm::PrefillDone>());
    CHECK(request.CacheProgress().access_epoch == admission->access_epoch);
    REQUIRE(pool.NumEmptyLcmBlocks() < 8);

    // The last chunk's ExtendResult lands while still PrefillDone.
    request.Apply(fsm::ExtendResultEvent{{42}, /*deferred_destination=*/false});

    RetractForTest(request, coordinator, slots, /*epoch=*/1);
    CHECK(request.Is<fsm::Retracted>());
    {
        INFO("the retract must release every page");
        CHECK(pool.NumEmptyLcmBlocks() == 8);
    }
    CHECK(request.TokenSize() == 5);
    {
        INFO("the sampled token is not folded into the prompt");
        CHECK(request.PrefillSize() == 4);
    }
    const auto* retracted = request.GetIf<fsm::Retracted>();
    const auto* shape = std::get_if<fsm::ResumePrefillDone>(&retracted->shape);
    REQUIRE(shape != nullptr);
    CHECK_NOTHROW(request.NotePrefillDeferred());
    CHECK(shape->window.begin + shape->window.size == 4);
    {
        INFO("every group is imaged");
        CHECK(retracted->image.tables.size() == 2u);
    }
    CHECK(retracted->image.tables[0].slots.size() == 2u);
    CHECK(retracted->image.tables[1].slots.size() == 2u);

    std::vector<BlockTable> restored(coordinator.NumGroups());
    std::vector<GroupDemand> demands{
        GroupDemand{.table = &restored[0], .extent = DenseGrowth{0}, .reserve_tokens = 1},
        GroupDemand{.table = &restored[1], .extent = DenseGrowth{0}, .reserve_tokens = 1},
    };
    REQUIRE(std::holds_alternative<AdmissionResult>(
        coordinator.Restore(retracted->image, demands, /*copy_in_point=*/std::nullopt, admission->access_epoch)));
    request.Apply(
        fsm::ScheduleRestoreEvent{&coordinator, std::move(restored), /*copy_in_blocks=*/{}, /*restore_op=*/1});
    request.Apply(fsm::RestoreDoneEvent{req_pool.Allocate(), DecodeSlotIndex{}});
    REQUIRE(request.Is<fsm::PrefillDone>());
    CHECK(request.NumComputedTokens() == 4);
    {
        INFO("the bootstrap token for its first decode is still there");
        CHECK(request.LastToken() == 42);
    }
    {
        INFO("and that decode carries it explicitly on every role");
        CHECK(request.ResumedByRestore());
    }
}

}  // namespace tokenspeed::test
