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
        ASSERT_EQ(scheduler_->AvailableLcmBlocks(), 14);
        Submit(MakeRequestSpec("a", /*num_pages=*/3));
        Submit(MakeRequestSpec("b", /*num_pages=*/2, /*start=*/101));

        ExecutionPlan prefill = PlanOnce();
        const ForwardBatch* prefill_op = FindForwardBatch(prefill);
        ASSERT_NE(prefill_op, nullptr);
        ASSERT_EQ(prefill_op->request_ids.size(), 2u);
        ASSERT_EQ(scheduler_->AvailableLcmBlocks(), 0);
        SendForwardDone("a", {42});
        SendForwardDone("b", {142});

        // Both decode transitions consume their reservations: free 0.
        ExecutionPlan decode = PlanOnce();
        const ForwardBatch* decode_op = FindForwardBatch(decode);
        ASSERT_NE(decode_op, nullptr);
        ASSERT_EQ(decode_op->request_ids.size(), 2u);
        ASSERT_EQ(scheduler_->AvailableLcmBlocks(), 0);
        SendForwardDone("a", {43});   // 8 tokens = a's capacity
        SendForwardDone("b", {143});  // 6 tokens = b's capacity

        // Both next steps still fit their tail pages (0 fresh blocks).
        ExecutionPlan tail_round = PlanOnce();
        const ForwardBatch* tail_op = FindForwardBatch(tail_round);
        ASSERT_NE(tail_op, nullptr);
        ASSERT_EQ(tail_op->request_ids.size(), 2u);
        SendForwardDone("a", {44});   // 9 tokens: past capacity
        SendForwardDone("b", {144});  // 7 tokens: past capacity

        // The first fully blocked round retracts "a" (4 pages x 2 groups free
        // 8 blocks against b's 6) and, a being the blocker itself, grants a
        // page pair to the other blocked decode, b, in the same round.
        retract_round_ = PlanOnce();
        const ForwardBatch* retract_op = FindForwardBatch(retract_round_);
        ASSERT_NE(retract_op, nullptr);
        ASSERT_EQ(retract_op->request_ids, std::vector<std::string>{"b"});
        ASSERT_EQ(scheduler_->AvailableLcmBlocks(), 8 - 2) << "a's 4 pages x 2 groups return; b takes a pair";
        ASSERT_EQ(scheduler_->WaitingSize(), 1u) << "a is suspended with its image";
        ASSERT_EQ(scheduler_->DecodingSize(), 1u);
        ASSERT_NE(FindSnapshotStore(retract_round_), nullptr);
        SendForwardDone("b", {145});  // 8 tokens; b is quiescent again
    }

    ExecutionPlan retract_round_;
};

TEST_F(RetractSuite, DecodingVictimResumesDecodingWithTheSameTokens) {
    DriveToRetractOfA();
    EXPECT_EQ(scheduler_->RequestTokenSize("a"), 9);
    EXPECT_EQ(scheduler_->SnapshotPoolFreeBlocks(), 14 - 8) << "8 computed tokens = 4 pages x 2 groups imaged";

    // The survivor proceeds on the freed pages while a waits; its image is
    // acknowledged meanwhile.
    ExecutionPlan resumed = PlanOnce();
    const ForwardBatch* resumed_op = FindForwardBatch(resumed);
    ASSERT_NE(resumed_op, nullptr);
    ASSERT_EQ(resumed_op->request_ids, std::vector<std::string>{"b"});
    AckImageStores(retract_round_);
    SendForwardDone("b", {146});
    SendFinish("b");

    // b reaped -> a is restored: no forward, one restore op for its 8 pages
    // plus the decode slot it needs next.
    ExecutionPlan readmit = PlanOnce();
    ASSERT_TRUE(FindForwardBatch(readmit)->request_ids.empty());
    const SnapshotRestoreBatch* restore = FindRestore(readmit);
    ASSERT_NE(restore, nullptr);
    ASSERT_EQ(restore->request_ids, std::vector<std::string>{"a"});
    EXPECT_EQ(restore->src_pages.at(0).size(), 8u);
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), 14 - 10) << "4 imaged pages + 1 decode slot, per group";
    AckRestores(readmit);
    EXPECT_EQ(scheduler_->SnapshotPoolFreeBlocks(), 14);

    ExecutionPlan decode = PlanOnce();
    const ForwardBatch* decode_op = FindForwardBatch(decode);
    ASSERT_NE(decode_op, nullptr);
    ASSERT_EQ(decode_op->request_ids, std::vector<std::string>{"a"});
    EXPECT_EQ(decode_op->NumExtends(), 0u) << "a decoding victim resumes with a decode step";
    EXPECT_EQ(decode_op->prefill_lengths.at(0), 6) << "the prompt window is not rebased";
    EXPECT_EQ(decode_op->input_lengths.at(0), 1);
    EXPECT_EQ(decode_op->decode_input_ids.at(0), 44)
        << "the first decode after a restore carries its input: the new slot holds no in-flight capture";
    SendForwardDone("a", {45});
    ExecutionPlan second = PlanOnce();
    const ForwardBatch* second_op = FindForwardBatch(second);
    ASSERT_NE(second_op, nullptr);
    ASSERT_EQ(second_op->request_ids, std::vector<std::string>{"a"});
    EXPECT_EQ(second_op->decode_input_ids.at(0), -1) << "from then on the fused decode reads its own capture";
    SendForwardDone("a", {46});
    SendFinish("a");
    PlanOnce();
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), 14) << "pool balances after the full retract cycle";
}

TEST_F(RetractSuite, ARestoreWaitsForBothStoreAcksAndNeverRunsAPrefill) {
    DriveToRetractOfA();
    SendFinish("b");
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), 14);

    // The pool is free, but a's image has not landed: no restore yet, and no
    // prefill of a's tokens either.
    for (int round = 0; round < 3; ++round) {
        ExecutionPlan waiting = PlanOnce();
        EXPECT_TRUE(FindForwardBatch(waiting)->request_ids.empty());
        EXPECT_EQ(FindRestore(waiting), nullptr) << "round " << round;
        EXPECT_EQ(scheduler_->WaitingSize(), 1u);
    }
    AckImageStores(retract_round_);
    ExecutionPlan readmit = PlanOnce();
    ASSERT_NE(FindRestore(readmit), nullptr);
    EXPECT_TRUE(FindForwardBatch(readmit)->request_ids.empty());
}

TEST_F(RetractSuite, AFlushIsRefusedWhileARequestIsSuspendedWithASnapshotOnlyImage) {
    // Without a Host cache the whole image rides the snapshot pool, which no
    // prefix index sees: once the stores are acknowledged and the survivor
    // is gone, nothing is in flight and no cached block is pinned -- only the
    // suspended request itself stands between a flush and KV that would be
    // restored under new weights.
    DriveToRetractOfA();
    AckImageStores(retract_round_);
    SendFinish("b");
    ASSERT_EQ(scheduler_->RetractedSize(), 1u);
    ASSERT_EQ(scheduler_->HostPoolPinnedBlocks(), 0) << "no Host cache: the image is visible through no pin";
    EXPECT_FALSE(scheduler_->CanClearCache());
    EXPECT_FALSE(scheduler_->ClearCache());
    EXPECT_FALSE(scheduler_->ClearL1Cache());

    // Restoring counts as suspended too: the image is still the request's KV.
    ExecutionPlan readmit = PlanOnce();
    ASSERT_NE(FindRestore(readmit), nullptr);
    EXPECT_FALSE(scheduler_->CanClearCache());
    AckRestores(readmit);
    ASSERT_EQ(scheduler_->RetractedSize(), 0u);

    // With the request resumed and then finished, the flush goes through.
    SendFinish("a");
    PlanOnce();
    EXPECT_TRUE(scheduler_->CanClearCache());
    EXPECT_TRUE(scheduler_->ClearCache());
}

TEST_F(RetractSuite, AbortWhileRetractedReleasesTheImage) {
    DriveToRetractOfA();
    EXPECT_EQ(scheduler_->SnapshotPoolFreeBlocks(), 14 - 8);
    SendAbortEvent("a");
    EXPECT_EQ(scheduler_->WaitingSize(), 0u);
    EXPECT_EQ(scheduler_->SnapshotPoolFreeBlocks(), 14 - 8) << "the in-flight store still pins its destinations";
    AckImageStores(retract_round_);
    EXPECT_EQ(scheduler_->SnapshotPoolFreeBlocks(), 14) << "the ACK of an aborted victim's store frees the pool";
    EXPECT_EQ(FindRestore(PlanOnce()), nullptr) << "an aborted victim is never restored";
}

TEST_F(RetractSuite, AbortWhileRestoringFreesPagesOnceTheCopyIsAcknowledged) {
    DriveToRetractOfA();
    AckImageStores(retract_round_);
    SendFinish("b");
    ExecutionPlan readmit = PlanOnce();
    ASSERT_NE(FindRestore(readmit), nullptr);
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), 14 - 10);

    SendAbortEvent("a");
    EXPECT_EQ(scheduler_->WaitingSize(), 0u);
    // The copy may still be writing the pages: the op pins both ends until
    // its ACK, so the pages are not re-granted meanwhile.
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), 14 - 8) << "the decode slot freed; the 8 copy destinations are pinned";
    EXPECT_EQ(scheduler_->SnapshotPoolFreeBlocks(), 14 - 8);
    AckRestores(readmit);
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), 14);
    EXPECT_EQ(scheduler_->SnapshotPoolFreeBlocks(), 14);
    PlanOnce();
    EXPECT_EQ(scheduler_->WaitingSize(), 0u);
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

TEST_F(SlotPinSuite, AnAbortWhileRestoringKeepsTheRowAndSlotUntilTheAck) {
    DriveToRetractOfA();
    AckImageStores(retract_round_);
    SendFinish("b");
    const ExecutionPlan readmit = PlanOnce();
    const SnapshotRestoreBatch* restore = FindRestore(readmit);
    ASSERT_NE(restore, nullptr);
    const std::int32_t restored_row = restore->request_pool_indices.at(0);
    ASSERT_EQ(restore->snapshot_slots.at(0), 1) << "the one blob slot";

    // The client gives up while the import is still writing row and slot:
    // both stay with the op. A newcomer takes the other row; a second one
    // finds none until the ACK.
    const std::int32_t device_free_restoring = scheduler_->AvailableLcmBlocks();
    SendAbortEvent("a");
    EXPECT_EQ(scheduler_->WaitingSize(), 0u);
    EXPECT_EQ(scheduler_->SnapshotPoolFreeBlocks(), 14 - 8) << "the image's pool blocks are the copy's sources";
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), device_free_restoring + 2)
        << "only the decode slots return now; the 8 copy destinations stay pinned";
    Submit(MakeRequestSpec("c", /*num_pages=*/1, /*start=*/201));
    const ExecutionPlan admit_c = PlanOnce();
    const ForwardBatch* c_op = FindForwardBatch(admit_c);
    ASSERT_NE(c_op, nullptr);
    ASSERT_EQ(c_op->request_ids, std::vector<std::string>{"c"});
    EXPECT_NE(c_op->request_pool_indices.at(0), restored_row) << "the row being imported into is not re-granted";
    SendForwardDone("c", {207});
    Submit(MakeRequestSpec("d", /*num_pages=*/1, /*start=*/301));
    const ExecutionPlan no_row = PlanOnce();
    EXPECT_EQ(FindForwardBatch(no_row)->request_ids, std::vector<std::string>{"c"}) << "d waits for a row";
    SendForwardDone("c", {208});

    AckRestores(readmit);
    const ExecutionPlan admit_d = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(admit_d);
    ASSERT_NE(batch, nullptr);
    const auto d_row = std::ranges::find(batch->request_ids, "d");
    ASSERT_NE(d_row, batch->request_ids.end()) << "the ACK returned the row";
    EXPECT_EQ(
        batch->request_pool_indices.at(static_cast<std::size_t>(std::distance(batch->request_ids.begin(), d_row))),
        restored_row);
    EXPECT_EQ(scheduler_->SnapshotPoolFreeBlocks(), 14) << "the image is gone with the ACK";
}

class SlotPinKnobSuite : public SlotPinSuite {
protected:
    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg = SlotPinSuite::MakeConfig();
        cfg.debug_force_retraction_interval = 5;  // plan 5 strikes right after DriveToRetractOfA's plan 4
        return cfg;
    }
};

TEST_F(SlotPinKnobSuite, AnAbortWhileRetractedKeepsTheBlobSlotUntilTheStoreAck) {
    DriveToRetractOfA();  // a is Retracted on the one blob slot; its tail store is in flight
    SendAbortEvent("a");
    EXPECT_EQ(scheduler_->RetractedSize(), 0u);

    // Plan 5: the knob arms b, but the slot is still the in-flight store's,
    // so the forced retraction is refused and b decodes on.
    const ExecutionPlan p5 = PlanOnce();
    EXPECT_EQ(scheduler_->RetractedSize(), 0u) << "no blob slot: the export into it has not been acknowledged";
    EXPECT_EQ(FindSnapshotStore(p5), nullptr);
    EXPECT_TRUE(p5.aborts.empty()) << "a forced retraction refused before its publication aborts nobody";
    ASSERT_EQ(FindForwardBatch(p5)->request_ids, std::vector<std::string>{"b"});
    SendForwardDone("b", {146});

    // The ACK returns the slot; the knob's next strike retracts b onto it.
    AckImageStores(retract_round_);
    for (int plan = 6; plan < 10; ++plan) {
        const ExecutionPlan decode = PlanOnce();
        ASSERT_EQ(FindForwardBatch(decode)->request_ids, std::vector<std::string>{"b"});
        SendForwardDone("b", {140 + plan});
    }
    const ExecutionPlan p10 = PlanOnce();
    EXPECT_EQ(scheduler_->RetractedSize(), 1u);
    const SnapshotStoreBatch* store = FindSnapshotStore(p10);
    ASSERT_NE(store, nullptr);
    EXPECT_EQ(store->request_ids, std::vector<std::string>{"b"});
    EXPECT_EQ(store->snapshot_slots.at(0), 1) << "the slot the aborted image held";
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
        ASSERT_EQ(scheduler_->AvailableLcmBlocks(), 0);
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

TEST_F(SmallerCandidateFitsSuite, ACandidateWhoseImageFitsIsRetractedInsteadOfAbortingTheNewest) {
    DriveToTheBlockedRound();
    // The victim policy would take a (8 releasable blocks against b's 6),
    // but a's image does not fit the six-block pool and b's does: b is
    // retracted, nobody is aborted, and a's blocked decode gets b's pages.
    const ExecutionPlan round = PlanOnce();
    EXPECT_TRUE(round.aborts.empty());
    EXPECT_EQ(scheduler_->RetractedSize(), 1u);
    EXPECT_EQ(scheduler_->RequestTokenSize("b"), 7) << "b is the one suspended";
    const SnapshotStoreBatch* store = FindSnapshotStore(round);
    ASSERT_NE(store, nullptr);
    EXPECT_EQ(store->request_ids, std::vector<std::string>{"b"});
    EXPECT_EQ(scheduler_->SnapshotPoolFreeBlocks(), 0) << "b's six blocks fill the pool exactly";
    const ForwardBatch* granted = FindForwardBatch(round);
    ASSERT_NE(granted, nullptr);
    EXPECT_EQ(granted->request_ids, std::vector<std::string>{"a"}) << "the blocked decode runs on b's pages";
    EXPECT_EQ(scheduler_->DecodingSize(), 1u);
}

TEST_F(NoImageFitsSuite, WhenNoImageFitsTheNewestResidentIsAbortedAndTheGrantProceeds) {
    DriveToTheBlockedRound();
    // Neither image fits one pool block: the newest resident, b, is aborted
    // in this very round -- recorded on the plan for the runtime, its pages
    // granted to a's blocked decode -- and nothing is imaged.
    const ExecutionPlan round = PlanOnce();
    ASSERT_EQ(round.aborts.size(), 1u);
    EXPECT_EQ(round.aborts.front().request_id, "b");
    EXPECT_EQ(round.aborts.front().reason, AbortReason::kImageDoesNotFit);
    EXPECT_NE(round.aborts.front().detail.find("--retraction-snapshot-host-gb"), std::string::npos)
        << round.aborts.front().detail;
    EXPECT_EQ(scheduler_->RetractedSize(), 0u);
    EXPECT_EQ(FindSnapshotStore(round), nullptr);
    EXPECT_TRUE(ExtractCacheOps(round).empty());
    EXPECT_EQ(scheduler_->SnapshotPoolFreeBlocks(), 1);
    const ForwardBatch* granted = FindForwardBatch(round);
    ASSERT_NE(granted, nullptr);
    EXPECT_EQ(granted->request_ids, std::vector<std::string>{"a"}) << "the grant proceeds as after a retraction";
    EXPECT_EQ(scheduler_->DecodingSize(), 1u);
    EXPECT_EQ(scheduler_->WaitingSize(), 0u);

    // A late client abort for the same id is harmless, and the next plan
    // reaps the finished request.
    SendAbortEvent("b");
    SendForwardDone("a", {45});
    PlanOnce();
    EXPECT_EQ(scheduler_->RequestTokenSize("b"), -1) << "b is gone once the plan reaped it";
    SendForwardDone("a", {46});
    SendFinish("a");
    PlanOnce();
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), 14) << "the pool balances after the abort";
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

TEST_F(L2TailOnlyPoolSuite, AnUnhashedCompletedPageRidesL2AndTheVictimIsRetractedNotAborted) {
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
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), 0);

    // a = [1..6 42 43 44]: 8 computed tokens, four whole pages; page 3
    // ([43 44]) completed since a's last admission and is unhashed. All four
    // ride L2 once published, so the one-block pool holds a's (empty) tail:
    // a is imaged, not aborted.
    const ExecutionPlan round = PlanOnce();
    EXPECT_TRUE(round.aborts.empty()) << "nothing is aborted while an image fits";
    EXPECT_EQ(scheduler_->RetractedSize(), 1u);
    EXPECT_EQ(scheduler_->RequestTokenSize("a"), 9) << "a, the ranked victim, is the one suspended";
    const SnapshotStoreBatch* store = FindSnapshotStore(round);
    ASSERT_NE(store, nullptr);
    EXPECT_EQ(store->request_ids, std::vector<std::string>{"a"});
    EXPECT_TRUE(store->src_pages.at(0).empty()) << "no tail: the pool holds only the blob";
    const auto write_backs = ExtractCacheOpsOfKind<WriteBackBatch>(round);
    ASSERT_FALSE(write_backs.empty()) << "the unhashed page goes to Host with the L2 leg";
    const ForwardBatch* granted = FindForwardBatch(round);
    ASSERT_NE(granted, nullptr);
    EXPECT_EQ(granted->request_ids, std::vector<std::string>{"b"}) << "the blocked decode runs on a's pages";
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

TEST_F(L2LegFallbackSuite, WhenNoL2LegFitsTheAbortNamesTheHostSize) {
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
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), 0);
    const std::int32_t host_cached = scheduler_->HostPoolCachedBlocks();
    ASSERT_EQ(host_cached, 1) << "the prompts' write-through filled the one Host block";

    // Neither image fits, so the newest resident, b, is aborted -- not a,
    // the victim the policy ranks first -- and the abort names the Host's
    // size; the Host is as it was.
    const ExecutionPlan round = PlanOnce();
    ASSERT_EQ(round.aborts.size(), 1u);
    EXPECT_EQ(round.aborts.front().request_id, "b");
    EXPECT_EQ(round.aborts.front().reason, AbortReason::kImageDoesNotFit);
    const std::string& detail = round.aborts.front().detail;
    EXPECT_NE(detail.find("--kvstore-size"), std::string::npos) << detail;
    EXPECT_NE(detail.find("num_host_pages=2"), std::string::npos) << detail;
    EXPECT_EQ(scheduler_->RetractedSize(), 0u);
    EXPECT_EQ(FindSnapshotStore(round), nullptr);
    const ForwardBatch* granted = FindForwardBatch(round);
    ASSERT_NE(granted, nullptr);
    EXPECT_EQ(granted->request_ids, std::vector<std::string>{"a"});
    EXPECT_EQ(scheduler_->HostPoolCachedBlocks(), host_cached);
    const HostCacheStats stats = scheduler_->GetHostCacheStats();
    EXPECT_EQ(stats.host_evictions.lru.blocks, 0u) << "nothing was evicted for either probe";
    EXPECT_EQ(stats.retraction_stores.ops, 0u);
    EXPECT_EQ(stats.retraction_stores.snapshot_fallback, 0u);
    EXPECT_EQ(stats.retraction_stores.image_refused, 0u);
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

TEST_F(L2LegOfTheSecondCandidateFitsSuite, TheVictimRuleSkipsACandidateWhoseL2LegTheHostCannotHold) {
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
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), 0);
    ASSERT_EQ(scheduler_->HostPoolCachedBlocks(), 6);
    ASSERT_EQ(scheduler_->HostPoolFreeBlocks(), 0);

    // a ranks first but its L2 leg does not fit: b is retracted instead,
    // nobody is aborted, and a's blocked decode runs on b's pages.
    const ExecutionPlan round = PlanOnce();
    EXPECT_TRUE(round.aborts.empty());
    EXPECT_EQ(scheduler_->RetractedSize(), 1u);
    const SnapshotStoreBatch* store = FindSnapshotStore(round);
    ASSERT_NE(store, nullptr);
    EXPECT_EQ(store->request_ids, std::vector<std::string>{"b"});
    const ForwardBatch* granted = FindForwardBatch(round);
    ASSERT_NE(granted, nullptr);
    EXPECT_EQ(granted->request_ids, std::vector<std::string>{"a"});
    const HostCacheStats stats = scheduler_->GetHostCacheStats();
    EXPECT_EQ(stats.retraction_stores.blocks, (std::vector<std::uint64_t>{3, 3})) << "b's three pages in both groups";
    EXPECT_EQ(stats.retraction_stores.snapshot_fallback, 0u);
    EXPECT_EQ(stats.retraction_stores.image_refused, 0u);
    // Write-through places the leg block by block: a's prompt pages, still
    // on the Device, leave the Host as lru, where segments would count them
    // as duplicates.
    EXPECT_EQ(stats.host_evictions.lru.blocks, 6u);
    EXPECT_EQ(stats.host_evictions.duplicate.blocks, 0u);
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

TEST_F(ForcedL2LegFallbackSuite, AForcedVictimWhoseL2LegTheHostCannotTakeRunsOnWithNothingPublished) {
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
    EXPECT_TRUE(forced.aborts.empty());
    EXPECT_EQ(scheduler_->RetractedSize(), 0u);
    EXPECT_EQ(FindSnapshotStore(forced), nullptr);
    EXPECT_EQ(scheduler_->TailEntries(), 0u) << "the partial page is not published";
    ASSERT_EQ(FindForwardBatch(forced)->request_ids, std::vector<std::string>{"a"}) << "a keeps its pages and runs";
    EXPECT_EQ(scheduler_->GetHostCacheStats().host_evictions.lru.blocks, 0u) << "nothing was evicted for the probe";
    SendForwardDone("a", {44});

    // Plan 4 publishes the page [42 43] a completed on its own block.
    const ExecutionPlan next = PlanOnce();
    ASSERT_EQ(FindForwardBatch(next)->request_ids, std::vector<std::string>{"a"});
    AckWriteBacks(next);
    SendForwardDone("a", {45});
    SendFinish("a");
    AckWriteBacks(PlanOnce());
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), 14);
}

// The null page alone: the engine never images, and says so.
class NoPoolSuite : public ImageDoesNotFitSuite {
protected:
    std::int32_t SnapshotPoolBlocks() const override { return 0; }
};

TEST_F(NoPoolSuite, WithoutAPoolACapacityBlockAbortsAndNamesThePoolKnobNotTheSlots) {
    ASSERT_FALSE(Config().HasSnapshotPool());
    ASSERT_EQ(Config().max_retracted_requests, 0);
    DriveToTheBlockedRound();
    const ExecutionPlan round = PlanOnce();
    ASSERT_EQ(round.aborts.size(), 1u);
    EXPECT_EQ(round.aborts.front().request_id, "b");
    EXPECT_EQ(round.aborts.front().reason, AbortReason::kImageDoesNotFit);
    const std::string& detail = round.aborts.front().detail;
    EXPECT_NE(detail.find("--retraction-snapshot-ratio"), std::string::npos) << detail;
    EXPECT_NE(detail.find("--retraction-snapshot-host-gb"), std::string::npos) << detail;
    EXPECT_EQ(detail.find("--retraction-snapshot-max-requests"), std::string::npos)
        << "slots are not the shortfall when no pool exists: " << detail;
    EXPECT_EQ(scheduler_->RetractedSize(), 0u);
    const ForwardBatch* granted = FindForwardBatch(round);
    ASSERT_NE(granted, nullptr);
    EXPECT_EQ(granted->request_ids, std::vector<std::string>{"a"});
}

TEST_F(NoImageFitsSuite, TheDebugKnobLeavesAVictimItCannotImageRunningWithNothingPublished) {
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
    EXPECT_TRUE(forced.aborts.empty());
    EXPECT_EQ(scheduler_->RetractedSize(), 0u);
    EXPECT_EQ(FindSnapshotStore(forced), nullptr);
    EXPECT_EQ(scheduler_->TailEntries(), 0u) << "the partial page is not published";
    ASSERT_EQ(FindForwardBatch(forced)->request_ids, std::vector<std::string>{"a"}) << "a keeps its pages and runs";
    SendForwardDone("a", {44});

    // Plan 4 publishes the page [42 43] a completed on its own block.
    ASSERT_EQ(FindForwardBatch(PlanOnce())->request_ids, std::vector<std::string>{"a"});
    SendForwardDone("a", {45});
    SendFinish("a");
    PlanOnce();
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), 14);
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

TEST_F(ReadmissionScanSuite, ASmallerLandedImageRestoresBehindALargeOneThatDoesNotFit) {
    // big: 60 pages (61440 tokens) -> 61 blocks with its decode slot; small:
    // 2 pages -> 3 blocks. Together exactly the pool.
    Submit(MakeRequestSpec("big", /*num_pages=*/60));
    Submit(MakeRequestSpec("small", /*num_pages=*/2, /*start=*/70001));
    const ExecutionPlan p1 = PlanOnce();
    ASSERT_EQ(FindForwardBatch(p1)->request_ids, (std::vector<std::string>{"big", "small"}));
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), 0);
    SendForwardDone("big", {7});
    SendForwardDone("small", {8});
    const ExecutionPlan p2 = PlanOnce();  // first decodes
    ASSERT_EQ(FindForwardBatch(p2)->request_ids.size(), 2u);
    SendForwardDone("big", {7});
    SendForwardDone("small", {8});

    // Plan 3: the knob retracts big (the oldest decode); small decodes on.
    const ExecutionPlan p3 = PlanOnce();
    ASSERT_EQ(scheduler_->RetractedSize(), 1u);
    ASSERT_NE(FindSnapshotStore(p3), nullptr);
    ASSERT_EQ(FindSnapshotStore(p3)->request_ids, std::vector<std::string>{"big"});
    ASSERT_EQ(FindForwardBatch(p3)->request_ids, std::vector<std::string>{"small"});
    SendForwardDone("small", {8});
    for (const ExecutionPlan& plan : {PlanOnce(), PlanOnce()}) {  // plans 4 and 5
        ASSERT_EQ(FindForwardBatch(plan)->request_ids, std::vector<std::string>{"small"});
        SendForwardDone("small", {8});
    }

    // Plan 6: the knob retracts small too; filler (58 pages -> 59 blocks) is
    // admitted on the freed pool while neither image has landed. Five blocks
    // stay free: room for small's 3-block image, not for big's 61.
    Submit(MakeRequestSpec("filler", /*num_pages=*/58, /*start=*/80001));
    const ExecutionPlan p6 = PlanOnce();
    ASSERT_EQ(scheduler_->RetractedSize(), 2u);
    ASSERT_NE(FindSnapshotStore(p6), nullptr);
    ASSERT_EQ(FindSnapshotStore(p6)->request_ids, std::vector<std::string>{"small"});
    ASSERT_EQ(FindForwardBatch(p6)->request_ids, std::vector<std::string>{"filler"});
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), 5);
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
    ASSERT_NE(restore, nullptr);
    EXPECT_EQ(restore->request_ids, std::vector<std::string>{"small"}) << "the image that fits restores";
    EXPECT_EQ(restore->src_pages.at(0).size(), 3u);
    EXPECT_EQ(FindForwardBatch(p7)->request_ids, std::vector<std::string>{"filler"})
        << "the newcomer is sealed out while big waits";
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), 2);
    EXPECT_EQ(scheduler_->WaitingSize(), 3u) << "big (Retracted), small (Restoring), newcomer (Submitted)";
    AckRestores(p7);
    EXPECT_EQ(scheduler_->RequestTokenSize("small"), 2048 + 5);
    EXPECT_EQ(scheduler_->DecodingSize(), 2u) << "small resumed beside filler";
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
TEST_F(ReadmissionScanSuite, TheNoProgressAbortTakesTheImageTheRestorePhaseTriesFirst) {
    Submit(MakeRequestSpec("a", /*num_pages=*/2));
    Submit(MakeRequestSpec("b", /*num_pages=*/2, /*start=*/70001));
    ASSERT_EQ(FindForwardBatch(PlanOnce())->request_ids, (std::vector<std::string>{"a", "b"}));
    SendForwardDone("a", {7});
    SendForwardDone("b", {8});
    ASSERT_EQ(FindForwardBatch(PlanOnce())->request_ids.size(), 2u);  // first decodes
    SendForwardDone("a", {7});
    SendForwardDone("b", {8});

    const ExecutionPlan p3 = PlanOnce();
    ASSERT_NE(FindSnapshotStore(p3), nullptr);
    ASSERT_EQ(FindSnapshotStore(p3)->request_ids, std::vector<std::string>{"a"});
    SendForwardDone("b", {8});
    AckImageStores(p3);
    const ExecutionPlan p4 = PlanOnce();
    ASSERT_NE(FindRestore(p4), nullptr);
    ASSERT_EQ(FindRestore(p4)->request_ids, std::vector<std::string>{"a"});
    SendForwardDone("b", {8});
    ASSERT_EQ(FindForwardBatch(PlanOnce())->request_ids, std::vector<std::string>{"b"});  // plan 5
    SendForwardDone("b", {8});
    const ExecutionPlan p6 = PlanOnce();
    ASSERT_NE(FindSnapshotStore(p6), nullptr);
    ASSERT_EQ(FindSnapshotStore(p6)->request_ids, std::vector<std::string>{"b"});
    AckRestores(p4);
    for (int plan = 7; plan <= 8; ++plan) {
        ASSERT_EQ(FindForwardBatch(PlanOnce())->request_ids, std::vector<std::string>{"a"}) << plan;
        SendForwardDone("a", {7});
    }
    const ExecutionPlan p9 = PlanOnce();
    ASSERT_NE(FindSnapshotStore(p9), nullptr);
    ASSERT_EQ(FindSnapshotStore(p9)->request_ids, std::vector<std::string>{"a"});
    AckImageStores(p6);
    AckImageStores(p9);
    ASSERT_EQ(scheduler_->RetractedSize(), 2u);
    // Every page the two retractions freed, held outside any request as raw
    // block refs, the way a store ticket pins them: an admitted table would
    // bind to the active-parent gauge the scheduler's debug build checks
    // against a walk of the requests' tables, and this holder is no request.
    // Raw refs take only free parents, so the evictable cache entries the
    // frees published go first (the prefix cache is disabled, the restores
    // claim nothing either way).
    CacheCoordinator& coordinator = SchedulerTestAccess::Coordinator(*scheduler_);
    ASSERT_TRUE(coordinator.ClearDeviceCache());
    BlockPool& pool = SchedulerTestAccess::Pool(*scheduler_);
    const std::int32_t available = scheduler_->AvailableLcmBlocks();
    const std::vector<CacheBlockRef> held = pool.AcquireBlocks(/*group_id=*/0, available);
    ASSERT_EQ(static_cast<std::int32_t>(held.size()), available);
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), 0);

    for (const std::string expected : {"b", "a"}) {
        SCOPED_TRACE(expected);
        for (std::int64_t stalled = 1; stalled < Scheduler::kNoProgressAbortPlans; ++stalled) {
            const ExecutionPlan next = PlanOnce();
            ASSERT_EQ(FindRestore(next), nullptr) << stalled;
            ASSERT_TRUE(next.aborts.empty()) << stalled;
        }
        const ExecutionPlan last = PlanOnce();
        ASSERT_EQ(last.aborts.size(), 1u);
        EXPECT_EQ(last.aborts.front().request_id, expected);
        EXPECT_EQ(last.aborts.front().reason, AbortReason::kNoProgress);
        EXPECT_NE(last.aborts.front().detail.find("its restore needs Device pages"), std::string::npos);
    }
    EXPECT_EQ(scheduler_->RetractedSize(), 0u);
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

TEST_F(RetractMidPrefillSuite, MidPrefillVictimResumesItsNextChunk) {
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), 10);
    // "holder" takes 6 blocks and decodes; "half" gets its first chunk (4
    // blocks) -- exactly the pool.
    Submit(MakeRequestSpec("holder", /*num_pages=*/2, /*start=*/201));
    ExecutionPlan h1 = PlanOnce();
    ASSERT_EQ(FindForwardBatch(h1)->request_ids, std::vector<std::string>{"holder"});
    SendForwardDone("holder", {242});
    Submit(MakeRequestSpec("half", /*num_pages=*/3, /*start=*/301));
    ExecutionPlan c1 = PlanOnce();
    const ForwardBatch* chunk = FindForwardBatch(c1);
    ASSERT_NE(chunk, nullptr);
    const auto half_row = std::ranges::find(chunk->request_ids, "half");
    ASSERT_NE(half_row, chunk->request_ids.end());
    const auto index = static_cast<std::size_t>(std::distance(chunk->request_ids.begin(), half_row));
    ASSERT_EQ(chunk->input_lengths.at(index), 4) << "the first chunk";
    ASSERT_EQ(chunk->request_ids.size(), 1u) << "outside mixed mode a prefill round carries no decode";
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), 0);
    SendForwardDone("half");

    // half's second chunk needs a page it cannot get, but nobody else does:
    // retracting it would serve no one, so it waits while holder spends its
    // decode reserve (two steps).
    for (const std::int32_t token : {243, 244}) {
        ExecutionPlan decode = PlanOnce();
        ASSERT_EQ(FindForwardBatch(decode)->request_ids, std::vector<std::string>{"holder"});
        EXPECT_EQ(scheduler_->RetractedSize(), 0u) << "a stalled prefill with nobody to serve is not retracted";
        SendForwardDone("holder", {token});
    }

    // holder's next decode needs a page too: the blocked round retracts the
    // incomplete prefill (tier 1) and grants the page to holder.
    ExecutionPlan retract_round = PlanOnce();
    ASSERT_EQ(FindForwardBatch(retract_round)->request_ids, std::vector<std::string>{"holder"});
    ASSERT_EQ(scheduler_->WaitingSize(), 1u) << "half is suspended";
    const SnapshotStoreBatch* store = FindSnapshotStore(retract_round);
    ASSERT_NE(store, nullptr);
    EXPECT_EQ(store->src_pages.at(0).size(), 4u) << "only the 4 computed tokens (2 pages x 2 groups) are imaged";
    AckImageStores(retract_round);
    SendForwardDone("holder", {245});
    SendFinish("holder");

    // Restored, "half" runs its SECOND chunk: positions [4, 6), no recompute
    // of the first.
    ExecutionPlan readmit = PlanOnce();
    ASSERT_NE(FindRestore(readmit), nullptr);
    ASSERT_TRUE(FindForwardBatch(readmit)->request_ids.empty());
    AckRestores(readmit);
    ExecutionPlan next_chunk = PlanOnce();
    const ForwardBatch* op = FindForwardBatch(next_chunk);
    ASSERT_NE(op, nullptr);
    ASSERT_EQ(op->request_ids, std::vector<std::string>{"half"});
    EXPECT_EQ(op->extend_prefix_lens.at(0), 4) << "the computed chunk is not redone";
    EXPECT_EQ(op->input_lengths.at(0), 2);
    EXPECT_EQ(op->prefill_lengths.at(0), 6);
    SendForwardDone("half", {345});
    SendFinish("half");
    PlanOnce();
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), 10);
    EXPECT_EQ(scheduler_->SnapshotPoolFreeBlocks(), 10);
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

TEST_F(PrefillHeadOfLineSuite, RetractingAnIncompletePrefillPublishesOnlyComputedPagesAndResumesAfterThem) {
    // The victim is a prefill that has been through some chunks but not all.
    // Only those chunks may reach the prefix cache: publishing the whole
    // prompt would hand later requests pages that were never computed. And
    // the restore continues exactly after them.
    Submit(MakeRequestSpec("done", /*num_pages=*/2));
    ExecutionPlan p1 = PlanOnce();
    ASSERT_EQ(FindForwardBatch(p1)->request_ids, std::vector<std::string>{"done"});
    SendForwardDone("done", {42});

    Submit(MakeRequestSpec("half", /*num_pages=*/8, /*start=*/101));
    ExecutionPlan p2 = PlanOnce();
    const ForwardBatch* chunk = FindForwardBatch(p2);
    ASSERT_EQ(chunk->request_ids, std::vector<std::string>{"half"});
    const std::int32_t computed = chunk->extend_prefix_lens.at(0) + chunk->input_lengths.at(0);
    ASSERT_LT(computed, chunk->prefill_lengths.at(0)) << "the victim is mid-prefill";
    SendForwardDone("half");  // the chunk landed, so the victim is retractable

    // "waiting" cannot be admitted beside the stalled prefill (head of line),
    // so the incomplete prefill gives way for it; outside mixed mode the
    // grant itself waits for the next prefill round.
    Submit(MakeRequestSpec("waiting", /*num_pages=*/1, /*start=*/201));
    ExecutionPlan retract_round = PlanOnce();
    ASSERT_EQ(scheduler_->WaitingSize(), 2u) << "the incomplete prefill gave way; waiting is not admitted yet";
    ASSERT_EQ(FindForwardBatch(retract_round)->request_ids, std::vector<std::string>{"done"});
    const SnapshotStoreBatch* store = FindSnapshotStore(retract_round);
    ASSERT_NE(store, nullptr);
    EXPECT_EQ(store->src_pages.at(0).size(), static_cast<std::size_t>(computed / PrefixGranularity() * 2))
        << "only the computed pages are imaged, two groups each";
    AckImageStores(retract_round);
    SendForwardDone("done", {43});

    // The restore comes first and takes the computed pages back; "waiting"
    // is admitted beside it. half's next chunk then does not fit while both
    // residents hold the pool -- and since nobody else waits for capacity,
    // nothing is retracted for it: it waits.
    ExecutionPlan readmit = PlanOnce();
    ASSERT_NE(FindRestore(readmit), nullptr);
    ASSERT_EQ(FindRestore(readmit)->request_ids, std::vector<std::string>{"half"});
    ASSERT_EQ(FindForwardBatch(readmit)->request_ids, std::vector<std::string>{"waiting"});
    AckRestores(readmit);
    SendForwardDone("waiting", {207});
    ExecutionPlan blocked = PlanOnce();
    EXPECT_EQ(scheduler_->RetractedSize(), 0u) << "a stalled prefill with nobody to serve is not re-retracted";
    for (const std::string& id : FindForwardBatch(blocked)->request_ids) {
        EXPECT_NE(id, "half");
        SendForwardDone(id, {7});
    }
    SendFinish("done");
    SendFinish("waiting");

    // With the pool free, half runs its NEXT chunk: positions from the
    // computed ones on, never redoing them.
    ExecutionPlan resumed = PlanOnce();
    const ForwardBatch* op = FindForwardBatch(resumed);
    ASSERT_NE(op, nullptr);
    ASSERT_EQ(op->request_ids, std::vector<std::string>{"half"});
    EXPECT_EQ(op->extend_prefix_lens.at(0), computed) << "the next chunk starts after the computed ones";
    EXPECT_EQ(op->input_lengths.at(0), 8);
}

TEST(ExtendResultEvent, AwaitingResultAbsorbsEmptyIntermediateResults) {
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
    ASSERT_TRUE(AdmitForTest(coordinator, tables, /*num_tokens=*/4));
    request.Apply(fsm::SchedulePrefillFirstChunkEvent{/*tokens_this_round=*/4,
                                                      /*reserve_num_tokens_in_next_schedule_event=*/1, &req_pool,
                                                      fsm::PrefillSource::kLocal, &coordinator, std::move(tables),
                                                      /*hit_tokens=*/0, fsm::CacheProgress{},
                                                      /*copy_in_blocks=*/{},
                                                      /*load_pairs=*/{},
                                                      /*awaits_result=*/true, LiveCountGuard{}});
    ASSERT_TRUE(request.Is<fsm::PrefillAwaitingResult>());

    // An older intermediate chunk's empty result.
    request.Apply(fsm::ExtendResultEvent{{}, /*await_destination=*/false});
    EXPECT_TRUE(request.Is<fsm::PrefillAwaitingResult>()) << "an empty result must not end the wait";

    request.Apply(fsm::ExtendResultEvent{{42}, /*await_destination=*/false});  // the final chunk's token
    EXPECT_TRUE(request.Is<fsm::PrefillDone>());
    EXPECT_EQ(request.LastToken(), 42);
}

TEST(ExtendResultEvent, AwaitingResultCarriesForwardsInFlightIntoPrefillDone) {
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
    ASSERT_TRUE(AdmitForTest(coordinator, tables, /*num_tokens=*/4));
    request.Apply(fsm::SchedulePrefillFirstChunkEvent{/*tokens_this_round=*/2,
                                                      /*reserve_num_tokens_in_next_schedule_event=*/1, &req_pool,
                                                      fsm::PrefillSource::kLocal, &coordinator, std::move(tables),
                                                      /*hit_tokens=*/0, fsm::CacheProgress{},
                                                      /*copy_in_blocks=*/{},
                                                      /*load_pairs=*/{},
                                                      /*awaits_result=*/true, LiveCountGuard{}});
    request.TrackScheduledForward();
    ASSERT_TRUE(request.Is<fsm::Prefilling>());
    request.Apply(fsm::SchedulePrefillEvent{/*tokens_this_round=*/2, /*reserve_num_tokens_in_next_schedule_event=*/1,
                                            /*awaits_result=*/true});
    request.TrackScheduledForward();
    ASSERT_TRUE(request.Is<fsm::PrefillAwaitingResult>());
    ASSERT_EQ(request.ResultsInFlight(), 2);

    request.NoteResultLanded();
    // The final chunk's token, ahead of chunk 1's result.
    request.Apply(fsm::ExtendResultEvent{{42}, /*await_destination=*/false});
    EXPECT_TRUE(request.Is<fsm::PrefillDone>());
    EXPECT_EQ(request.ResultsInFlight(), 1) << "chunk 1's forward is still out against these pages";

    request.NoteResultLanded();
    request.Apply(fsm::ExtendResultEvent{{}, /*await_destination=*/false});  // chunk 1's empty result, late
    EXPECT_TRUE(request.Is<fsm::PrefillDone>());
    EXPECT_EQ(request.ResultsInFlight(), 0);
}

TEST(SnapshotRetractEvent, StampsResumePriorityAndKeepsTheResumePoint) {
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
    ASSERT_TRUE(AdmitForTest(coordinator, tables, /*num_tokens=*/4));
    request.Apply(fsm::SchedulePrefillFirstChunkEvent{/*tokens_this_round=*/2,
                                                      /*reserve_num_tokens_in_next_schedule_event=*/1, &req_pool,
                                                      fsm::PrefillSource::kLocal, &coordinator, std::move(tables),
                                                      /*hit_tokens=*/0, fsm::CacheProgress{},
                                                      /*copy_in_blocks=*/{},
                                                      /*load_pairs=*/{}, /*awaits_result=*/false, LiveCountGuard{}});
    ASSERT_TRUE(request.Is<fsm::Prefilling>());
    request.TrackScheduledForward();
    request.NoteResultLanded();
    request.Apply(fsm::ExtendResultEvent{{}, /*await_destination=*/false});  // the first chunk landed

    RetractForTest(request, coordinator, slots, /*epoch=*/1);
    const auto* retracted = request.GetIf<fsm::Retracted>();
    ASSERT_NE(retracted, nullptr);
    EXPECT_FALSE(retracted->ResumesGeneration()) << "no output yet: it resumes behind decode-origin victims";
    EXPECT_TRUE(retracted->ImageLanded()) << "no store op is pending in this test";
    const auto* shape = std::get_if<fsm::ResumePrefilling>(&retracted->shape);
    ASSERT_NE(shape, nullptr) << "a mid-prefill victim resumes its next chunk";
    EXPECT_EQ(shape->window.begin, 0);
    EXPECT_EQ(shape->window.size, 2);
    EXPECT_EQ(request.PrefillSize(), 4) << "nothing is rebased";
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), 8) << "the Device pages are released";
    EXPECT_EQ(snapshot_pool.NumEmptyLcmBlocks(), 7) << "one computed page is imaged";
    EXPECT_EQ(slots.AvailableSlots(), 3) << "the blob slot is taken";
}

TEST(RetractionHeadroom, EscalatesPerRetractionAndStopsAtTheGenerationBudget) {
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
    EXPECT_EQ(request.AdmissionHeadroom(kSafeSteps), 4096) << "a fresh request secures one window";

    request.NoteRetracted();
    EXPECT_EQ(request.AdmissionHeadroom(kSafeSteps), 6000)
        << "capped by the generation budget, so the escalation terminates";

    request.NoteRetracted();
    EXPECT_EQ(request.AdmissionHeadroom(kSafeSteps), 6000) << "and stays there";
}

TEST(RetractionHeadroom, KeepsEscalatingPastInt32Windows) {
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
    EXPECT_EQ(request.AdmissionHeadroom(kSafeSteps), 2'000'000'000);
    EXPECT_TRUE(request.ReserveCoversGeneration(kSafeSteps));
}

TEST(RetractionHeadroom, ReservesOnlyTheRemainingGenerationBudget) {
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
    ASSERT_TRUE(AdmitForTest(coordinator, tables, /*num_tokens=*/4));
    request.Apply(fsm::SchedulePrefillFirstChunkEvent{/*tokens_this_round=*/4,
                                                      /*reserve_num_tokens_in_next_schedule_event=*/1, &req_pool,
                                                      fsm::PrefillSource::kLocal, &coordinator, std::move(tables),
                                                      /*hit_tokens=*/0, fsm::CacheProgress{},
                                                      /*copy_in_blocks=*/{},
                                                      /*load_pairs=*/{}, /*awaits_result=*/false, LiveCountGuard{}});
    request.Apply(fsm::ExtendResultEvent{{42}, /*await_destination=*/false});
    request.Apply(fsm::ScheduleDecodeEvent{/*decode_input_tokens=*/1, DecodeSlotIndex{}});
    request.Apply(fsm::ExtendResultEvent{std::vector<std::int32_t>(999, 7), /*await_destination=*/false});
    ASSERT_EQ(request.GeneratedTokens(), 1000);

    constexpr std::int32_t kSafeSteps = 4096;
    EXPECT_EQ(request.RemainingNewTokens(), 5000);
    EXPECT_EQ(request.RemainingNewTokensAtAdmission(), 6000) << "the budget the admission saw, before any decode";
    EXPECT_EQ(request.AdmissionHeadroom(kSafeSteps), 4096) << "one window, not yet the remaining budget";
    EXPECT_FALSE(request.ReserveCoversGeneration(kSafeSteps)) << "one window did not cover the 6000 open then";
    request.NoteRetracted();
    EXPECT_EQ(request.AdmissionHeadroom(kSafeSteps), 5000)
        << "capped by the REMAINING budget: the generated 1000 are already held";

    // Retract and restore: the prefill window is untouched, and the restore
    // is the admission that records the budget open at that point.
    RetractForTest(request, coordinator, slots, /*epoch=*/1);
    EXPECT_EQ(request.PrefillSize(), 4) << "a snapshot retraction never rebases";
    EXPECT_EQ(request.RemainingNewTokens(), 5000);
    EXPECT_EQ(request.RemainingNewTokensAtAdmission(), 6000) << "the suspended request still carries its admission";
    std::vector<BlockTable> restored(coordinator.NumGroups());
    std::vector<GroupDemand> demands{GroupDemand{.table = &restored[0], .extent = DenseGrowth{0}, .reserve_tokens = 1}};
    ASSERT_TRUE(coordinator.Restore(request.GetIf<fsm::Retracted>()->image, demands,
                                    /*copy_in_point=*/std::nullopt, /*request_access_epoch=*/1));
    request.Apply(fsm::ScheduleRestoreEvent{&coordinator, std::move(restored), /*copy_in_blocks=*/{}, /*restore_op=*/7,
                                            LiveCountGuard{}});
    ASSERT_TRUE(request.Is<fsm::Restoring>());
    EXPECT_EQ(request.RemainingNewTokensAtAdmission(), 5000) << "what the readmission saw as open";
    EXPECT_TRUE(request.ReserveCoversGeneration(kSafeSteps)) << "two windows cover it: the readmission is exempt";
    request.Apply(fsm::RestoreDoneEvent{req_pool.Allocate(), DecodeSlotIndex{}});
    EXPECT_TRUE(request.Is<fsm::Decoding>());
    EXPECT_EQ(request.TokenSize(), 1004) << "the same tokens, resumed where they stopped";
}

TEST(RetractionHeadroom, SpendingTheWindowNeverMakesItCoverTheRemainder) {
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
    ASSERT_TRUE(AdmitForTest(coordinator, tables, /*num_tokens=*/4));
    request.Apply(fsm::SchedulePrefillFirstChunkEvent{/*tokens_this_round=*/4,
                                                      /*reserve_num_tokens_in_next_schedule_event=*/1, &req_pool,
                                                      fsm::PrefillSource::kLocal, &coordinator, std::move(tables),
                                                      /*hit_tokens=*/0, fsm::CacheProgress{},
                                                      /*copy_in_blocks=*/{},
                                                      /*load_pairs=*/{}, /*awaits_result=*/false, LiveCountGuard{}});
    request.Apply(fsm::ExtendResultEvent{{42}, /*await_destination=*/false});
    request.Apply(fsm::ScheduleDecodeEvent{/*decode_input_tokens=*/1, DecodeSlotIndex{}});
    request.Apply(fsm::ExtendResultEvent{std::vector<std::int32_t>(4096, 7), /*await_destination=*/false});
    ASSERT_EQ(request.GeneratedTokens(), 4097);

    constexpr std::int32_t kSafeSteps = 4096;
    EXPECT_EQ(request.RemainingNewTokens(), 1903) << "the remainder has dipped under one window";
    EXPECT_EQ(request.RemainingNewTokensAtAdmission(), 6000) << "but the admission's budget has not moved";
    EXPECT_FALSE(request.ReserveCoversGeneration(kSafeSteps)) << "the window it holds is spent, not covering";
}

TEST(RetractionHeadroom, AnUndeclaredGenerationBudgetDemandsNone) {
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
    EXPECT_EQ(request.AdmissionHeadroom(kSafeSteps), 0);
    EXPECT_FALSE(request.ReserveCoversGeneration(kSafeSteps)) << "an undeclared budget never qualifies for exemption";
    request.NoteRetracted();
    EXPECT_EQ(request.AdmissionHeadroom(kSafeSteps), 0) << "even after a retraction";
}

TEST_F(RetractSuite, AFreshAdmissionPrepaysItsGenerationBudget) {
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
    ASSERT_NE(op, nullptr);
    EXPECT_EQ(op->request_ids, std::vector<std::string>{"a"});
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), 2);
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

TEST_F(AdmissionHeadroomPrefillRoleSuite, ThePrefillRoleDoesNotPrepayDecodeHeadroom) {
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
    ASSERT_NE(op, nullptr);
    EXPECT_EQ(op->request_ids, std::vector<std::string>{"heavy"});
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), 6);
}

TEST_F(PrefillHeadOfLineSuite, AnIncompletePrefillGivesWayBeforeACompletedOne) {
    // Two retraction candidates: "done" finished its prefill and owns a
    // sampled token a client is waiting on; "half" has produced nothing. The
    // one with no committed output gives way, even though it is larger.
    Submit(MakeRequestSpec("done", /*num_pages=*/2));
    ExecutionPlan p1 = PlanOnce();
    ASSERT_EQ(FindForwardBatch(p1)->request_ids, std::vector<std::string>{"done"});
    SendForwardDone("done", {42});

    Submit(MakeRequestSpec("half", /*num_pages=*/8, /*start=*/101));
    ExecutionPlan p2 = PlanOnce();
    ASSERT_EQ(FindForwardBatch(p2)->request_ids, std::vector<std::string>{"half"});
    SendForwardDone("half");  // its chunk landed; the pages are no longer in use

    // "half" cannot get its next chunk, so capacity must be freed.
    Submit(MakeRequestSpec("waiting", /*num_pages=*/1, /*start=*/201));
    PlanOnce();

    EXPECT_EQ(scheduler_->DecodingSize(), 1u) << "the completed request kept its pages and took its first decode step";
    EXPECT_EQ(scheduler_->WaitingSize(), 2u) << "the incomplete prefill was the victim";
}

TEST_F(PrefillHeadOfLineSuite, AnIncompletePrefillIsNotRetractedWhileItsChunkIsInFlight) {
    // Regression pin: an incomplete prefill is the preferred victim, but a
    // chunk forward writes KV into its pages. Retract it before that write
    // lands and the result hits pages another request now owns -- which the
    // attention backend sees as a batch whose metadata does not match.
    Submit(MakeRequestSpec("done", /*num_pages=*/2));
    ExecutionPlan p1 = PlanOnce();
    ASSERT_EQ(FindForwardBatch(p1)->request_ids, std::vector<std::string>{"done"});
    SendForwardDone("done", {42});

    Submit(MakeRequestSpec("half", /*num_pages=*/8, /*start=*/101));
    ExecutionPlan p2 = PlanOnce();
    ASSERT_EQ(FindForwardBatch(p2)->request_ids, std::vector<std::string>{"half"});
    // Deliberately do NOT report the chunk: it is still on the GPU.

    Submit(MakeRequestSpec("waiting", /*num_pages=*/1, /*start=*/201));
    const std::int32_t waiting_before = static_cast<std::int32_t>(scheduler_->WaitingSize());
    PlanOnce();
    EXPECT_EQ(static_cast<std::int32_t>(scheduler_->WaitingSize()), waiting_before)
        << "nothing may be retracted while a forward is out against its pages";

    // Once the chunk lands, the same round retracts as before.
    SendForwardDone("half");
    PlanOnce();
    EXPECT_EQ(scheduler_->DecodingSize(), 1u) << "the completed request kept its pages";
    EXPECT_EQ(scheduler_->WaitingSize(), 2u) << "the incomplete prefill was the victim";
}

TEST_F(PrefillHeadOfLineSuite, BlockedLaterChunkDoesNotStartSubmittedRequest) {
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), 18);

    Submit(MakeRequestSpec("holder", /*num_pages=*/2));
    ExecutionPlan holder_prefill = PlanOnce();
    ASSERT_EQ(FindForwardBatch(holder_prefill)->request_ids, std::vector<std::string>{"holder"});
    SendForwardDone("holder", {42});

    Submit(MakeRequestSpec("active", /*num_pages=*/8, /*start=*/101));
    ExecutionPlan first_chunk = PlanOnce();
    ASSERT_EQ(FindForwardBatch(first_chunk)->request_ids, std::vector<std::string>{"active"});
    ASSERT_EQ(FindForwardBatch(first_chunk)->input_lengths.at(0), 8);
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), 4);
    SendForwardDone("active");  // the chunk landed; its pages are retractable

    Submit(MakeRequestSpec("queued", /*num_pages=*/1, /*start=*/201));
    ExecutionPlan blocked = PlanOnce();
    // The stalled resident prefill seals new-prompt admission ("queued"
    // must not strand it further), but the completed "holder" still takes
    // its decode step: decodes are never hostage to a stalled prefill.
    ASSERT_EQ(FindForwardBatch(blocked)->request_ids, std::vector<std::string>{"holder"})
        << "a blocked active prefill must prevent lower-priority admission";
    // The stalled prefill is the victim, not the completed "holder": it has
    // produced no output a client is reading, so it gives way and retries
    // once the capacity is there.
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), 12) << "the incomplete prefill released its pages";
    EXPECT_EQ(scheduler_->WaitingSize(), 2u) << "the retracted prefill and the untouched submitted request wait";
    EXPECT_EQ(scheduler_->DecodingSize(), 1u) << "the completed request keeps its pages";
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
            EXPECT_TRUE(CompletingPrefillsFormAPrefix(*batch));
        }
        return rows;
    }
};

TEST_F(PrefillChunkYieldCapacitySuite, InflightCountsOnlyFinalResultsAwaitingTransferCompletion) {
    SubmitBootstrapped("prompt", MakeTokens(14, 1000));
    EXPECT_EQ(scheduler_->PrefillInflightSize(), 0u);
    EXPECT_EQ(PrefillRows(PlanOnce()), (Rows{{"prompt", 0, 8}}));
    EXPECT_EQ(scheduler_->PrefillInflightSize(), 0u) << "intermediate prefill is still computation";
    EXPECT_EQ(scheduler_->PdTransferSize(), 1u) << "page pinning already starts during prefill";
    SendForwardDone("prompt");
    EXPECT_EQ(PrefillRows(PlanOnce()), (Rows{{"prompt", 8, 14}}));
    EXPECT_EQ(scheduler_->PrefillInflightSize(), 0u) << "the final forward result has not landed";
    SendForwardDone("prompt", {900});
    EXPECT_EQ(scheduler_->PrefillInflightSize(), 1u) << "ready before remote dispatch";
    PlanOnce();
    EXPECT_EQ(scheduler_->DecodingSize(), 1u);
    EXPECT_EQ(scheduler_->PrefillInflightSize(), 1u) << "transfer dispatched, still awaiting ACK";
    SendPdSucceeded("prompt");
    EXPECT_EQ(scheduler_->PrefillInflightSize(), 0u);
}

TEST_F(PrefillChunkYieldCapacitySuite, AFailedCarriedPromptEndsTheFillAndTheChunkThatGaveWayIsAdmittedFirst) {
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), 32);
    // Each 7-token prompt holds 4 pages (with the decode slot) until its
    // transfer is acknowledged.
    for (const std::string id : {"pinned0", "pinned1"}) {
        SubmitBootstrapped(id, MakeTokens(7, id == "pinned0" ? 500 : 600));
        EXPECT_EQ(PrefillRows(PlanOnce()), (Rows{{id, 0, 7}}));
        SendForwardDone(id, {900});
    }
    SubmitBootstrapped("long", MakeTokens(24, 1000));
    EXPECT_EQ(PrefillRows(PlanOnce()), (Rows{{"long", 0, 8}}));
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), 8);
    SendForwardDone("long");

    // s1, s2 and s3 take 1, 2 and 1 tokens, the 4 the long chunk gives up:
    // [8, 12) takes 2 pages and s1 one (its token and the decode slot), and
    // then s2's 2 pages do not fit. That ends the fill: the page s3 would take
    // stays free. s1 runs ahead of the long chunk.
    SubmitBootstrapped("s1", {2001});
    SubmitBootstrapped("s2", {2101, 2102});
    SubmitBootstrapped("s3", {2201});
    EXPECT_EQ(PrefillRows(PlanOnce()), (Rows{{"s1", 0, 1}, {"long", 8, 12}}));
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), 2);
    SendForwardDone("long");
    SendForwardDone("s1", {900});

    // The long chunk is admitted first again, giving s2 and s3 their 3
    // tokens: [12, 16) needs 2 pages while s1's transfer still pins its page,
    // so nothing is admitted, s3 included, though its page would fit.
    const ExecutionPlan blocked = PlanOnce();
    ASSERT_TRUE(blocked.remote_decode.has_value());
    EXPECT_EQ(blocked.remote_decode->request_ids, std::vector<std::string>{"s1"});
    EXPECT_TRUE(PrefillRows(blocked).empty());
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), 2);

    // The ACK frees s1's page: the long chunk is admitted first and takes the
    // pool, and s2 waits again.
    SendPdSucceeded("s1");
    EXPECT_EQ(PrefillRows(PlanOnce()), (Rows{{"long", 12, 16}}));
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), 0);
}

// Two prompts mid-prefill hold every Device page while a retracted request
// waits to restore: 13 physical pages -> 12 usable, one full-attention group
// of 2-token pages, 8-token chunks, and the knob retracting the oldest decode
// every sixth plan, under each Host write policy.
class PrefillsHoldingTheDeviceSuite : public SchedulerTestSuite,
                                      public ::testing::WithParamInterface<SchedulerConfig::HostWritePolicy> {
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

INSTANTIATE_TEST_SUITE_P(HostWritePolicies, PrefillsHoldingTheDeviceSuite,
                         ::testing::Values(SchedulerConfig::HostWritePolicy::kWriteThrough,
                                           SchedulerConfig::HostWritePolicy::kWriteBack));

// h, the head of line, blocks on its own next chunk and, as the largest
// incomplete prefill, is the victim. Its admission is the only one that
// failed: the head-of-line rule kept x from trying, and r's waiting restore
// seals new prompts. No decode, no chunk and no copy is left to run, so a
// completion never comes: h gives way to x.
TEST_P(PrefillsHoldingTheDeviceSuite, ABlockedPrefillGivesWayToThePrefillItHoldsBack) {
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
    ASSERT_EQ(FindForwardBatch(h_first)->request_ids, std::vector<std::string>{"h"});
    SendForwardDone("h");
    AckWriteBacks(h_first);
    Submit(MakeRequestSpec("x", /*num_pages=*/9, /*start=*/2001));
    const ExecutionPlan h_second = PlanOnce();
    ASSERT_EQ(FindForwardBatch(h_second)->request_ids, std::vector<std::string>{"h"});
    SendForwardDone("h");
    AckWriteBacks(h_second);
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), 0);

    // h's last chunk does not fit beside r: h gives way to x, whose grant
    // waits for the next prefill round (r's decode runs alone outside mixed
    // mode).
    const ExecutionPlan h_retracted = PlanOnce();
    ASSERT_NE(FindSnapshotStore(h_retracted), nullptr);
    ASSERT_EQ(FindSnapshotStore(h_retracted)->request_ids, std::vector<std::string>{"h"});
    ASSERT_EQ(FindForwardBatch(h_retracted)->request_ids, std::vector<std::string>{"r"});
    SendForwardDone("r", {7});
    AckImageStores(h_retracted);

    // The knob retracts r; h restores onto its pages still cached; x runs
    // its first chunk.
    const ExecutionPlan h_restored = PlanOnce();
    ASSERT_NE(FindSnapshotStore(h_restored), nullptr);
    ASSERT_EQ(FindSnapshotStore(h_restored)->request_ids, std::vector<std::string>{"r"});
    ASSERT_NE(FindRestore(h_restored), nullptr);
    ASSERT_EQ(FindRestore(h_restored)->request_ids, std::vector<std::string>{"h"});
    ASSERT_EQ(FindForwardBatch(h_restored)->request_ids, std::vector<std::string>{"x"});
    SendForwardDone("x");
    AckImageStores(h_restored);
    AckRestores(h_restored);
    ASSERT_EQ(scheduler_->PrefillSize(), 2u) << "h and x mid-prefill";
    ASSERT_EQ(scheduler_->RetractedSize(), 1u) << "r waits to restore";
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), 1) << "h's last chunk needs three";

    const ExecutionPlan gave_way = PlanOnce();
    ASSERT_NE(FindSnapshotStore(gave_way), nullptr);
    EXPECT_EQ(FindSnapshotStore(gave_way)->request_ids, std::vector<std::string>{"h"});
    ASSERT_NE(FindForwardBatch(gave_way), nullptr);
    ASSERT_EQ(FindForwardBatch(gave_way)->request_ids, std::vector<std::string>{"x"});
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
    EXPECT_EQ(scheduler_->RequestTokenSize("h"), -1);
    EXPECT_EQ(scheduler_->RequestTokenSize("x"), -1);
    EXPECT_EQ(scheduler_->RequestTokenSize("r"), -1);
}

// Four decodes with declared budgets fill an 8-token budget at 2 tokens a
// step beside d1, which declares none and so is the only request the victim
// policy may take, and p, a 16-token prompt mid-prefill: 44 physical pages
// -> 43 usable, one full-attention group of 2-token pages, mixed batches,
// under each Host write policy. The first round admits every prompt, the
// four one-token ones with the copy-in blocks of their prompt ends.
class DecodesFillingTheBatchSuite : public SchedulerTestSuite,
                                    public ::testing::WithParamInterface<SchedulerConfig::HostWritePolicy> {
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

INSTANTIATE_TEST_SUITE_P(HostWritePolicies, DecodesFillingTheBatchSuite,
                         ::testing::Values(SchedulerConfig::HostWritePolicy::kWriteThrough,
                                           SchedulerConfig::HostWritePolicy::kWriteBack));

// d1 blocks on its next page while e1-e4 fill the batch, so the prefill
// phases never run: the full batch, not the head-of-line rule, leaves p out,
// and p could not run this round anyway. Nobody else's admission failed and
// no prompt waits, so d1 waits for a completion instead of giving way to p.
// (d1 decodes until the pool runs out: the tails e1-e4 publish at their
// prompt ends stay cached, and d1 evicts them first.)
TEST_P(DecodesFillingTheBatchSuite, ABlockedDecodeDoesNotGiveWayToAPrefillTheFullBatchLeftOut) {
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
    ASSERT_EQ(FindForwardBatch(blocked)->request_ids, (std::vector<std::string>{"d1", "e1", "e2", "e3", "e4", "p"}));
    for (std::int32_t round = 1; round < 12; ++round) {
        land(blocked);
        blocked = PlanOnce();
        ASSERT_EQ(FindSnapshotStore(blocked), nullptr);
        if (FindForwardBatch(blocked)->request_ids.front() != "d1") {
            break;
        }
        ASSERT_EQ(FindForwardBatch(blocked)->request_ids, (std::vector<std::string>{"d1", "e1", "e2", "e3"}));
    }
    ASSERT_NE(scheduler_->RequestTokenSize("d1"), -1) << "d1 is still running";
    ASSERT_EQ(FindForwardBatch(blocked)->request_ids, (std::vector<std::string>{"e1", "e2", "e3", "e4"}))
        << "d1 blocks on its next page";
    ASSERT_EQ(scheduler_->PrefillSize(), 1u) << "p mid-prefill";
    EXPECT_EQ(FindSnapshotStore(blocked), nullptr) << "d1 gave way to p, which the full batch keeps out of the round";
    EXPECT_TRUE(blocked.aborts.empty());
    EXPECT_EQ(scheduler_->RetractedSize(), 0u);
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
        EXPECT_EQ(scheduler_->RequestTokenSize(id), -1) << id;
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

TEST_F(RetractExactFitSuite, ReportsSingleRequestTokenCapacity) {
    // Two full-history groups share eight usable parents. Each group needs
    // ceil(tokens / 2) parents, so one request can address eight tokens.
    EXPECT_EQ(scheduler_->MaxSingleRequestTokens(), 8);
}

TEST_F(RetractExactFitSuite, ReportsCapacityUsingEachGroupsBlockGranularity) {
    SchedulerConfig config = MakeConfig();
    config.cache_groups[1].block_granularity = 1;
    SetTestSnapshotPool(config);
    Scheduler scheduler{WithHostPackingFromDevice(std::move(config))};

    // Eight parents fit ceil(tokens / 2) pages for the first group and one
    // page per token for the second group. Five tokens use 3 + 5 parents.
    EXPECT_EQ(scheduler.MaxSingleRequestTokens(), 5);
}

TEST_F(RetractExactFitSuite, IncludesOverlapDecodeReserveInTokenCapacity) {
    SchedulerConfig config = MakeConfig();
    config.overlap_schedule_depth = 1;
    SetTestSnapshotPool(config);
    Scheduler scheduler{WithHostPackingFromDevice(std::move(config))};
    // The extra decode token shares the fourth page with token seven. Counting
    // it as a separately rounded page would incorrectly report only six.
    EXPECT_EQ(scheduler.MaxSingleRequestTokens(), 7);
}

TEST(PdSlidingCapacityTest, CountsPrefixIslandPhasePageAndGroupPacking) {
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
    EXPECT_EQ(scheduler.MaxSingleRequestTokens(), 6);
}

TEST_F(RetractExactFitSuite, ReserveRefundBalances) {
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), 8);
    Submit(MakeRequestSpec("a", /*num_pages=*/3));  // charge 2*ceil(7/2) = 8: exact fit
    ExecutionPlan prefill = PlanOnce();
    ASSERT_EQ(FindForwardBatch(prefill)->request_ids.size(), 1u);
    SendForwardDone("a", {42});
    PlanOnce();  // decode transition consumes the reserve: free 0
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), 0);
    SendForwardDone("a", {43});  // 8 tokens = capacity
    PlanOnce();                  // tail-page decode (0 fresh blocks)
    SendForwardDone("a", {44});  // 9 tokens: past capacity

    // "d" needs EXACTLY the released capacity: a leaked reservation from a
    // would make this admission fail. The blocked round retracts a for d and
    // grants d its pages in the same round.
    Submit(MakeRequestSpec("d", /*num_pages=*/3, /*start=*/201));
    ExecutionPlan retract_round = PlanOnce();
    ASSERT_EQ(scheduler_->WaitingSize(), 1u) << "a is suspended";
    const ForwardBatch* op = FindForwardBatch(retract_round);
    ASSERT_NE(op, nullptr);
    ASSERT_EQ(op->request_ids, std::vector<std::string>{"d"})
        << "exact-fit admission proves the full budget was refunded";
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), 0);

    // Once a's image lands, its restore does not fit beside d and WAITS: d
    // keeps decoding and is never retracted for a readmission.
    AckImageStores(retract_round);
    SendForwardDone("d", {99});
    ExecutionPlan d_decodes = PlanOnce();
    ASSERT_EQ(FindForwardBatch(d_decodes)->request_ids, std::vector<std::string>{"d"});
    EXPECT_EQ(FindRestore(d_decodes), nullptr);
    EXPECT_EQ(scheduler_->WaitingSize(), 1u);
    SendForwardDone("d", {100});
    SendFinish("d");
    SendAbort(*scheduler_, "a");
    PlanOnce();
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), 8);
    EXPECT_EQ(scheduler_->WaitingSize(), 0u);
    EXPECT_EQ(scheduler_->SnapshotPoolFreeBlocks(), 8);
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

TEST_F(RetractTrioSuite, TwoCapacityBlocksRetractDifferentRequestsAndTheRestoreWaits) {
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), 24);
    Submit(MakeRequestSpec("r1", /*num_pages=*/4));
    Submit(MakeRequestSpec("r2", /*num_pages=*/3, /*start=*/101));
    Submit(MakeRequestSpec("r3", /*num_pages=*/2, /*start=*/201));

    ExecutionPlan prefill = PlanOnce();
    ASSERT_EQ(FindForwardBatch(prefill)->request_ids.size(), 3u);
    SendForwardDone("r1", {42});
    SendForwardDone("r2", {142});
    SendForwardDone("r3", {242});

    ExecutionPlan decode = PlanOnce();  // all three consume their reserves
    ASSERT_EQ(FindForwardBatch(decode)->request_ids.size(), 3u);
    ASSERT_EQ(scheduler_->AvailableLcmBlocks(), 0);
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
    EXPECT_EQ(FindForwardBatch(first_retract)->request_ids, std::vector<std::string>{"r2"});
    ASSERT_EQ(scheduler_->WaitingSize(), 1u);
    ASSERT_EQ(scheduler_->RequestTokenSize("r1"), 11);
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
        EXPECT_EQ(FindRestore(plan), nullptr) << "r1's restore must wait for capacity, round " << round;
        AckImageStores(plan);
        second_retraction = scheduler_->WaitingSize() == 2u;
        for (const std::string& id : FindForwardBatch(plan)->request_ids) {
            SendForwardDone(id, {id == "r2" ? next_r2++ : next_r3++});
        }
    }
    ASSERT_TRUE(second_retraction) << "a second capacity block retracts a second request";
    // The second victim is a DIFFERENT request -- the cycles must not keep
    // picking the same one -- and the first is still suspended.
    EXPECT_EQ(scheduler_->RetractedSize(), 2u);
    EXPECT_EQ(scheduler_->DecodingSize(), 1u);

    // The second victim is r2: it holds more pages than r3 and frees the
    // most. Its pages serve r1's restore -- the older victim first -- beside
    // r3's decode in the next round; r2's own restore waits for r3 to finish.
    const std::int32_t r1_tokens_before = scheduler_->RequestTokenSize("r1");
    const std::int32_t r2_tokens_before = scheduler_->RequestTokenSize("r2");
    ExecutionPlan restore_r1 = PlanOnce();
    ASSERT_NE(FindRestore(restore_r1), nullptr);
    EXPECT_EQ(FindRestore(restore_r1)->request_ids, std::vector<std::string>{"r1"}) << "the older victim first";
    EXPECT_EQ(FindForwardBatch(restore_r1)->request_ids, std::vector<std::string>{"r3"}) << "r3 is the survivor";
    AckRestores(restore_r1);
    SendForwardDone("r3", {next_r3++});
    ExecutionPlan waiting = PlanOnce();
    EXPECT_EQ(FindRestore(waiting), nullptr) << "r2's restore does not fit beside r1 and r3";
    for (const std::string& id : FindForwardBatch(waiting)->request_ids) {
        SendForwardDone(id, {7});
    }
    SendFinish("r3");
    EXPECT_EQ(scheduler_->RequestTokenSize("r1"), r1_tokens_before + 1) << "r1 resumed decoding where it stopped";
    // r2's 16-block restore (7 imaged pages + a decode slot, two groups) does
    // not fit beside r1 either: it keeps waiting until r1 is gone.
    ExecutionPlan still_waiting = PlanOnce();
    EXPECT_EQ(FindRestore(still_waiting), nullptr);
    EXPECT_EQ(FindForwardBatch(still_waiting)->request_ids, std::vector<std::string>{"r1"});
    SendForwardDone("r1", {45});
    SendAbort(*scheduler_, "r1");
    ExecutionPlan restore_r2 = PlanOnce();
    ASSERT_NE(FindRestore(restore_r2), nullptr);
    EXPECT_EQ(FindRestore(restore_r2)->request_ids, std::vector<std::string>{"r2"});
    AckRestores(restore_r2);
    EXPECT_EQ(scheduler_->WaitingSize(), 0u);
    EXPECT_EQ(scheduler_->DecodingSize(), 1u);
    EXPECT_EQ(scheduler_->RequestTokenSize("r2"), r2_tokens_before) << "resumed with the same tokens";
    EXPECT_EQ(scheduler_->SnapshotPoolFreeBlocks(), 24);

    SendAbort(*scheduler_, "r2");
    PlanOnce();
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), 24);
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

TEST_F(RetractStateGroupSuite, StateGroupRequestRetractsCleanly) {
    const std::int32_t free_at_start = scheduler_->AvailableLcmBlocks();
    Submit(MakeRequestSpec("a", /*num_pages=*/2));
    ExecutionPlan prefill = PlanOnce();
    const ForwardBatch* prefill_op = FindForwardBatch(prefill);
    ASSERT_NE(prefill_op, nullptr);
    ASSERT_EQ(prefill_op->request_ids.size(), 1u) << "the prompt must admit into the state-group config";
    ASSERT_EQ(prefill_op->BlockTables().count("state"), 1u);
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
            ASSERT_EQ(FindForwardBatch(retract_round)->request_ids, std::vector<std::string>{"a"}) << "round " << round;
            SendForwardDone("a", {tok++});
        }
    }
    ASSERT_TRUE(retracted) << "the grower must exhaust capacity and give way";
    ASSERT_EQ(FindForwardBatch(retract_round)->request_ids, std::vector<std::string>{"b"}) << "b admits on a's pages";
    EXPECT_EQ(scheduler_->DecodingSize(), 0u);
    EXPECT_LT(scheduler_->SnapshotPoolFreeBlocks(), free_at_start) << "history pages and the live state are imaged";
    const SnapshotStoreBatch* store = FindSnapshotStore(retract_round);
    ASSERT_NE(store, nullptr);
    EXPECT_GE(std::ranges::count(store->group_ids.at(0), 1u), 1) << "the state group's live checkpoint is imaged";

    SendForwardDone("b", {2000});
    SendAbort(*scheduler_, "a");
    SendAbort(*scheduler_, "b");
    AckImageStores(retract_round);
    PlanOnce();
    EXPECT_EQ(scheduler_->AvailableLcmBlocks(), free_at_start);
    EXPECT_EQ(scheduler_->SnapshotPoolFreeBlocks(), free_at_start) << "the aborted victim's image is released";
}

TEST(CacheProgressTest, JunctionSurvivesPrefillRounds) {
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
    ASSERT_TRUE(admission);

    request.Apply(fsm::SchedulePrefillFirstChunkEvent{/*tokens_this_round=*/4,
                                                      /*reserve_num_tokens_in_next_schedule_event=*/0, &req_pool,
                                                      fsm::PrefillSource::kLocal, &coordinator, std::move(tables),
                                                      /*hit_tokens=*/0,
                                                      fsm::CacheProgress{
                                                          .access_epoch = admission->access_epoch,
                                                          .junction_tokens = 8,
                                                      },
                                                      /*copy_in_blocks=*/{},
                                                      /*load_pairs=*/{}, /*awaits_result=*/false, LiveCountGuard{}});
    ASSERT_TRUE(request.Is<fsm::Prefilling>());
    EXPECT_EQ(request.CacheProgress().junction_tokens, 8);

    request.Apply(fsm::SchedulePrefillEvent{
        /*tokens_this_round=*/4,
        /*reserve_num_tokens_in_next_schedule_event=*/1,
        /*awaits_result=*/false,
    });
    ASSERT_TRUE(request.Is<fsm::Prefilling>());
    EXPECT_EQ(request.CacheProgress().junction_tokens, 8);
}

// A scheduling attempt advances the request's progress in place. A failed one
// leaves the request as it found it -- the retry must see the same pages,
// junction and pending checkpoint as due -- except for an input checkpoint
// hold admission released for capacity.
TEST(CacheProgressTest, AnAttemptThatDoesNotCommitRestoresWhatItAdvanced) {
    BlockPool pool(/*num_lcm_blocks=*/4, {1});
    const CacheBlockRef checkpoint = pool.AcquireBlock(0);
    const CacheBlockRef published = pool.AcquireBlock(0);
    fsm::CacheProgress progress{
        .prefix_hashes = {"page0", "page1"},
        .access_epoch = 7,
        .junction_tokens = 6,
        .resumed_tail_hash = "tail",
        .state_checkpoint_tokens = 4,
        .state_checkpoint_blocks = {checkpoint},
        .published_state_checkpoint_blocks = {published},
        .retained_input_checkpoint = fsm::RetainedInputHold{{pool.AcquireBlock(0)}, LiveHandle{}},
    };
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
        progress.retained_input_checkpoint.Clear();
    }

    EXPECT_EQ(progress.prefix_hashes, (std::vector<std::string>{"page0", "page1"}));
    EXPECT_EQ(progress.access_epoch, 7u);
    EXPECT_EQ(progress.junction_tokens, 6);
    EXPECT_EQ(progress.resumed_tail_hash, std::optional<std::string>{"tail"});
    EXPECT_EQ(progress.state_checkpoint_tokens, 4);
    EXPECT_EQ(progress.state_checkpoint_blocks, std::vector<CacheBlockRef>{checkpoint});
    EXPECT_EQ(progress.published_state_checkpoint_blocks, std::vector<CacheBlockRef>{published});
    EXPECT_TRUE(progress.retained_input_checkpoint.empty()) << "a released hold stays released";
    EXPECT_EQ(pool.NumOccupiedSlots(), 2) << "the released hold's block went back to the pool";
}

TEST(CacheProgressTest, ACommittedAttemptKeepsWhatItAdvanced) {
    fsm::CacheProgress progress{.prefix_hashes = {"page0"}, .junction_tokens = 2};
    {
        StagedCacheProgress staged{progress};
        progress.prefix_hashes.push_back("page1");
        progress.junction_tokens = 0;
        staged.Commit();
    }

    EXPECT_EQ(progress.prefix_hashes, (std::vector<std::string>{"page0", "page1"}));
    EXPECT_EQ(progress.junction_tokens, 0);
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

TEST_F(JunctionCutSuite, CutsTheFirstChunkAtTheJunctionAndPublishesTheCheckpointThere) {
    RequestSpec seed = MakeRequestSpec("seed", /*num_pages=*/6);
    Submit(seed);
    PlanOnce();  // chunk end at token 8: KV pages published, no state
    PlanOnce();  // prompt end at token 12
    SendForwardDone("seed", {42});
    PlanOnce();  // first decode: the prompt-end checkpoint (state@12) is published
    SendForwardDone("seed", {43});
    SendFinish("seed");
    PlanOnce();
    ASSERT_EQ(scheduler_->WaitingSize(), 0u);
    ASSERT_EQ(scheduler_->DecodingSize(), 0u);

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
    ASSERT_EQ(scheduler_->WaitingSize(), 2u);

    ExecutionPlan plan = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(plan);
    ASSERT_NE(batch, nullptr);
    ASSERT_EQ(batch->request_ids, std::vector<std::string>{"first"});
    EXPECT_EQ(batch->extend_prefix_lens, std::vector<std::int32_t>{0});
    EXPECT_EQ(batch->input_lengths, std::vector<std::int32_t>{6}) << "the chunk ends at the junction";
    const std::vector<std::int32_t> state_row = batch->BlockTables().at("state").at(0);
    ASSERT_EQ(state_row.size(), 2u);
    EXPECT_EQ(state_row[0], 0) << "no checkpoint: a cold-start chunk leaves slot 0 null";
    EXPECT_NE(state_row[1], 0);
    EXPECT_EQ(plan.pages_to_zero.at("state"), std::vector<std::int32_t>{state_row[1]});
    SendForwardDone("first");
    const PrefixHitStats at_first = scheduler_->GetHostCacheStats().prefix_hits;
    EXPECT_EQ(at_first.unresumable_kv_tokens, 6u) << "first's six cached KV tokens are recomputed";
    EXPECT_EQ(at_first.device_hit_tokens, 0u);

    // The next chunk's admission publishes the junction's natural checkpoint
    // (state@6 under the sixth token's page hash) and rotates the slots. The
    // chunk completes the prompt, so `second` joins the round behind it.
    plan = PlanOnce();
    batch = FindForwardBatch(plan);
    ASSERT_NE(batch, nullptr);
    ASSERT_EQ(batch->request_ids, (std::vector<std::string>{"first", "second"}));
    EXPECT_EQ(batch->extend_prefix_lens.at(0), 6);
    const std::vector<std::int32_t> rotated = batch->BlockTables().at("state").at(0);
    EXPECT_EQ(rotated[0], state_row[1]) << "the previous chunk's output is this chunk's input";
    EXPECT_NE(rotated[1], 0);
    EXPECT_NE(rotated[1], rotated[0]);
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
        ASSERT_NE(batch, nullptr);
        const auto it = std::ranges::find(batch->request_ids, "third");
        if (it == batch->request_ids.end()) {
            continue;
        }
        const auto row = static_cast<std::size_t>(it - batch->request_ids.begin());
        EXPECT_EQ(batch->extend_prefix_lens.at(row), 6) << "the junction checkpoint is a hit";
        EXPECT_EQ(batch->BlockTables().at("state").at(row)[0], rotated[0]) << "resumes from the published checkpoint";
        const PrefixHitStats at_third = scheduler_->GetHostCacheStats().prefix_hits;
        EXPECT_EQ(at_third.device_hit_tokens, 6u);
        EXPECT_EQ(at_third.unresumable_kv_tokens, 6u) << "third's KV ends at its hit";
        EXPECT_EQ(at_third.host_hit_tokens, 0u) << "no Host pool";
        return;
    }
    FAIL() << "third was never scheduled";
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

TEST_F(JunctionCutSlidingSuite, CutsAtTheFullHistoryCoverageWhenTheWindowThereIsGone) {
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
    ASSERT_EQ(scheduler_->WaitingSize(), 0u);
    ASSERT_EQ(scheduler_->DecodingSize(), 0u);

    RequestSpec first = seed;
    first.request_id = "first";
    for (std::size_t i = 6; i < first.tokens.size(); ++i) {
        first.tokens[i] += 1000;
    }
    Submit(first);
    ExecutionPlan plan = PlanOnce();
    const ForwardBatch* batch = FindForwardBatch(plan);
    ASSERT_NE(batch, nullptr);
    ASSERT_EQ(batch->request_ids, std::vector<std::string>{"first"});
    EXPECT_EQ(batch->extend_prefix_lens, std::vector<std::int32_t>{0});
    EXPECT_EQ(batch->input_lengths, std::vector<std::int32_t>{6}) << "the chunk ends at the full-history coverage";
    SendForwardDone("first");
    plan = PlanOnce();  // publishes state@6 and first's window behind it
    batch = FindForwardBatch(plan);
    ASSERT_NE(batch, nullptr);
    ASSERT_EQ(batch->request_ids, std::vector<std::string>{"first"});
    EXPECT_EQ(batch->extend_prefix_lens.at(0), 6);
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
        ASSERT_NE(batch, nullptr);
        const auto it = std::ranges::find(batch->request_ids, "third");
        if (it == batch->request_ids.end()) {
            continue;
        }
        const auto row = static_cast<std::size_t>(it - batch->request_ids.begin());
        EXPECT_EQ(batch->extend_prefix_lens.at(row), 6) << "the junction's checkpoint and window are a hit";
        return;
    }
    FAIL() << "third was never scheduled";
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
TEST_F(JunctionCutSlidingHostSuite, HostOnlyFullHistoryCutsTheFirstChunkWhenTheWindowThereIsGone) {
    RequestSpec seed = MakeRequestSpec("seed", /*num_pages=*/6);
    Submit(seed);
    AckWriteBacks(PlanOnce());  // tokens 0..8
    SendForwardDone("seed");
    AckWriteBacks(PlanOnce());  // prompt end at token 12
    SendForwardDone("seed", {42});
    SendFinish("seed");
    AckWriteBacks(PlanOnce());
    ASSERT_TRUE(scheduler_->ClearL1Cache());

    RequestSpec first = seed;
    first.request_id = "first";
    for (std::size_t i = 6; i < first.tokens.size(); ++i) {
        first.tokens[i] += 1000;
    }
    Submit(first);
    ExecutionPlan plan = PlanOnce();
    AckWriteBacks(plan);
    const ForwardBatch* batch = FindForwardBatch(plan);
    ASSERT_NE(batch, nullptr);
    ASSERT_EQ(batch->request_ids, std::vector<std::string>{"first"});
    EXPECT_EQ(batch->extend_prefix_lens, std::vector<std::int32_t>{0});
    EXPECT_EQ(batch->input_lengths, std::vector<std::int32_t>{6}) << "the chunk ends at the Host's full-history run";
    SendForwardDone("first");
    plan = PlanOnce();  // publishes state@6 and first's window behind it
    AckWriteBacks(plan);
    batch = FindForwardBatch(plan);
    ASSERT_NE(batch, nullptr);
    ASSERT_EQ(batch->request_ids, std::vector<std::string>{"first"});
    EXPECT_EQ(batch->extend_prefix_lens.at(0), 6);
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
        ASSERT_NE(batch, nullptr);
        const auto it = std::ranges::find(batch->request_ids, "third");
        if (it == batch->request_ids.end()) {
            continue;
        }
        const auto row = static_cast<std::size_t>(it - batch->request_ids.begin());
        EXPECT_EQ(batch->extend_prefix_lens.at(row), 6) << "a later prompt resumes at the Host-reached junction";
        return;
    }
    FAIL() << "third was never scheduled";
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
            EXPECT_TRUE(scheduler_->ClearL1Cache());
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

TEST_F(JunctionReachSlidingOnlySuite, AMissingWindowCutsNothingWithoutAStateGroup) {
    const Outcome out = Run(/*seed_pages=*/6, /*diverge=*/6);
    EXPECT_EQ(out.first_chunks, (Chunks{{0, 8}, {8, 4}}));
    EXPECT_EQ(out.third_resumed, 0);
    EXPECT_EQ(out.unresumable_kv, 0u);
}

// A window wider than a page: first resumes at the seed's chunk end 8 and needs no extra cut at 10.
class JunctionReachSlidingOnlyWideSuite : public JunctionReachSlidingOnlySuite {
protected:
    std::int32_t Window() const override { return 4; }
};

TEST_F(JunctionReachSlidingOnlyWideSuite, AWideWindowAddsNoPrefillRoundWithoutAStateGroup) {
    const Outcome out = Run(/*seed_pages=*/8, /*diverge=*/10);
    EXPECT_EQ(out.first_chunks, (Chunks{{8, 8}}));
    EXPECT_EQ(out.third_resumed, 8);
    EXPECT_EQ(out.unresumable_kv, 0u);
}

// A restricted State group (G = 4): the coverage 10 is off the grid, so the junction stays at 8.
class JunctionReachRestrictedSuite : public JunctionReachSuite {
protected:
    std::int32_t Grain() const override { return 4; }
};

TEST_F(JunctionReachRestrictedSuite, TheJunctionStaysOnTheCheckpointGrid) {
    const Outcome out = Run(/*seed_pages=*/8, /*diverge=*/10);
    EXPECT_EQ(out.first_chunks, (Chunks{{0, 8}, {8, 8}}));
    EXPECT_EQ(out.third_resumed, 8);
    EXPECT_EQ(out.unresumable_kv, 8u);
}

// The same with the seed on the Host alone: the Host's reach stays on the grid at 8 too.
class JunctionReachRestrictedHostSuite : public JunctionReachRestrictedSuite {
protected:
    bool HostOnlySeed() const override { return true; }
};

TEST_F(JunctionReachRestrictedHostSuite, TheHostReachStaysOnTheCheckpointGrid) {
    const Outcome out = Run(/*seed_pages=*/8, /*diverge=*/10);
    EXPECT_EQ(out.third_resumed, 8);
    EXPECT_EQ(out.unresumable_kv, 8u);
}

// A sliding-only model with the seed on the Host alone makes no junction past a missing window either.
class JunctionReachSlidingOnlyHostSuite : public JunctionReachSlidingOnlySuite {
protected:
    bool HostOnlySeed() const override { return true; }
};

TEST_F(JunctionReachSlidingOnlyHostSuite, AHostMissingWindowCutsNothingWithoutAStateGroup) {
    const Outcome out = Run(/*seed_pages=*/6, /*diverge=*/6);
    EXPECT_EQ(out.first_chunks, (Chunks{{0, 8}, {8, 4}}));
    EXPECT_EQ(out.third_resumed, 0);
    EXPECT_EQ(out.unresumable_kv, 0u);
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

TEST_F(JunctionReachDecodeRoleSuite, AMissingWindowMakesNoJunctionOnTheDecodeRole) {
    const RequestSpec seed = MakeRequestSpec("seed", /*num_pages=*/6);
    SubmitBootstrapped(seed);
    ExecutionPlan plan = PlanOnce();
    ASSERT_NE(FindRemoteAdmission(plan), nullptr);
    Land("seed");
    PlanOnce();
    SendForwardDone("seed", {43});
    SendFinish("seed");
    PlanOnce();
    ASSERT_EQ(scheduler_->DecodingSize(), 0u);

    SubmitBootstrapped(Diverging(seed, "first", 6, 1000));
    plan = PlanOnce();
    const ForwardBatch* admission = FindRemoteAdmission(plan);
    ASSERT_NE(admission, nullptr);
    ASSERT_EQ(admission->request_ids, std::vector<std::string>{"first"});
    EXPECT_EQ(scheduler_->GetHostCacheStats().prefix_hits.unresumable_kv_tokens, 0u);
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
TEST_F(JunctionCutHostSuite, HostOnlyKvCutsTheFirstChunkAtTheJunction) {
    RequestSpec seed = MakeRequestSpec("seed", /*num_pages=*/6);
    Submit(seed);
    AckWriteBacks(PlanOnce());  // chunk end at token 8
    SendForwardDone("seed");
    AckWriteBacks(PlanOnce());  // prompt end at token 12
    SendForwardDone("seed", {42});
    SendFinish("seed");
    AckWriteBacks(PlanOnce());
    ASSERT_EQ(scheduler_->HostPoolCachedBlocks(), 7) << "six KV pages and state@12";
    ASSERT_TRUE(scheduler_->ClearL1Cache());
    // The clear evicts the six pages and state@12; Host holds all seven.
    const CacheEvictor::DeviceEvictionCounts flushed = scheduler_->GetHostCacheStats().device_evictions.flush;
    EXPECT_EQ(flushed.blocks, 7u);
    EXPECT_EQ(flushed.host_resident, 7u);

    RequestSpec first = seed;
    first.request_id = "first";
    for (std::size_t i = 6; i < first.tokens.size(); ++i) {
        first.tokens[i] += 1000;
    }
    Submit(first);
    ExecutionPlan plan = PlanOnce();
    AckWriteBacks(plan);
    const ForwardBatch* batch = FindForwardBatch(plan);
    ASSERT_NE(batch, nullptr);
    ASSERT_EQ(batch->request_ids, std::vector<std::string>{"first"});
    EXPECT_EQ(batch->extend_prefix_lens, std::vector<std::int32_t>{0});
    EXPECT_EQ(batch->input_lengths, std::vector<std::int32_t>{6}) << "the chunk ends at the junction";
    SendForwardDone("first");
    const PrefixHitStats at_first = scheduler_->GetHostCacheStats().prefix_hits;
    EXPECT_EQ(at_first.unresumable_kv_tokens, 6u) << "first's six Host KV tokens are recomputed";
    EXPECT_EQ(at_first.host_hit_tokens, 0u);

    // The next chunk's admission publishes the junction's natural checkpoint
    // (state@6) over the KV the Host already holds.
    plan = PlanOnce();
    AckWriteBacks(plan);
    batch = FindForwardBatch(plan);
    ASSERT_NE(batch, nullptr);
    ASSERT_EQ(batch->request_ids, std::vector<std::string>{"first"});
    EXPECT_EQ(batch->extend_prefix_lens.at(0), 6);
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
        ASSERT_NE(batch, nullptr);
        const auto it = std::ranges::find(batch->request_ids, "third");
        if (it == batch->request_ids.end()) {
            continue;
        }
        const auto row = static_cast<std::size_t>(it - batch->request_ids.begin());
        EXPECT_EQ(batch->extend_prefix_lens.at(row), 6) << "the junction checkpoint is a hit";
        EXPECT_EQ(batch->BlockTables().at("state").at(row)[0], checkpoint) << "resumes from the published checkpoint";
        const PrefixHitStats at_third = scheduler_->GetHostCacheStats().prefix_hits;
        EXPECT_EQ(at_third.device_hit_tokens, 6u);
        EXPECT_EQ(at_third.host_hit_tokens, 0u) << "the Device holds the junction's KV and checkpoint";
        return;
    }
    FAIL() << "third was never scheduled";
}

TEST(CacheProgressTest, RemotePrefillPreservesDecodeReserve) {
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
    ASSERT_TRUE(admission);

    request.Apply(fsm::SchedulePrefillFirstChunkEvent{/*tokens_this_round=*/4,
                                                      /*reserve_num_tokens_in_next_schedule_event=*/3, &req_pool,
                                                      fsm::PrefillSource::kRemote, &coordinator, std::move(tables),
                                                      /*hit_tokens=*/0,
                                                      fsm::CacheProgress{.access_epoch = admission->access_epoch},
                                                      /*copy_in_blocks=*/{},
                                                      /*load_pairs=*/{}, /*awaits_result=*/false, LiveCountGuard{}});
    ASSERT_TRUE(request.Is<fsm::RemotePrefilling>());

    request.Apply(fsm::RemotePrefillDoneEvent{/*token=*/42});

    ASSERT_TRUE(request.Is<fsm::PrefillDone>());
    EXPECT_EQ(request.ReserveNumTokensInNextScheduleEvent(), 3);
}

TEST(RetractionStateFsmTest, ADecodingVictimSuspendsAndResumesDecodingWithTheSameTokens) {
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
    ASSERT_TRUE(admission);
    request.Apply(fsm::SchedulePrefillFirstChunkEvent{
        /*tokens_this_round=*/4,
        /*reserve_num_tokens_in_next_schedule_event=*/1,
        &req_pool,
        fsm::PrefillSource::kRemote,
        &coordinator,
        std::move(tables),
        /*hit_tokens=*/0,
        fsm::CacheProgress{.access_epoch = admission->access_epoch},
        /*copy_in_blocks=*/{},
        /*load_pairs=*/{},
        /*awaits_result=*/false,
        LiveCountGuard{},
    });
    request.Apply(fsm::RemotePrefillDoneEvent{/*token=*/42});
    request.Apply(fsm::ScheduleDecodeEvent{/*decode_input_tokens=*/1, DecodeSlotIndex{}});
    coordinator.ConsumeReservedTokens(request.BlockTablesRef(), 1);
    ASSERT_TRUE(request.Is<fsm::Decoding>());
    ASSERT_EQ(request.TokenSize(), 5);

    RetractForTest(request, coordinator, slots, /*epoch=*/1);
    ASSERT_TRUE(request.Is<fsm::Retracted>());
    EXPECT_EQ(request.PrefillSize(), 4) << "no rebase: the prompt window is intact";
    EXPECT_EQ(request.TokenSize(), 5);
    EXPECT_FALSE(request.HoldsPages());
    EXPECT_EQ(device_pool.NumEmptyLcmBlocks(), device_pool.NumLcmBlocks());
    EXPECT_EQ(req_pool.AvailableSlots(), 4) << "the request pool slot is released";
    const auto* retracted = request.GetIf<fsm::Retracted>();
    ASSERT_TRUE(std::holds_alternative<fsm::ResumeDecoding>(retracted->shape));
    EXPECT_TRUE(retracted->ResumesGeneration());
    EXPECT_EQ(retracted->cache_progress.access_epoch, admission->access_epoch) << "the progress survives";

    // The restore rebuilds the tables and takes a request pool slot again;
    // the request is not schedulable until the copy's ACK.
    std::vector<BlockTable> restored(coordinator.NumGroups());
    std::vector<GroupDemand> demands{GroupDemand{.table = &restored[0], .extent = DenseGrowth{0}, .reserve_tokens = 1}};
    const auto restore =
        coordinator.Restore(retracted->image, demands, /*copy_in_point=*/std::nullopt, admission->access_epoch);
    ASSERT_TRUE(restore);
    ASSERT_EQ(restore->snapshot_pairs.size(), 2u) << "the 4 computed prompt tokens; the decode input has no KV yet";
    request.Apply(fsm::ScheduleRestoreEvent{&coordinator, std::move(restored), /*copy_in_blocks=*/{}, /*restore_op=*/3,
                                            LiveCountGuard{}});
    ASSERT_TRUE(request.Is<fsm::Restoring>());
    EXPECT_TRUE(request.HoldsPages());
    EXPECT_EQ(request.ResultsInFlight(), 0);
    EXPECT_EQ(request.GetIf<fsm::Restoring>()->restore_op, 3u);
    EXPECT_EQ(snapshot_pool.NumEmptyLcmBlocks(), 12 - 2) << "the image lives until the ACK";

    request.Apply(fsm::RestoreDoneEvent{req_pool.Allocate(), DecodeSlotIndex{}});
    ASSERT_TRUE(request.Is<fsm::Decoding>());
    EXPECT_EQ(request.TokenSize(), 5);
    EXPECT_EQ(request.NumComputedTokens(), 4);
    EXPECT_EQ(request.ReserveNumTokensInNextScheduleEvent(), 1);
    EXPECT_EQ(request.BlockTablesRef()[0].NumBlocks(), 3) << "the imaged pages plus the re-reserved decode slot";
    EXPECT_EQ(slots.AvailableSlots(), 4) << "the blob slot returns with the image";
    EXPECT_TRUE(request.ResumedByRestore()) << "the first decode must carry its token: the new slot has no capture";
    request.Apply(fsm::ScheduleDecodeEvent{/*decode_input_tokens=*/1, DecodeSlotIndex{}});
    EXPECT_FALSE(request.ResumedByRestore()) << "consumed by the first decode";
    // The restore op's pairs (held by the transfer manager in production) are
    // the last owners of the image blocks.
    EXPECT_EQ(snapshot_pool.NumEmptyLcmBlocks(), 12 - 2);
}

// Drive the FSM directly to pin the PrefillDone retract overload.
TEST(SnapshotRetractEvent, APrefillDoneVictimResumesAsPrefillDone) {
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
    ASSERT_TRUE(admission);

    // Whole 4-token prompt in one chunk -> PrefillDone: holds pages, no decode yet.
    request.Apply(fsm::SchedulePrefillFirstChunkEvent{/*tokens_this_round=*/4,
                                                      /*reserve_num_tokens_in_next_schedule_event=*/1, &req_pool,
                                                      fsm::PrefillSource::kLocal, &coordinator, std::move(tables),
                                                      /*hit_tokens=*/0,
                                                      fsm::CacheProgress{.access_epoch = admission->access_epoch},
                                                      /*copy_in_blocks=*/{},
                                                      /*load_pairs=*/{}, /*awaits_result=*/false, LiveCountGuard{}});
    ASSERT_TRUE(request.Is<fsm::PrefillDone>());
    EXPECT_EQ(request.CacheProgress().access_epoch, admission->access_epoch);
    ASSERT_LT(pool.NumEmptyLcmBlocks(), 8);

    // The last chunk's ExtendResult lands while still PrefillDone.
    request.Apply(fsm::ExtendResultEvent{{42}, /*await_destination=*/false});

    RetractForTest(request, coordinator, slots, /*epoch=*/1);
    EXPECT_TRUE(request.Is<fsm::Retracted>());
    EXPECT_EQ(pool.NumEmptyLcmBlocks(), 8) << "the retract must release every page";
    EXPECT_EQ(request.TokenSize(), 5);
    EXPECT_EQ(request.PrefillSize(), 4) << "the sampled token is not folded into the prompt";
    const auto* retracted = request.GetIf<fsm::Retracted>();
    const auto* shape = std::get_if<fsm::ResumePrefillDone>(&retracted->shape);
    ASSERT_NE(shape, nullptr);
    EXPECT_EQ(shape->window.begin + shape->window.size, 4);
    EXPECT_EQ(retracted->image.tables.size(), 2u) << "every group is imaged";
    EXPECT_EQ(retracted->image.tables[0].slots.size(), 2u);
    EXPECT_EQ(retracted->image.tables[1].slots.size(), 2u);

    std::vector<BlockTable> restored(coordinator.NumGroups());
    std::vector<GroupDemand> demands{
        GroupDemand{.table = &restored[0], .extent = DenseGrowth{0}, .reserve_tokens = 1},
        GroupDemand{.table = &restored[1], .extent = DenseGrowth{0}, .reserve_tokens = 1},
    };
    ASSERT_TRUE(
        coordinator.Restore(retracted->image, demands, /*copy_in_point=*/std::nullopt, admission->access_epoch));
    request.Apply(fsm::ScheduleRestoreEvent{&coordinator, std::move(restored), /*copy_in_blocks=*/{}, /*restore_op=*/1,
                                            LiveCountGuard{}});
    request.Apply(fsm::RestoreDoneEvent{req_pool.Allocate(), DecodeSlotIndex{}});
    ASSERT_TRUE(request.Is<fsm::PrefillDone>());
    EXPECT_EQ(request.NumComputedTokens(), 4);
    EXPECT_EQ(request.LastToken(), 42) << "the bootstrap token for its first decode is still there";
    EXPECT_TRUE(request.ResumedByRestore()) << "and that decode carries it explicitly on every role";
}

}  // namespace tokenspeed::test
