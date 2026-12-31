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

#include "scheduler_test.h"

#include <limits>
#include <memory>

#include "cache_event_test_sink.h"
#include "integration_test_helper.h"

namespace tokenspeed {

// Place the real owner at the wire rollover boundary without issuing 2^32
// transfers. The test below still creates and retires its actual tickets.
struct TierTransferManagerTestAccess {
    static void SetNextOperation(TierTransferManager& manager, std::uint64_t value) { manager.next_op_id_ = value; }
};

}  // namespace tokenspeed

namespace tokenspeed::test {

TEST_CASE("CacheRestoreIdentityTest.WireIdRolloverPreservesGenerationAndTicketOwnership") {
    BlockPool device_pool{8, {1}};
    BlockPool host_pool{8, {1}};
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2}};
    auto coordinator = MakeCoordinator(specs, 2, device_pool, false, &host_pool, nullptr, nullptr, false, false, 0);
    ReqPoolAllocator request_slots(2);
    SnapshotSlotAllocator blob_slots(2);
    TierTransferManager manager(coordinator);
    TierTransferManagerTestAccess::SetNextOperation(manager, std::numeric_limits<std::uint32_t>::max());
    auto first_slot = request_slots.Allocate();
    first_slot.BindOwner("a", 11);
    const auto first =
        manager.StartSnapshotRestore("a", std::move(first_slot), DecodeSlotIndex{},
                                     std::make_shared<SnapshotSlotIndex>(blob_slots.Allocate()), {}, {}, 0);
    auto second_slot = request_slots.Allocate();
    second_slot.BindOwner("b", 22);
    const auto second =
        manager.StartSnapshotRestore("b", std::move(second_slot), DecodeSlotIndex{},
                                     std::make_shared<SnapshotSlotIndex>(blob_slots.Allocate()), {}, {}, 0);
    CHECK(first.op_id == std::numeric_limits<std::uint32_t>::max());
    CHECK(first.telemetry.op_generation == 0u);
    CHECK(second.op_id == 0u);
    CHECK(second.telemetry.op_generation == 1u);
    CHECK(first.telemetry.slot_generation == 1u);
    CHECK(second.telemetry.slot_generation == 1u);
    CHECK(request_slots.AvailableSlots() == 0);
    {
        auto released = manager.CompleteSnapshotRestore(first.op_id, false);
        CHECK(released.request_pool_index.valid());
        CHECK(released.request_pool_index.generation() == first.telemetry.slot_generation);
        CHECK(request_slots.AvailableSlots() == 0);
    }
    CHECK(request_slots.AvailableSlots() == 1);
    manager.CompleteSnapshotRestore(second.op_id, false);
    CHECK(request_slots.AvailableSlots() == 2);
    CHECK(blob_slots.AvailableSlots() == 2);
    CHECK_FALSE(manager.CompleteSnapshotRestore(first.op_id, false).request_pool_index.valid());
}

TEST_CASE("CacheRestoreIdentityTest.PrefixLoadWireIdsAlsoCarryTheirOwnersWrapGeneration") {
    BlockPool device_pool{8, {1}};
    BlockPool host_pool{8, {1}};
    const std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2}};
    auto coordinator = MakeCoordinator(specs, 2, device_pool, false, &host_pool, nullptr, nullptr, false, false, 0);
    const std::array<std::int32_t, 1> buckets{0};
    auto device = device_pool.AcquireBlocksInBuckets(0, buckets);
    auto host = host_pool.AcquireBlocksInBuckets(0, buckets);
    const CacheKey key{.group_id = 0, .content_hash = ContentHash{"prefix"}};
    coordinator.Host().CacheHostBlock(host.front(), key, std::nullopt);
    TierTransferManager manager(coordinator);
    TierTransferManagerTestAccess::SetNextOperation(manager, std::numeric_limits<std::uint32_t>::max());
    const BlockTransfer row{.group_id = 0, .source = host.front(), .destination = device.front(), .key = key};
    const auto first = manager.StartPrefixLoad({row});
    CHECK(first.op_id == std::numeric_limits<std::uint32_t>::max());
    CHECK(first.telemetry.op_generation == 0u);
    manager.CompleteLoadBack(first.op_id);
    const auto second = manager.StartPrefixLoad({row});
    CHECK(second.op_id == 0u);
    CHECK(second.telemetry.op_generation == 1u);
    manager.CompleteLoadBack(second.op_id);
}

class CacheEventOwnershipTest : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        auto config = SchedulerTestSuite::MakeConfig();
        config.max_batch_size = 1;
        config.max_resident_requests = 1;
        config.disable_prefix_cache = true;
        config.disable_l2_cache = true;
        config.debug_force_retraction_interval = 3;
        SetTestSnapshotPool(config);
        return config;
    }
    void SetUp() override {
        SchedulerTestSuite::SetUp();
        scheduler_->SetCacheEventSink(sink_);
    }
    void TearDown() override { scheduler_.reset(); }

    void DriveToRestoring() {
        auto first = MakeRequestSpec("a", 2);
        first.admission_id = 11;
        Submit(first);
        PlanOnce();
        SendForwardDone("a", {42});
        AckImageStores(PlanOnce());
        SendForwardDone("a", {43});
        const auto retraction = PlanOnce();
        REQUIRE(FindSnapshotStore(retraction) != nullptr);
        REQUIRE(sink_->slots.size() == 2u);
        CHECK_FALSE(sink_->slots.back().assigned);
        CHECK(sink_->restores.empty());

        // The old row really belongs to another admission while the image's
        // store is still pending. Its release lets the restore reuse that row.
        auto other = MakeRequestSpec("b", 1, 100);
        other.admission_id = 22;
        Submit(other);
        const auto admit_other = PlanOnce();
        REQUIRE(FindForwardBatch(admit_other) != nullptr);
        REQUIRE(FindForwardBatch(admit_other)->request_ids == std::vector<std::string>{"b"});
        SendForwardDone("b", {142});
        SendAbortEvent("b");
        const auto still_pending = PlanOnce();
        CHECK(FindRestore(still_pending) == nullptr);
        CHECK(sink_->restores.empty());
        AckImageStores(retraction);
        restore_plan_ = PlanOnce();
        REQUIRE(FindRestore(restore_plan_) != nullptr);
        REQUIRE(sink_->restores.size() == 1u);
    }

    std::shared_ptr<RecordingCacheEventSink> sink_{std::make_shared<RecordingCacheEventSink>()};
    ExecutionPlan restore_plan_;
};

TEST_CASE_METHOD(scheduler_test::Prepared<CacheEventOwnershipTest>,
                 "CacheEventOwnershipTest.RestoreJoinsTheActualPriorAndNewOwnersAndFrozenFrontiers") {
    DriveToRestoring();
    REQUIRE(sink_->restores.size() == 1u);
    const auto& op = sink_->restores.front();
    const auto& context = op.telemetry;
    CHECK(context.admission_id == 11u);
    CHECK(context.previous_slot == op.request_pool_index);
    CHECK(context.previous_slot_generation == 1u);
    CHECK(context.slot_generation == 3u);
    CHECK(context.slot_previous_admission_id == 22u);
    CHECK(context.restore_sequence == 1u);
    CHECK(context.committed_tokens == 6);
    CHECK(context.computed_tokens == 5);
    CHECK(context.prompt_tokens == 4);
    CHECK(context.op_generation == 0u);
    REQUIRE(sink_->slots.size() == 5u);
    CHECK(sink_->slots[2].admission_id == 22u);
    CHECK(sink_->slots[2].generation == 2u);
    CHECK(sink_->slots[2].previous_admission_id == 11u);
    CHECK(FindRestore(restore_plan_)->telemetry.at(0) == context);
    CHECK(FindRestore(restore_plan_)->op_ids.at(0) == op.op_id);
    CHECK(scheduler_->RequestTokenSize("a") == 6);
    REQUIRE(FindForwardBatch(restore_plan_) != nullptr);
    CHECK(FindForwardBatch(restore_plan_)->request_ids.empty());
    AckRestores(restore_plan_);
    {
        INFO("ACK transfers the handle, not its ownership");
        CHECK(sink_->slots.size() == 5u);
    }
    const auto resumed = PlanOnce();
    REQUIRE(FindForwardBatch(resumed) != nullptr);
    CHECK(FindForwardBatch(resumed)->request_ids == std::vector<std::string>{"a"});
}

TEST_CASE_METHOD(scheduler_test::Prepared<CacheEventOwnershipTest>,
                 "CacheEventOwnershipTest.CancellationCannotReleaseTheRestoringOwnerBeforeAck") {
    DriveToRestoring();
    REQUIRE(sink_->restores.size() == 1u);
    const auto assigned = sink_->slots.back();
    SendAbortEvent("a");
    CHECK(scheduler_->FreeRequestSlots() == 0);
    CHECK(sink_->slots.size() == 5u);
    AckRestores(restore_plan_);
    REQUIRE(sink_->slots.size() == 6u);
    CHECK_FALSE(sink_->slots.back().assigned);
    CHECK(sink_->slots.back().admission_id == assigned.admission_id);
    CHECK(sink_->slots.back().generation == assigned.generation);
    CHECK(scheduler_->FreeRequestSlots() == 1);
    AckRestores(restore_plan_);
    {
        INFO("duplicate ACK cannot release twice");
        CHECK(sink_->slots.size() == 6u);
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<CacheEventOwnershipTest>,
                 "CacheEventOwnershipTest.SchedulerKeepsTheSinkThroughPendingTicketDestruction") {
    auto retired = std::make_shared<std::vector<RecordedSlotOwnership>>();
    sink_ =
        std::shared_ptr<RecordingCacheEventSink>(new RecordingCacheEventSink, [retired](RecordingCacheEventSink* sink) {
            *retired = std::move(sink->slots);
            delete sink;
        });
    scheduler_->SetCacheEventSink(sink_);
    DriveToRestoring();
    SendAbortEvent("a");
    REQUIRE(sink_->slots.size() == 5u);
    std::weak_ptr<RecordingCacheEventSink> weak = sink_;
    sink_.reset();
    {
        INFO("the caller no longer has to keep the sink alive");
        CHECK_FALSE(weak.expired());
    }
    scheduler_.reset();
    CHECK(weak.expired());
    REQUIRE(retired->size() == 6u);
    CHECK_FALSE(retired->back().assigned);
    CHECK(retired->back().admission_id == 11u);
    CHECK(retired->back().generation == 3u);
}

TEST_CASE_METHOD(scheduler_test::Prepared<CacheEventOwnershipTest>,
                 "CacheEventOwnershipTest.EachSuccessfulRestoreAdvancesSequenceWithinTheSameAdmission") {
    DriveToRestoring();
    AckRestores(restore_plan_);
    PlanOnce();
    SendForwardDone("a", {44});
    PlanOnce();
    SendForwardDone("a", {45});
    const auto retraction = PlanOnce();
    REQUIRE(FindSnapshotStore(retraction) != nullptr);
    AckImageStores(retraction);
    const auto restored = PlanOnce();
    REQUIRE(FindRestore(restored) != nullptr);
    REQUIRE(sink_->restores.size() == 2u);
    const auto& context = sink_->restores.back().telemetry;
    CHECK(context.admission_id == 11u);
    CHECK(context.restore_sequence == 2u);
    CHECK(context.previous_slot_generation == 3u);
    CHECK(context.slot_generation == 4u);
    CHECK(context.slot_previous_admission_id == 11u);
    CHECK(context.committed_tokens == 8);
    CHECK(context.computed_tokens == 7);
}

TEST_CASE_METHOD(scheduler_test::Prepared<CacheEventOwnershipTest>,
                 "CacheEventOwnershipTest.AReusedExternalRequestIdHasANewAdmissionOwner") {
    auto first = MakeRequestSpec("reused", 1);
    first.admission_id = 11;
    Submit(first);
    PlanOnce();
    SendForwardDone("reused", {42});
    SendAbortEvent("reused");
    PlanOnce();
    first.admission_id = 22;
    Submit(first);
    PlanOnce();
    REQUIRE(sink_->slots.size() == 3u);
    CHECK(sink_->slots.back().request_id == "reused");
    CHECK(sink_->slots.back().admission_id == 22u);
    CHECK(sink_->slots.back().previous_admission_id == 11u);
    CHECK(sink_->slots.back().generation == 2u);
}

TEST_CASE_METHOD(scheduler_test::Prepared<CacheEventOwnershipTest>,
                 "CacheEventOwnershipTest.EnablingObservationRequiresTheExistingAdmissionIdentity") {
    auto request = MakeRequestSpec("a", 1);
    CHECK_THROWS_AS(Submit(request), std::invalid_argument);
    CHECK(sink_->slots.empty());
    request.admission_id = 11;
    Submit(request);
    CHECK_THROWS_AS(scheduler_->SetCacheEventSink(nullptr), std::logic_error);
}

TEST_CASE_METHOD(scheduler_test::Prepared<CacheEventOwnershipTest>,
                 "CacheEventOwnershipTest.ObservationDoesNotChangePlansOrResourceCounts") {
    Scheduler unobserved(Config());
    const auto options = Scheduler::PlanOptions{.allow_prefill = true, .apply_prefill_watermark = false};
    auto request = MakeRequestSpec("a", 2);
    request.admission_id = 11;
    Submit(request);
    unobserved.SubmitRequests({request});
    for (int round = 0; round < 5; ++round) {
        const auto observed_plan = PlanOnce();
        CHECK(observed_plan == unobserved.NextExecutionPlan(options));
        CHECK(scheduler_->FreeRequestSlots() == unobserved.FreeRequestSlots());
        ExecutionEvent event;
        if (const auto* batch = FindForwardBatch(observed_plan); batch && !batch->request_ids.empty()) {
            event.With(forward::ExtendResult{.request_id = "a", .tokens = {42 + round}});
        }
        if (const auto* store = FindSnapshotStore(observed_plan)) {
            for (auto id : store->op_ids) event.With(cache::SnapshotDone{.op_id = id});
        }
        if (const auto* restore = FindRestore(observed_plan)) {
            for (auto id : restore->op_ids) event.With(cache::RestoreDone{.op_id = id});
        }
        scheduler_->Advance(event);
        unobserved.Advance(std::move(event));
    }
    CHECK(sink_->restores.size() == 1u);
}

class CacheEventDecodeOwnershipTest : public CacheEventOwnershipTest {
protected:
    SchedulerConfig MakeConfig() override {
        auto config = CacheEventOwnershipTest::MakeConfig();
        config.debug_force_retraction_interval = 0;
        config.device_allocator.total_pages = 128;
        config.cache_groups.front().total_pages = 128;
        return config;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<CacheEventDecodeOwnershipTest>,
                 "CacheEventDecodeOwnershipTest.SteadyDecodeMovesKeepOneOwnerAndIdenticalPlans") {
    Scheduler unobserved(Config());
    const auto options = Scheduler::PlanOptions{.allow_prefill = true, .apply_prefill_watermark = false};
    const std::string request_id(256, 'r');
    auto request = MakeRequestSpec(request_id, 2);
    request.admission_id = 11;
    Submit(request);
    unobserved.SubmitRequests({request});
    for (int round = 0; round < 64; ++round) {
        const auto observed_plan = PlanOnce();
        CHECK(observed_plan == unobserved.NextExecutionPlan(options));
        const auto* batch = FindForwardBatch(observed_plan);
        REQUIRE(batch != nullptr);
        REQUIRE(batch->request_ids == std::vector<std::string>{request_id});
        {
            INFO("FSM moves must not assign or release the slot");
            REQUIRE(sink_->slots.size() == 1u);
        }
        ExecutionEvent event;
        event.With(forward::ExtendResult{.request_id = request_id, .tokens = {42 + round}});
        scheduler_->Advance(event);
        unobserved.Advance(std::move(event));
        CHECK(scheduler_->RequestTokenSize(request_id) == 4 + round + 1);
        CHECK(scheduler_->RequestTokenSize(request_id) == unobserved.RequestTokenSize(request_id));
        CHECK(scheduler_->FreeRequestSlots() == unobserved.FreeRequestSlots());
    }
    SendFinish(request_id);
    PlanOnce();
    REQUIRE(sink_->slots.size() == 2u);
    const auto& released = sink_->slots.back();
    CHECK_FALSE(released.assigned);
    CHECK(released.request_id == request_id);
    CHECK(released.admission_id == 11u);
    CHECK(released.generation == 1u);
    CHECK(released.previous_admission_id == 0u);
    CHECK(sink_->restores.empty());
}

class CachePrefixOwnershipTest : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        auto config = SchedulerTestSuite::MakeConfig();
        config.max_batch_size = 1;
        config.max_resident_requests = 1;
        SetTestSnapshotPool(config);
        return config;
    }
    void SetUp() override {
        SchedulerTestSuite::SetUp();
        scheduler_->SetCacheEventSink(sink_);
    }
    std::shared_ptr<RecordingCacheEventSink> sink_{std::make_shared<RecordingCacheEventSink>()};
};

TEST_CASE_METHOD(scheduler_test::Prepared<CachePrefixOwnershipTest>,
                 "CachePrefixOwnershipTest.PrefixAttributionSurvivesCancellationAndRequestIdReuse") {
    auto request = MakeRequestSpec("reused", 4);
    request.admission_id = 11;
    Submit(request);
    AckWriteBacks(PlanOnce());
    SendForwardDone("reused", {42});
    SendFinish("reused");
    AckWriteBacks(PlanOnce());
    REQUIRE(scheduler_->ClearL1Cache());

    request.admission_id = 22;
    Submit(request);
    const auto load_plan = PlanOnce();
    const auto loads = ExtractCacheOpsOfKind<LoadBackBatch>(load_plan);
    REQUIRE(loads.size() == 1u);
    const auto& batch = std::get<LoadBackBatch>(loads.front());
    REQUIRE(batch.op_ids.size() == 1u);
    CHECK(batch.request_ids == std::vector<std::string>{"reused"});
    REQUIRE(sink_->prefix_loads.size() == 1u);
    const auto scheduled = sink_->prefix_loads.front();
    CHECK(scheduled.op_id == batch.op_ids.front());
    CHECK(scheduled.telemetry == batch.telemetry.front());
    CHECK(scheduled.telemetry.admission_id == 22u);
    CHECK(scheduled.telemetry.slot_generation == 2u);
    CHECK(scheduled.telemetry.op_generation == 0u);
    CHECK(scheduled.telemetry.request_pool_index == FindForwardBatch(load_plan)->request_pool_indices.front());
    CHECK_FALSE(scheduled.transfers.empty());

    SendAbortEvent("reused");
    DrainForwardResults("reused");
    PlanOnce();
    auto successor = MakeRequestSpec("reused", 1, 100);
    successor.admission_id = 33;
    Submit(successor);
    PlanOnce();
    CHECK(sink_->slots.back().admission_id == 33u);
    CHECK(sink_->slots.back().generation == 3u);
    CHECK(batch.telemetry.front().admission_id == 22u);
    CHECK(batch.telemetry.front().slot_generation == 2u);
    SendLoadBackDone(scheduled.op_id);
    {
        INFO("a late copy ACK does not release the successor's row");
        CHECK(scheduler_->FreeRequestSlots() == 0);
    }
}

class CacheEventMidPrefillTest : public CacheEventOwnershipTest {
protected:
    SchedulerConfig MakeConfig() override {
        auto config = CacheEventOwnershipTest::MakeConfig();
        config.max_scheduled_tokens = 4;
        config.debug_force_retraction_interval = -2;
        return config;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<CacheEventMidPrefillTest>,
                 "CacheEventMidPrefillTest.FullPromptCommitmentIsDistinctFromTheComputedChunkFrontier") {
    auto request = MakeRequestSpec("prompt", 6);
    request.admission_id = 11;
    Submit(request);
    const auto prefill = PlanOnce();
    REQUIRE(FindForwardBatch(prefill) != nullptr);
    SendForwardDone("prompt");
    const auto retraction = PlanOnce();
    REQUIRE(FindSnapshotStore(retraction) != nullptr);
    AckImageStores(retraction);
    const auto restored = PlanOnce();
    REQUIRE(FindRestore(restored) != nullptr);
    REQUIRE(sink_->restores.size() == 1u);
    const auto& context = sink_->restores.back().telemetry;
    CHECK(context.prompt_tokens == 12);
    CHECK(context.committed_tokens == 12);
    CHECK(context.computed_tokens == 4);
    CHECK(context.previous_slot_generation == 1u);
    CHECK(context.slot_generation == 2u);
}

}  // namespace tokenspeed::test
