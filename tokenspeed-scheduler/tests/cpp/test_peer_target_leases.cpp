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

#include "scheduler/peer_target_leases.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cache/core/block_pool.h"
#include "cache/core/cache_block_ref.h"
#include "cache/tier/peer.h"

namespace tokenspeed::test {
namespace {

using Disposition = PeerTargetLeases::AttemptDisposition;
using Result = PeerTargetLeases::FinishResult;

PeerLeaseId MakeLease(std::uint64_t id, std::string reader = "reader") {
    return PeerLeaseId{.reader = std::move(reader), .id = id};
}

class PeerTargetLeasesTest : public ::testing::Test {
protected:
    static constexpr std::int32_t kPoolBlocks = 16;

    PeerTargetLeasesTest() : pool_{kPoolBlocks, {1}} {}

    std::vector<CacheBlockRef> Acquire(std::int32_t count) { return pool_.AcquireBlocks(0, count); }

    BlockPool pool_;
};

TEST_F(PeerTargetLeasesTest, EmptyStateDefaultsAndNoOpOperations) {
    PeerTargetLeases leases;
    EXPECT_FALSE(leases.HasFrozenTargets());
    EXPECT_TRUE(leases.CanStartNewLanding());
    EXPECT_EQ(leases.FrozenTargetCount(), 0u);
    EXPECT_EQ(leases.FrozenBlockCount(), 0u);
    EXPECT_EQ(leases.FrozenLandings(), 0u);
    EXPECT_EQ(leases.ActiveAttemptCount(), 0u);
    EXPECT_EQ(leases.HeldLeaseCount(), 0u);

    const PeerTargetLeases::FrozenStats stats = leases.GetFrozenStats();
    EXPECT_EQ(stats.frozen_targets, 0u);
    EXPECT_EQ(stats.frozen_blocks, 0u);
    EXPECT_EQ(stats.frozen_landings, 0u);

    const PeerLeaseId unknown = MakeLease(42);
    EXPECT_FALSE(leases.ContainsLease(unknown));
    EXPECT_FALSE(leases.IsFrozen(unknown));
    EXPECT_EQ(leases.FinishAttempt("missing", unknown, Disposition::kRetire), Result::kIgnored);
    EXPECT_EQ(leases.FinishAttempt("missing", unknown, Disposition::kFreeze), Result::kIgnored);
    EXPECT_FALSE(leases.Retire(unknown));
    EXPECT_EQ(leases.FrozenLandings(), 0u);
}

TEST_F(PeerTargetLeasesTest, NormalAttemptFinishRetiresAndReleasesBlocks) {
    PeerTargetLeases leases;
    const PeerLeaseId lease = MakeLease(1);
    std::vector<CacheBlockRef> blocks = Acquire(3);
    ASSERT_EQ(blocks.size(), 3u);
    EXPECT_EQ(pool_.NumEmptyLcmBlocks(), kPoolBlocks - 3);

    leases.TrackAttempt("req-1", lease, std::move(blocks));
    EXPECT_EQ(leases.ActiveAttemptCount(), 1u);
    EXPECT_EQ(leases.HeldLeaseCount(), 1u);
    EXPECT_TRUE(leases.ContainsLease(lease));
    EXPECT_FALSE(leases.IsFrozen(lease));
    EXPECT_FALSE(leases.HasFrozenTargets());
    EXPECT_TRUE(leases.CanStartNewLanding());
    EXPECT_EQ(pool_.NumEmptyLcmBlocks(), kPoolBlocks - 3);

    EXPECT_EQ(leases.FinishAttempt("req-1", lease, Disposition::kRetire), Result::kRetired);
    EXPECT_EQ(leases.ActiveAttemptCount(), 0u);
    EXPECT_EQ(leases.HeldLeaseCount(), 0u);
    EXPECT_FALSE(leases.ContainsLease(lease));
    EXPECT_FALSE(leases.IsFrozen(lease));
    EXPECT_EQ(pool_.NumEmptyLcmBlocks(), kPoolBlocks);

    const PeerTargetLeases::FrozenStats stats = leases.GetFrozenStats();
    EXPECT_EQ(stats.frozen_targets, 0u);
    EXPECT_EQ(stats.frozen_blocks, 0u);
    EXPECT_EQ(stats.frozen_landings, 0u);

    // Duplicate finish or retire after clean retirement is a no-op.
    EXPECT_EQ(leases.FinishAttempt("req-1", lease, Disposition::kRetire), Result::kIgnored);
    EXPECT_EQ(leases.FinishAttempt("req-1", lease, Disposition::kFreeze), Result::kIgnored);
    EXPECT_FALSE(leases.Retire(lease));
}

TEST_F(PeerTargetLeasesTest, FrozenAttemptHoldsBlocksUntilMatchingRetire) {
    PeerTargetLeases leases;
    const PeerLeaseId lease = MakeLease(7);
    const PeerLeaseId other = MakeLease(8);
    std::vector<CacheBlockRef> caller_refs = Acquire(4);
    ASSERT_EQ(caller_refs.size(), 4u);

    leases.TrackAttempt("req-freeze", lease, caller_refs);
    for (const CacheBlockRef& ref : caller_refs) {
        EXPECT_EQ(ref.use_count(), 2u);
    }
    // Caller releases its own references (e.g. PeerHostLandings::Finish discards failed landing).
    caller_refs.clear();
    EXPECT_EQ(pool_.NumEmptyLcmBlocks(), kPoolBlocks - 4);

    EXPECT_EQ(leases.FinishAttempt("req-freeze", lease, Disposition::kFreeze), Result::kFrozen);
    EXPECT_EQ(leases.ActiveAttemptCount(), 0u);
    EXPECT_EQ(leases.HeldLeaseCount(), 1u);
    EXPECT_TRUE(leases.ContainsLease(lease));
    EXPECT_TRUE(leases.IsFrozen(lease));
    EXPECT_TRUE(leases.HasFrozenTargets());
    EXPECT_FALSE(leases.CanStartNewLanding());
    EXPECT_EQ(leases.FrozenTargetCount(), 1u);
    EXPECT_EQ(leases.FrozenBlockCount(), 4u);
    EXPECT_EQ(leases.FrozenLandings(), 1u);
    EXPECT_EQ(pool_.NumEmptyLcmBlocks(), kPoolBlocks - 4);

    // Duplicate finish (freeze or retire) is ignored and never double-counts frozen stats.
    EXPECT_EQ(leases.FinishAttempt("req-freeze", lease, Disposition::kFreeze), Result::kIgnored);
    EXPECT_EQ(leases.FinishAttempt("req-freeze", lease, Disposition::kRetire), Result::kIgnored);
    EXPECT_TRUE(leases.IsFrozen(lease));
    EXPECT_EQ(leases.FrozenTargetCount(), 1u);
    EXPECT_EQ(leases.FrozenBlockCount(), 4u);
    EXPECT_EQ(leases.FrozenLandings(), 1u);

    // Unrelated retirement leaves the frozen target intact.
    EXPECT_FALSE(leases.Retire(other));
    EXPECT_TRUE(leases.IsFrozen(lease));
    EXPECT_EQ(pool_.NumEmptyLcmBlocks(), kPoolBlocks - 4);

    // Matching retirement releases all held blocks and clears active frozen gauges
    // while preserving the cumulative frozen_landings counter.
    EXPECT_TRUE(leases.Retire(lease));
    EXPECT_EQ(leases.HeldLeaseCount(), 0u);
    EXPECT_FALSE(leases.ContainsLease(lease));
    EXPECT_FALSE(leases.IsFrozen(lease));
    EXPECT_FALSE(leases.HasFrozenTargets());
    EXPECT_TRUE(leases.CanStartNewLanding());
    EXPECT_EQ(pool_.NumEmptyLcmBlocks(), kPoolBlocks);

    const PeerTargetLeases::FrozenStats after_retire = leases.GetFrozenStats();
    EXPECT_EQ(after_retire.frozen_targets, 0u);
    EXPECT_EQ(after_retire.frozen_blocks, 0u);
    EXPECT_EQ(after_retire.frozen_landings, 1u);

    // Idempotent duplicate retire does not underflow frozen counters.
    EXPECT_FALSE(leases.Retire(lease));
    EXPECT_EQ(leases.FrozenTargetCount(), 0u);
    EXPECT_EQ(leases.FrozenBlockCount(), 0u);
    EXPECT_EQ(leases.FrozenLandings(), 1u);
}

TEST_F(PeerTargetLeasesTest, MismatchedRequestIdOrLeaseIsIgnoredWithoutSideEffects) {
    PeerTargetLeases leases;
    const PeerLeaseId lease_a = MakeLease(10, "reader-a");
    const PeerLeaseId lease_b = MakeLease(10, "reader-b");
    leases.TrackAttempt("req-a", lease_a, Acquire(2));
    leases.TrackAttempt("req-b", lease_b, Acquire(3));

    // Wrong lease for request_id (same numeric id, different reader).
    EXPECT_EQ(leases.FinishAttempt("req-a", lease_b, Disposition::kRetire), Result::kIgnored);
    EXPECT_EQ(leases.FinishAttempt("req-a", lease_b, Disposition::kFreeze), Result::kIgnored);
    // Unknown request_id with a live lease.
    EXPECT_EQ(leases.FinishAttempt("req-unknown", lease_a, Disposition::kFreeze), Result::kIgnored);

    EXPECT_EQ(leases.ActiveAttemptCount(), 2u);
    EXPECT_EQ(leases.HeldLeaseCount(), 2u);
    EXPECT_FALSE(leases.HasFrozenTargets());
    EXPECT_EQ(leases.FrozenLandings(), 0u);
    EXPECT_EQ(pool_.NumEmptyLcmBlocks(), kPoolBlocks - 5);

    // Original attempts still complete normally.
    EXPECT_EQ(leases.FinishAttempt("req-a", lease_a, Disposition::kRetire), Result::kRetired);
    EXPECT_EQ(leases.FinishAttempt("req-b", lease_b, Disposition::kFreeze), Result::kFrozen);
    EXPECT_EQ(leases.FrozenTargetCount(), 1u);
    EXPECT_EQ(leases.FrozenBlockCount(), 3u);
    EXPECT_EQ(leases.FrozenLandings(), 1u);
    EXPECT_EQ(pool_.NumEmptyLcmBlocks(), kPoolBlocks - 3);

    EXPECT_TRUE(leases.Retire(lease_b));
    EXPECT_EQ(pool_.NumEmptyLcmBlocks(), kPoolBlocks);
}

TEST_F(PeerTargetLeasesTest, EarlyRetireCleansDanglingAttemptAndBlocksLateFreeze) {
    PeerTargetLeases leases;
    const PeerLeaseId lease = MakeLease(21);
    leases.TrackAttempt("req-abort", lease, Acquire(3));
    EXPECT_EQ(pool_.NumEmptyLcmBlocks(), kPoolBlocks - 3);

    // Retiring before FinishAttempt drops the blocks and removes the request mapping.
    EXPECT_TRUE(leases.Retire(lease));
    EXPECT_EQ(leases.ActiveAttemptCount(), 0u);
    EXPECT_EQ(leases.HeldLeaseCount(), 0u);
    EXPECT_FALSE(leases.ContainsLease(lease));
    EXPECT_EQ(pool_.NumEmptyLcmBlocks(), kPoolBlocks);

    // A late completion cannot freeze a retired lease or bump frozen_landings.
    EXPECT_EQ(leases.FinishAttempt("req-abort", lease, Disposition::kFreeze), Result::kIgnored);
    EXPECT_EQ(leases.FinishAttempt("req-abort", lease, Disposition::kRetire), Result::kIgnored);
    EXPECT_FALSE(leases.HasFrozenTargets());
    EXPECT_EQ(leases.FrozenLandings(), 0u);

    // The same request id can start a fresh attempt cleanly under a new lease.
    const PeerLeaseId next_lease = MakeLease(22);
    leases.TrackAttempt("req-abort", next_lease, Acquire(1));
    EXPECT_EQ(leases.FinishAttempt("req-abort", next_lease, Disposition::kRetire), Result::kRetired);
    EXPECT_EQ(pool_.NumEmptyLcmBlocks(), kPoolBlocks);
}

TEST_F(PeerTargetLeasesTest, MultipleConcurrentLeasesMaintainExactFrozenStats) {
    PeerTargetLeases leases;
    const PeerLeaseId lease_1 = MakeLease(1);
    const PeerLeaseId lease_2 = MakeLease(2);
    const PeerLeaseId lease_3 = MakeLease(3);

    leases.TrackAttempt("r1", lease_1, Acquire(2));
    leases.TrackAttempt("r2", lease_2, Acquire(3));
    leases.TrackAttempt("r3", lease_3, Acquire(5));
    EXPECT_EQ(pool_.NumEmptyLcmBlocks(), kPoolBlocks - 10);

    EXPECT_EQ(leases.FinishAttempt("r1", lease_1, Disposition::kFreeze), Result::kFrozen);
    EXPECT_EQ(leases.ActiveAttemptCount(), 2u);
    EXPECT_EQ(leases.HeldLeaseCount(), 3u);
    EXPECT_EQ(leases.FrozenTargetCount(), 1u);
    EXPECT_EQ(leases.FrozenBlockCount(), 2u);
    EXPECT_EQ(leases.FrozenLandings(), 1u);
    EXPECT_FALSE(leases.CanStartNewLanding());

    // An already-in-flight attempt can still retire cleanly while another target is frozen.
    EXPECT_EQ(leases.FinishAttempt("r2", lease_2, Disposition::kRetire), Result::kRetired);
    EXPECT_EQ(leases.ActiveAttemptCount(), 1u);
    EXPECT_EQ(leases.HeldLeaseCount(), 2u);
    EXPECT_EQ(leases.FrozenTargetCount(), 1u);
    EXPECT_EQ(leases.FrozenBlockCount(), 2u);
    EXPECT_EQ(leases.FrozenLandings(), 1u);
    EXPECT_EQ(pool_.NumEmptyLcmBlocks(), kPoolBlocks - 7);

    EXPECT_EQ(leases.FinishAttempt("r3", lease_3, Disposition::kFreeze), Result::kFrozen);
    const PeerTargetLeases::FrozenStats both_frozen = leases.GetFrozenStats();
    EXPECT_EQ(both_frozen.frozen_targets, 2u);
    EXPECT_EQ(both_frozen.frozen_blocks, 7u);
    EXPECT_EQ(both_frozen.frozen_landings, 2u);

    // Retiring the first frozen target leaves the second gating new landings.
    EXPECT_TRUE(leases.Retire(lease_1));
    EXPECT_TRUE(leases.HasFrozenTargets());
    EXPECT_FALSE(leases.CanStartNewLanding());
    EXPECT_EQ(leases.FrozenTargetCount(), 1u);
    EXPECT_EQ(leases.FrozenBlockCount(), 5u);
    EXPECT_EQ(leases.FrozenLandings(), 2u);
    EXPECT_EQ(pool_.NumEmptyLcmBlocks(), kPoolBlocks - 5);

    // Retiring the last frozen target re-enables landings and returns every block.
    EXPECT_TRUE(leases.Retire(lease_3));
    EXPECT_FALSE(leases.HasFrozenTargets());
    EXPECT_TRUE(leases.CanStartNewLanding());
    EXPECT_EQ(leases.FrozenTargetCount(), 0u);
    EXPECT_EQ(leases.FrozenBlockCount(), 0u);
    EXPECT_EQ(leases.FrozenLandings(), 2u);
    EXPECT_EQ(pool_.NumEmptyLcmBlocks(), kPoolBlocks);

    // Same request id may run a later attempt after its earlier lease froze and retired.
    const PeerLeaseId lease_4 = MakeLease(4);
    leases.TrackAttempt("r1", lease_4, Acquire(1));
    EXPECT_EQ(leases.FinishAttempt("r1", lease_4, Disposition::kFreeze), Result::kFrozen);
    EXPECT_EQ(leases.FrozenLandings(), 3u);
    EXPECT_TRUE(leases.Retire(lease_4));
    EXPECT_EQ(pool_.NumEmptyLcmBlocks(), kPoolBlocks);
}

TEST_F(PeerTargetLeasesTest, DestructorReleasesActiveAndFrozenBlockRefs) {
    {
        PeerTargetLeases leases;
        leases.TrackAttempt("active", MakeLease(1), Acquire(2));
        leases.TrackAttempt("frozen", MakeLease(2), Acquire(3));
        EXPECT_EQ(leases.FinishAttempt("frozen", MakeLease(2), Disposition::kFreeze), Result::kFrozen);
        EXPECT_EQ(pool_.NumEmptyLcmBlocks(), kPoolBlocks - 5);
    }
    EXPECT_EQ(pool_.NumEmptyLcmBlocks(), kPoolBlocks);
}

TEST_F(PeerTargetLeasesTest, EnforcesPreconditionsWithoutCorruptingExistingState) {
    PeerTargetLeases leases;
    const PeerLeaseId lease_1 = MakeLease(1);
    const PeerLeaseId lease_2 = MakeLease(2);

    // Empty request_id, empty blocks, or null CacheBlockRef are rejected.
    EXPECT_THROW(leases.TrackAttempt("", lease_1, Acquire(1)), std::runtime_error);
    EXPECT_THROW(leases.TrackAttempt("r1", lease_1, {}), std::runtime_error);
    {
        std::vector<CacheBlockRef> with_null = Acquire(1);
        with_null.emplace_back();
        EXPECT_THROW(leases.TrackAttempt("r1", lease_1, std::move(with_null)), std::runtime_error);
    }
    EXPECT_EQ(leases.ActiveAttemptCount(), 0u);
    EXPECT_EQ(leases.HeldLeaseCount(), 0u);
    EXPECT_EQ(pool_.NumEmptyLcmBlocks(), kPoolBlocks);

    leases.TrackAttempt("r1", lease_1, Acquire(2));
    // Duplicate active request_id or duplicate active lease throws without altering existing state.
    EXPECT_THROW(leases.TrackAttempt("r1", lease_2, Acquire(1)), std::runtime_error);
    EXPECT_THROW(leases.TrackAttempt("r2", lease_1, Acquire(1)), std::runtime_error);
    EXPECT_EQ(leases.ActiveAttemptCount(), 1u);
    EXPECT_EQ(leases.HeldLeaseCount(), 1u);
    EXPECT_EQ(pool_.NumEmptyLcmBlocks(), kPoolBlocks - 2);

    // Duplicate frozen lease is also rejected without changing frozen state or stats.
    EXPECT_EQ(leases.FinishAttempt("r1", lease_1, Disposition::kFreeze), Result::kFrozen);
    EXPECT_THROW(leases.TrackAttempt("r2", lease_1, Acquire(1)), std::runtime_error);
    EXPECT_EQ(leases.ActiveAttemptCount(), 0u);
    EXPECT_EQ(leases.HeldLeaseCount(), 1u);
    EXPECT_EQ(leases.FrozenTargetCount(), 1u);
    EXPECT_EQ(leases.FrozenBlockCount(), 2u);
    EXPECT_EQ(leases.FrozenLandings(), 1u);
    EXPECT_EQ(pool_.NumEmptyLcmBlocks(), kPoolBlocks - 2);

    EXPECT_TRUE(leases.Retire(lease_1));
    EXPECT_EQ(pool_.NumEmptyLcmBlocks(), kPoolBlocks);
}

}  // namespace
}  // namespace tokenspeed::test
