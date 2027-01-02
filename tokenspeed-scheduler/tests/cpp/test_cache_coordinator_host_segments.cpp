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

#include "parameterized_test.h"
#include <array>
#include "cache_coordinator_test_fixture.h"

#include <algorithm>
#include <limits>
#include <memory_resource>
#include <queue>
#include <random>
#include <set>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

#include "cache/coordinator/clean_host_copies.h"
#include "cache/coordinator/flat_hash_map.h"
#include "cache/coordinator/shadow_occupancy.h"
#include "cache/core/block_placement_demand.h"

namespace tokenspeed::test {
namespace {

// ---------------------------------------------------------------------------
// Host placement planned per segment (AcquireHostSegments): one joint fit
// over every segment, a segment placed whole or not at all, and victims taken
// whole -- a Host checkpoint boundary with the Host pages only it depends on,
// or a page no Host checkpoint boundary depends on -- dead entries first, then
// duplicates and checkpoint boundaries a Device checkpoint boundary supersedes,
// then Host-only cache. The K3 shape of BoundaryTreeCoordinatorFixture; Host
// content is published on the Device first and then copied to the Host, so it
// hangs under the tree nodes the publication linked. Each test holds the Host
// pool's free capacity, so a demand must be funded by victims.
// ---------------------------------------------------------------------------
class HostSegmentPlanTest : public BoundaryTreeCoordinatorFixture {
protected:
    using HostSegmentRows = HostCache::HostSegmentRows;

    HostSegmentPlanTest() : HostSegmentPlanTest(/*full_shard_count=*/1) {}
    explicit HostSegmentPlanTest(std::int32_t full_shard_count)
        : BoundaryTreeCoordinatorFixture(/*write_back_evictions=*/true, full_shard_count, /*num_snapshot_pages=*/0) {}

    // The session over `tokens` as a write-back leaves it: published on the
    // Device (PublishFinal), every entry it published copied to the Host,
    // shallowest boundary first -- one the Host holds already stays as it is
    // -- and then evicted from the Device. Returns the tail.
    std::optional<TailPublication> WriteBack(const std::vector<std::int32_t>& tokens) {
        std::vector<BlockTable> tables(4);
        const std::optional<TailPublication> tail = PublishFinal(tables, tokens);
        coordinator_.Free(tables);
        std::vector<std::pair<std::string, std::int32_t>> boundaries;
        for (const std::string& hash : hashes_) {
            boundaries.emplace_back(hash, 0);
        }
        if (tail) {
            boundaries.emplace_back(tail->hash.ToString(), tail->tail_tokens);
        }
        for (const auto& [hash, tail_tokens] : boundaries) {
            coordinator_.Store().ForEachBoundaryKey(Key(hash, 0), tail_tokens, [&](std::size_t, const CacheKey& key) {
                if (coordinator_.GroupPrefixIndex(key.group_id).Contains(pool_, key) &&
                    !coordinator_.Host().ContainsHostCachedBlock(key)) {
                    StoreOnHost(key);
                }
            });
        }
        for (const auto& [hash, tail_tokens] : boundaries) {
            coordinator_.Store().ForEachBoundaryKey(Key(hash, 0), tail_tokens, [&](std::size_t, const CacheKey& key) {
                // An earlier eviction's cascade may have taken it.
                if (coordinator_.GroupPrefixIndex(key.group_id).Contains(pool_, key)) {
                    EvictOnDevice(key);
                }
            });
        }
        return tail;
    }

    // A session of four pages starting at token `start`, published on the
    // Device with its checkpoints at the last page; the checkpoints of
    // `state_groups` are copied to the Host and, unless the Device keeps its
    // own, evicted from the Device, the KV staying (a Host checkpoint on the
    // Device's last page). Returns the last page's hash.
    std::string CheckpointOnHost(std::int32_t start, const std::vector<std::uint32_t>& state_groups,
                                 bool device_keeps_checkpoint) {
        std::vector<BlockTable> tables(4);
        PublishFinal(tables, MakeTokens(4 * kP, start));
        coordinator_.Free(tables);
        for (const std::uint32_t group : state_groups) {
            StoreOnHost(Key(hashes_.back(), group));
        }
        if (!device_keeps_checkpoint) {
            // The other State groups' go along; the page stays.
            EvictOnDevice(Key(hashes_.back(), 1));
        }
        return hashes_.back();
    }

    const std::vector<std::uint32_t> state_group_ids_{1, 2, 3};
    const std::vector<std::int32_t> zero_buckets_{0, 0, 0};
};

class HostTailCheckpointEvictionTest : public HostSegmentPlanTest, public scheduler_test::Parameter<bool> {};

const auto kHostTailCheckpointEvictionTestCases =
    scheduler_test::NumberedCases<HostTailCheckpointEvictionTest::ParamType>(std::array{false, true});

PARAMETERIZED_TEST_CASE(HostTailCheckpointEvictionTest, ChoosesTheOldestEligibleCheckpointInItsClass,
                        "TailFirstOffAndOn") {
    auto policy = PrefixCacheEvictionConfig::Lru();
    policy.evict_host_tail_checkpoints_first = GetParam();
    coordinator_.ConfigureEviction(policy);

    WriteBack(MakeTokens(4 * kP));
    const std::string aligned = hashes_.back();
    const std::string pinned = WriteBack(MakeTokens(4 * kP + 2, 100))->hash.ToString();
    const CacheBlockRef state_pin = coordinator_.Store().AcquireHostCachedBlock(Key(pinned, 2));
    const std::string older_tail = WriteBack(MakeTokens(4 * kP + 2, 200))->hash.ToString();
    const std::string newer_tail = WriteBack(MakeTokens(4 * kP + 2, 300))->hash.ToString();
    const std::string duplicate = CheckpointOnHost(400, state_group_ids_, /*device_keeps_checkpoint=*/true);
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);

    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = state_group_ids_.size()}};
    const auto first = coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);
    REQUIRE(first.stats.allocated == state_group_ids_.size());
    for (const auto group : state_group_ids_) {
        CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(duplicate, group)));
        CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(older_tail, group)));
        CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(aligned, group)));
    }
    const auto batch = coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);
    REQUIRE(batch.stats.allocated == state_group_ids_.size());
    for (const auto group : state_group_ids_) {
        CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(aligned, group)) == GetParam());
        CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(older_tail, group)) == !GetParam());
        CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(pinned, group)));
        CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(newer_tail, group)));
    }
}

class HostKvDuplicateReclaimTest : public HostSegmentPlanTest {
protected:
    void PublishKvCopiesAndHostOnlyCheckpoints() {
        const auto before = coordinator_.Host().NumHostCachedBlocks();
        CheckpointOnHost(1, {1, 2, 3}, /*device_keeps_checkpoint=*/false);
        for (const std::string& hash : hashes_) {
            StoreOnHost(Key(hash, 0));
        }
        REQUIRE(coordinator_.Host().NumHostCachedBlocks() == before + 7);
    }

    HostCache::HostAllocationBatch Allocate(std::span<const std::uint32_t> groups) {
        const std::vector<std::int32_t> buckets(groups.size(), 0);
        const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = groups.size()}};
        return coordinator_.Host().AcquireHostSegments(groups, buckets, segments);
    }

    void ExpectHostCheckpoints() {
        for (const std::uint32_t group : state_group_ids_) {
            {
                INFO(group);
                CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_.back(), group)));
            }
            {
                INFO(group);
                CHECK_FALSE(coordinator_.GroupPrefixIndex(group).Contains(pool_, Key(hashes_.back(), group)));
            }
        }
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<HostKvDuplicateReclaimTest>,
                 "HostKvDuplicateReclaimTest.ReclaimsKvWithoutTheOnlyHostCheckpointsAndStillLoadsThem") {
    PublishKvCopiesAndHostOnlyCheckpoints();
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const auto batch = Allocate(std::array<std::uint32_t, 1>{0});
    REQUIRE(batch.stats.allocated == 1u);
    CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_.front(), 0)));
    CHECK(coordinator_.Evictor().HostEvictions().duplicate_kv.blocks == 1u);
    CHECK(coordinator_.Evictor().HostEvictions().duplicate_kv.device_resident == 1u);
    CHECK(coordinator_.Evictor().HostEvictions().lru.blocks == 0u);
    ExpectHostCheckpoints();

    auto probe =
        coordinator_.Prober().ProbePromptPrefix({.prefix_hashes = hashes_, .tokens = MakeTokens(16), .max_tokens = 16});
    CHECK(probe.device.full_page_tokens == 16);
    CHECK(probe.host.num_common_tokens == 16);
    std::vector<BlockTable> tables(4);
    const auto admission = AdmitForTest(coordinator_, tables, std::move(probe), GroupDemand{.extent = DenseGrowth{4}});
    REQUIRE(admission);
    REQUIRE(admission->load_pairs.size() == 3u);
    for (const auto& pair : admission->load_pairs) {
        {
            INFO("the Device KV is reused; only Host checkpoints load");
            CHECK(pair.group_id > 0u);
        }
    }
    coordinator_.Free(tables);
}

TEST_CASE_METHOD(scheduler_test::Prepared<HostKvDuplicateReclaimTest>,
                 "HostKvDuplicateReclaimTest.PinnedCheckpointDoesNotPreventReclaimingItsKvCopy") {
    PublishKvCopiesAndHostOnlyCheckpoints();
    const CacheBlockRef checkpoint = coordinator_.Store().AcquireHostCachedBlock(Key(hashes_.back(), 1));
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const auto batch = Allocate(std::array<std::uint32_t, 1>{0});
    REQUIRE(batch.stats.allocated == 1u);
    CHECK(coordinator_.Evictor().HostEvictions().duplicate_kv.blocks == 1u);
    ExpectHostCheckpoints();
}

TEST_CASE_METHOD(scheduler_test::Prepared<HostKvDuplicateReclaimTest>,
                 "HostKvDuplicateReclaimTest.PinnedKvCopyIsSkipped") {
    PublishKvCopiesAndHostOnlyCheckpoints();
    const CacheBlockRef pinned = coordinator_.Store().AcquireHostCachedBlock(Key(hashes_.front(), 0));
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const auto batch = Allocate(std::array<std::uint32_t, 1>{0});
    REQUIRE(batch.stats.allocated == 1u);
    CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_.front(), 0)));
    CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_[1], 0)));
    CHECK(coordinator_.Evictor().HostEvictions().duplicate_kv.blocks == 1u);
    ExpectHostCheckpoints();
}

TEST_CASE_METHOD(scheduler_test::Prepared<HostKvDuplicateReclaimTest>,
                 "HostKvDuplicateReclaimTest.AWholeKvParentCanFundAnotherGroupWithoutDroppingState") {
    PublishKvCopiesAndHostOnlyCheckpoints();
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const auto batch = Allocate(std::array<std::uint32_t, 1>{1});
    REQUIRE(batch.stats.allocated == 1u);
    CHECK(coordinator_.Evictor().HostEvictions().duplicate_kv.blocks == 4u);
    CHECK(coordinator_.Evictor().HostEvictions().lru.blocks == 0u);
    for (const std::string& hash : hashes_) {
        CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(hash, 0)));
    }
    ExpectHostCheckpoints();
    const auto probe =
        coordinator_.Prober().ProbePromptPrefix({.prefix_hashes = hashes_, .tokens = MakeTokens(16), .max_tokens = 16});
    CHECK(probe.host.num_common_tokens == 16);
}

TEST_CASE_METHOD(scheduler_test::Prepared<HostKvDuplicateReclaimTest>,
                 "HostKvDuplicateReclaimTest.UnneededCopiesAreRestoredWhenTheSegmentCannotFit") {
    PublishKvCopiesAndHostOnlyCheckpoints();
    const CacheBlockRef checkpoint = coordinator_.Store().AcquireHostCachedBlock(Key(hashes_.back(), 1));
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const auto batch = Allocate(state_group_ids_);
    {
        INFO("one KV parent cannot fund three State parents");
        CHECK(batch.stats.allocated == 0u);
    }
    CHECK(coordinator_.Evictor().HostEvictions().duplicate_kv.blocks == 0u);
    CHECK(coordinator_.Host().NumHostCachedBlocks() == 7);
    ExpectHostCheckpoints();
}

TEST_CASE_METHOD(scheduler_test::Prepared<HostKvDuplicateReclaimTest>,
                 "HostKvDuplicateReclaimTest.FreeCapacityKeepsAllDuplicates") {
    PublishKvCopiesAndHostOnlyCheckpoints();
    const auto batch = Allocate(std::array<std::uint32_t, 1>{0});
    REQUIRE(batch.stats.allocated == 1u);
    CHECK(coordinator_.Evictor().HostEvictions().duplicate_kv.blocks == 0u);
    CHECK(coordinator_.Host().NumHostCachedBlocks() == 7);
}

TEST_CASE_METHOD(scheduler_test::Prepared<HostKvDuplicateReclaimTest>,
                 "HostKvDuplicateReclaimTest.EachPlanRechecksAnAncestorStoreThatStartsAndSettles") {
    std::vector<BlockTable> tables(4);
    PublishFinal(tables, MakeTokens(kP, 1));
    const std::string ancestor = hashes_.front();
    coordinator_.Free(tables);
    PublishKvCopiesAndHostOnlyCheckpoints();
    const CacheKey first_kv = Key(hashes_.front(), 0);
    const CacheBlockRef checkpoint = coordinator_.Store().AcquireHostCachedBlock(Key(hashes_.back(), 1));
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);

    // Populate a scan's answers before an ancestor begins its write-back.
    auto first = Allocate(std::array<std::uint32_t, 1>{0});
    REQUIRE(first.stats.allocated == 1u);
    coordinator_.Host().CacheHostBlock(first.blocks[0], first_kv, std::nullopt);
    first.blocks.clear();

    CacheEvictor::EvictedSegment pending;
    REQUIRE(CacheCoordinatorTestAccess::RecordDeviceEviction(coordinator_, Key(ancestor, 1), pending));
    REQUIRE_FALSE(pending.members.empty());
    const auto protected_plan = Allocate(std::array<std::uint32_t, 1>{0});
    CHECK(protected_plan.stats.allocated == 0u);
    CHECK(coordinator_.Host().ContainsHostCachedBlock(first_kv));

    coordinator_.Host().SettleEvictedSegment(std::move(pending), /*placed_on_host=*/false);
    const auto settled = Allocate(std::array<std::uint32_t, 1>{0});
    CHECK(settled.stats.allocated == 1u);
    CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(first_kv));
    ExpectHostCheckpoints();
}

TEST_CASE_METHOD(scheduler_test::Prepared<HostKvDuplicateReclaimTest>,
                 "HostKvDuplicateReclaimTest.UnheldDeviceKvCopiesLeaveBeforeOlderHostState") {
    const std::string old = CheckpointOnHost(100, {1, 2, 3}, /*device_keeps_checkpoint=*/false);
    PublishKvCopiesAndHostOnlyCheckpoints();
    const std::vector<std::string> newer = hashes_;
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const auto batch = Allocate(std::array<std::uint32_t, 1>{1});
    REQUIRE(batch.stats.allocated == 1u);
    for (const std::uint32_t group : state_group_ids_) {
        CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(old, group)));
        CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(newer.back(), group)));
    }
    for (const std::string& hash : newer) {
        CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(hash, 0)));
    }
    CHECK(coordinator_.Evictor().HostEvictions().duplicate_kv.blocks == 4u);
    CHECK(coordinator_.Evictor().HostEvictions().lru.blocks == 0u);
}

TEST_CASE_METHOD(scheduler_test::Prepared<HostKvDuplicateReclaimTest>,
                 "HostKvDuplicateReclaimTest.HeldDeviceKvCopiesLeaveBeforeOlderHostState") {
    const std::string old = CheckpointOnHost(100, {1, 2, 3}, /*device_keeps_checkpoint=*/false);
    PublishKvCopiesAndHostOnlyCheckpoints();
    std::vector<CacheBlockRef> request_history;
    for (const std::string& hash : hashes_) {
        request_history.push_back(coordinator_.GroupPrefixIndex(0).Find(pool_, Key(hash, 0)));
    }
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const auto batch = Allocate(std::array<std::uint32_t, 1>{1});
    REQUIRE(batch.stats.allocated == 1u);
    for (const std::uint32_t group : state_group_ids_) {
        CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(old, group)));
    }
    ExpectHostCheckpoints();
    CHECK(coordinator_.Evictor().HostEvictions().duplicate_kv.blocks == 4u);
    CHECK(coordinator_.Evictor().HostEvictions().lru.blocks == 0u);
}

TEST_CASE_METHOD(scheduler_test::Prepared<HostKvDuplicateReclaimTest>,
                 "HostKvDuplicateReclaimTest.AnOlderUnheldDeviceKvCopyLeavesBeforeNewerHostState") {
    PublishKvCopiesAndHostOnlyCheckpoints();
    const std::vector<std::string> older = hashes_;
    const std::string newer = CheckpointOnHost(100, {1, 2, 3}, /*device_keeps_checkpoint=*/false);
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const auto batch = Allocate(std::array<std::uint32_t, 1>{1});
    REQUIRE(batch.stats.allocated == 1u);
    for (const std::uint32_t group : state_group_ids_) {
        CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(older.back(), group)));
        CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(newer, group)));
    }
    CHECK(coordinator_.Evictor().HostEvictions().duplicate_kv.blocks == 4u);
    CHECK(coordinator_.Evictor().HostEvictions().lru.blocks == 0u);
}

TEST_CASE_METHOD(scheduler_test::Prepared<HostKvDuplicateReclaimTest>,
                 "HostKvDuplicateReclaimTest.ADeviceHeldCopyKeepsPriorityAmongUnheldCopiesAndOlderState") {
    const std::string older = CheckpointOnHost(100, {1, 2, 3}, /*device_keeps_checkpoint=*/false);
    PublishKvCopiesAndHostOnlyCheckpoints();
    const CacheKey held_key = Key(hashes_[2], 0);
    const CacheBlockRef request_history = coordinator_.GroupPrefixIndex(0).Find(pool_, held_key);
    REQUIRE(request_history);
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);

    const auto batch = Allocate(std::array<std::uint32_t, 1>{0});
    REQUIRE(batch.stats.allocated == 1u);
    for (const std::string& hash : hashes_) {
        CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(hash, 0)) == (hash != held_key.content_hash.ToString()));
    }
    for (const std::uint32_t group : state_group_ids_) {
        CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(older, group)));
    }
    CHECK(coordinator_.Evictor().HostEvictions().duplicate_kv.blocks == 1u);
    CHECK(coordinator_.Evictor().HostEvictions().lru.blocks == 0u);
    ExpectHostCheckpoints();
}

TEST_CASE_METHOD(scheduler_test::Prepared<HostKvDuplicateReclaimTest>,
                 "HostKvDuplicateReclaimTest.HeldAndDeferredDuplicatesShareAPlanAndRespectHostPins") {
    PublishKvCopiesAndHostOnlyCheckpoints();
    auto host_pin = coordinator_.Store().AcquireHostCachedBlock(Key(hashes_[0], 0));
    const auto device_pin = coordinator_.GroupPrefixIndex(0).Find(pool_, Key(hashes_[2], 0));
    REQUIRE(host_pin);
    REQUIRE(device_pin);
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);

    const auto batch = Allocate(std::array<std::uint32_t, 2>{0, 0});
    REQUIRE(batch.stats.allocated == 2u);
    CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_[0], 0)));
    CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_[1], 0)));
    CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_[2], 0)));
    CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_[3], 0)));
    CHECK(coordinator_.Evictor().HostEvictions().duplicate_kv.blocks == 2u);

    host_pin.reset();
    const auto next = Allocate(std::array<std::uint32_t, 1>{0});
    REQUIRE(next.stats.allocated == 1u);
    CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_[0], 0)));
    CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_[3], 0)));
    ExpectHostCheckpoints();
}

TEST_CASE_METHOD(scheduler_test::Prepared<HostKvDuplicateReclaimTest>,
                 "HostKvDuplicateReclaimTest.OldStateCapacityCanBeReusedByKvInTheSharedPool") {
    const std::string old = CheckpointOnHost(100, {1, 2, 3}, /*device_keeps_checkpoint=*/false);
    PublishKvCopiesAndHostOnlyCheckpoints();
    const std::vector<std::string> newer = hashes_;
    std::vector<CacheBlockRef> pinned_copies;
    for (const std::string& hash : newer) {
        pinned_copies.push_back(coordinator_.Store().AcquireHostCachedBlock(Key(hash, 0)));
    }
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const auto batch = Allocate(std::array<std::uint32_t, 1>{0});
    REQUIRE(batch.stats.allocated == 1u);
    for (const std::uint32_t group : state_group_ids_) {
        CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(old, group)));
    }
    for (const std::string& hash : newer) {
        CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(hash, 0)));
    }
    CHECK(coordinator_.Prober().ProbePrefix(newer).host.num_common_tokens == 4 * kP);
    CHECK(coordinator_.Evictor().HostEvictions().duplicate_kv.blocks == 0u);
}

TEST_CASE_METHOD(scheduler_test::Prepared<HostKvDuplicateReclaimTest>,
                 "HostKvDuplicateReclaimTest.ADeviceKvSuffixBeyondAGapDoesNotReplaceHostKv") {
    PublishKvCopiesAndHostOnlyCheckpoints();
    EvictOnDevice(Key(hashes_.front(), 0));
    const CacheBlockRef checkpoint = coordinator_.Store().AcquireHostCachedBlock(Key(hashes_.back(), 1));
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const auto batch = Allocate(std::array<std::uint32_t, 1>{0});
    CHECK(batch.stats.allocated == 0u);
    CHECK(coordinator_.Evictor().HostEvictions().duplicate_kv.blocks == 0u);
    CHECK(coordinator_.Host().NumHostCachedBlocks() == 7);
    const auto probe =
        coordinator_.Prober().ProbePromptPrefix({.prefix_hashes = hashes_, .tokens = MakeTokens(16), .max_tokens = 16});
    {
        INFO("Host KV above the Device gap stays contiguous");
        CHECK(probe.host.num_common_tokens == 16);
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<HostKvDuplicateReclaimTest>,
                 "HostKvDuplicateReclaimTest.RepublishingTheDeviceGapMakesItsHostCopiesReclaimable") {
    PublishKvCopiesAndHostOnlyCheckpoints();
    EvictOnDevice(Key(hashes_.front(), 0));
    std::vector<BlockTable> tables(4);
    PublishFinal(tables, MakeTokens(4 * kP, 1));
    coordinator_.Free(tables);
    EvictOnDevice(Key(hashes_.back(), 1));
    const CacheBlockRef checkpoint = coordinator_.Store().AcquireHostCachedBlock(Key(hashes_.back(), 1));
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const auto batch = Allocate(std::array<std::uint32_t, 1>{0});
    REQUIRE(batch.stats.allocated == 1u);
    CHECK(coordinator_.Evictor().HostEvictions().duplicate_kv.blocks == 1u);
    CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_.front(), 0)));
    ExpectHostCheckpoints();
}

TEST_CASE_METHOD(scheduler_test::Prepared<HostKvDuplicateReclaimTest>,
                 "HostKvDuplicateReclaimTest.ARepublishedHostCopyCanBeReclaimedAgain") {
    PublishKvCopiesAndHostOnlyCheckpoints();
    const CacheKey key = Key(hashes_.front(), 0);
    REQUIRE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coordinator_, key));
    StoreOnHost(key);
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const auto batch = Allocate(std::array<std::uint32_t, 1>{0});
    REQUIRE(batch.stats.allocated == 1u);
    CHECK(coordinator_.Evictor().HostEvictions().duplicate_kv.blocks == 1u);
    CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(key));
    ExpectHostCheckpoints();
}

TEST_CASE_METHOD(scheduler_test::Prepared<HostKvDuplicateReclaimTest>,
                 "HostKvDuplicateReclaimTest.CacheClearAndRepublicationKeepReclaimWorking") {
    PublishKvCopiesAndHostOnlyCheckpoints();
    REQUIRE(coordinator_.ClearCache());
    CHECK(coordinator_.Host().NumHostCachedBlocks() == 0);
    PublishKvCopiesAndHostOnlyCheckpoints();
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const auto batch = Allocate(std::array<std::uint32_t, 1>{0});
    REQUIRE(batch.stats.allocated == 1u);
    CHECK(coordinator_.Evictor().HostEvictions().duplicate_kv.blocks == 1u);
    ExpectHostCheckpoints();
}

TEST_CASE_METHOD(scheduler_test::Prepared<HostSlidingSuffixTest>,
                 "HostSlidingSuffixTest.IndependentKvReclaimKeepsThePagesNeededByTheHostWindow") {
    const CacheBlockRef checkpoint = coordinator_.Store().AcquireHostCachedBlock(Key(hashes_.back(), 1));
    HoldHostCapacity();
    const auto before = coordinator_.Prober().ProbePromptPrefix(Prompt());
    REQUIRE(before.host.num_common_tokens == 16);
    REQUIRE(before.device.full_page_tokens == 12);
    const std::array<std::uint32_t, 1> groups{0};
    const std::array<std::int32_t, 1> buckets{0};
    const std::array segments{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 1}};
    const auto batch = coordinator_.Host().AcquireHostSegments(groups, buckets, segments);
    REQUIRE(batch.stats.allocated == 1u);
    CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_.front(), 0)));
    {
        INFO("the Host-only window requires Full KV below the Device prefix");
        CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_.back(), 0)));
    }
    CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_.back(), 1)));
    CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_.back(), 2)));
    const auto after = coordinator_.Prober().ProbePromptPrefix(Prompt());
    CHECK(after.host.num_common_tokens == before.host.num_common_tokens);
    CHECK(after.device.full_page_tokens == before.device.full_page_tokens);
    CHECK(coordinator_.Evictor().HostEvictions().duplicate_kv.blocks == 1u);
}

TEST_CASE_METHOD(scheduler_test::Prepared<HostSlidingSuffixTest>,
                 "HostSlidingSuffixTest.DeviceWindowAllowsReclaimBesideTheOnlyHostCheckpoint") {
    {
        CacheBlockRef window = device_.AcquireBlock(2);
        coordinator_.CacheDeviceBlock(window, Key(hashes_.back(), 2), 3, CacheBoundaryKind::kEndpoint,
                                      CacheCoordinatorTestAccess::NextAccessEpoch(coordinator_));
    }
    HoldHostCapacity();
    held_.push_back(coordinator_.Store().AcquireHostCachedBlock(Key(hashes_.back(), 1)));
    held_.push_back(coordinator_.Store().AcquireHostCachedBlock(Key(hashes_.back(), 2)));
    for (std::size_t page = 0; page < 3; ++page) {
        held_.push_back(coordinator_.Store().AcquireHostCachedBlock(Key(hashes_[page], 0)));
    }
    const std::array<std::uint32_t, 1> groups{0};
    const std::array<std::int32_t, 1> buckets{0};
    const std::array segments{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 1}};
    const auto batch = coordinator_.Host().AcquireHostSegments(groups, buckets, segments);
    REQUIRE(batch.stats.allocated == 1u);
    CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_.back(), 0)));
    CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_.back(), 1)));
    CHECK(coordinator_.Evictor().HostEvictions().duplicate_kv.blocks == 1u);

    auto probe = coordinator_.Prober().ProbePromptPrefix(Prompt());
    REQUIRE(probe.host.num_common_tokens == 16);
    REQUIRE(probe.device.full_page_tokens == 16);
    std::vector<BlockTable> tables(3);
    const auto admission = AdmitForTest(coordinator_, tables, std::move(probe), GroupDemand{.extent = DenseGrowth{4}});
    REQUIRE(admission);
    REQUIRE(admission->load_pairs.size() == 1u);
    CHECK(admission->load_pairs.front().group_id == 1u);
    coordinator_.Free(tables);
}

TEST_CASE_METHOD(scheduler_test::Prepared<HostSlidingSuffixTest>,
                 "HostSlidingSuffixTest.EveryPlanRechecksDeviceWindowResidency") {
    HoldHostCapacity();
    held_.push_back(coordinator_.Store().AcquireHostCachedBlock(Key(hashes_.back(), 1)));
    held_.push_back(coordinator_.Store().AcquireHostCachedBlock(Key(hashes_.back(), 2)));
    for (std::size_t page = 0; page < 3; ++page) {
        held_.push_back(coordinator_.Store().AcquireHostCachedBlock(Key(hashes_[page], 0)));
    }
    const std::array<std::uint32_t, 1> groups{0};
    const std::array<std::int32_t, 1> buckets{0};
    const std::array segments{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 1}};
    CHECK(coordinator_.Host().AcquireHostSegments(groups, buckets, segments).stats.allocated == 0u);
    {
        CacheBlockRef window = device_.AcquireBlock(2);
        coordinator_.CacheDeviceBlock(window, Key(hashes_.back(), 2), 3, CacheBoundaryKind::kEndpoint,
                                      CacheCoordinatorTestAccess::NextAccessEpoch(coordinator_));
    }
    {
        auto batch = coordinator_.Host().AcquireHostSegments(groups, buckets, segments);
        REQUIRE(batch.stats.allocated == 1u);
        coordinator_.Host().CacheHostBlock(batch.blocks.front(), Key(hashes_.back(), 0), std::nullopt);
    }
    const auto window = CacheCoordinatorTestAccess::DeviceLocationOf(coordinator_, 2, Key(hashes_.back(), 2));
    REQUIRE(window);
    REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(coordinator_, 2, *window));
    CHECK(coordinator_.Host().AcquireHostSegments(groups, buckets, segments).stats.allocated == 0u);
    CHECK(coordinator_.Prober().ProbePromptPrefix(Prompt()).host.num_common_tokens == 16);
}

TEST_CASE("HostKvDuplicateOrderTest.MergesGroupsByOwnershipThenDeviceEpochThenBoundary") {
    for (const bool refresh_newer : {false, true}) {
        for (const bool pin_older : {false, true}) {
            INFO("refresh=" << refresh_newer << " pin=" << pin_older);
            BlockPool device(16, {1, 1, 1});
            BlockPool host(8, {1, 1, 1});
            auto coordinator = MakeCoordinator(
                std::vector<CacheGroupSpec>{
                    {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
                    {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
                    {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0}},
                4, device, false, &host, /*disk_pool=*/nullptr, nullptr, false, true,
                /*checkpoint_retention_requests=*/0);
            const auto hashes = ContentHashes({{1, 2, 3, 4}, {5, 6, 7, 8}});
            std::vector<BlockTable> tables(3);
            REQUIRE(AdmitForTest(coordinator, tables, 8));
            CacheCompletedBlocksForTest(coordinator, tables, hashes,
                                        CacheCoordinatorTestAccess::NextAccessEpoch(coordinator), 0, 8,
                                        CacheBoundaryKind::kEndpoint, false, true);
            coordinator.Free(tables);
            std::vector<CacheKey> copied;
            for (const auto& hash : hashes) {
                coordinator.Store().ForEachBoundaryKey(Key(hash, 0), 0, [&](std::size_t group, const CacheKey& key) {
                    if (coordinator.GroupPrefixIndex(group).Contains(device, key)) {
                        CacheBlockRef block = host.AcquireBlock(key.group_id);
                        coordinator.Host().CacheHostBlock(block, key, std::nullopt);
                        copied.push_back(key);
                    }
                });
            }
            const CacheKey state = Key(hashes.back(), 2);
            const auto location = CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, 2, state);
            REQUIRE(location);
            REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, 2, *location));
            const CacheBlockRef state_pin = coordinator.Store().AcquireHostCachedBlock(state);
            std::vector<CacheBlockRef> capacity = host.AcquireBlocks(0, host.NumEmptyLcmBlocks());
            REQUIRE(host.NumEmptyLcmBlocks() == 0);
            REQUIRE(host.NumFreeSlots(0) == 0);
            const CacheKey older = Key(hashes.front(), 0);
            const CacheKey newer = Key(hashes.back(), 1);
            if (refresh_newer) {
                CacheBlockRef block = coordinator.GroupPrefixIndex(1).Find(device, newer);
                coordinator.CacheDeviceBlock(block, newer, 1, CacheBoundaryKind::kEndpoint,
                                             CacheCoordinatorTestAccess::NextAccessEpoch(coordinator));
            }
            const CacheBlockRef device_pin =
                pin_older ? coordinator.GroupPrefixIndex(0).Find(device, older) : CacheBlockRef{};
            const std::array<std::uint32_t, 1> groups{0};
            const std::array<std::int32_t, 1> buckets{0};
            const std::array segments{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 1}};
            const auto batch = coordinator.Host().AcquireHostSegments(groups, buckets, segments);
            REQUIRE(batch.stats.allocated == 1u);
            const CacheKey victim = refresh_newer && !pin_older ? newer : older;
            for (const auto& key : copied) {
                CHECK(coordinator.Host().ContainsHostCachedBlock(key) == (key != victim));
            }
            CHECK(coordinator.Evictor().HostEvictions().duplicate_kv.blocks == 1u);
            CHECK(coordinator.Evictor().HostEvictions().lru.blocks == 0u);
            CHECK(coordinator.Prober().ProbePrefix(hashes).host.num_common_tokens == 8);
        }
    }
}

TEST_CASE("HostWindowDuplicateOracleTest.ReclaimOnlyWhenRemovingTheCopyPreservesThePrefixMatch") {
    constexpr std::int32_t P = 8;
    for (const std::int32_t sink : {0, 2, 9}) {
        for (const std::int32_t granularity : {1, 2, 4, 8}) {
            for (const std::int32_t window : {1, 3, 8, 10, 17, 40}) {
                if (sink > 0 && window < P) continue;
                for (const std::int32_t tail_tokens : {0, 3}) {
                    for (const std::int32_t missing : {-1, 0, 1, 3}) {
                        for (std::int32_t victim_page = 0; victim_page < 4; ++victim_page) {
                            INFO("sink=" << sink << " g=" << granularity << " W=" << window << " tail=" << tail_tokens
                                         << " missing=" << missing << " victim=" << victim_page);
                            BlockPool device(128, {4, 1, 4});
                            BlockPool host(128, {4, 1, 4});
                            auto coordinator =
                                MakeCoordinator(std::vector<CacheGroupSpec>{{.attn_kind = AttnKind::kFull,
                                                                             .cache_blocks_per_lcm_block = 4,
                                                                             .block_granularity = P},
                                                                            {.attn_kind = AttnKind::kState,
                                                                             .cache_blocks_per_lcm_block = 1,
                                                                             .block_granularity = 0},
                                                                            {.attn_kind = AttnKind::kSlidingWindow,
                                                                             .sliding_window = window,
                                                                             .sink_tokens = sink,
                                                                             .cache_blocks_per_lcm_block = 4,
                                                                             .block_granularity = granularity}},
                                                P, device, false, &host, /*disk_pool=*/nullptr, nullptr, false, true,
                                                /*checkpoint_retention_requests=*/0);
                            const std::int32_t T = 4 * P + tail_tokens;
                            const auto tokens = MakeTokens(T + 1);
                            std::vector<std::vector<std::int32_t>> pages;
                            for (std::int32_t page = 0; page < 4; ++page) {
                                pages.emplace_back(tokens.begin() + page * P, tokens.begin() + (page + 1) * P);
                            }
                            const auto hashes = ContentHashes(pages);
                            const std::optional<TailPublication> tail =
                                tail_tokens == 0
                                    ? std::nullopt
                                    : std::optional{TailPublication{
                                          .tail_tokens = tail_tokens,
                                          .hash = ContentHash{HashPrefixPage(
                                              token_span(tokens.data() + 4 * P, tail_tokens), hashes.back())}}};
                            std::vector<BlockTable> tables(3);
                            REQUIRE(AdmitForTest(coordinator, tables, T + 1));
                            coordinator.CacheCompletedBlocks(
                                tables,
                                RequestProgress{
                                    .completed_pages = CompletedPages{.prefix_hashes = hashes,
                                                                      .first_new_prefix_page = 0,
                                                                      .tail = tail,
                                                                      .publish_state = true,
                                                                      .boundary_kind = CacheBoundaryKind::kEndpoint},
                                    .num_computed_tokens = T},
                                CacheCoordinatorTestAccess::NextAccessEpoch(coordinator));
                            coordinator.Free(tables);
                            std::vector<CacheKey> host_keys;
                            std::vector<CacheKey> window_keys;
                            const auto copy_boundary = [&](const std::string& hash, std::int32_t count) {
                                coordinator.Store().ForEachBoundaryKey(
                                    Key(hash, 0), count, [&](std::size_t i, const CacheKey& key) {
                                        if (!coordinator.GroupPrefixIndex(i).Contains(device, key)) return;
                                        CacheBlockRef copy = host.AcquireBlock(key.group_id);
                                        coordinator.Host().CacheHostBlock(copy, key, std::nullopt);
                                        host_keys.push_back(key);
                                        if (i == 2) window_keys.push_back(key);
                                    });
                            };
                            for (const auto& hash : hashes) copy_boundary(hash, 0);
                            if (tail) copy_boundary(tail->hash.ToString(), tail_tokens);
                            const CacheKey state = Key((tail ? tail->hash : ContentHash{hashes.back()}).ToString(), 1);
                            const auto evict_device = [&](const CacheKey& key) {
                                const auto location =
                                    CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, key.group_id, key);
                                CHECK(location);
                                if (location) {
                                    CHECK(CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, key.group_id,
                                                                                       *location));
                                }
                            };
                            evict_device(state);
                            // Evicting a tail State also removes that tier's tail
                            // history. Pick a remaining Device window block.
                            std::erase_if(window_keys, [&](const CacheKey& key) {
                                return !coordinator.GroupPrefixIndex(2).Contains(device, key);
                            });
                            if (missing >= 0 && !window_keys.empty()) {
                                evict_device(window_keys[std::min<std::size_t>(missing, window_keys.size() - 1)]);
                            }
                            const auto match = [&] {
                                const auto probe = coordinator.Prober().ProbePromptPrefix(
                                    {.prefix_hashes = hashes, .tokens = tokens, .max_tokens = T});
                                return std::max(probe.device.num_common_tokens, probe.host.num_common_tokens);
                            };
                            REQUIRE(match() == T);
                            const CacheKey victim = Key(hashes[victim_page], 0);
                            REQUIRE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coordinator, victim));
                            const bool safe = match() == T;
                            {
                                CacheBlockRef copy = host.AcquireBlock(0);
                                coordinator.Host().CacheHostBlock(copy, victim, std::nullopt);
                            }
                            std::vector<CacheBlockRef> held;
                            for (const auto& key : host_keys) {
                                if (key != victim) held.push_back(coordinator.Store().AcquireHostCachedBlock(key));
                            }
                            for (CacheBlockRef& block : host.AcquireBlocks(0, host.NumFreeSlots(0))) {
                                held.push_back(std::move(block));
                            }
                            for (CacheBlockRef& block : host.AcquireBlocks(1, host.NumEmptyLcmBlocks())) {
                                held.push_back(std::move(block));
                            }
                            const std::array<std::uint32_t, 1> groups{0};
                            const std::array<std::int32_t, 1> buckets{0};
                            const std::array segments{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 1}};
                            const auto batch = coordinator.Host().AcquireHostSegments(groups, buckets, segments);
                            CHECK(batch.stats.allocated == (safe ? 1u : 0u));
                            CHECK(coordinator.Host().ContainsHostCachedBlock(victim) == !safe);
                            CHECK(match() == T);
                            CHECK(coordinator.Host().ContainsHostCachedBlock(state));
                        }
                    }
                }
            }
        }
    }
}

// Free capacity places every segment: no victim is even looked for.
TEST_CASE_METHOD(scheduler_test::Prepared<HostSegmentPlanTest>,
                 "HostSegmentPlanTest.FreeCapacityPlacesEverySegmentWithoutEvicting") {
    WriteBack(MakeTokens(18));
    REQUIRE(coordinator_.Host().NumHostCachedBlocks() == 8);
    const std::vector<std::uint32_t> groups{1, 2, 3, 0, 0, 0, 0};
    const std::vector<std::int32_t> buckets(groups.size(), 0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = 3},
                              HostSegmentRows{.first_row = 3, .past_end_row = 7}};
    const HostCache::HostAllocationBatch batch = coordinator_.Host().AcquireHostSegments(groups, buckets, segments);

    CHECK(batch.stats.allocated == 7u);
    CHECK(std::ranges::all_of(batch.blocks, [](const CacheBlockRef& block) { return static_cast<bool>(block); }));
    CHECK(coordinator_.Host().NumHostCachedBlocks() == 8);
}

TEST_CASE_METHOD(scheduler_test::Prepared<HostSegmentPlanTest>,
                 "HostSegmentPlanTest.KvTraversalDoesNotRefreshAnOlderHostCheckpoint") {
    WriteBack(MakeTokens(4 * kP, 1));
    const std::string older_checkpoint = hashes_.back();
    WriteBack(MakeTokens(4 * kP, 100));
    const std::string newer_checkpoint = hashes_.back();
    WriteBack(MakeTokens(5 * kP, 1));
    const std::vector<std::string> longer_prefix = hashes_;
    // Resuming beyond the older checkpoint uses its KV pages and only the
    // longer prefix's State. The older State's last access stays unchanged.
    auto hit = CacheCoordinatorTestAccess::MatchPrefix(coordinator_, longer_prefix);
    REQUIRE(hit.host.num_common_tokens == 5 * kP);
    REQUIRE(hit.device.num_common_tokens == 0);
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = state_group_ids_.size()}};
    const auto batch = coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);
    REQUIRE(batch.stats.allocated == state_group_ids_.size());
    for (const std::uint32_t group : state_group_ids_) {
        CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(older_checkpoint, group)));
        CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(newer_checkpoint, group)));
    }
    CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(older_checkpoint, 0)));
    CHECK(coordinator_.Prober().ProbePrefix(longer_prefix).host.num_common_tokens == 5 * kP);
}

TEST_CASE_METHOD(scheduler_test::Prepared<HostSegmentPlanTest>,
                 "HostSegmentPlanTest.KvPinDoesNotPinAnUnusedHostCheckpoint") {
    WriteBack(MakeTokens(4 * kP, 1));
    const std::vector<std::string> prefix = hashes_;
    const CacheBlockRef kv_load = coordinator_.Store().AcquireHostCachedBlock(Key(prefix.back(), 0));
    REQUIRE(kv_load);
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = state_group_ids_.size()}};
    const auto batch = coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);
    REQUIRE(batch.stats.allocated == state_group_ids_.size());
    for (const std::uint32_t group : state_group_ids_) {
        CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(prefix.back(), group)));
    }
    for (const std::string& hash : prefix) {
        CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(hash, 0)));
    }
    CHECK(coordinator_.Evictor().HostEvictions().lru.blocks == state_group_ids_.size());
    CHECK(coordinator_.Prober().ProbePrefix(prefix).host.num_common_tokens == 0);
}

TEST_CASE_METHOD(scheduler_test::Prepared<HostSegmentPlanTest>,
                 "HostSegmentPlanTest.NodeSnapshotsKeepStateFirstWithoutHoldingBlocks") {
    std::vector<BlockTable> tables(4);
    PublishFinal(tables, MakeTokens(4 * kP));
    coordinator_.Free(tables);
    const Node* node = Tree().Find(ContentHash{hashes_.back()});
    REQUIRE(node != nullptr);
    CacheBlockRef pinned = coordinator_.GroupPrefixIndex(2).Find(pool_, Key(hashes_.back(), 2));
    REQUIRE(pinned);
    const auto entries = coordinator_.Store().NodeEntries(pool_, *node);
    std::vector<std::uint32_t> order;
    for (const auto& entry : entries) {
        order.push_back(entry.group_id);
        CHECK(entry.pool == &pool_);
        CHECK(entry.in_use == (entry.group_id == 2));
    }
    CHECK(order == (std::vector<std::uint32_t>{1, 2, 3, 0}));
    pinned = {};
    EvictOnDevice(Key(hashes_.back(), 1));
    // The previous snapshot remains alive but must not hold the State blocks.
    const auto remaining = coordinator_.Store().NodeEntries(pool_, *node);
    REQUIRE(remaining.size() == 1u);
    CHECK(remaining.front().group_id == 0u);
    CHECK_FALSE(remaining.front().in_use);
}

TEST_CASE_METHOD(scheduler_test::Prepared<HostSegmentPlanTest>,
                 "HostSegmentPlanTest.SuccessivePlacementsRecheckCheckpointPinsAndAccesses") {
    const std::string oldest = CheckpointOnHost(100, {1, 2, 3}, /*device_keeps_checkpoint=*/false);
    const std::vector<std::string> oldest_prefix = hashes_;
    const std::string middle = CheckpointOnHost(200, {1, 2, 3}, /*device_keeps_checkpoint=*/false);
    const std::string newest = CheckpointOnHost(300, {1, 2, 3}, /*device_keeps_checkpoint=*/false);
    CacheBlockRef pinned = coordinator_.Store().AcquireHostCachedBlock(Key(oldest, 1));
    REQUIRE(pinned);
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = state_group_ids_.size()}};
    std::vector<HostCache::HostAllocationBatch> batches;
    batches.push_back(coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments));
    REQUIRE(batches.back().stats.allocated == state_group_ids_.size());
    for (const std::uint32_t group : state_group_ids_) {
        CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(oldest, group)));
        CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(middle, group)));
        CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(newest, group)));
    }
    pinned = {};
    {
        auto hit = CacheCoordinatorTestAccess::MatchPrefix(coordinator_, oldest_prefix);
        REQUIRE(hit.host.num_common_tokens == 4 * kP);
    }
    // The next plan must observe both the released pin and the new access.
    // Keep prior allocations alive so every call still requires eviction.
    batches.push_back(coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments));
    REQUIRE(batches.back().stats.allocated == state_group_ids_.size());
    for (const std::uint32_t group : state_group_ids_) {
        CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(oldest, group)));
        CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(newest, group)));
    }
    batches.push_back(coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments));
    REQUIRE(batches.back().stats.allocated == state_group_ids_.size());
    for (const std::uint32_t group : state_group_ids_) {
        CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(oldest, group)));
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<HostSegmentPlanTest>,
                 "HostSegmentPlanTest.AStatePinStillProtectsTheWholeHostCheckpoint") {
    WriteBack(MakeTokens(4 * kP, 1));
    const CacheBlockRef kv_load = coordinator_.Store().AcquireHostCachedBlock(Key(hashes_.back(), 0));
    const CacheBlockRef state_load = coordinator_.Store().AcquireHostCachedBlock(Key(hashes_.back(), 2));
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = state_group_ids_.size()}};
    const auto batch = coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);
    CHECK(batch.stats.allocated == 0u);
    for (const std::uint32_t group : state_group_ids_) {
        CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_.back(), group)));
    }
    CHECK(coordinator_.Evictor().HostEvictions().lru.blocks == 0u);
}

TEST_CASE_METHOD(scheduler_test::Prepared<HostSegmentPlanTest>,
                 "HostSegmentPlanTest.EachPlanObservesNewStateAccessesAndReleasedPins") {
    const std::string first = CheckpointOnHost(100, {1, 2, 3}, /*device_keeps_checkpoint=*/false);
    const std::vector<std::string> first_prefix = hashes_;
    const std::string second = CheckpointOnHost(200, {1, 2, 3}, /*device_keeps_checkpoint=*/false);
    const std::string third = CheckpointOnHost(300, {1, 2, 3}, /*device_keeps_checkpoint=*/false);
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = state_group_ids_.size()}};

    std::vector<CacheBlockRef> pins;
    for (const std::string& hash : {first, second, third}) {
        pins.push_back(coordinator_.Store().AcquireHostCachedBlock(Key(hash, 1)));
    }
    CHECK(coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments).stats.allocated == 0u);
    CHECK(coordinator_.Evictor().HostEvictions().lru.blocks == 0u);
    pins.clear();

    CacheBlockRef second_pin = coordinator_.Store().AcquireHostCachedBlock(Key(second, 1));
    // Finishing a producer refreshes its retained input before releasing it.
    // The next placement must observe that recency, as well as the released pins.
    {
        auto checkpoint = coordinator_.RetainInputCheckpoint(first_prefix, 4 * kP);
        REQUIRE(checkpoint.size() == state_group_ids_.size());
        coordinator_.RefreshRetainedCheckpoint(checkpoint, /*request_access_epoch=*/0);
    }
    const auto first_batch = coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);
    REQUIRE(first_batch.stats.allocated == state_group_ids_.size());
    for (const std::uint32_t group : state_group_ids_) {
        CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(first, group)));
        CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(second, group)));
        CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(third, group)));
    }

    second_pin = {};
    const CacheBlockRef first_pin = coordinator_.Store().AcquireHostCachedBlock(Key(first, 1));
    const auto second_batch = coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);
    REQUIRE(second_batch.stats.allocated == state_group_ids_.size());
    for (const std::uint32_t group : state_group_ids_) {
        CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(first, group)));
        CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(second, group)));
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<HostSegmentPlanTest>,
                 "HostSegmentPlanTest.ALastGroupStatePinProtectsAnOlderCheckpoint") {
    const std::string older = CheckpointOnHost(100, {1, 2, 3}, /*device_keeps_checkpoint=*/false);
    const std::string newer = CheckpointOnHost(200, {1, 2, 3}, /*device_keeps_checkpoint=*/false);
    const CacheBlockRef pin = coordinator_.Store().AcquireHostCachedBlock(Key(older, state_group_ids_.back()));
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = state_group_ids_.size()}};

    const auto batch = coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);
    REQUIRE(batch.stats.allocated == state_group_ids_.size());
    for (const std::uint32_t group : state_group_ids_) {
        CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(older, group)));
        CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(newer, group)));
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<HostSegmentPlanTest>,
                 "HostSegmentPlanTest.UnneededStateReclaimBehindAKvPinIsRolledBack") {
    WriteBack(MakeTokens(4 * kP, 1));
    const CacheBlockRef kv_load = coordinator_.Store().AcquireHostCachedBlock(Key(hashes_.back(), 0));
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const std::array<std::uint32_t, 4> groups{1, 1, 2, 3};
    const std::array<std::int32_t, 4> buckets{};
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = groups.size()}};
    const auto batch = coordinator_.Host().AcquireHostSegments(groups, buckets, segments);
    CHECK(batch.stats.allocated == 0u);
    for (const std::uint32_t group : state_group_ids_) {
        CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_.back(), group)));
    }
    CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_.back(), 0)));
    CHECK(coordinator_.Evictor().HostEvictions().lru.blocks == 0u);
}

// Every Host entry is pinned by a load, so no victim can fund the segment: it
// is dropped and nothing changes -- no entry leaves, the one empty parent
// stays the next one the pool hands out.
TEST_CASE_METHOD(scheduler_test::Prepared<HostSegmentPlanTest>, "HostSegmentPlanTest.NoEvictionWhenNoSegmentCanFit") {
    const TailPublication tail = *WriteBack(MakeTokens(18));
    std::vector<CacheBlockRef> loads;
    for (const std::string& hash : hashes_) {
        loads.push_back(coordinator_.Store().AcquireHostCachedBlock(Key(hash, 0)));
    }
    for (std::uint32_t group = 0; group < 4; ++group) {
        loads.push_back(coordinator_.Store().AcquireHostCachedBlock(Key(tail.hash.ToString(), group)));
    }
    REQUIRE(coordinator_.Host().NumPinnedHostCachedBlocks() == 8);
    // The session took parents 1-5; parent 32 stays empty.
    HoldFreeCapacity(host_pool_, /*spare_parents=*/1);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = 3}};
    const HostCache::HostAllocationBatch batch =
        coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);

    CHECK(std::ranges::none_of(batch.blocks, [](const CacheBlockRef& block) { return static_cast<bool>(block); }));
    CHECK(batch.stats.requested == 3u);
    CHECK(batch.stats.allocated == 0u);
    CHECK(batch.stats.unallocated == 3u);
    const CacheEvictor::HostEvictionStats& host_evictions = coordinator_.Evictor().HostEvictions();
    CHECK(host_evictions.dead_entry.blocks + host_evictions.duplicate.blocks + host_evictions.superseded.blocks +
              host_evictions.lru.blocks ==
          0u);
    CHECK(coordinator_.Host().NumHostCachedBlocks() == 8);
    CHECK(host_pool_.NumEmptyLcmBlocks() == 1);
    CHECK(host_pool_.AcquireBlock(1)->Location().lcm_block_id == 32);
}

// A KV-only demand of one Full parent, the oldest Host checkpoint boundary A's:
// its three checkpoints leave with A's KV -- its tail block and its four pages,
// which empty a Full parent of their own -- never one checkpoint alone; B
// stays.
TEST_CASE_METHOD(scheduler_test::Prepared<HostSegmentPlanTest>, "HostSegmentPlanTest.KvOnlyDemandTakesWholeSegments") {
    const TailPublication a_tail = *WriteBack(MakeTokens(18));
    const std::vector<std::string> a_hashes = hashes_;
    const TailPublication b_tail = *WriteBack(MakeTokens(18, 100));
    const std::vector<std::string> b_hashes = hashes_;
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const std::vector<std::uint32_t> groups(4, 0);
    const std::vector<std::int32_t> buckets(4, 0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = 4}};
    const HostCache::HostAllocationBatch batch = coordinator_.Host().AcquireHostSegments(groups, buckets, segments);

    CHECK(batch.stats.allocated == 4u);
    for (std::uint32_t group = 0; group < 4; ++group) {
        {
            INFO("group " << group);
            CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(a_tail.hash.ToString(), group)));
        }
        {
            INFO("group " << group);
            CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(b_tail.hash.ToString(), group)));
        }
    }
    for (std::size_t page = 0; page < 4; ++page) {
        {
            INFO("page " << page);
            CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(a_hashes[page], 0)));
        }
        {
            INFO("page " << page);
            CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(b_hashes[page], 0)));
        }
    }
    {
        INFO("A's four pages, its tail block and checkpoints");
        CHECK(coordinator_.Evictor().HostEvictions().lru.blocks == 8u);
    }
    // A's tail block left a hole in the Full parent it shared with B's pages;
    // the rest open the first parent A's eviction emptied, its group-1
    // checkpoint's.
    std::vector<CacheBlockLocation> placed;
    for (const CacheBlockRef& block : batch.blocks) {
        placed.push_back(block->Location());
    }
    CHECK(placed == (std::vector<CacheBlockLocation>{{2, 0}, {3, 0}, {3, 1}, {3, 2}}));
}

// The victim classes in order, one call per victim, each freeing exactly the
// parents its call needs: the dead entry -- a checkpoint boundary missing a
// State group's checkpoint, the newest Host entry -- then the duplicates of
// what the Device resumes, the newest Device copy first though its Host copy is
// the newer, and the Host-only checkpoint boundary last though its Host copy is
// the oldest.
TEST_CASE_METHOD(scheduler_test::Prepared<HostSegmentPlanTest>,
                 "HostSegmentPlanTest.DeadEntriesGoFirstThenNewestDeviceDuplicatesThenHostOnly") {
    const std::string host_only = CheckpointOnHost(300, {1, 2, 3}, /*device_keeps_checkpoint=*/false);
    const std::string older_duplicate = CheckpointOnHost(200, {1, 2, 3}, /*device_keeps_checkpoint=*/true);
    const std::string newer_duplicate = CheckpointOnHost(100, {1, 2, 3}, /*device_keeps_checkpoint=*/true);
    const std::string partial = CheckpointOnHost(400, {1, 2}, /*device_keeps_checkpoint=*/false);
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const auto on_host = [&](const std::string& hash) {
        return coordinator_.Host().ContainsHostCachedBlock(Key(hash, 1)) ||
               coordinator_.Host().ContainsHostCachedBlock(Key(hash, 2));
    };

    std::vector<HostCache::HostAllocationBatch> batches;
    const std::array two_rows{HostSegmentRows{.first_row = 0, .past_end_row = 2}};
    batches.push_back(coordinator_.Host().AcquireHostSegments(std::span(state_group_ids_).first(2),
                                                              std::span(zero_buckets_).first(2), two_rows));
    CHECK(batches.back().stats.allocated == 2u);
    CHECK_FALSE(on_host(partial));
    CHECK((on_host(newer_duplicate) && on_host(older_duplicate) && on_host(host_only)));
    {
        INFO("the partial checkpoint boundary's two");
        CHECK(coordinator_.Evictor().HostEvictions().dead_entry.blocks == 2u);
    }

    const std::array three_rows{HostSegmentRows{.first_row = 0, .past_end_row = 3}};
    for (const auto& [expected_gone, duplicate] :
         {std::pair{&newer_duplicate, true}, std::pair{&older_duplicate, true}, std::pair{&host_only, false}}) {
        INFO(*expected_gone);
        const CacheEvictor::HostEvictionStats before = coordinator_.Evictor().HostEvictions();
        batches.push_back(coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, three_rows));
        const CacheEvictor::HostEvictionStats& after = coordinator_.Evictor().HostEvictions();
        CHECK(batches.back().stats.allocated == 3u);
        CHECK_FALSE(on_host(*expected_gone));
        CHECK(after.duplicate.blocks - before.duplicate.blocks == (duplicate ? 3u : 0u));
        CHECK(after.duplicate.device_resident - before.duplicate.device_resident == (duplicate ? 3u : 0u));
        CHECK(after.lru.blocks - before.lru.blocks == (duplicate ? 0u : 3u));
    }
    CHECK(coordinator_.Host().NumHostCachedBlocks() == 0);
}

// A turn ends at 16 and the next at 18; the Device keeps both checkpoint
// boundaries, the Host has copies of both. The second publication touched the
// page at 16 too, so both Device copies date from it: at one epoch the
// shallower duplicate goes first, keeping the longer frontier -- the
// checkpoints at 16, not the checkpoint boundary at 18.
TEST_CASE_METHOD(scheduler_test::Prepared<HostSegmentPlanTest>,
                 "HostSegmentPlanTest.AtOneDeviceEpochTheShallowerDuplicateGoesFirst") {
    std::vector<BlockTable> earlier_tables(4);
    PublishFinal(earlier_tables, MakeTokens(16));
    coordinator_.Free(earlier_tables);
    std::vector<BlockTable> tables(4);
    const TailPublication tail = *PublishFinal(tables, MakeTokens(18));
    coordinator_.Free(tables);
    for (const auto& [hash, tail_tokens] :
         {std::pair{hashes_[3], 0}, std::pair{tail.hash.ToString(), tail.tail_tokens}}) {
        coordinator_.Store().ForEachBoundaryKey(Key(hash, 0), tail_tokens,
                                                [&](std::size_t, const CacheKey& key) { StoreOnHost(key); });
    }
    const auto device_epoch = [&](const CacheKey& key) {
        return coordinator_.GroupPrefixIndex(key.group_id)
            .MetadataFor(pool_, *CacheCoordinatorTestAccess::DeviceLocationOf(coordinator_, key.group_id, key))
            ->eviction.last_access_epoch;
    };
    REQUIRE(device_epoch(Key(hashes_[3], 0)) == device_epoch(Key(tail.hash.ToString(), 1)));
    REQUIRE(device_epoch(Key(hashes_[3], 1)) < device_epoch(Key(hashes_[3], 0)));
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = 3}};
    const HostCache::HostAllocationBatch batch =
        coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);

    CHECK(batch.stats.allocated == 3u);
    for (std::uint32_t group = 1; group <= 3; ++group) {
        {
            INFO("group " << group);
            CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_[3], group)));
        }
    }
    // The three checkpoints at 16.
    CHECK(coordinator_.Evictor().HostEvictions().duplicate.blocks == 3u);
    CHECK(coordinator_.Evictor().HostEvictions().duplicate.device_resident == 3u);
    for (std::uint32_t group = 0; group < 4; ++group) {
        {
            INFO("group " << group);
            CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(tail.hash.ToString(), group)));
        }
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<HostSegmentPlanTest>,
                 "HostSegmentPlanTest.ADeeperDeviceCheckpointDoesNotAgeARecentHostCheckpoint") {
    const TailPublication cold_tail = *WriteBack(MakeTokens(18, 100));
    const std::vector<std::int32_t> continuation = MakeTokens(26);
    WriteBack({continuation.begin(), continuation.begin() + 16});
    const std::vector<std::string> shorter_hashes = hashes_;
    const std::string shorter_checkpoint = hashes_.back();
    std::vector<BlockTable> tables(4);
    PublishFinal(tables, continuation);
    coordinator_.Free(tables);
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);

    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = state_group_ids_.size()}};
    const auto batch = coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);
    REQUIRE(batch.stats.allocated == state_group_ids_.size());
    for (const std::uint32_t group : state_group_ids_) {
        CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(shorter_checkpoint, group)));
        CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(cold_tail.hash.ToString(), group)));
    }
    // The request can branch immediately after the earlier checkpoint. The
    // deeper State follows other tokens and cannot restore this boundary.
    std::vector<std::int32_t> branch{continuation.begin(), continuation.begin() + 16};
    branch.push_back(999);
    const auto probe =
        coordinator_.Prober().ProbePromptPrefix({.prefix_hashes = shorter_hashes, .tokens = branch, .max_tokens = 16});
    CHECK(probe.host.num_common_tokens == 16);
    CHECK(coordinator_.Evictor().HostEvictions().superseded.blocks == 0u);
}

// An older checkpoint still leaves by LRU when a newer Device checkpoint
// follows it. The newer unrelated Host session and the Device resume stay.
TEST_CASE_METHOD(scheduler_test::Prepared<HostSegmentPlanTest>,
                 "HostSegmentPlanTest.AnOlderHostCheckpointLeavesByLruDespiteADeeperDeviceCheckpoint") {
    const std::vector<std::int32_t> a = MakeTokens(26);
    WriteBack({a.begin(), a.begin() + 16});
    const std::string earlier = hashes_.back();
    const TailPublication b_tail = *WriteBack(MakeTokens(18, 100));
    const std::vector<std::string> b_hashes = hashes_;
    std::vector<BlockTable> tables(4);
    PublishFinal(tables, a);
    coordinator_.Free(tables);
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = 3}};
    const HostCache::HostAllocationBatch batch =
        coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);

    CHECK(batch.stats.allocated == 3u);
    for (std::uint32_t group = 1; group < 4; ++group) {
        {
            INFO("group " << group);
            CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(earlier, group)));
        }
        {
            INFO("group " << group);
            CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(b_tail.hash.ToString(), group)));
        }
    }
    for (std::size_t page = 0; page < 4; ++page) {
        {
            INFO("page " << page);
            CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_[page], 0)));
        }
        {
            INFO("page " << page);
            CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(b_hashes[page], 0)));
        }
    }
    // A's KV duplicates free only one parent, short of the three needed.
    // Its older State still leaves by LRU; the now-unneeded KV victims return.
    const CacheEvictor::HostEvictionStats& host_evictions = coordinator_.Evictor().HostEvictions();
    CHECK(host_evictions.superseded.blocks == 0u);
    CHECK(host_evictions.duplicate_kv.blocks == 0u);
    CHECK(host_evictions.lru.blocks == 3u);
    CHECK(host_evictions.lru.device_resident == 0u);
    const PrefixProbe probe =
        coordinator_.Prober().ProbePromptPrefix({.prefix_hashes = hashes_, .tokens = a, .max_tokens = 26});
    CHECK(probe.device.num_common_tokens == 26);
}

// A tail and the next full page are siblings in the boundary tree. The
// Device's deeper checkpoint may follow different tokens inside that page,
// so it cannot supersede the newer Host-only tail checkpoint.
TEST_CASE_METHOD(scheduler_test::Prepared<HostSegmentPlanTest>,
                 "HostSegmentPlanTest.ATailOnAnotherDeviceBranchIsNotSuperseded") {
    const std::vector<std::int32_t> older = MakeTokens(18, 100);
    const TailPublication older_tail = *WriteBack(older);
    const std::vector<std::int32_t> tokens = MakeTokens(18);
    const TailPublication tail = *WriteBack(tokens);
    const std::vector<std::string> prefix_hashes = hashes_;
    std::vector<std::int32_t> branch = MakeTokens(26);
    branch[16] = 999;
    std::vector<BlockTable> tables(4);
    PublishFinal(tables, branch);
    coordinator_.Free(tables);
    REQUIRE(coordinator_.Prober()
                .ProbePromptPrefix({.prefix_hashes = prefix_hashes, .tokens = tokens, .max_tokens = 18})
                .host.num_common_tokens == 18);
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = 3}};
    const HostCache::HostAllocationBatch batch =
        coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);

    CHECK(batch.stats.allocated == 3u);
    for (std::uint32_t group = 0; group < 4; ++group) {
        {
            INFO("group " << group);
            CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(tail.hash.ToString(), group)));
        }
        {
            INFO("group " << group);
            CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(older_tail.hash.ToString(), group)));
        }
    }
    CHECK(coordinator_.Evictor().HostEvictions().superseded.blocks == 0u);
    CHECK(coordinator_.Prober()
              .ProbePromptPrefix({.prefix_hashes = prefix_hashes, .tokens = tokens, .max_tokens = 18})
              .host.num_common_tokens == 18);
}

// An aligned checkpoint published by another request is not evidence that
// the newer Host tail continued along the Device branch. The old unrelated
// session leaves by LRU when it alone funds the demand.
TEST_CASE_METHOD(scheduler_test::Prepared<HostSegmentPlanTest>,
                 "HostSegmentPlanTest.AnAlignedCheckpointDoesNotHideATailOnAnotherDeviceBranch") {
    const std::vector<std::int32_t> older = MakeTokens(18, 100);
    const TailPublication older_tail = *WriteBack(older);
    const std::vector<std::int32_t> tokens = MakeTokens(18);
    WriteBack({tokens.begin(), tokens.begin() + 16});
    const TailPublication tail = *WriteBack(tokens);
    const std::vector<std::string> prefix_hashes = hashes_;
    std::vector<std::int32_t> branch = MakeTokens(26);
    branch[16] = 999;
    std::vector<BlockTable> tables(4);
    PublishFinal(tables, branch);
    coordinator_.Free(tables);
    // The live request keeps these Device pages, so their Host copies fund
    // the demand before either independent Host-only tail can leave by LRU.
    std::vector<CacheBlockRef> request_history;
    for (const std::string& hash : prefix_hashes) {
        request_history.push_back(coordinator_.GroupPrefixIndex(0).Find(pool_, Key(hash, 0)));
    }
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const std::vector<std::uint32_t> groups{0, 0, 0, 0, 1, 2, 3};
    const std::vector<std::int32_t> buckets(groups.size(), 0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = groups.size()}};
    const HostCache::HostAllocationBatch batch = coordinator_.Host().AcquireHostSegments(groups, buckets, segments);

    CHECK(batch.stats.allocated == groups.size());
    for (std::uint32_t group = 0; group < 4; ++group) {
        {
            INFO("group " << group);
            CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(tail.hash.ToString(), group)));
        }
        {
            INFO("group " << group);
            CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(older_tail.hash.ToString(), group)));
        }
    }
    CHECK(coordinator_.Evictor().HostEvictions().superseded.blocks == 0u);
    {
        INFO("the older session alone funds the demand; unneeded duplicates are restored");
        CHECK(coordinator_.Evictor().HostEvictions().duplicate_kv.blocks == 0u);
    }
    CHECK(coordinator_.Prober()
              .ProbePromptPrefix({.prefix_hashes = prefix_hashes, .tokens = tokens, .max_tokens = 18})
              .host.num_common_tokens == 18);
}

// A request actually resumes from the Host tail and publishes its deeper
// checkpoint under the admission's epoch. That proves the continuation even
// though the tail and the new full pages are siblings in the boundary tree.
class HostContinuationPlanTest : public HostSegmentPlanTest, public scheduler_test::Parameter<bool> {};

const auto kHostContinuationPlanTestCases =
    scheduler_test::NumberedCases<HostContinuationPlanTest::ParamType>(std::array{false, true});

PARAMETERIZED_TEST_CASE(HostContinuationPlanTest, AResumedHostTailIsSupersededByItsDeviceContinuation,
                        "DeviceCheckpointOwnership") {
    const TailPublication older = *WriteBack(MakeTokens(18, 100));
    const std::vector<std::int32_t> tokens = MakeTokens(26);
    const TailPublication tail = *WriteBack({tokens.begin(), tokens.begin() + 18});
    const std::vector<std::string> input_hashes = hashes_;
    std::vector<CacheBlockRef> device_checkpoint;
    {
        std::vector<BlockTable> tables(4);
        const auto admitted = AdmitForTest(coordinator_, tables,
                                           coordinator_.Prober().ProbePromptPrefix(
                                               {.prefix_hashes = input_hashes, .tokens = tokens, .max_tokens = 18}),
                                           GroupDemand{.extent = DenseGrowth{8}});
        REQUIRE(admitted.has_value());
        std::vector<std::vector<std::int32_t>> pages;
        for (std::int32_t page = 0; page < 6; ++page) {
            pages.emplace_back(tokens.begin() + page * kP, tokens.begin() + (page + 1) * kP);
        }
        hashes_ = ContentHashes(pages);
        const TailPublication end{
            .tail_tokens = 2,
            .hash = ContentHash{HashPrefixPage(token_span(tokens).subspan(24), hashes_.back())},
        };
        const RequestProgress progress{
            .completed_pages = CompletedPages{.prefix_hashes = hashes_,
                                              .tail = end,
                                              .publish_state = true,
                                              .boundary_kind = CacheBoundaryKind::kEndpoint},
            .num_computed_tokens = 26,
        };
        coordinator_.CacheCompletedBlocks(tables, progress, admitted->access_epoch);
        if (GetParam()) {
            for (const std::uint32_t group : state_group_ids_) {
                device_checkpoint.push_back(coordinator_.AcquireDeviceCachedBlock(Key(end.hash.ToString(), group)));
                REQUIRE(device_checkpoint.back());
            }
        }
        coordinator_.Free(tables);
    }
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = 3}};
    const HostCache::HostAllocationBatch batch =
        coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);

    CHECK(batch.stats.allocated == 3u);
    for (std::uint32_t group = 0; group < 4; ++group) {
        {
            INFO("group " << group);
            CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(tail.hash.ToString(), group)));
        }
        {
            INFO("group " << group);
            CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(older.hash.ToString(), group)));
        }
    }
    // The old tail leaves, but its aligned history still serves the deeper
    // Device checkpoint and is not part of this victim.
    CHECK(coordinator_.Evictor().HostEvictions().superseded.blocks == 4u);
    for (const auto& hash : input_hashes) {
        CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(hash, 0)));
    }
    CHECK(coordinator_.Prober()
              .ProbePromptPrefix({.prefix_hashes = hashes_, .tokens = tokens, .max_tokens = 26})
              .device.num_common_tokens == 26);
}

// The next prompt can share the aligned checkpoint and diverge before the
// deeper Device frontier. Its KV remains usable while Host State ages by LRU.
TEST_CASE_METHOD(scheduler_test::Prepared<HostSegmentPlanTest>,
                 "HostSegmentPlanTest.AnAlignedHostCheckpointSurvivesADeviceContinuationAndAnOlderVictim") {
    const std::string older = CheckpointOnHost(100, {1, 2, 3}, false);
    const std::string useful = CheckpointOnHost(1, {1, 2, 3}, false);
    const std::vector<std::int32_t> tokens = MakeTokens(26);
    const std::vector<std::string> input_hashes = hashes_;
    {
        std::vector<BlockTable> tables(4);
        const auto admitted = AdmitForTest(coordinator_, tables,
                                           coordinator_.Prober().ProbePromptPrefix(
                                               {.prefix_hashes = input_hashes, .tokens = tokens, .max_tokens = 16}),
                                           GroupDemand{.extent = DenseGrowth{10}});
        REQUIRE(admitted.has_value());
        std::vector<std::vector<std::int32_t>> pages;
        for (std::int32_t page = 0; page < 6; ++page) {
            pages.emplace_back(tokens.begin() + page * kP, tokens.begin() + (page + 1) * kP);
        }
        hashes_ = ContentHashes(pages);
        const TailPublication end{.tail_tokens = 2,
                                  .hash = ContentHash{HashPrefixPage(token_span(tokens).subspan(24), hashes_.back())}};
        const RequestProgress progress{.completed_pages = CompletedPages{.prefix_hashes = hashes_,
                                                                         .tail = end,
                                                                         .publish_state = true,
                                                                         .boundary_kind = CacheBoundaryKind::kEndpoint},
                                       .num_computed_tokens = 26};
        coordinator_.CacheCompletedBlocks(tables, progress, admitted->access_epoch);
        coordinator_.Free(tables);
    }
    if (coordinator_.GroupPrefixIndex(1).Contains(pool_, Key(useful, 1))) {
        EvictOnDevice(Key(useful, 1));
    }
    std::vector<std::int32_t> future(tokens.begin(), tokens.begin() + 16);
    future.push_back(9999);
    const PromptPrefix prompt{.prefix_hashes = input_hashes, .tokens = future, .max_tokens = 16};
    const auto before = coordinator_.Prober().ProbePromptPrefix(prompt);
    REQUIRE(std::max(before.device.num_common_tokens, before.host.num_common_tokens) == 16);
    REQUIRE_FALSE(coordinator_.GroupPrefixIndex(1).Contains(pool_, Key(useful, 1)));
    REQUIRE(coordinator_.Host().ContainsHostCachedBlock(Key(useful, 1)));
    HoldFreeCapacity(host_pool_, 0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = 3}};
    const auto allocation = coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);
    REQUIRE(allocation.stats.allocated == 3u);
    const auto after = coordinator_.Prober().ProbePromptPrefix(prompt);
    const auto hit_after = std::max(after.device.num_common_tokens, after.host.num_common_tokens);
    const auto kv_after = std::max(after.device.kv_tokens, after.host.kv_tokens);
    CHECK(kv_after == 16);
    CHECK(hit_after == 16);
    CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(older, 1)));
    for (const auto group : state_group_ids_) {
        CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(useful, group)));
    }
    CHECK(coordinator_.Evictor().HostEvictions().superseded.blocks == 0u);
    CHECK(coordinator_.Evictor().HostEvictions().lru.blocks == 3u);
}

// The Device's KV with the Host's checkpoint is no duplicate (the Device
// alone cannot resume there) and nothing supersedes it: it is Host-only
// cache, and the older Host-only session goes first. The Host checkpoint
// still resumes on the Device's KV.
TEST_CASE_METHOD(scheduler_test::Prepared<HostSegmentPlanTest>,
                 "HostSegmentPlanTest.DeviceKvWithHostCheckpointIsNotADuplicate") {
    const std::vector<std::int32_t> older = MakeTokens(16, 100);
    WriteBack(older);
    const std::vector<std::string> older_hashes = hashes_;
    const std::string checkpoint = CheckpointOnHost(1, {1, 2, 3}, /*device_keeps_checkpoint=*/false);
    const std::vector<std::string> checkpoint_pages = hashes_;
    REQUIRE(coordinator_.Store().DeviceBoundaryResidency(Key(checkpoint, 0), /*tail_tokens=*/0) ==
            CacheStore::BoundaryResidency::kPartial);
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = 3}};
    const HostCache::HostAllocationBatch batch =
        coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);

    CHECK(batch.stats.allocated == 3u);
    for (std::uint32_t group = 1; group <= 3; ++group) {
        {
            INFO("group " << group);
            CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(checkpoint, group)));
        }
        {
            INFO("group " << group);
            CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(older_hashes[3], group)));
        }
    }
    {
        INFO("the older session's pages and checkpoints");
        CHECK(coordinator_.Evictor().HostEvictions().lru.blocks == 7u);
    }
    const PrefixProbe probe = coordinator_.Prober().ProbePromptPrefix(
        {.prefix_hashes = checkpoint_pages, .tokens = MakeTokens(16, 1), .max_tokens = 16});
    CHECK(probe.device.full_page_tokens == 16);
    CHECK(probe.host.num_common_tokens == 16);
}

// The Host holds a checkpoint at 16, the older, and a deeper one at 22 on the
// same chain: the page at 16 still serves the deeper checkpoint boundary, so
// only the three checkpoints at 16 leave, and the Host still resumes at 22.
TEST_CASE_METHOD(scheduler_test::Prepared<HostSegmentPlanTest>,
                 "HostSegmentPlanTest.ANestedCheckpointLeavesWithoutItsPages") {
    const std::vector<std::int32_t> tokens = MakeTokens(22);
    WriteBack({tokens.begin(), tokens.begin() + 16});
    const TailPublication tail = *WriteBack(tokens);
    REQUIRE(NodeOf(hashes_[3]).checkpoint_boundaries_in_subtree == (CheckpointBoundaryCounts{0, 2}));
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = 3}};
    const HostCache::HostAllocationBatch batch =
        coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);

    CHECK(batch.stats.allocated == 3u);
    for (std::uint32_t group = 1; group <= 3; ++group) {
        {
            INFO("group " << group);
            CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_[3], group)));
        }
        {
            INFO("group " << group);
            CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(tail.hash.ToString(), group)));
        }
    }
    {
        INFO("the three checkpoints at 16");
        CHECK(coordinator_.Evictor().HostEvictions().lru.blocks == 3u);
    }
    {
        INFO("five pages, the tail block and its checkpoints");
        CHECK(coordinator_.Host().NumHostCachedBlocks() == 9);
    }
    const PrefixProbe probe =
        coordinator_.Prober().ProbePromptPrefix({.prefix_hashes = hashes_, .tokens = tokens, .max_tokens = 22});
    CHECK(probe.host.num_common_tokens == 22);
}

// Two Host-only sessions share their first two pages. The older one's segment
// climbs to its own pages only: the shared pages stay for the newer checkpoint
// boundary.
TEST_CASE_METHOD(scheduler_test::Prepared<HostSegmentPlanTest>,
                 "HostSegmentPlanTest.ALeafHostSegmentStopsBelowPagesAnotherCheckpointShares") {
    const std::vector<std::int32_t> a = MakeTokens(18);
    std::vector<std::int32_t> b = MakeTokens(18, 100);
    std::copy_n(a.begin(), 2 * kP, b.begin());
    const TailPublication a_tail = *WriteBack(a);
    const std::vector<std::string> a_hashes = hashes_;
    const TailPublication b_tail = *WriteBack(b);
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const CacheEvictor::HostEvictionStats before = coordinator_.Evictor().HostEvictions();
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = 3}};
    const HostCache::HostAllocationBatch batch =
        coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);

    CHECK(batch.stats.allocated == 3u);
    for (std::uint32_t group = 0; group < 4; ++group) {
        {
            INFO("group " << group);
            CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(a_tail.hash.ToString(), group)));
        }
        {
            INFO("group " << group);
            CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(b_tail.hash.ToString(), group)));
        }
    }
    for (std::size_t page = 0; page < 4; ++page) {
        {
            INFO("page " << page);
            CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(a_hashes[page], 0)) == (page < 2));
        }
        {
            INFO("page " << page);
            CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_[page], 0)));
        }
    }
    // A's last two pages, and its tail block and three checkpoints.
    CHECK(coordinator_.Evictor().HostEvictions().lru.blocks - before.lru.blocks == 6u);
}

// The same sessions, and a demand both checkpoint boundaries must fund in one
// plan: once the older checkpoint boundary is taken, the newer one is the last
// Host checkpoint boundary under the shared pages, so its segment climbs to the
// root and the Host is left empty.
TEST_CASE_METHOD(scheduler_test::Prepared<HostSegmentPlanTest>,
                 "HostSegmentPlanTest.SharedHostPagesLeaveWithTheLastCheckpointUnderThem") {
    const std::vector<std::int32_t> a = MakeTokens(18);
    std::vector<std::int32_t> b = MakeTokens(18, 100);
    std::copy_n(a.begin(), 2 * kP, b.begin());
    WriteBack(a);
    WriteBack(b);
    REQUIRE(coordinator_.Host().NumHostCachedBlocks() == 14);
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const std::vector<std::uint32_t> groups{1, 2, 3, 1, 2, 3};
    const std::vector<std::int32_t> buckets(groups.size(), 0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = 6}};
    const HostCache::HostAllocationBatch batch = coordinator_.Host().AcquireHostSegments(groups, buckets, segments);

    CHECK(batch.stats.allocated == 6u);
    CHECK(coordinator_.Host().NumHostCachedBlocks() == 0);
    CHECK(Tree().Size() == 0u);
    {
        INFO("every Host entry");
        CHECK(coordinator_.Evictor().HostEvictions().lru.blocks == 14u);
    }
}

// A dead entry (a checkpoint boundary missing a State group's checkpoint) goes
// first but frees two parents of the three needed; the Host-only checkpoint
// boundary after it frees three. The restore pass returns the dead entry: the
// checkpoint boundary alone suffices.
TEST_CASE_METHOD(scheduler_test::Prepared<HostSegmentPlanTest>,
                 "HostSegmentPlanTest.TheRestorePassReturnsUnneededVictims") {
    const std::string partial = CheckpointOnHost(100, {1, 2}, /*device_keeps_checkpoint=*/false);
    const std::string whole = CheckpointOnHost(200, {1, 2, 3}, /*device_keeps_checkpoint=*/false);
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = 3}};
    const HostCache::HostAllocationBatch batch =
        coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);

    CHECK(batch.stats.allocated == 3u);
    for (std::uint32_t group = 1; group <= 3; ++group) {
        {
            INFO("group " << group);
            CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(whole, group)));
        }
        {
            INFO("group " << group);
            CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(partial, group)) == (group <= 2));
        }
    }
    CHECK(coordinator_.Evictor().HostEvictions().lru.blocks == 3u);
    CHECK(coordinator_.Evictor().HostEvictions().dead_entry.blocks == 0u);
}

// A load pins the older session's tail KV, not its State. Reclaim that
// checkpoint alone, retaining both sessions' history and the newer State.
TEST_CASE_METHOD(scheduler_test::Prepared<HostSegmentPlanTest>,
                 "HostSegmentPlanTest.PinnedHistoryKeepsPagesWhileUnusedStateLeaves") {
    const TailPublication a_tail = *WriteBack(MakeTokens(18));
    const std::vector<std::string> a_hashes = hashes_;
    const TailPublication b_tail = *WriteBack(MakeTokens(18, 100));
    const CacheBlockRef load = coordinator_.Store().AcquireHostCachedBlock(Key(a_tail.hash.ToString(), 0));
    REQUIRE(static_cast<bool>(load));
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const CacheEvictor::HostEvictionStats before = coordinator_.Evictor().HostEvictions();
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = 3}};
    const HostCache::HostAllocationBatch batch =
        coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);

    CHECK(batch.stats.allocated == 3u);
    for (std::uint32_t group = 0; group < 4; ++group) {
        {
            INFO("group " << group);
            CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(a_tail.hash.ToString(), group)) == (group == 0));
        }
        {
            INFO("group " << group);
            CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(b_tail.hash.ToString(), group)));
        }
    }
    for (std::size_t page = 0; page < 4; ++page) {
        {
            INFO("page " << page);
            CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(a_hashes[page], 0)));
        }
        {
            INFO("page " << page);
            CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_[page], 0)));
        }
    }
    CHECK(coordinator_.Evictor().HostEvictions().lru.blocks - before.lru.blocks == 3u);
    const auto newer_probe = coordinator_.Prober().ProbePromptPrefix(
        {.prefix_hashes = hashes_, .tokens = MakeTokens(18, 100), .max_tokens = 18});
    CHECK(newer_probe.host.num_common_tokens == 18);
}

// A load pins the older session's second page: its segment climbs no higher
// than the page under it and leaves without the two pages it cannot take.
TEST_CASE_METHOD(scheduler_test::Prepared<HostSegmentPlanTest>, "HostSegmentPlanTest.TheClimbStopsBelowAPageInUse") {
    const TailPublication a_tail = *WriteBack(MakeTokens(18));
    const std::vector<std::string> a_hashes = hashes_;
    const TailPublication b_tail = *WriteBack(MakeTokens(18, 100));
    const CacheBlockRef load = coordinator_.Store().AcquireHostCachedBlock(Key(a_hashes[1], 0));
    REQUIRE(static_cast<bool>(load));
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const CacheEvictor::HostEvictionStats before = coordinator_.Evictor().HostEvictions();
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = 3}};
    const HostCache::HostAllocationBatch batch =
        coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);

    CHECK(batch.stats.allocated == 3u);
    for (std::uint32_t group = 0; group < 4; ++group) {
        {
            INFO("group " << group);
            CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(a_tail.hash.ToString(), group)));
        }
        {
            INFO("group " << group);
            CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(b_tail.hash.ToString(), group)));
        }
    }
    for (std::size_t page = 0; page < 4; ++page) {
        {
            INFO("page " << page);
            CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(a_hashes[page], 0)) == (page < 2));
        }
    }
    // A's last two pages, and its tail block and three checkpoints.
    CHECK(coordinator_.Evictor().HostEvictions().lru.blocks - before.lru.blocks == 6u);
}

// Three segments of three, three and twelve State blocks against three
// Host-only checkpoint boundaries of three checkpoints each: the last segment
// cannot be funded and goes whole, and the restore pass returns the checkpoint
// boundary taken only for it.
TEST_CASE_METHOD(scheduler_test::Prepared<HostSegmentPlanTest>, "HostSegmentPlanTest.ADroppedSegmentEvictsNothing") {
    const std::array checkpoint_hashes{CheckpointOnHost(100, {1, 2, 3}, /*device_keeps_checkpoint=*/false),
                                       CheckpointOnHost(200, {1, 2, 3}, /*device_keeps_checkpoint=*/false),
                                       CheckpointOnHost(300, {1, 2, 3}, /*device_keeps_checkpoint=*/false)};
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const CacheEvictor::HostEvictionStats before = coordinator_.Evictor().HostEvictions();
    std::vector<std::uint32_t> groups;
    for (std::int32_t copy = 0; copy < 6; ++copy) {
        groups.insert(groups.end(), {1, 2, 3});
    }
    const std::vector<std::int32_t> buckets(groups.size(), 0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = 3},
                              HostSegmentRows{.first_row = 3, .past_end_row = 6},
                              HostSegmentRows{.first_row = 6, .past_end_row = 18}};
    const HostCache::HostAllocationBatch batch = coordinator_.Host().AcquireHostSegments(groups, buckets, segments);

    CHECK(batch.stats.allocated == 6u);
    CHECK(batch.stats.unallocated == 12u);
    for (std::size_t row = 0; row < groups.size(); ++row) {
        {
            INFO("row " << row);
            CHECK(static_cast<bool>(batch.blocks[row]) == (row < 6));
        }
    }
    for (std::uint32_t group = 1; group <= 3; ++group) {
        {
            INFO("group " << group);
            CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(checkpoint_hashes[0], group)));
        }
        {
            INFO("group " << group);
            CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(checkpoint_hashes[1], group)));
        }
        {
            INFO("group " << group);
            CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(checkpoint_hashes[2], group)));
        }
    }
    // The first two checkpoint boundaries' three checkpoints each.
    CHECK(coordinator_.Evictor().HostEvictions().lru.blocks - before.lru.blocks == 6u);
}

// The oldest checkpoint boundary, X, has only its checkpoints on the Host, over
// the Device's KV; three newer Host checkpoint boundaries Y hang under it, each
// two pages and its checkpoints. Segments of three and twelve State blocks: the
// second cannot be funded and is dropped after every checkpoint boundary was
// taken. X's checkpoints are no Host page, so each Y continues the Device's
// prefix without them: the restore pass returns every Y, and X alone funds the
// first segment.
TEST_CASE_METHOD(scheduler_test::Prepared<HostSegmentPlanTest>,
                 "HostSegmentPlanTest.ADroppedSegmentCostsNoSessionUnderCheckpointsOverTheDevicesKv") {
    const std::string x = CheckpointOnHost(1, {1, 2, 3}, /*device_keeps_checkpoint=*/false);
    std::vector<std::vector<std::string>> branches;
    for (const std::int32_t start : {500, 600, 700}) {
        std::vector<std::int32_t> tokens = MakeTokens(4 * kP, 1);
        const std::vector<std::int32_t> branch = MakeTokens(2 * kP, start);
        tokens.insert(tokens.end(), branch.begin(), branch.end());
        std::vector<BlockTable> tables(4);
        PublishFinal(tables, tokens);
        coordinator_.Free(tables);
        StoreOnHost(Key(hashes_[4], 0));
        for (std::uint32_t group = 0; group < 4; ++group) {
            StoreOnHost(Key(hashes_[5], group));
        }
        // The other State groups' go along.
        EvictOnDevice(Key(hashes_[5], 1));
        EvictOnDevice(Key(hashes_[5], 0));
        EvictOnDevice(Key(hashes_[4], 0));
        branches.push_back({hashes_[4], hashes_[5]});
    }
    REQUIRE(NodeOf(x).checkpoint_boundaries_in_subtree == (CheckpointBoundaryCounts{0, 4}));
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    std::vector<std::uint32_t> groups;
    for (std::int32_t copy = 0; copy < 5; ++copy) {
        groups.insert(groups.end(), {1, 2, 3});
    }
    const std::vector<std::int32_t> buckets(groups.size(), 0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = 3},
                              HostSegmentRows{.first_row = 3, .past_end_row = 15}};
    const HostCache::HostAllocationBatch batch = coordinator_.Host().AcquireHostSegments(groups, buckets, segments);

    CHECK(batch.stats.allocated == 3u);
    CHECK(batch.stats.unallocated == 12u);
    for (std::uint32_t group = 1; group <= 3; ++group) {
        {
            INFO("group " << group);
            CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(x, group)));
        }
    }
    {
        INFO("X's three checkpoints");
        CHECK(coordinator_.Evictor().HostEvictions().lru.blocks == 3u);
    }
    for (const std::vector<std::string>& branch : branches) {
        CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(branch[0], 0)));
        for (std::uint32_t group = 0; group < 4; ++group) {
            {
                INFO("group " << group);
                CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(branch[1], group)));
            }
        }
    }
}

// X's checkpoints are on the Host over the Device's KV, and the page under X is
// on the Host without a checkpoint boundary: a dead entry, taken first, then X,
// a leaf checkpoint boundary. X's checkpoints alone fund the segment and its
// page stays on the Device, so the restore pass returns the page under it.
TEST_CASE_METHOD(scheduler_test::Prepared<HostSegmentPlanTest>,
                 "HostSegmentPlanTest.APageUnderCheckpointsOverTheDevicesKvReturnsWithoutThem") {
    const std::string x = CheckpointOnHost(1, {1, 2, 3}, /*device_keeps_checkpoint=*/false);
    std::vector<BlockTable> tables(4);
    PublishFinal(tables, MakeTokens(5 * kP, 1));
    coordinator_.Free(tables);
    const std::string page = hashes_[4];
    StoreOnHost(Key(page, 0));
    // The other State groups' go along.
    EvictOnDevice(Key(page, 1));
    EvictOnDevice(Key(page, 0));
    REQUIRE(NodeOf(page).parent == &NodeOf(x));
    REQUIRE(NodeOf(x).checkpoint_boundaries_in_subtree == (CheckpointBoundaryCounts{0, 1}));
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = 3}};
    const HostCache::HostAllocationBatch batch =
        coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);

    CHECK(batch.stats.allocated == 3u);
    CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(page, 0)));
    for (std::uint32_t group = 1; group <= 3; ++group) {
        {
            INFO("group " << group);
            CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(x, group)));
        }
    }
    CHECK(coordinator_.Evictor().HostEvictions().dead_entry.blocks == 0u);
    {
        INFO("X's three checkpoints");
        CHECK(coordinator_.Evictor().HostEvictions().lru.blocks == 3u);
    }
}

// Session A's tail was written to the Host, and its Device copy then lost all
// but one checkpoint, still pinned when the tail's KV left. That Device
// checkpoint boundary is A's own, not a deeper one: A's Host checkpoint
// boundary is Host-only cache, and the older Host-only session goes first.
TEST_CASE_METHOD(scheduler_test::Prepared<HostSegmentPlanTest>,
                 "HostSegmentPlanTest.AHostTailIsNotSupersededByItsOwnDeviceCheckpoint") {
    const TailPublication older = *WriteBack(MakeTokens(18, 100));
    std::vector<BlockTable> tables(4);
    const TailPublication tail = *PublishFinal(tables, MakeTokens(18));
    coordinator_.Free(tables);
    for (std::uint32_t group = 0; group < 4; ++group) {
        StoreOnHost(Key(tail.hash.ToString(), group));
    }
    {
        const CacheBlockRef pinned = coordinator_.AcquireDeviceCachedBlock(Key(tail.hash.ToString(), 2));
        EvictOnDevice(Key(tail.hash.ToString(), 0));
    }
    REQUIRE(NodeOf(tail.hash.ToString()).HasCheckpoint(kDevice));
    REQUIRE(coordinator_.Store().DeviceBoundaryResidency(Key(tail.hash.ToString(), 0), tail.tail_tokens) ==
            CacheStore::BoundaryResidency::kPartial);
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = 3}};
    const HostCache::HostAllocationBatch batch =
        coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);

    CHECK(batch.stats.allocated == 3u);
    for (std::uint32_t group = 0; group < 4; ++group) {
        {
            INFO("group " << group);
            CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(tail.hash.ToString(), group)));
        }
        {
            INFO("group " << group);
            CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(older.hash.ToString(), group)));
        }
    }
    CHECK(coordinator_.Evictor().HostEvictions().superseded.blocks == 0u);
}

// Session A's checkpoint boundary at 18 is a Host tail; the Device then holds
// A's pages and a checkpoint boundary at 16, on the tail's page but shallower
// than the tail. Nothing deeper than 18 is on the Device, so A's checkpoint
// boundary is Host-only cache, and the older Host-only session goes first.
TEST_CASE_METHOD(scheduler_test::Prepared<HostSegmentPlanTest>,
                 "HostSegmentPlanTest.AShallowerDeviceCheckpointDoesNotSupersedeATail") {
    const TailPublication older = *WriteBack(MakeTokens(18, 100));
    const std::vector<std::string> older_hashes = hashes_;
    const TailPublication tail = *WriteBack(MakeTokens(18));
    std::vector<BlockTable> tables(4);
    PublishFinal(tables, MakeTokens(16));
    coordinator_.Free(tables);
    REQUIRE(NodeOf(hashes_[3]).HasCheckpoint(kDevice));
    REQUIRE(NodeOf(tail.hash.ToString()).parent == &NodeOf(hashes_[3]));
    REQUIRE_FALSE(NodeOf(tail.hash.ToString()).HasCheckpoint(kDevice));
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = 3}};
    const HostCache::HostAllocationBatch batch =
        coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);

    CHECK(batch.stats.allocated == 3u);
    for (std::uint32_t group = 0; group < 4; ++group) {
        {
            INFO("group " << group);
            CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(tail.hash.ToString(), group)));
        }
        {
            INFO("group " << group);
            CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(older.hash.ToString(), group)));
        }
    }
    for (std::size_t page = 0; page < 4; ++page) {
        {
            INFO("page " << page);
            CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_[page], 0)));
        }
        {
            INFO("page " << page);
            CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(older_hashes[page], 0)));
        }
    }
    CHECK(coordinator_.Evictor().HostEvictions().superseded.blocks == 0u);
    // The older session's four pages, and its tail block and three checkpoints.
    CHECK(coordinator_.Evictor().HostEvictions().lru.blocks == 8u);
}

// ---------------------------------------------------------------------------
// Host placement per segment under KV parallelism: the fixture's Full group
// dealt over two shards, a block's bucket its slot % 2. A row is fitted and
// placed in its Device block's bucket only, so a victim that frees room in
// another bucket funds nothing.
// ---------------------------------------------------------------------------
class ShardedHostSegmentPlanTest : public HostSegmentPlanTest {
protected:
    ShardedHostSegmentPlanTest() : HostSegmentPlanTest(/*full_shard_count=*/2) {}
};

// The Host holds one page P of a session in bucket 0, its parent's bucket-1
// slots held and its other bucket-0 slot free; every other Host parent is
// held. Two segments of Full rows: one row in bucket 0, then a row in bucket 0
// and one in bucket 1. Bucket 0 can place both bucket-0 rows (the free slot,
// and P's once P, the only victim, is evicted), but bucket 1 cannot place the
// other row: the second segment is dropped whole, the restore pass returns P,
// and the first segment takes the free slot. Nothing leaves the Host. Segments
// are dropped from the back, so with the two-bucket segment first both go.
TEST_CASE_METHOD(scheduler_test::Prepared<ShardedHostSegmentPlanTest>,
                 "ShardedHostSegmentPlanTest.ABucketTheHostCannotFillDropsItsSegmentWhole") {
    std::vector<BlockTable> tables(4);
    PublishFinal(tables, MakeTokens(4 * kP));
    coordinator_.Free(tables);
    CacheBlockRef page = host_pool_.AcquireBlocksInBuckets(0, std::array<std::int32_t, 1>{0}).front();
    coordinator_.Host().CacheHostBlock(page, Key(hashes_[0], 0), std::nullopt);
    page.reset();
    for (CacheBlockRef& block : host_pool_.AcquireBlocksInBuckets(0, std::array<std::int32_t, 2>{1, 1})) {
        held_.push_back(std::move(block));
    }
    for (CacheBlockRef& block : host_pool_.AcquireBlocks(1, host_pool_.NumEmptyLcmBlocks())) {
        held_.push_back(std::move(block));
    }
    REQUIRE(host_pool_.FreeSlotsByBucket(0)[0] == 1);
    REQUIRE(host_pool_.FreeSlotsByBucket(0)[1] == 0);
    REQUIRE(host_pool_.NumEmptyLcmBlocks() == 0);
    const std::vector<std::uint32_t> groups{0, 0, 0};
    for (const bool two_bucket_segment_first : {false, true}) {
        INFO(two_bucket_segment_first);
        const std::vector<std::int32_t> buckets =
            two_bucket_segment_first ? std::vector<std::int32_t>{0, 1, 0} : std::vector<std::int32_t>{0, 0, 1};
        const std::size_t first_segment_rows = two_bucket_segment_first ? 2 : 1;
        const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = first_segment_rows},
                                  HostSegmentRows{.first_row = first_segment_rows, .past_end_row = 3}};
        const HostCache::HostAllocationBatch batch = coordinator_.Host().AcquireHostSegments(groups, buckets, segments);

        CHECK(batch.stats.allocated == (two_bucket_segment_first ? 0u : 1u));
        CHECK(static_cast<bool>(batch.blocks[0]) == !two_bucket_segment_first);
        CHECK_FALSE(static_cast<bool>(batch.blocks[1]));
        CHECK_FALSE(static_cast<bool>(batch.blocks[2]));
        if (batch.blocks[0]) {
            CHECK(coordinator_.Allocator(0).BucketOf(batch.blocks[0]->Location()) == 0);
        }
        CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_[0], 0)));
        for (const auto reason :
             {&CacheEvictor::HostEvictionStats::lru, &CacheEvictor::HostEvictionStats::duplicate,
              &CacheEvictor::HostEvictionStats::superseded, &CacheEvictor::HostEvictionStats::dead_entry,
              &CacheEvictor::HostEvictionStats::tail_cap, &CacheEvictor::HostEvictionStats::flush,
              &CacheEvictor::HostEvictionStats::duplicate_kv, &CacheEvictor::HostEvictionStats::clean}) {
            CHECK((coordinator_.Evictor().HostEvictions().*reason).blocks == 0u);
        }
    }
}

// The oldest victim X, a page no Host checkpoint boundary is under (dead), sits
// in bucket 0 beside held blocks and frees a bucket-0 slot only; the newer
// Host-only checkpoint boundary Y frees its three State parents. One Full row
// in bucket 1 takes X, which does not fit it, then Y, which does; the restore
// pass returns X, and the row lands in a parent Y emptied, in bucket 1. The
// bucket-wise TheRestorePassReturnsUnneededVictims.
TEST_CASE_METHOD(scheduler_test::Prepared<ShardedHostSegmentPlanTest>,
                 "ShardedHostSegmentPlanTest.AVictimInTheWrongBucketIsReturned") {
    std::vector<BlockTable> tables(4);
    PublishFinal(tables, MakeTokens(4 * kP));
    coordinator_.Free(tables);
    const std::string x = hashes_[0];
    CacheBlockRef page = host_pool_.AcquireBlocksInBuckets(0, std::array<std::int32_t, 1>{0}).front();
    coordinator_.Host().CacheHostBlock(page, Key(x, 0), std::nullopt);
    page.reset();
    const std::string y = CheckpointOnHost(200, state_group_ids_, /*device_keeps_checkpoint=*/false);
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const std::vector<std::uint32_t> groups{0};
    const std::vector<std::int32_t> buckets{1};
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = 1}};
    const HostCache::HostAllocationBatch batch = coordinator_.Host().AcquireHostSegments(groups, buckets, segments);

    CHECK(batch.stats.allocated == 1u);
    REQUIRE(static_cast<bool>(batch.blocks[0]));
    CHECK(coordinator_.Allocator(0).BucketOf(batch.blocks[0]->Location()) == 1);
    CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(x, 0)));
    for (std::uint32_t group = 1; group <= 3; ++group) {
        {
            INFO("group " << group);
            CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(y, group)));
        }
    }
    CHECK(coordinator_.Evictor().HostEvictions().lru.blocks == 3u);
    CHECK(coordinator_.Evictor().HostEvictions().dead_entry.blocks == 0u);
}

// A Host suffix loads into Device blocks of its Host blocks' buckets, and an
// admission evicts for those buckets. A KV-only coordinator (one Full group,
// four blocks per parent, two shards: MLA or DSA under KV parallelism); with
// State groups any Device segment frees whole State parents, which serve every
// bucket. Session s resumes at its two Device pages and its third page from the
// Host, in bucket 1, and grows one block. The Device's first parent holds s's
// pages, a bucket-0 hole and a held block, its second a's page in bucket 0 and
// b's in bucket 1 beside held blocks, a older than b. a goes first and frees no
// bucket-1 slot, then b, and the restore pass returns a: only b is evicted and
// recorded, and the load's two ends share bucket 1.
TEST_CASE("ShardedSegmentEvictionTest.ADeviceBucketShortageEvictsOnlyWhatFundsTheBucket") {
    constexpr std::int32_t kP = 4;
    BlockPool pool(/*num_lcm_blocks=*/2, {4});
    BlockPool host_pool(/*num_lcm_blocks=*/1, {4});
    CacheCoordinator coordinator = MakeCoordinator(
        std::vector<CacheGroupSpec>{
            {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = kP, .shard_count = 2}},
        kP, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
    const std::vector<std::int32_t> s = MakeTokens(3 * kP + 1);
    std::vector<std::vector<std::int32_t>> pages;
    for (std::int32_t page = 0; page < 3; ++page) {
        pages.emplace_back(s.begin() + page * kP, s.begin() + (page + 1) * kP);
    }
    const std::vector<std::string> s_hashes = ContentHashes(pages);
    const std::vector<std::string> a_and_b{ContentHashes({MakeTokens(kP, 100)})[0],
                                           ContentHashes({MakeTokens(kP, 200)})[0]};
    std::vector<BlockTable> tables(1);
    REQUIRE(AdmitForTest(coordinator, tables, 3 * kP));
    CacheCompletedBlocksForTest(coordinator, tables, s_hashes, CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                /*first_new_prefix_page=*/0, /*num_computed_tokens=*/3 * kP,
                                CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                /*publish_state=*/false);
    coordinator.Free(tables);
    // s's third page leaves the Device for the Host's bucket 1.
    CacheBlockRef host_page = host_pool.AcquireBlocksInBuckets(0, std::array<std::int32_t, 1>{1}).front();
    coordinator.Host().CacheHostBlock(host_page, Key(s_hashes[2], 0), std::nullopt);
    host_page.reset();
    const std::optional<CacheBlockLocation> third_page =
        CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, 0, Key(s_hashes[2], 0));
    REQUIRE((third_page && CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, 0, *third_page)));
    // The first parent's two free slots are held while a and b take the
    // second parent's; the slot beside each in its bucket is held after it.
    std::vector<CacheBlockRef> held = pool.AcquireBlocksInBuckets(0, std::array<std::int32_t, 2>{0, 1});
    for (std::int32_t session = 0; session < 2; ++session) {
        REQUIRE(AdmitForTest(coordinator, tables, kP));
        CacheCompletedBlocksForTest(coordinator, tables, std::span<const std::string>(a_and_b).subspan(session, 1),
                                    CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                    /*first_new_prefix_page=*/0, /*num_computed_tokens=*/kP,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/false);
        coordinator.Free(tables);
        held.push_back(pool.AcquireBlocksInBuckets(0, std::array<std::int32_t, 1>{session}).front());
    }
    held[0].reset();
    REQUIRE(pool.FreeSlotsByBucket(0)[0] == 1);
    REQUIRE(pool.FreeSlotsByBucket(0)[1] == 0);
    REQUIRE(pool.NumEmptyLcmBlocks() == 0);
    for (std::int32_t session = 0; session < 2; ++session) {
        const std::optional<CacheBlockLocation> location =
            CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, 0, Key(a_and_b[session], 0));
        REQUIRE(location.has_value());
        {
            INFO("a in bucket 0, b in bucket 1");
            REQUIRE(coordinator.Allocator(0).BucketOf(*location) == session);
        }
    }
    const PromptPrefix prompt{.prefix_hashes = s_hashes, .tokens = s, .max_tokens = 3 * kP};
    const std::uint64_t evicted_before = coordinator.DeviceEvictions().admission.blocks;

    const std::optional<AdmissionResult> admitted = AdmitForTest(
        coordinator, tables, coordinator.Prober().ProbePromptPrefix(prompt), GroupDemand{.extent = DenseGrowth{1}});
    REQUIRE(admitted);
    REQUIRE(admitted->load_pairs.size() == 1u);
    CHECK(coordinator.Allocator(0).BucketOf(admitted->load_pairs[0].source->Location()) == 1);
    CHECK(coordinator.Allocator(0).BucketOf(admitted->load_pairs[0].destination->Location()) == 1);
    CHECK(coordinator.GroupPrefixIndex(0).Contains(pool, Key(a_and_b[0], 0)));
    CHECK_FALSE(coordinator.GroupPrefixIndex(0).Contains(pool, Key(a_and_b[1], 0)));
    CHECK(coordinator.DeviceEvictions().admission.blocks - evicted_before == 1u);
    std::vector<CacheEvictor::EvictedSegment> segments = coordinator.TakeEvictedSegments();
    REQUIRE(segments.size() == 1u);
    REQUIRE(segments[0].members.size() == 1u);
    CHECK(segments[0].members[0].key == Key(a_and_b[1], 0));
    coordinator.Host().SettleEvictedSegment(std::move(segments[0]), /*placed_on_host=*/false);
    coordinator.Free(tables);
}

// As above, but a live request holds b: no victim funds bucket 1, so the
// admission waits -- nothing is evicted or recorded, and no Host entry stays
// pinned -- until the request lets go, when the same admission evicts b.
TEST_CASE("ShardedSegmentEvictionTest.ADeviceBucketThatCannotBeFundedMakesTheAdmissionWait") {
    constexpr std::int32_t kP = 4;
    BlockPool pool(/*num_lcm_blocks=*/2, {4});
    BlockPool host_pool(/*num_lcm_blocks=*/1, {4});
    CacheCoordinator coordinator = MakeCoordinator(
        std::vector<CacheGroupSpec>{
            {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = kP, .shard_count = 2}},
        kP, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
    const std::vector<std::int32_t> s = MakeTokens(3 * kP + 1);
    std::vector<std::vector<std::int32_t>> pages;
    for (std::int32_t page = 0; page < 3; ++page) {
        pages.emplace_back(s.begin() + page * kP, s.begin() + (page + 1) * kP);
    }
    const std::vector<std::string> s_hashes = ContentHashes(pages);
    const std::vector<std::string> a_and_b{ContentHashes({MakeTokens(kP, 100)})[0],
                                           ContentHashes({MakeTokens(kP, 200)})[0]};
    std::vector<BlockTable> tables(1);
    REQUIRE(AdmitForTest(coordinator, tables, 3 * kP));
    CacheCompletedBlocksForTest(coordinator, tables, s_hashes, CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                /*first_new_prefix_page=*/0, /*num_computed_tokens=*/3 * kP,
                                CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                /*publish_state=*/false);
    coordinator.Free(tables);
    // s's third page leaves the Device for the Host's bucket 1.
    CacheBlockRef host_page = host_pool.AcquireBlocksInBuckets(0, std::array<std::int32_t, 1>{1}).front();
    coordinator.Host().CacheHostBlock(host_page, Key(s_hashes[2], 0), std::nullopt);
    host_page.reset();
    const std::optional<CacheBlockLocation> third_page =
        CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, 0, Key(s_hashes[2], 0));
    REQUIRE((third_page && CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, 0, *third_page)));
    // The first parent's two free slots are held while a and b take the
    // second parent's; the slot beside each in its bucket is held after it.
    std::vector<CacheBlockRef> held = pool.AcquireBlocksInBuckets(0, std::array<std::int32_t, 2>{0, 1});
    for (std::int32_t session = 0; session < 2; ++session) {
        REQUIRE(AdmitForTest(coordinator, tables, kP));
        CacheCompletedBlocksForTest(coordinator, tables, std::span<const std::string>(a_and_b).subspan(session, 1),
                                    CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                    /*first_new_prefix_page=*/0, /*num_computed_tokens=*/kP,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/false);
        coordinator.Free(tables);
        held.push_back(pool.AcquireBlocksInBuckets(0, std::array<std::int32_t, 1>{session}).front());
    }
    held[0].reset();
    REQUIRE(pool.FreeSlotsByBucket(0)[0] == 1);
    REQUIRE(pool.FreeSlotsByBucket(0)[1] == 0);
    REQUIRE(pool.NumEmptyLcmBlocks() == 0);
    for (std::int32_t session = 0; session < 2; ++session) {
        const std::optional<CacheBlockLocation> location =
            CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, 0, Key(a_and_b[session], 0));
        REQUIRE(location.has_value());
        {
            INFO("a in bucket 0, b in bucket 1");
            REQUIRE(coordinator.Allocator(0).BucketOf(*location) == session);
        }
    }
    const PromptPrefix prompt{.prefix_hashes = s_hashes, .tokens = s, .max_tokens = 3 * kP};
    const std::uint64_t evicted_before = coordinator.DeviceEvictions().admission.blocks;
    CacheBlockRef reader = coordinator.GroupPrefixIndex(0).Find(pool, Key(a_and_b[1], 0));
    REQUIRE(static_cast<bool>(reader));
    CHECK_FALSE(AdmitForTest(coordinator, tables, coordinator.Prober().ProbePromptPrefix(prompt),
                             GroupDemand{.extent = DenseGrowth{1}}));
    CHECK(coordinator.DeviceEvictions().admission.blocks == evicted_before);
    CHECK(coordinator.TakeEvictedSegments().empty());
    CHECK(coordinator.GroupPrefixIndex(0).Contains(pool, Key(a_and_b[0], 0)));
    CHECK(coordinator.GroupPrefixIndex(0).Contains(pool, Key(a_and_b[1], 0)));
    CHECK(coordinator.Host().NumPinnedHostCachedBlocks() == 0);

    reader.reset();
    const std::optional<AdmissionResult> admitted = AdmitForTest(
        coordinator, tables, coordinator.Prober().ProbePromptPrefix(prompt), GroupDemand{.extent = DenseGrowth{1}});
    REQUIRE(admitted);
    REQUIRE(admitted->load_pairs.size() == 1u);
    CHECK(coordinator.Allocator(0).BucketOf(admitted->load_pairs[0].source->Location()) ==
          coordinator.Allocator(0).BucketOf(admitted->load_pairs[0].destination->Location()));
    CHECK(coordinator.GroupPrefixIndex(0).Contains(pool, Key(a_and_b[0], 0)));
    CHECK_FALSE(coordinator.GroupPrefixIndex(0).Contains(pool, Key(a_and_b[1], 0)));
    for (CacheEvictor::EvictedSegment& segment : coordinator.TakeEvictedSegments()) {
        coordinator.Host().SettleEvictedSegment(std::move(segment), /*placed_on_host=*/false);
    }
    coordinator.Free(tables);
}

// The batch-greedy starvation of #2593 (placing a batch block by block, an
// earlier block can take the room a later one needs), without State groups:
// a pinned entry P and C share group 0's parent, V fills group 1's.
// Group 0's segment first takes nothing group 1's needs: one joint fit
// evicts V for group 1 and C for group 0, and both segments are placed.
TEST_CASE("HostSegmentPlanWithoutStateTest.LaterSegmentNotStarvedByAnEarlierOne") {
    BlockPool pool(/*num_lcm_blocks=*/4, {2, 1});
    BlockPool host_pool(/*num_lcm_blocks=*/2, {2, 1});
    CacheCoordinator coordinator = MakeCoordinator(
        std::vector<CacheGroupSpec>{
            {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2},
            {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 4}},
        /*prefix_granularity=*/4, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
        /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
        /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
    // V first, the oldest; P stays pinned by the reference kept here.
    CacheBlockRef v = host_pool.AcquireBlock(1);
    coordinator.Host().CacheHostBlock(v, Key("v", 1), std::nullopt);
    v.reset();
    CacheBlockRef pinned = host_pool.AcquireBlock(0);
    coordinator.Host().CacheHostBlock(pinned, Key("p", 0), std::nullopt);
    CacheBlockRef c = host_pool.AcquireBlock(0);
    coordinator.Host().CacheHostBlock(c, Key("c", 0), std::nullopt);
    c.reset();
    REQUIRE(host_pool.NumEmptyLcmBlocks() == 0);
    const std::vector<std::uint32_t> groups{0, 1};
    const std::vector<std::int32_t> buckets{0, 0};
    const std::array segments{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 1},
                              HostCache::HostSegmentRows{.first_row = 1, .past_end_row = 2}};
    const HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostSegments(groups, buckets, segments);

    CHECK(batch.stats.allocated == 2u);
    REQUIRE((batch.blocks[0] && batch.blocks[1]));
    CHECK(host_pool.BoundGroup(batch.blocks[0]->Location().lcm_block_id) == 0u);
    CHECK(host_pool.BoundGroup(batch.blocks[1]->Location().lcm_block_id) == 1u);
    CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(Key("v", 1)));
    CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(Key("c", 0)));
    CHECK(coordinator.Host().ContainsHostCachedBlock(Key("p", 0)));
    CHECK(coordinator.Evictor().HostEvictions().lru.blocks == 2u);
}

// The mixed-packing variant of that starvation with a State group, on
// a hand-built pool: group 0's parent holds A and the newer B, the State
// group's parent the oldest checkpoint S. With State groups a page no
// checkpoint resumes is a dead entry, so A and B are taken before S; the
// restore pass then returns B, which the joint fit does not need -- {A, S}
// leave, not {S, A, B}.
TEST_CASE("HostSegmentPlanSmallPoolTest.MixedPackingEvictsNoNewerEntry") {
    BlockPool pool(/*num_lcm_blocks=*/4, {2, 1});
    BlockPool host_pool(/*num_lcm_blocks=*/2, {2, 1});
    CacheCoordinator coordinator = MakeCoordinator(
        std::vector<CacheGroupSpec>{
            {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2},
            {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0}},
        /*prefix_granularity=*/4, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
        /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
    for (const auto& [hash, group] : {std::pair{"s", 1u}, std::pair{"a", 0u}, std::pair{"b", 0u}}) {
        CacheBlockRef block = host_pool.AcquireBlock(group);
        coordinator.Host().CacheHostBlock(block, Key(hash, group), std::nullopt);
    }
    REQUIRE(host_pool.NumEmptyLcmBlocks() == 0);
    const std::vector<std::uint32_t> groups{0, 1};
    const std::vector<std::int32_t> buckets{0, 0};
    const std::array segments{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 2}};
    const HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostSegments(groups, buckets, segments);

    CHECK(batch.stats.allocated == 2u);
    CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(Key("a", 0)));
    CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(Key("s", 1)));
    CHECK(coordinator.Host().ContainsHostCachedBlock(Key("b", 0)));
    {
        INFO("A");
        CHECK(coordinator.Evictor().HostEvictions().dead_entry.blocks == 1u);
    }
    {
        INFO("S");
        CHECK(coordinator.Evictor().HostEvictions().lru.blocks == 1u);
    }
}

// Without State groups a tail serves only while the probe enumerates it: the
// per-prior cap dropped this one while a load pinned its Host block, so the
// block stayed without its hint. It is a dead entry, taken before the older
// Host-only page.
TEST_CASE("HostSegmentPlanWithoutStateTest.ACappedTailIsADeadEntry") {
    constexpr std::int32_t kP = 4;
    BlockPool pool(/*num_lcm_blocks=*/16, {1});
    BlockPool host_pool(/*num_lcm_blocks=*/3, {1});
    CacheCoordinator coordinator = MakeCoordinator(
        std::vector<CacheGroupSpec>{
            {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kP}},
        kP, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> older = ContentHashes({{9, 9, 9, 9}});
    {
        std::vector<BlockTable> tables(1);
        REQUIRE(AdmitForTest(coordinator, tables, kP));
        CacheCompletedBlocksForTest(coordinator, tables, older,
                                    CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                    /*first_new_prefix_page=*/0, /*num_computed_tokens=*/kP,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/false);
        coordinator.Free(tables);
        CacheBlockRef block = host_pool.AcquireBlock(0);
        coordinator.Host().CacheHostBlock(block, Key(older[0], 0), std::nullopt);
    }
    const std::optional<CacheBlockLocation> older_on_device =
        CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, 0, Key(older[0], 0));
    REQUIRE((older_on_device && CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, 0, *older_on_device)));
    // Nine tails of three tokens under one page; the first is copied to the
    // Host and pinned there before the ninth makes the cap drop it.
    const std::vector<std::string> page = ContentHashes({{1, 2, 3, 4}});
    std::vector<TailPublication> tails;
    CacheBlockRef load;
    for (std::int32_t extra = 1; extra <= TailTable::kMaxTailsPerPrior + 1; ++extra) {
        if (extra == TailTable::kMaxTailsPerPrior + 1) {
            CacheBlockRef block = host_pool.AcquireBlock(0);
            coordinator.Host().CacheHostBlock(block, Key(tails[0].hash.ToString(), 0), std::nullopt);
            load = coordinator.Store().AcquireHostCachedBlock(Key(tails[0].hash.ToString(), 0));
        }
        const std::vector<std::int32_t> tail_tokens{1000 * extra, 1000 * extra + 1, 1000 * extra + 2};
        tails.push_back(
            TailPublication{.tail_tokens = 3, .hash = ContentHash{HashPrefixPage(token_span(tail_tokens), page[0])}});
        std::vector<BlockTable> tables(1);
        REQUIRE(AdmitForTest(coordinator, tables, kP + 3));
        coordinator.CacheCompletedBlocks(
            tables,
            RequestProgress{.completed_pages = CompletedPages{.prefix_hashes = page,
                                                              .first_new_prefix_page = 0,
                                                              .tail = tails.back(),
                                                              .boundary_kind = CacheBoundaryKind::kEndpoint},
                            .num_computed_tokens = kP + 3},
            CacheCoordinatorTestAccess::NextAccessEpoch(coordinator));
        coordinator.Free(tables);
    }
    REQUIRE(coordinator.TailCapEvictions() == 1);
    load.reset();
    REQUIRE(coordinator.Host().ContainsHostCachedBlock(Key(tails[0].hash.ToString(), 0)));
    const CacheBlockRef held = host_pool.AcquireBlock(0);
    REQUIRE(host_pool.NumEmptyLcmBlocks() == 0);
    const std::vector<std::uint32_t> groups{0};
    const std::vector<std::int32_t> buckets{0};
    const std::array segments{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 1}};
    const HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostSegments(groups, buckets, segments);

    CHECK(batch.stats.allocated == 1u);
    CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(Key(tails[0].hash.ToString(), 0)));
    CHECK(coordinator.Host().ContainsHostCachedBlock(Key(older[0], 0)));
    CHECK(coordinator.Evictor().HostEvictions().dead_entry.blocks == 1u);
    CHECK(coordinator.Evictor().HostEvictions().lru.blocks == 0u);
}

// The Device holds p and c, the Host p (a duplicate) and g, the suffix that
// continues the Device's p and c. p is a Host leaf, the first victim; g hangs
// under c, a page off the Host, so it does not leave with p.
TEST_CASE("HostSegmentPlanWithoutStateTest.AHostSuffixUnderADevicePageStaysWhenTheLeafAboveItGoes") {
    constexpr std::int32_t kP = 4;
    BlockPool pool(/*num_lcm_blocks=*/8, {1});
    BlockPool host_pool(/*num_lcm_blocks=*/3, {1});
    CacheCoordinator coordinator = MakeCoordinator(
        std::vector<CacheGroupSpec>{
            {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kP}},
        kP, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> hashes = ContentHashes({{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}});
    std::vector<BlockTable> tables(1);
    REQUIRE(AdmitForTest(coordinator, tables, 3 * kP));
    CacheCompletedBlocksForTest(coordinator, tables, hashes, CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                /*first_new_prefix_page=*/0, /*num_computed_tokens=*/3 * kP,
                                CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                /*publish_state=*/false);
    coordinator.Free(tables);
    for (const std::size_t page : {0, 2}) {
        CacheBlockRef block = host_pool.AcquireBlock(0);
        coordinator.Host().CacheHostBlock(block, Key(hashes[page], 0), std::nullopt);
    }
    const std::optional<CacheBlockLocation> g_on_device =
        CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, 0, Key(hashes[2], 0));
    REQUIRE((g_on_device && CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, 0, *g_on_device)));
    const CacheBlockRef held = host_pool.AcquireBlock(0);
    const std::vector<std::uint32_t> groups{0};
    const std::vector<std::int32_t> buckets{0};
    const std::array segments{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 1}};
    const HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostSegments(groups, buckets, segments);

    CHECK(batch.stats.allocated == 1u);
    CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(Key(hashes[0], 0)));
    CHECK(coordinator.Host().ContainsHostCachedBlock(Key(hashes[2], 0)));
    CHECK(coordinator.Evictor().HostEvictions().duplicate.blocks == 1u);
    CHECK(coordinator.Evictor().HostEvictions().duplicate.device_resident == 1u);
}

// Group 0 (two blocks per parent) holds c1 beside a pinned entry and c0 alone;
// group 1 needs a whole parent. c1, the Host leaf, goes first but frees only a
// hole; c0, a Host leaf by then, empties its parent. The restore pass cannot
// return c1 though the fit no longer needs it: the Host would keep c1 without
// c0.
TEST_CASE("HostSegmentPlanWithoutStateTest.TheRestorePassKeepsGoneAPageWhoseParentLeft") {
    constexpr std::int32_t kP = 4;
    BlockPool pool(/*num_lcm_blocks=*/8, {2, 1});
    BlockPool host_pool(/*num_lcm_blocks=*/3, {2, 1});
    CacheCoordinator coordinator = MakeCoordinator(
        std::vector<CacheGroupSpec>{
            {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = kP},
            {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kP}},
        kP, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> hashes = ContentHashes({{1, 2, 3, 4}, {5, 6, 7, 8}});
    std::vector<BlockTable> tables(2);
    REQUIRE(AdmitForTest(coordinator, tables, 2 * kP));
    CacheCompletedBlocksForTest(coordinator, tables, hashes, CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                /*first_new_prefix_page=*/0, /*num_computed_tokens=*/2 * kP,
                                CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                /*publish_state=*/false);
    coordinator.Free(tables);
    CacheBlockRef pinned = host_pool.AcquireBlock(0);
    coordinator.Host().CacheHostBlock(pinned, Key("z", 0), std::nullopt);
    for (const std::size_t page : {1, 0}) {
        CacheBlockRef block = host_pool.AcquireBlock(0);
        coordinator.Host().CacheHostBlock(block, Key(hashes[page], 0), std::nullopt);
    }
    for (const std::string& hash : hashes) {
        for (std::uint32_t group = 0; group < 2; ++group) {
            const std::optional<CacheBlockLocation> location =
                CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, group, Key(hash, group));
            REQUIRE((location && CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, group, *location)));
        }
    }
    const CacheBlockRef held = host_pool.AcquireBlock(1);
    REQUIRE(host_pool.NumEmptyLcmBlocks() == 0);
    const std::vector<std::uint32_t> groups{1};
    const std::vector<std::int32_t> buckets{0};
    const std::array segments{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 1}};
    const HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostSegments(groups, buckets, segments);

    CHECK(batch.stats.allocated == 1u);
    CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(Key(hashes[0], 0)));
    CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(Key(hashes[1], 0)));
    CHECK(coordinator.Host().ContainsHostCachedBlock(Key("z", 0)));
    CHECK(coordinator.Evictor().HostEvictions().lru.blocks == 2u);
}

// p0 alone, the oldest, and the newer chain c0 c1 fill the Host. Segments of
// one and three blocks take p0, c1 and then c0, a Host leaf by then, before the
// second segment is dropped. The restore pass returns c0 first, and with c0
// back c1 returns under it: only p0, which the first segment needs, leaves.
TEST_CASE("HostSegmentPlanWithoutStateTest.TheRestorePassReturnsAPageOnceThePageAboveItIsBack") {
    constexpr std::int32_t kP = 4;
    BlockPool pool(/*num_lcm_blocks=*/8, {1});
    BlockPool host_pool(/*num_lcm_blocks=*/3, {1});
    CacheCoordinator coordinator = MakeCoordinator(
        std::vector<CacheGroupSpec>{
            {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kP}},
        kP, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> p = ContentHashes({{9, 9, 9, 9}});
    const std::vector<std::string> c = ContentHashes({{1, 2, 3, 4}, {5, 6, 7, 8}});
    for (const std::vector<std::string>* chain : {&p, &c}) {
        std::vector<BlockTable> tables(1);
        const auto tokens = static_cast<std::int32_t>(chain->size()) * kP;
        REQUIRE(AdmitForTest(coordinator, tables, tokens));
        CacheCompletedBlocksForTest(coordinator, tables, *chain,
                                    CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                    /*first_new_prefix_page=*/0, /*num_computed_tokens=*/tokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/false);
        coordinator.Free(tables);
        for (const std::string& hash : *chain) {
            CacheBlockRef block = host_pool.AcquireBlock(0);
            coordinator.Host().CacheHostBlock(block, Key(hash, 0), std::nullopt);
        }
        for (const std::string& hash : *chain) {
            const std::optional<CacheBlockLocation> location =
                CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, 0, Key(hash, 0));
            REQUIRE((location && CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, 0, *location)));
        }
    }
    REQUIRE(host_pool.NumEmptyLcmBlocks() == 0);
    const std::vector<std::uint32_t> groups{0, 0, 0, 0};
    const std::vector<std::int32_t> buckets{0, 0, 0, 0};
    const std::array segments{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 1},
                              HostCache::HostSegmentRows{.first_row = 1, .past_end_row = 4}};
    const HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostSegments(groups, buckets, segments);

    CHECK(batch.stats.allocated == 1u);
    CHECK(batch.stats.unallocated == 3u);
    CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(Key(p[0], 0)));
    CHECK(coordinator.Host().ContainsHostCachedBlock(Key(c[0], 0)));
    CHECK(coordinator.Host().ContainsHostCachedBlock(Key(c[1], 0)));
    CHECK(coordinator.Evictor().HostEvictions().lru.blocks == 1u);
}

// Without State groups the candidates are the Host leaves: a chain c0-c3 and
// a newer one d0-d1. Three parents are needed: c3 goes, which leaves c2 a
// leaf, which goes next, then c1. c0 and d stay.
TEST_CASE("HostSegmentPlanWithoutStateTest.HostLeavesGoDeepestPageFirst") {
    constexpr std::int32_t kP = 4;
    BlockPool pool(/*num_lcm_blocks=*/8, {1});
    BlockPool host_pool(/*num_lcm_blocks=*/8, {1});
    CacheCoordinator coordinator = MakeCoordinator(
        std::vector<CacheGroupSpec>{
            {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kP}},
        kP, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
    std::vector<std::vector<std::string>> chains;
    for (const auto& [num_pages, start] : {std::pair{4, 1}, std::pair{2, 100}}) {
        const std::vector<std::int32_t> tokens = MakeTokens(num_pages * kP, start);
        std::vector<std::vector<std::int32_t>> pages;
        for (std::int32_t page = 0; page < num_pages; ++page) {
            pages.emplace_back(tokens.begin() + page * kP, tokens.begin() + (page + 1) * kP);
        }
        chains.push_back(ContentHashes(pages));
        std::vector<BlockTable> tables(1);
        REQUIRE(AdmitForTest(coordinator, tables, num_pages * kP));
        CacheCompletedBlocksForTest(coordinator, tables, chains.back(),
                                    CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                    /*first_new_prefix_page=*/0, /*num_computed_tokens=*/num_pages * kP,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/false);
        coordinator.Free(tables);
        for (const std::string& hash : chains.back()) {
            CacheBlockRef block = host_pool.AcquireBlock(0);
            coordinator.Host().CacheHostBlock(block, Key(hash, 0), std::nullopt);
        }
        for (const std::string& hash : chains.back()) {
            const std::optional<CacheBlockLocation> location =
                CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, 0, Key(hash, 0));
            REQUIRE((location && CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, 0, *location)));
        }
    }
    const std::vector<CacheBlockRef> held = host_pool.AcquireBlocks(0, host_pool.NumEmptyLcmBlocks());
    const std::vector<std::uint32_t> groups{0, 0, 0};
    const std::vector<std::int32_t> buckets{0, 0, 0};
    const std::array segments{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 3}};
    const HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostSegments(groups, buckets, segments);

    REQUIRE(batch.stats.allocated == 3u);
    for (std::size_t page = 0; page < 4; ++page) {
        {
            INFO("page " << page);
            CHECK(coordinator.Host().ContainsHostCachedBlock(Key(chains[0][page], 0)) == (page == 0));
        }
    }
    CHECK(coordinator.Host().ContainsHostCachedBlock(Key(chains[1][0], 0)));
    CHECK(coordinator.Host().ContainsHostCachedBlock(Key(chains[1][1], 0)));
    CHECK(coordinator.Evictor().HostEvictions().lru.blocks == 3u);
    // Each freed parent opens in the order it emptied: c3's, c2's, c1's.
    std::vector<std::int32_t> parents;
    for (const CacheBlockRef& block : batch.blocks) {
        parents.push_back(block->Location().lcm_block_id);
    }
    CHECK(parents == (std::vector<std::int32_t>{4, 3, 2}));
}

// Two chains share c0: a = c0 a1 a2, the older, and b = c0 b1. Three parents
// are needed: a2, then a1, which a2 left a Host leaf, then b1. c0 becomes a
// Host leaf only once every branch under it is gone, so it stays though it is
// older than b1.
TEST_CASE("HostSegmentPlanWithoutStateTest.ASharedPageWaitsForEveryBranch") {
    constexpr std::int32_t kP = 4;
    BlockPool pool(/*num_lcm_blocks=*/8, {1});
    BlockPool host_pool(/*num_lcm_blocks=*/4, {1});
    CacheCoordinator coordinator = MakeCoordinator(
        std::vector<CacheGroupSpec>{
            {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kP}},
        kP, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> a = ContentHashes({{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}});
    const std::vector<std::string> b = ContentHashes({{1, 2, 3, 4}, {50, 60, 70, 80}});
    for (const std::vector<std::string>* chain : {&a, &b}) {
        std::vector<BlockTable> tables(1);
        const auto tokens = static_cast<std::int32_t>(chain->size()) * kP;
        REQUIRE(AdmitForTest(coordinator, tables, tokens));
        CacheCompletedBlocksForTest(coordinator, tables, *chain,
                                    CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                    /*first_new_prefix_page=*/0, /*num_computed_tokens=*/tokens,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/false);
        coordinator.Free(tables);
        for (const std::string& hash : *chain) {
            if (!coordinator.Host().ContainsHostCachedBlock(Key(hash, 0))) {
                CacheBlockRef block = host_pool.AcquireBlock(0);
                coordinator.Host().CacheHostBlock(block, Key(hash, 0), std::nullopt);
            }
        }
    }
    for (const std::string& hash : {b[1], a[2], a[1], a[0]}) {
        const std::optional<CacheBlockLocation> location =
            CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, 0, Key(hash, 0));
        REQUIRE((location && CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, 0, *location)));
    }
    REQUIRE(host_pool.NumEmptyLcmBlocks() == 0);
    const std::vector<std::uint32_t> groups{0, 0, 0};
    const std::vector<std::int32_t> buckets{0, 0, 0};
    const std::array segments{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 3}};
    const HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostSegments(groups, buckets, segments);

    CHECK(batch.stats.allocated == 3u);
    CHECK(coordinator.Host().ContainsHostCachedBlock(Key(a[0], 0)));
    for (const std::string& hash : {a[1], a[2], b[1]}) {
        CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(Key(hash, 0)));
    }
    CHECK(coordinator.Evictor().HostEvictions().lru.blocks == 3u);
}

// A wide fork: 64 one-page branches under c0, on the Host alone, Host-dated
// oldest first in the order they hang under it, and a segment that needs all
// their rows. Every branch goes; c0, which becomes a Host leaf once the last
// branch goes, stays.
TEST_CASE("HostSegmentPlanWithoutStateTest.AWideForkPageBecomesAHostLeafOnceItsLastBranchGoes") {
    constexpr std::int32_t kP = 4;
    constexpr std::size_t kBranches = 64;
    BlockPool pool(/*num_lcm_blocks=*/8, {1});
    BlockPool host_pool(/*num_lcm_blocks=*/kBranches + 2, {1});
    CacheCoordinator coordinator = MakeCoordinator(
        std::vector<CacheGroupSpec>{
            {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = kP}},
        kP, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
    std::string c0;
    std::vector<std::string> branches;
    for (std::size_t branch = 0; branch < kBranches; ++branch) {
        const auto first = static_cast<std::int32_t>(1000 + kP * branch);
        const std::vector<std::string> chain = ContentHashes({{1, 2, 3, 4}, {first, first + 1, first + 2, first + 3}});
        c0 = chain[0];
        branches.push_back(chain[1]);
        std::vector<BlockTable> tables(1);
        REQUIRE(AdmitForTest(coordinator, tables, 2 * kP));
        CacheCompletedBlocksForTest(coordinator, tables, chain,
                                    CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                    /*first_new_prefix_page=*/0, /*num_computed_tokens=*/2 * kP,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/false);
        coordinator.Free(tables);
        for (const std::string& hash : chain) {
            if (!coordinator.Host().ContainsHostCachedBlock(Key(hash, 0))) {
                CacheBlockRef block = host_pool.AcquireBlock(0);
                coordinator.Host().CacheHostBlock(block, Key(hash, 0), std::nullopt);
            }
        }
        const std::optional<CacheBlockLocation> location =
            CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, 0, Key(chain[1], 0));
        REQUIRE((location && CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, 0, *location)));
    }
    const std::optional<CacheBlockLocation> c0_on_device =
        CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, 0, Key(c0, 0));
    REQUIRE((c0_on_device && CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, 0, *c0_on_device)));
    const std::vector<CacheBlockRef> held = host_pool.AcquireBlocks(0, host_pool.NumEmptyLcmBlocks());
    REQUIRE(host_pool.NumEmptyLcmBlocks() == 0);
    // A segment larger than the entire fork must return every selected
    // page, including the parent, before the next placement can use it.
    const std::vector<std::uint32_t> oversized(kBranches + 2, 0);
    const std::vector<std::int32_t> oversized_buckets(oversized.size(), 0);
    const std::array whole{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = oversized.size()}};
    const auto rejected = coordinator.Host().AcquireHostSegments(oversized, oversized_buckets, whole);
    CHECK(rejected.stats.allocated == 0u);
    CHECK(coordinator.Host().ContainsHostCachedBlock(Key(c0, 0)));
    for (const std::string& hash : branches) {
        CHECK(coordinator.Host().ContainsHostCachedBlock(Key(hash, 0)));
    }

    const std::vector<std::uint32_t> groups(kBranches, 0);
    const std::vector<std::int32_t> buckets(kBranches, 0);
    const std::array segments{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = kBranches}};
    const HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostSegments(groups, buckets, segments);

    CHECK(batch.stats.allocated == kBranches);
    CHECK(coordinator.Host().ContainsHostCachedBlock(Key(c0, 0)));
    for (const std::string& hash : branches) {
        CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(Key(hash, 0)));
    }
    CHECK(coordinator.Evictor().HostEvictions().lru.blocks == kBranches);
}

// Two coordinators fed the same publications, Host copies and Device
// evictions plan the same victims and the same rows: every decision follows the
// tree's insertion order and the plan's ranks, never an address. K3 shape, the
// Full group's pages dealt over the parameter's KV-parallel shards; sessions of
// 18 tokens fork from the first at varying pages, every other one keeps its
// Device copy.
class HostSegmentPlanMirrorTest : public scheduler_test::Fixture, public scheduler_test::Parameter<std::int32_t> {};

const auto kHostSegmentPlanMirrorTestCases =
    scheduler_test::NumberedCases<HostSegmentPlanMirrorTest::ParamType>(std::array{1, 2, 4});

PARAMETERIZED_TEST_CASE(HostSegmentPlanMirrorTest, PlansMatchOnTwoMirroredCoordinators, "KvShards") {
    constexpr std::int32_t kP = 4;
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull,
         .cache_blocks_per_lcm_block = 4,
         .block_granularity = kP,
         .shard_count = GetParam()},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0}};
    BlockPool first_pool(/*num_lcm_blocks=*/64, {4, 1, 1, 1});
    BlockPool second_pool(/*num_lcm_blocks=*/64, {4, 1, 1, 1});
    BlockPool first_host(/*num_lcm_blocks=*/40, {4, 1, 1, 1});
    BlockPool second_host(/*num_lcm_blocks=*/40, {4, 1, 1, 1});
    std::array<CacheCoordinator, 2> coordinators{
        MakeCoordinator(specs, kP, first_pool, /*enable_l3_storage=*/false, &first_host, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true,
                        /*checkpoint_retention_requests=*/0),
        MakeCoordinator(specs, kP, second_pool, /*enable_l3_storage=*/false, &second_host, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true,
                        /*checkpoint_retention_requests=*/0)};
    const std::array<BlockPool*, 2> pools{&first_pool, &second_pool};
    const std::array<BlockPool*, 2> hosts{&first_host, &second_host};
    std::vector<CacheKey> keys;
    const std::vector<std::int32_t> trunk = MakeTokens(18);
    for (std::int32_t session = 0; session < 8; ++session) {
        std::vector<std::int32_t> tokens = MakeTokens(18, 100 * (session + 1));
        std::copy_n(trunk.begin(), session % 4 * kP, tokens.begin());
        std::vector<std::vector<std::int32_t>> pages;
        for (std::int32_t page = 0; page < 4; ++page) {
            pages.emplace_back(tokens.begin() + page * kP, tokens.begin() + (page + 1) * kP);
        }
        const std::vector<std::string> hashes = ContentHashes(pages);
        const TailPublication tail{
            .tail_tokens = 2, .hash = ContentHash{HashPrefixPage(token_span(tokens).subspan(4 * kP), hashes.back())}};
        std::vector<std::pair<std::string, std::int32_t>> boundaries;
        for (const std::string& hash : hashes) {
            boundaries.emplace_back(hash, 0);
        }
        boundaries.emplace_back(tail.hash.ToString(), tail.tail_tokens);
        for (std::size_t c = 0; c < 2; ++c) {
            CacheCoordinator& coordinator = coordinators[c];
            std::vector<BlockTable> tables(4);
            REQUIRE(AdmitForTest(coordinator, tables, 18));
            coordinator.CacheCompletedBlocks(
                tables,
                RequestProgress{.completed_pages = CompletedPages{.prefix_hashes = hashes,
                                                                  .first_new_prefix_page = 0,
                                                                  .tail = tail,
                                                                  .publish_state = true,
                                                                  .boundary_kind = CacheBoundaryKind::kEndpoint},
                                .num_computed_tokens = 18},
                CacheCoordinatorTestAccess::NextAccessEpoch(coordinator));
            coordinator.Free(tables);
            for (const auto& [hash, tail_tokens] : boundaries) {
                coordinator.Store().ForEachBoundaryKey(
                    Key(hash, 0), tail_tokens, [&](std::size_t, const CacheKey& key) {
                        if (coordinator.GroupPrefixIndex(key.group_id).Contains(*pools[c], key) &&
                            !coordinator.Host().ContainsHostCachedBlock(key)) {
                            CacheBlockRef block = hosts[c]->AcquireBlock(key.group_id);
                            coordinator.Host().CacheHostBlock(block, key, std::nullopt);
                            if (c == 0) {
                                keys.push_back(key);
                            }
                        }
                    });
            }
            if (session % 2 == 1) {
                continue;  // the Device keeps its copy
            }
            for (const auto& [hash, tail_tokens] : boundaries) {
                coordinator.Store().ForEachBoundaryKey(
                    Key(hash, 0), tail_tokens, [&](std::size_t, const CacheKey& key) {
                        if (const std::optional<CacheBlockLocation> location =
                                CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, key.group_id, key)) {
                            CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, key.group_id, *location);
                        }
                    });
            }
        }
    }
    std::array<std::vector<CacheBlockRef>, 2> held;
    for (std::size_t c = 0; c < 2; ++c) {
        held[c] = hosts[c]->AcquireBlocks(0, hosts[c]->NumFreeSlots(0));
        for (CacheBlockRef& block : hosts[c]->AcquireBlocks(1, hosts[c]->NumEmptyLcmBlocks())) {
            held[c].push_back(std::move(block));
        }
    }
    const std::vector<std::uint32_t> groups{1, 2, 3, 0, 0, 0, 0, 0, 1, 2, 3, 1, 2, 3};
    // The Full rows spread over the buckets (row % shards), as a drain's rows
    // follow their Device blocks; the State groups are unsharded.
    std::vector<std::int32_t> buckets;
    for (std::size_t row = 0; row < groups.size(); ++row) {
        buckets.push_back(groups[row] == 0 ? static_cast<std::int32_t>(row) % GetParam() : 0);
    }
    const std::array segments{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 3},
                              HostCache::HostSegmentRows{.first_row = 3, .past_end_row = 8},
                              HostCache::HostSegmentRows{.first_row = 8, .past_end_row = 14}};
    std::array<std::vector<HostCache::HostAllocationBatch>, 2> batches;
    for (std::int32_t round = 0; round < 3; ++round) {
        for (std::size_t c = 0; c < 2; ++c) {
            batches[c].push_back(coordinators[c].Host().AcquireHostSegments(groups, buckets, segments));
        }
        const HostCache::HostAllocationBatch& lhs = batches[0].back();
        const HostCache::HostAllocationBatch& rhs = batches[1].back();
        for (std::size_t row = 0; row < groups.size(); ++row) {
            {
                INFO("row " << row);
                REQUIRE(static_cast<bool>(lhs.blocks[row]) == static_cast<bool>(rhs.blocks[row]));
            }
            if (lhs.blocks[row]) {
                {
                    INFO("row " << row);
                    CHECK(lhs.blocks[row]->Location() == rhs.blocks[row]->Location());
                }
                {
                    INFO("row " << row);
                    CHECK(coordinators[0]
                              .Allocator(static_cast<std::int32_t>(groups[row]))
                              .BucketOf(lhs.blocks[row]->Location()) == buckets[row]);
                }
            }
        }
        {
            INFO("round " << round);
            CHECK(lhs.stats.allocated == rhs.stats.allocated);
        }
        // Equal running totals after every round: equal victim counts by
        // reason in each round; the Contains loop below pins which entries.
        for (const auto reason :
             {&CacheEvictor::HostEvictionStats::lru, &CacheEvictor::HostEvictionStats::duplicate,
              &CacheEvictor::HostEvictionStats::superseded, &CacheEvictor::HostEvictionStats::dead_entry,
              &CacheEvictor::HostEvictionStats::tail_cap, &CacheEvictor::HostEvictionStats::flush,
              &CacheEvictor::HostEvictionStats::duplicate_kv, &CacheEvictor::HostEvictionStats::clean}) {
            {
                INFO("round " << round);
                CHECK((coordinators[0].Evictor().HostEvictions().*reason).blocks ==
                      (coordinators[1].Evictor().HostEvictions().*reason).blocks);
            }
            {
                INFO("round " << round);
                CHECK((coordinators[0].Evictor().HostEvictions().*reason).device_resident ==
                      (coordinators[1].Evictor().HostEvictions().*reason).device_resident);
            }
        }
        for (const CacheKey& key : keys) {
            {
                INFO("round " << round);
                CHECK(coordinators[0].Host().ContainsHostCachedBlock(key) ==
                      coordinators[1].Host().ContainsHostCachedBlock(key));
            }
        }
    }
    {
        INFO("the plans evicted");
        CHECK(coordinators[0].Host().NumHostCachedBlocks() < static_cast<std::int32_t>(keys.size()));
    }
}

// ---------------------------------------------------------------------------
// Independent brute-force reference oracle for HostCache::planHostSegments().
// Scans every Host State entry via PrefixCacheIndex::ForEachEntry and every
// Host leaf via BoundaryTree::FirstHostLeaf, then runs the exact selection,
// segment drop, and restore passes so the indexed planner is held to
// bit-for-bit identical plans across LRU, demotion, Disk-clean, tail-first,
// checkpoint aging, pinning, multi-State groups, and mixed topologies.
// ---------------------------------------------------------------------------
struct OracleHostSegmentVictim {
    std::uint32_t group_id{0};
    CacheBlockLocation location;
    CacheEvictor::HostEvictionCounts CacheEvictor::HostEvictionStats::*reason{nullptr};
};

struct OracleHostSegmentPlan {
    std::size_t num_placed{0};
    std::vector<OracleHostSegmentVictim> victims;
};

// Differential reference oracle mirroring the full-scan Host segment victim
// ranking; intentional changes to HostCache::planHostSegments ranking must
// update this oracle alongside the production planner.
OracleHostSegmentPlan BruteForcePlanHostSegments(const CacheStore& store, const CacheEvictor& evictor,
                                                 const AdmissionHistory& history,
                                                 std::span<const std::uint32_t> group_ids,
                                                 std::span<const std::int32_t> buckets,
                                                 std::span<const HostCache::HostSegmentRows> segments) {
    std::vector<BlockPlacementDemand> block_demands(store.Groups().size());
    for (std::size_t i = 0; i < store.Groups().size(); ++i) {
        block_demands[i].blocks_by_bucket.assign(static_cast<std::size_t>(store.Groups()[i].Allocator().ShardCount()),
                                                 0);
    }
    for (std::size_t row = 0; row < group_ids.size(); ++row) {
        ++block_demands[group_ids[row]].blocks_by_bucket[static_cast<std::size_t>(buckets[row])];
    }
    ShadowOccupancy shadow{*store.HostPool(), store.Groups()};
    std::int64_t removals_until_fit = shadow.RemovalShortfall(block_demands);
    if (removals_until_fit == 0) {
        return OracleHostSegmentPlan{.num_placed = segments.size()};
    }
    std::pmr::monotonic_buffer_resource scratch;
    std::size_t num_placed_segments = segments.size();

    struct Victim {
        std::vector<std::pair<std::uint32_t, CacheBlockLocation>> members{};
        std::vector<const BoundaryTree::Node*> nodes_with_page_taken{};
        const BoundaryTree::Node* nearest_untaken_page{nullptr};
        CacheEvictor::HostEvictionCounts CacheEvictor::HostEvictionStats::*reason{nullptr};
        bool required{true};
    };
    std::vector<Victim> victims;
    FlatHashSet<CacheBlockLocation> taken{&scratch};
    const CheckpointAging aging = history.CheckpointAgingFor(CacheTier::kHost);
    std::pmr::unordered_set<const BoundaryTree::Node*> unaged{&scratch};
    const auto taken_from_host = [&](const ContentHash& hash) {
        for (std::size_t i = 0; i < store.Groups().size(); ++i) {
            if (!store.GroupIsState(i)) continue;
            const auto entry = store.Groups()[i].Index().Inspect(
                *store.HostPool(), CacheKey{.group_id = store.Groups()[i].Id(), .content_hash = hash});
            if (entry && taken.contains(entry->location)) return true;
        }
        return false;
    };
    std::pmr::unordered_map<const BoundaryTree::Node*, std::int32_t> taken_checkpoint_boundary_counts{&scratch};
    FlatHashSet<const BoundaryTree::Node*> pages_taken{&scratch};
    const auto num_remaining_host_checkpoint_boundaries = [&](const BoundaryTree::Node& node) {
        const auto it = taken_checkpoint_boundary_counts.find(&node);
        return node.checkpoint_boundaries_in_subtree[BoundaryTree::kHost] -
               (it == taken_checkpoint_boundary_counts.end() ? 0 : it->second);
    };
    struct HostEntry {
        std::uint32_t group_id{0};
        CacheBlockLocation location;
        bool in_use{false};
        std::uint64_t last_access_epoch{0};
        bool demoted{false};
        bool on_disk{false};
    };
    const BlockPool* disk_pool = store.DiskPool();
    const auto on_disk = [&](std::size_t group, const CacheKey& key) {
        return disk_pool != nullptr && store.Groups()[group].Index().Contains(*disk_pool, key);
    };
    struct HostEntries {
        explicit HostEntries(std::pmr::memory_resource* resource) : states{resource}, all{resource} {}
        std::pmr::vector<HostEntry> states;
        std::pmr::vector<HostEntry> all;
        bool all_loaded{false};
    };
    std::pmr::unordered_map<const BoundaryTree::Node*, HostEntries> host_entries{&scratch};
    const auto entries_for = [&](const BoundaryTree::Node& node) -> HostEntries& {
        return host_entries.try_emplace(&node, &scratch).first->second;
    };
    std::vector<const BoundaryTree::Node*> state_candidates;
    std::pmr::unordered_set<const BoundaryTree::Node*> listed{&scratch};
    for (std::size_t i = 0; i < store.Groups().size(); ++i) {
        if (!store.GroupIsState(i)) continue;
        store.Groups()[i].Index().ForEachEntry(
            *store.HostPool(), [&](const CacheKey& key, const PrefixCacheIndex::CachedBlockSnapshot& entry) {
                const BoundaryTree::Node* node = store.Boundaries().Find(key.content_hash);
                if (node == nullptr) return;
                if (!entry.pinned && listed.insert(node).second) state_candidates.push_back(node);
                if (key.namespace_id == kDefaultCacheNamespaceId && key.group_id == store.Groups()[i].Id() &&
                    key.page_offset == 0) {
                    entries_for(*node).states.push_back(
                        HostEntry{.group_id = key.group_id,
                                  .location = entry.location,
                                  .in_use = entry.pinned,
                                  .last_access_epoch = entry.metadata.eviction.last_access_epoch,
                                  .demoted = evictor.IsDemotedEntry(entry.metadata),
                                  .on_disk = on_disk(i, key)});
                }
            });
    }
    const auto host_entries_of = [&](const BoundaryTree::Node& node) -> const std::pmr::vector<HostEntry>& {
        HostEntries& entries = entries_for(node);
        if (!entries.all_loaded) {
            entries.all = entries.states;
            store.ForEachBoundaryKey(
                CacheKey{.content_hash = node.hash}, node.tail_tokens, [&](std::size_t i, const CacheKey& key) {
                    if (store.GroupIsState(i)) return;
                    if (const auto entry = store.Groups()[i].Index().Inspect(*store.HostPool(), key)) {
                        entries.all.push_back(HostEntry{.group_id = store.Groups()[i].Id(),
                                                        .location = entry->location,
                                                        .in_use = entry->pinned,
                                                        .last_access_epoch = entry->metadata.eviction.last_access_epoch,
                                                        .demoted = false,
                                                        .on_disk = on_disk(i, key)});
                    }
                });
            entries.all_loaded = true;
        }
        return entries.all;
    };
    const auto untaken_entries_of = [&](const BoundaryTree::Node& node) {
        const auto& snapshot = host_entries_of(node);
        std::vector<HostEntry> entries(snapshot.begin(), snapshot.end());
        std::erase_if(entries, [&](const HostEntry& entry) { return taken.contains(entry.location); });
        return entries;
    };
    const auto newest_epoch = [&](const BlockPool& pool, const BoundaryTree::Node& node, bool kv_only) {
        std::optional<std::uint64_t> newest;
        if (&pool == store.HostPool()) {
            for (const HostEntry& entry : host_entries_of(node)) {
                if (!kv_only || !store.GroupIsState(entry.group_id)) {
                    newest = std::max(newest.value_or(0), entry.last_access_epoch);
                }
            }
            return newest;
        }
        store.ForEachBoundaryKey(
            CacheKey{.content_hash = node.hash}, node.tail_tokens, [&](std::size_t i, const CacheKey& key) {
                if (kv_only && store.GroupIsState(i)) return;
                if (const auto entry = store.Groups()[i].Index().Inspect(pool, key)) {
                    newest = std::max(newest.value_or(0), entry->metadata.eviction.last_access_epoch);
                }
            });
        return newest;
    };
    std::pmr::unordered_map<std::uint64_t, std::pmr::vector<const BoundaryTree::Node*>> device_checkpoints_by_epoch{
        &scratch};
    bool device_checkpoints_indexed = false;
    const auto device_continues_checkpoint = [&](const BoundaryTree::Node& checkpoint) {
        if (checkpoint.tail_tokens == 0 || checkpoint.LatestStateAccessEpoch() == 0) return false;
        const BoundaryTree::Node* root = checkpoint.parent;
        if (root == nullptr) return false;
        if (!device_checkpoints_indexed) {
            std::pmr::unordered_set<const BoundaryTree::Node*> indexed{&scratch};
            for (std::size_t i = 0; i < store.Groups().size(); ++i) {
                if (!store.GroupIsState(i)) continue;
                store.Groups()[i].Index().ForEachEntry(
                    store.DevicePool(), [&](const CacheKey& key, const PrefixCacheIndex::CachedBlockSnapshot&) {
                        const BoundaryTree::Node* node = store.Boundaries().Find(key.content_hash);
                        if (node != nullptr && node->HasCheckpoint(BoundaryTree::kDevice) &&
                            indexed.insert(node).second) {
                            device_checkpoints_by_epoch[node->LatestStateAccessEpoch()].push_back(node);
                        }
                    });
            }
            device_checkpoints_indexed = true;
        }
        const auto found = device_checkpoints_by_epoch.find(checkpoint.LatestStateAccessEpoch());
        if (found == device_checkpoints_by_epoch.end()) return false;
        for (const BoundaryTree::Node* node : found->second) {
            if (node->boundary_tokens <= checkpoint.boundary_tokens) continue;
            for (const BoundaryTree::Node* ancestor = node; ancestor != nullptr; ancestor = ancestor->parent) {
                if (ancestor == root) return true;
            }
        }
        return false;
    };

    enum class VictimClass : std::uint8_t { kDead, kCoveredByDevice, kDemoted, kClean, kHostTailCheckpoint, kHostOnly };
    std::pmr::unordered_set<const BoundaryTree::Node*> takes_dirty{&scratch};
    struct Candidate {
        const BoundaryTree::Node* candidate_node{nullptr};
        VictimClass victim_class{VictimClass::kDead};
        std::uint64_t epoch_sort_key{0};
        std::int32_t aged_distance{0};
        std::uint64_t aged_epoch{0};
        std::int32_t boundary_tokens{0};
        CacheBlockLocation first_entry_location;
        CacheEvictor::HostEvictionCounts CacheEvictor::HostEvictionStats::*reason{nullptr};
    };
    const auto ranks_after = [](const Candidate& lhs, const Candidate& rhs) {
        return std::tuple{lhs.victim_class,
                          lhs.epoch_sort_key,
                          -lhs.aged_distance,
                          lhs.aged_epoch,
                          lhs.boundary_tokens,
                          lhs.first_entry_location.lcm_block_id,
                          lhs.first_entry_location.slot_index} > std::tuple{rhs.victim_class,
                                                                            rhs.epoch_sort_key,
                                                                            -rhs.aged_distance,
                                                                            rhs.aged_epoch,
                                                                            rhs.boundary_tokens,
                                                                            rhs.first_entry_location.lcm_block_id,
                                                                            rhs.first_entry_location.slot_index};
    };
    std::priority_queue<Candidate, std::pmr::vector<Candidate>, decltype(ranks_after)> candidates{
        ranks_after, std::pmr::vector<Candidate>{&scratch}};
    const auto add_candidate = [&](const BoundaryTree::Node& node) {
        std::size_t num_checkpoint_entries = 0;
        std::size_t num_demoted_checkpoint_entries = 0;
        std::uint64_t state_epoch = 0;
        std::optional<CacheBlockLocation> first_entry_location;
        for (const HostEntry& entry : entries_for(node).states) {
            if (!taken.contains(entry.location)) {
                ++num_checkpoint_entries;
                num_demoted_checkpoint_entries += entry.demoted ? 1 : 0;
                state_epoch = std::max(state_epoch, entry.last_access_epoch);
                if (!first_entry_location) first_entry_location = entry.location;
            }
        }
        if (!first_entry_location) {
            for (const HostEntry& entry : host_entries_of(node)) {
                if (!taken.contains(entry.location)) {
                    first_entry_location = entry.location;
                    break;
                }
            }
        }
        if (!first_entry_location) return;
        Candidate candidate{.candidate_node = &node,
                            .boundary_tokens = node.boundary_tokens,
                            .first_entry_location = *first_entry_location};
        const bool no_device_checkpoint = node.checkpoint_boundaries_in_subtree[BoundaryTree::kDevice] == 0;
        const bool dead = (node.tail_tokens > 0 && !store.Boundaries().Tails().Contains(node.hash)) ||
                          (no_device_checkpoint &&
                           ((num_checkpoint_entries > 0 &&
                             num_checkpoint_entries < static_cast<std::size_t>(store.NumStateGroups())) ||
                            (store.NumStateGroups() > 0 && num_remaining_host_checkpoint_boundaries(node) == 0)));
        const BoundaryTree::Node* page = node.tail_tokens > 0 ? node.parent : &node;
        const std::int32_t num_deeper_device_checkpoint_boundaries =
            page == nullptr ? 0
                            : page->checkpoint_boundaries_in_subtree[BoundaryTree::kDevice] -
                                  (page->HasCheckpoint(BoundaryTree::kDevice) ? 1 : 0);
        if (dead) {
            candidate.victim_class = VictimClass::kDead;
            candidate.epoch_sort_key = *newest_epoch(*store.HostPool(), node, /*kv_only=*/false);
            candidate.reason = &CacheEvictor::HostEvictionStats::dead_entry;
        } else if ((store.NumStateGroups() == 0 || node.HasCheckpoint(BoundaryTree::kDevice)) &&
                   store.DeviceBoundaryResidency(CacheKey{.content_hash = node.hash}, node.tail_tokens) ==
                       CacheStore::BoundaryResidency::kComplete) {
            candidate.victim_class = VictimClass::kCoveredByDevice;
            candidate.epoch_sort_key = ~*newest_epoch(store.DevicePool(), node, /*kv_only=*/false);
            candidate.reason = &CacheEvictor::HostEvictionStats::duplicate;
        } else if (const std::optional<std::uint64_t> superseding_epoch =
                       num_checkpoint_entries > 0 && num_deeper_device_checkpoint_boundaries >= 1 &&
                               device_continues_checkpoint(node)
                           ? newest_epoch(store.DevicePool(), *page, /*kv_only=*/true)
                           : std::nullopt) {
            candidate.victim_class = VictimClass::kCoveredByDevice;
            candidate.epoch_sort_key = ~*superseding_epoch;
            candidate.reason = &CacheEvictor::HostEvictionStats::superseded;
        } else {
            candidate.victim_class = VictimClass::kHostOnly;
            if (num_checkpoint_entries > 0) {
                candidate.epoch_sort_key = state_epoch;
                if (aging.tree != nullptr && state_epoch >= aging.cutoff_epoch && !unaged.contains(&node)) {
                    candidate.aged_distance = aging.tree->AgedDistance(node.hash, CacheTier::kHost);
                    if (candidate.aged_distance != 0) {
                        candidate.epoch_sort_key = aging.cutoff_epoch;
                        candidate.aged_epoch = state_epoch;
                    }
                }
                if (num_demoted_checkpoint_entries == num_checkpoint_entries) {
                    candidate.victim_class = VictimClass::kDemoted;
                }
            } else {
                candidate.epoch_sort_key = *newest_epoch(*store.HostPool(), node, /*kv_only=*/false);
            }
            candidate.reason = &CacheEvictor::HostEvictionStats::lru;
            if (candidate.victim_class == VictimClass::kHostOnly && disk_pool != nullptr &&
                !takes_dirty.contains(&node) &&
                std::ranges::all_of(
                    num_checkpoint_entries > 0 ? entries_for(node).states : host_entries_of(node),
                    [&](const HostEntry& entry) { return taken.contains(entry.location) || entry.on_disk; })) {
                candidate.victim_class = VictimClass::kClean;
                candidate.reason = &CacheEvictor::HostEvictionStats::clean;
            } else if (store.EvictionConfig().evict_host_tail_checkpoints_first &&
                       candidate.victim_class == VictimClass::kHostOnly && node.tail_tokens > 0 &&
                       num_checkpoint_entries > 0) {
                candidate.victim_class = VictimClass::kHostTailCheckpoint;
            }
        }
        candidates.push(candidate);
    };

    for (const BoundaryTree::Node* node : state_candidates) add_candidate(*node);
    for (const BoundaryTree::Node* leaf = store.Boundaries().FirstHostLeaf(); leaf != nullptr;
         leaf = leaf->next_host_leaf) {
        if (leaf->checkpoint_boundaries_in_subtree[BoundaryTree::kHost] == 0) add_candidate(*leaf);
    }

    FlatHashSet<const BoundaryTree::Node*> parents_added_as_candidates{&scratch};
    FlatHashMap<const BoundaryTree::Node*, const BoundaryTree::Node*> next_child_to_check{&scratch};
    FlatHashSet<const BoundaryTree::Node*> walked_by_taken_victims{&scratch};
    bool added_kv_duplicates = false;
    bool unheld_duplicates_deferred = false;
    const auto fits_after_removals = [&] {
        if (removals_until_fit == 0) removals_until_fit = shadow.RemovalShortfall(block_demands);
        return removals_until_fit == 0;
    };
    const auto take_location = [&](std::uint32_t group_id, CacheBlockLocation location) {
        shadow.Remove(group_id, location);
        if (removals_until_fit > 0) --removals_until_fit;
    };
    while (!fits_after_removals()) {
        while (!candidates.empty() && candidates.top().aged_distance != 0 &&
               !aging.tree->StaysAged(candidates.top().candidate_node->hash, CacheTier::kHost, taken_from_host)) {
            const BoundaryTree::Node* node = candidates.top().candidate_node;
            candidates.pop();
            unaged.insert(node);
            add_candidate(*node);
        }
        const bool host_only_next = candidates.empty() || candidates.top().victim_class >= VictimClass::kClean;
        const bool demoted_next = !candidates.empty() && candidates.top().victim_class == VictimClass::kDemoted;
        if ((!added_kv_duplicates && (host_only_next || demoted_next)) ||
            (unheld_duplicates_deferred && host_only_next)) {
            bool deferred = false;
            VisitHostKvDuplicateCandidates(store, [&](const HostKvDuplicateCandidate& duplicate) {
                if (demoted_next && !duplicate.device_in_use) {
                    deferred = true;
                    return false;
                }
                if (taken.insert(duplicate.location)) {
                    take_location(duplicate.group_id, duplicate.location);
                    Victim victim;
                    victim.members.emplace_back(duplicate.group_id, duplicate.location);
                    victim.reason = &CacheEvictor::HostEvictionStats::duplicate_kv;
                    victims.push_back(std::move(victim));
                }
                return !fits_after_removals();
            });
            added_kv_duplicates = true;
            unheld_duplicates_deferred = deferred;
            continue;
        }
        if (candidates.empty()) break;
        const Candidate candidate = candidates.top();
        candidates.pop();
        const BoundaryTree::Node& candidate_node = *candidate.candidate_node;
        std::vector<HostEntry> candidate_entries = untaken_entries_of(candidate_node);
        if (candidate_entries.empty()) continue;
        Victim victim{.reason = candidate.reason};
        struct TakenNode {
            const BoundaryTree::Node* node;
            std::vector<HostEntry> entries;
            bool takes_page;
        };
        std::vector<TakenNode> taken_nodes;
        std::vector<const BoundaryTree::Node*> walked;
        const auto num_candidate_checkpoint_entries = static_cast<std::size_t>(std::ranges::count_if(
            candidate_entries, [&](const HostEntry& entry) { return store.GroupIsState(entry.group_id); }));
        if (num_candidate_checkpoint_entries > 0 &&
            (num_remaining_host_checkpoint_boundaries(candidate_node) >= 2 ||
             candidate_node.checkpoint_boundaries_in_subtree[BoundaryTree::kDevice] > 0)) {
            candidate_entries.resize(num_candidate_checkpoint_entries);
            taken_nodes.push_back(
                TakenNode{.node = &candidate_node, .entries = std::move(candidate_entries), .takes_page = false});
            victim.nearest_untaken_page = &candidate_node;
        } else {
            const BoundaryTree::Node* top = &candidate_node;
            std::vector<std::pair<const BoundaryTree::Node*, std::vector<HostEntry>>> climbed;
            climbed.emplace_back(&candidate_node, std::move(candidate_entries));
            if (store.NumStateGroups() > 0) {
                while (top->parent != nullptr && top->parent->OnHost() && top->parent->PendingHostStores() == 0 &&
                       num_remaining_host_checkpoint_boundaries(*top->parent) ==
                           num_remaining_host_checkpoint_boundaries(candidate_node) &&
                       top->parent->checkpoint_boundaries_in_subtree[BoundaryTree::kDevice] ==
                           candidate_node.checkpoint_boundaries_in_subtree[BoundaryTree::kDevice]) {
                    std::vector<HostEntry> entries = untaken_entries_of(*top->parent);
                    if (std::ranges::any_of(entries, &HostEntry::in_use)) break;
                    top = top->parent;
                    climbed.emplace_back(top, std::move(entries));
                }
            }
            if (top->parent != nullptr && top->parent->PendingHostStores() > 0) continue;
            victim.nearest_untaken_page = top->parent;
            struct Frame {
                const BoundaryTree::Node* node;
                const BoundaryTree::Node* next_child;
            };
            std::vector<Frame> stack{Frame{.node = top, .next_child = top->first_child}};
            std::size_t next_climbed = 0;
            while (!stack.empty()) {
                Frame& frame = stack.back();
                if (const BoundaryTree::Node* child = frame.next_child) {
                    frame.next_child = child->next_sibling;
                    if (child->OnHost() && !walked_by_taken_victims.contains(child)) {
                        stack.push_back(Frame{.node = child, .next_child = child->first_child});
                    }
                    continue;
                }
                walked.push_back(frame.node);
                if (std::vector<HostEntry> entries =
                        next_climbed < climbed.size() && climbed[next_climbed].first == frame.node
                            ? std::move(climbed[next_climbed++].second)
                            : untaken_entries_of(*frame.node);
                    !entries.empty()) {
                    const bool takes_page = std::ranges::any_of(
                        entries, [&](const HostEntry& entry) { return !store.GroupIsState(entry.group_id); });
                    taken_nodes.push_back(
                        TakenNode{.node = frame.node, .entries = std::move(entries), .takes_page = takes_page});
                }
                stack.pop_back();
            }
            if (std::ranges::any_of(walked,
                                    [](const BoundaryTree::Node* node) { return node->PendingHostStores() > 0; })) {
                continue;
            }
        }
        if (std::ranges::any_of(taken_nodes, [](const TakenNode& taken_node) {
                return std::ranges::any_of(taken_node.entries, &HostEntry::in_use);
            })) {
            std::vector<HostEntry> checkpoint_entries = untaken_entries_of(candidate_node);
            checkpoint_entries.resize(num_candidate_checkpoint_entries);
            if (checkpoint_entries.empty() || std::ranges::any_of(checkpoint_entries, &HostEntry::in_use)) continue;
            taken_nodes.clear();
            taken_nodes.push_back(
                TakenNode{.node = &candidate_node, .entries = std::move(checkpoint_entries), .takes_page = false});
            walked.clear();
            victim.nearest_untaken_page = &candidate_node;
        }
        if (candidate.victim_class == VictimClass::kClean &&
            !std::ranges::all_of(taken_nodes, [](const TakenNode& taken_node) {
                return std::ranges::all_of(taken_node.entries, &HostEntry::on_disk);
            })) {
            takes_dirty.insert(&candidate_node);
            add_candidate(candidate_node);
            continue;
        }
        for (const auto* node : walked) walked_by_taken_victims.insert(node);
        for (const TakenNode& taken_node : taken_nodes) {
            bool takes_checkpoints = false;
            for (const HostEntry& entry : taken_node.entries) {
                take_location(entry.group_id, entry.location);
                taken.insert(entry.location);
                victim.members.emplace_back(entry.group_id, entry.location);
                takes_checkpoints = takes_checkpoints || store.GroupIsState(entry.group_id);
            }
            if (takes_checkpoints && taken_node.node->HasCheckpoint(BoundaryTree::kHost)) {
                for (const BoundaryTree::Node* ancestor = taken_node.node; ancestor != nullptr;
                     ancestor = ancestor->parent) {
                    ++taken_checkpoint_boundary_counts[ancestor];
                }
            }
            if (taken_node.takes_page) {
                pages_taken.insert(taken_node.node);
                victim.nodes_with_page_taken.push_back(taken_node.node);
            }
        }
        const BoundaryTree::Node* nearest_untaken_page = victim.nearest_untaken_page;
        victims.push_back(std::move(victim));
        if (nearest_untaken_page != nullptr && nearest_untaken_page->OnHost() &&
            num_remaining_host_checkpoint_boundaries(*nearest_untaken_page) == 0 &&
            !parents_added_as_candidates.contains(nearest_untaken_page)) {
            const BoundaryTree::Node*& child =
                *next_child_to_check.TryEmplace(nearest_untaken_page, nearest_untaken_page->first_child).first;
            for (; child != nullptr; child = child->next_sibling) {
                if (child->OnHost() && !walked_by_taken_victims.contains(child) &&
                    !untaken_entries_of(*child).empty()) {
                    break;
                }
            }
            if (child == nullptr) {
                parents_added_as_candidates.insert(nearest_untaken_page);
                add_candidate(*nearest_untaken_page);
            }
        }
    }
    while (!shadow.Fits(block_demands)) {
        --num_placed_segments;
        const HostCache::HostSegmentRows& dropped = segments[num_placed_segments];
        for (std::size_t row = dropped.first_row; row < dropped.past_end_row; ++row) {
            --block_demands[group_ids[row]].blocks_by_bucket[static_cast<std::size_t>(buckets[row])];
        }
    }
    for (std::size_t v = victims.size(); v > 0; --v) {
        Victim& victim = victims[v - 1];
        if (victim.nearest_untaken_page != nullptr && pages_taken.contains(victim.nearest_untaken_page)) continue;
        for (const auto& [group_id, location] : victim.members) shadow.Restore(group_id, location);
        if (!shadow.Fits(block_demands)) {
            for (const auto& [group_id, location] : victim.members) shadow.Remove(group_id, location);
            continue;
        }
        victim.required = false;
        for (const BoundaryTree::Node* node : victim.nodes_with_page_taken) pages_taken.Erase(node);
    }
    OracleHostSegmentPlan plan{.num_placed = num_placed_segments};
    for (const Victim& victim : victims) {
        if (!victim.required) continue;
        for (const auto& [group_id, location] : victim.members) {
            plan.victims.push_back({group_id, location, victim.reason});
        }
    }
    return plan;
}

void AssertAcquireHostSegmentsMatchesOracle(CacheCoordinator& coordinator, std::span<const std::uint32_t> group_ids,
                                            std::span<const std::int32_t> buckets,
                                            std::span<const HostCache::HostSegmentRows> segments,
                                            std::vector<HostCache::HostAllocationBatch>& keep_allocated) {
    const CacheStore& store = coordinator.Store();
    const BlockPool& host = *store.HostPool();

    // Snapshot every Host key and its location before the plan mutates anything.
    std::vector<std::pair<CacheKey, CacheBlockLocation>> before_entries;
    for (const CacheGroup& group : store.Groups()) {
        group.Index().ForEachEntry(host, [&](const CacheKey& key, const PrefixCacheIndex::CachedBlockSnapshot& snap) {
            before_entries.emplace_back(key, snap.location);
        });
    }

    const OracleHostSegmentPlan expected =
        BruteForcePlanHostSegments(store, coordinator.Evictor(), coordinator.History(), group_ids, buckets, segments);
    const CacheEvictor::HostEvictionStats stats_before = coordinator.Evictor().HostEvictions();

    keep_allocated.push_back(coordinator.Host().AcquireHostSegments(group_ids, buckets, segments));
    const HostCache::HostAllocationBatch& actual = keep_allocated.back();
    const CacheEvictor::HostEvictionStats& stats_after = coordinator.Evictor().HostEvictions();

    const std::size_t expected_rows = expected.num_placed == 0 ? 0 : segments[expected.num_placed - 1].past_end_row;
    REQUIRE(actual.stats.allocated == expected_rows);
    for (std::size_t row = 0; row < group_ids.size(); ++row) {
        {
            INFO("row " << row);
            CHECK(static_cast<bool>(actual.blocks[row]) == (row < expected_rows));
        }
    }

    // Check exact set of evicted Host entries (accounting for State sibling cascades).
    std::set<std::pair<std::uint32_t, std::pair<std::int32_t, std::int32_t>>> expected_evicted;
    std::unordered_map<std::uint64_t, std::uint64_t> expected_reason_counts;
    const auto reason_id = [](CacheEvictor::HostEvictionCounts CacheEvictor::HostEvictionStats::*r) -> std::uint64_t {
        if (r == &CacheEvictor::HostEvictionStats::lru) return 1;
        if (r == &CacheEvictor::HostEvictionStats::duplicate) return 2;
        if (r == &CacheEvictor::HostEvictionStats::superseded) return 3;
        if (r == &CacheEvictor::HostEvictionStats::dead_entry) return 4;
        if (r == &CacheEvictor::HostEvictionStats::duplicate_kv) return 5;
        if (r == &CacheEvictor::HostEvictionStats::clean) return 6;
        return 0;
    };
    for (const OracleHostSegmentVictim& v : expected.victims) {
        const auto key_loc = std::pair{v.group_id, std::pair{v.location.lcm_block_id, v.location.slot_index}};
        if (expected_evicted.insert(key_loc).second) {
            ++expected_reason_counts[reason_id(v.reason)];
        }
    }
    for (const auto& [key, loc] : before_entries) {
        const bool should_be_gone =
            expected_evicted.contains(std::pair{key.group_id, std::pair{loc.lcm_block_id, loc.slot_index}});
        {
            INFO("group=" << key.group_id << " hash=" << key.content_hash.ToString() << " lcm=" << loc.lcm_block_id);
            CHECK(coordinator.Host().ContainsHostCachedBlock(key) == !should_be_gone);
        }
    }
    for (const auto reason :
         {&CacheEvictor::HostEvictionStats::lru, &CacheEvictor::HostEvictionStats::duplicate,
          &CacheEvictor::HostEvictionStats::superseded, &CacheEvictor::HostEvictionStats::dead_entry,
          &CacheEvictor::HostEvictionStats::duplicate_kv, &CacheEvictor::HostEvictionStats::clean}) {
        const std::uint64_t actual_delta = (stats_after.*reason).blocks - (stats_before.*reason).blocks;
        {
            INFO("reason_id=" << reason_id(reason));
            CHECK(actual_delta == expected_reason_counts[reason_id(reason)]);
        }
    }
    CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(coordinator).empty());
}

// Exercises lazy pin suspension + observer resume, Relocate on a suspended
// Host State block, runtime checkpoint-demotion toggling with Disk-clean +
// demoted entries, per-State-group epoch skew, out-of-order LinkPublication
// after Host State registration, and CheckpointAging StaysAged transitions.
TEST_CASE("HostSegmentIndexedOracleTest.PinSuspensionRelocateDemoteToggleDiskCleanAndAgingMatchOracle") {
    constexpr std::int32_t kP = 4;
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = kP},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    BlockPool device{64, {4, 1, 1, 1}};
    BlockPool host{64, {4, 1, 1, 1}};
    BlockPool disk{64, {4, 1, 1, 1}};
    auto coordinator = MakeCoordinator(specs, kP, device, /*enable_l3_storage=*/false, &host, &disk,
                                       /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                       /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/4);
    coordinator.SetCheckpointDemotion(true);
    auto cfg = PrefixCacheEvictionConfig::Lru();
    cfg.evict_host_tail_checkpoints_first = true;
    coordinator.ConfigureEviction(std::move(cfg));

    auto publish_to_host = [&](const std::vector<std::int32_t>& tokens, bool evict_device, bool copy_disk_kv,
                               bool copy_disk_state) {
        const std::int32_t full_pages = static_cast<std::int32_t>(tokens.size()) / kP;
        const std::int32_t tail_tok = static_cast<std::int32_t>(tokens.size()) % kP;
        std::vector<std::vector<std::int32_t>> page_vecs;
        for (std::int32_t p = 0; p < full_pages; ++p) {
            page_vecs.emplace_back(tokens.begin() + p * kP, tokens.begin() + (p + 1) * kP);
        }
        const std::vector<std::string> hashes = ContentHashes(page_vecs);
        std::optional<TailPublication> tail;
        if (tail_tok > 0) {
            tail = TailPublication{
                .tail_tokens = tail_tok,
                .hash = ContentHash{HashPrefixPage(token_span(tokens).subspan(full_pages * kP), hashes.back())},
            };
        }
        std::vector<BlockTable> tables(4);
        const auto admit = AdmitForTest(coordinator, tables, static_cast<std::int32_t>(tokens.size()));
        CHECK(admit.has_value());
        coordinator.CacheCompletedBlocks(
            tables,
            RequestProgress{.completed_pages = CompletedPages{.tokens = tokens,
                                                              .prefix_hashes = hashes,
                                                              .first_new_prefix_page = 0,
                                                              .tail = tail,
                                                              .publish_state = true,
                                                              .boundary_kind = CacheBoundaryKind::kEndpoint},
                            .num_computed_tokens = static_cast<std::int32_t>(tokens.size())},
            admit->access_epoch);
        coordinator.Free(tables);

        std::vector<std::pair<std::string, std::int32_t>> boundaries;
        for (const std::string& h : hashes) boundaries.emplace_back(h, 0);
        if (tail) boundaries.emplace_back(tail->hash.ToString(), tail->tail_tokens);
        for (const auto& [h, tt] : boundaries) {
            coordinator.Store().ForEachBoundaryKey(Key(h, 0), tt, [&](std::size_t g, const CacheKey& key) {
                const auto dev_loc = CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, g, key);
                if (!dev_loc) return;
                const auto meta = coordinator.GroupPrefixIndex(g).MetadataFor(device, *dev_loc);
                if (!coordinator.Host().ContainsHostCachedBlock(key)) {
                    CacheBlockRef hb = host.AcquireBlock(key.group_id);
                    coordinator.Host().CacheHostBlock(hb, key, meta);
                }
                const bool mirror = coordinator.GroupIsState(g) ? copy_disk_state : copy_disk_kv;
                if (mirror && !coordinator.Disk().ContainsDiskCachedBlock(key)) {
                    CacheBlockRef db = disk.AcquireBlock(key.group_id);
                    coordinator.Disk().CacheDiskBlock(db, key, *meta);
                }
            });
        }
        if (evict_device) {
            for (const auto& [h, tt] : boundaries) {
                coordinator.Store().ForEachBoundaryKey(Key(h, 0), tt, [&](std::size_t g, const CacheKey& key) {
                    if (const auto dev_loc = CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, g, key)) {
                        CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, key.group_id, *dev_loc);
                    }
                });
            }
            (void)coordinator.TakeEvictedSegments();
        }
        return tail ? tail->hash.ToString() : hashes.back();
    };

    // 1. Pinned single-group State checkpoint (verifies lazy suspension, Relocate, and resume).
    const std::string pinned_ckpt =
        publish_to_host(MakeTokens(4 * kP, 10), /*evict_device=*/true, /*copy_disk_kv=*/false, false);
    // 2. Clean-on-Disk State whose KV is dirty (`takes_dirty` drops to kHostOnly).
    (void)publish_to_host(MakeTokens(4 * kP, 100), /*evict_device=*/true, /*copy_disk_kv=*/false, true);
    // 3. Fully Disk-clean aligned checkpoint (remains in kClean).
    const std::string clean_ckpt =
        publish_to_host(MakeTokens(4 * kP, 200), /*evict_device=*/true, /*copy_disk_kv=*/true, true);
    // 4. Demoted + Disk-clean checkpoint (kDemoted when demotion on, kClean when toggled off).
    const std::string demoted_clean_ckpt =
        publish_to_host(MakeTokens(4 * kP, 300), /*evict_device=*/true, /*copy_disk_kv=*/true, true);
    for (std::uint32_t g : {1u, 2u, 3u}) {
        REQUIRE(coordinator.DemoteEntries(std::array{Key(demoted_clean_ckpt, g)}) == 1);
    }
    // 5. Partially demoted checkpoint (only group 1 demoted -> stays kHostTailCheckpoint, not kDemoted).
    const std::string partial_demoted_tail =
        publish_to_host(MakeTokens(4 * kP + 2, 400), /*evict_device=*/true, false, false);
    REQUIRE(coordinator.DemoteEntries(std::array{Key(partial_demoted_tail, 1)}) == 1);
    // 6. Per-State-group epoch skew: refresh only State group 3 on a newer boundary.
    const std::string skewed_ckpt = publish_to_host(MakeTokens(4 * kP, 500), /*evict_device=*/true, false, false);
    {
        const CacheKey k3 = Key(skewed_ckpt, 3);
        CacheBlockRef b3 = coordinator.Store().AcquireHostCachedBlock(k3);
        REQUIRE(b3);
        const std::uint64_t high_epoch = CacheCoordinatorTestAccess::NextAccessEpoch(coordinator) + 50;
        coordinator.GroupPrefixIndex(3).TouchExisting(host, std::span{&k3, 1}, std::span{&b3, 1}, high_epoch, nullptr,
                                                      /*promote_slru=*/false);
    }
    // 7. Out-of-order Host State registered before LinkPublication (boundary_tokens 0 -> linked).
    const std::vector<std::int32_t> unlinked_tokens = MakeTokens(4 * kP + 2, 600);
    std::vector<std::vector<std::int32_t>> unlinked_pages;
    for (std::int32_t p = 0; p < 4; ++p) {
        unlinked_pages.emplace_back(unlinked_tokens.begin() + p * kP, unlinked_tokens.begin() + (p + 1) * kP);
    }
    const std::vector<std::string> unlinked_hashes = ContentHashes(unlinked_pages);
    const TailPublication unlinked_tail{
        .tail_tokens = 2,
        .hash = ContentHash{HashPrefixPage(token_span(unlinked_tokens).subspan(4 * kP), unlinked_hashes.back())},
    };
    for (std::uint32_t g : {1u, 2u, 3u}) {
        CacheBlockRef hb = host.AcquireBlock(g);
        coordinator.Host().CacheHostBlock(hb, Key(unlinked_tail.hash.ToString(), g), std::nullopt);
    }
    {
        auto pub_hold = coordinator.Store().Boundaries().LinkPublication(
            CompletedPages{.prefix_hashes = unlinked_hashes, .first_new_prefix_page = 0, .tail = unlinked_tail});
        coordinator.Evictor().RecordTail(ContentHash{unlinked_hashes.back()}, unlinked_tail);
    }

    // Hold all remaining free Host capacity so every placement must evict.
    std::vector<CacheBlockRef> cap_hold = host.AcquireBlocks(0, host.NumFreeSlots(0));
    // Keep one spare State block for testing Relocate before consuming the rest.
    CacheBlockRef relocate_dst = host.AcquireBlock(2);
    REQUIRE(relocate_dst);
    for (CacheBlockRef& b : host.AcquireBlocks(1, host.NumEmptyLcmBlocks())) {
        cap_hold.push_back(std::move(b));
    }
    REQUIRE(host.NumEmptyLcmBlocks() == 0);

    // Pin State group 2 of `pinned_ckpt`, trigger placement -> must suspend `pinned_ckpt` cleanly.
    CacheBlockRef state_pin = coordinator.Store().AcquireHostCachedBlock(Key(pinned_ckpt, 2));
    REQUIRE(state_pin);
    const std::array<std::uint32_t, 3> req_groups{1, 2, 3};
    const std::array<std::int32_t, 3> req_buckets{0, 0, 0};
    const std::array req_segments{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 3}};
    std::vector<HostCache::HostAllocationBatch> allocated;

    // First round: demoted_clean_ckpt leaves (kDemoted).
    AssertAcquireHostSegmentsMatchesOracle(coordinator, req_groups, req_buckets, req_segments, allocated);
    CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(Key(demoted_clean_ckpt, 1)));

    // Toggle checkpoint demotion off -> verify next rounds still match brute-force oracle.
    coordinator.SetCheckpointDemotion(false);
    // Clean checkpoint leaves (takes_dirty_ckpt drops to kHostOnly).
    AssertAcquireHostSegmentsMatchesOracle(coordinator, req_groups, req_buckets, req_segments, allocated);
    CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(Key(clean_ckpt, 1)));
    // Tail-first checkpoints leave ahead of aligned checkpoints.
    AssertAcquireHostSegmentsMatchesOracle(coordinator, req_groups, req_buckets, req_segments, allocated);
    AssertAcquireHostSegmentsMatchesOracle(coordinator, req_groups, req_buckets, req_segments, allocated);
    // Now `pinned_ckpt` (oldest aligned) is encountered and lazily suspended; `takes_dirty_ckpt` leaves instead.
    AssertAcquireHostSegmentsMatchesOracle(coordinator, req_groups, req_buckets, req_segments, allocated);
    const BoundaryTree::Node* pinned_node = coordinator.Store().Boundaries().Find(ContentHash{pinned_ckpt});
    REQUIRE(pinned_node != nullptr);
    CHECK(pinned_node->IsHostStateSuspended());

    // Relocate the suspended pinned block onto `relocate_dst` and release both pins -> must resume cleanly.
    const CacheBlockLocation old_pin_loc = state_pin->Location();
    coordinator.GroupPrefixIndex(2).Relocate(host, old_pin_loc, relocate_dst);
    CHECK_FALSE(pinned_node->IsHostStateSuspended());
    state_pin.reset();
    relocate_dst.reset();

    // `pinned_ckpt` is now unpinned and older than `skewed_ckpt`, so it leaves next.
    AssertAcquireHostSegmentsMatchesOracle(coordinator, req_groups, req_buckets, req_segments, allocated);
    CHECK_FALSE(coordinator.Host().ContainsHostCachedBlock(Key(pinned_ckpt, 1)));
    CHECK(coordinator.Host().ContainsHostCachedBlock(Key(skewed_ckpt, 1)));

    // InvalidateDiskEntries + final drain must stay 100% consistent with oracle.
    coordinator.Evictor().InvalidateDiskEntries();
    AssertAcquireHostSegmentsMatchesOracle(coordinator, req_groups, req_buckets, req_segments, allocated);
    CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(coordinator).empty());
}

// Randomized multi-config fuzzing comparing HostCache::AcquireHostSegments
// directly against BruteForcePlanHostSegments across all combinations of
// tail-first, checkpoint demotion, Disk tier, and checkpoint aging.
TEST_CASE("HostSegmentIndexedOracleTest.RandomizedMultiConfigFuzzMatchesBruteForceOracle") {
    constexpr std::int32_t kP = 4;
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = kP},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    std::mt19937 rng(20260412);
    for (int config_bits = 0; config_bits < 16; ++config_bits) {
        const bool tail_first = (config_bits & 1) != 0;
        const bool demotes = (config_bits & 2) != 0;
        const bool has_disk = (config_bits & 4) != 0;
        const std::int32_t retention_reqs = (config_bits & 8) != 0 ? 3 : 0;
        INFO("tail_first=" << tail_first << " demotes=" << demotes << " has_disk=" << has_disk
                           << " retention=" << retention_reqs);

        BlockPool device{128, {4, 1, 1}};
        BlockPool host{128, {4, 1, 1}};
        std::optional<BlockPool> disk;
        if (has_disk) disk.emplace(128, std::vector<std::int32_t>{4, 1, 1});
        auto coordinator =
            MakeCoordinator(specs, kP, device, /*enable_l3_storage=*/false, &host, has_disk ? &*disk : nullptr,
                            /*snapshot_pool=*/nullptr,
                            /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true, retention_reqs);
        auto cfg = PrefixCacheEvictionConfig::Lru();
        cfg.evict_host_tail_checkpoints_first = tail_first;
        coordinator.ConfigureEviction(std::move(cfg));
        coordinator.SetCheckpointDemotion(demotes);

        // Build 18 branching aligned & tail sessions over 3 shared trunks.
        std::vector<std::vector<std::int32_t>> trunks;
        for (int t = 0; t < 3; ++t) trunks.push_back(MakeTokens(4 * kP, 1000 * (t + 1)));
        std::vector<std::string> checkpoint_hashes;
        std::vector<CacheKey> all_host_keys;

        for (int s = 0; s < 18; ++s) {
            const int trunk_idx = s % 3;
            const int shared_pages = static_cast<int>(rng() % 3);
            const int extra_pages = 1 + static_cast<int>(rng() % 3);
            const int tail_tok = (rng() % 2 == 0) ? 0 : (1 + static_cast<int>(rng() % (kP - 1)));
            std::vector<std::int32_t> tokens = MakeTokens((shared_pages + extra_pages) * kP + tail_tok, 5000 + s * 50);
            std::copy_n(trunks[static_cast<std::size_t>(trunk_idx)].begin(), shared_pages * kP, tokens.begin());
            const std::int32_t full_pages = static_cast<std::int32_t>(tokens.size()) / kP;
            std::vector<std::vector<std::int32_t>> pages;
            for (std::int32_t p = 0; p < full_pages; ++p) {
                pages.emplace_back(tokens.begin() + p * kP, tokens.begin() + (p + 1) * kP);
            }
            const std::vector<std::string> hashes = ContentHashes(pages);
            std::optional<TailPublication> tail;
            if (tail_tok > 0) {
                tail = TailPublication{
                    .tail_tokens = tail_tok,
                    .hash = ContentHash{HashPrefixPage(token_span(tokens).subspan(full_pages * kP), hashes.back())},
                };
            }
            std::vector<BlockTable> tables(3);
            const auto admit = AdmitForTest(coordinator, tables, static_cast<std::int32_t>(tokens.size()));
            REQUIRE(admit.has_value());
            coordinator.CacheCompletedBlocks(
                tables,
                RequestProgress{.completed_pages = CompletedPages{.tokens = tokens,
                                                                  .prefix_hashes = hashes,
                                                                  .first_new_prefix_page = 0,
                                                                  .tail = tail,
                                                                  .publish_state = true,
                                                                  .boundary_kind = CacheBoundaryKind::kEndpoint},
                                .num_computed_tokens = static_cast<std::int32_t>(tokens.size())},
                admit->access_epoch);
            coordinator.Free(tables);

            std::vector<std::pair<std::string, std::int32_t>> boundaries;
            for (const std::string& h : hashes) boundaries.emplace_back(h, 0);
            if (tail) boundaries.emplace_back(tail->hash.ToString(), tail->tail_tokens);
            const bool partial_state = (rng() % 7 == 0);
            const bool copy_disk_kv = has_disk && (rng() % 2 == 0);
            const bool copy_disk_state = has_disk && (rng() % 2 == 0);
            for (const auto& [h, tt] : boundaries) {
                coordinator.Store().ForEachBoundaryKey(Key(h, 0), tt, [&](std::size_t g, const CacheKey& key) {
                    if (partial_state && g == 2) return;
                    const auto dev_loc = CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, g, key);
                    if (!dev_loc) return;
                    const auto meta = coordinator.GroupPrefixIndex(g).MetadataFor(device, *dev_loc);
                    if (!coordinator.Host().ContainsHostCachedBlock(key)) {
                        CacheBlockRef hb = host.AcquireBlock(key.group_id);
                        coordinator.Host().CacheHostBlock(hb, key, meta);
                        all_host_keys.push_back(key);
                    }
                    const bool mirror = coordinator.GroupIsState(g) ? copy_disk_state : copy_disk_kv;
                    if (mirror && !coordinator.Disk().ContainsDiskCachedBlock(key)) {
                        CacheBlockRef db = disk->AcquireBlock(key.group_id);
                        coordinator.Disk().CacheDiskBlock(db, key, *meta);
                    }
                });
            }
            const std::string ckpt_hash = tail ? tail->hash.ToString() : hashes.back();
            checkpoint_hashes.push_back(ckpt_hash);

            // Randomly keep on Device (duplicate), partially evict Device, or fully evict Device.
            const int dev_action = static_cast<int>(rng() % 4);
            if (dev_action < 2) {
                for (const auto& [h, tt] : boundaries) {
                    coordinator.Store().ForEachBoundaryKey(Key(h, 0), tt, [&](std::size_t g, const CacheKey& key) {
                        if (const auto loc = CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, g, key)) {
                            CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, key.group_id, *loc);
                        }
                    });
                }
                (void)coordinator.TakeEvictedSegments();
            } else if (dev_action == 2) {
                // Evict only State on Device (leaves Host KV duplicate candidates).
                if (const auto loc = CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, 1, Key(ckpt_hash, 1))) {
                    CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, 1, *loc);
                }
                (void)coordinator.TakeEvictedSegments();
            }

            // Randomly demote all or one State group, or touch with a skewed epoch.
            const int state_mut = static_cast<int>(rng() % 5);
            if (state_mut == 0) {
                coordinator.DemoteEntries(std::array{Key(ckpt_hash, 1), Key(ckpt_hash, 2)});
            } else if (state_mut == 1) {
                coordinator.DemoteEntries(std::array{Key(ckpt_hash, 1)});
            } else if (state_mut == 2) {
                const CacheKey k2 = Key(ckpt_hash, 2);
                if (CacheBlockRef b2 = coordinator.Store().AcquireHostCachedBlock(k2)) {
                    coordinator.GroupPrefixIndex(2).TouchExisting(
                        host, std::span{&k2, 1}, std::span{&b2, 1},
                        CacheCoordinatorTestAccess::NextAccessEpoch(coordinator), nullptr, /*promote_slru=*/false);
                }
            }
        }

        // Randomly pin a few Host entries (mix of State and KV pins) and fill free Host capacity.
        std::vector<CacheBlockRef> pins;
        for (const CacheKey& key : all_host_keys) {
            if (rng() % 11 == 0) {
                if (CacheBlockRef ref = coordinator.Store().AcquireHostCachedBlock(key)) {
                    pins.push_back(std::move(ref));
                }
            }
        }
        std::vector<CacheBlockRef> cap_hold = host.AcquireBlocks(0, host.NumFreeSlots(0));
        for (CacheBlockRef& b : host.AcquireBlocks(1, host.NumEmptyLcmBlocks())) {
            cap_hold.push_back(std::move(b));
        }
        REQUIRE(host.NumEmptyLcmBlocks() == 0);
        REQUIRE(CacheCoordinatorTestAccess::BoundaryTreeMismatches(coordinator).empty());

        // Run 6 consecutive multi-segment Host allocations, unpinning half the
        // pins mid-way so lazy pin suspension + automatic resume is exercised.
        std::vector<HostCache::HostAllocationBatch> allocated;
        for (int round = 0; round < 6; ++round) {
            if (round == 3 && !pins.empty()) {
                pins.resize(pins.size() / 2);
            }
            if (round == 4) {
                coordinator.SetCheckpointDemotion(!coordinator.Evictor().DemotesCheckpoints());
            }
            std::vector<std::uint32_t> groups;
            std::vector<HostCache::HostSegmentRows> segs;
            const int num_segs = 1 + static_cast<int>(rng() % 3);
            for (int seg = 0; seg < num_segs; ++seg) {
                const std::size_t first = groups.size();
                const int kv_cnt = static_cast<int>(rng() % 4);
                for (int k = 0; k < kv_cnt; ++k) groups.push_back(0);
                if (rng() % 3 != 0) {
                    groups.push_back(1);
                    groups.push_back(2);
                } else if (kv_cnt == 0) {
                    groups.push_back(0);
                }
                segs.push_back(HostCache::HostSegmentRows{.first_row = first, .past_end_row = groups.size()});
            }
            const std::vector<std::int32_t> buckets(groups.size(), 0);
            AssertAcquireHostSegmentsMatchesOracle(coordinator, groups, buckets, segs, allocated);
        }
    }
}

TEST_CASE("HostSegmentIndexedOracleTest.NonzeroRetentionTailFirstAndDiskCasesMatchOracle") {
    // Exercises nonzero checkpoint retention across three modes where a
    // single min_aged_class bound would otherwise drain every aged checkpoint:
    // (0) tail-first with aged aligned checkpoints and recent tails,
    // (1) Disk tier with recent clean copies and aged dirty checkpoints,
    // (2) Disk tier with zero clean copies and aged dirty checkpoints.
    for (int scenario = 0; scenario < 3; ++scenario) {
        INFO("scenario=" + std::to_string(scenario));
        const bool tail_first = (scenario == 0);
        const bool has_disk = (scenario >= 1);
        const bool mirror_recent_clean = (scenario == 1);

        const std::vector<CacheGroupSpec> specs{
            {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = 4},
            {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
            {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        };
        const std::vector<std::int32_t> packing{4, 1, 1};
        BlockPool device{64, packing};
        BlockPool host{128, packing};
        std::optional<BlockPool> disk;
        if (has_disk) disk.emplace(128, packing);

        auto coordinator = MakeCoordinator(specs, /*prefix_granularity=*/4, device, /*enable_l3_storage=*/false, &host,
                                           has_disk ? &*disk : nullptr, /*snapshot_pool=*/nullptr,
                                           /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true,
                                           /*checkpoint_retention_requests=*/1024);
        if (tail_first) {
            auto cfg = PrefixCacheEvictionConfig::Lru();
            cfg.evict_host_tail_checkpoints_first = true;
            coordinator.ConfigureEviction(std::move(cfg));
        }

        // Install 8 four-turn aligned sessions (turns 0..2 become aged at distances 3, 2, 1).
        for (int s = 0; s < 8; ++s) {
            std::vector<std::int32_t> tokens(16);
            for (std::size_t t = 0; t < tokens.size(); ++t) tokens[t] = (s + 1) * 100 + static_cast<std::int32_t>(t);
            std::vector<std::string> hashes;
            ContentHash prior;
            for (int p = 0; p < 4; ++p) {
                prior = HashPrefixPage(std::span{tokens}.subspan(static_cast<std::size_t>(p) * 4, 4), prior);
                hashes.push_back(prior.ToString());
            }
            for (int turn = 1; turn <= 4; ++turn) {
                std::vector<BlockTable> tables(3);
                auto probe = coordinator.Prober().ProbePrefix(std::span{hashes}.first(static_cast<std::size_t>(turn)));
                const std::int32_t matched_pages = probe.device.full_page_tokens / 4;
                const std::vector<GroupDemand> demands{
                    {.table = &tables[0], .extent = DenseGrowth{turn * 4}},
                    {.table = &tables[1], .extent = StateStep{StateStep::Kind::kRotate}},
                    {.table = &tables[2], .extent = StateStep{StateStep::Kind::kRotate}},
                };
                const AdmissionOutcome outcome = coordinator.Admit(std::move(probe), demands, RequestProgress{}, {},
                                                                   std::nullopt, std::nullopt, {}, {});
                const auto* admit = std::get_if<AdmissionResult>(&outcome);
                REQUIRE(admit != nullptr);
                coordinator.CacheCompletedBlocks(
                    tables,
                    RequestProgress{
                        .completed_pages =
                            CompletedPages{.tokens = std::span{tokens}.first(static_cast<std::size_t>(turn) * 4),
                                           .prefix_hashes = std::span{hashes}.first(static_cast<std::size_t>(turn)),
                                           .first_new_prefix_page = matched_pages,
                                           .publish_state = true,
                                           .boundary_kind = CacheBoundaryKind::kEndpoint},
                        .num_computed_tokens = turn * 4},
                    admit->access_epoch);
                coordinator.Free(tables);
            }
            const bool copy_clean = mirror_recent_clean && s >= 6;
            for (const std::string& h : hashes) {
                coordinator.Store().ForEachBoundaryKey(Key(h, 0), 0, [&](std::size_t g, const CacheKey& key) {
                    const auto dev_loc = CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, g, key);
                    if (!dev_loc) return;
                    const auto meta = coordinator.GroupPrefixIndex(g).MetadataFor(device, *dev_loc);
                    if (!coordinator.Host().ContainsHostCachedBlock(key)) {
                        CacheBlockRef hb = host.AcquireBlock(key.group_id);
                        coordinator.Host().CacheHostBlock(hb, key, meta);
                    }
                    if (copy_clean && !coordinator.Disk().ContainsDiskCachedBlock(key)) {
                        CacheBlockRef db = disk->AcquireBlock(key.group_id);
                        coordinator.Disk().CacheDiskBlock(db, key, *meta);
                    }
                    CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, key.group_id, *dev_loc);
                });
            }
            (void)coordinator.TakeEvictedSegments();
        }

        // In tail-first scenario, add 2 recent tail sessions at newer epochs.
        if (tail_first) {
            for (int s = 0; s < 2; ++s) {
                std::vector<std::int32_t> tokens(6);
                for (std::size_t t = 0; t < tokens.size(); ++t)
                    tokens[t] = (s + 50) * 100 + static_cast<std::int32_t>(t);
                const ContentHash h0 = HashPrefixPage(std::span{tokens}.first(4), ContentHash{});
                const ContentHash ht = HashPrefixPage(std::span{tokens}.subspan(4, 2), h0);
                const std::vector<std::string> hashes{h0.ToString()};
                const TailPublication tail{.tail_tokens = 2, .hash = ht};
                std::vector<BlockTable> tables(3);
                const std::vector<GroupDemand> demands{
                    {.table = &tables[0], .extent = DenseGrowth{6}},
                    {.table = &tables[1], .extent = StateStep{StateStep::Kind::kRotate}},
                    {.table = &tables[2], .extent = StateStep{StateStep::Kind::kRotate}},
                };
                const AdmissionOutcome outcome =
                    coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{}, {},
                                      std::nullopt, std::nullopt, {}, {});
                const auto* admit = std::get_if<AdmissionResult>(&outcome);
                REQUIRE(admit != nullptr);
                coordinator.CacheCompletedBlocks(
                    tables,
                    RequestProgress{.completed_pages = CompletedPages{.tokens = tokens,
                                                                      .prefix_hashes = hashes,
                                                                      .first_new_prefix_page = 0,
                                                                      .tail = tail,
                                                                      .publish_state = true,
                                                                      .boundary_kind = CacheBoundaryKind::kEndpoint},
                                    .num_computed_tokens = 6},
                    admit->access_epoch);
                coordinator.Free(tables);
                for (const auto& [h, tt] :
                     std::array<std::pair<std::string, std::int32_t>, 2>{{{h0.ToString(), 0}, {ht.ToString(), 2}}}) {
                    coordinator.Store().ForEachBoundaryKey(Key(h, 0), tt, [&](std::size_t g, const CacheKey& key) {
                        const auto dev_loc = CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, g, key);
                        if (!dev_loc) return;
                        const auto meta = coordinator.GroupPrefixIndex(g).MetadataFor(device, *dev_loc);
                        CacheBlockRef hb = host.AcquireBlock(key.group_id);
                        coordinator.Host().CacheHostBlock(hb, key, meta);
                        CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, key.group_id, *dev_loc);
                    });
                }
                (void)coordinator.TakeEvictedSegments();
            }
        }

        std::vector<CacheBlockRef> cap_hold = host.AcquireBlocks(0, host.NumFreeSlots(0));
        for (CacheBlockRef& b : host.AcquireBlocks(1, host.NumEmptyLcmBlocks())) cap_hold.push_back(std::move(b));
        REQUIRE(host.NumEmptyLcmBlocks() == 0);
        REQUIRE(CacheCoordinatorTestAccess::BoundaryTreeMismatches(coordinator).empty());

        std::vector<HostCache::HostAllocationBatch> allocated;
        const std::vector<std::uint32_t> groups{0, 0, 1, 2};
        const std::vector<std::int32_t> buckets(groups.size(), 0);
        const std::vector<HostCache::HostSegmentRows> segs{{.first_row = 0, .past_end_row = groups.size()}};
        for (int round = 0; round < 5; ++round) {
            AssertAcquireHostSegmentsMatchesOracle(coordinator, groups, buckets, segs, allocated);
        }
    }
}

TEST_CASE("HostSegmentIndexedOracleTest.GdsDisablesHostStateRankingWhileKeepingSharedTrackers") {
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 4},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    const std::vector<std::int32_t> packing{2, 1};
    BlockPool device{16, packing};
    BlockPool host{16, packing};
    auto coordinator = MakeCoordinator(specs, /*prefix_granularity=*/4, device, /*enable_l3_storage=*/false, &host,
                                       /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                       /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true,
                                       /*checkpoint_retention_requests=*/0);
    CHECK(coordinator.Store().Boundaries().RanksHostStateSegments());
    coordinator.ConfigureEviction(PrefixCacheEvictionConfig::Gds(PrefillCost{0.25, 0.0}));
    CHECK_FALSE(coordinator.Store().Boundaries().RanksHostStateSegments());

    const std::vector<std::int32_t> tokens{1, 2, 3, 4};
    const ContentHash h0 = HashPrefixPage(tokens, ContentHash{});
    const std::vector<std::string> hashes{h0.ToString()};
    std::vector<BlockTable> tables(2);
    const std::vector<GroupDemand> demands{
        {.table = &tables[0], .extent = DenseGrowth{4}},
        {.table = &tables[1], .extent = StateStep{StateStep::Kind::kRotate}},
    };
    const AdmissionOutcome outcome = coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{},
                                                       {}, std::nullopt, std::nullopt, {}, {});
    const auto* admit = std::get_if<AdmissionResult>(&outcome);
    REQUIRE(admit != nullptr);
    coordinator.CacheCompletedBlocks(
        tables,
        RequestProgress{.completed_pages = CompletedPages{.tokens = tokens,
                                                          .prefix_hashes = hashes,
                                                          .first_new_prefix_page = 0,
                                                          .publish_state = true,
                                                          .boundary_kind = CacheBoundaryKind::kEndpoint},
                        .num_computed_tokens = 4},
        admit->access_epoch);
    coordinator.Free(tables);

    for (std::uint32_t g = 0; g < 2; ++g) {
        const CacheKey key = Key(h0.ToString(), g);
        const auto dev_loc = CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, g, key);
        REQUIRE(dev_loc.has_value());
        const auto meta = coordinator.GroupPrefixIndex(g).MetadataFor(device, *dev_loc);
        CacheBlockRef hb = host.AcquireBlock(g);
        coordinator.Host().CacheHostBlock(hb, key, meta);
    }

    CHECK_FALSE(coordinator.Store().Boundaries().RanksHostStateSegments());
    CHECK(coordinator.LatestStateAccessEpoch(h0) == admit->access_epoch);
    const BoundaryTree::Node* node = coordinator.Store().Boundaries().Find(h0);
    REQUIRE(node != nullptr);
    CHECK(node->HasCheckpoint(BoundaryTree::kDevice));
    CHECK(node->HasCheckpoint(BoundaryTree::kHost));
    CHECK(node->HostStateMembers().empty());
    CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(coordinator).empty());
}

TEST_CASE("HostSegmentIndexedOracleTest.SingleHostTailReplacementKeepsDeviceEpochIndexSeeded") {
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 4},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    const std::vector<std::int32_t> packing{2, 1};
    BlockPool device{32, packing};
    BlockPool host{16, packing};
    auto coordinator = MakeCoordinator(specs, /*prefix_granularity=*/4, device, /*enable_l3_storage=*/false, &host,
                                       /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                       /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true,
                                       /*checkpoint_retention_requests=*/0);
    auto cfg = PrefixCacheEvictionConfig::Lru();
    cfg.evict_host_tail_checkpoints_first = true;
    coordinator.ConfigureEviction(std::move(cfg));

    // Keep one resident Device checkpoint so device_ckpts_by_epoch has an entry.
    const std::vector<std::int32_t> dev_tokens{1, 2, 3, 4};
    const ContentHash dev_h0 = HashPrefixPage(dev_tokens, ContentHash{});
    const std::vector<std::string> dev_hashes{dev_h0.ToString()};
    std::vector<BlockTable> dev_tables(2);
    const AdmissionOutcome dev_outcome = coordinator.Admit(
        coordinator.Prober().ProbePrefix({}),
        std::array<GroupDemand, 2>{{{.table = &dev_tables[0], .extent = DenseGrowth{4}},
                                    {.table = &dev_tables[1], .extent = StateStep{StateStep::Kind::kRotate}}}},
        RequestProgress{}, {}, std::nullopt, std::nullopt, {}, {});
    const auto* dev_admit = std::get_if<AdmissionResult>(&dev_outcome);
    REQUIRE(dev_admit != nullptr);
    coordinator.CacheCompletedBlocks(
        dev_tables,
        RequestProgress{.completed_pages = CompletedPages{.tokens = dev_tokens,
                                                          .prefix_hashes = dev_hashes,
                                                          .first_new_prefix_page = 0,
                                                          .publish_state = true,
                                                          .boundary_kind = CacheBoundaryKind::kEndpoint},
                        .num_computed_tokens = 4},
        dev_admit->access_epoch);
    coordinator.Free(dev_tables);

    // Repeatedly install and evict a single Host tail; the Device epoch index
    // stays seeded once populated instead of clearing on each last-tail removal.
    for (int iter = 0; iter < 3; ++iter) {
        const std::vector<std::int32_t> tokens{100 + iter, 101 + iter, 102 + iter, 103 + iter, 200 + iter, 201 + iter};
        const ContentHash h0 = HashPrefixPage(std::span{tokens}.first(4), ContentHash{});
        const ContentHash ht = HashPrefixPage(std::span{tokens}.subspan(4, 2), h0);
        const std::vector<std::string> hashes{h0.ToString()};
        const TailPublication tail{.tail_tokens = 2, .hash = ht};
        std::vector<BlockTable> tables(2);
        const AdmissionOutcome outcome = coordinator.Admit(
            coordinator.Prober().ProbePrefix({}),
            std::array<GroupDemand, 2>{{{.table = &tables[0], .extent = DenseGrowth{6}},
                                        {.table = &tables[1], .extent = StateStep{StateStep::Kind::kRotate}}}},
            RequestProgress{}, {}, std::nullopt, std::nullopt, {}, {});
        const auto* admit = std::get_if<AdmissionResult>(&outcome);
        REQUIRE(admit != nullptr);
        coordinator.CacheCompletedBlocks(
            tables,
            RequestProgress{.completed_pages = CompletedPages{.tokens = tokens,
                                                              .prefix_hashes = hashes,
                                                              .first_new_prefix_page = 0,
                                                              .tail = tail,
                                                              .publish_state = true,
                                                              .boundary_kind = CacheBoundaryKind::kEndpoint},
                            .num_computed_tokens = 6},
            admit->access_epoch);
        coordinator.Free(tables);

        const CacheKey tk = Key(ht.ToString(), 1);
        const auto dev_loc = CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, 1, tk);
        REQUIRE(dev_loc.has_value());
        const auto meta = coordinator.GroupPrefixIndex(1).MetadataFor(device, *dev_loc);
        {
            CacheBlockRef hb = host.AcquireBlock(1);
            coordinator.Host().CacheHostBlock(hb, tk, meta);
        }
        CHECK_FALSE(coordinator.Store().Boundaries().DeviceCheckpointsAtStateEpoch(dev_admit->access_epoch).empty());

        REQUIRE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coordinator, tk));
        // Device epoch index remains populated even after the sole Host tail leaves.
        CHECK_FALSE(coordinator.Store().Boundaries().DeviceCheckpointsAtStateEpoch(dev_admit->access_epoch).empty());
        CHECK(coordinator.Store().Boundaries().ActiveSupersededTailEpochs().empty());
        CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(coordinator).empty());
    }

    coordinator.ClearCache();
    CHECK(coordinator.Store().Boundaries().DeviceCheckpointsAtStateEpoch(dev_admit->access_epoch).empty());
    CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(coordinator).empty());
}

TEST_CASE("HostSegmentIndexedOracleTest.ZeroRetentionSkipsAgedHostStateBucketsAcrossMultiTurnSessions") {
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = 4},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    const std::vector<std::int32_t> packing{4, 1};
    BlockPool device{32, packing};
    BlockPool host{32, packing};
    auto coordinator = MakeCoordinator(specs, /*prefix_granularity=*/4, device, /*enable_l3_storage=*/false, &host,
                                       /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                       /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true,
                                       /*checkpoint_retention_requests=*/0);
    CHECK(coordinator.Store().Boundaries().RanksHostStateSegments());
    CHECK_FALSE(coordinator.Store().Boundaries().TracksAgedHostState());

    std::vector<std::int32_t> tokens(12);
    for (std::size_t t = 0; t < tokens.size(); ++t) {
        tokens[t] = 500 + static_cast<std::int32_t>(t);
    }
    std::vector<std::string> hashes;
    ContentHash prior;
    for (int p = 0; p < 3; ++p) {
        prior = HashPrefixPage(std::span{tokens}.subspan(static_cast<std::size_t>(p) * 4, 4), prior);
        hashes.push_back(prior.ToString());
    }
    for (int turn = 1; turn <= 3; ++turn) {
        std::vector<BlockTable> tables(2);
        auto probe = coordinator.Prober().ProbePrefix(std::span{hashes}.first(static_cast<std::size_t>(turn)));
        const std::int32_t matched_pages = probe.device.full_page_tokens / 4;
        const std::array<GroupDemand, 2> demands{{
            {.table = &tables[0], .extent = DenseGrowth{turn * 4}},
            {.table = &tables[1], .extent = StateStep{StateStep::Kind::kRotate}},
        }};
        const AdmissionOutcome outcome =
            coordinator.Admit(std::move(probe), demands, RequestProgress{}, {}, std::nullopt, std::nullopt, {}, {});
        const auto* admit = std::get_if<AdmissionResult>(&outcome);
        REQUIRE(admit != nullptr);
        coordinator.CacheCompletedBlocks(
            tables,
            RequestProgress{.completed_pages =
                                CompletedPages{.tokens = std::span{tokens}.first(static_cast<std::size_t>(turn) * 4),
                                               .prefix_hashes = std::span{hashes}.first(static_cast<std::size_t>(turn)),
                                               .first_new_prefix_page = matched_pages,
                                               .publish_state = true,
                                               .boundary_kind = CacheBoundaryKind::kEndpoint},
                            .num_computed_tokens = turn * 4},
            admit->access_epoch);
        coordinator.Free(tables);
    }
    for (const std::string& h : hashes) {
        coordinator.Store().ForEachBoundaryKey(Key(h, 0), 0, [&](std::size_t g, const CacheKey& key) {
            const auto dev_loc = CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, g, key);
            REQUIRE(dev_loc.has_value());
            const auto meta = coordinator.GroupPrefixIndex(g).MetadataFor(device, *dev_loc);
            CacheBlockRef hb = host.AcquireBlock(key.group_id);
            coordinator.Host().CacheHostBlock(hb, key, meta);
        });
    }
    for (const std::string& h : hashes) {
        coordinator.Store().ForEachBoundaryKey(Key(h, 0), 0, [&](std::size_t g, const CacheKey& key) {
            if (const auto dev_loc = CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, g, key)) {
                (void)CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, key.group_id, *dev_loc);
            }
        });
    }
    (void)coordinator.TakeEvictedSegments();

    // CheckpointTree still tracks multi-turn aged distance, while BoundaryTree
    // keeps every aged Host State bucket empty when retention is disabled.
    CHECK(coordinator.Checkpoints().AgedDistance(ContentHash{hashes[0]}, CacheTier::kHost) > 0);
    for (std::size_t b = 0; b < BoundaryTree::kNumHostStateBuckets; ++b) {
        CHECK(coordinator.Store()
                  .Boundaries()
                  .RankedAgedHostStateBucket(static_cast<BoundaryTree::HostStateBucket>(b))
                  .empty());
    }
    CHECK(CacheCoordinatorTestAccess::BoundaryTreeMismatches(coordinator).empty());
}

}  // namespace

}  // namespace tokenspeed::test
