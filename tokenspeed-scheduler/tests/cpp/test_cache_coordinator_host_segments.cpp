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

#include "cache_coordinator_test_fixture.h"

#include <limits>
#include <random>
#include <set>
#include <stdexcept>
#include <tuple>
#include <unordered_set>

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

class HostTailCheckpointEvictionTest : public HostSegmentPlanTest, public ::testing::WithParamInterface<bool> {};

TEST_P(HostTailCheckpointEvictionTest, ChoosesTheOldestEligibleCheckpointInItsClass) {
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
    ASSERT_EQ(first.stats.allocated, state_group_ids_.size());
    for (const auto group : state_group_ids_) {
        EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(duplicate, group)));
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(older_tail, group)));
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(aligned, group)));
    }
    const auto batch = coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);
    ASSERT_EQ(batch.stats.allocated, state_group_ids_.size());
    for (const auto group : state_group_ids_) {
        EXPECT_EQ(coordinator_.Host().ContainsHostCachedBlock(Key(aligned, group)), GetParam());
        EXPECT_EQ(coordinator_.Host().ContainsHostCachedBlock(Key(older_tail, group)), !GetParam());
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(pinned, group)));
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(newer_tail, group)));
    }
}

INSTANTIATE_TEST_SUITE_P(TailFirstOffAndOn, HostTailCheckpointEvictionTest, ::testing::Bool());

class HostKvDuplicateReclaimTest : public HostSegmentPlanTest {
protected:
    void PublishKvCopiesAndHostOnlyCheckpoints() {
        const auto before = coordinator_.Host().NumHostCachedBlocks();
        CheckpointOnHost(1, {1, 2, 3}, /*device_keeps_checkpoint=*/false);
        for (const std::string& hash : hashes_) {
            StoreOnHost(Key(hash, 0));
        }
        ASSERT_EQ(coordinator_.Host().NumHostCachedBlocks(), before + 7);
    }

    HostCache::HostAllocationBatch Allocate(std::span<const std::uint32_t> groups) {
        const std::vector<std::int32_t> buckets(groups.size(), 0);
        const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = groups.size()}};
        return coordinator_.Host().AcquireHostSegments(groups, buckets, segments);
    }

    void ExpectHostCheckpoints() {
        for (const std::uint32_t group : state_group_ids_) {
            EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_.back(), group))) << group;
            EXPECT_FALSE(coordinator_.GroupPrefixIndex(group).Contains(pool_, Key(hashes_.back(), group))) << group;
        }
    }
};

TEST_F(HostKvDuplicateReclaimTest, ReclaimsKvWithoutTheOnlyHostCheckpointsAndStillLoadsThem) {
    PublishKvCopiesAndHostOnlyCheckpoints();
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const auto batch = Allocate(std::array<std::uint32_t, 1>{0});
    ASSERT_EQ(batch.stats.allocated, 1u);
    EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_.front(), 0)));
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().duplicate_kv.blocks, 1u);
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().duplicate_kv.device_resident, 1u);
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().lru.blocks, 0u);
    ExpectHostCheckpoints();

    auto probe =
        coordinator_.Prober().ProbePromptPrefix({.prefix_hashes = hashes_, .tokens = MakeTokens(16), .max_tokens = 16});
    EXPECT_EQ(probe.device.full_page_tokens, 16);
    EXPECT_EQ(probe.host.num_common_tokens, 16);
    std::vector<BlockTable> tables(4);
    const auto admission = AdmitForTest(coordinator_, tables, std::move(probe), GroupDemand{.extent = DenseGrowth{4}});
    ASSERT_TRUE(admission);
    ASSERT_EQ(admission->load_pairs.size(), 3u);
    for (const auto& pair : admission->load_pairs) {
        EXPECT_GT(pair.group_id, 0u) << "the Device KV is reused; only Host checkpoints load";
    }
    coordinator_.Free(tables);
}

TEST_F(HostKvDuplicateReclaimTest, PinnedCheckpointDoesNotPreventReclaimingItsKvCopy) {
    PublishKvCopiesAndHostOnlyCheckpoints();
    const CacheBlockRef checkpoint = coordinator_.Store().AcquireHostCachedBlock(Key(hashes_.back(), 1));
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const auto batch = Allocate(std::array<std::uint32_t, 1>{0});
    ASSERT_EQ(batch.stats.allocated, 1u);
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().duplicate_kv.blocks, 1u);
    ExpectHostCheckpoints();
}

TEST_F(HostKvDuplicateReclaimTest, PinnedKvCopyIsSkipped) {
    PublishKvCopiesAndHostOnlyCheckpoints();
    const CacheBlockRef pinned = coordinator_.Store().AcquireHostCachedBlock(Key(hashes_.front(), 0));
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const auto batch = Allocate(std::array<std::uint32_t, 1>{0});
    ASSERT_EQ(batch.stats.allocated, 1u);
    EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_.front(), 0)));
    EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_[1], 0)));
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().duplicate_kv.blocks, 1u);
    ExpectHostCheckpoints();
}

TEST_F(HostKvDuplicateReclaimTest, AWholeKvParentCanFundAnotherGroupWithoutDroppingState) {
    PublishKvCopiesAndHostOnlyCheckpoints();
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const auto batch = Allocate(std::array<std::uint32_t, 1>{1});
    ASSERT_EQ(batch.stats.allocated, 1u);
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().duplicate_kv.blocks, 4u);
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().lru.blocks, 0u);
    for (const std::string& hash : hashes_) {
        EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(hash, 0)));
    }
    ExpectHostCheckpoints();
    const auto probe =
        coordinator_.Prober().ProbePromptPrefix({.prefix_hashes = hashes_, .tokens = MakeTokens(16), .max_tokens = 16});
    EXPECT_EQ(probe.host.num_common_tokens, 16);
}

TEST_F(HostKvDuplicateReclaimTest, UnneededCopiesAreRestoredWhenTheSegmentCannotFit) {
    PublishKvCopiesAndHostOnlyCheckpoints();
    const CacheBlockRef checkpoint = coordinator_.Store().AcquireHostCachedBlock(Key(hashes_.back(), 1));
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const auto batch = Allocate(state_group_ids_);
    EXPECT_EQ(batch.stats.allocated, 0u) << "one KV parent cannot fund three State parents";
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().duplicate_kv.blocks, 0u);
    EXPECT_EQ(coordinator_.Host().NumHostCachedBlocks(), 7);
    ExpectHostCheckpoints();
}

TEST_F(HostKvDuplicateReclaimTest, FreeCapacityKeepsAllDuplicates) {
    PublishKvCopiesAndHostOnlyCheckpoints();
    const auto batch = Allocate(std::array<std::uint32_t, 1>{0});
    ASSERT_EQ(batch.stats.allocated, 1u);
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().duplicate_kv.blocks, 0u);
    EXPECT_EQ(coordinator_.Host().NumHostCachedBlocks(), 7);
}

TEST_F(HostKvDuplicateReclaimTest, EachPlanRechecksAnAncestorStoreThatStartsAndSettles) {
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
    ASSERT_EQ(first.stats.allocated, 1u);
    coordinator_.Host().CacheHostBlock(first.blocks[0], first_kv, std::nullopt);
    first.blocks.clear();

    CacheEvictor::EvictedSegment pending;
    ASSERT_TRUE(CacheCoordinatorTestAccess::RecordDeviceEviction(coordinator_, Key(ancestor, 1), pending));
    ASSERT_FALSE(pending.members.empty());
    const auto protected_plan = Allocate(std::array<std::uint32_t, 1>{0});
    EXPECT_EQ(protected_plan.stats.allocated, 0u);
    EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(first_kv));

    coordinator_.Host().SettleEvictedSegment(std::move(pending), /*placed_on_host=*/false);
    const auto settled = Allocate(std::array<std::uint32_t, 1>{0});
    EXPECT_EQ(settled.stats.allocated, 1u);
    EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(first_kv));
    ExpectHostCheckpoints();
}

TEST_F(HostKvDuplicateReclaimTest, UnheldDeviceKvCopiesLeaveBeforeOlderHostState) {
    const std::string old = CheckpointOnHost(100, {1, 2, 3}, /*device_keeps_checkpoint=*/false);
    PublishKvCopiesAndHostOnlyCheckpoints();
    const std::vector<std::string> newer = hashes_;
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const auto batch = Allocate(std::array<std::uint32_t, 1>{1});
    ASSERT_EQ(batch.stats.allocated, 1u);
    for (const std::uint32_t group : state_group_ids_) {
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(old, group)));
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(newer.back(), group)));
    }
    for (const std::string& hash : newer) {
        EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(hash, 0)));
    }
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().duplicate_kv.blocks, 4u);
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().lru.blocks, 0u);
}

TEST_F(HostKvDuplicateReclaimTest, HeldDeviceKvCopiesLeaveBeforeOlderHostState) {
    const std::string old = CheckpointOnHost(100, {1, 2, 3}, /*device_keeps_checkpoint=*/false);
    PublishKvCopiesAndHostOnlyCheckpoints();
    std::vector<CacheBlockRef> request_history;
    for (const std::string& hash : hashes_) {
        request_history.push_back(coordinator_.GroupPrefixIndex(0).Find(pool_, Key(hash, 0)));
    }
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const auto batch = Allocate(std::array<std::uint32_t, 1>{1});
    ASSERT_EQ(batch.stats.allocated, 1u);
    for (const std::uint32_t group : state_group_ids_) {
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(old, group)));
    }
    ExpectHostCheckpoints();
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().duplicate_kv.blocks, 4u);
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().lru.blocks, 0u);
}

TEST_F(HostKvDuplicateReclaimTest, AnOlderUnheldDeviceKvCopyLeavesBeforeNewerHostState) {
    PublishKvCopiesAndHostOnlyCheckpoints();
    const std::vector<std::string> older = hashes_;
    const std::string newer = CheckpointOnHost(100, {1, 2, 3}, /*device_keeps_checkpoint=*/false);
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const auto batch = Allocate(std::array<std::uint32_t, 1>{1});
    ASSERT_EQ(batch.stats.allocated, 1u);
    for (const std::uint32_t group : state_group_ids_) {
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(older.back(), group)));
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(newer, group)));
    }
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().duplicate_kv.blocks, 4u);
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().lru.blocks, 0u);
}

TEST_F(HostKvDuplicateReclaimTest, ADeviceHeldCopyKeepsPriorityAmongUnheldCopiesAndOlderState) {
    const std::string older = CheckpointOnHost(100, {1, 2, 3}, /*device_keeps_checkpoint=*/false);
    PublishKvCopiesAndHostOnlyCheckpoints();
    const CacheKey held_key = Key(hashes_[2], 0);
    const CacheBlockRef request_history = coordinator_.GroupPrefixIndex(0).Find(pool_, held_key);
    ASSERT_TRUE(request_history);
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);

    const auto batch = Allocate(std::array<std::uint32_t, 1>{0});
    ASSERT_EQ(batch.stats.allocated, 1u);
    for (const std::string& hash : hashes_) {
        EXPECT_EQ(coordinator_.Host().ContainsHostCachedBlock(Key(hash, 0)), hash != held_key.content_hash.ToString());
    }
    for (const std::uint32_t group : state_group_ids_) {
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(older, group)));
    }
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().duplicate_kv.blocks, 1u);
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().lru.blocks, 0u);
    ExpectHostCheckpoints();
}

TEST_F(HostKvDuplicateReclaimTest, HeldAndDeferredDuplicatesShareAPlanAndRespectHostPins) {
    PublishKvCopiesAndHostOnlyCheckpoints();
    auto host_pin = coordinator_.Store().AcquireHostCachedBlock(Key(hashes_[0], 0));
    const auto device_pin = coordinator_.GroupPrefixIndex(0).Find(pool_, Key(hashes_[2], 0));
    ASSERT_TRUE(host_pin);
    ASSERT_TRUE(device_pin);
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);

    const auto batch = Allocate(std::array<std::uint32_t, 2>{0, 0});
    ASSERT_EQ(batch.stats.allocated, 2u);
    EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_[0], 0)));
    EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_[1], 0)));
    EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_[2], 0)));
    EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_[3], 0)));
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().duplicate_kv.blocks, 2u);

    host_pin.reset();
    const auto next = Allocate(std::array<std::uint32_t, 1>{0});
    ASSERT_EQ(next.stats.allocated, 1u);
    EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_[0], 0)));
    EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_[3], 0)));
    ExpectHostCheckpoints();
}

TEST_F(HostKvDuplicateReclaimTest, OldStateCapacityCanBeReusedByKvInTheSharedPool) {
    const std::string old = CheckpointOnHost(100, {1, 2, 3}, /*device_keeps_checkpoint=*/false);
    PublishKvCopiesAndHostOnlyCheckpoints();
    const std::vector<std::string> newer = hashes_;
    std::vector<CacheBlockRef> pinned_copies;
    for (const std::string& hash : newer) {
        pinned_copies.push_back(coordinator_.Store().AcquireHostCachedBlock(Key(hash, 0)));
    }
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const auto batch = Allocate(std::array<std::uint32_t, 1>{0});
    ASSERT_EQ(batch.stats.allocated, 1u);
    for (const std::uint32_t group : state_group_ids_) {
        EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(old, group)));
    }
    for (const std::string& hash : newer) {
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(hash, 0)));
    }
    EXPECT_EQ(coordinator_.Prober().ProbePrefix(newer).host.num_common_tokens, 4 * kP);
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().duplicate_kv.blocks, 0u);
}

TEST_F(HostKvDuplicateReclaimTest, ADeviceKvSuffixBeyondAGapDoesNotReplaceHostKv) {
    PublishKvCopiesAndHostOnlyCheckpoints();
    EvictOnDevice(Key(hashes_.front(), 0));
    const CacheBlockRef checkpoint = coordinator_.Store().AcquireHostCachedBlock(Key(hashes_.back(), 1));
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const auto batch = Allocate(std::array<std::uint32_t, 1>{0});
    EXPECT_EQ(batch.stats.allocated, 0u);
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().duplicate_kv.blocks, 0u);
    EXPECT_EQ(coordinator_.Host().NumHostCachedBlocks(), 7);
    const auto probe =
        coordinator_.Prober().ProbePromptPrefix({.prefix_hashes = hashes_, .tokens = MakeTokens(16), .max_tokens = 16});
    EXPECT_EQ(probe.host.num_common_tokens, 16) << "Host KV above the Device gap stays contiguous";
}

TEST_F(HostKvDuplicateReclaimTest, RepublishingTheDeviceGapMakesItsHostCopiesReclaimable) {
    PublishKvCopiesAndHostOnlyCheckpoints();
    EvictOnDevice(Key(hashes_.front(), 0));
    std::vector<BlockTable> tables(4);
    PublishFinal(tables, MakeTokens(4 * kP, 1));
    coordinator_.Free(tables);
    EvictOnDevice(Key(hashes_.back(), 1));
    const CacheBlockRef checkpoint = coordinator_.Store().AcquireHostCachedBlock(Key(hashes_.back(), 1));
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const auto batch = Allocate(std::array<std::uint32_t, 1>{0});
    ASSERT_EQ(batch.stats.allocated, 1u);
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().duplicate_kv.blocks, 1u);
    EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_.front(), 0)));
    ExpectHostCheckpoints();
}

TEST_F(HostKvDuplicateReclaimTest, ARepublishedHostCopyCanBeReclaimedAgain) {
    PublishKvCopiesAndHostOnlyCheckpoints();
    const CacheKey key = Key(hashes_.front(), 0);
    ASSERT_TRUE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coordinator_, key));
    StoreOnHost(key);
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const auto batch = Allocate(std::array<std::uint32_t, 1>{0});
    ASSERT_EQ(batch.stats.allocated, 1u);
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().duplicate_kv.blocks, 1u);
    EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(key));
    ExpectHostCheckpoints();
}

TEST_F(HostKvDuplicateReclaimTest, CacheClearAndRepublicationKeepReclaimWorking) {
    PublishKvCopiesAndHostOnlyCheckpoints();
    ASSERT_TRUE(coordinator_.ClearCache());
    EXPECT_EQ(coordinator_.Host().NumHostCachedBlocks(), 0);
    PublishKvCopiesAndHostOnlyCheckpoints();
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const auto batch = Allocate(std::array<std::uint32_t, 1>{0});
    ASSERT_EQ(batch.stats.allocated, 1u);
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().duplicate_kv.blocks, 1u);
    ExpectHostCheckpoints();
}

TEST_F(HostSlidingSuffixTest, IndependentKvReclaimKeepsThePagesNeededByTheHostWindow) {
    const CacheBlockRef checkpoint = coordinator_.Store().AcquireHostCachedBlock(Key(hashes_.back(), 1));
    HoldHostCapacity();
    const auto before = coordinator_.Prober().ProbePromptPrefix(Prompt());
    ASSERT_EQ(before.host.num_common_tokens, 16);
    ASSERT_EQ(before.device.full_page_tokens, 12);
    const std::array<std::uint32_t, 1> groups{0};
    const std::array<std::int32_t, 1> buckets{0};
    const std::array segments{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 1}};
    const auto batch = coordinator_.Host().AcquireHostSegments(groups, buckets, segments);
    ASSERT_EQ(batch.stats.allocated, 1u);
    EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_.front(), 0)));
    EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_.back(), 0)))
        << "the Host-only window requires Full KV below the Device prefix";
    EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_.back(), 1)));
    EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_.back(), 2)));
    const auto after = coordinator_.Prober().ProbePromptPrefix(Prompt());
    EXPECT_EQ(after.host.num_common_tokens, before.host.num_common_tokens);
    EXPECT_EQ(after.device.full_page_tokens, before.device.full_page_tokens);
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().duplicate_kv.blocks, 1u);
}

TEST_F(HostSlidingSuffixTest, DeviceWindowAllowsReclaimBesideTheOnlyHostCheckpoint) {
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
    ASSERT_EQ(batch.stats.allocated, 1u);
    EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_.back(), 0)));
    EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_.back(), 1)));
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().duplicate_kv.blocks, 1u);

    auto probe = coordinator_.Prober().ProbePromptPrefix(Prompt());
    ASSERT_EQ(probe.host.num_common_tokens, 16);
    ASSERT_EQ(probe.device.full_page_tokens, 16);
    std::vector<BlockTable> tables(3);
    const auto admission = AdmitForTest(coordinator_, tables, std::move(probe), GroupDemand{.extent = DenseGrowth{4}});
    ASSERT_TRUE(admission);
    ASSERT_EQ(admission->load_pairs.size(), 1u);
    EXPECT_EQ(admission->load_pairs.front().group_id, 1u);
    coordinator_.Free(tables);
}

TEST_F(HostSlidingSuffixTest, EveryPlanRechecksDeviceWindowResidency) {
    HoldHostCapacity();
    held_.push_back(coordinator_.Store().AcquireHostCachedBlock(Key(hashes_.back(), 1)));
    held_.push_back(coordinator_.Store().AcquireHostCachedBlock(Key(hashes_.back(), 2)));
    for (std::size_t page = 0; page < 3; ++page) {
        held_.push_back(coordinator_.Store().AcquireHostCachedBlock(Key(hashes_[page], 0)));
    }
    const std::array<std::uint32_t, 1> groups{0};
    const std::array<std::int32_t, 1> buckets{0};
    const std::array segments{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 1}};
    EXPECT_EQ(coordinator_.Host().AcquireHostSegments(groups, buckets, segments).stats.allocated, 0u);
    {
        CacheBlockRef window = device_.AcquireBlock(2);
        coordinator_.CacheDeviceBlock(window, Key(hashes_.back(), 2), 3, CacheBoundaryKind::kEndpoint,
                                      CacheCoordinatorTestAccess::NextAccessEpoch(coordinator_));
    }
    {
        auto batch = coordinator_.Host().AcquireHostSegments(groups, buckets, segments);
        ASSERT_EQ(batch.stats.allocated, 1u);
        coordinator_.Host().CacheHostBlock(batch.blocks.front(), Key(hashes_.back(), 0), std::nullopt);
    }
    const auto window = CacheCoordinatorTestAccess::DeviceLocationOf(coordinator_, 2, Key(hashes_.back(), 2));
    ASSERT_TRUE(window);
    ASSERT_TRUE(CacheCoordinatorTestAccess::EvictCachedBlock(coordinator_, 2, *window));
    EXPECT_EQ(coordinator_.Host().AcquireHostSegments(groups, buckets, segments).stats.allocated, 0u);
    EXPECT_EQ(coordinator_.Prober().ProbePromptPrefix(Prompt()).host.num_common_tokens, 16);
}

TEST(HostKvDuplicateOrderTest, MergesGroupsByOwnershipThenDeviceEpochThenBoundary) {
    for (const bool refresh_newer : {false, true}) {
        for (const bool pin_older : {false, true}) {
            SCOPED_TRACE(::testing::Message() << "refresh=" << refresh_newer << " pin=" << pin_older);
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
            ASSERT_TRUE(AdmitForTest(coordinator, tables, 8));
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
            ASSERT_TRUE(location);
            ASSERT_TRUE(CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, 2, *location));
            const CacheBlockRef state_pin = coordinator.Store().AcquireHostCachedBlock(state);
            std::vector<CacheBlockRef> capacity = host.AcquireBlocks(0, host.NumEmptyLcmBlocks());
            ASSERT_EQ(host.NumEmptyLcmBlocks(), 0);
            ASSERT_EQ(host.NumFreeSlots(0), 0);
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
            ASSERT_EQ(batch.stats.allocated, 1u);
            const CacheKey victim = refresh_newer && !pin_older ? newer : older;
            for (const auto& key : copied) {
                EXPECT_EQ(coordinator.Host().ContainsHostCachedBlock(key), key != victim);
            }
            EXPECT_EQ(coordinator.Evictor().HostEvictions().duplicate_kv.blocks, 1u);
            EXPECT_EQ(coordinator.Evictor().HostEvictions().lru.blocks, 0u);
            EXPECT_EQ(coordinator.Prober().ProbePrefix(hashes).host.num_common_tokens, 8);
        }
    }
}

TEST(HostWindowDuplicateOracleTest, ReclaimOnlyWhenRemovingTheCopyPreservesThePrefixMatch) {
    constexpr std::int32_t P = 8;
    for (const std::int32_t sink : {0, 2, 9}) {
        for (const std::int32_t granularity : {1, 2, 4, 8}) {
            for (const std::int32_t window : {1, 3, 8, 10, 17, 40}) {
                if (sink > 0 && window < P) continue;
                for (const std::int32_t tail_tokens : {0, 3}) {
                    for (const std::int32_t missing : {-1, 0, 1, 3}) {
                        for (std::int32_t victim_page = 0; victim_page < 4; ++victim_page) {
                            SCOPED_TRACE(::testing::Message() << "sink=" << sink << " g=" << granularity
                                                              << " W=" << window << " tail=" << tail_tokens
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
                            ASSERT_TRUE(AdmitForTest(coordinator, tables, T + 1));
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
                                EXPECT_TRUE(location);
                                if (location) {
                                    EXPECT_TRUE(CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, key.group_id,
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
                            ASSERT_EQ(match(), T);
                            const CacheKey victim = Key(hashes[victim_page], 0);
                            ASSERT_TRUE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coordinator, victim));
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
                            EXPECT_EQ(batch.stats.allocated, safe ? 1u : 0u);
                            EXPECT_EQ(coordinator.Host().ContainsHostCachedBlock(victim), !safe);
                            EXPECT_EQ(match(), T);
                            EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(state));
                        }
                    }
                }
            }
        }
    }
}

// Free capacity places every segment: no victim is even looked for.
TEST_F(HostSegmentPlanTest, FreeCapacityPlacesEverySegmentWithoutEvicting) {
    WriteBack(MakeTokens(18));
    ASSERT_EQ(coordinator_.Host().NumHostCachedBlocks(), 8);
    const std::vector<std::uint32_t> groups{1, 2, 3, 0, 0, 0, 0};
    const std::vector<std::int32_t> buckets(groups.size(), 0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = 3},
                              HostSegmentRows{.first_row = 3, .past_end_row = 7}};
    const HostCache::HostAllocationBatch batch = coordinator_.Host().AcquireHostSegments(groups, buckets, segments);

    EXPECT_EQ(batch.stats.allocated, 7u);
    EXPECT_TRUE(std::ranges::all_of(batch.blocks, [](const CacheBlockRef& block) { return static_cast<bool>(block); }));
    EXPECT_EQ(coordinator_.Host().NumHostCachedBlocks(), 8);
}

TEST_F(HostSegmentPlanTest, KvTraversalDoesNotRefreshAnOlderHostCheckpoint) {
    WriteBack(MakeTokens(4 * kP, 1));
    const std::string older_checkpoint = hashes_.back();
    WriteBack(MakeTokens(4 * kP, 100));
    const std::string newer_checkpoint = hashes_.back();
    WriteBack(MakeTokens(5 * kP, 1));
    const std::vector<std::string> longer_prefix = hashes_;
    // Resuming beyond the older checkpoint uses its KV pages and only the
    // longer prefix's State. The older State's last access stays unchanged.
    auto hit = CacheCoordinatorTestAccess::MatchPrefix(coordinator_, longer_prefix);
    ASSERT_EQ(hit.host.num_common_tokens, 5 * kP);
    ASSERT_EQ(hit.device.num_common_tokens, 0);
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = state_group_ids_.size()}};
    const auto batch = coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);
    ASSERT_EQ(batch.stats.allocated, state_group_ids_.size());
    for (const std::uint32_t group : state_group_ids_) {
        EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(older_checkpoint, group)));
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(newer_checkpoint, group)));
    }
    EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(older_checkpoint, 0)));
    EXPECT_EQ(coordinator_.Prober().ProbePrefix(longer_prefix).host.num_common_tokens, 5 * kP);
}

TEST_F(HostSegmentPlanTest, KvPinDoesNotPinAnUnusedHostCheckpoint) {
    WriteBack(MakeTokens(4 * kP, 1));
    const std::vector<std::string> prefix = hashes_;
    const CacheBlockRef kv_load = coordinator_.Store().AcquireHostCachedBlock(Key(prefix.back(), 0));
    ASSERT_TRUE(kv_load);
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = state_group_ids_.size()}};
    const auto batch = coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);
    ASSERT_EQ(batch.stats.allocated, state_group_ids_.size());
    for (const std::uint32_t group : state_group_ids_) {
        EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(prefix.back(), group)));
    }
    for (const std::string& hash : prefix) {
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(hash, 0)));
    }
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().lru.blocks, state_group_ids_.size());
    EXPECT_EQ(coordinator_.Prober().ProbePrefix(prefix).host.num_common_tokens, 0);
}

TEST_F(HostSegmentPlanTest, NodeSnapshotsKeepStateFirstWithoutHoldingBlocks) {
    std::vector<BlockTable> tables(4);
    PublishFinal(tables, MakeTokens(4 * kP));
    coordinator_.Free(tables);
    const Node* node = Tree().Find(ContentHash{hashes_.back()});
    ASSERT_NE(node, nullptr);
    CacheBlockRef pinned = coordinator_.GroupPrefixIndex(2).Find(pool_, Key(hashes_.back(), 2));
    ASSERT_TRUE(pinned);
    const auto entries = coordinator_.Store().NodeEntries(pool_, *node);
    std::vector<std::uint32_t> order;
    for (const auto& entry : entries) {
        order.push_back(entry.group_id);
        EXPECT_EQ(entry.pool, &pool_);
        EXPECT_EQ(entry.in_use, entry.group_id == 2);
    }
    EXPECT_EQ(order, (std::vector<std::uint32_t>{1, 2, 3, 0}));
    pinned = {};
    EvictOnDevice(Key(hashes_.back(), 1));
    // The previous snapshot remains alive but must not hold the State blocks.
    const auto remaining = coordinator_.Store().NodeEntries(pool_, *node);
    ASSERT_EQ(remaining.size(), 1u);
    EXPECT_EQ(remaining.front().group_id, 0u);
    EXPECT_FALSE(remaining.front().in_use);
}

TEST_F(HostSegmentPlanTest, SuccessivePlacementsRecheckCheckpointPinsAndAccesses) {
    const std::string oldest = CheckpointOnHost(100, {1, 2, 3}, /*device_keeps_checkpoint=*/false);
    const std::vector<std::string> oldest_prefix = hashes_;
    const std::string middle = CheckpointOnHost(200, {1, 2, 3}, /*device_keeps_checkpoint=*/false);
    const std::string newest = CheckpointOnHost(300, {1, 2, 3}, /*device_keeps_checkpoint=*/false);
    CacheBlockRef pinned = coordinator_.Store().AcquireHostCachedBlock(Key(oldest, 1));
    ASSERT_TRUE(pinned);
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = state_group_ids_.size()}};
    std::vector<HostCache::HostAllocationBatch> batches;
    batches.push_back(coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments));
    ASSERT_EQ(batches.back().stats.allocated, state_group_ids_.size());
    for (const std::uint32_t group : state_group_ids_) {
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(oldest, group)));
        EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(middle, group)));
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(newest, group)));
    }
    pinned = {};
    {
        auto hit = CacheCoordinatorTestAccess::MatchPrefix(coordinator_, oldest_prefix);
        ASSERT_EQ(hit.host.num_common_tokens, 4 * kP);
    }
    // The next plan must observe both the released pin and the new access.
    // Keep prior allocations alive so every call still requires eviction.
    batches.push_back(coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments));
    ASSERT_EQ(batches.back().stats.allocated, state_group_ids_.size());
    for (const std::uint32_t group : state_group_ids_) {
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(oldest, group)));
        EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(newest, group)));
    }
    batches.push_back(coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments));
    ASSERT_EQ(batches.back().stats.allocated, state_group_ids_.size());
    for (const std::uint32_t group : state_group_ids_) {
        EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(oldest, group)));
    }
}

TEST_F(HostSegmentPlanTest, AStatePinStillProtectsTheWholeHostCheckpoint) {
    WriteBack(MakeTokens(4 * kP, 1));
    const CacheBlockRef kv_load = coordinator_.Store().AcquireHostCachedBlock(Key(hashes_.back(), 0));
    const CacheBlockRef state_load = coordinator_.Store().AcquireHostCachedBlock(Key(hashes_.back(), 2));
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = state_group_ids_.size()}};
    const auto batch = coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);
    EXPECT_EQ(batch.stats.allocated, 0u);
    for (const std::uint32_t group : state_group_ids_) {
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_.back(), group)));
    }
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().lru.blocks, 0u);
}

TEST_F(HostSegmentPlanTest, EachPlanObservesNewStateAccessesAndReleasedPins) {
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
    EXPECT_EQ(coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments).stats.allocated, 0u);
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().lru.blocks, 0u);
    pins.clear();

    CacheBlockRef second_pin = coordinator_.Store().AcquireHostCachedBlock(Key(second, 1));
    // Finishing a producer refreshes its retained input before releasing it.
    // The next placement must observe that recency, as well as the released pins.
    {
        auto checkpoint = coordinator_.RetainInputCheckpoint(first_prefix, 4 * kP);
        ASSERT_EQ(checkpoint.size(), state_group_ids_.size());
        coordinator_.RefreshRetainedCheckpoint(checkpoint, /*request_access_epoch=*/0);
    }
    const auto first_batch = coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);
    ASSERT_EQ(first_batch.stats.allocated, state_group_ids_.size());
    for (const std::uint32_t group : state_group_ids_) {
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(first, group)));
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(second, group)));
        EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(third, group)));
    }

    second_pin = {};
    const CacheBlockRef first_pin = coordinator_.Store().AcquireHostCachedBlock(Key(first, 1));
    const auto second_batch = coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);
    ASSERT_EQ(second_batch.stats.allocated, state_group_ids_.size());
    for (const std::uint32_t group : state_group_ids_) {
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(first, group)));
        EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(second, group)));
    }
}

TEST_F(HostSegmentPlanTest, ALastGroupStatePinProtectsAnOlderCheckpoint) {
    const std::string older = CheckpointOnHost(100, {1, 2, 3}, /*device_keeps_checkpoint=*/false);
    const std::string newer = CheckpointOnHost(200, {1, 2, 3}, /*device_keeps_checkpoint=*/false);
    const CacheBlockRef pin = coordinator_.Store().AcquireHostCachedBlock(Key(older, state_group_ids_.back()));
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = state_group_ids_.size()}};

    const auto batch = coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);
    ASSERT_EQ(batch.stats.allocated, state_group_ids_.size());
    for (const std::uint32_t group : state_group_ids_) {
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(older, group)));
        EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(newer, group)));
    }
}

TEST_F(HostSegmentPlanTest, UnneededStateReclaimBehindAKvPinIsRolledBack) {
    WriteBack(MakeTokens(4 * kP, 1));
    const CacheBlockRef kv_load = coordinator_.Store().AcquireHostCachedBlock(Key(hashes_.back(), 0));
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const std::array<std::uint32_t, 4> groups{1, 1, 2, 3};
    const std::array<std::int32_t, 4> buckets{};
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = groups.size()}};
    const auto batch = coordinator_.Host().AcquireHostSegments(groups, buckets, segments);
    EXPECT_EQ(batch.stats.allocated, 0u);
    for (const std::uint32_t group : state_group_ids_) {
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_.back(), group)));
    }
    EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_.back(), 0)));
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().lru.blocks, 0u);
}

// Every Host entry is pinned by a load, so no victim can fund the segment: it
// is dropped and nothing changes -- no entry leaves, the one empty parent
// stays the next one the pool hands out.
TEST_F(HostSegmentPlanTest, NoEvictionWhenNoSegmentCanFit) {
    const TailPublication tail = *WriteBack(MakeTokens(18));
    std::vector<CacheBlockRef> loads;
    for (const std::string& hash : hashes_) {
        loads.push_back(coordinator_.Store().AcquireHostCachedBlock(Key(hash, 0)));
    }
    for (std::uint32_t group = 0; group < 4; ++group) {
        loads.push_back(coordinator_.Store().AcquireHostCachedBlock(Key(tail.hash.ToString(), group)));
    }
    ASSERT_EQ(coordinator_.Host().NumPinnedHostCachedBlocks(), 8);
    // The session took parents 1-5; parent 32 stays empty.
    HoldFreeCapacity(host_pool_, /*spare_parents=*/1);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = 3}};
    const HostCache::HostAllocationBatch batch =
        coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);

    EXPECT_TRUE(
        std::ranges::none_of(batch.blocks, [](const CacheBlockRef& block) { return static_cast<bool>(block); }));
    EXPECT_EQ(batch.stats.requested, 3u);
    EXPECT_EQ(batch.stats.allocated, 0u);
    EXPECT_EQ(batch.stats.unallocated, 3u);
    const CacheEvictor::HostEvictionStats& host_evictions = coordinator_.Evictor().HostEvictions();
    EXPECT_EQ(host_evictions.dead_entry.blocks + host_evictions.duplicate.blocks + host_evictions.superseded.blocks +
                  host_evictions.lru.blocks,
              0u);
    EXPECT_EQ(coordinator_.Host().NumHostCachedBlocks(), 8);
    EXPECT_EQ(host_pool_.NumEmptyLcmBlocks(), 1);
    EXPECT_EQ(host_pool_.AcquireBlock(1)->Location().lcm_block_id, 32);
}

// A KV-only demand of one Full parent, the oldest Host checkpoint boundary A's:
// its three checkpoints leave with A's KV -- its tail block and its four pages,
// which empty a Full parent of their own -- never one checkpoint alone; B
// stays.
TEST_F(HostSegmentPlanTest, KvOnlyDemandTakesWholeSegments) {
    const TailPublication a_tail = *WriteBack(MakeTokens(18));
    const std::vector<std::string> a_hashes = hashes_;
    const TailPublication b_tail = *WriteBack(MakeTokens(18, 100));
    const std::vector<std::string> b_hashes = hashes_;
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const std::vector<std::uint32_t> groups(4, 0);
    const std::vector<std::int32_t> buckets(4, 0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = 4}};
    const HostCache::HostAllocationBatch batch = coordinator_.Host().AcquireHostSegments(groups, buckets, segments);

    EXPECT_EQ(batch.stats.allocated, 4u);
    for (std::uint32_t group = 0; group < 4; ++group) {
        EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(a_tail.hash.ToString(), group)))
            << "group " << group;
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(b_tail.hash.ToString(), group)))
            << "group " << group;
    }
    for (std::size_t page = 0; page < 4; ++page) {
        EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(a_hashes[page], 0))) << "page " << page;
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(b_hashes[page], 0))) << "page " << page;
    }
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().lru.blocks, 8u)
        << "A's four pages, its tail block and checkpoints";
    // A's tail block left a hole in the Full parent it shared with B's pages;
    // the rest open the first parent A's eviction emptied, its group-1
    // checkpoint's.
    std::vector<CacheBlockLocation> placed;
    for (const CacheBlockRef& block : batch.blocks) {
        placed.push_back(block->Location());
    }
    EXPECT_EQ(placed, (std::vector<CacheBlockLocation>{{2, 0}, {3, 0}, {3, 1}, {3, 2}}));
}

// The victim classes in order, one call per victim, each freeing exactly the
// parents its call needs: the dead entry -- a checkpoint boundary missing a
// State group's checkpoint, the newest Host entry -- then the duplicates of
// what the Device resumes, the newest Device copy first though its Host copy is
// the newer, and the Host-only checkpoint boundary last though its Host copy is
// the oldest.
TEST_F(HostSegmentPlanTest, DeadEntriesGoFirstThenNewestDeviceDuplicatesThenHostOnly) {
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
    EXPECT_EQ(batches.back().stats.allocated, 2u);
    EXPECT_FALSE(on_host(partial));
    EXPECT_TRUE(on_host(newer_duplicate) && on_host(older_duplicate) && on_host(host_only));
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().dead_entry.blocks, 2u) << "the partial checkpoint boundary's two";

    const std::array three_rows{HostSegmentRows{.first_row = 0, .past_end_row = 3}};
    for (const auto& [expected_gone, duplicate] :
         {std::pair{&newer_duplicate, true}, std::pair{&older_duplicate, true}, std::pair{&host_only, false}}) {
        SCOPED_TRACE(*expected_gone);
        const CacheEvictor::HostEvictionStats before = coordinator_.Evictor().HostEvictions();
        batches.push_back(coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, three_rows));
        const CacheEvictor::HostEvictionStats& after = coordinator_.Evictor().HostEvictions();
        EXPECT_EQ(batches.back().stats.allocated, 3u);
        EXPECT_FALSE(on_host(*expected_gone));
        EXPECT_EQ(after.duplicate.blocks - before.duplicate.blocks, duplicate ? 3u : 0u);
        EXPECT_EQ(after.duplicate.device_resident - before.duplicate.device_resident, duplicate ? 3u : 0u);
        EXPECT_EQ(after.lru.blocks - before.lru.blocks, duplicate ? 0u : 3u);
    }
    EXPECT_EQ(coordinator_.Host().NumHostCachedBlocks(), 0);
}

// A turn ends at 16 and the next at 18; the Device keeps both checkpoint
// boundaries, the Host has copies of both. The second publication touched the
// page at 16 too, so both Device copies date from it: at one epoch the
// shallower duplicate goes first, keeping the longer frontier -- the
// checkpoints at 16, not the checkpoint boundary at 18.
TEST_F(HostSegmentPlanTest, AtOneDeviceEpochTheShallowerDuplicateGoesFirst) {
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
    ASSERT_EQ(device_epoch(Key(hashes_[3], 0)), device_epoch(Key(tail.hash.ToString(), 1)));
    ASSERT_LT(device_epoch(Key(hashes_[3], 1)), device_epoch(Key(hashes_[3], 0)));
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = 3}};
    const HostCache::HostAllocationBatch batch =
        coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);

    EXPECT_EQ(batch.stats.allocated, 3u);
    for (std::uint32_t group = 1; group <= 3; ++group) {
        EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_[3], group))) << "group " << group;
    }
    // The three checkpoints at 16.
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().duplicate.blocks, 3u);
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().duplicate.device_resident, 3u);
    for (std::uint32_t group = 0; group < 4; ++group) {
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(tail.hash.ToString(), group))) << "group " << group;
    }
}

TEST_F(HostSegmentPlanTest, ADeeperDeviceCheckpointDoesNotAgeARecentHostCheckpoint) {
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
    ASSERT_EQ(batch.stats.allocated, state_group_ids_.size());
    for (const std::uint32_t group : state_group_ids_) {
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(shorter_checkpoint, group)));
        EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(cold_tail.hash.ToString(), group)));
    }
    // The request can branch immediately after the earlier checkpoint. The
    // deeper State follows other tokens and cannot restore this boundary.
    std::vector<std::int32_t> branch{continuation.begin(), continuation.begin() + 16};
    branch.push_back(999);
    const auto probe =
        coordinator_.Prober().ProbePromptPrefix({.prefix_hashes = shorter_hashes, .tokens = branch, .max_tokens = 16});
    EXPECT_EQ(probe.host.num_common_tokens, 16);
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().superseded.blocks, 0u);
}

// An older checkpoint still leaves by LRU when a newer Device checkpoint
// follows it. The newer unrelated Host session and the Device resume stay.
TEST_F(HostSegmentPlanTest, AnOlderHostCheckpointLeavesByLruDespiteADeeperDeviceCheckpoint) {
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

    EXPECT_EQ(batch.stats.allocated, 3u);
    for (std::uint32_t group = 1; group < 4; ++group) {
        EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(earlier, group))) << "group " << group;
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(b_tail.hash.ToString(), group)))
            << "group " << group;
    }
    for (std::size_t page = 0; page < 4; ++page) {
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_[page], 0))) << "page " << page;
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(b_hashes[page], 0))) << "page " << page;
    }
    // A's KV duplicates free only one parent, short of the three needed.
    // Its older State still leaves by LRU; the now-unneeded KV victims return.
    const CacheEvictor::HostEvictionStats& host_evictions = coordinator_.Evictor().HostEvictions();
    EXPECT_EQ(host_evictions.superseded.blocks, 0u);
    EXPECT_EQ(host_evictions.duplicate_kv.blocks, 0u);
    EXPECT_EQ(host_evictions.lru.blocks, 3u);
    EXPECT_EQ(host_evictions.lru.device_resident, 0u);
    const PrefixProbe probe =
        coordinator_.Prober().ProbePromptPrefix({.prefix_hashes = hashes_, .tokens = a, .max_tokens = 26});
    EXPECT_EQ(probe.device.num_common_tokens, 26);
}

// A tail and the next full page are siblings in the boundary tree. The
// Device's deeper checkpoint may follow different tokens inside that page,
// so it cannot supersede the newer Host-only tail checkpoint.
TEST_F(HostSegmentPlanTest, ATailOnAnotherDeviceBranchIsNotSuperseded) {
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
    ASSERT_EQ(coordinator_.Prober()
                  .ProbePromptPrefix({.prefix_hashes = prefix_hashes, .tokens = tokens, .max_tokens = 18})
                  .host.num_common_tokens,
              18);
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = 3}};
    const HostCache::HostAllocationBatch batch =
        coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);

    EXPECT_EQ(batch.stats.allocated, 3u);
    for (std::uint32_t group = 0; group < 4; ++group) {
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(tail.hash.ToString(), group))) << "group " << group;
        EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(older_tail.hash.ToString(), group)))
            << "group " << group;
    }
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().superseded.blocks, 0u);
    EXPECT_EQ(coordinator_.Prober()
                  .ProbePromptPrefix({.prefix_hashes = prefix_hashes, .tokens = tokens, .max_tokens = 18})
                  .host.num_common_tokens,
              18);
}

// An aligned checkpoint published by another request is not evidence that
// the newer Host tail continued along the Device branch. The old unrelated
// session leaves by LRU when it alone funds the demand.
TEST_F(HostSegmentPlanTest, AnAlignedCheckpointDoesNotHideATailOnAnotherDeviceBranch) {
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

    EXPECT_EQ(batch.stats.allocated, groups.size());
    for (std::uint32_t group = 0; group < 4; ++group) {
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(tail.hash.ToString(), group))) << "group " << group;
        EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(older_tail.hash.ToString(), group)))
            << "group " << group;
    }
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().superseded.blocks, 0u);
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().duplicate_kv.blocks, 0u)
        << "the older session alone funds the demand; unneeded duplicates are restored";
    EXPECT_EQ(coordinator_.Prober()
                  .ProbePromptPrefix({.prefix_hashes = prefix_hashes, .tokens = tokens, .max_tokens = 18})
                  .host.num_common_tokens,
              18);
}

// A request actually resumes from the Host tail and publishes its deeper
// checkpoint under the admission's epoch. That proves the continuation even
// though the tail and the new full pages are siblings in the boundary tree.
class HostContinuationPlanTest : public HostSegmentPlanTest, public ::testing::WithParamInterface<bool> {};

TEST_P(HostContinuationPlanTest, AResumedHostTailIsSupersededByItsDeviceContinuation) {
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
        ASSERT_TRUE(admitted.has_value());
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
                ASSERT_TRUE(device_checkpoint.back());
            }
        }
        coordinator_.Free(tables);
    }
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = 3}};
    const HostCache::HostAllocationBatch batch =
        coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);

    EXPECT_EQ(batch.stats.allocated, 3u);
    for (std::uint32_t group = 0; group < 4; ++group) {
        EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(tail.hash.ToString(), group)))
            << "group " << group;
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(older.hash.ToString(), group)))
            << "group " << group;
    }
    // The old tail leaves, but its aligned history still serves the deeper
    // Device checkpoint and is not part of this victim.
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().superseded.blocks, 4u);
    for (const auto& hash : input_hashes) {
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(hash, 0)));
    }
    EXPECT_EQ(coordinator_.Prober()
                  .ProbePromptPrefix({.prefix_hashes = hashes_, .tokens = tokens, .max_tokens = 26})
                  .device.num_common_tokens,
              26);
}

INSTANTIATE_TEST_SUITE_P(DeviceCheckpointOwnership, HostContinuationPlanTest, ::testing::Values(false, true));

// The next prompt can share the aligned checkpoint and diverge before the
// deeper Device frontier. Its KV remains usable while Host State ages by LRU.
TEST_F(HostSegmentPlanTest, AnAlignedHostCheckpointSurvivesADeviceContinuationAndAnOlderVictim) {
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
        ASSERT_TRUE(admitted.has_value());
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
    ASSERT_EQ(std::max(before.device.num_common_tokens, before.host.num_common_tokens), 16);
    ASSERT_FALSE(coordinator_.GroupPrefixIndex(1).Contains(pool_, Key(useful, 1)));
    ASSERT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(useful, 1)));
    HoldFreeCapacity(host_pool_, 0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = 3}};
    const auto allocation = coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);
    ASSERT_EQ(allocation.stats.allocated, 3u);
    const auto after = coordinator_.Prober().ProbePromptPrefix(prompt);
    const auto hit_after = std::max(after.device.num_common_tokens, after.host.num_common_tokens);
    const auto kv_after = std::max(after.device.kv_tokens, after.host.kv_tokens);
    EXPECT_EQ(kv_after, 16);
    EXPECT_EQ(hit_after, 16);
    EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(older, 1)));
    for (const auto group : state_group_ids_) {
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(useful, group)));
    }
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().superseded.blocks, 0u);
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().lru.blocks, 3u);
}

// The Device's KV with the Host's checkpoint is no duplicate (the Device
// alone cannot resume there) and nothing supersedes it: it is Host-only
// cache, and the older Host-only session goes first. The Host checkpoint
// still resumes on the Device's KV.
TEST_F(HostSegmentPlanTest, DeviceKvWithHostCheckpointIsNotADuplicate) {
    const std::vector<std::int32_t> older = MakeTokens(16, 100);
    WriteBack(older);
    const std::vector<std::string> older_hashes = hashes_;
    const std::string checkpoint = CheckpointOnHost(1, {1, 2, 3}, /*device_keeps_checkpoint=*/false);
    const std::vector<std::string> checkpoint_pages = hashes_;
    ASSERT_EQ(coordinator_.Store().DeviceBoundaryResidency(Key(checkpoint, 0), /*tail_tokens=*/0),
              CacheStore::BoundaryResidency::kPartial);
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = 3}};
    const HostCache::HostAllocationBatch batch =
        coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);

    EXPECT_EQ(batch.stats.allocated, 3u);
    for (std::uint32_t group = 1; group <= 3; ++group) {
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(checkpoint, group))) << "group " << group;
        EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(older_hashes[3], group))) << "group " << group;
    }
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().lru.blocks, 7u) << "the older session's pages and checkpoints";
    const PrefixProbe probe = coordinator_.Prober().ProbePromptPrefix(
        {.prefix_hashes = checkpoint_pages, .tokens = MakeTokens(16, 1), .max_tokens = 16});
    EXPECT_EQ(probe.device.full_page_tokens, 16);
    EXPECT_EQ(probe.host.num_common_tokens, 16);
}

// The Host holds a checkpoint at 16, the older, and a deeper one at 22 on the
// same chain: the page at 16 still serves the deeper checkpoint boundary, so
// only the three checkpoints at 16 leave, and the Host still resumes at 22.
TEST_F(HostSegmentPlanTest, ANestedCheckpointLeavesWithoutItsPages) {
    const std::vector<std::int32_t> tokens = MakeTokens(22);
    WriteBack({tokens.begin(), tokens.begin() + 16});
    const TailPublication tail = *WriteBack(tokens);
    ASSERT_EQ(NodeOf(hashes_[3]).checkpoint_boundaries_in_subtree, (CheckpointBoundaryCounts{0, 2}));
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = 3}};
    const HostCache::HostAllocationBatch batch =
        coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);

    EXPECT_EQ(batch.stats.allocated, 3u);
    for (std::uint32_t group = 1; group <= 3; ++group) {
        EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_[3], group))) << "group " << group;
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(tail.hash.ToString(), group))) << "group " << group;
    }
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().lru.blocks, 3u) << "the three checkpoints at 16";
    EXPECT_EQ(coordinator_.Host().NumHostCachedBlocks(), 9) << "five pages, the tail block and its checkpoints";
    const PrefixProbe probe =
        coordinator_.Prober().ProbePromptPrefix({.prefix_hashes = hashes_, .tokens = tokens, .max_tokens = 22});
    EXPECT_EQ(probe.host.num_common_tokens, 22);
}

// Two Host-only sessions share their first two pages. The older one's segment
// climbs to its own pages only: the shared pages stay for the newer checkpoint
// boundary.
TEST_F(HostSegmentPlanTest, ALeafHostSegmentStopsBelowPagesAnotherCheckpointShares) {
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

    EXPECT_EQ(batch.stats.allocated, 3u);
    for (std::uint32_t group = 0; group < 4; ++group) {
        EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(a_tail.hash.ToString(), group)))
            << "group " << group;
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(b_tail.hash.ToString(), group)))
            << "group " << group;
    }
    for (std::size_t page = 0; page < 4; ++page) {
        EXPECT_EQ(coordinator_.Host().ContainsHostCachedBlock(Key(a_hashes[page], 0)), page < 2) << "page " << page;
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_[page], 0))) << "page " << page;
    }
    // A's last two pages, and its tail block and three checkpoints.
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().lru.blocks - before.lru.blocks, 6u);
}

// The same sessions, and a demand both checkpoint boundaries must fund in one
// plan: once the older checkpoint boundary is taken, the newer one is the last
// Host checkpoint boundary under the shared pages, so its segment climbs to the
// root and the Host is left empty.
TEST_F(HostSegmentPlanTest, SharedHostPagesLeaveWithTheLastCheckpointUnderThem) {
    const std::vector<std::int32_t> a = MakeTokens(18);
    std::vector<std::int32_t> b = MakeTokens(18, 100);
    std::copy_n(a.begin(), 2 * kP, b.begin());
    WriteBack(a);
    WriteBack(b);
    ASSERT_EQ(coordinator_.Host().NumHostCachedBlocks(), 14);
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const std::vector<std::uint32_t> groups{1, 2, 3, 1, 2, 3};
    const std::vector<std::int32_t> buckets(groups.size(), 0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = 6}};
    const HostCache::HostAllocationBatch batch = coordinator_.Host().AcquireHostSegments(groups, buckets, segments);

    EXPECT_EQ(batch.stats.allocated, 6u);
    EXPECT_EQ(coordinator_.Host().NumHostCachedBlocks(), 0);
    EXPECT_EQ(Tree().Size(), 0u);
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().lru.blocks, 14u) << "every Host entry";
}

// A dead entry (a checkpoint boundary missing a State group's checkpoint) goes
// first but frees two parents of the three needed; the Host-only checkpoint
// boundary after it frees three. The restore pass returns the dead entry: the
// checkpoint boundary alone suffices.
TEST_F(HostSegmentPlanTest, TheRestorePassReturnsUnneededVictims) {
    const std::string partial = CheckpointOnHost(100, {1, 2}, /*device_keeps_checkpoint=*/false);
    const std::string whole = CheckpointOnHost(200, {1, 2, 3}, /*device_keeps_checkpoint=*/false);
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = 3}};
    const HostCache::HostAllocationBatch batch =
        coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);

    EXPECT_EQ(batch.stats.allocated, 3u);
    for (std::uint32_t group = 1; group <= 3; ++group) {
        EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(whole, group))) << "group " << group;
        EXPECT_EQ(coordinator_.Host().ContainsHostCachedBlock(Key(partial, group)), group <= 2) << "group " << group;
    }
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().lru.blocks, 3u);
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().dead_entry.blocks, 0u);
}

// A load pins the older session's tail KV, not its State. Reclaim that
// checkpoint alone, retaining both sessions' history and the newer State.
TEST_F(HostSegmentPlanTest, PinnedHistoryKeepsPagesWhileUnusedStateLeaves) {
    const TailPublication a_tail = *WriteBack(MakeTokens(18));
    const std::vector<std::string> a_hashes = hashes_;
    const TailPublication b_tail = *WriteBack(MakeTokens(18, 100));
    const CacheBlockRef load = coordinator_.Store().AcquireHostCachedBlock(Key(a_tail.hash.ToString(), 0));
    ASSERT_TRUE(static_cast<bool>(load));
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const CacheEvictor::HostEvictionStats before = coordinator_.Evictor().HostEvictions();
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = 3}};
    const HostCache::HostAllocationBatch batch =
        coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);

    EXPECT_EQ(batch.stats.allocated, 3u);
    for (std::uint32_t group = 0; group < 4; ++group) {
        EXPECT_EQ(coordinator_.Host().ContainsHostCachedBlock(Key(a_tail.hash.ToString(), group)), group == 0)
            << "group " << group;
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(b_tail.hash.ToString(), group)))
            << "group " << group;
    }
    for (std::size_t page = 0; page < 4; ++page) {
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(a_hashes[page], 0))) << "page " << page;
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_[page], 0))) << "page " << page;
    }
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().lru.blocks - before.lru.blocks, 3u);
    const auto newer_probe = coordinator_.Prober().ProbePromptPrefix(
        {.prefix_hashes = hashes_, .tokens = MakeTokens(18, 100), .max_tokens = 18});
    EXPECT_EQ(newer_probe.host.num_common_tokens, 18);
}

// A load pins the older session's second page: its segment climbs no higher
// than the page under it and leaves without the two pages it cannot take.
TEST_F(HostSegmentPlanTest, TheClimbStopsBelowAPageInUse) {
    const TailPublication a_tail = *WriteBack(MakeTokens(18));
    const std::vector<std::string> a_hashes = hashes_;
    const TailPublication b_tail = *WriteBack(MakeTokens(18, 100));
    const CacheBlockRef load = coordinator_.Store().AcquireHostCachedBlock(Key(a_hashes[1], 0));
    ASSERT_TRUE(static_cast<bool>(load));
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const CacheEvictor::HostEvictionStats before = coordinator_.Evictor().HostEvictions();
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = 3}};
    const HostCache::HostAllocationBatch batch =
        coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);

    EXPECT_EQ(batch.stats.allocated, 3u);
    for (std::uint32_t group = 0; group < 4; ++group) {
        EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(a_tail.hash.ToString(), group)))
            << "group " << group;
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(b_tail.hash.ToString(), group)))
            << "group " << group;
    }
    for (std::size_t page = 0; page < 4; ++page) {
        EXPECT_EQ(coordinator_.Host().ContainsHostCachedBlock(Key(a_hashes[page], 0)), page < 2) << "page " << page;
    }
    // A's last two pages, and its tail block and three checkpoints.
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().lru.blocks - before.lru.blocks, 6u);
}

// Three segments of three, three and twelve State blocks against three
// Host-only checkpoint boundaries of three checkpoints each: the last segment
// cannot be funded and goes whole, and the restore pass returns the checkpoint
// boundary taken only for it.
TEST_F(HostSegmentPlanTest, ADroppedSegmentEvictsNothing) {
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

    EXPECT_EQ(batch.stats.allocated, 6u);
    EXPECT_EQ(batch.stats.unallocated, 12u);
    for (std::size_t row = 0; row < groups.size(); ++row) {
        EXPECT_EQ(static_cast<bool>(batch.blocks[row]), row < 6) << "row " << row;
    }
    for (std::uint32_t group = 1; group <= 3; ++group) {
        EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(checkpoint_hashes[0], group)))
            << "group " << group;
        EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(checkpoint_hashes[1], group)))
            << "group " << group;
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(checkpoint_hashes[2], group))) << "group " << group;
    }
    // The first two checkpoint boundaries' three checkpoints each.
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().lru.blocks - before.lru.blocks, 6u);
}

// The oldest checkpoint boundary, X, has only its checkpoints on the Host, over
// the Device's KV; three newer Host checkpoint boundaries Y hang under it, each
// two pages and its checkpoints. Segments of three and twelve State blocks: the
// second cannot be funded and is dropped after every checkpoint boundary was
// taken. X's checkpoints are no Host page, so each Y continues the Device's
// prefix without them: the restore pass returns every Y, and X alone funds the
// first segment.
TEST_F(HostSegmentPlanTest, ADroppedSegmentCostsNoSessionUnderCheckpointsOverTheDevicesKv) {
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
    ASSERT_EQ(NodeOf(x).checkpoint_boundaries_in_subtree, (CheckpointBoundaryCounts{0, 4}));
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    std::vector<std::uint32_t> groups;
    for (std::int32_t copy = 0; copy < 5; ++copy) {
        groups.insert(groups.end(), {1, 2, 3});
    }
    const std::vector<std::int32_t> buckets(groups.size(), 0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = 3},
                              HostSegmentRows{.first_row = 3, .past_end_row = 15}};
    const HostCache::HostAllocationBatch batch = coordinator_.Host().AcquireHostSegments(groups, buckets, segments);

    EXPECT_EQ(batch.stats.allocated, 3u);
    EXPECT_EQ(batch.stats.unallocated, 12u);
    for (std::uint32_t group = 1; group <= 3; ++group) {
        EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(x, group))) << "group " << group;
    }
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().lru.blocks, 3u) << "X's three checkpoints";
    for (const std::vector<std::string>& branch : branches) {
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(branch[0], 0)));
        for (std::uint32_t group = 0; group < 4; ++group) {
            EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(branch[1], group))) << "group " << group;
        }
    }
}

// X's checkpoints are on the Host over the Device's KV, and the page under X is
// on the Host without a checkpoint boundary: a dead entry, taken first, then X,
// a leaf checkpoint boundary. X's checkpoints alone fund the segment and its
// page stays on the Device, so the restore pass returns the page under it.
TEST_F(HostSegmentPlanTest, APageUnderCheckpointsOverTheDevicesKvReturnsWithoutThem) {
    const std::string x = CheckpointOnHost(1, {1, 2, 3}, /*device_keeps_checkpoint=*/false);
    std::vector<BlockTable> tables(4);
    PublishFinal(tables, MakeTokens(5 * kP, 1));
    coordinator_.Free(tables);
    const std::string page = hashes_[4];
    StoreOnHost(Key(page, 0));
    // The other State groups' go along.
    EvictOnDevice(Key(page, 1));
    EvictOnDevice(Key(page, 0));
    ASSERT_EQ(NodeOf(page).parent, &NodeOf(x));
    ASSERT_EQ(NodeOf(x).checkpoint_boundaries_in_subtree, (CheckpointBoundaryCounts{0, 1}));
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = 3}};
    const HostCache::HostAllocationBatch batch =
        coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);

    EXPECT_EQ(batch.stats.allocated, 3u);
    EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(page, 0)));
    for (std::uint32_t group = 1; group <= 3; ++group) {
        EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(x, group))) << "group " << group;
    }
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().dead_entry.blocks, 0u);
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().lru.blocks, 3u) << "X's three checkpoints";
}

// Session A's tail was written to the Host, and its Device copy then lost all
// but one checkpoint, still pinned when the tail's KV left. That Device
// checkpoint boundary is A's own, not a deeper one: A's Host checkpoint
// boundary is Host-only cache, and the older Host-only session goes first.
TEST_F(HostSegmentPlanTest, AHostTailIsNotSupersededByItsOwnDeviceCheckpoint) {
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
    ASSERT_TRUE(NodeOf(tail.hash.ToString()).HasCheckpoint(kDevice));
    ASSERT_EQ(coordinator_.Store().DeviceBoundaryResidency(Key(tail.hash.ToString(), 0), tail.tail_tokens),
              CacheStore::BoundaryResidency::kPartial);
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = 3}};
    const HostCache::HostAllocationBatch batch =
        coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);

    EXPECT_EQ(batch.stats.allocated, 3u);
    for (std::uint32_t group = 0; group < 4; ++group) {
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(tail.hash.ToString(), group))) << "group " << group;
        EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(older.hash.ToString(), group)))
            << "group " << group;
    }
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().superseded.blocks, 0u);
}

// Session A's checkpoint boundary at 18 is a Host tail; the Device then holds
// A's pages and a checkpoint boundary at 16, on the tail's page but shallower
// than the tail. Nothing deeper than 18 is on the Device, so A's checkpoint
// boundary is Host-only cache, and the older Host-only session goes first.
TEST_F(HostSegmentPlanTest, AShallowerDeviceCheckpointDoesNotSupersedeATail) {
    const TailPublication older = *WriteBack(MakeTokens(18, 100));
    const std::vector<std::string> older_hashes = hashes_;
    const TailPublication tail = *WriteBack(MakeTokens(18));
    std::vector<BlockTable> tables(4);
    PublishFinal(tables, MakeTokens(16));
    coordinator_.Free(tables);
    ASSERT_TRUE(NodeOf(hashes_[3]).HasCheckpoint(kDevice));
    ASSERT_EQ(NodeOf(tail.hash.ToString()).parent, &NodeOf(hashes_[3]));
    ASSERT_FALSE(NodeOf(tail.hash.ToString()).HasCheckpoint(kDevice));
    HoldFreeCapacity(host_pool_, /*spare_parents=*/0);
    const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = 3}};
    const HostCache::HostAllocationBatch batch =
        coordinator_.Host().AcquireHostSegments(state_group_ids_, zero_buckets_, segments);

    EXPECT_EQ(batch.stats.allocated, 3u);
    for (std::uint32_t group = 0; group < 4; ++group) {
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(tail.hash.ToString(), group))) << "group " << group;
        EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(older.hash.ToString(), group)))
            << "group " << group;
    }
    for (std::size_t page = 0; page < 4; ++page) {
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_[page], 0))) << "page " << page;
        EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(older_hashes[page], 0))) << "page " << page;
    }
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().superseded.blocks, 0u);
    // The older session's four pages, and its tail block and three checkpoints.
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().lru.blocks, 8u);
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
TEST_F(ShardedHostSegmentPlanTest, ABucketTheHostCannotFillDropsItsSegmentWhole) {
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
    ASSERT_EQ(host_pool_.FreeSlotsByBucket(0)[0], 1);
    ASSERT_EQ(host_pool_.FreeSlotsByBucket(0)[1], 0);
    ASSERT_EQ(host_pool_.NumEmptyLcmBlocks(), 0);
    const std::vector<std::uint32_t> groups{0, 0, 0};
    for (const bool two_bucket_segment_first : {false, true}) {
        SCOPED_TRACE(two_bucket_segment_first);
        const std::vector<std::int32_t> buckets =
            two_bucket_segment_first ? std::vector<std::int32_t>{0, 1, 0} : std::vector<std::int32_t>{0, 0, 1};
        const std::size_t first_segment_rows = two_bucket_segment_first ? 2 : 1;
        const std::array segments{HostSegmentRows{.first_row = 0, .past_end_row = first_segment_rows},
                                  HostSegmentRows{.first_row = first_segment_rows, .past_end_row = 3}};
        const HostCache::HostAllocationBatch batch = coordinator_.Host().AcquireHostSegments(groups, buckets, segments);

        EXPECT_EQ(batch.stats.allocated, two_bucket_segment_first ? 0u : 1u);
        EXPECT_EQ(static_cast<bool>(batch.blocks[0]), !two_bucket_segment_first);
        EXPECT_FALSE(static_cast<bool>(batch.blocks[1]));
        EXPECT_FALSE(static_cast<bool>(batch.blocks[2]));
        if (batch.blocks[0]) {
            EXPECT_EQ(coordinator_.Allocator(0).BucketOf(batch.blocks[0]->Location()), 0);
        }
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_[0], 0)));
        for (const auto reason :
             {&CacheEvictor::HostEvictionStats::lru, &CacheEvictor::HostEvictionStats::duplicate,
              &CacheEvictor::HostEvictionStats::superseded, &CacheEvictor::HostEvictionStats::dead_entry,
              &CacheEvictor::HostEvictionStats::tail_cap, &CacheEvictor::HostEvictionStats::flush,
              &CacheEvictor::HostEvictionStats::duplicate_kv, &CacheEvictor::HostEvictionStats::clean}) {
            EXPECT_EQ((coordinator_.Evictor().HostEvictions().*reason).blocks, 0u);
        }
    }
}

// The oldest victim X, a page no Host checkpoint boundary is under (dead), sits
// in bucket 0 beside held blocks and frees a bucket-0 slot only; the newer
// Host-only checkpoint boundary Y frees its three State parents. One Full row
// in bucket 1 takes X, which does not fit it, then Y, which does; the restore
// pass returns X, and the row lands in a parent Y emptied, in bucket 1. The
// bucket-wise TheRestorePassReturnsUnneededVictims.
TEST_F(ShardedHostSegmentPlanTest, AVictimInTheWrongBucketIsReturned) {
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

    EXPECT_EQ(batch.stats.allocated, 1u);
    ASSERT_TRUE(static_cast<bool>(batch.blocks[0]));
    EXPECT_EQ(coordinator_.Allocator(0).BucketOf(batch.blocks[0]->Location()), 1);
    EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(x, 0)));
    for (std::uint32_t group = 1; group <= 3; ++group) {
        EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(y, group))) << "group " << group;
    }
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().lru.blocks, 3u);
    EXPECT_EQ(coordinator_.Evictor().HostEvictions().dead_entry.blocks, 0u);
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
TEST(ShardedSegmentEvictionTest, ADeviceBucketShortageEvictsOnlyWhatFundsTheBucket) {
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
    ASSERT_TRUE(AdmitForTest(coordinator, tables, 3 * kP));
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
    ASSERT_TRUE(third_page && CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, 0, *third_page));
    // The first parent's two free slots are held while a and b take the
    // second parent's; the slot beside each in its bucket is held after it.
    std::vector<CacheBlockRef> held = pool.AcquireBlocksInBuckets(0, std::array<std::int32_t, 2>{0, 1});
    for (std::int32_t session = 0; session < 2; ++session) {
        ASSERT_TRUE(AdmitForTest(coordinator, tables, kP));
        CacheCompletedBlocksForTest(coordinator, tables, std::span<const std::string>(a_and_b).subspan(session, 1),
                                    CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                    /*first_new_prefix_page=*/0, /*num_computed_tokens=*/kP,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/false);
        coordinator.Free(tables);
        held.push_back(pool.AcquireBlocksInBuckets(0, std::array<std::int32_t, 1>{session}).front());
    }
    held[0].reset();
    ASSERT_EQ(pool.FreeSlotsByBucket(0)[0], 1);
    ASSERT_EQ(pool.FreeSlotsByBucket(0)[1], 0);
    ASSERT_EQ(pool.NumEmptyLcmBlocks(), 0);
    for (std::int32_t session = 0; session < 2; ++session) {
        const std::optional<CacheBlockLocation> location =
            CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, 0, Key(a_and_b[session], 0));
        ASSERT_TRUE(location.has_value());
        ASSERT_EQ(coordinator.Allocator(0).BucketOf(*location), session) << "a in bucket 0, b in bucket 1";
    }
    const PromptPrefix prompt{.prefix_hashes = s_hashes, .tokens = s, .max_tokens = 3 * kP};
    const std::uint64_t evicted_before = coordinator.DeviceEvictions().admission.blocks;

    const std::optional<AdmissionResult> admitted = AdmitForTest(
        coordinator, tables, coordinator.Prober().ProbePromptPrefix(prompt), GroupDemand{.extent = DenseGrowth{1}});
    ASSERT_TRUE(admitted);
    ASSERT_EQ(admitted->load_pairs.size(), 1u);
    EXPECT_EQ(coordinator.Allocator(0).BucketOf(admitted->load_pairs[0].source->Location()), 1);
    EXPECT_EQ(coordinator.Allocator(0).BucketOf(admitted->load_pairs[0].destination->Location()), 1);
    EXPECT_TRUE(coordinator.GroupPrefixIndex(0).Contains(pool, Key(a_and_b[0], 0)));
    EXPECT_FALSE(coordinator.GroupPrefixIndex(0).Contains(pool, Key(a_and_b[1], 0)));
    EXPECT_EQ(coordinator.DeviceEvictions().admission.blocks - evicted_before, 1u);
    std::vector<CacheEvictor::EvictedSegment> segments = coordinator.TakeEvictedSegments();
    ASSERT_EQ(segments.size(), 1u);
    ASSERT_EQ(segments[0].members.size(), 1u);
    EXPECT_EQ(segments[0].members[0].key, Key(a_and_b[1], 0));
    coordinator.Host().SettleEvictedSegment(std::move(segments[0]), /*placed_on_host=*/false);
    coordinator.Free(tables);
}

// As above, but a live request holds b: no victim funds bucket 1, so the
// admission waits -- nothing is evicted or recorded, and no Host entry stays
// pinned -- until the request lets go, when the same admission evicts b.
TEST(ShardedSegmentEvictionTest, ADeviceBucketThatCannotBeFundedMakesTheAdmissionWait) {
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
    ASSERT_TRUE(AdmitForTest(coordinator, tables, 3 * kP));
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
    ASSERT_TRUE(third_page && CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, 0, *third_page));
    // The first parent's two free slots are held while a and b take the
    // second parent's; the slot beside each in its bucket is held after it.
    std::vector<CacheBlockRef> held = pool.AcquireBlocksInBuckets(0, std::array<std::int32_t, 2>{0, 1});
    for (std::int32_t session = 0; session < 2; ++session) {
        ASSERT_TRUE(AdmitForTest(coordinator, tables, kP));
        CacheCompletedBlocksForTest(coordinator, tables, std::span<const std::string>(a_and_b).subspan(session, 1),
                                    CacheCoordinatorTestAccess::NextAccessEpoch(coordinator),
                                    /*first_new_prefix_page=*/0, /*num_computed_tokens=*/kP,
                                    CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                    /*publish_state=*/false);
        coordinator.Free(tables);
        held.push_back(pool.AcquireBlocksInBuckets(0, std::array<std::int32_t, 1>{session}).front());
    }
    held[0].reset();
    ASSERT_EQ(pool.FreeSlotsByBucket(0)[0], 1);
    ASSERT_EQ(pool.FreeSlotsByBucket(0)[1], 0);
    ASSERT_EQ(pool.NumEmptyLcmBlocks(), 0);
    for (std::int32_t session = 0; session < 2; ++session) {
        const std::optional<CacheBlockLocation> location =
            CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, 0, Key(a_and_b[session], 0));
        ASSERT_TRUE(location.has_value());
        ASSERT_EQ(coordinator.Allocator(0).BucketOf(*location), session) << "a in bucket 0, b in bucket 1";
    }
    const PromptPrefix prompt{.prefix_hashes = s_hashes, .tokens = s, .max_tokens = 3 * kP};
    const std::uint64_t evicted_before = coordinator.DeviceEvictions().admission.blocks;
    CacheBlockRef reader = coordinator.GroupPrefixIndex(0).Find(pool, Key(a_and_b[1], 0));
    ASSERT_TRUE(static_cast<bool>(reader));
    EXPECT_FALSE(AdmitForTest(coordinator, tables, coordinator.Prober().ProbePromptPrefix(prompt),
                              GroupDemand{.extent = DenseGrowth{1}}));
    EXPECT_EQ(coordinator.DeviceEvictions().admission.blocks, evicted_before);
    EXPECT_TRUE(coordinator.TakeEvictedSegments().empty());
    EXPECT_TRUE(coordinator.GroupPrefixIndex(0).Contains(pool, Key(a_and_b[0], 0)));
    EXPECT_TRUE(coordinator.GroupPrefixIndex(0).Contains(pool, Key(a_and_b[1], 0)));
    EXPECT_EQ(coordinator.Host().NumPinnedHostCachedBlocks(), 0);

    reader.reset();
    const std::optional<AdmissionResult> admitted = AdmitForTest(
        coordinator, tables, coordinator.Prober().ProbePromptPrefix(prompt), GroupDemand{.extent = DenseGrowth{1}});
    ASSERT_TRUE(admitted);
    ASSERT_EQ(admitted->load_pairs.size(), 1u);
    EXPECT_EQ(coordinator.Allocator(0).BucketOf(admitted->load_pairs[0].source->Location()),
              coordinator.Allocator(0).BucketOf(admitted->load_pairs[0].destination->Location()));
    EXPECT_TRUE(coordinator.GroupPrefixIndex(0).Contains(pool, Key(a_and_b[0], 0)));
    EXPECT_FALSE(coordinator.GroupPrefixIndex(0).Contains(pool, Key(a_and_b[1], 0)));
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
TEST(HostSegmentPlanWithoutStateTest, LaterSegmentNotStarvedByAnEarlierOne) {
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
    ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 0);
    const std::vector<std::uint32_t> groups{0, 1};
    const std::vector<std::int32_t> buckets{0, 0};
    const std::array segments{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 1},
                              HostCache::HostSegmentRows{.first_row = 1, .past_end_row = 2}};
    const HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostSegments(groups, buckets, segments);

    EXPECT_EQ(batch.stats.allocated, 2u);
    ASSERT_TRUE(batch.blocks[0] && batch.blocks[1]);
    EXPECT_EQ(host_pool.BoundGroup(batch.blocks[0]->Location().lcm_block_id), 0u);
    EXPECT_EQ(host_pool.BoundGroup(batch.blocks[1]->Location().lcm_block_id), 1u);
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(Key("v", 1)));
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(Key("c", 0)));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key("p", 0)));
    EXPECT_EQ(coordinator.Evictor().HostEvictions().lru.blocks, 2u);
}

// The mixed-packing variant of that starvation with a State group, on
// a hand-built pool: group 0's parent holds A and the newer B, the State
// group's parent the oldest checkpoint S. With State groups a page no
// checkpoint resumes is a dead entry, so A and B are taken before S; the
// restore pass then returns B, which the joint fit does not need -- {A, S}
// leave, not {S, A, B}.
TEST(HostSegmentPlanSmallPoolTest, MixedPackingEvictsNoNewerEntry) {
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
    ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 0);
    const std::vector<std::uint32_t> groups{0, 1};
    const std::vector<std::int32_t> buckets{0, 0};
    const std::array segments{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 2}};
    const HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostSegments(groups, buckets, segments);

    EXPECT_EQ(batch.stats.allocated, 2u);
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(Key("a", 0)));
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(Key("s", 1)));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key("b", 0)));
    EXPECT_EQ(coordinator.Evictor().HostEvictions().dead_entry.blocks, 1u) << "A";
    EXPECT_EQ(coordinator.Evictor().HostEvictions().lru.blocks, 1u) << "S";
}

// Without State groups a tail serves only while the probe enumerates it: the
// per-prior cap dropped this one while a load pinned its Host block, so the
// block stayed without its hint. It is a dead entry, taken before the older
// Host-only page.
TEST(HostSegmentPlanWithoutStateTest, ACappedTailIsADeadEntry) {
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
        ASSERT_TRUE(AdmitForTest(coordinator, tables, kP));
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
    ASSERT_TRUE(older_on_device && CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, 0, *older_on_device));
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
        ASSERT_TRUE(AdmitForTest(coordinator, tables, kP + 3));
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
    ASSERT_EQ(coordinator.TailCapEvictions(), 1);
    load.reset();
    ASSERT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key(tails[0].hash.ToString(), 0)));
    const CacheBlockRef held = host_pool.AcquireBlock(0);
    ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 0);
    const std::vector<std::uint32_t> groups{0};
    const std::vector<std::int32_t> buckets{0};
    const std::array segments{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 1}};
    const HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostSegments(groups, buckets, segments);

    EXPECT_EQ(batch.stats.allocated, 1u);
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(Key(tails[0].hash.ToString(), 0)));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key(older[0], 0)));
    EXPECT_EQ(coordinator.Evictor().HostEvictions().dead_entry.blocks, 1u);
    EXPECT_EQ(coordinator.Evictor().HostEvictions().lru.blocks, 0u);
}

// The Device holds p and c, the Host p (a duplicate) and g, the suffix that
// continues the Device's p and c. p is a Host leaf, the first victim; g hangs
// under c, a page off the Host, so it does not leave with p.
TEST(HostSegmentPlanWithoutStateTest, AHostSuffixUnderADevicePageStaysWhenTheLeafAboveItGoes) {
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
    ASSERT_TRUE(AdmitForTest(coordinator, tables, 3 * kP));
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
    ASSERT_TRUE(g_on_device && CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, 0, *g_on_device));
    const CacheBlockRef held = host_pool.AcquireBlock(0);
    const std::vector<std::uint32_t> groups{0};
    const std::vector<std::int32_t> buckets{0};
    const std::array segments{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 1}};
    const HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostSegments(groups, buckets, segments);

    EXPECT_EQ(batch.stats.allocated, 1u);
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(Key(hashes[0], 0)));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key(hashes[2], 0)));
    EXPECT_EQ(coordinator.Evictor().HostEvictions().duplicate.blocks, 1u);
    EXPECT_EQ(coordinator.Evictor().HostEvictions().duplicate.device_resident, 1u);
}

// Group 0 (two blocks per parent) holds c1 beside a pinned entry and c0 alone;
// group 1 needs a whole parent. c1, the Host leaf, goes first but frees only a
// hole; c0, a Host leaf by then, empties its parent. The restore pass cannot
// return c1 though the fit no longer needs it: the Host would keep c1 without
// c0.
TEST(HostSegmentPlanWithoutStateTest, TheRestorePassKeepsGoneAPageWhoseParentLeft) {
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
    ASSERT_TRUE(AdmitForTest(coordinator, tables, 2 * kP));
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
            ASSERT_TRUE(location && CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, group, *location));
        }
    }
    const CacheBlockRef held = host_pool.AcquireBlock(1);
    ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 0);
    const std::vector<std::uint32_t> groups{1};
    const std::vector<std::int32_t> buckets{0};
    const std::array segments{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 1}};
    const HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostSegments(groups, buckets, segments);

    EXPECT_EQ(batch.stats.allocated, 1u);
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(Key(hashes[0], 0)));
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(Key(hashes[1], 0)));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key("z", 0)));
    EXPECT_EQ(coordinator.Evictor().HostEvictions().lru.blocks, 2u);
}

// p0 alone, the oldest, and the newer chain c0 c1 fill the Host. Segments of
// one and three blocks take p0, c1 and then c0, a Host leaf by then, before the
// second segment is dropped. The restore pass returns c0 first, and with c0
// back c1 returns under it: only p0, which the first segment needs, leaves.
TEST(HostSegmentPlanWithoutStateTest, TheRestorePassReturnsAPageOnceThePageAboveItIsBack) {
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
        ASSERT_TRUE(AdmitForTest(coordinator, tables, tokens));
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
            ASSERT_TRUE(location && CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, 0, *location));
        }
    }
    ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 0);
    const std::vector<std::uint32_t> groups{0, 0, 0, 0};
    const std::vector<std::int32_t> buckets{0, 0, 0, 0};
    const std::array segments{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 1},
                              HostCache::HostSegmentRows{.first_row = 1, .past_end_row = 4}};
    const HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostSegments(groups, buckets, segments);

    EXPECT_EQ(batch.stats.allocated, 1u);
    EXPECT_EQ(batch.stats.unallocated, 3u);
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(Key(p[0], 0)));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key(c[0], 0)));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key(c[1], 0)));
    EXPECT_EQ(coordinator.Evictor().HostEvictions().lru.blocks, 1u);
}

// Without State groups the candidates are the Host leaves: a chain c0-c3 and
// a newer one d0-d1. Three parents are needed: c3 goes, which leaves c2 a
// leaf, which goes next, then c1. c0 and d stay.
TEST(HostSegmentPlanWithoutStateTest, HostLeavesGoDeepestPageFirst) {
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
        ASSERT_TRUE(AdmitForTest(coordinator, tables, num_pages * kP));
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
            ASSERT_TRUE(location && CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, 0, *location));
        }
    }
    const std::vector<CacheBlockRef> held = host_pool.AcquireBlocks(0, host_pool.NumEmptyLcmBlocks());
    const std::vector<std::uint32_t> groups{0, 0, 0};
    const std::vector<std::int32_t> buckets{0, 0, 0};
    const std::array segments{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 3}};
    const HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostSegments(groups, buckets, segments);

    ASSERT_EQ(batch.stats.allocated, 3u);
    for (std::size_t page = 0; page < 4; ++page) {
        EXPECT_EQ(coordinator.Host().ContainsHostCachedBlock(Key(chains[0][page], 0)), page == 0) << "page " << page;
    }
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key(chains[1][0], 0)));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key(chains[1][1], 0)));
    EXPECT_EQ(coordinator.Evictor().HostEvictions().lru.blocks, 3u);
    // Each freed parent opens in the order it emptied: c3's, c2's, c1's.
    std::vector<std::int32_t> parents;
    for (const CacheBlockRef& block : batch.blocks) {
        parents.push_back(block->Location().lcm_block_id);
    }
    EXPECT_EQ(parents, (std::vector<std::int32_t>{4, 3, 2}));
}

// Two chains share c0: a = c0 a1 a2, the older, and b = c0 b1. Three parents
// are needed: a2, then a1, which a2 left a Host leaf, then b1. c0 becomes a
// Host leaf only once every branch under it is gone, so it stays though it is
// older than b1.
TEST(HostSegmentPlanWithoutStateTest, ASharedPageWaitsForEveryBranch) {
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
        ASSERT_TRUE(AdmitForTest(coordinator, tables, tokens));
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
        ASSERT_TRUE(location && CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, 0, *location));
    }
    ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 0);
    const std::vector<std::uint32_t> groups{0, 0, 0};
    const std::vector<std::int32_t> buckets{0, 0, 0};
    const std::array segments{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 3}};
    const HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostSegments(groups, buckets, segments);

    EXPECT_EQ(batch.stats.allocated, 3u);
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key(a[0], 0)));
    for (const std::string& hash : {a[1], a[2], b[1]}) {
        EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(Key(hash, 0)));
    }
    EXPECT_EQ(coordinator.Evictor().HostEvictions().lru.blocks, 3u);
}

// A wide fork: 64 one-page branches under c0, on the Host alone, Host-dated
// oldest first in the order they hang under it, and a segment that needs all
// their rows. Every branch goes; c0, which becomes a Host leaf once the last
// branch goes, stays.
TEST(HostSegmentPlanWithoutStateTest, AWideForkPageBecomesAHostLeafOnceItsLastBranchGoes) {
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
        ASSERT_TRUE(AdmitForTest(coordinator, tables, 2 * kP));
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
        ASSERT_TRUE(location && CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, 0, *location));
    }
    const std::optional<CacheBlockLocation> c0_on_device =
        CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, 0, Key(c0, 0));
    ASSERT_TRUE(c0_on_device && CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, 0, *c0_on_device));
    const std::vector<CacheBlockRef> held = host_pool.AcquireBlocks(0, host_pool.NumEmptyLcmBlocks());
    ASSERT_EQ(host_pool.NumEmptyLcmBlocks(), 0);
    // A segment larger than the entire fork must return every selected
    // page, including the parent, before the next placement can use it.
    const std::vector<std::uint32_t> oversized(kBranches + 2, 0);
    const std::vector<std::int32_t> oversized_buckets(oversized.size(), 0);
    const std::array whole{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = oversized.size()}};
    const auto rejected = coordinator.Host().AcquireHostSegments(oversized, oversized_buckets, whole);
    EXPECT_EQ(rejected.stats.allocated, 0u);
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key(c0, 0)));
    for (const std::string& hash : branches) {
        EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key(hash, 0)));
    }

    const std::vector<std::uint32_t> groups(kBranches, 0);
    const std::vector<std::int32_t> buckets(kBranches, 0);
    const std::array segments{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = kBranches}};
    const HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostSegments(groups, buckets, segments);

    EXPECT_EQ(batch.stats.allocated, kBranches);
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key(c0, 0)));
    for (const std::string& hash : branches) {
        EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(Key(hash, 0)));
    }
    EXPECT_EQ(coordinator.Evictor().HostEvictions().lru.blocks, kBranches);
}

// Two coordinators fed the same publications, Host copies and Device
// evictions plan the same victims and the same rows: every decision follows the
// tree's insertion order and the plan's ranks, never an address. K3 shape, the
// Full group's pages dealt over the parameter's KV-parallel shards; sessions of
// 18 tokens fork from the first at varying pages, every other one keeps its
// Device copy.
class HostSegmentPlanMirrorTest : public ::testing::TestWithParam<std::int32_t> {};

INSTANTIATE_TEST_SUITE_P(KvShards, HostSegmentPlanMirrorTest, ::testing::Values(1, 2, 4));

TEST_P(HostSegmentPlanMirrorTest, PlansMatchOnTwoMirroredCoordinators) {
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
            ASSERT_TRUE(AdmitForTest(coordinator, tables, 18));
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
            ASSERT_EQ(static_cast<bool>(lhs.blocks[row]), static_cast<bool>(rhs.blocks[row])) << "row " << row;
            if (lhs.blocks[row]) {
                EXPECT_EQ(lhs.blocks[row]->Location(), rhs.blocks[row]->Location()) << "row " << row;
                EXPECT_EQ(coordinators[0]
                              .Allocator(static_cast<std::int32_t>(groups[row]))
                              .BucketOf(lhs.blocks[row]->Location()),
                          buckets[row])
                    << "row " << row;
            }
        }
        EXPECT_EQ(lhs.stats.allocated, rhs.stats.allocated) << "round " << round;
        // Equal running totals after every round: equal victim counts by
        // reason in each round; the Contains loop below pins which entries.
        for (const auto reason :
             {&CacheEvictor::HostEvictionStats::lru, &CacheEvictor::HostEvictionStats::duplicate,
              &CacheEvictor::HostEvictionStats::superseded, &CacheEvictor::HostEvictionStats::dead_entry,
              &CacheEvictor::HostEvictionStats::tail_cap, &CacheEvictor::HostEvictionStats::flush,
              &CacheEvictor::HostEvictionStats::duplicate_kv, &CacheEvictor::HostEvictionStats::clean}) {
            EXPECT_EQ((coordinators[0].Evictor().HostEvictions().*reason).blocks,
                      (coordinators[1].Evictor().HostEvictions().*reason).blocks)
                << "round " << round;
            EXPECT_EQ((coordinators[0].Evictor().HostEvictions().*reason).device_resident,
                      (coordinators[1].Evictor().HostEvictions().*reason).device_resident)
                << "round " << round;
        }
        for (const CacheKey& key : keys) {
            EXPECT_EQ(coordinators[0].Host().ContainsHostCachedBlock(key),
                      coordinators[1].Host().ContainsHostCachedBlock(key))
                << "round " << round;
        }
    }
    EXPECT_LT(coordinators[0].Host().NumHostCachedBlocks(), static_cast<std::int32_t>(keys.size()))
        << "the plans evicted";
}

}  // namespace

}  // namespace tokenspeed::test
