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
#include <set>
#include <stdexcept>
#include <tuple>
#include <unordered_set>

namespace tokenspeed::test {
namespace {

std::vector<std::int32_t> BlockIds(const std::vector<CacheBlockRef>& refs) {
    std::vector<std::int32_t> ids;
    ids.reserve(refs.size());
    for (const CacheBlockRef& ref : refs) {
        ids.push_back(ref ? ref->Location().lcm_block_id : 0);
    }
    return ids;
}

TEST(CacheCoordinatorHostReplacement, ReusesOneColdChildBeforeRebindingAParent) {
    BlockPool device_pool(2, {2, 1});
    BlockPool host_pool(1, {2, 1});
    std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    const CacheKey first = Key("first", 0);
    const CacheKey second = Key("second", 0);
    CacheBlockRef first_ref = host_pool.AcquireBlock(0);
    CacheBlockRef second_ref = host_pool.AcquireBlock(0);
    coordinator.Host().CacheHostBlock(first_ref, first, std::nullopt);
    coordinator.Host().CacheHostBlock(second_ref, second, std::nullopt);
    first_ref.reset();
    second_ref.reset();

    CacheBlockRef replacement = coordinator.Host().AcquireHostBlock(0, /*bucket=*/0);

    ASSERT_TRUE(replacement);
    EXPECT_EQ(host_pool.BoundGroup(replacement->Location().lcm_block_id), 0u);
    EXPECT_EQ(coordinator.Host().NumHostCachedBlocks(), 1);
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(first));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(second));
}

TEST(CacheCoordinatorHostReplacement, RebindsACompleteEvictableParentAcrossGroups) {
    BlockPool device_pool(2, {2, 1});
    BlockPool host_pool(1, {2, 1});
    std::vector<CacheGroupSpec> specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    CacheBlockRef first = host_pool.AcquireBlock(0);
    CacheBlockRef second = host_pool.AcquireBlock(0);
    coordinator.Host().CacheHostBlock(first, Key("first", 0), std::nullopt);
    coordinator.Host().CacheHostBlock(second, Key("second", 0), std::nullopt);
    first.reset();
    second.reset();

    CacheBlockRef replacement = coordinator.Host().AcquireHostBlock(1, /*bucket=*/0);

    ASSERT_TRUE(replacement);
    EXPECT_EQ(host_pool.BoundGroup(replacement->Location().lcm_block_id), 1u);
    EXPECT_EQ(coordinator.Host().NumHostCachedBlocks(), 0);
}

// Publish a host page for (hash, group) directly (the scheduler's store path minus the
// D2H write): allocate -> hash -> free leaves it cached-and-evictable, like a committed store.
std::int32_t HostPut(CacheCoordinator& coordinator, BlockPool& host_pool, const std::string& content_hash,
                     std::uint32_t gid) {
    const CacheKey key = Key(content_hash, gid);
    CacheBlockRef block_ref = host_pool.AcquireBlock(gid);
    const std::int32_t id = block_ref->Location().lcm_block_id;
    coordinator.GroupPrefixIndex(static_cast<std::int32_t>(gid))
        .Register(host_pool, block_ref, key, NextTestAccessEpoch(), /*logical_block_index=*/-1,
                  CacheBoundaryKind::kChunk,
                  /*newly_cached=*/nullptr, /*session=*/nullptr);
    block_ref.reset();
    return id;
}

void HostHit(CacheCoordinator& coordinator, BlockPool& host_pool, const CacheKey& key, std::uint64_t access_epoch) {
    const auto group_index = static_cast<std::int32_t>(key.group_id);
    PrefixCacheIndex& index = coordinator.GroupPrefixIndex(group_index);
    const std::array keys{key};
    const GroupPrefixProbe probe =
        coordinator.GroupMatcher(group_index)
            .Probe(index, host_pool, keys, /*begin_block=*/0, /*end_block=*/1, /*extra_hits=*/nullptr);
    PrefixMatch match =
        index.AcquireMatched(host_pool, keys, /*begin_block=*/0, probe, access_epoch, /*session=*/nullptr);
    ASSERT_EQ(match.NumHitBlocks(), 1);
}

TEST(CacheCoordinatorHostReplacement, SameGroupUsesLastAccessAfterPrefixHits) {
    for (const bool refresh_old : {false, true}) {
        SCOPED_TRACE(refresh_old);
        BlockPool device_pool(2, {1});
        BlockPool host_pool(2, {1});
        const std::array specs{
            CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2}};
        CacheCoordinator coordinator = MakeCoordinator(
            specs, 2, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
            /*snapshot_pool=*/nullptr,
            /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
        HostPut(coordinator, host_pool, "old", 0);
        HostHit(coordinator, host_pool, Key("old", 0), NextTestAccessEpoch());
        HostPut(coordinator, host_pool, "new", 0);
        if (refresh_old) {
            HostHit(coordinator, host_pool, Key("old", 0), NextTestAccessEpoch());
        }

        CacheBlockRef replacement = coordinator.Host().AcquireHostBlock(0, /*bucket=*/0);

        ASSERT_TRUE(replacement);
        EXPECT_EQ(coordinator.Host().ContainsHostCachedBlock(Key("old", 0)), refresh_old);
        EXPECT_EQ(coordinator.Host().ContainsHostCachedBlock(Key("new", 0)), !refresh_old);
    }
}

TEST(CacheCoordinatorHostReplacement, DeviceUseRefreshesExistingHostRecency) {
    enum class Use { kHit, kPublication, kLatePublication };
    for (const bool state : {false, true}) {
        for (const Use use : {Use::kHit, Use::kPublication, Use::kLatePublication}) {
            SCOPED_TRACE(state);
            SCOPED_TRACE(static_cast<int>(use));
            BlockPool device_pool(8, {1});
            BlockPool host_pool(2, {1});
            const std::array specs{CacheGroupSpec{.attn_kind = state ? AttnKind::kState : AttnKind::kFull,
                                                  .cache_blocks_per_lcm_block = 1,
                                                  .block_granularity = state ? 0 : 4}};
            CacheCoordinator coordinator =
                MakeCoordinator(specs, 4, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                                /*snapshot_pool=*/nullptr,
                                /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                                /*checkpoint_retention_requests=*/0);
            const auto a = ContentHashes({{1, 2, 3, 4}});
            const auto b = ContentHashes({{5, 6, 7, 8}});
            const auto publish = [&](std::span<const std::string> hashes) {
                std::vector<BlockTable> tables(1);
                const auto admitted = AdmitForTest(coordinator, tables, 4);
                ASSERT_TRUE(admitted);
                CacheCompletedBlocksForTest(coordinator, tables, hashes, admitted->access_epoch, 0, 4,
                                            CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                            /*publish_state=*/state);
                coordinator.Free(tables);
            };
            for (const auto* hashes : {&a, &b}) {
                ASSERT_NO_FATAL_FAILURE(publish(*hashes));
                CacheBlockRef host = host_pool.AcquireBlock(0);
                ASSERT_TRUE(host);
                coordinator.Host().CacheHostBlock(host, Key(hashes->front(), 0), std::nullopt);
            }
            if (use == Use::kHit) {
                std::vector<BlockTable> tables(1);
                const auto admitted = AdmitForTest(coordinator, tables, coordinator.Prober().ProbePrefix(a),
                                                   GroupDemand{.extent = DenseGrowth{4}});
                ASSERT_TRUE(admitted);
                EXPECT_EQ(admitted->device_prefix_tokens, 4);
                coordinator.Free(tables);
            } else if (use == Use::kPublication) {
                ASSERT_NO_FATAL_FAILURE(publish(a));
            } else {
                std::vector<BlockTable> tables(1);
                const auto admitted = AdmitForTest(coordinator, tables, 4);
                ASSERT_TRUE(admitted);
                for (const auto* hashes : {&b, &a}) {
                    CacheBlockRef host = coordinator.Store().AcquireHostCachedBlock(Key(hashes->front(), 0));
                    ASSERT_TRUE(host);
                    coordinator.Host().CacheHostBlock(host, Key(hashes->front(), 0), std::nullopt);
                }
                CacheCompletedBlocksForTest(coordinator, tables, a, admitted->access_epoch, 0, 4,
                                            CacheBoundaryKind::kEndpoint, /*stream_completed_to_host=*/false,
                                            /*publish_state=*/state);
                coordinator.Free(tables);
            }
            EXPECT_EQ(coordinator.Host().NumHostCachedBlocks(), 2);
            EXPECT_EQ(coordinator.Host().NumPinnedHostCachedBlocks(), 0);
            EXPECT_TRUE(coordinator.Host().TakePendingStores().empty());
            CacheBlockRef incoming = coordinator.Host().AcquireHostBlock(0, 0);
            ASSERT_TRUE(incoming);
            EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key(a.front(), 0)));
            EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(Key(b.front(), 0)));
        }
    }
}

TEST(CacheCoordinatorHostReplacement, DeviceUseMergesSessionOwnershipOfExistingHostCopies) {
    enum class Use { kFullHit, kTailHit, kStateHit, kDecodeStateHit, kPublication };
    for (const Use use : {Use::kFullHit, Use::kTailHit, Use::kStateHit, Use::kDecodeStateHit, Use::kPublication}) {
        for (const std::string visitor : {"first", "second", ""}) {
            for (const bool ended : {false, true}) {
                SCOPED_TRACE(static_cast<int>(use));
                SCOPED_TRACE(visitor);
                SCOPED_TRACE(ended);
                const bool state = use == Use::kStateHit || use == Use::kDecodeStateHit;
                const bool tail = use == Use::kTailHit;
                BlockPool device(8, {1});
                BlockPool host(4, {1});
                const std::array specs{CacheGroupSpec{.attn_kind = state ? AttnKind::kState : AttnKind::kFull,
                                                      .cache_blocks_per_lcm_block = 1,
                                                      .block_granularity = state ? 0 : 4}};
                auto coordinator =
                    MakeCoordinator(specs, 4, device, false, &host, /*disk_pool=*/nullptr, nullptr, false, false,
                                    /*checkpoint_retention_requests=*/0);
                const std::vector<std::int32_t> tokens =
                    tail ? std::vector<std::int32_t>{1, 2, 3} : std::vector<std::int32_t>{1, 2, 3, 4};
                const auto hashes = tail ? std::vector<std::string>{} : ContentHashes({tokens});
                const std::optional<TailPublication> tail_publication =
                    tail ? std::optional<TailPublication>{{.tail_tokens = 3,
                                                           .hash = ContentHash{HashPrefixPage(tokens, "")}}}
                         : std::nullopt;
                const CacheKey key = Key((tail ? tail_publication->hash : ContentHash{hashes[0]}).ToString(), 0);
                const RequestProgress completed{
                    .completed_pages = CompletedPages{.prefix_hashes = hashes,
                                                      .tail = tail_publication,
                                                      .publish_state = state,
                                                      .boundary_kind = CacheBoundaryKind::kEndpoint},
                    .num_computed_tokens = static_cast<std::int32_t>(tokens.size())};
                std::vector<BlockTable> tables(1);
                const std::array demands{GroupDemand{
                    .table = &tables[0],
                    .extent = state ? GroupExtent{StateStep{StateStep::Kind::kRotate}} : GroupExtent{DenseGrowth{4}}}};
                auto first_outcome = coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{},
                                                       /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt,
                                                       std::nullopt, "first", /*cache_group_id=*/{});
                auto* first = std::get_if<AdmissionResult>(&first_outcome);
                ASSERT_NE(first, nullptr);
                coordinator.CacheCompletedBlocks(tables, completed, first->access_epoch);
                const auto published = coordinator.GroupPrefixIndex(0).Inspect(device, key);
                ASSERT_TRUE(published);
                ASSERT_TRUE(published->metadata.session);
                const SessionCacheOwner owner = published->metadata.session;
                {
                    auto block = host.AcquireBlock(0);
                    coordinator.Host().CacheHostBlock(block, key, published->metadata);
                }
                coordinator.Free(tables);
                first->session_access = {};
                if (ended) {
                    ASSERT_EQ(coordinator.DemoteSession("first", true), 2u);
                    EXPECT_EQ(coordinator.GroupPrefixIndex(0).Inspect(host, key)->metadata.eviction.last_access_epoch,
                              0u);
                }
                const PromptPrefix prompt{
                    .prefix_hashes = hashes, .tokens = tokens, .max_tokens = static_cast<std::int32_t>(tokens.size())};
                auto probe = use == Use::kPublication      ? coordinator.Prober().ProbePrefix({})
                             : use == Use::kDecodeStateHit ? coordinator.Prober().ProbeDecodePrefix(prompt, 4)
                                                           : coordinator.Prober().ProbePromptPrefix(prompt);
                if (use == Use::kDecodeStateHit) {
                    ASSERT_TRUE(probe.state_at_prompt_end);
                }
                auto reused_outcome = coordinator.Admit(std::move(probe), demands, RequestProgress{},
                                                        /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt,
                                                        std::nullopt, visitor, /*cache_group_id=*/{});
                auto* reused = std::get_if<AdmissionResult>(&reused_outcome);
                ASSERT_NE(reused, nullptr);
                if (use == Use::kPublication) {
                    coordinator.CacheCompletedBlocks(tables, completed, reused->access_epoch);
                } else if (use != Use::kDecodeStateHit) {
                    EXPECT_EQ(reused->device_prefix_tokens, tokens.size());
                }
                const auto refreshed = coordinator.GroupPrefixIndex(0).Inspect(host, key);
                ASSERT_TRUE(refreshed);
                EXPECT_FALSE(refreshed->pinned);
                EXPECT_EQ(refreshed->metadata.eviction.last_access_epoch, reused->access_epoch);
                const bool same_owner = visitor == "first" && !ended;
                EXPECT_EQ(refreshed->metadata.session, same_owner ? owner : nullptr);
                // Even an old ended generation of the same ID cannot demote a
                // Host copy after a different owner has used its Device copy.
                EXPECT_EQ(coordinator.GroupPrefixIndex(0).DemoteSession(host, owner), same_owner ? 1u : 0u);
                if (!same_owner) {
                    EXPECT_EQ(coordinator.GroupPrefixIndex(0).Inspect(host, key)->metadata.eviction.last_access_epoch,
                              reused->access_epoch);
                }
                EXPECT_TRUE(coordinator.Host().TakePendingStores().empty());
                coordinator.Free(tables);
                reused->session_access = {};
            }
        }
    }
}

TEST(CacheCoordinatorHostReplacement, CrossGroupUsesMostRecentChildAccess) {
    for (const bool refresh_old : {false, true}) {
        SCOPED_TRACE(refresh_old);
        BlockPool device_pool(3, {2, 2, 1});
        BlockPool host_pool(2, {2, 2, 1});
        const std::array specs{
            CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2},
            CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2},
            CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
        };
        CacheCoordinator coordinator = MakeCoordinator(
            specs, 2, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
            /*snapshot_pool=*/nullptr,
            /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
        const std::int32_t old_parent = HostPut(coordinator, host_pool, "old-0", 0);
        HostPut(coordinator, host_pool, "old-1", 0);
        HostHit(coordinator, host_pool, Key("old-0", 0), NextTestAccessEpoch());
        const std::int32_t new_parent = HostPut(coordinator, host_pool, "new-0", 1);
        HostPut(coordinator, host_pool, "new-1", 1);
        if (refresh_old) {
            HostHit(coordinator, host_pool, Key("old-0", 0), NextTestAccessEpoch());
        }

        CacheBlockRef replacement = coordinator.Host().AcquireHostBlock(2, /*bucket=*/0);

        ASSERT_TRUE(replacement);
        EXPECT_EQ(replacement->Location().lcm_block_id, refresh_old ? new_parent : old_parent);
        EXPECT_EQ(coordinator.Host().ContainsHostCachedBlock(Key("old-0", 0)), refresh_old);
        EXPECT_EQ(coordinator.Host().ContainsHostCachedBlock(Key("old-1", 0)), refresh_old);
        EXPECT_EQ(coordinator.Host().ContainsHostCachedBlock(Key("new-0", 1)), !refresh_old);
        EXPECT_EQ(coordinator.Host().ContainsHostCachedBlock(Key("new-1", 1)), !refresh_old);
    }
}

TEST(CacheCoordinatorHostReplacement, EqualEpochDoesNotProtectPreviouslyAcquiredEntry) {
    BlockPool device_pool(2, {2});
    BlockPool host_pool(1, {2});
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2}};
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    const std::uint64_t access_epoch = NextTestAccessEpoch();
    const CacheBlockLocation first = CacheBoundaryForGroup(coordinator, host_pool, "first", 0, access_epoch, -1);
    const CacheBlockLocation second = CacheBoundaryForGroup(coordinator, host_pool, "second", 0, access_epoch, -1);
    const bool first_is_earlier =
        std::pair{first.lcm_block_id, first.slot_index} < std::pair{second.lcm_block_id, second.slot_index};
    const CacheKey acquired = Key(first_is_earlier ? "first" : "second", 0);
    const CacheKey other = Key(first_is_earlier ? "second" : "first", 0);
    HostHit(coordinator, host_pool, acquired, access_epoch);

    CacheBlockRef replacement = coordinator.Host().AcquireHostBlock(0, /*bucket=*/0);

    ASSERT_TRUE(replacement);
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(acquired));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(other));
}

TEST(CacheCoordinatorHostReplacement, GlobalLruAllowsStateCheckpointCapacityToGrow) {
    BlockPool device_pool(4, {2, 1});
    BlockPool host_pool(4, {2, 1});
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    for (int i = 0; i < 6; ++i) {
        CacheBlockRef ref = host_pool.AcquireBlock(0);
        coordinator.Host().CacheHostBlock(ref, Key("old-" + std::to_string(i), 0), std::nullopt);
    }
    {
        CacheBlockRef ref = host_pool.AcquireBlock(1);
        coordinator.Host().CacheHostBlock(ref, Key("new-0", 1), std::nullopt);
    }

    for (int i = 1; i <= 3; ++i) {
        CacheBlockRef replacement = coordinator.Host().AcquireHostBlock(1, /*bucket=*/0);
        ASSERT_TRUE(replacement);
        coordinator.Host().CacheHostBlock(replacement, Key("new-" + std::to_string(i), 1), std::nullopt);
    }

    for (int i = 0; i < 6; ++i) {
        EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(Key("old-" + std::to_string(i), 0)));
    }
    for (int i = 0; i < 4; ++i) {
        EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key("new-" + std::to_string(i), 1)));
    }
}

TEST(CacheCoordinatorHostReplacement, GlobalLruComparesRefreshedParentsWithSameGroupChildren) {
    for (const bool refresh_other_group : {false, true}) {
        SCOPED_TRACE(refresh_other_group);
        BlockPool device_pool(2, {2, 1});
        BlockPool host_pool(2, {2, 1});
        const std::array specs{
            CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2},
            CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
        };
        CacheCoordinator coordinator = MakeCoordinator(
            specs, 2, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
            /*snapshot_pool=*/nullptr,
            /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
        const std::int32_t other_parent = HostPut(coordinator, host_pool, "other-0", 0);
        HostPut(coordinator, host_pool, "other-1", 0);
        const std::int32_t own_parent = HostPut(coordinator, host_pool, "own", 1);
        if (refresh_other_group) {
            HostHit(coordinator, host_pool, Key("other-0", 0), NextTestAccessEpoch());
        }

        CacheBlockRef replacement = coordinator.Host().AcquireHostBlock(1, /*bucket=*/0);

        ASSERT_TRUE(replacement);
        EXPECT_EQ(replacement->Location().lcm_block_id, refresh_other_group ? own_parent : other_parent);
        EXPECT_EQ(coordinator.Host().ContainsHostCachedBlock(Key("own", 1)), !refresh_other_group);
        EXPECT_EQ(coordinator.Host().ContainsHostCachedBlock(Key("other-0", 0)), refresh_other_group);
        EXPECT_EQ(coordinator.Host().ContainsHostCachedBlock(Key("other-1", 0)), refresh_other_group);
    }
}

TEST(CacheCoordinatorHostReplacement, GlobalLruProtectsAParentWithARecentSibling) {
    BlockPool device_pool(2, {2, 1});
    BlockPool host_pool(2, {2, 1});
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    HostPut(coordinator, host_pool, "cold-sibling", 0);
    const std::int32_t own_parent = HostPut(coordinator, host_pool, "own", 1);
    HostPut(coordinator, host_pool, "hot-sibling", 0);

    CacheBlockRef replacement = coordinator.Host().AcquireHostBlock(1, /*bucket=*/0);

    ASSERT_TRUE(replacement);
    EXPECT_EQ(replacement->Location().lcm_block_id, own_parent);
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(Key("own", 1)));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key("cold-sibling", 0)));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key("hot-sibling", 0)));
}

TEST(CacheCoordinatorHostReplacement, EqualEpochParentsRankByTheirMostProtectedChild) {
    for (const bool by_boundary : {false, true}) {
        for (const bool parent_has_prefix : {false, true}) {
            SCOPED_TRACE(by_boundary);
            SCOPED_TRACE(parent_has_prefix);
            BlockPool device_pool(2, {2, 1});
            BlockPool host_pool(2, {2, 1});
            const std::array specs{
                CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2},
                CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
            };
            CacheCoordinator coordinator =
                MakeCoordinator(specs, 2, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                                /*snapshot_pool=*/nullptr,
                                /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                /*checkpoint_retention_requests=*/0);
            const std::uint64_t epoch = NextTestAccessEpoch();
            const CacheBlockLocation other =
                CacheBoundaryForGroup(coordinator, host_pool, "other-0", 0, epoch, parent_has_prefix ? 0 : 2);
            CacheBoundaryForGroup(coordinator, host_pool, "other-1", 0, epoch, 3);
            const CacheBlockLocation own = CacheBoundaryForGroup(coordinator, host_pool, "own", 1, epoch, 1);
            const std::array<std::uint32_t, 1> group_ids{1};
            const std::array<std::int32_t, 1> buckets{0};
            const std::array boundaries{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 1}};

            EXPECT_EQ(coordinator.Host().NumHostBoundariesThatFit(group_ids, buckets, boundaries), 1u);
            auto batch = by_boundary ? coordinator.Host().AcquireHostBoundaries(group_ids, buckets, boundaries)
                                     : coordinator.Host().AcquireHostBlocks(group_ids, buckets);

            ASSERT_EQ(batch.stats.allocated, 1u);
            EXPECT_EQ(batch.blocks.front()->Location().lcm_block_id,
                      parent_has_prefix ? own.lcm_block_id : other.lcm_block_id);
            EXPECT_EQ(coordinator.Host().ContainsHostCachedBlock(Key("own", 1)), !parent_has_prefix);
            EXPECT_EQ(coordinator.Host().ContainsHostCachedBlock(Key("other-0", 0)), parent_has_prefix);
            EXPECT_EQ(coordinator.Host().ContainsHostCachedBlock(Key("other-1", 0)), parent_has_prefix);
        }
    }
}

TEST(CacheCoordinatorHostReplacement, HostAndDeviceEvictEqualEpochPrefixesFromTheSuffix) {
    for (const bool by_boundary : {false, true}) {
        SCOPED_TRACE(by_boundary);
        BlockPool device_pool(3, {1});
        BlockPool host_pool(3, {1});
        const std::array specs{
            CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2}};
        CacheCoordinator coordinator = MakeCoordinator(
            specs, 2, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
            /*snapshot_pool=*/nullptr,
            /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
        const std::uint64_t epoch = NextTestAccessEpoch();
        for (std::int32_t position = 0; position < 3; ++position) {
            const std::string hash = "page-" + std::to_string(position);
            CacheBoundaryForGroup(coordinator, device_pool, hash, 0, epoch, position);
            CacheBoundaryForGroup(coordinator, host_pool, hash, 0, epoch, position);
        }

        std::vector<BlockTable> tables(1);
        ASSERT_TRUE(AdmitForTest(coordinator, tables, 2));
        EXPECT_TRUE(coordinator.GroupPrefixIndex(0).Contains(device_pool, Key("page-0", 0)));
        EXPECT_FALSE(coordinator.GroupPrefixIndex(0).Contains(device_pool, Key("page-2", 0)));

        const std::array<std::uint32_t, 1> group_ids{0};
        const std::array<std::int32_t, 1> buckets{0};
        const std::array boundaries{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 1}};
        auto batch = by_boundary ? coordinator.Host().AcquireHostBoundaries(group_ids, buckets, boundaries)
                                 : coordinator.Host().AcquireHostBlocks(group_ids, buckets);
        ASSERT_EQ(batch.stats.allocated, 1u);
        EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key("page-0", 0)));
        EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(Key("page-2", 0)));
    }
}

TEST(CacheCoordinatorHostReplacement, EqualEpochUnprovenCheckpointsLeaveBeforeEstablishedCheckpointsAndPrefixes) {
    for (const bool by_boundary : {false, true}) {
        SCOPED_TRACE(by_boundary);
        BlockPool device_pool(3, {1, 1});
        BlockPool host_pool(3, {1, 1});
        const std::array specs{
            CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
            CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        };
        CacheCoordinator coordinator = MakeCoordinator(
            specs, 2, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
            /*snapshot_pool=*/nullptr,
            /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
        const std::uint64_t epoch = NextTestAccessEpoch();
        CacheBoundaryForGroup(coordinator, host_pool, "prefix", 0, epoch, 0);
        CacheBoundaryForGroup(coordinator, host_pool, "established", 1, epoch, 0, CacheBoundaryKind::kEndpoint);
        CacheBoundaryForGroup(coordinator, host_pool, "unproven", 1, epoch, 1, CacheBoundaryKind::kChunk);
        const std::array<std::uint32_t, 1> group_ids{0};
        const std::array<std::int32_t, 1> buckets{0};
        const std::array boundaries{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 1}};

        auto batch = by_boundary ? coordinator.Host().AcquireHostBoundaries(group_ids, buckets, boundaries)
                                 : coordinator.Host().AcquireHostBlocks(group_ids, buckets);

        ASSERT_EQ(batch.stats.allocated, 1u);
        EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key("prefix", 0)));
        EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key("established", 1)));
        EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(Key("unproven", 1)));
    }
}

TEST(CacheCoordinatorHostReplacement, GlobalLruSkipsPinnedParentsWithoutFallingBackToSameGroup) {
    BlockPool device_pool(3, {2, 1, 1});
    BlockPool host_pool(3, {2, 1, 1});
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    HostPut(coordinator, host_pool, "pinned", 0);
    HostPut(coordinator, host_pool, "cold-sibling", 0);
    const std::int32_t middle_parent = HostPut(coordinator, host_pool, "middle", 2);
    HostPut(coordinator, host_pool, "newest", 1);
    CacheBlockRef pin = coordinator.Store().AcquireHostCachedBlock(Key("pinned", 0));
    ASSERT_TRUE(pin);

    CacheBlockRef replacement = coordinator.Host().AcquireHostBlock(1, /*bucket=*/0);

    ASSERT_TRUE(replacement);
    EXPECT_EQ(replacement->Location().lcm_block_id, middle_parent);
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(Key("middle", 2)));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key("newest", 1)));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key("pinned", 0)));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key("cold-sibling", 0)));
}

TEST(CacheCoordinatorHostReplacement, JointBatchRestoresVictimsTheAcceptedRowsDoNotNeed) {
    BlockPool device_pool(2, {2, 1});
    BlockPool host_pool(2, {2, 1});
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    const std::int32_t older_parent = HostPut(coordinator, host_pool, "old-0", 0);
    HostPut(coordinator, host_pool, "old-1", 0);
    const std::int32_t newer_parent = HostPut(coordinator, host_pool, "newer", 1);
    const std::array<std::uint32_t, 3> groups{1, 0, 1};
    const std::array<std::int32_t, 3> buckets{0, 0, 0};

    HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostBlocks(groups, buckets);

    ASSERT_TRUE(batch.blocks[0]);
    EXPECT_EQ(batch.blocks[0]->Location().lcm_block_id, newer_parent);
    ASSERT_TRUE(batch.blocks[1]);
    EXPECT_EQ(batch.blocks[1]->Location().lcm_block_id, older_parent);
    EXPECT_EQ(host_pool.BoundGroup(older_parent), 0u);
    EXPECT_EQ(host_pool.BoundGroup(newer_parent), 1u);
    EXPECT_FALSE(batch.blocks[2]);
    EXPECT_EQ(batch.stats.allocated, 2u);
    EXPECT_EQ(batch.stats.unallocated, 1u);
    EXPECT_EQ(coordinator.Host().NumHostCachedBlocks(), 1);
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key("old-1", 0)));
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(Key("old-0", 0)));
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(Key("newer", 1)));
}

TEST(CacheCoordinatorHostReplacement, JointBatchReusesCompatibleHolesAcrossGroups) {
    BlockPool device_pool(3, {4, 4});
    BlockPool host_pool(3, {4, 4});
    const std::array specs{
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = 2, .shard_count = 2},
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = 2, .shard_count = 2},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/true,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    std::vector<CacheBlockRef> first_group = host_pool.AcquireBlocks(0, 8);
    std::vector<CacheBlockRef> second_group = host_pool.AcquireBlocks(1, 4);
    ASSERT_EQ(first_group.size(), 8u);
    ASSERT_EQ(second_group.size(), 4u);
    const CacheBlockLocation cold_child = first_group.front()->Location();
    const std::int32_t cold_parent = first_group.back()->Location().lcm_block_id;
    const std::int32_t middle_parent = second_group.front()->Location().lcm_block_id;
    for (std::size_t i = 0; i < first_group.size(); ++i) {
        const bool shares_cold_child = first_group[i]->Location().lcm_block_id == cold_child.lcm_block_id;
        const std::uint64_t epoch = shares_cold_child ? (i == 0 ? 1 : 100) : 10;
        coordinator.GroupPrefixIndex(0).Register(host_pool, first_group[i], Key("first-" + std::to_string(i), 0), epoch,
                                                 /*logical_block_index=*/-1, CacheBoundaryKind::kChunk,
                                                 /*newly_cached=*/nullptr, /*session=*/nullptr);
    }
    for (std::size_t i = 0; i < second_group.size(); ++i) {
        coordinator.GroupPrefixIndex(1).Register(host_pool, second_group[i], Key("second-" + std::to_string(i), 1),
                                                 /*access_epoch=*/20, /*logical_block_index=*/-1,
                                                 CacheBoundaryKind::kChunk, /*newly_cached=*/nullptr,
                                                 /*session=*/nullptr);
    }
    first_group.clear();
    second_group.clear();

    // Joint planning retains each parent's group and evicts only five entries.
    const std::array<std::uint32_t, 5> groups{0, 1, 1, 0, 0};
    const std::array<std::int32_t, 5> buckets{0, 1, 0, 1, 0};
    HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostBlocks(groups, buckets);

    ASSERT_TRUE(std::ranges::all_of(batch.blocks, [](const CacheBlockRef& ref) { return static_cast<bool>(ref); }));
    EXPECT_EQ(batch.blocks[0]->Location(), cold_child);
    EXPECT_EQ(batch.blocks[1]->Location().lcm_block_id, middle_parent);
    EXPECT_EQ(batch.blocks[2]->Location().lcm_block_id, middle_parent);
    EXPECT_EQ(batch.blocks[3]->Location().lcm_block_id, cold_parent);
    EXPECT_EQ(batch.blocks[4]->Location().lcm_block_id, cold_parent);
    for (std::size_t i = 0; i < groups.size(); ++i) {
        EXPECT_EQ(host_pool.BoundGroup(batch.blocks[i]->Location().lcm_block_id), groups[i]);
        EXPECT_EQ(coordinator.Allocator(static_cast<std::int32_t>(groups[i])).BucketOf(batch.blocks[i]->Location()),
                  buckets[i]);
    }
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(Key("first-0", 0)));
    for (int i = 1; i < 4; ++i) {
        EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key("first-" + std::to_string(i), 0)));
    }
    EXPECT_EQ(coordinator.Host().NumHostCachedBlocks(), 7);
    EXPECT_EQ(coordinator.Evictor().HostEvictions().lru.blocks, 5u);
    EXPECT_EQ(batch.stats.group_scans, 2u);
    EXPECT_EQ(batch.stats.parent_candidates, 3u);
}

TEST(CacheCoordinatorHostReplacement, RepeatedBatchesReadCurrentOccupancy) {
    for (const std::uint32_t first_group : {0u, 1u}) {
        SCOPED_TRACE(first_group);
        BlockPool device_pool(2, {1, 1});
        BlockPool host_pool(2, {1, 1});
        const std::array specs{
            CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
            CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
        };
        CacheCoordinator coordinator =
            MakeCoordinator(specs, 2, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                            /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/true,
                            /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
        const std::int32_t oldest_parent = HostPut(coordinator, host_pool, "oldest", 0);
        HostPut(coordinator, host_pool, "other", 1);
        {
            CacheBlockRef replacement = coordinator.Host().AcquireHostBlock(first_group, /*bucket=*/0);
            ASSERT_TRUE(replacement);
            ASSERT_EQ(replacement->Location().lcm_block_id, oldest_parent);
            coordinator.GroupPrefixIndex(static_cast<std::int32_t>(first_group))
                .Register(host_pool, replacement, Key("replacement", first_group), NextTestAccessEpoch(),
                          /*logical_block_index=*/-1, CacheBoundaryKind::kChunk,
                          /*newly_cached=*/nullptr, /*session=*/nullptr);
        }
        HostHit(coordinator, host_pool, Key("other", 1), NextTestAccessEpoch());

        CacheBlockRef replacement = coordinator.Host().AcquireHostBlock(1u - first_group, /*bucket=*/0);

        ASSERT_TRUE(replacement);
        EXPECT_EQ(replacement->Location().lcm_block_id, oldest_parent);
        EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(Key("replacement", first_group)));
        EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key("other", 1)));
    }
}

TEST(CacheCoordinatorHostReplacement, GlobalLruComparesOnlyChildrenInTheRequestedBucket) {
    BlockPool device_pool(2, {2, 2});
    BlockPool host_pool(2, {2, 2});
    const std::array specs{
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2, .shard_count = 2},
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2, .shard_count = 2},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    const auto put = [&](std::uint32_t group, std::int32_t bucket, const std::string& hash) {
        const std::array buckets{bucket};
        std::vector<CacheBlockRef> refs = host_pool.AcquireBlocksInBuckets(group, buckets);
        ASSERT_EQ(refs.size(), 1u);
        coordinator.Host().CacheHostBlock(refs.front(), Key(hash, group), std::nullopt);
    };
    put(0, 0, "own-cold");
    put(1, 0, "other-0");
    put(1, 1, "other-1");
    put(0, 1, "own-hot");

    CacheBlockRef replacement = coordinator.Host().AcquireHostBlock(0, /*bucket=*/1);

    ASSERT_TRUE(replacement);
    EXPECT_EQ(coordinator.Allocator(0).BucketOf(replacement->Location()), 1);
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key("own-cold", 0)));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key("own-hot", 0)));
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(Key("other-0", 1)));
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(Key("other-1", 1)));
}

TEST(CacheCoordinatorHostReplacement, SingleGroupBatchEvictsOnlyTheRequiredChildren) {
    BlockPool device_pool(4, {2});
    BlockPool host_pool(2, {2});
    const std::array specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull,
        .cache_blocks_per_lcm_block = 2,
        .block_granularity = 2,
    }};
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    HostPut(coordinator, host_pool, "old-0", 0);
    HostPut(coordinator, host_pool, "old-1", 0);
    HostPut(coordinator, host_pool, "old-2", 0);
    HostPut(coordinator, host_pool, "old-3", 0);
    HostHit(coordinator, host_pool, Key("old-3", 0), std::numeric_limits<std::uint64_t>::max());

    const std::array<std::uint32_t, 4> groups{0, 0, 0, 0};
    const std::array<std::int32_t, 4> buckets{0, 0, 0, 0};
    HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostBlocks(groups, buckets);

    ASSERT_EQ(batch.blocks.size(), groups.size());
    EXPECT_TRUE(std::ranges::all_of(batch.blocks, [](const CacheBlockRef& ref) { return static_cast<bool>(ref); }));
    EXPECT_EQ(batch.stats.requested, 4u);
    EXPECT_EQ(batch.stats.allocated, 4u);
    EXPECT_EQ(batch.stats.unallocated, 0u);
    EXPECT_EQ(batch.stats.group_scans, 1u);
    EXPECT_EQ(batch.stats.parent_candidates, 2u);
    EXPECT_EQ(coordinator.Evictor().HostEvictions().lru.blocks, 4u);
    EXPECT_EQ(coordinator.Evictor().HostEvictions().lru.device_resident, 0u);
}

TEST(CacheCoordinatorHostReplacement, BoundedHistoryScanPreservesGlobalLruAndRepeatedAllocation) {
    BlockPool device_pool(257, {1, 2});
    BlockPool host_pool(257, {1, 2});
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    const std::int32_t donor_parent = HostPut(coordinator, host_pool, "donor-0", 1);
    HostPut(coordinator, host_pool, "donor-1", 1);
    for (std::int32_t i = 0; i < 256; ++i) {
        HostPut(coordinator, host_pool, "old-" + std::to_string(i), 0);
    }
    const std::array<std::uint32_t, 1> groups{0};
    const std::array<std::int32_t, 1> buckets{0};
    auto first = coordinator.Host().AcquireHostBlocks(groups, buckets);
    ASSERT_TRUE(first.blocks[0]);
    EXPECT_EQ(first.blocks[0]->Location().lcm_block_id, donor_parent);
    EXPECT_EQ(first.stats.block_candidates, 2u);
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(Key("donor-0", 1)));
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(Key("donor-1", 1)));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key("old-0", 0)));

    auto second = coordinator.Host().AcquireHostBlocks(groups, buckets);
    ASSERT_TRUE(second.blocks[0]);
    EXPECT_EQ(second.stats.block_candidates, 1u);
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(Key("old-0", 0)));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key("old-1", 0)));

    auto third = coordinator.Host().AcquireHostBlocks(groups, buckets);
    ASSERT_TRUE(third.blocks[0]);
    EXPECT_EQ(third.stats.block_candidates, 1u);
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(Key("old-1", 0)));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key("old-2", 0)));
    EXPECT_EQ(coordinator.Host().NumHostCachedBlocks(), 254);
}

TEST(CacheCoordinatorHostReplacement, BoundedHistoryScanPreservesBucketsEpochTiesAndPins) {
    BlockPool device_pool(2, {4});
    BlockPool host_pool(2, {4});
    const std::array specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull,
        .cache_blocks_per_lcm_block = 4,
        .block_granularity = 2,
        .shard_count = 2,
    }};
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    const std::array<std::uint64_t, 8> epochs{40, 10, 10, 10, 5, 20, 10, 30};
    std::vector<CacheBlockLocation> locations;
    CacheBlockRef pinned;
    for (std::int32_t i = 0; i < 8; ++i) {
        auto refs = host_pool.AcquireBlocksInBuckets(0, std::array<std::int32_t, 1>{i % 2});
        ASSERT_EQ(refs.size(), 1u);
        locations.push_back(refs.front()->Location());
        coordinator.GroupPrefixIndex(0).Register(host_pool, refs.front(), Key("old-" + std::to_string(i), 0), epochs[i],
                                                 /*logical_block_index=*/-1, CacheBoundaryKind::kChunk,
                                                 /*newly_cached=*/nullptr, /*session=*/nullptr);
        if (i == 4) pinned = refs.front();
    }
    const std::array<std::uint32_t, 3> groups{0, 0, 0};
    const std::array<std::int32_t, 3> buckets{1, 0, 1};
    auto batch = coordinator.Host().AcquireHostBlocks(groups, buckets);
    const std::array<std::int32_t, 3> victim_indices{1, 2, 3};
    for (std::size_t i = 0; i < groups.size(); ++i) {
        ASSERT_TRUE(batch.blocks[i]);
        EXPECT_EQ(batch.blocks[i]->Location(), locations[victim_indices[i]]);
        EXPECT_EQ(coordinator.Allocator(0).BucketOf(batch.blocks[i]->Location()), buckets[i]);
        EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(Key("old-" + std::to_string(victim_indices[i]), 0)));
    }
    for (const std::int32_t i : {0, 4, 5, 6, 7}) {
        EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key("old-" + std::to_string(i), 0)));
    }
    EXPECT_EQ(batch.stats.block_candidates, 4u);
    EXPECT_EQ(coordinator.Host().NumHostCachedBlocks(), 5);
}

TEST(CacheCoordinatorHostReplacement, BatchPreservesEmptyRefForPinnedShortfall) {
    BlockPool device_pool(2, {1});
    BlockPool host_pool(2, {1});
    const std::array specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull,
        .cache_blocks_per_lcm_block = 1,
        .block_granularity = 2,
    }};
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    CacheBlockRef pinned = host_pool.AcquireBlock(/*group_id=*/0);
    ASSERT_TRUE(pinned);
    coordinator.Host().CacheHostBlock(pinned, Key("pinned", 0), std::nullopt);

    const std::array<std::uint32_t, 2> groups{0, 0};
    const std::array<std::int32_t, 2> buckets{0, 0};
    HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostBlocks(groups, buckets);

    ASSERT_EQ(batch.blocks.size(), groups.size());
    EXPECT_TRUE(batch.blocks[0]);
    EXPECT_FALSE(batch.blocks[1]);
    EXPECT_EQ(batch.stats.requested, 2u);
    EXPECT_EQ(batch.stats.allocated, 1u);
    EXPECT_EQ(batch.stats.unallocated, 1u);
    EXPECT_EQ(batch.stats.group_scans, 1u);
    EXPECT_EQ(batch.stats.parent_candidates, 0u);
    EXPECT_EQ(coordinator.Evictor().HostEvictions().lru.blocks, 0u);
}

TEST(CacheCoordinatorHostReplacement, PartialPlacementSumsStatsAcrossWholeAndRowScans) {
    BlockPool device_pool(2, {1});
    BlockPool host_pool(2, {1});
    const std::array specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull,
        .cache_blocks_per_lcm_block = 1,
        .block_granularity = 2,
    }};
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    HostPut(coordinator, host_pool, "evictable", 0);
    CacheBlockRef pinned = host_pool.AcquireBlock(/*group_id=*/0);
    ASSERT_TRUE(pinned);
    coordinator.Host().CacheHostBlock(pinned, Key("pinned", 0), std::nullopt);

    const std::array<std::uint32_t, 2> groups{0, 0};
    const std::array<std::int32_t, 2> buckets{0, 0};
    HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostBlocks(groups, buckets);

    ASSERT_EQ(batch.blocks.size(), groups.size());
    EXPECT_TRUE(batch.blocks[0]);
    EXPECT_FALSE(batch.blocks[1]);
    EXPECT_EQ(batch.stats.requested, 2u);
    EXPECT_EQ(batch.stats.allocated, 1u);
    EXPECT_EQ(batch.stats.unallocated, 1u);
    // FitWhole scans group 0 (seeing the 1 evictable entry and suspending the
    // pinned entry) before failing, then row_planner scans group 0 again to
    // place the 1 feasible row.
    EXPECT_EQ(batch.stats.group_scans, 2u);
    EXPECT_EQ(batch.stats.block_candidates, 2u);
    EXPECT_EQ(batch.stats.parent_candidates, 1u);
    EXPECT_EQ(coordinator.Evictor().HostEvictions().lru.blocks, 1u);
}

TEST(CacheCoordinatorHostReplacement, BatchGivesScarceFreeCapacityToFirstCandidateGroup) {
    BlockPool device_pool(2, {1, 1});
    BlockPool host_pool(1, {1, 1});
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    const std::array<std::uint32_t, 2> groups{1, 0};
    const std::array<std::int32_t, 2> buckets{0, 0};
    HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostBlocks(groups, buckets);

    ASSERT_EQ(batch.blocks.size(), groups.size());
    ASSERT_TRUE(batch.blocks[0]);
    EXPECT_EQ(host_pool.BoundGroup(batch.blocks[0]->Location().lcm_block_id), 1u);
    EXPECT_FALSE(batch.blocks[1]);
    EXPECT_EQ(batch.stats.allocated, 1u);
    EXPECT_EQ(batch.stats.unallocated, 1u);
}

TEST(CacheCoordinatorHostReplacement, BatchGivesInterleavedGroupsFreeCapacityInCandidateOrder) {
    BlockPool device_pool(3, {1, 1});
    BlockPool host_pool(2, {1, 1});
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    const std::array<std::uint32_t, 3> groups{0, 1, 0};
    const std::array<std::int32_t, 3> buckets{0, 0, 0};
    HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostBlocks(groups, buckets);

    ASSERT_EQ(batch.blocks.size(), groups.size());
    ASSERT_TRUE(batch.blocks[0]);
    EXPECT_EQ(host_pool.BoundGroup(batch.blocks[0]->Location().lcm_block_id), 0u);
    ASSERT_TRUE(batch.blocks[1]);
    EXPECT_EQ(host_pool.BoundGroup(batch.blocks[1]->Location().lcm_block_id), 1u);
    EXPECT_FALSE(batch.blocks[2]);
    EXPECT_EQ(batch.stats.allocated, 2u);
    EXPECT_EQ(batch.stats.unallocated, 1u);
}

TEST(CacheCoordinatorHostReplacement, BatchRebindsParentsOnceAcrossMixedGroups) {
    BlockPool device_pool(4, {2, 2});
    BlockPool host_pool(2, {2, 2});
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    HostPut(coordinator, host_pool, "old-0", 0);
    HostPut(coordinator, host_pool, "old-1", 0);
    HostPut(coordinator, host_pool, "old-2", 0);
    HostPut(coordinator, host_pool, "old-3", 0);
    HostPut(coordinator, device_pool, "old-1", 0);

    const std::array<std::uint32_t, 3> groups{1, 1, 0};
    const std::array<std::int32_t, 3> buckets{0, 0, 0};
    HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostBlocks(groups, buckets);

    ASSERT_EQ(batch.blocks.size(), groups.size());
    ASSERT_TRUE(batch.blocks[0]);
    ASSERT_TRUE(batch.blocks[1]);
    ASSERT_TRUE(batch.blocks[2]);
    EXPECT_EQ(batch.blocks[0]->Location().lcm_block_id, batch.blocks[1]->Location().lcm_block_id);
    EXPECT_NE(batch.blocks[0]->Location().slot_index, batch.blocks[1]->Location().slot_index);
    EXPECT_EQ(host_pool.BoundGroup(batch.blocks[0]->Location().lcm_block_id), 1u);
    EXPECT_EQ(host_pool.BoundGroup(batch.blocks[2]->Location().lcm_block_id), 0u);
    EXPECT_NE(batch.blocks[0]->Location().lcm_block_id, batch.blocks[2]->Location().lcm_block_id);
    EXPECT_EQ(batch.stats.group_scans, 1u);
    EXPECT_EQ(batch.stats.parent_candidates, 2u);
    EXPECT_EQ(batch.stats.allocated, 3u);
    EXPECT_EQ(batch.stats.unallocated, 0u);
    // Group 0 gave its older parent, old-0 and old-1, whole to group 1's
    // requests and then one entry to its own.
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(Key("old-0", 0)));
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(Key("old-1", 0)));
    EXPECT_EQ(coordinator.Evictor().HostEvictions().lru.blocks, 3u);
    EXPECT_EQ(coordinator.Evictor().HostEvictions().lru.device_resident, 1u)
        << "the Device index still holds \"old-1\"";
}

TEST(CacheCoordinatorHostReplacement, CountsTheVictimsTheDeviceStillHolds) {
    BlockPool device_pool(2, {1});
    BlockPool host_pool(2, {1});
    const std::array specs{CacheGroupSpec{
        .attn_kind = AttnKind::kFull,
        .cache_blocks_per_lcm_block = 1,
        .block_granularity = 2,
    }};
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    HostPut(coordinator, host_pool, "host-only", 0);
    HostPut(coordinator, host_pool, "resident", 0);
    HostPut(coordinator, device_pool, "resident", 0);

    const std::array<std::uint32_t, 2> groups{0, 0};
    const std::array<std::int32_t, 2> buckets{0, 0};
    HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostBlocks(groups, buckets);

    EXPECT_EQ(batch.stats.allocated, 2u);
    EXPECT_EQ(coordinator.Evictor().HostEvictions().lru.blocks, 2u);
    EXPECT_EQ(coordinator.Evictor().HostEvictions().lru.device_resident, 1u)
        << "the Device index still holds \"resident\"";
    EXPECT_TRUE(coordinator.GroupPrefixIndex(0).Contains(device_pool, Key("resident", 0)))
        << "the residency check leaves the Device entry alone";
}

TEST(CacheCoordinatorHostReplacement, FlushCountsHostEvictionsAndUndrainedStoreCandidates) {
    BlockPool device_pool(2, {1, 1});
    BlockPool host_pool(5, {1, 1});
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    HostPut(coordinator, host_pool, "a", 0);
    HostPut(coordinator, host_pool, "b", 0);
    HostPut(coordinator, host_pool, "c", 1);
    HostPut(coordinator, host_pool, "e", 0);
    HostPut(coordinator, host_pool, "e", 1);
    HostPut(coordinator, device_pool, "d", 0);
    HostPut(coordinator, device_pool, "d", 1);
    coordinator.Host().QueueCachedBlocksForStore(std::array<std::string, 1>{"d"});

    ASSERT_TRUE(coordinator.ClearDeviceCache());
    EXPECT_EQ(coordinator.Host().StoreCandidatesDroppedByFlush(), 2u)
        << "one queued candidate per group, never drained";
    EXPECT_EQ(coordinator.Evictor().HostEvictions().flush.blocks, 0u) << "the Device flush leaves Host alone";

    ASSERT_TRUE(coordinator.ClearCache());
    EXPECT_EQ(coordinator.Host().StoreCandidatesDroppedByFlush(), 2u);
    EXPECT_EQ(coordinator.Evictor().HostEvictions().flush.blocks, 5u)
        << "three Host entries in group 0, two in group 1";
    EXPECT_EQ(coordinator.Evictor().HostEvictions().flush.device_resident, 0u);
    EXPECT_EQ(coordinator.Host().NumHostCachedBlocks(), 0);
}

TEST(CacheCoordinatorHostReplacement, BatchCrossGroupRebindingDoesNotRescanPlacementPoolPerVictim) {
    BlockPool device_pool(4, {2, 2});
    BlockPool host_pool(2, {2, 2});
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    HostPut(coordinator, host_pool, "old-0", 0);
    HostPut(coordinator, host_pool, "old-1", 0);
    HostPut(coordinator, host_pool, "old-2", 0);
    HostPut(coordinator, host_pool, "old-3", 0);

    const std::array<std::uint32_t, 3> groups{1, 1, 1};
    const std::array<std::int32_t, 3> buckets{0, 0, 0};
    HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostBlocks(groups, buckets);

    EXPECT_TRUE(std::ranges::all_of(batch.blocks, [](const CacheBlockRef& ref) { return static_cast<bool>(ref); }));
    EXPECT_EQ(batch.stats.parent_candidates, 2u);
}

TEST(CacheCoordinatorHostReplacement, BatchCrossGroupRebindingChoosesLowestCacheValueParent) {
    BlockPool device_pool(3, {1, 1, 1});
    BlockPool host_pool(2, {1, 1, 1});
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    const std::int32_t older_parent = HostPut(coordinator, host_pool, "older", 0);
    const std::int32_t newer_parent = HostPut(coordinator, host_pool, "newer", 1);

    const std::array<std::uint32_t, 1> groups{2};
    const std::array<std::int32_t, 1> buckets{0};
    HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostBlocks(groups, buckets);

    ASSERT_TRUE(batch.blocks[0]);
    EXPECT_EQ(batch.blocks[0]->Location().lcm_block_id, older_parent);
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(Key("older", 0)));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key("newer", 1)));
    EXPECT_EQ(host_pool.BoundGroup(newer_parent), 1u);
}

// The K3 shape on both tiers: P = 4, one Full group (four blocks per parent)
// and three State groups (one per parent).
const std::vector<CacheGroupSpec> kK3HostSpecs{
    {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = 4},
    {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
};

TEST(CacheCoordinatorHostReplacement, AHostStateEvictionTakesTheOtherStateGroupsAtItsHash) {
    BlockPool device_pool(8, {4, 1, 1, 1});
    BlockPool host_pool(4, {4, 1, 1, 1});
    CacheCoordinator coordinator = MakeCoordinator(kK3HostSpecs, 4, device_pool, /*enable_l3_storage=*/false,
                                                   &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                                   /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                                   /*checkpoint_retention_requests=*/0);
    // A page's three checkpoints and then its KV fill the Host, so group 1's
    // checkpoint is the least recently used entry; the Device still holds
    // group 2's checkpoint.
    for (std::uint32_t group : {1u, 2u, 3u, 0u}) {
        HostPut(coordinator, host_pool, "h", group);
    }
    HostPut(coordinator, device_pool, "h", 2);

    const std::array<std::uint32_t, 1> groups{1};
    const std::array<std::int32_t, 1> buckets{0};
    HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostBlocks(groups, buckets);

    ASSERT_TRUE(batch.blocks[0]);
    for (std::uint32_t group = 1; group <= 3; ++group) {
        EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(Key("h", group))) << "group " << group;
    }
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key("h", 0))) << "a checkpoint takes no KV along";
    EXPECT_TRUE(coordinator.GroupPrefixIndex(2).Contains(device_pool, Key("h", 2))) << "the Device tier is untouched";
    EXPECT_EQ(coordinator.Host().NumFreeLcmBlocks(), 2) << "the siblings' parents are empty";
    // Every entry that left counts under the reason of the eviction that took
    // it.
    EXPECT_EQ(coordinator.Evictor().HostEvictions().lru.blocks, 3u);
    EXPECT_EQ(coordinator.Evictor().HostEvictions().lru.device_resident, 1u) << "the Device still holds group 2's";
}

// Two checkpoints fill the Host and a batch stores one block per State group:
// the older checkpoint's eviction frees room for all three, so the newer one
// stays whole.
TEST(CacheCoordinatorHostReplacement, StateCascadeDoesNotOverEvict) {
    BlockPool device_pool(8, {4, 1, 1, 1});
    BlockPool host_pool(6, {4, 1, 1, 1});
    CacheCoordinator coordinator = MakeCoordinator(kK3HostSpecs, 4, device_pool, /*enable_l3_storage=*/false,
                                                   &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                                   /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                                   /*checkpoint_retention_requests=*/0);
    for (const char* hash : {"older", "newer"}) {
        for (std::uint32_t group = 1; group <= 3; ++group) {
            HostPut(coordinator, host_pool, hash, group);
        }
    }

    const std::array<std::uint32_t, 3> groups{1, 2, 3};
    const std::array<std::int32_t, 3> buckets{0, 0, 0};
    HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostBlocks(groups, buckets);

    EXPECT_TRUE(std::ranges::all_of(batch.blocks, [](const CacheBlockRef& ref) { return static_cast<bool>(ref); }));
    EXPECT_EQ(batch.stats.allocated, 3u);
    for (std::uint32_t group = 1; group <= 3; ++group) {
        EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(Key("older", group))) << "group " << group;
        EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key("newer", group))) << "group " << group;
    }
    // Groups 2 and 3 take the room group 1's victim freed: only the older
    // checkpoint's three entries leave.
    EXPECT_EQ(coordinator.Evictor().HostEvictions().lru.blocks, 3u);
    EXPECT_EQ(coordinator.Host().NumFreeLcmBlocks(), 0);
}

// Two blocks of one State group: the first victim's cascade frees the room
// the second needs.
TEST(CacheCoordinatorHostReplacement, AStateCascadeFundsTheSameGroupsNextBlock) {
    BlockPool device_pool(8, {4, 1, 1, 1});
    BlockPool host_pool(6, {4, 1, 1, 1});
    CacheCoordinator coordinator = MakeCoordinator(kK3HostSpecs, 4, device_pool, /*enable_l3_storage=*/false,
                                                   &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                                   /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                                   /*checkpoint_retention_requests=*/0);
    for (const char* hash : {"older", "newer"}) {
        for (std::uint32_t group = 1; group <= 3; ++group) {
            HostPut(coordinator, host_pool, hash, group);
        }
    }

    const std::array<std::uint32_t, 2> groups{1, 1};
    const std::array<std::int32_t, 2> buckets{0, 0};
    HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostBlocks(groups, buckets);

    EXPECT_EQ(batch.stats.allocated, 2u);
    for (std::uint32_t group = 1; group <= 3; ++group) {
        EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(Key("older", group))) << "group " << group;
        EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key("newer", group))) << "group " << group;
    }
    EXPECT_EQ(coordinator.Evictor().HostEvictions().lru.blocks, 3u);
    EXPECT_EQ(coordinator.Host().NumFreeLcmBlocks(), 1);
}

// A whole-parent eviction for one group takes a checkpoint whose sibling
// frees a parent of its own: a later group of the batch places there instead
// of taking the next least recently used parent, group 0's.
TEST(CacheCoordinatorHostReplacement, AParentEvictionsStateCascadeFundsALaterGroup) {
    BlockPool device_pool(4, {2, 2, 1, 1});
    BlockPool host_pool(3, {2, 2, 1, 1});
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    const std::int32_t h_parent = HostPut(coordinator, host_pool, "h", 2);
    HostPut(coordinator, host_pool, "x0", 0);
    HostPut(coordinator, host_pool, "x1", 0);
    HostPut(coordinator, host_pool, "h", 3);

    // Group 0's first block takes group 2's older parent whole rather than
    // its own child; group 1 holds no entry.
    const std::array<std::uint32_t, 4> groups{0, 0, 1, 1};
    const std::array<std::int32_t, 4> buckets{0, 0, 0, 0};
    HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostBlocks(groups, buckets);

    EXPECT_TRUE(std::ranges::all_of(batch.blocks, [](const CacheBlockRef& ref) { return static_cast<bool>(ref); }));
    EXPECT_EQ(batch.stats.allocated, 4u);
    EXPECT_EQ(batch.stats.unallocated, 0u);
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key("x0", 0)));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key("x1", 0)));
    EXPECT_EQ(batch.blocks[0]->Location().lcm_block_id, h_parent) << "group 2's parent went whole to group 0";
    EXPECT_EQ(coordinator.Evictor().HostEvictions().lru.blocks, 2u) << "h in group 2 and, by the cascade, in group 3";
    EXPECT_EQ(coordinator.Host().NumHostCachedBlocks(), 2);
}

// A full K3 Host whose checkpoints are older than its KV, and a batch of one
// KV block and then one checkpoint block: the KV block's least recently used
// victim is a checkpoint's whole parent, whose cascade frees the room the
// checkpoint block takes, so no KV entry is evicted.
TEST(CacheCoordinatorHostReplacement, AKvBlocksCheckpointVictimFundsTheStateBlock) {
    BlockPool device_pool(8, {4, 1, 1, 1});
    BlockPool host_pool(4, {4, 1, 1, 1});
    CacheCoordinator coordinator = MakeCoordinator(kK3HostSpecs, 4, device_pool, /*enable_l3_storage=*/false,
                                                   &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                                   /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                                   /*checkpoint_retention_requests=*/0);
    const std::int32_t checkpoint_parent = HostPut(coordinator, host_pool, "h", 1);
    for (std::uint32_t group = 2; group <= 3; ++group) {
        HostPut(coordinator, host_pool, "h", group);
    }
    for (const char* hash : {"k0", "k1", "k2", "k3"}) {
        HostPut(coordinator, host_pool, hash, 0);
    }
    ASSERT_EQ(coordinator.Host().NumFreeLcmBlocks(), 0);

    const std::array<std::uint32_t, 2> groups{0, 1};
    const std::array<std::int32_t, 2> buckets{0, 0};
    HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostBlocks(groups, buckets);

    EXPECT_TRUE(std::ranges::all_of(batch.blocks, [](const CacheBlockRef& ref) { return static_cast<bool>(ref); }));
    EXPECT_EQ(batch.stats.allocated, 2u);
    for (const char* hash : {"k0", "k1", "k2", "k3"}) {
        EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key(hash, 0))) << hash;
    }
    EXPECT_EQ(batch.blocks[0]->Location().lcm_block_id, checkpoint_parent)
        << "group 1's checkpoint parent went whole to the KV block";
    EXPECT_EQ(coordinator.Evictor().HostEvictions().lru.blocks, 3u) << "the checkpoint and its two siblings";
    EXPECT_EQ(coordinator.Host().NumFreeLcmBlocks(), 1);
}

// Every KV entry pinned and the checkpoint block first: its own victim's
// cascade frees two parents, and the KV block, which would otherwise take a
// sibling's parent whole, places in one without a victim.
TEST(CacheCoordinatorHostReplacement, AStateCascadeFundsAKvBlockWithoutAVictim) {
    BlockPool device_pool(8, {4, 1, 1, 1});
    BlockPool host_pool(4, {4, 1, 1, 1});
    CacheCoordinator coordinator = MakeCoordinator(kK3HostSpecs, 4, device_pool, /*enable_l3_storage=*/false,
                                                   &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                                   /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                                   /*checkpoint_retention_requests=*/0);
    std::vector<CacheBlockRef> pinned;
    for (const char* hash : {"k0", "k1", "k2", "k3"}) {
        HostPut(coordinator, host_pool, hash, 0);
        pinned.push_back(coordinator.GroupPrefixIndex(0).Find(host_pool, Key(hash, 0)));
        ASSERT_TRUE(pinned.back()) << hash;
    }
    for (std::uint32_t group = 1; group <= 3; ++group) {
        HostPut(coordinator, host_pool, "h", group);
    }

    const std::array<std::uint32_t, 2> groups{1, 0};
    const std::array<std::int32_t, 2> buckets{0, 0};
    HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostBlocks(groups, buckets);

    EXPECT_TRUE(std::ranges::all_of(batch.blocks, [](const CacheBlockRef& ref) { return static_cast<bool>(ref); }));
    EXPECT_EQ(batch.stats.allocated, 2u);
    EXPECT_EQ(coordinator.Evictor().HostEvictions().lru.blocks, 3u)
        << "one checkpoint and its two siblings; the KV block none";
    EXPECT_EQ(coordinator.Host().NumFreeLcmBlocks(), 1);
}

// A checkpoint the cascade would take but something still pins stays: the
// first block takes the oldest checkpoint parent whole, whose cascade frees
// the room the second block takes instead of the older KV parent, and leaves
// the pinned sibling indexed.
TEST(CacheCoordinatorHostReplacement, AStateCascadeLeavesAPinnedSibling) {
    BlockPool device_pool(8, {4, 1, 1, 1});
    BlockPool host_pool(4, {4, 1, 1, 1});
    CacheCoordinator coordinator = MakeCoordinator(kK3HostSpecs, 4, device_pool, /*enable_l3_storage=*/false,
                                                   &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                                   /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                                                   /*checkpoint_retention_requests=*/0);
    HostPut(coordinator, host_pool, "h", 1);
    HostPut(coordinator, host_pool, "h", 2);
    HostPut(coordinator, host_pool, "k", 0);
    HostPut(coordinator, host_pool, "h", 3);
    CacheBlockRef pinned = coordinator.GroupPrefixIndex(1).Find(host_pool, Key("h", 1));
    ASSERT_TRUE(pinned);

    const std::array<std::uint32_t, 2> groups{1, 2};
    const std::array<std::int32_t, 2> buckets{0, 0};
    HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostBlocks(groups, buckets);

    EXPECT_TRUE(std::ranges::all_of(batch.blocks, [](const CacheBlockRef& ref) { return static_cast<bool>(ref); }));
    EXPECT_EQ(batch.stats.allocated, 2u);
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key("h", 1))) << "a pinned sibling stays";
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(Key("h", 2)));
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(Key("h", 3)));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key("k", 0)));
    EXPECT_EQ(coordinator.Evictor().HostEvictions().lru.blocks, 2u) << "h in group 2 and, by the cascade, in group 3";
    EXPECT_EQ(coordinator.Host().NumFreeLcmBlocks(), 0);
}

// A cascade that takes some of a candidate parent's entries leaves it a
// valid candidate: a later block evicts the rest and places there.
TEST(CacheCoordinatorHostReplacement, AParentACascadePartlyEvictedStillGoesWhole) {
    BlockPool device_pool(4, {2, 1, 2});
    BlockPool host_pool(2, {2, 1, 2});
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 2, .block_granularity = 0},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    HostPut(coordinator, host_pool, "a", 1);
    const std::int32_t shared_parent = HostPut(coordinator, host_pool, "a", 2);
    ASSERT_EQ(HostPut(coordinator, host_pool, "b", 2), shared_parent);

    // Group 1's own checkpoint ties with its parent and goes alone, taking
    // group 2's "a" from the shared parent; the Full block then takes what is
    // left of that parent.
    const std::array<std::uint32_t, 2> groups{1, 0};
    const std::array<std::int32_t, 2> buckets{0, 0};
    HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostBlocks(groups, buckets);

    EXPECT_TRUE(std::ranges::all_of(batch.blocks, [](const CacheBlockRef& ref) { return static_cast<bool>(ref); }));
    EXPECT_EQ(batch.blocks[1]->Location().lcm_block_id, shared_parent);
    EXPECT_EQ(coordinator.Host().NumHostCachedBlocks(), 0);
    EXPECT_EQ(coordinator.Evictor().HostEvictions().lru.blocks, 3u) << "a in groups 1 and 2, then b";

    // The same Host again, with group 1's block alone, shows the parent the
    // Full block took was partly evicted: group 1's checkpoint takes group 2's
    // "a" from it and leaves "b".
    batch.blocks.clear();
    HostPut(coordinator, host_pool, "a", 1);
    const std::int32_t refilled_parent = HostPut(coordinator, host_pool, "a", 2);
    ASSERT_EQ(HostPut(coordinator, host_pool, "b", 2), refilled_parent);
    const std::array<std::uint32_t, 1> checkpoint_group{1};
    const std::array<std::int32_t, 1> checkpoint_bucket{0};
    batch = coordinator.Host().AcquireHostBlocks(checkpoint_group, checkpoint_bucket);
    ASSERT_TRUE(batch.blocks[0]);
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(Key("a", 2))) << "the cascade took it";
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key("b", 2)));
}

TEST(CacheCoordinatorHostReplacement, BatchDoesNotRebindPinnedParent) {
    BlockPool device_pool(2, {2, 1});
    BlockPool host_pool(1, {2, 1});
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
    };
    CacheCoordinator coordinator =
        MakeCoordinator(specs, 2, device_pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    HostPut(coordinator, host_pool, "old-0", 0);
    HostPut(coordinator, host_pool, "old-1", 0);
    CacheBlockRef pinned = coordinator.GroupPrefixIndex(0).Find(host_pool, Key("old-0", 0));
    ASSERT_TRUE(pinned);

    const std::array<std::uint32_t, 1> groups{1};
    const std::array<std::int32_t, 1> buckets{0};
    HostCache::HostAllocationBatch batch = coordinator.Host().AcquireHostBlocks(groups, buckets);

    ASSERT_EQ(batch.blocks.size(), groups.size());
    EXPECT_FALSE(batch.blocks[0]);
    EXPECT_EQ(host_pool.BoundGroup(1), 0u);
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key("old-0", 0)));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(Key("old-1", 0)));
    EXPECT_EQ(batch.stats.parent_candidates, 1u);
    EXPECT_EQ(batch.stats.allocated, 0u);
    EXPECT_EQ(batch.stats.unallocated, 1u);
}

// Cache slots [0, blocks) in the DEVICE pool for every group, so the merged MatchPrefix's
// device boundary lands exactly there (SWA's bottom-clamped run accepts any such floor).
void SeedDeviceFloor(BlockPool& pool, CacheCoordinator& coord, std::span<const std::string> ch, std::int32_t blocks) {
    for (std::int32_t g = 0; g < coord.NumGroups(); ++g) {
        for (std::int32_t j = 0; j < blocks; ++j) {
            (void)HostPut(coord, pool, ch[static_cast<std::size_t>(j)], static_cast<std::uint32_t>(g));
        }
    }
}

// Fixture constants: full P=2 + SWA W=4 -> pages_needed = (4-1+2-1)/2 = 2.
std::vector<CacheGroupSpec> HostExtSpecs() {
    return {
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = 4,
                       .cache_blocks_per_lcm_block = 1,
                       .block_granularity = 2}};
}

TEST(CacheCoordinatorHostExtension, PreservesAllNullWindowExtensionSlots) {
    BlockPool pool(3, {1, 1});
    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 1,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 2},
    };
    BlockPool host_pool(3, {1, 1});
    CacheCoordinator coordinator = MakeCoordinator(
        specs, /*prefix_granularity=*/2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
        /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
        /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> hashes = ContentHashes({{0, 0}, {1, 1}, {2, 2}});
    for (const std::string& hash : hashes) {
        (void)HostPut(coordinator, host_pool, hash, /*gid=*/0);
    }

    std::vector<BlockTable> tables(coordinator.NumGroups());
    const std::array<std::int32_t, 2> tokens{0, 0};
    std::vector<GroupDemand> demands = FreshDemands(tables, tokens);
    const AdmissionOutcome outcome =
        coordinator.Admit(coordinator.Prober().ProbePrefix(hashes), demands, RequestProgress{}, /*copy_in_blocks=*/{},
                          /*copy_in_point=*/std::nullopt, std::nullopt,
                          /*session_id=*/{}, /*cache_group_id=*/{});
    const auto* result = std::get_if<AdmissionResult>(&outcome);
    ASSERT_NE(result, nullptr);
    EXPECT_EQ(result->host_prefix_tokens, 6);
    EXPECT_EQ(result->load_pairs.size(), 3u);
    ASSERT_EQ(tables[0].NumBlocks(), 3);
    ASSERT_EQ(tables[1].NumBlocks(), 3);
    EXPECT_TRUE(std::ranges::all_of(tables[0].Blocks(),
                                    [](const CacheBlockRef& block_ref) { return static_cast<bool>(block_ref); }));
    EXPECT_TRUE(std::ranges::none_of(tables[1].Blocks(),
                                     [](const CacheBlockRef& block_ref) { return static_cast<bool>(block_ref); }));
}

TEST(CacheCoordinatorHostExtension, BothGroupsFullyPresent) {
    BlockPool pool(16, {1, 1});
    std::vector<CacheGroupSpec> specs = HostExtSpecs();
    BlockPool host_pool(6, {1, 1});
    CacheCoordinator coord =
        MakeCoordinator(specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/true,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    std::vector<std::string> ch = ContentHashes({{0, 0}, {1, 1}, {2, 2}, {3, 3}});

    std::vector<std::int32_t> fp, sp;
    for (int j = 1; j <= 3; ++j) fp.push_back(HostPut(coord, host_pool, ch[static_cast<std::size_t>(j)], 0));
    for (int j = 2; j <= 3; ++j) sp.push_back(HostPut(coord, host_pool, ch[static_cast<std::size_t>(j)], 1));

    SeedDeviceFloor(pool, coord, ch, 1);
    CoordinatorMatch m = MatchPrefixForTest(coord, ch).host;
    EXPECT_EQ(m.num_common_tokens, 8);  // boundary 4 blocks * P=2 (floor 1 + extension 3)
    ASSERT_EQ(m.per_group.size(), 2u);
    EXPECT_EQ(BlockIds(m.per_group[0].blocks), (std::vector<std::int32_t>{fp[0], fp[1], fp[2]}));
    // SWA tail at boundary 4 needs blocks [2, 4); extension slot for block 1 is a hole.
    EXPECT_EQ(BlockIds(m.per_group[1].blocks), (std::vector<std::int32_t>{0, sp[0], sp[1]}));
    EXPECT_EQ(m.per_group[0].NumHitBlocks() + m.per_group[1].NumHitBlocks(), 5);
    EXPECT_EQ(coord.Host().NumPinnedHostCachedBlocks(), 5);
}

TEST(CacheCoordinatorHostExtension, SwaTailMissShrinksBoundary) {
    // swa misses block 3 -> boundary shrinks to 3; tail at 3 = blocks [1, 3), which hits.
    // ext = 2, swa start = max(1, 3-2) = 1 = dev -> no holes; full's block-3 page stays unpinned.
    BlockPool pool(16, {1, 1});
    std::vector<CacheGroupSpec> specs = HostExtSpecs();
    BlockPool host_pool(6, {1, 1});
    CacheCoordinator coord =
        MakeCoordinator(specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/true,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    std::vector<std::string> ch = ContentHashes({{0, 0}, {1, 1}, {2, 2}, {3, 3}});

    std::vector<std::int32_t> fp, sp;
    for (int j = 1; j <= 3; ++j) fp.push_back(HostPut(coord, host_pool, ch[static_cast<std::size_t>(j)], 0));
    for (int j = 1; j <= 2; ++j) sp.push_back(HostPut(coord, host_pool, ch[static_cast<std::size_t>(j)], 1));

    SeedDeviceFloor(pool, coord, ch, 1);
    CoordinatorMatch m = MatchPrefixForTest(coord, ch).host;
    EXPECT_EQ(m.num_common_tokens, 6);  // boundary 3 blocks * P=2 (floor 1 + extension 2)
    ASSERT_EQ(m.per_group.size(), 2u);
    EXPECT_EQ(BlockIds(m.per_group[0].blocks), (std::vector<std::int32_t>{fp[0], fp[1]}));
    EXPECT_EQ(BlockIds(m.per_group[1].blocks), (std::vector<std::int32_t>{sp[0], sp[1]}));
    EXPECT_EQ(coord.Host().NumPinnedHostCachedBlocks(), 4);
}

TEST(CacheCoordinatorHostExtension, FullGapCapsExtension) {
    // full misses block 2 -> boundary 2; swa tail at 2: start = max(1, 2-2) = 1 -> needs block 1 only.
    // ext = 1, both groups = {block-1 page}, 2 pins -- swa's deeper blocks 2..3 stay unused.
    BlockPool pool(16, {1, 1});
    std::vector<CacheGroupSpec> specs = HostExtSpecs();
    BlockPool host_pool(6, {1, 1});
    CacheCoordinator coord =
        MakeCoordinator(specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/true,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    std::vector<std::string> ch = ContentHashes({{0, 0}, {1, 1}, {2, 2}, {3, 3}});

    const std::int32_t fp1 = HostPut(coord, host_pool, ch[1], 0);
    (void)HostPut(coord, host_pool, ch[3], 0);  // gap at block 2
    std::vector<std::int32_t> sp;
    for (int j = 1; j <= 3; ++j) sp.push_back(HostPut(coord, host_pool, ch[static_cast<std::size_t>(j)], 1));

    SeedDeviceFloor(pool, coord, ch, 1);
    CoordinatorMatch m = MatchPrefixForTest(coord, ch).host;
    EXPECT_EQ(m.num_common_tokens, 4);  // boundary 2 blocks * P=2 (floor 1 + extension 1)
    ASSERT_EQ(m.per_group.size(), 2u);
    EXPECT_EQ(BlockIds(m.per_group[0].blocks), (std::vector<std::int32_t>{fp1}));
    EXPECT_EQ(BlockIds(m.per_group[1].blocks), (std::vector<std::int32_t>{sp[0]}));
}

TEST(CacheCoordinatorHostExtension, EmptyStoreZeroExtension) {
    BlockPool pool(16, {1, 1});
    std::vector<CacheGroupSpec> specs = HostExtSpecs();
    BlockPool host_pool(5, {1, 1});
    CacheCoordinator coord =
        MakeCoordinator(specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/true,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    std::vector<std::string> ch = ContentHashes({{0, 0}, {1, 1}, {2, 2}, {3, 3}});

    SeedDeviceFloor(pool, coord, ch, 1);
    CoordinatorMatch m = MatchPrefixForTest(coord, ch).host;
    EXPECT_EQ(m.num_common_tokens, 2) << "no extension: boundary stays at the device floor";
    ASSERT_EQ(m.per_group.size(), 2u);
    EXPECT_TRUE(m.per_group[0].blocks.empty());
    EXPECT_TRUE(m.per_group[1].blocks.empty());
}

TEST(CacheCoordinatorHostExtension, DeviceBoundaryRespected) {
    // Host holds only blocks 0..1 (below dev=2): zero extension, and those entries stay unpinned.
    BlockPool pool(16, {1, 1});
    std::vector<CacheGroupSpec> specs = HostExtSpecs();
    BlockPool host_pool(5, {1, 1});
    CacheCoordinator coord =
        MakeCoordinator(specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/true,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    std::vector<std::string> ch = ContentHashes({{0, 0}, {1, 1}, {2, 2}, {3, 3}});

    for (int j = 0; j <= 1; ++j) {
        (void)HostPut(coord, host_pool, ch[static_cast<std::size_t>(j)], 0);
        (void)HostPut(coord, host_pool, ch[static_cast<std::size_t>(j)], 1);
    }

    SeedDeviceFloor(pool, coord, ch, 2);
    CoordinatorMatch m = MatchPrefixForTest(coord, ch).host;
    EXPECT_EQ(m.num_common_tokens, 4) << "below-floor host pages extend nothing";
    // The below-dev entries were never probed: all four stay evictable.
    EXPECT_EQ(coord.Host().NumPinnedHostCachedBlocks(), 0);
    EXPECT_TRUE(host_pool.AcquireBlock(/*group_id=*/0));
}

TEST(CacheCoordinatorHostExtension, MatchPinsPagesUntilResultDies) {
    BlockPool pool(16, {1, 1});
    std::vector<CacheGroupSpec> specs = HostExtSpecs();
    BlockPool host_pool(6, {1, 1});
    CacheCoordinator coord =
        MakeCoordinator(specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/true,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    std::vector<std::string> ch = ContentHashes({{0, 0}, {1, 1}, {2, 2}, {3, 3}});

    for (int j = 1; j <= 3; ++j) (void)HostPut(coord, host_pool, ch[static_cast<std::size_t>(j)], 0);
    for (int j = 2; j <= 3; ++j) (void)HostPut(coord, host_pool, ch[static_cast<std::size_t>(j)], 1);

    SeedDeviceFloor(pool, coord, ch, 1);
    CoordinatorMatch m = MatchPrefixForTest(coord, ch).host;
    EXPECT_EQ(m.num_common_tokens, 8);
    EXPECT_EQ(coord.Host().NumPinnedHostCachedBlocks(), 5);
    EXPECT_EQ(host_pool.NumEmptyLcmBlocks(), 1);
    CacheBlockRef last_free = host_pool.AcquireBlock(/*group_id=*/0);
    ASSERT_TRUE(last_free);
    EXPECT_FALSE(host_pool.AcquireBlock(/*group_id=*/0)) << "pinned cache entries must not be selected as victims";
    last_free.reset();
    m = {};
    EXPECT_EQ(coord.Host().NumPinnedHostCachedBlocks(), 0);
    EXPECT_EQ(host_pool.NumEmptyLcmBlocks(), 1);
}

TEST(CacheCoordinatorHostExtension, DeepCascadeConverges) {
    // Host twin of the deep cascade (dev = 0 so the block math mirrors the device test):
    // convergence must land on extension 2 and take no refs along the way.
    BlockPool pool(64, {1, 1, 1});
    std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 10,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 4},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 10,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 4},
    };
    BlockPool host_pool(32, {1, 1, 1});
    CacheCoordinator coord =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/true,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    std::vector<std::string> ch = ContentHashes({{0, 0, 0, 0},
                                                 {1, 1, 1, 1},
                                                 {2, 2, 2, 2},
                                                 {3, 3, 3, 3},
                                                 {4, 4, 4, 4},
                                                 {5, 5, 5, 5},
                                                 {6, 6, 6, 6},
                                                 {7, 7, 7, 7}});

    for (int j = 0; j <= 7; ++j) (void)HostPut(coord, host_pool, ch[static_cast<std::size_t>(j)], 0);
    for (int j : {0, 1, 2, 4, 5, 6}) (void)HostPut(coord, host_pool, ch[static_cast<std::size_t>(j)], 1);
    for (int j : {0, 1, 3, 4, 5}) (void)HostPut(coord, host_pool, ch[static_cast<std::size_t>(j)], 2);

    CoordinatorMatch m = MatchPrefixForTest(coord, ch).host;
    EXPECT_EQ(m.num_common_tokens, 8);  // boundary 2 blocks * P=4 (floor 0)
    ASSERT_EQ(m.per_group.size(), 3u);
    for (std::size_t i = 0; i < 3; ++i) {
        ASSERT_EQ(m.per_group[i].blocks.size(), 2u) << "group " << i;
        EXPECT_TRUE(m.per_group[i].blocks[0]) << "group " << i;
        EXPECT_TRUE(m.per_group[i].blocks[1]) << "group " << i;
    }
    // Abandoned intermediate matches release; only the final 2 pages/group stay pinned.
    EXPECT_EQ(coord.Host().NumPinnedHostCachedBlocks(), 6);
}

TEST(CacheCoordinatorHostExtension, MultiWindowGroupsExtendTogether) {
    // Host-tier twin of the multi-window device case (P=2, full + W=6 + W=2, dev=1): every
    // group supports host boundary 5, holes pad below each window's tail run.
    BlockPool pool(16, {1, 1, 1});
    std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 6,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 2},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 2,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 2},
    };
    BlockPool host_pool(16, {1, 1, 1});
    CacheCoordinator coord =
        MakeCoordinator(specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/true,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    std::vector<std::string> ch = ContentHashes({{0, 0}, {1, 1}, {2, 2}, {3, 3}, {4, 4}, {5, 5}});

    std::vector<std::int32_t> fp, ap;
    for (int j = 1; j <= 4; ++j) fp.push_back(HostPut(coord, host_pool, ch[static_cast<std::size_t>(j)], 0));
    for (int j = 2; j <= 4; ++j) ap.push_back(HostPut(coord, host_pool, ch[static_cast<std::size_t>(j)], 1));
    const std::int32_t bp4 = HostPut(coord, host_pool, ch[4], 2);

    SeedDeviceFloor(pool, coord, ch, 1);
    CoordinatorMatch m = MatchPrefixForTest(coord, ch).host;
    EXPECT_EQ(m.num_common_tokens, 10);  // boundary 5 blocks * P=2 (floor 1 + extension 4)
    ASSERT_EQ(m.per_group.size(), 3u);
    EXPECT_EQ(BlockIds(m.per_group[0].blocks), (std::vector<std::int32_t>{fp[0], fp[1], fp[2], fp[3]}));
    const std::int32_t hole = 0;
    EXPECT_EQ(BlockIds(m.per_group[1].blocks), (std::vector<std::int32_t>{hole, ap[0], ap[1], ap[2]}));
    EXPECT_EQ(BlockIds(m.per_group[2].blocks), (std::vector<std::int32_t>{hole, hole, hole, bp4}));
    EXPECT_EQ(m.per_group[0].NumHitBlocks() + m.per_group[1].NumHitBlocks() + m.per_group[2].NumHitBlocks(),
              8);  // 4 full + 3 W=6 + 1 W=2
}

TEST(CacheCoordinatorHostExtension, MultiWindowCascadeConvergesToZeroExtension) {
    // W=2's only host page (block 3) caps the boundary at 4, where W=6 cannot cover {1,2,3};
    // its re-match collapses to the device boundary and the extension converges to zero with
    // nothing left pinned.
    BlockPool pool(16, {1, 1, 1});
    std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 6,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 2},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 2,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 2},
    };
    BlockPool host_pool(16, {1, 1, 1});
    CacheCoordinator coord =
        MakeCoordinator(specs, 2, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/true,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    std::vector<std::string> ch = ContentHashes({{0, 0}, {1, 1}, {2, 2}, {3, 3}, {4, 4}, {5, 5}});

    for (int j = 1; j <= 4; ++j) (void)HostPut(coord, host_pool, ch[static_cast<std::size_t>(j)], 0);
    for (int j = 2; j <= 4; ++j) (void)HostPut(coord, host_pool, ch[static_cast<std::size_t>(j)], 1);
    (void)HostPut(coord, host_pool, ch[3], 2);

    SeedDeviceFloor(pool, coord, ch, 1);
    CoordinatorMatch m = MatchPrefixForTest(coord, ch).host;
    EXPECT_EQ(m.num_common_tokens, 2) << "extension converges to zero: boundary = device floor";
    for (const PrefixMatch& g : m.per_group) {
        EXPECT_TRUE(g.blocks.empty());
    }
    EXPECT_EQ(coord.Host().NumPinnedHostCachedBlocks(), 0);
}

// ---------------------------------------------------------------------------
// The Host-suffix rule (a hit is a Device KV prefix plus a Host suffix) on the
// K3 shape: P = 4, one Full group (one block per page, four per parent) and
// three State groups (one per parent). A hit takes the Device's KV prefix, then
// a Host suffix, and each State group's checkpoint from whichever tier holds
// it, the Device first. Layouts are registered straight into each tier's index;
// the prompt is 40 tokens, of which nine pages are hashed and 37 may be
// matched. The parameter turns L3 on, which must not change any local match.
// ---------------------------------------------------------------------------

// A cached Device state can outlive its Device window while pinned by a
// request. The Host window remains useful to a later joint prefix match.
class DeviceStateHostWindowPressureTest : public HostSlidingSuffixTest {
protected:
    void SetUp() override {
        const auto publish = [&](const std::vector<std::int32_t>& tokens) {
            std::vector<std::vector<std::int32_t>> pages;
            for (int page = 0; page < 4; ++page)
                pages.emplace_back(tokens.begin() + page * kP, tokens.begin() + (page + 1) * kP);
            const auto hashes = ContentHashes(pages);
            std::vector<BlockTable> tables(3);
            EXPECT_TRUE(AdmitForTest(coordinator_, tables, 16));
            CacheCompletedBlocksForTest(coordinator_, tables, hashes,
                                        CacheCoordinatorTestAccess::NextAccessEpoch(coordinator_), 0, 16,
                                        CacheBoundaryKind::kEndpoint, false, true);
            coordinator_.Free(tables);
            return hashes;
        };
        const auto copy = [&](const CacheKey& key) {
            auto block = host_.AcquireBlock(key.group_id);
            coordinator_.Host().CacheHostBlock(block, key, std::nullopt);
        };
        const auto evict = [&](const CacheKey& key) {
            const auto location = CacheCoordinatorTestAccess::DeviceLocationOf(coordinator_, key.group_id, key);
            ASSERT_TRUE(location);
            ASSERT_TRUE(CacheCoordinatorTestAccess::EvictCachedBlock(coordinator_, key.group_id, *location));
        };
        const auto older = publish(MakeTokens(16, 100));
        older_checkpoint_ = older.back();
        copy(Key(older_checkpoint_, 1));
        evict(Key(older_checkpoint_, 1));
        hashes_ = publish(tokens_);
        for (const auto& hash : hashes_) copy(Key(hash, 0));
        copy(Key(hashes_.back(), 2));
        device_checkpoint_pin_ = coordinator_.GroupPrefixIndex(1).Find(device_, Key(hashes_.back(), 1));
        ASSERT_TRUE(device_checkpoint_pin_);
        evict(Key(hashes_.back(), 2));
    }
    std::string older_checkpoint_;
    CacheBlockRef device_checkpoint_pin_{};
};
TEST_F(DeviceStateHostWindowPressureTest, PreparedKeysObserveHostWindowEvictionAndRepublication) {
    auto prompt = Prompt();
    prompt.prepared_keys = coordinator_.Prober().PreparePrefixKeys(prompt.prefix_hashes);
    const auto hit = [&] {
        const auto probe = coordinator_.Prober().ProbePromptPrefix(prompt);
        return std::max(probe.device.num_common_tokens, probe.host.num_common_tokens);
    };
    ASSERT_EQ(hit(), 16);
    const CacheKey window = Key(hashes_.back(), 2);
    ASSERT_TRUE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coordinator_, window));
    EXPECT_EQ(hit(), 0);
    auto block = host_.AcquireBlock(window.group_id);
    ASSERT_TRUE(block);
    coordinator_.Host().CacheHostBlock(block, window, std::nullopt);
    EXPECT_EQ(hit(), 16);
    prompt.max_tokens = 12;
    EXPECT_EQ(hit(), 0) << "prepared keys do not override a tighter probe bound";
}

TEST_F(DeviceStateHostWindowPressureTest, PreparedKeysObserveDeviceKvEvictionAndRepublication) {
    auto prompt = Prompt();
    prompt.prepared_keys = coordinator_.Prober().PreparePrefixKeys(prompt.prefix_hashes);
    const auto hit = [&] {
        const auto probe = coordinator_.Prober().ProbePromptPrefix(prompt);
        return std::max(probe.device.num_common_tokens, probe.host.num_common_tokens);
    };
    ASSERT_EQ(hit(), 16);
    const CacheKey page = Key(hashes_[1], 0);
    ASSERT_TRUE(CacheCoordinatorTestAccess::EvictHostCachedBlock(coordinator_, page));
    ASSERT_EQ(hit(), 16) << "the Device copy still supplies this page";
    const auto location = CacheCoordinatorTestAccess::DeviceLocationOf(coordinator_, page.group_id, page);
    ASSERT_TRUE(location);
    ASSERT_TRUE(CacheCoordinatorTestAccess::EvictCachedBlock(coordinator_, page.group_id, *location));
    EXPECT_EQ(hit(), 0) << "each probe reads Device coverage again";
    auto block = host_.AcquireBlock(page.group_id);
    ASSERT_TRUE(block);
    coordinator_.Host().CacheHostBlock(block, page, std::nullopt);
    EXPECT_EQ(hit(), 16) << "the Host suffix fills the Device hole";
    prompt.max_tokens = 12;
    EXPECT_EQ(hit(), 0);
}

TEST_F(DeviceStateHostWindowPressureTest, HostWindowNeededByDeviceStateIsNotDead) {
    auto before = coordinator_.Prober().ProbePromptPrefix(Prompt());
    const auto before_hit = std::max(before.device.num_common_tokens, before.host.num_common_tokens);
    ASSERT_EQ(before_hit, 16);
    ASSERT_TRUE(coordinator_.GroupPrefixIndex(1).Contains(device_, Key(hashes_.back(), 1)));
    ASSERT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_.back(), 1)));
    HoldHostCapacity();
    const std::array<std::uint32_t, 1> groups{1};
    const std::array<std::int32_t, 1> buckets{0};
    const std::array segments{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 1}};
    const auto allocated = coordinator_.Host().AcquireHostSegments(groups, buckets, segments);
    ASSERT_EQ(allocated.stats.allocated, 1u);
    auto after = coordinator_.Prober().ProbePromptPrefix(Prompt());
    const auto hit = std::max(after.device.num_common_tokens, after.host.num_common_tokens);
    EXPECT_EQ(hit, 16);
    EXPECT_TRUE(coordinator_.GroupPrefixIndex(1).Contains(device_, Key(hashes_.back(), 1)));
    EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_.back(), 2)));
    EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(older_checkpoint_, 1)));
}

// Host State eviction must not take history used by a Device checkpoint,
// whether that checkpoint is below it, above it, or on another branch.
class HostCheckpointDependenciesTest : public HostSlidingSuffixTest {
protected:
    void SetUp() override {}

    std::vector<std::string> Publish(const std::vector<std::int32_t>& tokens) {
        std::vector<std::vector<std::int32_t>> pages;
        const auto length = static_cast<std::int32_t>(tokens.size());
        for (std::int32_t first = 0; first < length; first += kP) {
            pages.emplace_back(tokens.begin() + first, tokens.begin() + first + kP);
        }
        const auto hashes = ContentHashes(pages);
        std::vector<BlockTable> tables(3);
        EXPECT_TRUE(AdmitForTest(coordinator_, tables, length));
        CacheCompletedBlocksForTest(coordinator_, tables, hashes,
                                    CacheCoordinatorTestAccess::NextAccessEpoch(coordinator_), 0, length,
                                    CacheBoundaryKind::kEndpoint, false, true);
        coordinator_.Free(tables);
        return hashes;
    }

    void CopyToHost(const CacheKey& key) {
        if (!coordinator_.Host().ContainsHostCachedBlock(key)) {
            CacheBlockRef block = host_.AcquireBlock(key.group_id);
            coordinator_.Host().CacheHostBlock(block, key, std::nullopt);
        }
    }

    void EvictDevice(const CacheKey& key) {
        const auto location = CacheCoordinatorTestAccess::DeviceLocationOf(coordinator_, key.group_id, key);
        ASSERT_TRUE(location);
        ASSERT_TRUE(CacheCoordinatorTestAccess::EvictCachedBlock(coordinator_, key.group_id, *location));
    }

    void SeedHostState(const std::vector<std::int32_t>& tokens) {
        old_checkpoint_ = Publish(tokens).back();
        CopyToHost(Key(old_checkpoint_, 1));
        EvictDevice(Key(old_checkpoint_, 1));
    }

    void SeedDeviceStateWithHostWindow(const std::vector<std::int32_t>& tokens) {
        hashes_ = Publish(tokens);
        for (const auto& hash : hashes_) CopyToHost(Key(hash, 0));
        CopyToHost(Key(hashes_.back(), 2));
        // A request can retain State while its window is demoted. Release
        // the pin before Host pressure: an idle Device checkpoint matters too.
        const CacheBlockRef state = coordinator_.GroupPrefixIndex(1).Find(device_, Key(hashes_.back(), 1));
        ASSERT_TRUE(state);
        EvictDevice(Key(hashes_.back(), 2));
    }

    HostCache::HostAllocationBatch AllocateState(std::size_t count) {
        const std::vector<std::uint32_t> groups(count, 1);
        const std::vector<std::int32_t> buckets(count, 0);
        const std::array segments{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = count}};
        return coordinator_.Host().AcquireHostSegments(groups, buckets, segments);
    }

    void ExpectOldStateLeavesWithoutLosingDeviceHit(const std::vector<std::int32_t>& tokens) {
        const auto length = static_cast<std::int32_t>(tokens.size());
        const PromptPrefix prompt{.prefix_hashes = hashes_, .tokens = tokens, .max_tokens = length};
        const auto before = coordinator_.Prober().ProbePromptPrefix(prompt);
        ASSERT_EQ(std::max(before.device.num_common_tokens, before.host.num_common_tokens), length);
        HoldHostCapacity();
        const auto allocated = AllocateState(1);
        ASSERT_EQ(allocated.stats.allocated, 1u);
        EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(old_checkpoint_, 1)));
        EXPECT_TRUE(coordinator_.GroupPrefixIndex(1).Contains(device_, Key(hashes_.back(), 1)));
        EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_.back(), 2)));
        auto after = coordinator_.Prober().ProbePromptPrefix(prompt);
        ASSERT_EQ(std::max(after.device.num_common_tokens, after.host.num_common_tokens), length);
        std::vector<BlockTable> tables(3);
        const auto admission =
            AdmitForTest(coordinator_, tables, std::move(after), GroupDemand{.extent = DenseGrowth{kP}});
        ASSERT_TRUE(admission);
        EXPECT_TRUE(std::ranges::any_of(admission->load_pairs, [](const auto& pair) { return pair.group_id == 2; }));
        EXPECT_FALSE(std::ranges::any_of(admission->load_pairs, [](const auto& pair) { return pair.group_id == 1; }));
        coordinator_.Free(tables);
    }

    std::string old_checkpoint_;
};

TEST_F(HostCheckpointDependenciesTest, ADeeperDeviceCheckpointKeepsItsHostWindow) {
    SeedHostState(MakeTokens(12));
    SeedDeviceStateWithHostWindow(tokens_);
    ExpectOldStateLeavesWithoutLosingDeviceHit(tokens_);
}

TEST_F(HostCheckpointDependenciesTest, TheClimbStopsBeforeADeviceCheckpointOnAnotherBranch) {
    auto older = tokens_;
    older.back() += 100;
    SeedHostState(older);
    SeedDeviceStateWithHostWindow(tokens_);
    ExpectOldStateLeavesWithoutLosingDeviceHit(tokens_);
}

TEST_F(HostCheckpointDependenciesTest, TheClimbStopsBelowAnAncestorDeviceCheckpoint) {
    SeedHostState(tokens_);
    const auto shorter = MakeTokens(12);
    SeedDeviceStateWithHostWindow(shorter);
    ExpectOldStateLeavesWithoutLosingDeviceHit(shorter);
}

TEST_F(HostCheckpointDependenciesTest, ADeviceCopyAtTheSameBoundaryKeepsItsHostWindow) {
    SeedHostState(tokens_);
    SeedDeviceStateWithHostWindow(tokens_);
    ExpectOldStateLeavesWithoutLosingDeviceHit(tokens_);
}

TEST_F(HostCheckpointDependenciesTest, RemovingTheDeviceCheckpointMakesItsUnusedWindowReclaimable) {
    SeedHostState(MakeTokens(12));
    SeedDeviceStateWithHostWindow(tokens_);
    EvictDevice(Key(hashes_.back(), 1));
    HoldHostCapacity();
    const auto allocated = AllocateState(1);
    ASSERT_EQ(allocated.stats.allocated, 1u);
    EXPECT_TRUE(coordinator_.Host().ContainsHostCachedBlock(Key(old_checkpoint_, 1)));
    EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(hashes_.back(), 2)));
}

TEST_F(HostCheckpointDependenciesTest, HistoryRemainsAnEvictionCandidateWhenStateAloneCannotFundTheAllocation) {
    SeedHostState(tokens_);
    SeedDeviceStateWithHostWindow(tokens_);
    HoldHostCapacity();
    const auto allocated = AllocateState(2);
    EXPECT_EQ(allocated.stats.allocated, 2u);
    EXPECT_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(old_checkpoint_, 1)));
}

TEST(JointStateHostPressureTest, StateAcrossTiersIsNotDeadHostState) {
    BlockPool device(32, {4, 1, 1, 1});
    BlockPool host(32, {4, 1, 1, 1});
    auto coordinator = MakeCoordinator(
        std::vector<CacheGroupSpec>{
            {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = 4},
            {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
            {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
            {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0}},
        4, device, /*enable_l3_storage=*/false, &host, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true, /*checkpoint_retention_requests=*/0);
    const auto key = [](const std::string& hash, std::uint32_t group) {
        return CacheKey{.group_id = group, .content_hash = ContentHash{hash}};
    };
    const auto publish = [&](std::int32_t start) {
        const auto tokens = MakeTokens(16, start);
        std::vector<std::span<const std::int32_t>> pages;
        for (int i = 0; i < 4; ++i) pages.emplace_back(tokens.data() + i * 4, 4);
        const auto hashes = ComputePrefixHashes(pages, "");
        std::vector<BlockTable> tables(4);
        EXPECT_TRUE(AdmitForTest(coordinator, tables, 16));
        CacheCompletedBlocksForTest(coordinator, tables, hashes,
                                    CacheCoordinatorTestAccess::NextAccessEpoch(coordinator), 0, 16,
                                    CacheBoundaryKind::kEndpoint, false, true);
        coordinator.Free(tables);
        return hashes;
    };
    const auto copy = [&](const CacheKey& cache_key) {
        auto block = host.AcquireBlock(cache_key.group_id);
        coordinator.Host().CacheHostBlock(block, cache_key, std::nullopt);
    };
    const auto evict = [&](const CacheKey& cache_key) {
        const auto location = CacheCoordinatorTestAccess::DeviceLocationOf(coordinator, cache_key.group_id, cache_key);
        ASSERT_TRUE(location);
        ASSERT_TRUE(CacheCoordinatorTestAccess::EvictCachedBlock(coordinator, cache_key.group_id, *location));
    };
    const auto older = publish(100);
    for (const auto group : {1u, 2u, 3u}) copy(key(older.back(), group));
    evict(key(older.back(), 1));
    const auto hashes = publish(1);
    copy(key(hashes.back(), 2));
    copy(key(hashes.back(), 3));
    // A request pins one State group while its other groups are demoted to
    // the Host. The same logical checkpoint remains complete across both tiers.
    auto pin = coordinator.GroupPrefixIndex(1).Find(device, key(hashes.back(), 1));
    ASSERT_TRUE(pin);
    evict(key(hashes.back(), 2));
    const auto tokens = MakeTokens(17);
    const PromptPrefix prompt{.prefix_hashes = hashes, .tokens = tokens, .max_tokens = 16};
    const auto before = coordinator.Prober().ProbePromptPrefix(prompt);
    ASSERT_EQ(std::max(before.device.num_common_tokens, before.host.num_common_tokens), 16);
    auto held = host.AcquireBlocks(0, host.NumFreeSlots(0));
    for (auto& block : host.AcquireBlocks(1, host.NumEmptyLcmBlocks())) held.push_back(std::move(block));
    const std::array<std::uint32_t, 1> groups{1};
    const std::array<std::int32_t, 1> buckets{0};
    const std::array segments{HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 1}};
    const auto allocated = coordinator.Host().AcquireHostSegments(groups, buckets, segments);
    ASSERT_EQ(allocated.stats.allocated, 1u);
    const auto after = coordinator.Prober().ProbePromptPrefix(prompt);
    const auto hit = std::max(after.device.num_common_tokens, after.host.num_common_tokens);
    EXPECT_EQ(hit, 16);
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(key(hashes.back(), 2)));
    EXPECT_TRUE(coordinator.Host().ContainsHostCachedBlock(key(hashes.back(), 3)));
    EXPECT_FALSE(coordinator.Host().ContainsHostCachedBlock(key(older.back(), 1)));
}

TEST_F(HostSlidingSuffixTest, FullDeviceKvResumesWithAHostWindowAndCheckpoint) {
    auto probe = coordinator_.Prober().ProbePromptPrefix(Prompt());
    EXPECT_EQ(probe.device_only_hit_tokens, 0);
    EXPECT_EQ(probe.device.full_page_tokens, 12);
    EXPECT_EQ(probe.host.num_common_tokens, 16);
    std::vector<BlockTable> tables(3);
    const auto result = AdmitForTest(coordinator_, tables, std::move(probe), GroupDemand{.extent = DenseGrowth{4}});
    ASSERT_TRUE(result);
    EXPECT_EQ(result->device_prefix_tokens, 12);
    EXPECT_EQ(result->host_prefix_tokens, 16);
    ASSERT_EQ(result->load_pairs.size(), 3u) << "one Full page, one checkpoint, one window block";
    std::array<std::int32_t, 3> loads{};
    for (const auto& pair : result->load_pairs) {
        ++loads[pair.group_id];
    }
    EXPECT_EQ(loads, (std::array<std::int32_t, 3>{1, 1, 1}));
    coordinator_.Free(tables);
}

class HostSuffixHitTest : public ::testing::TestWithParam<bool> {
protected:
    static constexpr std::int32_t kP = 4;
    static constexpr std::int32_t kMaxTokens = 37;

    HostSuffixHitTest()
        : coordinator_{MakeCoordinator(
              std::vector<CacheGroupSpec>{
                  {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = kP},
                  {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
                  {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
                  {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0}},
              kP, device_, /*enable_l3_storage=*/GetParam(), &host_, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
              /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
              /*checkpoint_retention_requests=*/0)} {
        std::vector<std::span<const std::int32_t>> pages;
        for (std::size_t start = 0; start + kP <= 36; start += kP) {
            pages.emplace_back(tokens_.data() + start, kP);
        }
        hashes_ = ComputePrefixHashes(pages, "");
    }

    PromptPrefix Prompt() const { return {.prefix_hashes = hashes_, .tokens = tokens_, .max_tokens = kMaxTokens}; }
    // The prompt's hash at an unaligned boundary.
    ContentHash TailHash(std::int32_t tokens) const {
        const std::int32_t page_tokens = tokens - tokens % kP;
        return ContentHash{
            HashPrefixPage(std::span<const std::int32_t>(tokens_).subspan(static_cast<std::size_t>(page_tokens),
                                                                          static_cast<std::size_t>(tokens % kP)),
                           hashes_[static_cast<std::size_t>(page_tokens / kP) - 1])};
    }
    CacheBlockLocation Put(BlockPool& pool, const std::string& hash, std::uint32_t group) {
        return CacheBoundaryForGroup(coordinator_, pool, hash, group,
                                     CacheCoordinatorTestAccess::NextAccessEpoch(coordinator_),
                                     /*logical_block_index=*/-1);
    }

    BlockPool device_{64, {4, 1, 1, 1}};
    BlockPool host_{64, {4, 1, 1, 1}};
    CacheCoordinator coordinator_;
    const std::vector<std::int32_t> tokens_ = MakeTokens(40);
    std::vector<std::string> hashes_;
};

INSTANTIATE_TEST_SUITE_P(L3OffAndOn, HostSuffixHitTest, ::testing::Bool());

// A checkpoint on the Device's last full page, aligned: the Device keeps the KV
// of pages h0-h3, the Host the three checkpoints at 16. The hit is 16 with no
// KV loaded; a Host copy of the same pages changes nothing.
TEST_P(HostSuffixHitTest, ADeviceKvPrefixResumesAtAHostCheckpointOnItsLastPage) {
    std::vector<CacheBlockLocation> device_pages;
    for (std::size_t page = 0; page < 4; ++page) {
        device_pages.push_back(Put(device_, hashes_[page], 0));
    }
    for (std::uint32_t group = 1; group <= 3; ++group) {
        Put(host_, hashes_[3], group);
    }
    for (const bool host_duplicates : {false, true}) {
        if (host_duplicates) {
            for (std::size_t page = 0; page < 4; ++page) {
                Put(host_, hashes_[page], 0);
            }
        }
        PrefixProbe probe = coordinator_.Prober().ProbePromptPrefix(Prompt());
        EXPECT_EQ(probe.device_only_hit_tokens, 0) << "no checkpoint on the Device";
        EXPECT_EQ(probe.device.num_common_tokens, 16);
        EXPECT_EQ(probe.device.full_page_tokens, 16);
        EXPECT_EQ(probe.host.num_common_tokens, 16);
        EXPECT_EQ(probe.host.full_page_tokens, 16);
        std::vector<BlockTable> tables(4);
        const auto result = AdmitForTest(coordinator_, tables, std::move(probe), GroupDemand{.extent = DenseGrowth{4}});
        ASSERT_TRUE(result);
        EXPECT_EQ(result->device_prefix_tokens, 16);
        EXPECT_EQ(result->host_prefix_tokens, 16);
        EXPECT_EQ(result->junction_tokens, 0);
        ASSERT_EQ(result->load_pairs.size(), 3u) << "host_duplicates=" << host_duplicates;
        for (std::size_t i = 0; i < 3; ++i) {
            EXPECT_EQ(result->load_pairs[i].group_id, i + 1) << "only the checkpoints are loaded";
        }
        ASSERT_EQ(tables[0].NumBlocks(), 5);
        for (std::size_t page = 0; page < 4; ++page) {
            EXPECT_EQ(tables[0].Blocks()[page]->Location(), device_pages[page]) << "the Device's own KV page";
        }
    }
}

// A Host tail -- the KV tail and its checkpoints -- continues the Device's full
// pages: one tail block and three checkpoints load, and the tail lands on a
// fresh block with two tokens of room that the growth fills.
TEST_P(HostSuffixHitTest, AHostTailWithItsCheckpointsResumesAfterTheDevicePages) {
    for (std::size_t page = 0; page < 4; ++page) {
        Put(device_, hashes_[page], 0);
    }
    const ContentHash tail = TailHash(18);
    for (std::uint32_t group = 0; group <= 3; ++group) {
        Put(host_, tail.ToString(), group);
    }
    coordinator_.Host().CacheHostTail(ContentHash{hashes_[3]}, TailPublication{.tail_tokens = 2, .hash = tail});
    PrefixProbe probe = coordinator_.Prober().ProbePromptPrefix(Prompt());
    EXPECT_EQ(probe.device.num_common_tokens, 16);
    EXPECT_FALSE(probe.device.tail);
    EXPECT_EQ(probe.host.num_common_tokens, 18);
    EXPECT_EQ(probe.host.full_page_tokens, 16);
    ASSERT_TRUE(probe.host.tail);
    EXPECT_EQ(probe.host.tail->tail_tokens, 2);
    EXPECT_EQ(probe.host.kv_tokens, 18) << "the Host's KV tail";
    std::vector<BlockTable> tables(4);
    const auto result = AdmitForTest(coordinator_, tables, std::move(probe), GroupDemand{.extent = DenseGrowth{2}});
    ASSERT_TRUE(result);
    EXPECT_EQ(result->load_pairs.size(), 4u);
    EXPECT_EQ(std::ranges::count(result->load_pairs, 0u, &BlockTransfer::group_id), 1);
    EXPECT_TRUE(result->pages_to_copy[0].empty());
    EXPECT_EQ(tables[0].NumBlocks(), 5) << "four claimed pages and the tail's destination";
    EXPECT_EQ(tables[0].AvailableTokens(), 0) << "the two tokens of growth fill the tail's block";
}

// The Device holds the KV tail at 18, the Host only its checkpoints: the
// hitter copies the Device's tail block and loads the three checkpoints.
TEST_P(HostSuffixHitTest, ADeviceKvTailIsCopiedWhenOnlyItsCheckpointIsOnHost) {
    for (std::size_t page = 0; page < 4; ++page) {
        Put(device_, hashes_[page], 0);
    }
    const ContentHash tail = TailHash(18);
    const CacheBlockLocation device_tail = Put(device_, tail.ToString(), 0);
    for (std::uint32_t group = 1; group <= 3; ++group) {
        Put(host_, tail.ToString(), group);
    }
    coordinator_.Host().CacheHostTail(ContentHash{hashes_[3]}, TailPublication{.tail_tokens = 2, .hash = tail});
    PrefixProbe probe = coordinator_.Prober().ProbePromptPrefix(Prompt());
    EXPECT_EQ(probe.device.num_common_tokens, 18);
    EXPECT_EQ(probe.device.full_page_tokens, 16);
    ASSERT_TRUE(probe.device.tail);
    EXPECT_EQ(probe.device.tail->group_keys[0].size(), 1u);
    EXPECT_TRUE(probe.device.tail->group_keys[1].empty());
    EXPECT_EQ(probe.host.num_common_tokens, 18);
    ASSERT_TRUE(probe.host.tail);
    EXPECT_TRUE(probe.host.tail->group_keys[0].empty()) << "the KV tail comes whole from the Device";
    EXPECT_EQ(probe.host.kv_tokens, 0) << "the Host adds no KV";
    std::vector<BlockTable> tables(4);
    const auto result = AdmitForTest(coordinator_, tables, std::move(probe), GroupDemand{.extent = DenseGrowth{2}});
    ASSERT_TRUE(result);
    ASSERT_EQ(result->pages_to_copy[0].size(), 1u);
    EXPECT_EQ(result->pages_to_copy[0][0].first, coordinator_.Allocator(0).ResolveDeviceCacheBlockId(device_tail));
    EXPECT_EQ(result->load_pairs.size(), 3u);
    EXPECT_EQ(std::ranges::count(result->load_pairs, 0u, &BlockTransfer::group_id), 0);
}

// Two tails in one page, as a prompt end and the finish after a short output
// publish them: the Device holds the tail at 18 with all its checkpoints, the
// Host (write-through) that one and the checkpoint boundary at 19. The Host
// suffix is probed above the Device-only hit 18, inside the page it ends in, so
// 19 resumes: the Host's tail block and three checkpoints load.
TEST_P(HostSuffixHitTest, AHostTailAboveADeviceTailInTheSamePageResumes) {
    std::vector<CacheBlockLocation> device_pages;
    for (std::size_t page = 0; page < 4; ++page) {
        device_pages.push_back(Put(device_, hashes_[page], 0));
    }
    const ContentHash short_tail = TailHash(18);
    const ContentHash long_tail = TailHash(19);
    for (std::uint32_t group = 0; group <= 3; ++group) {
        Put(device_, short_tail.ToString(), group);
        Put(host_, short_tail.ToString(), group);
        Put(host_, long_tail.ToString(), group);
    }
    coordinator_.Host().CacheHostTail(ContentHash{hashes_[3]}, TailPublication{.tail_tokens = 2, .hash = short_tail});
    coordinator_.Host().CacheHostTail(ContentHash{hashes_[3]}, TailPublication{.tail_tokens = 3, .hash = long_tail});
    PrefixProbe probe = coordinator_.Prober().ProbePromptPrefix(Prompt());
    EXPECT_EQ(probe.device_only_hit_tokens, 18);
    EXPECT_EQ(probe.device.num_common_tokens, 16);
    EXPECT_EQ(probe.device.full_page_tokens, 16);
    EXPECT_FALSE(probe.device.tail) << "the Device's tail at 18 gives way";
    EXPECT_EQ(probe.host.num_common_tokens, 19);
    EXPECT_EQ(probe.host.full_page_tokens, 16);
    ASSERT_TRUE(probe.host.tail);
    EXPECT_EQ(probe.host.tail->tail_tokens, 3);
    EXPECT_EQ(probe.host.kv_tokens, 19);
    std::vector<BlockTable> tables(4);
    const auto result = AdmitForTest(coordinator_, tables, std::move(probe), GroupDemand{.extent = DenseGrowth{1}});
    ASSERT_TRUE(result);
    EXPECT_EQ(result->host_prefix_tokens, 19);
    EXPECT_EQ(result->junction_tokens, 0);
    EXPECT_EQ(result->load_pairs.size(), 4u);
    EXPECT_EQ(std::ranges::count(result->load_pairs, 0u, &BlockTransfer::group_id), 1);
    EXPECT_TRUE(result->pages_to_copy[0].empty());
    ASSERT_EQ(tables[0].NumBlocks(), 5) << "four claimed pages and the tail's destination";
    for (std::size_t page = 0; page < 4; ++page) {
        EXPECT_EQ(tables[0].Blocks()[page]->Location(), device_pages[page]);
    }
}

// The same two tails for the storage query: the Device holds the checkpoint
// boundary at 18, the Host that one and only the KV block of the checkpoint
// boundary at 19. The query and the reservation reach 19 above the Device-only
// hit and ask for the three checkpoints alone.
TEST_P(HostSuffixHitTest, AStorageQueryAboveADeviceTailReachesALongerTailInTheSamePage) {
    for (std::size_t page = 0; page < 4; ++page) {
        Put(device_, hashes_[page], 0);
    }
    const ContentHash short_tail = TailHash(18);
    const ContentHash long_tail = TailHash(19);
    for (std::uint32_t group = 0; group <= 3; ++group) {
        Put(device_, short_tail.ToString(), group);
        Put(host_, short_tail.ToString(), group);
    }
    Put(host_, long_tail.ToString(), 0);
    coordinator_.Host().CacheHostTail(ContentHash{hashes_[3]}, TailPublication{.tail_tokens = 2, .hash = short_tail});
    coordinator_.Host().CacheHostTail(ContentHash{hashes_[3]}, TailPublication{.tail_tokens = 3, .hash = long_tail});
    const PromptPrefix prompt{.prefix_hashes = hashes_, .tokens = tokens_, .max_tokens = 19};
    EXPECT_EQ(coordinator_.Prober().ProbePromptPrefix(prompt).host.num_common_tokens, 18);
    const std::vector<CacheKey> checkpoints{Key(long_tail.ToString(), 1), Key(long_tail.ToString(), 2),
                                            Key(long_tail.ToString(), 3)};
    const StorageQuery query = coordinator_.Storage().MissingStorageKeys(prompt, /*max_keys=*/64);
    EXPECT_EQ(query.max_tokens, 19);
    EXPECT_EQ(query.keys, checkpoints);
    const StorageReservation reservation =
        coordinator_.Storage().ReserveStoragePrefix(prompt, query.keys, /*max_blocks=*/64);
    EXPECT_EQ(reservation.keys, checkpoints);
    EXPECT_EQ(reservation.blocks.size(), 3u);
    EXPECT_EQ(reservation.tail_prior, ContentHash{hashes_[3]});
    ASSERT_TRUE(reservation.tail);
    EXPECT_EQ(reservation.tail->tail_tokens, 3);
    EXPECT_EQ(reservation.tail->hash, long_tail);
}

// A shorter checkpoint under longer Device KV: the Device's KV reaches 32, the
// only checkpoint is the Host's at 16. The hit stops at 16, claims the four
// Device pages below it, and the first chunk is cut at the KV boundary 32.
TEST_P(HostSuffixHitTest, AShorterHostCheckpointResumesUnderLongerDeviceKv) {
    std::vector<CacheBlockLocation> device_pages;
    for (std::size_t page = 0; page < 8; ++page) {
        device_pages.push_back(Put(device_, hashes_[page], 0));
    }
    for (std::uint32_t group = 1; group <= 3; ++group) {
        Put(host_, hashes_[3], group);
    }
    PrefixProbe probe = coordinator_.Prober().ProbePromptPrefix(Prompt());
    EXPECT_EQ(probe.device.num_common_tokens, 16);
    EXPECT_EQ(probe.device.full_page_tokens, 16);
    EXPECT_EQ(probe.device.kv_tokens, 32);
    EXPECT_EQ(probe.host.num_common_tokens, 16);
    std::vector<BlockTable> tables(4);
    const auto result = AdmitForTest(coordinator_, tables, std::move(probe), GroupDemand{.extent = DenseGrowth{4}});
    ASSERT_TRUE(result);
    EXPECT_EQ(result->junction_tokens, 32);
    EXPECT_EQ(result->load_pairs.size(), 3u);
    ASSERT_EQ(tables[0].NumBlocks(), 5);
    for (std::size_t page = 0; page < 4; ++page) {
        EXPECT_EQ(tables[0].Blocks()[page]->Location(), device_pages[page]);
    }
}

// KV on Host alone, no checkpoint on either tier: nothing resumes, and the
// first chunk is cut at the Host's KV reach 32.
TEST_P(HostSuffixHitTest, HostOnlyKvSetsTheJunctionAtItsReach) {
    for (std::size_t page = 0; page < 8; ++page) {
        Put(host_, hashes_[page], 0);
    }
    PrefixProbe probe = coordinator_.Prober().ProbePromptPrefix(Prompt());
    EXPECT_EQ(probe.device.num_common_tokens, 0);
    EXPECT_EQ(probe.device.kv_tokens, 0);
    EXPECT_EQ(probe.host.num_common_tokens, 0) << "the Device alone resumes furthest";
    EXPECT_EQ(probe.host.kv_tokens, 32);
    std::vector<BlockTable> tables(4);
    const auto result = AdmitForTest(coordinator_, tables, std::move(probe), GroupDemand{.extent = DenseGrowth{4}});
    ASSERT_TRUE(result);
    EXPECT_EQ(result->host_prefix_tokens, 0);
    EXPECT_EQ(result->junction_tokens, 32);
    EXPECT_TRUE(result->load_pairs.empty());
}

// The Device's KV h0-h3 continued by the Host's h4-h7, no checkpoint: the
// junction is the two tiers' KV reach 32, not the Device's 16.
TEST_P(HostSuffixHitTest, HostKvPastTheDeviceKvSetsTheJunctionAtTheHostReach) {
    for (std::size_t page = 0; page < 4; ++page) {
        Put(device_, hashes_[page], 0);
    }
    for (std::size_t page = 4; page < 8; ++page) {
        Put(host_, hashes_[page], 0);
    }
    PrefixProbe probe = coordinator_.Prober().ProbePromptPrefix(Prompt());
    EXPECT_EQ(probe.device.num_common_tokens, 0);
    EXPECT_EQ(probe.device.kv_tokens, 16);
    EXPECT_EQ(probe.host.num_common_tokens, 0) << "the Device alone resumes furthest";
    EXPECT_EQ(probe.host.kv_tokens, 32);
    std::vector<BlockTable> tables(4);
    const auto result = AdmitForTest(coordinator_, tables, std::move(probe), GroupDemand{.extent = DenseGrowth{4}});
    ASSERT_TRUE(result);
    EXPECT_EQ(result->junction_tokens, 32);
    EXPECT_TRUE(result->load_pairs.empty());
}

TEST_P(HostSuffixHitTest, MissingLongerStatesKeepTheShorterMixedCheckpointAndKvReach) {
    for (std::size_t page = 0; page < 4; ++page) {
        Put(device_, hashes_[page], 0);
    }
    for (std::size_t page = 4; page < 8; ++page) {
        Put(host_, hashes_[page], 0);
    }
    Put(device_, hashes_[2], 1);
    Put(host_, hashes_[2], 2);
    Put(host_, hashes_[2], 3);
    Put(device_, hashes_[6], 1);
    const PrefixProbe probe = coordinator_.Prober().ProbePromptPrefix(Prompt());
    EXPECT_EQ(probe.device.num_common_tokens, 12);
    EXPECT_EQ(probe.host.num_common_tokens, 12);
    EXPECT_EQ(probe.device.kv_tokens, 16);
    EXPECT_EQ(probe.host.kv_tokens, 32);
    EXPECT_EQ(probe.device.per_group[1].hits, (std::vector<std::uint8_t>{0, 0, 1}));
    EXPECT_EQ(probe.host.per_group[2].hits, (std::vector<std::uint8_t>{0, 0, 1}));
    EXPECT_EQ(probe.host.per_group[3].hits, (std::vector<std::uint8_t>{0, 0, 1}));
}

TEST_P(HostSuffixHitTest, MissingLongerStatesKeepTheShorterDeviceCheckpointAndKvReach) {
    for (std::size_t page = 0; page < 8; ++page) {
        Put(device_, hashes_[page], 0);
    }
    for (std::uint32_t group = 1; group <= 3; ++group) {
        Put(device_, hashes_[2], group);
    }
    Put(device_, hashes_[6], 1);
    const PrefixProbe probe = coordinator_.Prober().ProbePromptPrefix(Prompt());
    EXPECT_EQ(probe.device.num_common_tokens, 12);
    EXPECT_EQ(probe.device.kv_tokens, 32);
    EXPECT_EQ(probe.host.kv_tokens, 0);
    for (std::size_t group = 1; group <= 3; ++group) {
        EXPECT_EQ(probe.device.per_group[group].hits, (std::vector<std::uint8_t>{0, 0, 1}));
    }
}

// The Device's checkpoint is at 8 but its KV reaches 16; the Host continues
// the KV with h4, h5 and holds the checkpoint at 24. The Host suffix starts
// at the Device's KV coverage, not at its checkpoint: h2, h3 are not loaded.
TEST_P(HostSuffixHitTest, AHostSuffixContinuesTheDevicePrefixAboveAShorterDeviceCheckpoint) {
    std::vector<CacheBlockLocation> device_pages;
    for (std::size_t page = 0; page < 4; ++page) {
        device_pages.push_back(Put(device_, hashes_[page], 0));
    }
    for (std::uint32_t group = 1; group <= 3; ++group) {
        Put(device_, hashes_[1], group);
        Put(host_, hashes_[5], group);
    }
    Put(host_, hashes_[4], 0);
    Put(host_, hashes_[5], 0);
    PrefixProbe probe = coordinator_.Prober().ProbePromptPrefix(Prompt());
    EXPECT_EQ(probe.device_only_hit_tokens, 8);
    EXPECT_EQ(probe.device.num_common_tokens, 16);
    EXPECT_EQ(probe.device.full_page_tokens, 16) << "the Device's KV coverage, not its checkpoint";
    EXPECT_EQ(probe.host.num_common_tokens, 24);
    EXPECT_EQ(probe.host.full_page_tokens, 24);
    EXPECT_EQ(probe.host.per_group[0].hits, (std::vector<std::uint8_t>{1, 1}));
    EXPECT_EQ(probe.host.kv_tokens, 24);
    std::vector<BlockTable> tables(4);
    const auto result = AdmitForTest(coordinator_, tables, std::move(probe), GroupDemand{.extent = DenseGrowth{4}});
    ASSERT_TRUE(result);
    EXPECT_EQ(result->device_prefix_tokens, 16);
    EXPECT_EQ(result->host_prefix_tokens, 24);
    EXPECT_EQ(result->load_pairs.size(), 5u) << "h4, h5 and three checkpoints";
    EXPECT_EQ(std::ranges::count(result->load_pairs, 0u, &BlockTransfer::group_id), 2);
    ASSERT_EQ(tables[0].NumBlocks(), 7);
    for (std::size_t page = 0; page < 4; ++page) {
        EXPECT_EQ(tables[0].Blocks()[page]->Location(), device_pages[page]) << "h0-h3 are claimed, not loaded";
    }
}

// A gap stops a tier's run, so the hit is the longest contiguous Device
// prefix plus Host suffix. (a) The Host lacks h5: its checkpoint at 24 is
// unreachable and the Device's own hit at 8 stands, with nothing loaded; (b)
// a Host checkpoint at 20 is reachable through h4. (c) After a flush the
// Device lacks h2: its h3 beyond the gap is never stitched in, so the Host's
// checkpoint at 16 needs the Host's own h2 and h3.
TEST_P(HostSuffixHitTest, AGapDegradesToTheLongestContiguousRun) {
    for (std::size_t page = 0; page < 4; ++page) {
        Put(device_, hashes_[page], 0);
    }
    for (std::uint32_t group = 1; group <= 3; ++group) {
        Put(device_, hashes_[1], group);
        Put(host_, hashes_[5], group);
    }
    Put(host_, hashes_[4], 0);
    {
        PrefixProbe probe = coordinator_.Prober().ProbePromptPrefix(Prompt());
        EXPECT_EQ(probe.device.num_common_tokens, 8);
        EXPECT_EQ(probe.host.num_common_tokens, 8) << "the Device alone resumes furthest";
        std::vector<BlockTable> tables(4);
        const auto result = AdmitForTest(coordinator_, tables, std::move(probe), GroupDemand{.extent = DenseGrowth{4}});
        ASSERT_TRUE(result);
        EXPECT_TRUE(result->load_pairs.empty());
    }
    for (std::uint32_t group = 1; group <= 3; ++group) {
        Put(host_, hashes_[4], group);
    }
    {
        PrefixProbe probe = coordinator_.Prober().ProbePromptPrefix(Prompt());
        EXPECT_EQ(probe.device.full_page_tokens, 16);
        EXPECT_EQ(probe.host.num_common_tokens, 20);
        std::vector<BlockTable> tables(4);
        const auto result = AdmitForTest(coordinator_, tables, std::move(probe), GroupDemand{.extent = DenseGrowth{4}});
        ASSERT_TRUE(result);
        EXPECT_EQ(result->load_pairs.size(), 4u) << "h4 and three checkpoints";
    }

    ASSERT_TRUE(coordinator_.ClearCache());
    for (const std::size_t page : {0, 1, 3}) {
        Put(device_, hashes_[page], 0);
    }
    for (std::uint32_t group = 1; group <= 3; ++group) {
        Put(device_, hashes_[1], group);
        Put(host_, hashes_[3], group);
    }
    Put(host_, hashes_[3], 0);
    EXPECT_EQ(coordinator_.Prober().ProbePromptPrefix(Prompt()).host.num_common_tokens, 8) << "the Host lacks h2";
    Put(host_, hashes_[2], 0);
    PrefixProbe probe = coordinator_.Prober().ProbePromptPrefix(Prompt());
    EXPECT_EQ(probe.device.full_page_tokens, 8);
    EXPECT_EQ(probe.host.num_common_tokens, 16);
    EXPECT_EQ(probe.host.per_group[0].hits, (std::vector<std::uint8_t>{1, 1})) << "h2 and h3 from the Host";
}

// A checkpoint is matched only when every State group holds it on some tier:
// two of three on Host, or one on each tier and none for the third, is no
// boundary at all.
TEST_P(HostSuffixHitTest, APartialHostCheckpointIsNeverMatched) {
    for (std::size_t page = 0; page < 4; ++page) {
        Put(device_, hashes_[page], 0);
    }
    Put(host_, hashes_[3], 1);
    Put(host_, hashes_[3], 2);
    for (const bool device_has_first : {false, true}) {
        if (device_has_first) {
            Put(device_, hashes_[3], 1);
        }
        PrefixProbe probe = coordinator_.Prober().ProbePromptPrefix(Prompt());
        EXPECT_EQ(probe.device.num_common_tokens, 0) << "device_has_first=" << device_has_first;
        EXPECT_EQ(probe.host.num_common_tokens, 0) << "device_has_first=" << device_has_first;
        std::vector<BlockTable> tables(4);
        const auto result = AdmitForTest(coordinator_, tables, std::move(probe), GroupDemand{.extent = DenseGrowth{4}});
        ASSERT_TRUE(result);
        EXPECT_TRUE(result->load_pairs.empty());
    }
}

// Each State group takes its checkpoint from the Device when it holds it and
// from the Host otherwise: the first group claims its Device block as slot
// 0, the other two load theirs.
TEST_P(HostSuffixHitTest, EachStateGroupMayComeFromEitherTier) {
    for (std::size_t page = 0; page < 4; ++page) {
        Put(device_, hashes_[page], 0);
    }
    const CacheBlockLocation device_state = Put(device_, hashes_[3], 1);
    Put(host_, hashes_[3], 1);
    Put(host_, hashes_[3], 2);
    Put(host_, hashes_[3], 3);
    PrefixProbe probe = coordinator_.Prober().ProbePromptPrefix(Prompt());
    EXPECT_EQ(probe.device.num_common_tokens, 16);
    EXPECT_EQ(probe.device.per_group[1].hits, (std::vector<std::uint8_t>{0, 0, 0, 1})) << "from page 0";
    EXPECT_TRUE(probe.host.per_group[1].hits.empty()) << "the Device's checkpoint comes first";
    EXPECT_EQ(probe.host.per_group[2].hits, (std::vector<std::uint8_t>{0, 0, 0, 1})) << "from page 0";
    std::vector<BlockTable> tables(4);
    const auto result = AdmitForTest(coordinator_, tables, std::move(probe), GroupDemand{.extent = DenseGrowth{4}});
    ASSERT_TRUE(result);
    ASSERT_EQ(result->load_pairs.size(), 2u);
    EXPECT_EQ(result->load_pairs[0].group_id, 2u);
    EXPECT_EQ(result->load_pairs[1].group_id, 3u);
    EXPECT_EQ(tables[1].Blocks()[0]->Location(), device_state);
    EXPECT_EQ(tables[2].Blocks()[0], result->load_pairs[0].destination);
    EXPECT_EQ(tables[3].Blocks()[0], result->load_pairs[1].destination);
}

// Full + SWA (W = 8, two blocks of lookback) + State. The Device holds the
// Full pages h0-h3 and the window blocks h2, h3 behind 16; the checkpoint at
// 12 is on Host. (a) The window behind 12 needs block 1, which only the Host
// holds, so the split drops to 4 and the Host supplies h1, h2 in both groups
// -- a hit the probe from the Device's full pages (0) misses for want of a
// Host h0. (b) Once the Device holds block 1 the split stays at 12 and only
// the checkpoint loads.
TEST(HostSuffixHitSlidingWindowTest, ASlidingWindowCapLowersTheSplit) {
    BlockPool device(64, {1, 1, 1});
    BlockPool host(64, {1, 1, 1});
    CacheCoordinator coordinator = MakeCoordinator(
        std::vector<CacheGroupSpec>{
            {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
            {.attn_kind = AttnKind::kSlidingWindow,
             .sliding_window = 8,
             .cache_blocks_per_lcm_block = 1,
             .block_granularity = 4},
            {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0}},
        /*prefix_granularity=*/4, device, /*enable_l3_storage=*/false, &host, /*disk_pool=*/nullptr,
        /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> hashes =
        ContentHashes({{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}, {13, 14, 15, 16}, {17, 18, 19, 20}});
    for (std::size_t page = 0; page < 4; ++page) {
        CacheForGroup(coordinator, device, hashes[page], 0);
    }
    CacheForGroup(coordinator, device, hashes[2], 1);
    CacheForGroup(coordinator, device, hashes[3], 1);
    for (std::uint32_t group = 0; group <= 1; ++group) {
        CacheForGroup(coordinator, host, hashes[1], group);
        CacheForGroup(coordinator, host, hashes[2], group);
    }
    CacheForGroup(coordinator, host, hashes[2], 2);
    {
        PrefixProbe probe = coordinator.Prober().ProbePrefix(hashes);
        EXPECT_EQ(probe.device_only_hit_tokens, 0);
        EXPECT_EQ(probe.device.kv_tokens, 16);
        EXPECT_EQ(probe.device.full_page_tokens, 4) << "the window behind 12 lowers the split";
        EXPECT_EQ(probe.device.per_group[0].hits, (std::vector<std::uint8_t>{1}));
        EXPECT_EQ(probe.device.per_group[1].hits, (std::vector<std::uint8_t>{0}));
        EXPECT_EQ(probe.host.num_common_tokens, 12);
        EXPECT_EQ(probe.host.full_page_tokens, 12);
        EXPECT_EQ(probe.host.per_group[0].hits, (std::vector<std::uint8_t>{1, 1}));
        EXPECT_EQ(probe.host.per_group[1].hits, (std::vector<std::uint8_t>{1, 1}));
        std::vector<BlockTable> tables(3);
        const auto result = AdmitForTest(coordinator, tables, std::move(probe), GroupDemand{.extent = DenseGrowth{4}});
        ASSERT_TRUE(result);
        EXPECT_EQ(result->load_pairs.size(), 5u) << "h1, h2 in both KV groups and the checkpoint";
    }
    CacheForGroup(coordinator, device, hashes[1], 1);
    PrefixProbe probe = coordinator.Prober().ProbePrefix(hashes);
    EXPECT_EQ(probe.device.full_page_tokens, 12);
    EXPECT_EQ(probe.device.per_group[1].hits, (std::vector<std::uint8_t>{0, 1, 1}));
    EXPECT_EQ(probe.host.num_common_tokens, 12);
    std::vector<BlockTable> tables(3);
    const auto result = AdmitForTest(coordinator, tables, std::move(probe), GroupDemand{.extent = DenseGrowth{4}});
    ASSERT_TRUE(result);
    ASSERT_EQ(result->load_pairs.size(), 1u);
    EXPECT_EQ(result->load_pairs[0].group_id, 2u);
}

// ---------------------------------------------------------------------------
// Mamba-analog semantics: vLLM reduces a mamba/linear-attention group to the
// cache machinery via (a) hit = ONE aligned state snapshot found right-to-left,
// padded with nulls ([null]*i + [state]); (b) retention = only the last token's
// state lives (skipped = n-1, exactly our W=2 slide rule); (c) L2 = sliding
// window of one block. These tests pin that our SwaManager with a one-page
// window already produces those exact shapes -- the machinery a MambaManager
// (AttnKind::kState) would reuse unchanged.
// ---------------------------------------------------------------------------

TEST(CompletedBoundaryTest, HistoricalHashesWithoutBoundaryAreNotPublished) {
    BlockPool pool(8, {1});
    std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4}};
    CacheCoordinator coordinator = MakeCoordinator(specs, /*prefix_granularity=*/4, pool, /*enable_l3_storage=*/false,
                                                   /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                                                   /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(coordinator.NumGroups());
    ASSERT_TRUE(AdmitForTest(coordinator, tables, /*num_tokens=*/4));
    const std::vector<GroupDemand> demands{{.table = &tables[0]}};

    // Retention progress alone names no completed page: nothing is published,
    // however many pages the table has filled.
    ASSERT_TRUE(std::holds_alternative<AdmissionResult>(
        coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{.num_computed_tokens = 4},
                          /*copy_in_blocks=*/{}, /*copy_in_point=*/std::nullopt, std::nullopt,
                          /*session_id=*/{}, /*cache_group_id=*/{})));
    EXPECT_EQ(coordinator.GroupPrefixIndex(0).NumEntries(pool), 0);
    coordinator.Free(tables);
}

TEST(CompletedBoundaryTest, RejectsEmptyCompletedPageRange) {
    BlockPool pool(8, {1});
    std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4}};
    CacheCoordinator coordinator = MakeCoordinator(specs, /*prefix_granularity=*/4, pool, /*enable_l3_storage=*/false,
                                                   /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                                                   /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(coordinator.NumGroups());
    ASSERT_TRUE(AdmitForTest(coordinator, tables, /*num_tokens=*/4));
    const std::vector<std::string> hashes = ContentHashes({{0, 0, 0, 0}});
    const std::vector<GroupDemand> demands{{.table = &tables[0]}};
    const RequestProgress progress{
        .completed_pages =
            CompletedPages{
                .prefix_hashes = hashes,
                .first_new_prefix_page = 1,
                .boundary_kind = CacheBoundaryKind::kChunk,
            },
        .num_computed_tokens = 4,
    };

    EXPECT_THROW(coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, progress, /*copy_in_blocks=*/{},
                                   /*copy_in_point=*/std::nullopt, std::nullopt,
                                   /*session_id=*/{}, /*cache_group_id=*/{}),
                 std::runtime_error);
    EXPECT_THROW(coordinator.CacheCompletedBlocks(tables, progress, /*access_epoch=*/1), std::runtime_error);
    coordinator.Free(tables);
}

TEST(CompletedBoundaryTest, RejectsCompletedPagesWithoutComputedProgress) {
    BlockPool pool(8, {1});
    std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4}};
    CacheCoordinator coordinator = MakeCoordinator(specs, /*prefix_granularity=*/4, pool, /*enable_l3_storage=*/false,
                                                   /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                                                   /*snapshot_pool=*/nullptr,
                                                   /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(coordinator.NumGroups());
    ASSERT_TRUE(AdmitForTest(coordinator, tables, /*num_tokens=*/4));
    const std::vector<std::string> hashes = ContentHashes({{0, 0, 0, 0}});
    const std::vector<GroupDemand> demands{{.table = &tables[0]}};
    const RequestProgress progress{
        .completed_pages =
            CompletedPages{
                .prefix_hashes = hashes,
                .first_new_prefix_page = 0,
                .boundary_kind = CacheBoundaryKind::kChunk,
            },
    };

    EXPECT_THROW(coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, progress, /*copy_in_blocks=*/{},
                                   /*copy_in_point=*/std::nullopt, std::nullopt,
                                   /*session_id=*/{}, /*cache_group_id=*/{}),
                 std::runtime_error);
    EXPECT_THROW(coordinator.CacheCompletedBlocks(tables, progress, /*access_epoch=*/1), std::runtime_error);
    coordinator.Free(tables);
}

TEST(CompletedBoundaryTest, PublicationWithoutCompletedPagesIsRejected) {
    BlockPool pool(8, {1});
    std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4}};
    CacheCoordinator coordinator = MakeCoordinator(specs, /*prefix_granularity=*/4, pool, /*enable_l3_storage=*/false,
                                                   /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                                                   /*snapshot_pool=*/nullptr,
                                                   /*stream_device_cache_to_host=*/false,
                                                   /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(coordinator.NumGroups());
    ASSERT_TRUE(AdmitForTest(coordinator, tables, /*num_tokens=*/4));

    EXPECT_THROW(coordinator.CacheCompletedBlocks(tables, RequestProgress{.num_computed_tokens = 4},
                                                  /*access_epoch=*/1),
                 std::runtime_error);
    coordinator.Free(tables);
}

TEST(SwaRegistrationTest, SwaBoundaryRequiresTrailingWindow) {
    BlockPool pool(32, {1});
    std::vector<CacheGroupSpec> specs = {{.attn_kind = AttnKind::kSlidingWindow,
                                          .sliding_window = 9,
                                          .cache_blocks_per_lcm_block = 1,
                                          .block_granularity = 4}};
    CacheCoordinator coord =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(coord.NumGroups());
    ASSERT_TRUE(AdmitForTest(coord, tables, /*num_tokens=*/16));
    std::vector<std::string> ch = ContentHashes({{0, 0, 0, 0}, {1, 1, 1, 1}, {2, 2, 2, 2}, {3, 3, 3, 3}});
    std::vector<GroupDemand> demands{{.table = &tables[0]}};
    const RequestProgress progress{
        .completed_pages =
            CompletedPages{
                .prefix_hashes = ch,
                // Only page 3 is new; the two-page resume tail crosses the prior chunk.
                .first_new_prefix_page = 3,
                .boundary_kind = CacheBoundaryKind::kChunk,
            },
        .num_computed_tokens = 16,
    };
    ASSERT_TRUE(std::holds_alternative<AdmissionResult>(coord.Admit(coord.Prober().ProbePrefix({}), demands, progress,
                                                                    /*copy_in_blocks=*/{},
                                                                    /*copy_in_point=*/std::nullopt, std::nullopt,
                                                                    /*session_id=*/{}, /*cache_group_id=*/{})));
    EXPECT_FALSE(coord.GroupPrefixIndex(0).Contains(pool, Key(ch[0], 0)));
    EXPECT_FALSE(coord.GroupPrefixIndex(0).Contains(pool, Key(ch[1], 0)));
    EXPECT_TRUE(coord.GroupPrefixIndex(0).Contains(pool, Key(ch[2], 0)));
    EXPECT_TRUE(coord.GroupPrefixIndex(0).Contains(pool, Key(ch[3], 0)));
    coord.Free(tables);
}

TEST(SwaRegistrationTest, UnalignedEndpointPublishesTrailingFullPages) {
    BlockPool pool(32, {1});
    std::vector<CacheGroupSpec> specs = {{.attn_kind = AttnKind::kSlidingWindow,
                                          .sliding_window = 9,
                                          .cache_blocks_per_lcm_block = 1,
                                          .block_granularity = 4}};
    CacheCoordinator coord =
        MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(coord.NumGroups());
    ASSERT_TRUE(AdmitForTest(coord, tables, /*num_tokens=*/14));
    std::vector<std::string> hashes = ContentHashes({{0, 0, 0, 0}, {1, 1, 1, 1}, {2, 2, 2, 2}});
    std::vector<GroupDemand> demands{{.table = &tables[0]}};
    const RequestProgress progress{
        .completed_pages =
            CompletedPages{
                .prefix_hashes = hashes,
                .first_new_prefix_page = 0,
                .boundary_kind = CacheBoundaryKind::kEndpoint,
            },
        .num_computed_tokens = 14,
    };

    ASSERT_TRUE(std::holds_alternative<AdmissionResult>(coord.Admit(coord.Prober().ProbePrefix({}), demands, progress,
                                                                    /*copy_in_blocks=*/{},
                                                                    /*copy_in_point=*/std::nullopt, std::nullopt,
                                                                    /*session_id=*/{}, /*cache_group_id=*/{})));
    EXPECT_FALSE(coord.GroupPrefixIndex(0).Contains(pool, Key(hashes[0], 0)));
    EXPECT_TRUE(coord.GroupPrefixIndex(0).Contains(pool, Key(hashes[1], 0)));
    EXPECT_TRUE(coord.GroupPrefixIndex(0).Contains(pool, Key(hashes[2], 0)));
    coord.Free(tables);
}

// The window behind an in-forward State checkpoint is published as an
// endpoint's, like the checkpoint, even by a chunk end, so eviction does not
// take it ahead of the chunk ends' windows: the chunk end at 10 that publishes
// the checkpoint at 8 registers the window behind 8 (rows [5, 8), block 1)
// as an endpoint; without the checkpoint it registers it as a chunk end's.
TEST(SwaRegistrationTest, TheWindowBehindAnInForwardStateCheckpointIsPublishedAsAnEndpoint) {
    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 4,
         .cache_blocks_per_lcm_block = 1,
         .block_granularity = 4},
        {.attn_kind = AttnKind::kState, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    const std::vector<std::string> hashes = ContentHashes({{0, 0, 0, 0}, {1, 1, 1, 1}});
    for (const bool checkpoint : {false, true}) {
        SCOPED_TRACE(checkpoint);
        BlockPool pool(32, {1, 1});
        CacheCoordinator coord =
            MakeCoordinator(specs, 4, pool, /*enable_l3_storage=*/false, /*host_pool=*/nullptr, /*disk_pool=*/nullptr,
                            /*snapshot_pool=*/nullptr,
                            /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
                            /*checkpoint_retention_requests=*/0);
        std::vector<BlockTable> tables(coord.NumGroups());
        std::vector<GroupDemand> demands = {
            {.table = &tables[0], .extent = DenseGrowth{10}},
            {.table = &tables[1], .extent = StateStep{.kind = StateStep::Kind::kRotate, .checkpoint = checkpoint}},
        };
        AdmissionOutcome outcome =
            coord.Admit(coord.Prober().ProbePrefix({}), demands, RequestProgress{}, /*copy_in_blocks=*/{},
                        /*copy_in_point=*/std::nullopt, std::nullopt,
                        /*session_id=*/{}, /*cache_group_id=*/{});
        auto* admission = std::get_if<AdmissionResult>(&outcome);
        ASSERT_NE(admission, nullptr);
        const RequestProgress chunk_end{
            .completed_pages =
                CompletedPages{
                    .prefix_hashes = hashes,
                    .state_checkpoint_pages = checkpoint ? 2 : 0,
                    .state_checkpoint_blocks = admission->state_checkpoint_blocks,
                    .boundary_kind = CacheBoundaryKind::kChunk,
                },
            .num_computed_tokens = 10,
        };
        coord.CacheCompletedBlocks(tables, chunk_end, NextTestAccessEpoch());
        const auto window = coord.GroupPrefixIndex(0).MetadataFor(pool, tables[0].Blocks()[1]->Location());
        ASSERT_TRUE(window);
        EXPECT_EQ(window->eviction.boundary_kind,
                  checkpoint ? CacheBoundaryKind::kEndpoint : CacheBoundaryKind::kChunk);
        EXPECT_EQ(coord.GroupPrefixIndex(1).Contains(pool, Key(hashes[1], 1)), checkpoint);
        coord.Free(tables);
    }
}

// The in-forward checkpoint drops a dead prompt end only when a probe can
// resume at the earlier checkpoint, and a probe takes each State group's
// checkpoint from whichever tier holds it (the Host-suffix rule): a hash
// counts as held when every State group holds its state under it on the
// Device or on Host, one group's on each tier included, never when a group
// holds none. With the KV of all four pages on the Device, the probe resumes
// at the third page's boundary, whose two checkpoints sit on different tiers,
// and not at the fourth's, where one group has none. A model without State
// groups holds none.
TEST(CacheCoordinatorStateCheckpointTest, EveryStateGroupMustHoldTheCheckpointOnEitherTier) {
    BlockPool pool(16, {1, 1, 1});
    BlockPool host_pool(8, {1, 1, 1});
    const std::vector<CacheGroupSpec> specs = {
        {.attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        {.attn_kind = AttnKind::kState, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        {.attn_kind = AttnKind::kState, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    CacheCoordinator coordinator = MakeCoordinator(
        specs, 4, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/false,
        /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> hashes =
        ContentHashes({{1, 2, 3, 4}, {5, 6, 7, 8}, {9, 10, 11, 12}, {13, 14, 15, 16}});
    const auto cache_on_host = [&](const std::string& hash, std::uint32_t group_id) {
        CacheBlockRef block = coordinator.Host().AcquireHostBlock(group_id, /*bucket=*/0);
        ASSERT_TRUE(block);
        coordinator.Host().CacheHostBlock(block, Key(hash, group_id), std::nullopt);
    };
    for (const std::string& hash : hashes) {
        CacheForGroup(coordinator, pool, hash, /*group_id=*/0);
    }
    CacheForGroup(coordinator, pool, hashes[0], /*group_id=*/1);
    CacheForGroup(coordinator, pool, hashes[0], /*group_id=*/2);
    cache_on_host(hashes[1], /*group_id=*/1);
    cache_on_host(hashes[1], /*group_id=*/2);
    CacheForGroup(coordinator, pool, hashes[2], /*group_id=*/1);
    cache_on_host(hashes[2], /*group_id=*/2);
    CacheForGroup(coordinator, pool, hashes[3], /*group_id=*/1);

    EXPECT_TRUE(coordinator.HoldsStateCheckpoint(ContentHash{hashes[0]})) << "the Device holds both";
    EXPECT_TRUE(coordinator.HoldsStateCheckpoint(ContentHash{hashes[1]})) << "Host holds both";
    EXPECT_TRUE(coordinator.HoldsStateCheckpoint(ContentHash{hashes[2]})) << "one group on each tier";
    EXPECT_FALSE(coordinator.HoldsStateCheckpoint(ContentHash{hashes[3]})) << "one group only";
    const PrefixProbe probe = coordinator.Prober().ProbePrefix(hashes);
    EXPECT_EQ(probe.host.num_common_tokens, 12) << "one checkpoint from each tier";

    BlockPool full_pool(8, {1});
    CacheCoordinator full_only = MakeCoordinator(
        std::span<const CacheGroupSpec>(specs).first(1), 4, full_pool, /*enable_l3_storage=*/false,
        /*host_pool=*/nullptr, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    CacheForGroup(full_only, full_pool, hashes[0], /*group_id=*/0);
    EXPECT_FALSE(full_only.HoldsStateCheckpoint(ContentHash{hashes[0]}));
}

// ---- Bounded replay --------------------------------------------------------
//
// A sliding group declared replayable (CacheGroupSpec::replayable) leaves
// prefix caching: never matched, published or streamed, regenerated by the
// model from re-fed prompt tokens, while retention still slides its private
// pages out. Scheduler-level scenarios live in
// test_cache_scenarios_prefix_and_tiers.cpp (BoundedReplaySuite).

// full (closed, g=4) + replayable swa (W=8, g=4): P=4 so every prefix page is
// one block in both groups.
std::vector<CacheGroupSpec> ReplaySpecs() {
    return {
        CacheGroupSpec{
            .attn_kind = AttnKind::kFull, .sliding_window = 0, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = 8,
                       .replayable = true,
                       .cache_blocks_per_lcm_block = 1,
                       .block_granularity = 4}};
}

TEST(BoundedReplayCoordinator, MakeCoordinatorRejectsReplayOnFullOrStateGroups) {
    BlockPool pool(8, {1});
    const std::vector<CacheGroupSpec> full_replay = {CacheGroupSpec{.attn_kind = AttnKind::kFull,
                                                                    .sliding_window = 0,
                                                                    .replayable = true,
                                                                    .cache_blocks_per_lcm_block = 1,
                                                                    .block_granularity = 4}};
    EXPECT_THROW(MakeCoordinator(full_replay, 4, pool, /*enable_l3_storage=*/false, nullptr, /*disk_pool=*/nullptr,
                                 /*snapshot_pool=*/nullptr, false, /*write_back_evictions=*/false,
                                 /*checkpoint_retention_requests=*/0),
                 std::runtime_error);
    const std::vector<CacheGroupSpec> state_replay = {CacheGroupSpec{.attn_kind = AttnKind::kState,
                                                                     .sliding_window = 0,
                                                                     .replayable = true,
                                                                     .cache_blocks_per_lcm_block = 1,
                                                                     .block_granularity = 4}};
    EXPECT_THROW(MakeCoordinator(state_replay, 4, pool, /*enable_l3_storage=*/false, nullptr, /*disk_pool=*/nullptr,
                                 /*snapshot_pool=*/nullptr, false, /*write_back_evictions=*/false,
                                 /*checkpoint_retention_requests=*/0),
                 std::runtime_error);
}

TEST(BoundedReplayCoordinator, ReplayableGroupNeverConstrainsTheCommonBoundary) {
    BlockPool pool(16, {1, 1});
    CacheCoordinator coord =
        MakeCoordinator(ReplaySpecs(), 4, pool, /*enable_l3_storage=*/false, nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr, false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    EXPECT_EQ(coord.ReplayWindowTokens(), 8);
    EXPECT_FALSE(coord.Store().GroupIsReplayable(0));
    EXPECT_TRUE(coord.Store().GroupIsReplayable(1));

    // full caches 3 pages, swa caches nothing: without replay the common
    // boundary would collapse to 0 (SwaMissForcesZeroCommon); with it the
    // closed group alone decides.
    const std::vector<std::string> hashes = ContentHashes({{0, 0, 0, 0}, {1, 1, 1, 1}, {2, 2, 2, 2}});
    for (const std::string& hash : hashes) {
        CacheForGroup(coord, pool, hash, 0);
    }
    const PrefixProbe probe = coord.Prober().ProbePrefix(hashes);
    EXPECT_EQ(probe.device.num_common_tokens, 12);
    EXPECT_EQ(probe.device.kv_tokens, 12);
    EXPECT_EQ(probe.device.per_group[0].hits, (std::vector<std::uint8_t>{1, 1, 1}));
    EXPECT_TRUE(probe.device.per_group[1].hits.empty());

    const CoordinatorMatch match = MatchPrefixForTest(coord, hashes).device;
    EXPECT_EQ(match.num_common_tokens, 12);
    EXPECT_EQ(match.per_group[0].NumHitBlocks(), 3);
    EXPECT_TRUE(match.per_group[1].blocks.empty());
}

TEST(BoundedReplayCoordinator, AdmitMaterializesReplayableSuffixFromWindowBegin) {
    BlockPool pool(32, {1, 1});
    CacheCoordinator coord =
        MakeCoordinator(ReplaySpecs(), 4, pool, /*enable_l3_storage=*/false, nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr, false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> hashes = ContentHashes({{0, 0, 0, 0}, {1, 1, 1, 1}, {2, 2, 2, 2}, {3, 3, 3, 3}});
    for (const std::string& hash : hashes) {
        CacheForGroup(coord, pool, hash, 0);
    }

    // P = 16 (4 pages) hits on full; the request extends by 6 new tokens. The
    // caller states the same dense demand for every group; Admit itself
    // materializes the replayable group from s = 16 - 8 = 8: pages
    // [2, ceil(22/4) = 6).
    std::vector<BlockTable> tables(2);
    std::vector<GroupDemand> demands = {
        GroupDemand{.table = &tables[0], .extent = DenseGrowth{6}},
        GroupDemand{.table = &tables[1], .extent = DenseGrowth{6}},
    };
    const AdmissionOutcome outcome =
        coord.Admit(coord.Prober().ProbePrefix(hashes), demands, RequestProgress{}, /*copy_in_blocks=*/{},
                    /*copy_in_point=*/std::nullopt, std::nullopt,
                    /*session_id=*/{}, /*cache_group_id=*/{});
    const auto* admitted = std::get_if<AdmissionResult>(&outcome);
    ASSERT_NE(admitted, nullptr);
    EXPECT_EQ(admitted->device_prefix_tokens, 16);
    EXPECT_EQ(admitted->junction_tokens, 0);

    // Closed group: 4 claimed hit pages + ceil(6/4) = 2 fresh.
    ASSERT_EQ(tables[0].NumBlocks(), 6);
    for (std::int32_t slot = 0; slot < 6; ++slot) {
        EXPECT_TRUE(tables[0].Blocks()[static_cast<std::size_t>(slot)]) << "full slot " << slot;
    }
    EXPECT_EQ(admitted->new_page_ids[0].size(), 2u);

    // Replayable group: holes below s/g, fresh private pages from there.
    ASSERT_EQ(tables[1].NumBlocks(), 6);
    EXPECT_FALSE(tables[1].Blocks()[0]);
    EXPECT_FALSE(tables[1].Blocks()[1]);
    for (std::int32_t slot = 2; slot < 6; ++slot) {
        EXPECT_TRUE(tables[1].Blocks()[static_cast<std::size_t>(slot)]) << "swa slot " << slot;
    }
    EXPECT_EQ(tables[1].ReclaimedPrefixBlocks(), 2);
    EXPECT_EQ(tables[1].AvailableTokens(), 24 - 22);
    EXPECT_EQ(admitted->new_page_ids[1].size(), 4u);
    EXPECT_EQ(coord.GroupPrefixIndex(1).NumEntries(pool), 0);
}

TEST(BoundedReplayCoordinator, ReplayableGroupNeverPublishesOrStreams) {
    BlockPool pool(32, {1, 1});
    BlockPool host_pool(16, {1, 1});
    CacheCoordinator coord =
        MakeCoordinator(ReplaySpecs(), 4, pool, /*enable_l3_storage=*/false, &host_pool, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr,
                        /*stream_device_cache_to_host=*/true, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> hashes = ContentHashes({{0, 0, 0, 0}, {1, 1, 1, 1}, {2, 2, 2, 2}, {3, 3, 3, 3}});

    std::vector<BlockTable> tables(2);
    ASSERT_TRUE(AdmitForTest(coord, tables, /*num_tokens=*/16));

    // Chunk and endpoint publication both skip the replayable group.
    for (const CacheBoundaryKind kind : {CacheBoundaryKind::kChunk, CacheBoundaryKind::kEndpoint}) {
        CacheCompletedBlocksForTest(coord, tables, hashes, NextTestAccessEpoch(), /*first_new_prefix_page=*/0,
                                    /*num_computed_tokens=*/16, kind, /*stream_completed_to_host=*/true,
                                    /*publish_state=*/false);
    }
    EXPECT_EQ(coord.GroupPrefixIndex(0).NumEntries(pool), 4);
    EXPECT_EQ(coord.GroupPrefixIndex(1).NumEntries(pool), 0);
    EXPECT_EQ(coord.GroupPrefixIndex(1).NumEntries(host_pool), 0);
    for (const HostCache::StoreCandidate& store : coord.Host().TakePendingStores()) {
        EXPECT_EQ(store.key.group_id, 0u) << "a replayable group must never be queued for D2H";
    }

    // The exact-range registration used by host extensions skips it too.
    CacheFullBlocksForTest(coord, tables, hashes);
    coord.Host().QueueCachedBlocksForStore(hashes);
    EXPECT_EQ(coord.GroupPrefixIndex(1).NumEntries(pool), 0);
    for (const HostCache::StoreCandidate& store : coord.Host().TakePendingStores()) {
        EXPECT_EQ(store.key.group_id, 0u);
    }

    // Residency of the boundary counts the closed group only: kComplete, not
    // permanently kPartial because of the replayable group.
    EXPECT_EQ(coord.Store().DeviceBoundaryResidency(Key(hashes[3], 0), /*tail_tokens=*/0),
              CacheStore::BoundaryResidency::kComplete);
}

TEST(BoundedReplayCoordinator, RetentionStillReclaimsReplayablePages) {
    BlockPool pool(32, {1, 1});
    CacheCoordinator coord =
        MakeCoordinator(ReplaySpecs(), 4, pool, /*enable_l3_storage=*/false, nullptr, /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr, false, /*write_back_evictions=*/false,
                        /*checkpoint_retention_requests=*/0);
    std::vector<BlockTable> tables(2);
    ASSERT_TRUE(AdmitForTest(coord, tables, /*num_tokens=*/24));
    ASSERT_EQ(tables[1].NumBlocks(), 6);
    for (const CacheBlockRef& block : tables[1].Blocks()) {
        EXPECT_TRUE(block);
    }

    // Window 8 at 24 computed tokens: skipped = 17 -> 4 fully slid-out pages.
    EXPECT_EQ(coord.GroupBlocksReclaimableAt(1, tables[1], /*num_computed_tokens=*/24, /*count_uncached=*/true), 4);
    coord.ReclaimExpired(tables, /*num_computed_tokens=*/24);
    for (std::int32_t slot = 0; slot < 4; ++slot) {
        EXPECT_FALSE(tables[1].Blocks()[static_cast<std::size_t>(slot)]) << "swa slot " << slot;
    }
    for (std::int32_t slot = 4; slot < 6; ++slot) {
        EXPECT_TRUE(tables[1].Blocks()[static_cast<std::size_t>(slot)]) << "swa slot " << slot;
    }
    // The closed group never expires.
    for (const CacheBlockRef& block : tables[0].Blocks()) {
        EXPECT_TRUE(block);
    }
}

}  // namespace

}  // namespace tokenspeed::test
