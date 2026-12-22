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

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "cache/coordinator/cache_coordinator.h"
#include "cache/core/block_pool.h"
#include "cache/prefix/prefix_hasher.h"
#include "cache/tier/peer_host_landings.h"
#include "cache/tier/storage_manager.h"

namespace tokenspeed::test {
namespace {

struct QueryPrompt {
    QueryPrompt(std::int32_t size, std::int32_t grain) : grain{grain}, tokens(size) {
        std::iota(tokens.begin(), tokens.end(), 1);
        std::vector<std::span<const std::int32_t>> pages;
        for (std::int32_t start = 0; start + grain <= size; start += grain) {
            pages.emplace_back(tokens.data() + start, grain);
        }
        hashes = ComputePrefixHashes(pages, "");
    }

    PromptPrefix Prefix(std::int32_t bound, bool include_tail) const {
        PromptPrefix result{
            .prefix_hashes = std::span{hashes}.first(bound / grain), .tokens = tokens, .max_tokens = bound};
        if (include_tail && bound % grain != 0) {
            const auto count = bound % grain;
            const auto prior = result.prefix_hashes.empty() ? ContentHash{} : ContentHash{result.prefix_hashes.back()};
            result.tail = TailPublication{
                .tail_tokens = count, .hash = HashPrefixPage(std::span{tokens}.subspan(bound - count, count), prior)};
        }
        return result;
    }

    std::int32_t grain;
    std::vector<std::int32_t> tokens;
    std::vector<std::string> hashes;
};

std::vector<CacheGroupSpec> FullAndStates(std::int32_t grain, std::int32_t full_block, std::int32_t states) {
    std::vector<CacheGroupSpec> specs{{.attn_kind = AttnKind::kFull,
                                       .cache_blocks_per_lcm_block = grain / full_block,
                                       .block_granularity = full_block}};
    for (std::int32_t i = 0; i < states; ++i) {
        specs.push_back({.attn_kind = AttnKind::kState, .block_granularity = 0});
    }
    return specs;
}

std::vector<std::int32_t> Packing(std::span<const CacheGroupSpec> specs) {
    std::vector<std::int32_t> result;
    for (const auto& spec : specs) result.push_back(spec.cache_blocks_per_lcm_block);
    return result;
}

class QueryCache {
public:
    // `host_credits`: the Host blocks storage operations may hold; the parents
    // by default.
    QueryCache(std::int32_t grain, std::vector<CacheGroupSpec> specs, std::int32_t parents,
               std::optional<std::int32_t> host_credits = std::nullopt)
        : device{parents, Packing(specs)},
          host{parents, Packing(specs)},
          coordinator{MakeCoordinator(specs, grain, device, true, &host, /*disk_pool=*/nullptr, nullptr, true,
                                      /*write_back_evictions=*/false,
                                      /*checkpoint_retention_requests=*/0)},
          storage{coordinator, StorageConfig{8,
                                             256,
                                             host_credits.value_or(parents),
                                             256,
                                             8192,
                                             1,
                                             1000,
                                             1000,
                                             {8, 1048576, 1000},
                                             {4, 524288, 500}}} {}

    void Warm(std::span<const CacheKey> keys) {
        for (const auto& key : keys) {
            auto block = coordinator.Host().AcquireHostBlock(key.group_id, 0);
            ASSERT_TRUE(block);
            coordinator.Host().CacheHostBlock(block, key, std::nullopt);
        }
    }

    // Publishes `num_tokens` (whole pages) onto the Device tier across every
    // group (Full, SlidingWindow, State).
    void WarmDevice(const QueryPrompt& prompt, std::int32_t num_tokens) {
        const std::size_t n = coordinator.Store().Groups().size();
        std::vector<BlockTable> tables(n);
        std::vector<GroupDemand> demands;
        demands.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            if (coordinator.Store().GroupIsState(i)) {
                demands.push_back(GroupDemand{.table = &tables[i], .extent = StateStep{StateStep::Kind::kRotate}});
            } else {
                demands.push_back(GroupDemand{.table = &tables[i], .extent = DenseGrowth{num_tokens}});
            }
        }
        const std::optional<AdmissionResult> admitted =
            coordinator.Admit(coordinator.Prober().ProbePrefix({}), demands, RequestProgress{}, /*copy_in_blocks=*/{},
                              /*copy_in_point=*/std::nullopt, /*request_access_epoch=*/std::nullopt, /*session_id=*/{},
                              /*cache_group_id=*/{});
        ASSERT_TRUE(admitted);
        const auto prefix = prompt.Prefix(num_tokens, /*include_tail=*/false);
        const auto page_count = static_cast<std::size_t>(num_tokens / coordinator.Store().PrefixGranularity());
        coordinator.CacheCompletedBlocks(
            tables,
            RequestProgress{
                .completed_pages = CompletedPages{.tokens = prefix.tokens.first(static_cast<std::size_t>(num_tokens)),
                                                  .prefix_hashes = prefix.prefix_hashes.first(page_count),
                                                  .first_new_prefix_page = 0,
                                                  .publish_state = true,
                                                  .boundary_kind = CacheBoundaryKind::kEndpoint},
                .num_computed_tokens = num_tokens},
            admitted->access_epoch);
        coordinator.Free(tables);
    }

    std::vector<CacheKey> Restore(const PromptPrefix& prefix, std::span<const CacheKey> hits) {
        const StorageLease read = storage.StartRead(prefix, hits);
        EXPECT_TRUE(read);
        if (!read) return {};
        const auto commands = storage.TakeCommands();
        EXPECT_EQ(commands.size(), 1u);
        if (commands.size() != 1 || !std::holds_alternative<StorageGetOperation>(commands[0])) return {};
        const auto operation = std::get<StorageGetOperation>(commands[0]);
        storage.Complete(cache::StorageDone{read.OperationId(), std::vector<std::uint8_t>(operation.keys.size(), 1),
                                            true, std::vector<std::uint8_t>(operation.keys.size(), 0)});
        return operation.keys;  // dropping the lease retires the completed read
    }

    BlockPool device;
    BlockPool host;
    CacheCoordinator coordinator;
    StorageTransferManager storage;
};

bool Has(std::span<const CacheKey> keys, const CacheKey& key) {
    return std::ranges::find(keys, key) != keys.end();
}

TEST(PeerYieldHintTest, ReturnsTheAbsoluteEndOnlyWhileTheSuccessfulLandingIsHeld) {
    QueryCache cache(4, FullAndStates(4, 4, 0), 32);
    QueryPrompt prompt(20, 4);
    PeerConfig config{};
    config.max_host_landing_bytes = 16;
    config.host_block_bytes = {1};
    config.host_rank_count = 1;
    PeerHostLandings landings(cache.coordinator, config);
    const auto base = prompt.Prefix(4, false);
    cache.Warm(cache.coordinator.Storage().SharedPrefixKeys(base, 32).keys);
    const auto prefix = prompt.Prefix(16, false);
    auto failed = landings.Start(prefix, "failed", {}, "holder", 4);
    ASSERT_TRUE(failed);
    EXPECT_EQ(landings.PublishedPrefixTokens(failed->lease), 0);
    EXPECT_EQ(landings.Finish("failed", 4), 0);
    EXPECT_EQ(landings.PublishedPrefixTokens(failed->lease), 0);

    auto ready = landings.Start(prefix, "ready", {}, "holder", 4);
    ASSERT_TRUE(ready);
    EXPECT_EQ(landings.Finish("ready", 16), 12);
    EXPECT_EQ(landings.PublishedPrefixTokens(ready->lease), 16);
    PeerHostLandings other(cache.coordinator, config);
    EXPECT_EQ(other.PublishedPrefixTokens(ready->lease), 0);
    ready->lease.reset();
    EXPECT_EQ(landings.PublishedPrefixTokens(ready->lease), 0);
}

class StorageQueryHighestTest : public ::testing::TestWithParam<std::size_t> {};

TEST_P(StorageQueryHighestTest, RestoresTheHighestCheckpointWithinTheActualKeyBudget) {
    QueryCache cache(128, FullAndStates(128, 128, 7), 256);
    QueryPrompt prompt(4097, 128);
    const auto prefix = prompt.Prefix(4097, true);
    const auto query = cache.coordinator.Storage().MissingStorageKeys(prefix, GetParam());
    EXPECT_EQ(query.max_tokens, 4097);
    EXPECT_LE(query.keys.size(), GetParam());
    for (std::uint32_t group = 1; group < 8; ++group) {
        EXPECT_TRUE(Has(query.keys, {.group_id = group, .content_hash = prefix.tail->hash}));
    }
    const auto restored = cache.Restore(prefix, query.keys);
    // Thirty-two Full pages plus its partial page and seven exact states.
    EXPECT_EQ(restored.size(), 40u);
    EXPECT_EQ(cache.coordinator.Prober().ProbePromptPrefix(prefix).host.num_common_tokens, 4097);
}

INSTANTIATE_TEST_SUITE_P(KeyBudgets, StorageQueryHighestTest, ::testing::Values(40u, 256u));

// A hybrid prompt's one checkpoint sits at its end, so its GET holds every KV
// page under it: with four KV pages packed per Host parent, more blocks than
// the Host has parents. Credits counted in parents could never restore it.
TEST(StorageQueryTest, AHybridGetHoldsMoreBlocksThanTheHostHasParents) {
    // Twelve parents: the 32 KV blocks fill eight, the checkpoint takes one.
    constexpr std::int32_t kParents = 12;
    const auto specs = FullAndStates(128, 32, 1);
    QueryPrompt prompt(1024, 128);
    const auto prefix = prompt.Prefix(1024, false);
    // The store holds the prompt with the one checkpoint at its end.
    const auto stored = [&](const QueryCache& cache) {
        const StorageQuery boundary = cache.coordinator.Storage().SharedPrefixKeys(prefix, 256);
        EXPECT_EQ(boundary.max_tokens, 1024);
        EXPECT_EQ(boundary.keys.size(), 33u) << "32 KV blocks and the checkpoint";
        return boundary.keys;
    };
    {
        QueryCache parents_only(128, specs, kParents);
        EXPECT_FALSE(parents_only.storage.StartRead(prefix, stored(parents_only))) << "33 blocks exceed 12 credits";
    }
    QueryCache blocks(128, specs, kParents, /*host_credits=*/kParents * 4);
    EXPECT_EQ(blocks.Restore(prefix, stored(blocks)).size(), 33u);
    EXPECT_EQ(blocks.coordinator.Prober().ProbePromptPrefix(prefix).host.num_common_tokens, 1024);
}

TEST(SharedPrefixPublicationTest, DependenciesIncludeLocalFullHistoryStateAndWindow) {
    auto specs = FullAndStates(4, 2, 2);
    specs.push_back({.attn_kind = AttnKind::kSlidingWindow,
                     .sliding_window = 4,
                     .cache_blocks_per_lcm_block = 2,
                     .block_granularity = 2});
    QueryCache cache(4, specs, 64);
    const QueryPrompt prompt(11, 4);
    const auto prefix = prompt.Prefix(11, true);
    const auto required = cache.coordinator.Storage().SharedPrefixKeys(prefix, 256);
    ASSERT_EQ(required.max_tokens, 11);
    // Full: four full blocks + two tail blocks; two endpoint states;
    // window [8,11): two blocks under the tail hash.
    EXPECT_EQ(required.keys.size(), 10u);
    cache.Warm(required.keys);
    cache.coordinator.Host().CacheHostTail(ContentHash{prompt.hashes.back()}, *prefix.tail);
    EXPECT_TRUE(cache.coordinator.Storage().MissingStorageKeys(prefix, 256).keys.empty());
    EXPECT_EQ(cache.coordinator.Storage().SharedPrefixKeys(prefix, 256).keys, required.keys);
    EXPECT_EQ(cache.coordinator.Storage().SharedPrefixKeys(prefix, 9).max_tokens, -1);
    for (const auto& key : required.keys) EXPECT_FALSE(cache.storage.WasPublished(key));
}

TEST(SharedPrefixPublicationTest, RequestLocalHintsDiscoverRemoteTailsWithoutInventingHits) {
    QueryCache producer(4, FullAndStates(4, 2, 1), 32);
    QueryCache consumer(4, FullAndStates(4, 2, 1), 32);
    const QueryPrompt short_prompt(7, 4);
    const auto producer_prefix = short_prompt.Prefix(7, true);
    const auto objects = producer.coordinator.Storage().SharedPrefixKeys(producer_prefix, 256).keys;
    const CacheKey checkpoint{.group_id = 1, .content_hash = producer_prefix.tail->hash, .page_offset = 0};
    QueryPrompt long_prompt(13, 4);
    auto prefix = long_prompt.Prefix(12, false);
    EXPECT_FALSE(Has(consumer.coordinator.Storage().MissingStorageKeys(prefix, 256).keys, checkpoint));
    const std::array<std::int32_t, 1> hints{7};
    prefix.shared_prefix_tokens = hints;
    const auto candidates = consumer.coordinator.Storage().MissingStorageKeys(prefix, 256);
    EXPECT_TRUE(Has(candidates.keys, checkpoint));
    EXPECT_EQ(consumer.coordinator.Prober().ProbePromptPrefix(prefix).host.num_common_tokens, 0);
    std::vector<CacheKey> hits;
    for (const auto& key : candidates.keys)
        if (Has(objects, key)) hits.push_back(key);
    consumer.Restore(prefix, hits);
    EXPECT_EQ(consumer.coordinator.Prober().ProbePromptPrefix(prefix).host.num_common_tokens, 7);
    EXPECT_TRUE(consumer.storage.WasPublished(checkpoint));

    QueryCache divergent(4, FullAndStates(4, 2, 1), 32);
    long_prompt.tokens[6] = 999;
    EXPECT_FALSE(Has(divergent.coordinator.Storage().MissingStorageKeys(prefix, 256).keys, checkpoint));
}

TEST(SharedPrefixPublicationTest, RespectsRestrictedCheckpointGeometry) {
    auto specs = FullAndStates(4, 2, 1);
    specs.back().checkpoint_granularity = 4;
    QueryCache cache(4, specs, 16);
    const QueryPrompt prompt(11, 4);
    EXPECT_EQ(cache.coordinator.Storage().SharedPrefixKeys(prompt.Prefix(11, true), 256).max_tokens, 0);
    EXPECT_EQ(cache.coordinator.Storage().SharedPrefixKeys(prompt.Prefix(8, false), 256).max_tokens, 8);
}

TEST(SharedPrefixPublicationTest, RestrictedStateHintsSkipUnalignedCandidates) {
    for (const std::int32_t checkpoint_grain : {4, 8}) {
        SCOPED_TRACE(checkpoint_grain);
        auto specs = FullAndStates(4, 2, 2);
        specs.back().checkpoint_granularity = checkpoint_grain;
        QueryCache cache(4, specs, 64);
        const QueryPrompt prompt(13, 4);
        auto prefix = prompt.Prefix(12, false);
        const auto without_hints = cache.coordinator.Storage().MissingStorageKeys(prefix, 256);
        // Seven passes ingress validation but cannot name a restricted State.
        // A larger State grain also rejects otherwise valid page boundaries.
        const std::array<std::int32_t, 4> hints{3, 7, 8, 11};
        prefix.shared_prefix_tokens = hints;
        const auto query = cache.coordinator.Storage().MissingStorageKeys(prefix, 256);
        EXPECT_EQ(query.max_tokens, 12 / checkpoint_grain * checkpoint_grain);
        EXPECT_EQ(query.max_tokens, without_hints.max_tokens);
        EXPECT_EQ(query.keys, without_hints.keys);
        EXPECT_EQ(cache.coordinator.Prober().ProbePromptPrefix(prefix).host.num_common_tokens, 0);
        cache.Restore(prefix, query.keys);
        EXPECT_EQ(cache.coordinator.Prober().ProbePromptPrefix(prefix).host.num_common_tokens, query.max_tokens);
    }
}

TEST(SharedPrefixPublicationTest, OnlySuccessfulRetiredPutsCreateReceiptsAndFlushClearsThem) {
    QueryCache cache(4, FullAndStates(4, 4, 0), 16);
    const QueryPrompt prompt(8, 4);
    const auto keys = cache.coordinator.Storage().SharedPrefixKeys(prompt.Prefix(8, false), 256).keys;
    cache.Warm(keys);
    cache.storage.QueueBackups(keys);
    cache.storage.StartBackups();
    const auto commands = cache.storage.TakeCommands();
    ASSERT_EQ(commands.size(), 1u);
    const auto put = std::get<StoragePutOperation>(commands[0]);
    ASSERT_EQ(put.keys.size(), 2u);
    EXPECT_FALSE(cache.storage.WasPublished(keys[0]));
    cache.storage.Complete({put.op_id, {1, 0}, true, {0, 0}});
    EXPECT_TRUE(cache.storage.WasPublished(put.keys[0]));
    EXPECT_FALSE(cache.storage.WasPublished(put.keys[1]));
    EXPECT_EQ(cache.storage.NumHeldBlocks(), 0u);
    const auto epoch = cache.storage.PublicationEpoch();
    cache.storage.ClearMetadata();
    EXPECT_FALSE(cache.storage.WasPublished(put.keys[0]));
    EXPECT_GT(cache.storage.PublicationEpoch(), epoch);

    cache.storage.QueueBackups(keys);
    cache.storage.StartBackups();
    const auto unretired = std::get<StoragePutOperation>(cache.storage.TakeCommands()[0]);
    cache.storage.Complete({unretired.op_id, {1, 1}, false, {0, 0}});
    EXPECT_FALSE(cache.storage.WasPublished(keys[0]));
    EXPECT_FALSE(cache.storage.WasPublished(keys[1]));
    EXPECT_EQ(cache.storage.NumQuarantined(), 1u);
}

TEST(SharedPrefixPublicationTest, CancellingUndispatchedBackupsReleasesTheirHostReferences) {
    QueryCache cache(4, FullAndStates(4, 4, 0), 16);
    const QueryPrompt prompt(8, 4);
    const auto keys = cache.coordinator.Storage().SharedPrefixKeys(prompt.Prefix(8, false), 256).keys;
    cache.Warm(keys);
    cache.storage.QueueBackups(keys);
    cache.storage.StartBackups();
    ASSERT_EQ(cache.storage.NumOperations(), 1u);
    ASSERT_EQ(cache.storage.NumHeldBlocks(), keys.size());
    // Candidates that have not acquired references must be dropped too.
    cache.storage.QueueBackups(keys);
    ASSERT_EQ(cache.storage.NumBackupCandidates(), keys.size());

    cache.storage.CancelBackups();
    cache.storage.CancelBackups();
    EXPECT_TRUE(cache.storage.TakeCommands().empty());
    EXPECT_FALSE(cache.storage.HasPending());
    EXPECT_EQ(cache.storage.NumHeldBlocks(), 0u);
    EXPECT_EQ(cache.storage.NumBackupCandidates(), 0u);
    EXPECT_EQ(cache.storage.NumPublishedKeys(), 0u);
    EXPECT_NO_THROW(cache.storage.ClearMetadata());
}

TEST(SharedPrefixPublicationTest, CancellingDispatchedBackupsWaitsForRetirementAndDiscardsLateReceipts) {
    QueryCache cache(4, FullAndStates(4, 4, 0), 16);
    const QueryPrompt prompt(8, 4);
    const auto keys = cache.coordinator.Storage().SharedPrefixKeys(prompt.Prefix(8, false), 256).keys;
    cache.Warm(keys);
    cache.storage.QueueBackups(keys);
    cache.storage.StartBackups();
    const auto issued = cache.storage.TakeCommands();
    ASSERT_EQ(issued.size(), 1u);
    const auto put = std::get<StoragePutOperation>(issued[0]);

    cache.storage.CancelBackups();
    cache.storage.CancelBackups();
    const auto cancel = cache.storage.TakeCommands();
    ASSERT_EQ(cancel.size(), 1u);
    ASSERT_TRUE(std::holds_alternative<StorageCancelOperation>(cancel[0]));
    EXPECT_EQ(std::get<StorageCancelOperation>(cancel[0]).op_id, put.op_id);
    EXPECT_TRUE(cache.storage.HasPending());
    EXPECT_EQ(cache.storage.NumHeldBlocks(), keys.size());
    EXPECT_THROW(cache.storage.ClearMetadata(), std::logic_error);

    cache.storage.Complete({put.op_id, {1, 1}, true, {0, 0}});
    EXPECT_FALSE(cache.storage.HasPending());
    EXPECT_EQ(cache.storage.NumHeldBlocks(), 0u);
    EXPECT_EQ(cache.storage.NumPublishedKeys(), 0u);
    cache.storage.CancelBackups();
    EXPECT_TRUE(cache.storage.TakeCommands().empty());
    EXPECT_NO_THROW(cache.storage.ClearMetadata());
}

TEST(SharedPrefixPublicationTest, CancellingBackupsDoesNotReleaseUnretiredSources) {
    QueryCache cache(4, FullAndStates(4, 4, 0), 16);
    const QueryPrompt prompt(8, 4);
    const auto keys = cache.coordinator.Storage().SharedPrefixKeys(prompt.Prefix(8, false), 256).keys;
    cache.Warm(keys);
    cache.storage.QueueBackups(keys);
    cache.storage.StartBackups();
    const auto put = std::get<StoragePutOperation>(cache.storage.TakeCommands()[0]);
    cache.storage.CancelBackups();
    cache.storage.TakeCommands();
    cache.storage.Complete({put.op_id, {1, 1}, false, {0, 0}});

    EXPECT_TRUE(cache.storage.HasPending());
    EXPECT_EQ(cache.storage.NumHeldBlocks(), keys.size());
    EXPECT_EQ(cache.storage.NumQuarantined(), 1u);
    EXPECT_EQ(cache.storage.NumPublishedKeys(), 0u);
    cache.storage.CancelBackups();
    EXPECT_TRUE(cache.storage.TakeCommands().empty());
    EXPECT_EQ(cache.storage.NumHeldBlocks(), keys.size());
    EXPECT_THROW(cache.storage.ClearMetadata(), std::logic_error);
}

TEST(SharedPrefixPublicationTest, CancellingBackupsLeavesQueriesAndReadsAttached) {
    QueryCache cache(4, FullAndStates(4, 4, 0), 16);
    const QueryPrompt prompt(8, 4);
    const auto prefix = prompt.Prefix(8, false);
    const auto keys = cache.coordinator.Storage().SharedPrefixKeys(prefix, 256).keys;
    auto query = cache.storage.StartQuery(keys, {4, 4});
    auto read = cache.storage.StartRead(prefix, keys);
    ASSERT_TRUE(query);
    ASSERT_TRUE(read);
    const auto issued = cache.storage.TakeCommands();
    ASSERT_EQ(issued.size(), 2u);

    cache.storage.CancelBackups();
    cache.storage.CancelBackups();
    EXPECT_TRUE(cache.storage.TakeCommands().empty());
    EXPECT_EQ(cache.storage.NumOperations(), 2u);
    EXPECT_EQ(cache.storage.NumHeldBlocks(), keys.size());
    cache.storage.Complete({query.OperationId(), {1, 1}, true, {0, 0}});
    cache.storage.Complete({read.OperationId(), {1, 1}, true, {0, 0}});
    EXPECT_EQ(cache.storage.NumPublishedKeys(), keys.size());
    query.reset();
    read.reset();
    EXPECT_FALSE(cache.storage.HasPending());
    EXPECT_EQ(cache.storage.NumHeldBlocks(), 0u);
}

TEST(SharedPrefixPublicationTest, DetachedOrUnretiredGetsCannotConfirmSharedObjects) {
    for (const bool detached : {false, true}) {
        QueryCache cache(4, FullAndStates(4, 4, 0), 16);
        const QueryPrompt prompt(4, 4);
        const auto prefix = prompt.Prefix(4, false);
        const auto keys = cache.coordinator.Storage().SharedPrefixKeys(prefix, 256).keys;
        auto lease = cache.storage.StartRead(prefix, keys);
        ASSERT_TRUE(lease);
        const auto operation = std::get<StorageGetOperation>(cache.storage.TakeCommands()[0]);
        if (detached) lease.reset();
        cache.storage.Complete({operation.op_id, {1}, detached, {0}});
        EXPECT_FALSE(cache.storage.WasPublished(keys[0]));
    }
}

TEST(SharedPrefixPublicationTest, ReceiptMetadataRemainsBoundedAfterHostEviction) {
    QueryCache cache(4, FullAndStates(4, 4, 0), 8);
    const CacheKey oldest{.group_id = 0, .content_hash = ContentHash{"receipt-0"}, .page_offset = 0};
    for (int i = 0; i < 300; ++i) {
        const CacheKey key{
            .group_id = 0, .content_hash = ContentHash{"receipt-" + std::to_string(i)}, .page_offset = 0};
        cache.Warm(std::span{&key, 1});
        cache.storage.QueueBackups(std::span{&key, 1});
        cache.storage.StartBackups();
        const auto commands = cache.storage.TakeCommands();
        ASSERT_EQ(commands.size(), 1u);
        const auto put = std::get<StoragePutOperation>(commands[0]);
        cache.storage.Complete({put.op_id, {1}, true, {0}});
        EXPECT_LE(cache.storage.NumPublishedKeys(), 256u);
        EXPECT_EQ(cache.storage.NumHeldBlocks(), 0u);
    }
    EXPECT_FALSE(cache.storage.WasPublished(oldest));
    EXPECT_EQ(cache.storage.NumPublishedKeys(), 256u);
}

TEST(SharedPrefixPublicationTest, SwaWithSinkRequiresSinkAndWindowBlocksInSharedPrefixKeys) {
    // Prefix granularity = 4, SWA block granularity = 2 (2 SWA blocks/page),
    // sliding_window = 4 (last 2 SWA blocks), sink_tokens = 2 (logical block 0).
    // For a 12-token prompt (3 pages = 6 SWA blocks: 0..5):
    //   - Full History (group 0): pages 0, 1, 2 (3 keys)
    //   - SWA (group 1): sink block 0 + window blocks 4, 5 (3 keys; middle blocks 1..3 excluded)
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 4,
         .sink_tokens = 2,
         .cache_blocks_per_lcm_block = 2,
         .block_granularity = 2},
    };
    QueryCache cache(4, specs, 32);
    const QueryPrompt prompt(12, 4);
    const auto prefix = prompt.Prefix(12, false);
    const auto query = cache.coordinator.Storage().SharedPrefixKeys(prefix, 256);
    ASSERT_EQ(query.max_tokens, 12);

    const CacheKey sink_key{.group_id = 1, .content_hash = ContentHash{prompt.hashes[0]}, .page_offset = 0};
    const CacheKey mid_key{.group_id = 1, .content_hash = ContentHash{prompt.hashes[1]}, .page_offset = 0};
    const CacheKey win_key0{.group_id = 1, .content_hash = ContentHash{prompt.hashes[2]}, .page_offset = 0};
    const CacheKey win_key1{.group_id = 1, .content_hash = ContentHash{prompt.hashes[2]}, .page_offset = 1};
    EXPECT_TRUE(Has(query.keys, sink_key));
    EXPECT_FALSE(Has(query.keys, mid_key));
    EXPECT_TRUE(Has(query.keys, win_key0));
    EXPECT_TRUE(Has(query.keys, win_key1));
    EXPECT_EQ(query.keys.size(), 6u);

    // L3 publication check (`SharedPrefixPublication`) must not report all
    // dependencies published until the sink block is also published.
    std::vector<CacheKey> non_sink;
    for (const auto& key : query.keys) {
        if (!(key == sink_key)) non_sink.push_back(key);
    }
    cache.Warm(query.keys);
    cache.storage.QueueBackups(non_sink);
    cache.storage.StartBackups();
    const auto put1 = std::get<StoragePutOperation>(cache.storage.TakeCommands()[0]);
    cache.storage.Complete({put1.op_id, std::vector<std::uint8_t>(non_sink.size(), 1), true,
                            std::vector<std::uint8_t>(non_sink.size(), 0)});
    EXPECT_FALSE(std::ranges::all_of(query.keys, [&](const auto& k) { return cache.storage.WasPublished(k); }));

    cache.storage.QueueBackups(std::span{&sink_key, 1});
    cache.storage.StartBackups();
    const auto put2 = std::get<StoragePutOperation>(cache.storage.TakeCommands()[0]);
    cache.storage.Complete({put2.op_id, {1}, true, {0}});
    EXPECT_TRUE(std::ranges::all_of(query.keys, [&](const auto& k) { return cache.storage.WasPublished(k); }));
}

TEST(StorageQueryTest, ReservationRetriesClearKeysTailAndWarmReferences) {
    QueryCache cache(4, FullAndStates(4, 4, 1), 64);
    QueryPrompt prompt(14, 4);
    const auto prefix = prompt.Prefix(14, true);
    const CacheKey warm{.group_id = 0, .content_hash = ContentHash{prompt.hashes[0]}};
    cache.Warm(std::span{&warm, 1});
    const auto query = cache.coordinator.Storage().MissingStorageKeys(prefix, 100);
    ASSERT_EQ(query.max_tokens, 14);

    // The tail at 14 costs five references and the page at 12 costs four.
    // Three credits must select 8: one warm Full block, one new Full block,
    // and one State checkpoint. Rejected keys, tail metadata and pins must
    // not leak from either longer candidate into that reservation.
    auto reservation = cache.coordinator.Storage().ReserveStoragePrefix(prefix, query.keys, 3);
    const std::vector<CacheKey> expected{
        {.group_id = 0, .content_hash = ContentHash{prompt.hashes[1]}},
        {.group_id = 1, .content_hash = ContentHash{prompt.hashes[1]}},
    };
    EXPECT_EQ(reservation.keys, expected);
    EXPECT_EQ(reservation.blocks.size(), expected.size());
    EXPECT_FALSE(reservation.tail);
    EXPECT_EQ(reservation.tail_prior, ContentHash{});
    EXPECT_EQ(cache.coordinator.Host().NumPinnedHostCachedBlocks(), 0);
}

TEST(StorageQueryTest, ReservationBudgetIncludesWarmReferencesAndPreservesWarmNoOp) {
    QueryCache cache(4, FullAndStates(4, 4, 2), 64);
    QueryPrompt prompt(8, 4);
    const auto prefix = prompt.Prefix(8, false);
    const std::vector<CacheKey> warm{
        {.group_id = 0, .content_hash = ContentHash{prompt.hashes[0]}},
        {.group_id = 0, .content_hash = ContentHash{prompt.hashes[1]}},
        {.group_id = 1, .content_hash = ContentHash{prompt.hashes[1]}},
    };
    cache.Warm(warm);
    const std::vector<CacheKey> remote{{.group_id = 2, .content_hash = ContentHash{prompt.hashes[1]}}};
    EXPECT_TRUE(cache.coordinator.Storage().ReserveStoragePrefix(prefix, remote, 3).keys.empty());
    EXPECT_EQ(cache.coordinator.Host().NumPinnedHostCachedBlocks(), 0);
    {
        auto reservation = cache.coordinator.Storage().ReserveStoragePrefix(prefix, remote, 4);
        EXPECT_EQ(reservation.keys, remote);
        EXPECT_EQ(reservation.blocks.size(), 1u);
        EXPECT_EQ(cache.coordinator.Host().NumPinnedHostCachedBlocks(), 0);
    }
    EXPECT_TRUE(cache.coordinator.Storage().ReserveStoragePrefix(prefix, remote, 0).keys.empty());
    EXPECT_EQ(cache.coordinator.Host().NumPinnedHostCachedBlocks(), 0);
    cache.Warm(remote);
    const std::vector<CacheKey> shorter_remote{
        {.group_id = 1, .content_hash = ContentHash{prompt.hashes[0]}},
        {.group_id = 2, .content_hash = ContentHash{prompt.hashes[0]}},
    };
    // A wholly warm longer hit needs no read, even when its reference count
    // exceeds the quota. Do not turn it into an unnecessary shorter read.
    EXPECT_TRUE(cache.coordinator.Storage().ReserveStoragePrefix(prefix, shorter_remote, 3).keys.empty());
    EXPECT_EQ(cache.coordinator.Host().NumPinnedHostCachedBlocks(), 0);
}

TEST(StorageQueryTest, PreparedQueryKeysRespectShorterBoundAndKeyBudget) {
    for (const bool warm_cache : {false, true}) {
        SCOPED_TRACE(warm_cache);
        QueryCache cache(4, FullAndStates(4, 1, 2), 64);
        QueryPrompt tokens(14, 4);
        if (warm_cache) {
            const CacheKey first{.group_id = 0, .content_hash = ContentHash{tokens.hashes[0]}};
            cache.Warm(std::span{&first, 1});
        }
        const auto full = tokens.Prefix(14, true);
        const auto keys = cache.coordinator.Prober().ProbePromptPrefix(full).group_keys;
        for (const int bound : {4, 7, 8, 11, 14}) {
            auto prompt = tokens.Prefix(bound, true);
            for (std::size_t budget = 0; budget <= 20; ++budget) {
                const auto fresh = cache.coordinator.Storage().MissingStorageKeys(prompt, budget);
                prompt.prepared_keys = keys;
                const auto reused = cache.coordinator.Storage().MissingStorageKeys(prompt, budget);
                EXPECT_EQ(reused.max_tokens, fresh.max_tokens);
                EXPECT_EQ(reused.keys, fresh.keys);
                prompt.prepared_keys.reset();
            }
        }
    }
}

TEST(StorageQueryTest, PreparedReservationMatchesFreshKeysAcrossBudgets) {
    for (const bool warm_cache : {false, true}) {
        SCOPED_TRACE(warm_cache);
        QueryCache cache(4, FullAndStates(4, 4, 2), 64);
        QueryPrompt tokens(14, 4);
        if (warm_cache) {
            const CacheKey first{.group_id = 0, .content_hash = ContentHash{tokens.hashes[0]}};
            cache.Warm(std::span{&first, 1});
        }
        const auto plain = tokens.Prefix(14, true);
        auto prepared = plain;
        prepared.prepared_keys = cache.coordinator.Prober().ProbePromptPrefix(plain).group_keys;
        const auto query = cache.coordinator.Storage().MissingStorageKeys(plain, 100);
        for (std::size_t budget = 0; budget <= 8; ++budget) {
            auto fresh = cache.coordinator.Storage().ReserveStoragePrefix(plain, query.keys, budget);
            auto reused = cache.coordinator.Storage().ReserveStoragePrefix(prepared, query.keys, budget);
            EXPECT_EQ(reused.keys, fresh.keys);
            EXPECT_EQ(reused.blocks.size(), fresh.blocks.size());
            EXPECT_EQ(reused.tail_prior, fresh.tail_prior);
            ASSERT_EQ(reused.tail.has_value(), fresh.tail.has_value());
            if (fresh.tail) {
                EXPECT_EQ(reused.tail->tail_tokens, fresh.tail->tail_tokens);
                EXPECT_EQ(reused.tail->hash, fresh.tail->hash);
            }
        }
    }
}

TEST(StorageQueryTest, PreparedReservationObservesCacheChanges) {
    QueryCache cache(4, FullAndStates(4, 4, 1), 64);
    QueryPrompt tokens(8, 4);
    auto prompt = tokens.Prefix(8, false);
    const CacheKey first{.group_id = 0, .content_hash = ContentHash{tokens.hashes[0]}};
    const std::vector<CacheKey> remote{
        first,
        {.group_id = 0, .content_hash = ContentHash{tokens.hashes[1]}},
        {.group_id = 1, .content_hash = ContentHash{tokens.hashes[1]}},
    };
    cache.Warm(std::span{&first, 1});
    prompt.prepared_keys = cache.coordinator.Prober().ProbePromptPrefix(prompt).group_keys;
    ASSERT_TRUE(cache.coordinator.ClearCache());
    {
        auto reservation = cache.coordinator.Storage().ReserveStoragePrefix(prompt, remote, 3);
        EXPECT_EQ(reservation.keys, remote);
    }
    cache.Warm(std::span{&first, 1});
    {
        auto reservation = cache.coordinator.Storage().ReserveStoragePrefix(prompt, remote, 3);
        EXPECT_EQ(reservation.keys.size(), 2u);
        EXPECT_FALSE(Has(reservation.keys, first));
    }
}

TEST(StorageQueryTest, MissingHighestStateFallsBackToTheNextCompleteCheckpoint) {
    QueryCache cache(4, FullAndStates(4, 4, 1), 64);
    QueryPrompt prompt(11, 4);
    const auto prefix = prompt.Prefix(11, true);
    const auto query = cache.coordinator.Storage().MissingStorageKeys(prefix, 5);
    ASSERT_EQ(query.max_tokens, 11);
    ASSERT_TRUE(Has(query.keys, {.group_id = 1, .content_hash = prefix.tail->hash}));
    ASSERT_TRUE(Has(query.keys, {.group_id = 1, .content_hash = ContentHash{prompt.hashes[1]}}));
    std::vector<CacheKey> hits;
    for (const auto& key : query.keys) {
        if (key.group_id != 1 || key.content_hash != prefix.tail->hash) hits.push_back(key);
    }
    const auto restored = cache.Restore(prefix, hits);
    EXPECT_EQ(restored.size(), 3u);
    EXPECT_EQ(cache.coordinator.Prober().ProbePromptPrefix(prefix).host.num_common_tokens, 8);
}

TEST(StorageQueryTest, OversizedHighestCandidateStillAllowsACompleteLowerBoundary) {
    QueryCache cache(4, FullAndStates(4, 4, 1), 64);
    QueryPrompt prompt(11, 4);
    const auto prefix = prompt.Prefix(11, true);
    const auto query = cache.coordinator.Storage().MissingStorageKeys(prefix, 3);
    // T=11 needs four objects; T=8 fits exactly, without the T=4 state.
    EXPECT_EQ(query.max_tokens, 8);
    EXPECT_EQ(query.keys.size(), 3u);
    EXPECT_TRUE(Has(query.keys, {.group_id = 1, .content_hash = ContentHash{prompt.hashes[1]}}));
    EXPECT_FALSE(Has(query.keys, {.group_id = 1, .content_hash = ContentHash{prompt.hashes[0]}}));
    EXPECT_FALSE(Has(query.keys, {.group_id = 1, .content_hash = prefix.tail->hash}));
    cache.Restore(prefix, query.keys);
    EXPECT_EQ(cache.coordinator.Prober().ProbePromptPrefix(prefix).host.num_common_tokens, 8);
}

// The query under the Host-suffix rule (a hit is a Device KV prefix plus a Host
// suffix): the Device holds the KV of h0-h2 but no checkpoint, so the cheapest
// complete restore at 12 is its three checkpoints alone -- never the KV the
// Device already has. (Asking from page 0, every boundary would cost its pages
// too and none would fit three keys.)
TEST(StorageQueryTest, ADeviceKvPrefixQueriesOnlyTheMissingCheckpoint) {
    QueryCache cache(4, FullAndStates(4, 4, 3), 64);
    QueryPrompt prompt(14, 4);
    for (std::size_t page = 0; page < 3; ++page) {
        CacheBlockRef block = cache.device.AcquireBlock(0);
        cache.coordinator.CacheDeviceBlock(block, {.group_id = 0, .content_hash = ContentHash{prompt.hashes[page]}},
                                           static_cast<std::int32_t>(page), CacheBoundaryKind::kChunk,
                                           /*access_epoch=*/1);
    }
    const auto prefix = prompt.Prefix(13, false);
    const auto query = cache.coordinator.Storage().MissingStorageKeys(prefix, 3);
    EXPECT_EQ(query.max_tokens, 12);
    const std::vector<CacheKey> checkpoints{{.group_id = 1, .content_hash = ContentHash{prompt.hashes[2]}},
                                            {.group_id = 2, .content_hash = ContentHash{prompt.hashes[2]}},
                                            {.group_id = 3, .content_hash = ContentHash{prompt.hashes[2]}}};
    EXPECT_EQ(query.keys, checkpoints);
    EXPECT_EQ(cache.Restore(prefix, query.keys), checkpoints);
    const auto probe = cache.coordinator.Prober().ProbePromptPrefix(prefix);
    EXPECT_EQ(probe.device.full_page_tokens, 12);
    EXPECT_EQ(probe.host.num_common_tokens, 12);
}

// The reservation fetches only the Host suffix above the Device's KV: with
// the Device holding h0-h2 and L3 h3, h4 and the checkpoints at 20, exactly
// those five keys, none of the Device's pages.
TEST(StorageQueryTest, ADeviceKvPrefixReservesOnlyItsHostSuffix) {
    QueryCache cache(4, FullAndStates(4, 4, 3), 64);
    QueryPrompt prompt(22, 4);
    for (std::size_t page = 0; page < 3; ++page) {
        CacheBlockRef block = cache.device.AcquireBlock(0);
        cache.coordinator.CacheDeviceBlock(block, {.group_id = 0, .content_hash = ContentHash{prompt.hashes[page]}},
                                           static_cast<std::int32_t>(page), CacheBoundaryKind::kChunk,
                                           /*access_epoch=*/1);
    }
    const auto prefix = prompt.Prefix(21, false);
    const std::vector<CacheKey> hits{{.group_id = 0, .content_hash = ContentHash{prompt.hashes[3]}},
                                     {.group_id = 0, .content_hash = ContentHash{prompt.hashes[4]}},
                                     {.group_id = 1, .content_hash = ContentHash{prompt.hashes[4]}},
                                     {.group_id = 2, .content_hash = ContentHash{prompt.hashes[4]}},
                                     {.group_id = 3, .content_hash = ContentHash{prompt.hashes[4]}}};
    const auto reservation = cache.coordinator.Storage().ReserveStoragePrefix(prefix, hits, 64);
    EXPECT_EQ(reservation.keys, hits);
    EXPECT_EQ(reservation.blocks.size(), 5u);
    EXPECT_FALSE(reservation.tail);
}

// A shorter checkpoint under longer Device KV, in a reservation: the Device's
// KV reaches 16 and L3 holds only the checkpoints at 8, so the restore resumes
// at 8 under the Device's KV and fetches just those three.
TEST(StorageQueryTest, AReservationResumesBelowTheDeviceKvCoverage) {
    QueryCache cache(4, FullAndStates(4, 4, 3), 64);
    QueryPrompt prompt(18, 4);
    for (std::size_t page = 0; page < 4; ++page) {
        CacheBlockRef block = cache.device.AcquireBlock(0);
        cache.coordinator.CacheDeviceBlock(block, {.group_id = 0, .content_hash = ContentHash{prompt.hashes[page]}},
                                           static_cast<std::int32_t>(page), CacheBoundaryKind::kChunk,
                                           /*access_epoch=*/1);
    }
    const auto prefix = prompt.Prefix(17, false);
    const std::vector<CacheKey> hits{{.group_id = 1, .content_hash = ContentHash{prompt.hashes[1]}},
                                     {.group_id = 2, .content_hash = ContentHash{prompt.hashes[1]}},
                                     {.group_id = 3, .content_hash = ContentHash{prompt.hashes[1]}}};
    EXPECT_EQ(cache.Restore(prefix, hits), hits);
    const auto probe = cache.coordinator.Prober().ProbePromptPrefix(prefix);
    EXPECT_EQ(probe.device.kv_tokens, 16);
    EXPECT_EQ(probe.device.full_page_tokens, 8);
    EXPECT_EQ(probe.host.num_common_tokens, 8);
}

class StorageQueryWindowTest : public ::testing::TestWithParam<std::int32_t> {};

TEST_P(StorageQueryWindowTest, AShorterCheckpointQueriesItsOwnSlidingWindow) {
    const std::vector<CacheGroupSpec> specs{{.attn_kind = AttnKind::kSlidingWindow,
                                             .sliding_window = GetParam(),
                                             .cache_blocks_per_lcm_block = 2,
                                             .block_granularity = 2},
                                            {.attn_kind = AttnKind::kState, .block_granularity = 0}};
    QueryCache cache(4, specs, 64);
    QueryPrompt prompt(11, 4);
    const auto prefix = prompt.Prefix(11, true);
    // W=8 needs five objects at each boundary, with eight in their union.
    const auto query = cache.coordinator.Storage().MissingStorageKeys(prefix, 8);
    ASSERT_EQ(query.max_tokens, 11);
    ASSERT_TRUE(Has(query.keys, {.group_id = 1, .content_hash = prefix.tail->hash}));
    ASSERT_TRUE(Has(query.keys, {.group_id = 1, .content_hash = ContentHash{prompt.hashes[1]}}));
    ASSERT_TRUE(Has(query.keys, {.group_id = 0, .content_hash = ContentHash{prompt.hashes[1]}, .page_offset = 0}));
    std::vector<CacheKey> hits;
    for (const auto& key : query.keys) {
        if (key.group_id != 1 || key.content_hash != prefix.tail->hash) hits.push_back(key);
    }
    cache.Restore(prefix, hits);
    EXPECT_EQ(cache.coordinator.Prober().ProbePromptPrefix(prefix).host.num_common_tokens, 8);
}

INSTANTIATE_TEST_SUITE_P(WindowSizes, StorageQueryWindowTest, ::testing::Values(4, 8));

TEST(StorageQueryTest, AnOversizedMiddleFallbackDoesNotHideASmallerCompleteOne) {
    const std::vector<CacheGroupSpec> specs{{.attn_kind = AttnKind::kSlidingWindow,
                                             .sliding_window = 4,
                                             .cache_blocks_per_lcm_block = 2,
                                             .block_granularity = 2},
                                            {.attn_kind = AttnKind::kState, .block_granularity = 0}};
    QueryCache cache(4, specs, 64);
    QueryPrompt prompt(11, 4);
    const std::vector<CacheKey> warm{{.group_id = 0, .content_hash = ContentHash{prompt.hashes[0]}, .page_offset = 0}};
    cache.Warm(warm);
    const auto prefix = prompt.Prefix(11, true);
    const auto query = cache.coordinator.Storage().MissingStorageKeys(prefix, 5);
    // T=11 costs three. T=8 needs three more, but warm T=4 needs only two.
    ASSERT_EQ(query.max_tokens, 11);
    ASSERT_EQ(query.keys.size(), 5u);
    EXPECT_FALSE(Has(query.keys, {.group_id = 1, .content_hash = ContentHash{prompt.hashes[1]}}));
    EXPECT_FALSE(Has(query.keys, {.group_id = 0, .content_hash = ContentHash{prompt.hashes[1]}, .page_offset = 0}));
    EXPECT_FALSE(Has(query.keys, {.group_id = 0, .content_hash = ContentHash{prompt.hashes[1]}, .page_offset = 1}));
    EXPECT_TRUE(Has(query.keys, {.group_id = 1, .content_hash = ContentHash{prompt.hashes[0]}}));
    std::vector<CacheKey> hits;
    for (const auto& key : query.keys) {
        if (key.group_id != 1 || key.content_hash != prefix.tail->hash) hits.push_back(key);
    }
    const auto restored = cache.Restore(prefix, hits);
    EXPECT_EQ(restored.size(), 2u);
    EXPECT_EQ(cache.coordinator.Prober().ProbePromptPrefix(prefix).host.num_common_tokens, 4);
}

TEST(StorageQueryTest, EvictedWarmObjectsCannotBeAssumedPresentByTheReadReservation) {
    QueryCache cache(4, FullAndStates(4, 2, 0), 64);
    QueryPrompt prompt(8, 4);
    const std::vector<CacheKey> warm{{.group_id = 0, .content_hash = ContentHash{prompt.hashes[0]}, .page_offset = 0},
                                     {.group_id = 0, .content_hash = ContentHash{prompt.hashes[0]}, .page_offset = 1}};
    cache.Warm(warm);
    const auto prefix = prompt.Prefix(8, false);
    const auto query = cache.coordinator.Storage().MissingStorageKeys(prefix, 2);
    ASSERT_EQ(query.max_tokens, 8);
    ASSERT_EQ(query.keys.size(), 2u);
    for (const auto& key : warm) {
        auto block = cache.coordinator.Store().AcquireHostCachedBlock(key);
        ASSERT_TRUE(block);
        const auto location = block->Location();
        block.reset();
        ASSERT_TRUE(cache.coordinator.GroupPrefixIndex(0).Evict(cache.host, location));
    }
    EXPECT_EQ(cache.coordinator.Prober().ProbePromptPrefix(prefix).host.num_common_tokens, 0);
    const auto reservation = cache.coordinator.Storage().ReserveStoragePrefix(prefix, query.keys, 64);
    EXPECT_TRUE(reservation.keys.empty());
    EXPECT_TRUE(reservation.blocks.empty());
    EXPECT_EQ(cache.device.NumEmptyLcmBlocks(), 64);
}

TEST(StorageQueryTest, APartialHostBoundaryUsesAlignedQueryFloorAndDeviceReservationFloor) {
    QueryCache cache(4, FullAndStates(4, 2, 1), 64);
    QueryPrompt prompt(11, 4);
    const auto warm_prefix = prompt.Prefix(7, true);
    const std::vector<CacheKey> warm{{.group_id = 0, .content_hash = ContentHash{prompt.hashes[0]}, .page_offset = 0},
                                     {.group_id = 0, .content_hash = ContentHash{prompt.hashes[0]}, .page_offset = 1},
                                     {.group_id = 0, .content_hash = warm_prefix.tail->hash, .page_offset = 0},
                                     {.group_id = 0, .content_hash = warm_prefix.tail->hash, .page_offset = 1},
                                     {.group_id = 1, .content_hash = warm_prefix.tail->hash}};
    cache.Warm(warm);
    cache.coordinator.Host().CacheHostTail(ContentHash{prompt.hashes[0]}, *warm_prefix.tail);
    const auto prefix = prompt.Prefix(11, true);
    const auto local = cache.coordinator.Prober().ProbePromptPrefix(prefix);
    ASSERT_EQ(local.host.num_common_tokens, 7);
    ASSERT_EQ(local.host.full_page_tokens, 4);
    ASSERT_EQ(local.device.num_common_tokens, 0);
    const auto query = cache.coordinator.Storage().MissingStorageKeys(prefix, 5);
    ASSERT_EQ(query.max_tokens, 11);
    ASSERT_EQ(query.keys.size(), 5u);
    EXPECT_TRUE(Has(query.keys, {.group_id = 0, .content_hash = ContentHash{prompt.hashes[1]}, .page_offset = 0}));
    EXPECT_TRUE(Has(query.keys, {.group_id = 0, .content_hash = ContentHash{prompt.hashes[1]}, .page_offset = 1}));
    const auto reservation = cache.coordinator.Storage().ReserveStoragePrefix(prefix, query.keys, 64);
    EXPECT_EQ(reservation.keys.size(), 5u);
    EXPECT_EQ(cache.coordinator.Host().NumPinnedHostCachedBlocks(), 0);
    EXPECT_EQ(cache.coordinator.Prober().ProbePromptPrefix(prefix).host.num_common_tokens, 7);
}

TEST(StorageQuerySwaFloorTest, QuerySkipsBelowHostFloorAndWarmPinsEndWithReservation) {
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 2, .block_granularity = 2},
        {.attn_kind = AttnKind::kState, .block_granularity = 0},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 8,
         .cache_blocks_per_lcm_block = 2,
         .block_granularity = 2}};
    QueryCache cache(4, specs, 64);
    QueryPrompt prompt(9, 4);
    const auto warm_prefix = prompt.Prefix(7, true);
    const std::vector<CacheKey> warm{{.group_id = 0, .content_hash = ContentHash{prompt.hashes[0]}, .page_offset = 0},
                                     {.group_id = 0, .content_hash = ContentHash{prompt.hashes[0]}, .page_offset = 1},
                                     {.group_id = 0, .content_hash = warm_prefix.tail->hash, .page_offset = 0},
                                     {.group_id = 0, .content_hash = warm_prefix.tail->hash, .page_offset = 1},
                                     {.group_id = 1, .content_hash = warm_prefix.tail->hash},
                                     {.group_id = 2, .content_hash = ContentHash{prompt.hashes[0]}, .page_offset = 0},
                                     {.group_id = 2, .content_hash = ContentHash{prompt.hashes[0]}, .page_offset = 1},
                                     {.group_id = 2, .content_hash = warm_prefix.tail->hash, .page_offset = 0},
                                     {.group_id = 2, .content_hash = warm_prefix.tail->hash, .page_offset = 1}};
    cache.Warm(warm);
    cache.coordinator.Host().CacheHostTail(ContentHash{prompt.hashes[0]}, *warm_prefix.tail);
    const auto prefix = prompt.Prefix(9, true);
    const auto local = cache.coordinator.Prober().ProbePromptPrefix(prefix);
    ASSERT_EQ(local.host.num_common_tokens, 7);
    ASSERT_EQ(local.host.full_page_tokens, 4);
    ASSERT_EQ(local.device.num_common_tokens, 0);
    ASSERT_EQ(local.device.full_page_tokens, 0);
    const auto pool_facts = [](const BlockPool& pool) {
        return std::array{pool.NumEmptyLcmBlocks(), pool.NumFreeSlots(0), pool.NumFreeSlots(1), pool.NumFreeSlots(2)};
    };
    const auto device_before = pool_facts(cache.device);
    const auto host_before = pool_facts(cache.host);
    const auto cached_before = cache.coordinator.Host().NumHostCachedBlocks();
    const auto pinned_before = cache.coordinator.Host().NumPinnedHostCachedBlocks();
    const auto query = cache.coordinator.Storage().MissingStorageKeys(prefix, 7);
    EXPECT_EQ(pool_facts(cache.device), device_before);
    EXPECT_EQ(pool_facts(cache.host), host_before);
    EXPECT_EQ(cache.coordinator.Host().NumHostCachedBlocks(), cached_before);
    EXPECT_EQ(cache.coordinator.Host().NumPinnedHostCachedBlocks(), pinned_before);
    ASSERT_EQ(query.max_tokens, 9);
    ASSERT_EQ(query.keys.size(), 7u);
    const std::vector<CacheKey> expected_query{
        {.group_id = 0, .content_hash = ContentHash{prompt.hashes[1]}, .page_offset = 0},
        {.group_id = 0, .content_hash = ContentHash{prompt.hashes[1]}, .page_offset = 1},
        {.group_id = 0, .content_hash = prefix.tail->hash, .page_offset = 0},
        {.group_id = 1, .content_hash = prefix.tail->hash},
        {.group_id = 2, .content_hash = ContentHash{prompt.hashes[1]}, .page_offset = 0},
        {.group_id = 2, .content_hash = ContentHash{prompt.hashes[1]}, .page_offset = 1},
        {.group_id = 2, .content_hash = prefix.tail->hash, .page_offset = 0}};
    for (const auto& key : expected_query) EXPECT_TRUE(Has(query.keys, key));
    EXPECT_FALSE(Has(query.keys, {.group_id = 2, .content_hash = ContentHash{prompt.hashes[0]}, .page_offset = 0}));
    EXPECT_FALSE(Has(query.keys, {.group_id = 2, .content_hash = ContentHash{prompt.hashes[0]}, .page_offset = 1}));

    const auto reservation = cache.coordinator.Storage().ReserveStoragePrefix(prefix, query.keys, 64);
    EXPECT_EQ(pool_facts(cache.device), device_before);
    ASSERT_EQ(reservation.keys.size(), 7u);
    ASSERT_EQ(reservation.blocks.size(), 7u);
    EXPECT_EQ(cache.coordinator.Host().NumPinnedHostCachedBlocks(), pinned_before);
    const std::vector<CacheKey> expected_warm{
        {.group_id = 0, .content_hash = ContentHash{prompt.hashes[0]}, .page_offset = 0},
        {.group_id = 0, .content_hash = ContentHash{prompt.hashes[0]}, .page_offset = 1},
        // T=9, W=8 needs [2, 9): this block is below Query's F=4.
        {.group_id = 2, .content_hash = ContentHash{prompt.hashes[0]}, .page_offset = 1}};
    for (const auto& key : expected_warm) {
        EXPECT_TRUE(cache.coordinator.Host().ContainsHostCachedBlock(key));
    }
    for (const auto& key : expected_query) EXPECT_TRUE(Has(reservation.keys, key));
    // Reserving unfilled destinations is not Host publication.
    EXPECT_EQ(cache.coordinator.Prober().ProbePromptPrefix(prefix).host.num_common_tokens, 7);
}

enum class WarmReadStage { kRunning, kReady, kDetached, kQuarantined, kDetachBeforeQuarantine };

class StorageWarmLifetimeTest : public ::testing::TestWithParam<std::tuple<std::uint32_t, WarmReadStage>> {};

TEST_P(StorageWarmLifetimeTest, ExistingDependenciesRemainEvictableAcrossTheGetLifetime) {
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        {.attn_kind = AttnKind::kState, .block_granularity = 0},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 8,
         .cache_blocks_per_lcm_block = 2,
         .block_granularity = 2}};
    QueryCache cache(4, specs, 32);
    QueryPrompt prompt(8, 4);
    const auto prefix = prompt.Prefix(8, false);
    const std::vector<CacheKey> warm{{.group_id = 0, .content_hash = ContentHash{prompt.hashes[0]}},
                                     {.group_id = 1, .content_hash = ContentHash{prompt.hashes[1]}},
                                     {.group_id = 2, .content_hash = ContentHash{prompt.hashes[0]}, .page_offset = 1}};
    cache.Warm(warm);
    const auto query = cache.coordinator.Storage().MissingStorageKeys(prefix, 64);
    StorageLease read = cache.storage.StartRead(prefix, query.keys);
    ASSERT_TRUE(read);
    const auto id = read.OperationId();
    const auto commands = cache.storage.TakeCommands();
    ASSERT_EQ(commands.size(), 1u);
    const auto op = std::get<StorageGetOperation>(commands[0]);
    EXPECT_EQ(cache.storage.NumHeldBlocks(), op.keys.size());
    const auto [group, stage] = GetParam();
    const auto complete = [&](bool retired) {
        cache.storage.Complete(cache::StorageDone{id, std::vector<std::uint8_t>(op.keys.size(), 1), retired,
                                                  std::vector<std::uint8_t>(op.keys.size(), 0)});
    };
    if (stage == WarmReadStage::kReady) {
        complete(true);
        ASSERT_EQ(cache.coordinator.Prober().ProbePromptPrefix(prefix).host.num_common_tokens, 8);
    } else if (stage == WarmReadStage::kDetached || stage == WarmReadStage::kDetachBeforeQuarantine) {
        read.reset();
        if (stage == WarmReadStage::kDetachBeforeQuarantine) complete(false);
    } else if (stage == WarmReadStage::kQuarantined) {
        complete(false);
        read.reset();
    }

    // The old dependency is not an I/O destination, even when its group is
    // needed to resume at T=8. Its eviction must shorten the next real probe.
    auto block = cache.coordinator.Store().AcquireHostCachedBlock(warm[group]);
    ASSERT_TRUE(block);
    const auto location = block->Location();
    block.reset();
    ASSERT_TRUE(cache.coordinator.GroupPrefixIndex(group).Evict(cache.host, location));
    if (stage == WarmReadStage::kRunning || stage == WarmReadStage::kDetached) complete(true);
    EXPECT_LT(cache.coordinator.Prober().ProbePromptPrefix(prefix).host.num_common_tokens, 8);
    if (stage == WarmReadStage::kDetached) {
        EXPECT_FALSE(cache.storage.HasPending());
        EXPECT_EQ(cache.storage.NumHeldBlocks(), 0u);
    } else {
        EXPECT_EQ(cache.storage.NumHeldBlocks(), op.keys.size());
    }
    if (stage == WarmReadStage::kQuarantined || stage == WarmReadStage::kDetachBeforeQuarantine) {
        EXPECT_EQ(cache.storage.NumQuarantined(), 1u);
        EXPECT_FALSE(cache.storage.CanStart());
    }
}

INSTANTIATE_TEST_SUITE_P(FullStateAndWindow, StorageWarmLifetimeTest,
                         ::testing::Combine(::testing::Values(0u, 1u, 2u),
                                            ::testing::Values(WarmReadStage::kRunning, WarmReadStage::kReady,
                                                              WarmReadStage::kDetached, WarmReadStage::kQuarantined,
                                                              WarmReadStage::kDetachBeforeQuarantine)));

TEST(StorageQueryTest, ReserveExactRemotePrefixMatchesReserveExactStoragePrefix) {
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 4,
         .sink_tokens = 2,
         .cache_blocks_per_lcm_block = 2,
         .block_granularity = 2},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .checkpoint_granularity = 2},
    };
    const std::vector<std::int64_t> block_bytes(specs.size(), 1);
    const std::vector<std::int64_t> zero(1, 0);

    // Full page boundary, tail boundary, SWA slide-out (> window), and partial
    // Device + Host split (split_tokens != device_kv_tokens).
    for (const std::int32_t device_warm_tokens : {0, 4}) {
        for (const std::int32_t target_tokens : {12, 14, 16, 18}) {
            const bool with_tail = (target_tokens % 4) != 0;
            QueryCache cache_old(4, specs, 64);
            QueryCache cache_new(4, specs, 64);
            const QueryPrompt prompt(18, 4);
            if (device_warm_tokens > 0) {
                cache_old.WarmDevice(prompt, device_warm_tokens);
                cache_new.WarmDevice(prompt, device_warm_tokens);
            }
            const auto warm_prefix = prompt.Prefix(8, false);
            const auto warm_keys = cache_old.coordinator.Storage().SharedPrefixKeys(warm_prefix, 256).keys;
            cache_old.Warm(warm_keys);
            cache_new.Warm(warm_keys);

            auto prefix_old = prompt.Prefix(target_tokens, with_tail);
            prefix_old.prepared_keys = cache_old.coordinator.Prober().PreparePrefixKeys(prefix_old.prefix_hashes);
            auto prefix_new = prompt.Prefix(target_tokens, with_tail);
            prefix_new.prepared_keys = cache_new.coordinator.Prober().PreparePrefixKeys(prefix_new.prefix_hashes);

            const auto boundary = cache_old.coordinator.Storage().SharedPrefixKeys(prefix_old, 256);
            ASSERT_EQ(boundary.max_tokens, target_tokens);

            HostLandingBudget budget_old{1024, block_bytes, zero, zero, zero};
            HostLandingBudget budget_new{1024, block_bytes, zero, zero, zero};
            const auto res_old =
                cache_old.coordinator.Storage().ReserveExactStoragePrefix(prefix_old, boundary.keys, budget_old);
            const auto res_new = cache_new.coordinator.Storage().ReserveExactRemotePrefix(prefix_new, budget_new);
            EXPECT_EQ(res_new.num_tokens, res_old.num_tokens);
            EXPECT_EQ(res_new.num_tokens, target_tokens);
            EXPECT_EQ(res_new.keys, res_old.keys);
            EXPECT_EQ(res_new.logical_blocks, res_old.logical_blocks);
            EXPECT_EQ(res_new.blocks.size(), res_old.blocks.size());
            EXPECT_EQ(res_new.tail.has_value(), res_old.tail.has_value());
            EXPECT_EQ(budget_new.destinations, budget_old.destinations);
            EXPECT_EQ(budget_new.requested, budget_old.requested);
            EXPECT_EQ(budget_new.retry, budget_old.retry);
        }
    }

    // Multiple State groups (one unrestricted, one restricted to checkpoint
    // granularity 4): 12 tokens satisfies both and matches
    // ReserveExactStoragePrefix, while 14 tokens violates
    // checkpoint_granularity=4 and is rejected by both.
    {
        const std::vector<CacheGroupSpec> multi_state_specs{
            {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
            {.attn_kind = AttnKind::kSlidingWindow,
             .sliding_window = 4,
             .sink_tokens = 2,
             .cache_blocks_per_lcm_block = 2,
             .block_granularity = 2},
            {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1},
            {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .checkpoint_granularity = 4},
        };
        const std::vector<std::int64_t> ms_block_bytes(multi_state_specs.size(), 1);
        QueryCache cache_old(4, multi_state_specs, 64);
        QueryCache cache_new(4, multi_state_specs, 64);
        const QueryPrompt ms_prompt(16, 4);
        cache_old.WarmDevice(ms_prompt, 4);
        cache_new.WarmDevice(ms_prompt, 4);
        const auto ms_prefix = ms_prompt.Prefix(12, false);
        const auto ms_boundary = cache_old.coordinator.Storage().SharedPrefixKeys(ms_prefix, 256);
        ASSERT_EQ(ms_boundary.max_tokens, 12);
        HostLandingBudget b_old{1024, ms_block_bytes, zero, zero, zero};
        HostLandingBudget b_new{1024, ms_block_bytes, zero, zero, zero};
        const auto r_old =
            cache_old.coordinator.Storage().ReserveExactStoragePrefix(ms_prefix, ms_boundary.keys, b_old);
        const auto r_new = cache_new.coordinator.Storage().ReserveExactRemotePrefix(ms_prefix, b_new);
        EXPECT_EQ(r_new.num_tokens, r_old.num_tokens);
        EXPECT_EQ(r_new.num_tokens, 12);
        EXPECT_EQ(r_new.keys, r_old.keys);
        EXPECT_EQ(r_new.logical_blocks, r_old.logical_blocks);
        EXPECT_EQ(b_new.requested, b_old.requested);

        HostLandingBudget b_reject{1024, ms_block_bytes, zero, zero, zero};
        const auto r_reject =
            cache_new.coordinator.Storage().ReserveExactRemotePrefix(ms_prompt.Prefix(14, true), b_reject);
        EXPECT_EQ(r_reject.num_tokens, 0);
        EXPECT_TRUE(r_reject.keys.empty());
    }

    // Illegal boundary (odd token count violates State checkpoint_granularity=2) must return empty.
    QueryCache cache_illegal(4, specs, 64);
    const QueryPrompt prompt(14, 4);
    HostLandingBudget budget_illegal{1024, block_bytes, zero, zero, zero};
    const auto res_illegal =
        cache_illegal.coordinator.Storage().ReserveExactRemotePrefix(prompt.Prefix(11, true), budget_illegal);
    EXPECT_EQ(res_illegal.num_tokens, 0);
    EXPECT_TRUE(res_illegal.keys.empty());
    EXPECT_FALSE(budget_illegal.retry);

    // Budget retry when held + requested exceeds limit (but fits within limit alone).
    QueryCache cache_retry(4, specs, 64);
    const auto prefix_retry = prompt.Prefix(12, false);
    const auto boundary_retry = cache_retry.coordinator.Storage().SharedPrefixKeys(prefix_retry, 256);
    const std::int64_t limit = static_cast<std::int64_t>(boundary_retry.keys.size());
    HostLandingBudget budget_retry{limit, block_bytes, {1}, zero, zero};
    const auto res_retry = cache_retry.coordinator.Storage().ReserveExactRemotePrefix(prefix_retry, budget_retry);
    EXPECT_EQ(res_retry.num_tokens, 0);
    EXPECT_TRUE(res_retry.keys.empty());
    EXPECT_TRUE(budget_retry.retry);
}

TEST(StorageQueryTest, SharedPrefixKeysIgnoresShortPreparedKeysSafely) {
    QueryCache cache(4, FullAndStates(4, 4, 1), 64);
    const QueryPrompt prompt(12, 4);
    auto prefix = prompt.Prefix(12, false);
    // Supply prepared_keys covering only 1 page while prefix spans 3 pages.
    prefix.prepared_keys = cache.coordinator.Prober().PreparePrefixKeys(prefix.prefix_hashes.first(1));
    const auto with_short = cache.coordinator.Storage().SharedPrefixKeys(prefix, 256);
    prefix.prepared_keys.reset();
    const auto reference = cache.coordinator.Storage().SharedPrefixKeys(prefix, 256);
    EXPECT_EQ(with_short.max_tokens, reference.max_tokens);
    EXPECT_EQ(with_short.keys, reference.keys);
}

TEST(StorageQueryTest, ListResolvedPagesMatchesListPrefixForHybridHostHit) {
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        {.attn_kind = AttnKind::kSlidingWindow,
         .sliding_window = 4,
         .sink_tokens = 2,
         .cache_blocks_per_lcm_block = 2,
         .block_granularity = 2},
        {.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .checkpoint_granularity = 2},
    };
    QueryCache cache(4, specs, 64);
    const QueryPrompt prompt(14, 4);
    // Warm page 0 (4 tokens) on Device and the full 14-token prefix on Host so
    // the probe exercises BOTH device_hits.locations AND host_hits.locations
    // with non-zero floor_pages = device.full_page_tokens / granularity > 0.
    cache.WarmDevice(prompt, 4);
    const auto prefix = prompt.Prefix(14, true);
    const auto keys = cache.coordinator.Storage().SharedPrefixKeys(prefix, 256).keys;
    cache.Warm(keys);

    const PrefixProbe probe = cache.coordinator.Prober().ProbePromptPrefix(prefix);
    ASSERT_EQ(probe.device.full_page_tokens, 4);
    ASSERT_EQ(probe.device.per_group[0].location_pool, &cache.device);
    ASSERT_EQ(probe.host.per_group[0].location_pool, &cache.host);
    const PrefixProber::PrefixListing full = cache.coordinator.Prober().ListPrefix(probe);
    const PrefixProber::ResolvedListing fast = cache.coordinator.Prober().ListResolvedPages(probe);
    // Also force the live-index MatchedLocations fallback path by clearing
    // cached location hints so both branches of ForEachPrefixPage are
    // differentially validated against each other.
    PrefixProbe probe_no_hints = probe;
    auto clear_tier_hints = [](PrefixProbe::Tier& tier) {
        for (auto& g : tier.per_group) {
            g.locations.clear();
            g.location_pool = nullptr;
        }
        if (tier.tail) {
            for (auto& g : tier.tail->per_group) {
                g.locations.clear();
                g.location_pool = nullptr;
            }
        }
    };
    clear_tier_hints(probe_no_hints.device);
    clear_tier_hints(probe_no_hints.host);
    const PrefixProber::PrefixListing fallback = cache.coordinator.Prober().ListPrefix(probe_no_hints);
    ASSERT_EQ(fast.num_tokens, full.num_tokens);
    ASSERT_EQ(fallback.num_tokens, full.num_tokens);
    ASSERT_EQ(fast.num_tokens, 14);
    ASSERT_EQ(fast.pages.size(), full.pages.size());
    ASSERT_EQ(fallback.pages.size(), full.pages.size());
    for (std::size_t i = 0; i < full.pages.size(); ++i) {
        EXPECT_EQ(fast.pages[i].group_id, full.pages[i].key.group_id);
        EXPECT_EQ(fast.pages[i].slot, full.pages[i].slot);
        EXPECT_EQ(fast.pages[i].tier, full.pages[i].tier);
        EXPECT_EQ(fast.pages[i].block_id, full.pages[i].block_id);
        EXPECT_EQ(fast.pages[i].slot_gen, full.pages[i].slot_gen);
        EXPECT_EQ(fallback.pages[i].key, full.pages[i].key);
        EXPECT_EQ(fallback.pages[i].slot, full.pages[i].slot);
        EXPECT_EQ(fallback.pages[i].tier, full.pages[i].tier);
        EXPECT_EQ(fallback.pages[i].block_id, full.pages[i].block_id);
        EXPECT_EQ(fallback.pages[i].slot_gen, full.pages[i].slot_gen);
    }

    // Differentially validate ExportPrefix key_for against live PrefixCacheIndex
    // and ListPrefix across the same Device + Host + tail split.
    const CacheCoordinator::PrefixExport exported = cache.coordinator.ExportPrefix(PrefixProbe{probe});
    ASSERT_EQ(exported.num_tokens, full.num_tokens);
    ASSERT_EQ(exported.blocks.size(), full.pages.size());
    for (std::size_t i = 0; i < exported.blocks.size(); ++i) {
        const auto& blk = exported.blocks[i];
        const BlockPool& pool = blk.tier == CacheTier::kDevice ? cache.device : cache.host;
        const auto live_key = cache.coordinator.Store().Groups()[blk.key.group_id].Index().KeyOf(pool, blk.block);
        EXPECT_EQ(live_key, blk.key);
        EXPECT_EQ(blk.key, full.pages[i].key);
        EXPECT_EQ(blk.slot, full.pages[i].slot);
        EXPECT_EQ(blk.tier, full.pages[i].tier);
        EXPECT_EQ(pool.ResolveCacheBlockId(blk.key.group_id, blk.block->Location()), full.pages[i].block_id);
    }
}

}  // namespace
}  // namespace tokenspeed::test
