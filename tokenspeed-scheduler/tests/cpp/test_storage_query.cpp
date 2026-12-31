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
#include "scheduler_test.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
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
#include "cache_test_access.h"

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
            REQUIRE(block);
            coordinator.Host().CacheHostBlock(block, key, std::nullopt);
        }
    }

    std::vector<CacheKey> Restore(const PromptPrefix& prefix, std::span<const CacheKey> hits) {
        const StorageLease read = storage.StartRead(prefix, hits);
        CHECK(read);
        if (!read) return {};
        const auto commands = storage.TakeCommands();
        CHECK(commands.size() == 1u);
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

TEST_CASE("PeerYieldHintTest.ReturnsTheAbsoluteEndOnlyWhileTheSuccessfulLandingIsHeld") {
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
    REQUIRE(failed);
    CHECK(landings.PublishedPrefixTokens(failed->lease) == 0);
    CHECK(landings.Finish("failed", 4) == 0);
    CHECK(landings.PublishedPrefixTokens(failed->lease) == 0);

    auto ready = landings.Start(prefix, "ready", {}, "holder", 4);
    REQUIRE(ready);
    CHECK(landings.Finish("ready", 16) == 12);
    CHECK(landings.PublishedPrefixTokens(ready->lease) == 16);
    PeerHostLandings other(cache.coordinator, config);
    CHECK(other.PublishedPrefixTokens(ready->lease) == 0);
    ready->lease.reset();
    CHECK(landings.PublishedPrefixTokens(ready->lease) == 0);
}

class StorageQueryHighestTest : public scheduler_test::Fixture, public scheduler_test::Parameter<std::size_t> {};

const auto kStorageQueryHighestTestCases =
    scheduler_test::NumberedCases<StorageQueryHighestTest::ParamType>(std::array{40u, 256u});

PARAMETERIZED_TEST_CASE(StorageQueryHighestTest, RestoresTheHighestCheckpointWithinTheActualKeyBudget, "KeyBudgets") {
    QueryCache cache(128, FullAndStates(128, 128, 7), 256);
    QueryPrompt prompt(4097, 128);
    const auto prefix = prompt.Prefix(4097, true);
    const auto query = cache.coordinator.Storage().MissingStorageKeys(prefix, GetParam());
    CHECK(query.max_tokens == 4097);
    CHECK(query.keys.size() <= GetParam());
    for (std::uint32_t group = 1; group < 8; ++group) {
        CHECK(Has(query.keys, {.group_id = group, .content_hash = prefix.tail->hash}));
    }
    const auto restored = cache.Restore(prefix, query.keys);
    // Thirty-two Full pages plus its partial page and seven exact states.
    CHECK(restored.size() == 40u);
    CHECK(cache.coordinator.Prober().ProbePromptPrefix(prefix).host.num_common_tokens == 4097);
}

// A hybrid prompt's one checkpoint sits at its end, so its GET holds every KV
// page under it: with four KV pages packed per Host parent, more blocks than
// the Host has parents. Credits counted in parents could never restore it.
TEST_CASE("StorageQueryTest.AHybridGetHoldsMoreBlocksThanTheHostHasParents") {
    // Twelve parents: the 32 KV blocks fill eight, the checkpoint takes one.
    constexpr std::int32_t kParents = 12;
    const auto specs = FullAndStates(128, 32, 1);
    QueryPrompt prompt(1024, 128);
    const auto prefix = prompt.Prefix(1024, false);
    // The store holds the prompt with the one checkpoint at its end.
    const auto stored = [&](const QueryCache& cache) {
        const StorageQuery boundary = cache.coordinator.Storage().SharedPrefixKeys(prefix, 256);
        CHECK(boundary.max_tokens == 1024);
        {
            INFO("32 KV blocks and the checkpoint");
            CHECK(boundary.keys.size() == 33u);
        }
        return boundary.keys;
    };
    {
        QueryCache parents_only(128, specs, kParents);
        {
            INFO("33 blocks exceed 12 credits");
            CHECK_FALSE(parents_only.storage.StartRead(prefix, stored(parents_only)));
        }
    }
    QueryCache blocks(128, specs, kParents, /*host_credits=*/kParents * 4);
    CHECK(blocks.Restore(prefix, stored(blocks)).size() == 33u);
    CHECK(blocks.coordinator.Prober().ProbePromptPrefix(prefix).host.num_common_tokens == 1024);
}

TEST_CASE("SharedPrefixPublicationTest.DependenciesIncludeLocalFullHistoryStateAndWindow") {
    auto specs = FullAndStates(4, 2, 2);
    specs.push_back({.attn_kind = AttnKind::kSlidingWindow,
                     .sliding_window = 4,
                     .cache_blocks_per_lcm_block = 2,
                     .block_granularity = 2});
    QueryCache cache(4, specs, 64);
    const QueryPrompt prompt(11, 4);
    const auto prefix = prompt.Prefix(11, true);
    const auto required = cache.coordinator.Storage().SharedPrefixKeys(prefix, 256);
    REQUIRE(required.max_tokens == 11);
    // Full: four full blocks + two tail blocks; two endpoint states;
    // window [8,11): two blocks under the tail hash.
    CHECK(required.keys.size() == 10u);
    cache.Warm(required.keys);
    cache.coordinator.Host().CacheHostTail(ContentHash{prompt.hashes.back()}, *prefix.tail);
    CHECK(cache.coordinator.Storage().MissingStorageKeys(prefix, 256).keys.empty());
    CHECK(cache.coordinator.Storage().SharedPrefixKeys(prefix, 256).keys == required.keys);
    CHECK(cache.coordinator.Storage().SharedPrefixKeys(prefix, 9).max_tokens == -1);
    for (const auto& key : required.keys) CHECK_FALSE(cache.storage.WasPublished(key));
}

TEST_CASE("SharedPrefixPublicationTest.RequestLocalHintsDiscoverRemoteTailsWithoutInventingHits") {
    QueryCache producer(4, FullAndStates(4, 2, 1), 32);
    QueryCache consumer(4, FullAndStates(4, 2, 1), 32);
    const QueryPrompt short_prompt(7, 4);
    const auto producer_prefix = short_prompt.Prefix(7, true);
    const auto objects = producer.coordinator.Storage().SharedPrefixKeys(producer_prefix, 256).keys;
    const CacheKey checkpoint{.group_id = 1, .content_hash = producer_prefix.tail->hash, .page_offset = 0};
    QueryPrompt long_prompt(13, 4);
    auto prefix = long_prompt.Prefix(12, false);
    CHECK_FALSE(Has(consumer.coordinator.Storage().MissingStorageKeys(prefix, 256).keys, checkpoint));
    const std::array<std::int32_t, 1> hints{7};
    prefix.shared_prefix_tokens = hints;
    const auto candidates = consumer.coordinator.Storage().MissingStorageKeys(prefix, 256);
    CHECK(Has(candidates.keys, checkpoint));
    CHECK(consumer.coordinator.Prober().ProbePromptPrefix(prefix).host.num_common_tokens == 0);
    std::vector<CacheKey> hits;
    for (const auto& key : candidates.keys)
        if (Has(objects, key)) hits.push_back(key);
    consumer.Restore(prefix, hits);
    CHECK(consumer.coordinator.Prober().ProbePromptPrefix(prefix).host.num_common_tokens == 7);
    CHECK(consumer.storage.WasPublished(checkpoint));

    QueryCache divergent(4, FullAndStates(4, 2, 1), 32);
    long_prompt.tokens[6] = 999;
    CHECK_FALSE(Has(divergent.coordinator.Storage().MissingStorageKeys(prefix, 256).keys, checkpoint));
}

TEST_CASE("SharedPrefixPublicationTest.RespectsRestrictedCheckpointGeometry") {
    auto specs = FullAndStates(4, 2, 1);
    specs.back().checkpoint_granularity = 4;
    QueryCache cache(4, specs, 16);
    const QueryPrompt prompt(11, 4);
    CHECK(cache.coordinator.Storage().SharedPrefixKeys(prompt.Prefix(11, true), 256).max_tokens == 0);
    CHECK(cache.coordinator.Storage().SharedPrefixKeys(prompt.Prefix(8, false), 256).max_tokens == 8);
}

TEST_CASE("SharedPrefixPublicationTest.RestrictedStateHintsSkipUnalignedCandidates") {
    for (const std::int32_t checkpoint_grain : {4, 8}) {
        INFO(checkpoint_grain);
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
        CHECK(query.max_tokens == 12 / checkpoint_grain * checkpoint_grain);
        CHECK(query.max_tokens == without_hints.max_tokens);
        CHECK(query.keys == without_hints.keys);
        CHECK(cache.coordinator.Prober().ProbePromptPrefix(prefix).host.num_common_tokens == 0);
        cache.Restore(prefix, query.keys);
        CHECK(cache.coordinator.Prober().ProbePromptPrefix(prefix).host.num_common_tokens == query.max_tokens);
    }
}

TEST_CASE("SharedPrefixPublicationTest.OnlySuccessfulRetiredPutsCreateReceiptsAndFlushClearsThem") {
    QueryCache cache(4, FullAndStates(4, 4, 0), 16);
    const QueryPrompt prompt(8, 4);
    const auto keys = cache.coordinator.Storage().SharedPrefixKeys(prompt.Prefix(8, false), 256).keys;
    cache.Warm(keys);
    cache.storage.QueueBackups(keys);
    cache.storage.StartBackups();
    const auto commands = cache.storage.TakeCommands();
    REQUIRE(commands.size() == 1u);
    const auto put = std::get<StoragePutOperation>(commands[0]);
    REQUIRE(put.keys.size() == 2u);
    CHECK_FALSE(cache.storage.WasPublished(keys[0]));
    cache.storage.Complete({put.op_id, {1, 0}, true, {0, 0}});
    CHECK(cache.storage.WasPublished(put.keys[0]));
    CHECK_FALSE(cache.storage.WasPublished(put.keys[1]));
    CHECK(cache.storage.NumHeldBlocks() == 0u);
    const auto epoch = cache.storage.PublicationEpoch();
    cache.storage.ClearMetadata();
    CHECK_FALSE(cache.storage.WasPublished(put.keys[0]));
    CHECK(cache.storage.PublicationEpoch() > epoch);

    cache.storage.QueueBackups(keys);
    cache.storage.StartBackups();
    const auto unretired = std::get<StoragePutOperation>(cache.storage.TakeCommands()[0]);
    cache.storage.Complete({unretired.op_id, {1, 1}, false, {0, 0}});
    CHECK_FALSE(cache.storage.WasPublished(keys[0]));
    CHECK_FALSE(cache.storage.WasPublished(keys[1]));
    CHECK(cache.storage.NumQuarantined() == 1u);
}

TEST_CASE("SharedPrefixPublicationTest.CancellingUndispatchedBackupsReleasesTheirHostReferences") {
    QueryCache cache(4, FullAndStates(4, 4, 0), 16);
    const QueryPrompt prompt(8, 4);
    const auto keys = cache.coordinator.Storage().SharedPrefixKeys(prompt.Prefix(8, false), 256).keys;
    cache.Warm(keys);
    cache.storage.QueueBackups(keys);
    cache.storage.StartBackups();
    REQUIRE(cache.storage.NumOperations() == 1u);
    REQUIRE(cache.storage.NumHeldBlocks() == keys.size());
    // Candidates that have not acquired references must be dropped too.
    cache.storage.QueueBackups(keys);
    REQUIRE(cache.storage.NumBackupCandidates() == keys.size());

    cache.storage.CancelBackups();
    cache.storage.CancelBackups();
    CHECK(cache.storage.TakeCommands().empty());
    CHECK_FALSE(cache.storage.HasPending());
    CHECK(cache.storage.NumHeldBlocks() == 0u);
    CHECK(cache.storage.NumBackupCandidates() == 0u);
    CHECK(cache.storage.NumPublishedKeys() == 0u);
    CHECK_NOTHROW(cache.storage.ClearMetadata());
}

TEST_CASE("SharedPrefixPublicationTest.CancellingDispatchedBackupsWaitsForRetirementAndDiscardsLateReceipts") {
    QueryCache cache(4, FullAndStates(4, 4, 0), 16);
    const QueryPrompt prompt(8, 4);
    const auto keys = cache.coordinator.Storage().SharedPrefixKeys(prompt.Prefix(8, false), 256).keys;
    cache.Warm(keys);
    cache.storage.QueueBackups(keys);
    cache.storage.StartBackups();
    const auto issued = cache.storage.TakeCommands();
    REQUIRE(issued.size() == 1u);
    const auto put = std::get<StoragePutOperation>(issued[0]);

    cache.storage.CancelBackups();
    cache.storage.CancelBackups();
    const auto cancel = cache.storage.TakeCommands();
    REQUIRE(cancel.size() == 1u);
    REQUIRE(std::holds_alternative<StorageCancelOperation>(cancel[0]));
    CHECK(std::get<StorageCancelOperation>(cancel[0]).op_id == put.op_id);
    CHECK(cache.storage.HasPending());
    CHECK(cache.storage.NumHeldBlocks() == keys.size());
    CHECK_THROWS_AS(cache.storage.ClearMetadata(), std::logic_error);

    cache.storage.Complete({put.op_id, {1, 1}, true, {0, 0}});
    CHECK_FALSE(cache.storage.HasPending());
    CHECK(cache.storage.NumHeldBlocks() == 0u);
    CHECK(cache.storage.NumPublishedKeys() == 0u);
    cache.storage.CancelBackups();
    CHECK(cache.storage.TakeCommands().empty());
    CHECK_NOTHROW(cache.storage.ClearMetadata());
}

TEST_CASE("SharedPrefixPublicationTest.CancellingBackupsDoesNotReleaseUnretiredSources") {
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

    CHECK(cache.storage.HasPending());
    CHECK(cache.storage.NumHeldBlocks() == keys.size());
    CHECK(cache.storage.NumQuarantined() == 1u);
    CHECK(cache.storage.NumPublishedKeys() == 0u);
    cache.storage.CancelBackups();
    CHECK(cache.storage.TakeCommands().empty());
    CHECK(cache.storage.NumHeldBlocks() == keys.size());
    CHECK_THROWS_AS(cache.storage.ClearMetadata(), std::logic_error);
}

TEST_CASE("SharedPrefixPublicationTest.CancellingBackupsLeavesQueriesAndReadsAttached") {
    QueryCache cache(4, FullAndStates(4, 4, 0), 16);
    const QueryPrompt prompt(8, 4);
    const auto prefix = prompt.Prefix(8, false);
    const auto keys = cache.coordinator.Storage().SharedPrefixKeys(prefix, 256).keys;
    auto query = cache.storage.StartQuery(keys, {4, 4});
    auto read = cache.storage.StartRead(prefix, keys);
    REQUIRE(query);
    REQUIRE(read);
    const auto issued = cache.storage.TakeCommands();
    REQUIRE(issued.size() == 2u);

    cache.storage.CancelBackups();
    cache.storage.CancelBackups();
    CHECK(cache.storage.TakeCommands().empty());
    CHECK(cache.storage.NumOperations() == 2u);
    CHECK(cache.storage.NumHeldBlocks() == keys.size());
    cache.storage.Complete({query.OperationId(), {1, 1}, true, {0, 0}});
    cache.storage.Complete({read.OperationId(), {1, 1}, true, {0, 0}});
    CHECK(cache.storage.NumPublishedKeys() == keys.size());
    query.reset();
    read.reset();
    CHECK_FALSE(cache.storage.HasPending());
    CHECK(cache.storage.NumHeldBlocks() == 0u);
}

TEST_CASE("SharedPrefixPublicationTest.DetachedOrUnretiredGetsCannotConfirmSharedObjects") {
    for (const bool detached : {false, true}) {
        QueryCache cache(4, FullAndStates(4, 4, 0), 16);
        const QueryPrompt prompt(4, 4);
        const auto prefix = prompt.Prefix(4, false);
        const auto keys = cache.coordinator.Storage().SharedPrefixKeys(prefix, 256).keys;
        auto lease = cache.storage.StartRead(prefix, keys);
        REQUIRE(lease);
        const auto operation = std::get<StorageGetOperation>(cache.storage.TakeCommands()[0]);
        if (detached) lease.reset();
        cache.storage.Complete({operation.op_id, {1}, detached, {0}});
        CHECK_FALSE(cache.storage.WasPublished(keys[0]));
    }
}

TEST_CASE("SharedPrefixPublicationTest.ReceiptMetadataRemainsBoundedAfterHostEviction") {
    QueryCache cache(4, FullAndStates(4, 4, 0), 8);
    const CacheKey oldest{.group_id = 0, .content_hash = ContentHash{"receipt-0"}, .page_offset = 0};
    for (int i = 0; i < 300; ++i) {
        const CacheKey key{
            .group_id = 0, .content_hash = ContentHash{"receipt-" + std::to_string(i)}, .page_offset = 0};
        cache.Warm(std::span{&key, 1});
        cache.storage.QueueBackups(std::span{&key, 1});
        cache.storage.StartBackups();
        const auto commands = cache.storage.TakeCommands();
        REQUIRE(commands.size() == 1u);
        const auto put = std::get<StoragePutOperation>(commands[0]);
        cache.storage.Complete({put.op_id, {1}, true, {0}});
        CHECK(cache.storage.NumPublishedKeys() <= 256u);
        CHECK(cache.storage.NumHeldBlocks() == 0u);
    }
    CHECK_FALSE(cache.storage.WasPublished(oldest));
    CHECK(cache.storage.NumPublishedKeys() == 256u);
}

TEST_CASE("SharedPrefixPublicationTest.SwaWithSinkRequiresSinkAndWindowBlocksInSharedPrefixKeys") {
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
    REQUIRE(query.max_tokens == 12);

    const CacheKey sink_key{.group_id = 1, .content_hash = ContentHash{prompt.hashes[0]}, .page_offset = 0};
    const CacheKey mid_key{.group_id = 1, .content_hash = ContentHash{prompt.hashes[1]}, .page_offset = 0};
    const CacheKey win_key0{.group_id = 1, .content_hash = ContentHash{prompt.hashes[2]}, .page_offset = 0};
    const CacheKey win_key1{.group_id = 1, .content_hash = ContentHash{prompt.hashes[2]}, .page_offset = 1};
    CHECK(Has(query.keys, sink_key));
    CHECK_FALSE(Has(query.keys, mid_key));
    CHECK(Has(query.keys, win_key0));
    CHECK(Has(query.keys, win_key1));
    CHECK(query.keys.size() == 6u);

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
    CHECK_FALSE(std::ranges::all_of(query.keys, [&](const auto& k) { return cache.storage.WasPublished(k); }));

    cache.storage.QueueBackups(std::span{&sink_key, 1});
    cache.storage.StartBackups();
    const auto put2 = std::get<StoragePutOperation>(cache.storage.TakeCommands()[0]);
    cache.storage.Complete({put2.op_id, {1}, true, {0}});
    CHECK(std::ranges::all_of(query.keys, [&](const auto& k) { return cache.storage.WasPublished(k); }));
}

TEST_CASE("StorageQueryTest.ReservationRetriesClearKeysTailAndWarmReferences") {
    QueryCache cache(4, FullAndStates(4, 4, 1), 64);
    QueryPrompt prompt(14, 4);
    const auto prefix = prompt.Prefix(14, true);
    const CacheKey warm{.group_id = 0, .content_hash = ContentHash{prompt.hashes[0]}};
    cache.Warm(std::span{&warm, 1});
    const auto query = cache.coordinator.Storage().MissingStorageKeys(prefix, 100);
    REQUIRE(query.max_tokens == 14);

    // The tail at 14 costs five references and the page at 12 costs four.
    // Three credits must select 8: one warm Full block, one new Full block,
    // and one State checkpoint. Rejected keys, tail metadata and pins must
    // not leak from either longer candidate into that reservation.
    auto reservation = cache.coordinator.Storage().ReserveStoragePrefix(prefix, query.keys, 3);
    const std::vector<CacheKey> expected{
        {.group_id = 0, .content_hash = ContentHash{prompt.hashes[1]}},
        {.group_id = 1, .content_hash = ContentHash{prompt.hashes[1]}},
    };
    CHECK(reservation.keys == expected);
    CHECK(reservation.blocks.size() == expected.size());
    CHECK_FALSE(reservation.tail);
    CHECK(reservation.tail_prior == ContentHash{});
    CHECK(cache.coordinator.Host().NumPinnedHostCachedBlocks() == 0);
}

TEST_CASE("StorageQueryTest.ReservationBudgetIncludesWarmReferencesAndPreservesWarmNoOp") {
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
    CHECK(cache.coordinator.Storage().ReserveStoragePrefix(prefix, remote, 3).keys.empty());
    CHECK(cache.coordinator.Host().NumPinnedHostCachedBlocks() == 0);
    {
        auto reservation = cache.coordinator.Storage().ReserveStoragePrefix(prefix, remote, 4);
        CHECK(reservation.keys == remote);
        CHECK(reservation.blocks.size() == 1u);
        CHECK(cache.coordinator.Host().NumPinnedHostCachedBlocks() == 0);
    }
    CHECK(cache.coordinator.Storage().ReserveStoragePrefix(prefix, remote, 0).keys.empty());
    CHECK(cache.coordinator.Host().NumPinnedHostCachedBlocks() == 0);
    cache.Warm(remote);
    const std::vector<CacheKey> shorter_remote{
        {.group_id = 1, .content_hash = ContentHash{prompt.hashes[0]}},
        {.group_id = 2, .content_hash = ContentHash{prompt.hashes[0]}},
    };
    // A wholly warm longer hit needs no read, even when its reference count
    // exceeds the quota. Do not turn it into an unnecessary shorter read.
    CHECK(cache.coordinator.Storage().ReserveStoragePrefix(prefix, shorter_remote, 3).keys.empty());
    CHECK(cache.coordinator.Host().NumPinnedHostCachedBlocks() == 0);
}

TEST_CASE("StorageQueryTest.PreparedQueryKeysRespectShorterBoundAndKeyBudget") {
    for (const bool warm_cache : {false, true}) {
        INFO(warm_cache);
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
                CHECK(reused.max_tokens == fresh.max_tokens);
                CHECK(reused.keys == fresh.keys);
                prompt.prepared_keys.reset();
            }
        }
    }
}

TEST_CASE("StorageQueryTest.PreparedReservationMatchesFreshKeysAcrossBudgets") {
    for (const bool warm_cache : {false, true}) {
        INFO(warm_cache);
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
            CHECK(reused.keys == fresh.keys);
            CHECK(reused.blocks.size() == fresh.blocks.size());
            CHECK(reused.tail_prior == fresh.tail_prior);
            REQUIRE(reused.tail.has_value() == fresh.tail.has_value());
            if (fresh.tail) {
                CHECK(reused.tail->tail_tokens == fresh.tail->tail_tokens);
                CHECK(reused.tail->hash == fresh.tail->hash);
            }
        }
    }
}

TEST_CASE("StorageQueryTest.PreparedReservationObservesCacheChanges") {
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
    REQUIRE(cache.coordinator.ClearCache());
    {
        auto reservation = cache.coordinator.Storage().ReserveStoragePrefix(prompt, remote, 3);
        CHECK(reservation.keys == remote);
    }
    cache.Warm(std::span{&first, 1});
    {
        auto reservation = cache.coordinator.Storage().ReserveStoragePrefix(prompt, remote, 3);
        CHECK(reservation.keys.size() == 2u);
        CHECK_FALSE(Has(reservation.keys, first));
    }
}

TEST_CASE("StorageQueryTest.FullHistoryWorkStaysLinearWithSpareOrInsufficientCredits") {
    constexpr std::int32_t grain = 128;
    auto specs = FullAndStates(grain, grain, 3);
    specs.push_back({.attn_kind = AttnKind::kSlidingWindow, .sliding_window = 4096, .block_granularity = grain});
    QueryCache cache(grain, specs, 32);
    const auto& storage = cache.coordinator.Storage();
    for (const std::int32_t pages : {512, 1024}) {
        QueryPrompt prompt(pages * grain, grain);
        const auto prefix = prompt.Prefix(pages * grain, false);
        CacheCoordinatorTestAccess::QueryStats stats;
        const auto plan = [&](std::size_t cap) {
            auto query = CacheCoordinatorTestAccess::MissingStorageKeysWithStats(storage, prefix, cap, stats);
            CHECK(stats.full_visits <= 2u * pages);
            CHECK(stats.key_visits <= 16u * pages);
            return query;
        };
        // The longest boundary needs 32 window blocks and three checkpoints.
        // Each shorter boundary adds one window block and three checkpoints.
        const auto cap = static_cast<std::size_t>(pages) + 35 + 4 * 16;
        const auto exact = plan(cap);
        REQUIRE(exact.keys.size() == cap);
        REQUIRE(exact.max_tokens == prefix.max_tokens);
        for (const std::size_t spare : {1u, 2u, 3u}) {
            const auto query = plan(cap + spare);
            CHECK(query.keys == exact.keys);
            CHECK(query.key_tokens == exact.key_tokens);
            CHECK(query.max_tokens == exact.max_tokens);
        }
        // Reject half the candidates before accepting the first one.
        const auto shorter = plan(static_cast<std::size_t>(pages) / 2 + 35);
        CHECK(shorter.max_tokens == pages / 2 * grain);
        CHECK(storage.ResumableStorageTokens(prefix, shorter.keys) == shorter.max_tokens);
    }
}

TEST_CASE("StorageQueryTest.WarmWindowAndSinkSkipTheGapWhenOneCheckpointFillsTheBudget") {
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kSlidingWindow, .sliding_window = 8, .sink_tokens = 4, .block_granularity = 4},
        {.attn_kind = AttnKind::kState, .block_granularity = 0}};
    for (const std::int32_t pages : {64, 1024}) {
        QueryCache cache(4, specs, 32);
        QueryPrompt prompt(pages * 4, 4);
        const auto prefix = prompt.Prefix(pages * 4, false);
        for (const auto page : {0, pages - 2, pages - 1}) {
            auto block = cache.device.AcquireBlock(0);
            const CacheKey key{.group_id = 0, .content_hash = ContentHash{prompt.hashes[page]}};
            cache.coordinator.CacheDeviceBlock(block, key, page, CacheBoundaryKind::kChunk, 1);
        }
        const auto& storage = cache.coordinator.Storage();
        CacheCoordinatorTestAccess::QueryStats stats;
        const auto query = CacheCoordinatorTestAccess::MissingStorageKeysWithStats(storage, prefix, 1, stats);
        const std::vector<CacheKey> expected{{.group_id = 1, .content_hash = ContentHash{prompt.hashes.back()}}};
        CHECK(query.keys == expected);
        CHECK(query.max_tokens == prefix.max_tokens);
        CHECK(storage.ResumableStorageTokens(prefix, query.keys) == prefix.max_tokens);
        CHECK(stats.key_visits <= 16u);
    }
}

TEST_CASE("StorageQueryTest.OverlappingWarmWindowsReuseDeviceHitsAcrossCheckpoints") {
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kSlidingWindow, .sliding_window = 512, .sink_tokens = 128, .block_granularity = 4},
        {.attn_kind = AttnKind::kState, .block_granularity = 0}};
    constexpr std::int32_t pages = 256;
    QueryCache cache(4, specs, pages);
    QueryPrompt prompt(pages * 4, 4);
    const auto prefix = prompt.Prefix(pages * 4, false);
    for (std::int32_t page = 0; page < pages; ++page) {
        auto block = cache.device.AcquireBlock(0);
        const CacheKey key{.group_id = 0, .content_hash = ContentHash{prompt.hashes[page]}};
        cache.coordinator.CacheDeviceBlock(block, key, page, CacheBoundaryKind::kChunk, 1);
    }
    // Every boundary needs just its checkpoint, including when the window
    // grows into the sink. Rescanning each entire window would be quadratic.
    const auto& storage = cache.coordinator.Storage();
    CacheCoordinatorTestAccess::QueryStats stats;
    const auto query = CacheCoordinatorTestAccess::MissingStorageKeysWithStats(storage, prefix, pages, stats);
    REQUIRE(query.keys.size() == static_cast<std::size_t>(pages));
    CHECK(storage.ResumableStorageTokens(prefix, query.keys) == prefix.max_tokens);
    CHECK(storage.ResumableStorageTokens(prefix, std::span{query.keys}.last(1)) == 4);
    CHECK(stats.key_visits <= 8u * pages);
}

TEST_CASE("StorageQueryTest.ASinkAndOverlappingWindowsShareOnlyTheirCoveredBlocks") {
    const std::vector<CacheGroupSpec> specs{{.attn_kind = AttnKind::kSlidingWindow,
                                             .sliding_window = 512,
                                             .sink_tokens = 128,
                                             .cache_blocks_per_lcm_block = 2,
                                             .block_granularity = 2},
                                            {.attn_kind = AttnKind::kState, .block_granularity = 0}};
    QueryCache cache(4, specs, 32);
    QueryPrompt prompt(1024, 4);
    const auto prefix = prompt.Prefix(1024, false);
    const auto& storage = cache.coordinator.Storage();
    // 64 sink blocks, 256 window blocks and a checkpoint. Two spare
    // credits cannot add two window blocks and a checkpoint. Once the
    // window reaches the sink, the shorter checkpoints can fit again only
    // if their other blocks are available.
    CacheCoordinatorTestAccess::QueryStats stats;
    const auto query = CacheCoordinatorTestAccess::MissingStorageKeysWithStats(storage, prefix, 323, stats);
    CHECK(stats.key_visits <= 16u * 512);
    CHECK(query.max_tokens == 1024);
    CHECK(storage.ResumableStorageTokens(prefix, query.keys) == 1024);
    REQUIRE(query.keys.size() == 323u);
    const auto shorter = std::span{query.keys}.first(64);
    std::vector<CacheKey> hits(shorter.begin(), shorter.end());
    hits.insert(hits.end(), query.keys.end() - 2, query.keys.end());
    CHECK(storage.ResumableStorageTokens(prefix, hits) == 128);
}

TEST_CASE("StorageQueryTest.AShorterWindowCanMoveTheHostSplitBelowSelectedDevicePages") {
    // Group id order differs from the match order (Full first).
    const std::vector<CacheGroupSpec> specs{
        {.attn_kind = AttnKind::kState, .block_granularity = 0},
        {.attn_kind = AttnKind::kSlidingWindow, .sliding_window = 4, .block_granularity = 4},
        {.attn_kind = AttnKind::kFull, .block_granularity = 4}};
    QueryCache cache(4, specs, 64);
    QueryPrompt prompt(17, 4);
    const auto prefix = prompt.Prefix(17, true);
    const auto page_key = [&](std::uint32_t group, std::int32_t page) {
        return CacheKey{.group_id = group, .content_hash = ContentHash{prompt.hashes[page]}};
    };
    const auto device = [&](std::uint32_t group, std::int32_t page) {
        auto block = cache.device.AcquireBlock(group);
        cache.coordinator.CacheDeviceBlock(block, page_key(group, page), page, CacheBoundaryKind::kEndpoint, 1);
    };
    for (std::int32_t page = 0; page < 4; ++page) device(2, page);
    device(1, 3);
    device(0, 1);
    cache.Warm(std::array{page_key(1, 1)});

    // T=17 takes the tail, T=16 one State. T=12 needs three keys.
    // T=8 has State on Device and its window on Host, moving the split to
    // T=4. Its Full block must come from Host despite the Device copy.
    const auto& storage = cache.coordinator.Storage();
    const auto query = storage.MissingStorageKeys(prefix, 5);
    const std::vector<CacheKey> expected{{.group_id = 0, .content_hash = prefix.tail->hash},
                                         {.group_id = 1, .content_hash = prefix.tail->hash},
                                         {.group_id = 2, .content_hash = prefix.tail->hash},
                                         page_key(0, 3),
                                         page_key(2, 1)};
    CHECK(query.keys == expected);
    CHECK(query.key_tokens == (std::vector<std::int32_t>{1, 1, 1, 4, 4}));
    CHECK(query.max_tokens == 17);
    CHECK(storage.ResumableStorageTokens(prefix, query.keys) == 17);
    const std::vector fallback{page_key(2, 1)};
    CHECK(storage.ResumableStorageTokens(prefix, fallback) == 8);
    CHECK(cache.Restore(prefix, fallback) == fallback);
    CHECK(cache.coordinator.Prober().ProbePromptPrefix(prefix).host.num_common_tokens == 8);
}

TEST_CASE("StorageQueryTest.RepeatedKeysUseOneCreditEvenWhenTheLastPageDropsOut") {
    QueryCache cache(4, FullAndStates(4, 4, 1), 32);
    // Dropping the last occurrence of "a" cannot free the first one's credit.
    const std::array<std::string, 5> hashes{"a", "b", "a", "c", "a"};
    const PromptPrefix prefix{.prefix_hashes = hashes, .max_tokens = 20};
    const auto query = cache.coordinator.Storage().MissingStorageKeys(prefix, 3);
    const std::vector<CacheKey> expected{{.group_id = 0, .content_hash = ContentHash{"a"}},
                                         {.group_id = 0, .content_hash = ContentHash{"b"}},
                                         {.group_id = 1, .content_hash = ContentHash{"a"}}};
    CHECK(query.keys == expected);
    CHECK(query.max_tokens == 12);
}

TEST_CASE("StorageQueryTest.LargePageAndUnboundedKeyBudgetKeepTokenCountsInRange") {
    constexpr auto grain = std::numeric_limits<std::int32_t>::max() / 2;
    QueryCache cache(grain, FullAndStates(grain, grain, 1), 16);
    const std::array<std::string, 2> hashes{"first", "second"};
    const PromptPrefix prefix{.prefix_hashes = hashes, .max_tokens = 2 * grain};
    const auto query = cache.coordinator.Storage().MissingStorageKeys(prefix, std::numeric_limits<std::size_t>::max());
    CHECK(query.max_tokens == 2 * grain);
    CHECK(query.key_tokens == std::vector<std::int32_t>(4, grain));
}

TEST_CASE("StorageQueryTest.MissingHighestStateFallsBackToTheNextCompleteCheckpoint") {
    QueryCache cache(4, FullAndStates(4, 4, 1), 64);
    QueryPrompt prompt(11, 4);
    const auto prefix = prompt.Prefix(11, true);
    const auto query = cache.coordinator.Storage().MissingStorageKeys(prefix, 5);
    REQUIRE(query.max_tokens == 11);
    REQUIRE(Has(query.keys, {.group_id = 1, .content_hash = prefix.tail->hash}));
    REQUIRE(Has(query.keys, {.group_id = 1, .content_hash = ContentHash{prompt.hashes[1]}}));
    std::vector<CacheKey> hits;
    for (const auto& key : query.keys) {
        if (key.group_id != 1 || key.content_hash != prefix.tail->hash) hits.push_back(key);
    }
    const auto restored = cache.Restore(prefix, hits);
    CHECK(restored.size() == 3u);
    CHECK(cache.coordinator.Prober().ProbePromptPrefix(prefix).host.num_common_tokens == 8);
}

TEST_CASE("StorageQueryTest.OversizedHighestCandidateStillAllowsACompleteLowerBoundary") {
    QueryCache cache(4, FullAndStates(4, 4, 1), 64);
    QueryPrompt prompt(11, 4);
    const auto prefix = prompt.Prefix(11, true);
    const auto query = cache.coordinator.Storage().MissingStorageKeys(prefix, 3);
    // T=11 needs four objects; T=8 fits exactly, without the T=4 state.
    CHECK(query.max_tokens == 8);
    CHECK(query.keys.size() == 3u);
    CHECK(Has(query.keys, {.group_id = 1, .content_hash = ContentHash{prompt.hashes[1]}}));
    CHECK_FALSE(Has(query.keys, {.group_id = 1, .content_hash = ContentHash{prompt.hashes[0]}}));
    CHECK_FALSE(Has(query.keys, {.group_id = 1, .content_hash = prefix.tail->hash}));
    cache.Restore(prefix, query.keys);
    CHECK(cache.coordinator.Prober().ProbePromptPrefix(prefix).host.num_common_tokens == 8);
}

// The query under the Host-suffix rule (a hit is a Device KV prefix plus a Host
// suffix): the Device holds the KV of h0-h2 but no checkpoint, so the cheapest
// complete restore at 12 is its three checkpoints alone -- never the KV the
// Device already has. (Asking from page 0, every boundary would cost its pages
// too and none would fit three keys.)
TEST_CASE("StorageQueryTest.ADeviceKvPrefixQueriesOnlyTheMissingCheckpoint") {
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
    CHECK(query.max_tokens == 12);
    const std::vector<CacheKey> checkpoints{{.group_id = 1, .content_hash = ContentHash{prompt.hashes[2]}},
                                            {.group_id = 2, .content_hash = ContentHash{prompt.hashes[2]}},
                                            {.group_id = 3, .content_hash = ContentHash{prompt.hashes[2]}}};
    CHECK(query.keys == checkpoints);
    CHECK(cache.Restore(prefix, query.keys) == checkpoints);
    const auto probe = cache.coordinator.Prober().ProbePromptPrefix(prefix);
    CHECK(probe.device.full_page_tokens == 12);
    CHECK(probe.host.num_common_tokens == 12);
}

// The reservation fetches only the Host suffix above the Device's KV: with
// the Device holding h0-h2 and L3 h3, h4 and the checkpoints at 20, exactly
// those five keys, none of the Device's pages.
TEST_CASE("StorageQueryTest.ADeviceKvPrefixReservesOnlyItsHostSuffix") {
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
    CHECK(reservation.keys == hits);
    CHECK(reservation.blocks.size() == 5u);
    CHECK_FALSE(reservation.tail);
}

// A shorter checkpoint under longer Device KV, in a reservation: the Device's
// KV reaches 16 and L3 holds only the checkpoints at 8, so the restore resumes
// at 8 under the Device's KV and fetches just those three.
TEST_CASE("StorageQueryTest.AReservationResumesBelowTheDeviceKvCoverage") {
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
    CHECK(cache.Restore(prefix, hits) == hits);
    const auto probe = cache.coordinator.Prober().ProbePromptPrefix(prefix);
    CHECK(probe.device.kv_tokens == 16);
    CHECK(probe.device.full_page_tokens == 8);
    CHECK(probe.host.num_common_tokens == 8);
}

class StorageQueryWindowTest : public scheduler_test::Fixture, public scheduler_test::Parameter<std::int32_t> {};

const auto kStorageQueryWindowTestCases =
    scheduler_test::NumberedCases<StorageQueryWindowTest::ParamType>(std::array{4, 8});

PARAMETERIZED_TEST_CASE(StorageQueryWindowTest, AShorterCheckpointQueriesItsOwnSlidingWindow, "WindowSizes") {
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
    REQUIRE(query.max_tokens == 11);
    REQUIRE(Has(query.keys, {.group_id = 1, .content_hash = prefix.tail->hash}));
    REQUIRE(Has(query.keys, {.group_id = 1, .content_hash = ContentHash{prompt.hashes[1]}}));
    REQUIRE(Has(query.keys, {.group_id = 0, .content_hash = ContentHash{prompt.hashes[1]}, .page_offset = 0}));
    std::vector<CacheKey> hits;
    for (const auto& key : query.keys) {
        if (key.group_id != 1 || key.content_hash != prefix.tail->hash) hits.push_back(key);
    }
    cache.Restore(prefix, hits);
    CHECK(cache.coordinator.Prober().ProbePromptPrefix(prefix).host.num_common_tokens == 8);
}

TEST_CASE("StorageQueryTest.AnOversizedMiddleFallbackDoesNotHideASmallerCompleteOne") {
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
    REQUIRE(query.max_tokens == 11);
    REQUIRE(query.keys.size() == 5u);
    CHECK_FALSE(Has(query.keys, {.group_id = 1, .content_hash = ContentHash{prompt.hashes[1]}}));
    CHECK_FALSE(Has(query.keys, {.group_id = 0, .content_hash = ContentHash{prompt.hashes[1]}, .page_offset = 0}));
    CHECK_FALSE(Has(query.keys, {.group_id = 0, .content_hash = ContentHash{prompt.hashes[1]}, .page_offset = 1}));
    CHECK(Has(query.keys, {.group_id = 1, .content_hash = ContentHash{prompt.hashes[0]}}));
    std::vector<CacheKey> hits;
    for (const auto& key : query.keys) {
        if (key.group_id != 1 || key.content_hash != prefix.tail->hash) hits.push_back(key);
    }
    const auto restored = cache.Restore(prefix, hits);
    CHECK(restored.size() == 2u);
    CHECK(cache.coordinator.Prober().ProbePromptPrefix(prefix).host.num_common_tokens == 4);
}

TEST_CASE("StorageQueryTest.EvictedWarmObjectsCannotBeAssumedPresentByTheReadReservation") {
    QueryCache cache(4, FullAndStates(4, 2, 0), 64);
    QueryPrompt prompt(8, 4);
    const std::vector<CacheKey> warm{{.group_id = 0, .content_hash = ContentHash{prompt.hashes[0]}, .page_offset = 0},
                                     {.group_id = 0, .content_hash = ContentHash{prompt.hashes[0]}, .page_offset = 1}};
    cache.Warm(warm);
    const auto prefix = prompt.Prefix(8, false);
    const auto query = cache.coordinator.Storage().MissingStorageKeys(prefix, 2);
    REQUIRE(query.max_tokens == 8);
    REQUIRE(query.keys.size() == 2u);
    for (const auto& key : warm) {
        auto block = cache.coordinator.Store().AcquireHostCachedBlock(key);
        REQUIRE(block);
        const auto location = block->Location();
        block.reset();
        REQUIRE(cache.coordinator.GroupPrefixIndex(0).Evict(cache.host, location));
    }
    CHECK(cache.coordinator.Prober().ProbePromptPrefix(prefix).host.num_common_tokens == 0);
    const auto reservation = cache.coordinator.Storage().ReserveStoragePrefix(prefix, query.keys, 64);
    CHECK(reservation.keys.empty());
    CHECK(reservation.blocks.empty());
    CHECK(cache.device.NumEmptyLcmBlocks() == 64);
}

TEST_CASE("StorageQueryTest.APartialHostBoundaryUsesAlignedQueryFloorAndDeviceReservationFloor") {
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
    REQUIRE(local.host.num_common_tokens == 7);
    REQUIRE(local.host.full_page_tokens == 4);
    REQUIRE(local.device.num_common_tokens == 0);
    const auto query = cache.coordinator.Storage().MissingStorageKeys(prefix, 5);
    REQUIRE(query.max_tokens == 11);
    REQUIRE(query.keys.size() == 5u);
    CHECK(Has(query.keys, {.group_id = 0, .content_hash = ContentHash{prompt.hashes[1]}, .page_offset = 0}));
    CHECK(Has(query.keys, {.group_id = 0, .content_hash = ContentHash{prompt.hashes[1]}, .page_offset = 1}));
    const auto reservation = cache.coordinator.Storage().ReserveStoragePrefix(prefix, query.keys, 64);
    CHECK(reservation.keys.size() == 5u);
    CHECK(cache.coordinator.Host().NumPinnedHostCachedBlocks() == 0);
    CHECK(cache.coordinator.Prober().ProbePromptPrefix(prefix).host.num_common_tokens == 7);
}

TEST_CASE("StorageQuerySwaFloorTest.QuerySkipsBelowHostFloorAndWarmPinsEndWithReservation") {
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
    REQUIRE(local.host.num_common_tokens == 7);
    REQUIRE(local.host.full_page_tokens == 4);
    REQUIRE(local.device.num_common_tokens == 0);
    REQUIRE(local.device.full_page_tokens == 0);
    const auto pool_facts = [](const BlockPool& pool) {
        return std::array{pool.NumEmptyLcmBlocks(), pool.NumFreeSlots(0), pool.NumFreeSlots(1), pool.NumFreeSlots(2)};
    };
    const auto device_before = pool_facts(cache.device);
    const auto host_before = pool_facts(cache.host);
    const auto cached_before = cache.coordinator.Host().NumHostCachedBlocks();
    const auto pinned_before = cache.coordinator.Host().NumPinnedHostCachedBlocks();
    const auto query = cache.coordinator.Storage().MissingStorageKeys(prefix, 7);
    CHECK(pool_facts(cache.device) == device_before);
    CHECK(pool_facts(cache.host) == host_before);
    CHECK(cache.coordinator.Host().NumHostCachedBlocks() == cached_before);
    CHECK(cache.coordinator.Host().NumPinnedHostCachedBlocks() == pinned_before);
    REQUIRE(query.max_tokens == 9);
    REQUIRE(query.keys.size() == 7u);
    const std::vector<CacheKey> expected_query{
        {.group_id = 0, .content_hash = ContentHash{prompt.hashes[1]}, .page_offset = 0},
        {.group_id = 0, .content_hash = ContentHash{prompt.hashes[1]}, .page_offset = 1},
        {.group_id = 0, .content_hash = prefix.tail->hash, .page_offset = 0},
        {.group_id = 1, .content_hash = prefix.tail->hash},
        {.group_id = 2, .content_hash = ContentHash{prompt.hashes[1]}, .page_offset = 0},
        {.group_id = 2, .content_hash = ContentHash{prompt.hashes[1]}, .page_offset = 1},
        {.group_id = 2, .content_hash = prefix.tail->hash, .page_offset = 0}};
    for (const auto& key : expected_query) CHECK(Has(query.keys, key));
    CHECK_FALSE(Has(query.keys, {.group_id = 2, .content_hash = ContentHash{prompt.hashes[0]}, .page_offset = 0}));
    CHECK_FALSE(Has(query.keys, {.group_id = 2, .content_hash = ContentHash{prompt.hashes[0]}, .page_offset = 1}));

    const auto reservation = cache.coordinator.Storage().ReserveStoragePrefix(prefix, query.keys, 64);
    CHECK(pool_facts(cache.device) == device_before);
    REQUIRE(reservation.keys.size() == 7u);
    REQUIRE(reservation.blocks.size() == 7u);
    CHECK(cache.coordinator.Host().NumPinnedHostCachedBlocks() == pinned_before);
    const std::vector<CacheKey> expected_warm{
        {.group_id = 0, .content_hash = ContentHash{prompt.hashes[0]}, .page_offset = 0},
        {.group_id = 0, .content_hash = ContentHash{prompt.hashes[0]}, .page_offset = 1},
        // T=9, W=8 needs [2, 9): this block is below Query's F=4.
        {.group_id = 2, .content_hash = ContentHash{prompt.hashes[0]}, .page_offset = 1}};
    for (const auto& key : expected_warm) {
        CHECK(cache.coordinator.Host().ContainsHostCachedBlock(key));
    }
    for (const auto& key : expected_query) CHECK(Has(reservation.keys, key));
    // Reserving unfilled destinations is not Host publication.
    CHECK(cache.coordinator.Prober().ProbePromptPrefix(prefix).host.num_common_tokens == 7);
}

enum class WarmReadStage { kRunning, kReady, kDetached, kQuarantined, kDetachBeforeQuarantine };

class StorageWarmLifetimeTest : public scheduler_test::Fixture,
                                public scheduler_test::Parameter<std::tuple<std::uint32_t, WarmReadStage>> {};

const auto kStorageWarmLifetimeTestCases = scheduler_test::NumberedCases<StorageWarmLifetimeTest::ParamType>(
    std::array{std::tuple{0u, WarmReadStage::kRunning}, std::tuple{0u, WarmReadStage::kReady},
               std::tuple{0u, WarmReadStage::kDetached}, std::tuple{0u, WarmReadStage::kQuarantined},
               std::tuple{0u, WarmReadStage::kDetachBeforeQuarantine}, std::tuple{1u, WarmReadStage::kRunning},
               std::tuple{1u, WarmReadStage::kReady}, std::tuple{1u, WarmReadStage::kDetached},
               std::tuple{1u, WarmReadStage::kQuarantined}, std::tuple{1u, WarmReadStage::kDetachBeforeQuarantine},
               std::tuple{2u, WarmReadStage::kRunning}, std::tuple{2u, WarmReadStage::kReady},
               std::tuple{2u, WarmReadStage::kDetached}, std::tuple{2u, WarmReadStage::kQuarantined},
               std::tuple{2u, WarmReadStage::kDetachBeforeQuarantine}});

PARAMETERIZED_TEST_CASE(StorageWarmLifetimeTest, ExistingDependenciesRemainEvictableAcrossTheGetLifetime,
                        "FullStateAndWindow") {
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
    REQUIRE(read);
    const auto id = read.OperationId();
    const auto commands = cache.storage.TakeCommands();
    REQUIRE(commands.size() == 1u);
    const auto op = std::get<StorageGetOperation>(commands[0]);
    CHECK(cache.storage.NumHeldBlocks() == op.keys.size());
    const auto [group, stage] = GetParam();
    const auto complete = [&](bool retired) {
        cache.storage.Complete(cache::StorageDone{id, std::vector<std::uint8_t>(op.keys.size(), 1), retired,
                                                  std::vector<std::uint8_t>(op.keys.size(), 0)});
    };
    if (stage == WarmReadStage::kReady) {
        complete(true);
        REQUIRE(cache.coordinator.Prober().ProbePromptPrefix(prefix).host.num_common_tokens == 8);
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
    REQUIRE(block);
    const auto location = block->Location();
    block.reset();
    REQUIRE(cache.coordinator.GroupPrefixIndex(group).Evict(cache.host, location));
    if (stage == WarmReadStage::kRunning || stage == WarmReadStage::kDetached) complete(true);
    CHECK(cache.coordinator.Prober().ProbePromptPrefix(prefix).host.num_common_tokens < 8);
    if (stage == WarmReadStage::kDetached) {
        CHECK_FALSE(cache.storage.HasPending());
        CHECK(cache.storage.NumHeldBlocks() == 0u);
    } else {
        CHECK(cache.storage.NumHeldBlocks() == op.keys.size());
    }
    if (stage == WarmReadStage::kQuarantined || stage == WarmReadStage::kDetachBeforeQuarantine) {
        CHECK(cache.storage.NumQuarantined() == 1u);
        CHECK_FALSE(cache.storage.CanStart());
    }
}

}  // namespace
}  // namespace tokenspeed::test
