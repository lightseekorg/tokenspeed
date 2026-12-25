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

#include <array>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "cache/core/block_pool.h"
#include "cache/prefix/prefix_hasher.h"
#include "cache/tier/peer_exports.h"
#include "cache_test_access.h"
#include "unit_test_helper.h"

namespace tokenspeed::test {
namespace {

constexpr std::int32_t kP = 4;
constexpr std::uint32_t kFull = 0;
constexpr std::uint32_t kState = 1;

PeerConfig Config() {
    return PeerConfig{.name = "holder",
                      .incarnation = 1,
                      .max_leases = 2,
                      .lookup_timeout_us = 100,
                      .min_fetch_tokens = kP,
                      .landing_tier = PeerLandingTier::kDevice,
                      .max_host_landing_bytes = 0,
                      .host_ready_timeout_us = 0};
}

std::vector<std::string> PageHashes(const std::vector<std::int32_t>& tokens) {
    std::vector<std::span<const std::int32_t>> pages;
    for (std::size_t page = 0; page + kP <= tokens.size(); page += kP) {
        pages.emplace_back(tokens.data() + page, static_cast<std::size_t>(kP));
    }
    return ComputePrefixHashes(pages, "");
}

cache::PeerLookup Lookup(std::uint64_t id, const std::vector<std::int32_t>& tokens, std::int32_t max_tokens) {
    const std::vector<std::int32_t> prefix(tokens.begin(), tokens.begin() + max_tokens);
    std::vector<std::string> hashes = PageHashes(prefix);
    return cache::PeerLookup{
        .lease = {.reader = "reader", .id = id}, .prefix_hashes = hashes, .tokens = prefix, .max_tokens = max_tokens};
}

// A holder with one KV group and one State group, the Host as large as the
// Device, under the write-back policy.
class PeerExportsTest : public ::testing::Test {
protected:
    static constexpr std::array kSpecs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = kP},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };

    // Admits a request over `tokens`, a whole number of pages, and publishes
    // them on the Device with the State group's checkpoint at the end.
    void Publish(const std::vector<std::int32_t>& tokens) {
        const auto num_tokens = static_cast<std::int32_t>(tokens.size());
        std::vector<BlockTable> tables(2);
        const std::array demands{
            GroupDemand{.table = &tables[kFull], .extent = DenseGrowth{num_tokens}},
            GroupDemand{.table = &tables[kState], .extent = StateStep{StateStep::Kind::kRotate}},
        };
        const AdmissionOutcome outcome =
            coordinator_.Admit(coordinator_.Prober().ProbePrefix({}), demands, RequestProgress{}, /*copy_in_blocks=*/{},
                               /*copy_in_point=*/std::nullopt, /*request_access_epoch=*/std::nullopt,
                               /*session_id=*/{}, /*cache_group_id=*/{});
        const auto* admitted = std::get_if<AdmissionResult>(&outcome);
        ASSERT_NE(admitted, nullptr);
        const std::vector<std::string> hashes = PageHashes(tokens);
        coordinator_.CacheCompletedBlocks(
            tables,
            RequestProgress{.completed_pages = CompletedPages{.tokens = tokens,
                                                              .prefix_hashes = hashes,
                                                              .first_new_prefix_page = 0,
                                                              .publish_state = true,
                                                              .boundary_kind = CacheBoundaryKind::kEndpoint},
                            .num_computed_tokens = num_tokens},
            admitted->access_epoch);
        coordinator_.Free(tables);
    }

    PeerAnswer LookUp(const cache::PeerLookup& lookup) {
        return PeerExports::AnswerLookup(coordinator_, lookup, /*include_disk=*/true);
    }

    std::int32_t DeviceBlockId(std::uint32_t group, const std::string& hash) const {
        const CacheBlockRef block = coordinator_.GroupPrefixIndex(static_cast<std::int32_t>(group))
                                        .Find(device_, CacheKey{.group_id = group, .content_hash = ContentHash{hash}});
        return block ? coordinator_.Allocator(static_cast<std::int32_t>(group)).ResolveCacheBlockId(*block) : -1;
    }

    BlockPool device_{32, {4, 1}};
    BlockPool host_{32, {4, 1}};
    CacheCoordinator coordinator_ = MakeCoordinator(
        kSpecs, kP, device_, /*enable_l3_storage=*/false, &host_, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true,
        /*checkpoint_retention_requests=*/0);
    // Declared after the coordinator, so its pins go first.
    PeerExports exports_{Config()};
};

TEST_F(PeerExportsTest, ALookupIsAnsweredWithItsPagesAtTheirSlotsWithoutHoldingThem) {
    const std::vector<std::int32_t> tokens = MakeTokens(3 * kP);
    Publish({tokens.begin(), tokens.begin() + 2 * kP});
    const std::vector<std::string> hashes = PageHashes(tokens);

    const PeerAnswer answer = PeerExports::AnswerLookup(coordinator_, Lookup(1, tokens, 3 * kP), /*include_disk=*/true);
    EXPECT_EQ(answer.num_tokens, 2 * kP);
    EXPECT_EQ(
        answer.pages,
        (std::vector<PeerPage>{
            {.group_id = kFull, .slot = 0, .tier = CacheTier::kDevice, .block_id = DeviceBlockId(kFull, hashes[0])},
            {.group_id = kFull, .slot = 1, .tier = CacheTier::kDevice, .block_id = DeviceBlockId(kFull, hashes[1])},
            {.group_id = kState,
             .slot = kPeerStateSlot,
             .tier = CacheTier::kDevice,
             .block_id = DeviceBlockId(kState, hashes[1])},
        }));
    EXPECT_TRUE(coordinator_.ClearCache());
}

TEST_F(PeerExportsTest, APinHoldsExactlyTheAnsweredPagesUntilTheRelease) {
    const std::vector<std::int32_t> tokens = MakeTokens(2 * kP);
    Publish(tokens);
    const auto checkpoint = Lookup(1, tokens, 2 * kP);
    const PeerAnswer answer = LookUp(checkpoint);
    ASSERT_TRUE(exports_.Pin(coordinator_, checkpoint, answer));
    EXPECT_EQ(exports_.NumPinnedBlocks(), 3u);
    EXPECT_FALSE(coordinator_.ClearCache()) << "the pin holds the blocks";

    exports_.Release(answer.lease);
    EXPECT_TRUE(coordinator_.ClearCache());
}

TEST_F(PeerExportsTest, APinOfPagesThatChangedHoldsNothing) {
    const std::vector<std::int32_t> tokens = MakeTokens(2 * kP);
    Publish(tokens);
    const auto checkpoint = Lookup(1, tokens, 2 * kP);
    PeerAnswer answer = LookUp(checkpoint);
    ASSERT_FALSE(answer.pages.empty());
    answer.pages.back().block_id += 1;  // not what the cache holds
    EXPECT_FALSE(exports_.Pin(coordinator_, checkpoint, answer));
    EXPECT_TRUE(coordinator_.ClearCache());
}

TEST_F(PeerExportsTest, OnlyTheExactOfferedCheckpointCanPin) {
    const auto tokens = MakeTokens(2 * kP);
    Publish(tokens);
    const auto checkpoint = Lookup(1, tokens, 2 * kP);
    const auto answer = LookUp(checkpoint);
    ASSERT_EQ(answer.num_tokens, 2 * kP);

    auto truncated = checkpoint;
    truncated.tokens.pop_back();
    EXPECT_EQ(LookUp(truncated).num_tokens, 0);
    EXPECT_FALSE(exports_.Pin(coordinator_, truncated, answer));
    auto missing_hash = checkpoint;
    missing_hash.prefix_hashes.pop_back();
    EXPECT_EQ(LookUp(missing_hash).num_tokens, 0);
    EXPECT_FALSE(exports_.Pin(coordinator_, missing_hash, answer));
    auto different_lease = checkpoint;
    ++different_lease.lease.id;
    EXPECT_FALSE(exports_.Pin(coordinator_, different_lease, answer));
    EXPECT_EQ(exports_.NumLeases(), 0u);
    EXPECT_EQ(exports_.NumPinnedBlocks(), 0u);
    EXPECT_TRUE(exports_.Pin(coordinator_, checkpoint, answer));
    exports_.Release(answer.lease);
}

// A holder with one KV group: the Device holds the prompt's first page, the
// Host its second, which a pin exports after the Device's hits.
TEST(PeerExportsHostTest, AHostSuffixIsExportedAfterTheDevicesHits) {
    static constexpr std::array kSpecs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = kP},
    };
    BlockPool device{8, {4}};
    BlockPool host{8, {4}};
    CacheCoordinator coordinator = MakeCoordinator(kSpecs, kP, device, /*enable_l3_storage=*/false, &host,
                                                   /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
                                                   /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true,
                                                   /*checkpoint_retention_requests=*/0);
    PeerExports exports{Config()};
    const std::vector<std::int32_t> tokens = MakeTokens(2 * kP);
    const std::vector<std::string> hashes = PageHashes(tokens);

    std::vector<BlockTable> tables(1);
    ASSERT_TRUE(AdmitForTest(coordinator, tables, GroupDemand{.extent = DenseGrowth{kP}}));
    const std::vector<std::int32_t> first_page(tokens.begin(), tokens.begin() + kP);
    coordinator.CacheCompletedBlocks(
        tables,
        RequestProgress{.completed_pages = CompletedPages{.tokens = first_page,
                                                          .prefix_hashes = std::span{hashes}.first(1),
                                                          .first_new_prefix_page = 0},
                        .num_computed_tokens = kP},
        /*access_epoch=*/1);
    coordinator.Free(tables);
    const std::array groups{kFull};
    const std::array buckets{0};
    CacheBlockRef host_block = std::move(coordinator.Host().AcquireHostBlocks(groups, buckets).blocks.front());
    ASSERT_TRUE(host_block);
    const std::int32_t host_block_id = coordinator.Allocator(0).ResolveCacheBlockId(*host_block);
    coordinator.Host().CacheHostBlock(host_block, CacheKey{.group_id = kFull, .content_hash = ContentHash{hashes[1]}},
                                      std::nullopt);
    host_block.reset();

    const PeerAnswer answer = PeerExports::AnswerLookup(coordinator, Lookup(1, tokens, 2 * kP), /*include_disk=*/true);
    ASSERT_EQ(answer.num_tokens, 2 * kP);
    ASSERT_EQ(answer.pages.size(), 2u);
    EXPECT_EQ(answer.pages[0].slot, 0);
    EXPECT_EQ(answer.pages[0].tier, CacheTier::kDevice);
    EXPECT_EQ(answer.pages[1],
              (PeerPage{.group_id = kFull, .slot = 1, .tier = CacheTier::kHost, .block_id = host_block_id}));
    // The pin acquires the same pages the answer listed.
    ASSERT_TRUE(exports.Pin(coordinator, Lookup(1, tokens, 2 * kP), answer));
    exports.Release(answer.lease);
}

TEST(PeerConfigTest, EveryLimitMustBePositiveAndTheNameSet) {
    EXPECT_NO_THROW(Config().Validate());
    PeerConfig unnamed = Config();
    unnamed.name.clear();
    EXPECT_THROW(unnamed.Validate(), std::invalid_argument);
    PeerConfig no_leases = Config();
    no_leases.max_leases = 0;
    EXPECT_THROW(no_leases.Validate(), std::invalid_argument);
    PeerConfig no_timeout = Config();
    no_timeout.lookup_timeout_us = 0;
    EXPECT_THROW(no_timeout.Validate(), std::invalid_argument);
    PeerConfig no_minimum = Config();
    no_minimum.min_fetch_tokens = 0;
    EXPECT_THROW(no_minimum.Validate(), std::invalid_argument);
}

TEST(PeerConfigTest, TheIncarnationIsANonzero32BitValue) {
    PeerConfig widest = Config();
    widest.incarnation = std::numeric_limits<std::uint32_t>::max();
    EXPECT_NO_THROW(widest.Validate());
    PeerConfig wider = Config();
    wider.incarnation = std::uint64_t{1} << 32;
    EXPECT_THROW(wider.Validate(), std::invalid_argument) << "its high bits would not reach the lease ids";
    PeerConfig unset = Config();
    unset.incarnation = 0;
    EXPECT_THROW(unset.Validate(), std::invalid_argument);
}

}  // namespace
}  // namespace tokenspeed::test
