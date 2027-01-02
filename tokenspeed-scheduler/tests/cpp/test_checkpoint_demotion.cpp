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

// Superseded checkpoint demotion
// (SchedulerConfig::demote_superseded_state_checkpoints): a finish that
// publishes an in-forward State checkpoint demotes the one its conversation
// published two turns back -- the prefix index's dating, the checkpoint
// lineage, the coordinator's keys, write-back drops and Host placement, and
// whole P- and fused-role conversations.

#include "scheduler_test.h"

#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cache/core/block_pool.h"
#include "cache/prefix/prefix_hasher.h"
#include "cache/prefix/prefix_index.h"
#include "cache/tier/transfer_manager.h"
#include "cache_test_access.h"
#include "integration_test_helper.h"
#include "scheduler/checkpoint_lineage.h"

namespace tokenspeed::test {
namespace {

CacheKey Key(const std::string& hash, std::uint32_t group = 0) {
    return CacheKey{.group_id = group, .content_hash = ContentHash{hash}, .page_offset = 0};
}

// The names of `names`' entries in `pool`'s eviction order.
std::vector<std::string> EvictionOrder(const PrefixCacheIndex& index, const BlockPool& pool,
                                       const std::vector<std::pair<CacheBlockLocation, std::string>>& names) {
    std::vector<std::string> order;
    PrefixCacheIndex::EvictionCursor cursor;
    std::vector<PrefixCacheIndex::EvictionCandidate> batch;
    while (index.NextEvictionEpoch(pool, cursor, std::numeric_limits<std::uint64_t>::max(), batch)) {
        for (const auto& candidate : batch) {
            for (const auto& [location, name] : names) {
                if (location == candidate.location) {
                    order.push_back(name);
                }
            }
        }
        batch.clear();
    }
    return order;
}

TEST_CASE("CheckpointDemotionIndexTest.DemoteDatesBackNeverForwardSkipsHeldEntriesAndLeadsTheEvictionOrder") {
    BlockPool pool(4, {1});
    PrefixCacheIndex index(0);
    std::vector<std::pair<CacheBlockLocation, std::string>> names;
    for (const auto& [name, epoch] :
         std::vector<std::pair<std::string, std::uint64_t>>{{"a", 10}, {"b", 20}, {"c", 30}}) {
        CacheBlockRef block = pool.AcquireBlock(0);
        names.emplace_back(block->Location(), name);
        index.Register(pool, block, Key(name), epoch, -1, CacheBoundaryKind::kEndpoint, nullptr, /*session=*/nullptr);
    }
    CacheBlockRef held = pool.AcquireBlock(0);
    index.Register(pool, held, Key("held"), 40, -1, CacheBoundaryKind::kEndpoint, nullptr, /*session=*/nullptr);
    CHECK(index.CanDemoteAfterRelease(pool, Key("held"), held, 40));
    {
        INFO("the hold belongs to another key");
        CHECK_FALSE(index.CanDemoteAfterRelease(pool, Key("a"), held, 40));
    }
    {
        INFO("a newer touch protects it");
        CHECK_FALSE(index.CanDemoteAfterRelease(pool, Key("held"), held, 39));
    }
    {
        INFO("a request holds it");
        CHECK_FALSE(index.Demote(pool, Key("held"), CacheStore::kDemotedAccessEpoch, /*write_back_holds=*/0));
    }

    CHECK(index.Demote(pool, Key("c"), CacheStore::kDemotedAccessEpoch, /*write_back_holds=*/0));
    {
        INFO("demoted already");
        CHECK_FALSE(index.Demote(pool, Key("c"), CacheStore::kDemotedAccessEpoch, /*write_back_holds=*/0));
    }
    {
        INFO("never dates forward");
        CHECK_FALSE(index.Demote(pool, Key("a"), 15, /*write_back_holds=*/0));
    }
    CHECK_FALSE(index.Demote(pool, Key("missing"), CacheStore::kDemotedAccessEpoch, /*write_back_holds=*/0));
    CHECK(index.Inspect(pool, Key("c"))->metadata.eviction.last_access_epoch == CacheStore::kDemotedAccessEpoch);
    CHECK(index.Inspect(pool, Key("c"))->metadata.demoted);
    CHECK_FALSE(index.Inspect(pool, Key("a"))->metadata.demoted);
    {
        INFO("the newest touch stays");
        CHECK(index.Inspect(pool, Key("c"))->metadata.max_access_epoch == 30u);
    }
    CHECK(EvictionOrder(index, pool, names) == (std::vector<std::string>{"c", "a", "b"}));

    // A later publication or hit dates it forward again and ends the demotion.
    CacheBlockRef again = index.Find(pool, Key("c"));
    index.Register(pool, again, Key("c"), 50, -1, CacheBoundaryKind::kEndpoint, nullptr, /*session=*/nullptr);
    again.reset();
    CHECK_FALSE(index.Inspect(pool, Key("c"))->metadata.demoted);
    CHECK(EvictionOrder(index, pool, names) == (std::vector<std::string>{"a", "b", "c"}));
}

// A session's demotion dates its entries back without marking them demoted.
// A demotion marks one a session's demotion dated back already, and any touch
// ends the mark, even one the session's demotion keeps at the demoted epoch.
// MarkDemoted marks an entry at the epoch, whatever holds it, and no other.
TEST_CASE("CheckpointDemotionIndexTest.OnlyADemotionMarksAnEntryAndATouchEndsTheMark") {
    BlockPool pool(4, {1});
    PrefixCacheIndex index(0);
    const auto session = std::make_shared<SessionCacheTag>();
    session->id = "s";
    for (const char* name : {"a", "b"}) {
        CacheBlockRef block = pool.AcquireBlock(0);
        index.Register(pool, block, Key(name), 10, -1, CacheBoundaryKind::kEndpoint, nullptr, session);
    }
    CacheBlockRef dated = pool.AcquireBlock(0);
    index.Register(pool, dated, Key("dated"), 20, -1, CacheBoundaryKind::kEndpoint, nullptr, /*session=*/nullptr);
    dated.reset();
    const auto demoted = [&](const char* name) { return index.Inspect(pool, Key(name))->metadata.demoted; };
    session->demoted = true;
    REQUIRE(index.DemoteSession(pool, session) == 2u);
    CHECK(index.Inspect(pool, Key("a"))->metadata.eviction.last_access_epoch == CacheStore::kDemotedAccessEpoch);
    CHECK_FALSE(demoted("a"));
    CHECK_FALSE(demoted("b"));

    CHECK(index.Demote(pool, Key("a"), CacheStore::kDemotedAccessEpoch, /*write_back_holds=*/0));
    CHECK(demoted("a"));
    PrefixMatch hit =
        index.AcquireMatched(pool, std::vector<CacheKey>{Key("a")}, 0, GroupPrefixProbe{.hits = {1}}, 30, session);
    CHECK_FALSE(demoted("a"));
    {
        INFO("the session is demoted still");
        CHECK(index.Inspect(pool, Key("a"))->metadata.eviction.last_access_epoch == CacheStore::kDemotedAccessEpoch);
    }

    CacheBlockRef held = index.Find(pool, Key("b"));
    index.MarkDemoted(pool, Key("b"), CacheStore::kDemotedAccessEpoch);
    index.MarkDemoted(pool, Key("dated"), CacheStore::kDemotedAccessEpoch);
    CHECK(demoted("b"));
    CHECK_FALSE(demoted("dated"));
    CHECK(index.Inspect(pool, Key("dated"))->metadata.eviction.last_access_epoch == 20u);
}

// The holds of an eviction write-back that publishes into the entry do not
// keep it from a demotion; any other hold does.
TEST_CASE("CheckpointDemotionIndexTest.DemoteDiscountsOnlyTheWriteBackHolds") {
    BlockPool pool(4, {1});
    PrefixCacheIndex index(0);
    CacheBlockRef write_back = pool.AcquireBlock(0);
    index.Register(pool, write_back, Key("h"), 10, -1, CacheBoundaryKind::kEndpoint, nullptr, /*session=*/nullptr);
    CacheBlockRef other = write_back;
    {
        INFO("another hold beside the write-back's");
        CHECK_FALSE(index.Demote(pool, Key("h"), CacheStore::kDemotedAccessEpoch, /*write_back_holds=*/1));
    }
    other.reset();
    CHECK_FALSE(index.Demote(pool, Key("h"), CacheStore::kDemotedAccessEpoch, /*write_back_holds=*/0));
    CHECK(index.Demote(pool, Key("h"), CacheStore::kDemotedAccessEpoch, /*write_back_holds=*/1));
    CHECK(index.Inspect(pool, Key("h"))->metadata.eviction.last_access_epoch == CacheStore::kDemotedAccessEpoch);
}

TEST_CASE("CheckpointLineageTest.RecordsPublicationsAndCountsResumesUpToTwo") {
    CheckpointLineage lineage;
    CHECK(lineage.FindPublication(ContentHash{"c"}) == nullptr);
    lineage.RecordPublication(ContentHash{"c"}, {.resumed_tokens = 20, .access_epoch = 7});
    REQUIRE(lineage.FindPublication(ContentHash{"c"}) != nullptr);
    CHECK(lineage.FindPublication(ContentHash{"c"})->resumed_tokens == 20);
    lineage.RecordPublication(ContentHash{"c"}, {.resumed_tokens = 0, .access_epoch = 9});
    {
        INFO("a later publication replaces the earlier");
        CHECK(lineage.FindPublication(ContentHash{"c"})->resumed_tokens == 0);
    }
    CHECK(lineage.FindPublication(ContentHash{"c"})->access_epoch == 9u);

    CHECK(lineage.Resumes(ContentHash{"b"}) == 0);
    lineage.NoteResume(ContentHash{"b"});
    CHECK(lineage.Resumes(ContentHash{"b"}) == 1);
    lineage.NoteResume(ContentHash{"b"});
    lineage.NoteResume(ContentHash{"b"});
    {
        INFO("more than one");
        CHECK(lineage.Resumes(ContentHash{"b"}) == 2);
    }
}

// Both maps forget their oldest key past kMaxEntries; a key recorded again
// keeps its place.
TEST_CASE("CheckpointLineageTest.ForgetsTheOldestKeysPastItsBound") {
    CheckpointLineage lineage;
    lineage.RecordPublication(ContentHash{"first"}, {.resumed_tokens = 4, .access_epoch = 1});
    lineage.RecordPublication(ContentHash{"second"}, {.resumed_tokens = 8, .access_epoch = 2});
    lineage.NoteResume(ContentHash{"first"});
    for (std::size_t i = 0; i + 2 < CheckpointLineage::kMaxEntries; ++i) {
        lineage.RecordPublication(ContentHash{"p" + std::to_string(i)}, {});
        lineage.NoteResume(ContentHash{"p" + std::to_string(i)});
    }
    lineage.RecordPublication(ContentHash{"first"}, {.resumed_tokens = 12, .access_epoch = 3});
    {
        INFO("kMaxEntries keys fit");
        REQUIRE(lineage.FindPublication(ContentHash{"first"}) != nullptr);
    }
    lineage.RecordPublication(ContentHash{"newest"}, {});
    {
        INFO("re-recording kept the oldest place");
        CHECK(lineage.FindPublication(ContentHash{"first"}) == nullptr);
    }
    CHECK(lineage.FindPublication(ContentHash{"second"}) != nullptr);
    CHECK(lineage.Resumes(ContentHash{"first"}) == 1);
    lineage.NoteResume(ContentHash{"p-last"});
    lineage.NoteResume(ContentHash{"p-newest"});
    {
        INFO("forgotten");
        CHECK(lineage.Resumes(ContentHash{"first"}) == 0);
    }
}

// One KV group and one State group, P = 2, on Device and Host.
CacheCoordinator MakeTwoGroupCoordinator(BlockPool& device, BlockPool* host, bool write_back) {
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 2},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };
    return MakeCoordinator(specs, /*prefix_granularity=*/2, device, /*enable_l3_storage=*/false, host,
                           /*disk_pool=*/nullptr,
                           /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false, write_back,
                           /*checkpoint_retention_requests=*/0);
}

// A demoted checkpoint still on the Device is not queued for Host while
// demotion is on: free Host space would take it back. Off, epoch 0 skips
// nothing, as for a superseded input.
TEST_CASE("CheckpointDemotionCoordinatorTest.ADemotedCheckpointIsNotQueuedForHost") {
    BlockPool device{8, {1, 1}};
    BlockPool host{8, {1, 1}};
    CacheCoordinator coordinator = MakeTwoGroupCoordinator(device, &host, /*write_back=*/false);
    for (const std::uint32_t group : {0u, 1u}) {
        CacheBlockRef block = device.AcquireBlock(group);
        coordinator.GroupPrefixIndex(static_cast<std::int32_t>(group))
            .Register(device, block, Key("h0", group), /*access_epoch=*/3, /*logical_block_index=*/0,
                      CacheBoundaryKind::kEndpoint, nullptr, /*session=*/nullptr);
    }
    const std::vector<std::string> hashes{"h0"};
    const std::vector<CacheKey> keys = coordinator.BoundaryCheckpointKeys(hashes, /*kept_boundaries=*/{});
    {
        INFO("the State entry alone, never the KV page");
        REQUIRE(keys == std::vector<CacheKey>{Key("h0", 1)});
    }
    CHECK(coordinator.DemoteEntries(keys) == 1);
    {
        INFO("dated back already");
        CHECK(coordinator.DemoteEntries(keys) == 0);
    }
    coordinator.Host().QueueCachedBlocksForStore(hashes);
    {
        INFO("demotion off: nothing is skipped");
        CHECK(coordinator.Host().TakePendingStores().size() == 2u);
    }
    coordinator.SetCheckpointDemotion(true);
    coordinator.Host().QueueCachedBlocksForStore(hashes);
    const std::vector<HostCache::StoreCandidate> pending = coordinator.Host().TakePendingStores();
    REQUIRE(pending.size() == 1u);
    CHECK(pending[0].key == Key("h0", 0));
}

// What a demotion of the checkpoint at 20 takes, P = 4, with a sliding window
// of two blocks: its State entry and the window behind it, [12, 20), less the
// blocks a kept boundary resumes with -- 24's window is [16, 24), 28's
// [20, 28).
TEST_CASE("CheckpointDemotionCoordinatorTest.BoundaryKeysLeaveTheWindowAKeptBoundaryResumesWith") {
    BlockPool device{8, {1, 1, 1}};
    const std::array specs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 1, .block_granularity = 4},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
        CacheGroupSpec{.attn_kind = AttnKind::kSlidingWindow,
                       .sliding_window = 8,
                       .cache_blocks_per_lcm_block = 1,
                       .block_granularity = 4},
    };
    const CacheCoordinator coordinator =
        MakeCoordinator(specs, /*prefix_granularity=*/4, device, /*enable_l3_storage=*/false, /*host_pool=*/nullptr,
                        /*disk_pool=*/nullptr,
                        /*snapshot_pool=*/nullptr, /*stream_device_cache_to_host=*/false,
                        /*write_back_evictions=*/false, /*checkpoint_retention_requests=*/0);
    const std::vector<std::string> chain{"p0", "p1", "p2", "p3", "p4"};
    // As group:hash/offset; the window block [12, 16) is keyed by p3.
    const auto keys = [&](const std::vector<std::int32_t>& kept_boundaries) {
        std::vector<std::string> names;
        for (const CacheKey& key : coordinator.BoundaryCheckpointKeys(chain, kept_boundaries)) {
            names.push_back(std::to_string(key.group_id) + ":" + key.content_hash.ToString() + "/" +
                            std::to_string(key.page_offset));
        }
        return names;
    };
    CHECK(keys({}) == (std::vector<std::string>{"1:p4/0", "2:p3/0", "2:p4/0"}));
    {
        INFO("24 resumes with [16, 20)");
        CHECK(keys({24, 28}) == (std::vector<std::string>{"1:p4/0", "2:p3/0"}));
    }
    CHECK(keys({28}) == (std::vector<std::string>{"1:p4/0", "2:p3/0", "2:p4/0"}));
}

// Demotion under the write-back policy, on the coordinator: one KV group (four
// blocks per parent, P = 4) and one State group, the Host as large as the
// Device. Demotion is on unless a test turns it off.
class CheckpointDemotionWriteBackTest : public scheduler_test::Fixture {
protected:
    static constexpr std::int32_t kP = 4;
    static constexpr std::uint32_t kFull = 0;
    static constexpr std::uint32_t kState = 1;
    static constexpr std::array kSpecs{
        CacheGroupSpec{.attn_kind = AttnKind::kFull, .cache_blocks_per_lcm_block = 4, .block_granularity = kP},
        CacheGroupSpec{.attn_kind = AttnKind::kState, .cache_blocks_per_lcm_block = 1, .block_granularity = 0},
    };

    CheckpointDemotionWriteBackTest() { coordinator_.SetCheckpointDemotion(true); }

    // Admits a request over `tokens`, a whole number of pages, and publishes
    // them with the State group's checkpoint at the end; returns the pages'
    // hashes.
    std::vector<std::string> Publish(const std::vector<std::int32_t>& tokens) {
        return PublishInSession(tokens, /*session_id=*/{});
    }
    // As Publish, by a request of the session `session_id` (none when empty),
    // whose entries carry it.
    std::vector<std::string> PublishInSession(const std::vector<std::int32_t>& tokens, const std::string& session_id) {
        const auto num_tokens = static_cast<std::int32_t>(tokens.size());
        std::vector<BlockTable> tables(2);
        const std::array demands{
            GroupDemand{.table = &tables[kFull], .extent = DenseGrowth{num_tokens}},
            GroupDemand{.table = &tables[kState], .extent = StateStep{StateStep::Kind::kRotate}},
        };
        // Held until the publication: it registers the session.
        const AdmissionOutcome outcome = coordinator_.Admit(
            coordinator_.Prober().ProbePrefix({}), demands, RequestProgress{}, /*copy_in_blocks=*/{},
            /*copy_in_point=*/std::nullopt, /*request_access_epoch=*/std::nullopt, session_id, /*cache_group_id=*/{});
        const auto* admitted = std::get_if<AdmissionResult>(&outcome);
        if (admitted == nullptr) {
            FAIL_CHECK("the admission failed");
            return {};
        }
        std::vector<std::span<const std::int32_t>> pages;
        for (std::int32_t page = 0; page < num_tokens / kP; ++page) {
            pages.emplace_back(tokens.data() + static_cast<std::ptrdiff_t>(page * kP), static_cast<std::size_t>(kP));
        }
        std::vector<std::string> hashes = ComputePrefixHashes(pages, "");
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
        return hashes;
    }

    // Holds every free slot and empty parent of `pool`, so what comes next
    // is funded by evictions.
    void HoldFreeCapacity(BlockPool& pool) {
        for (CacheBlockRef& block : pool.AcquireBlocks(kFull, pool.NumFreeSlots(kFull))) {
            held_.push_back(std::move(block));
        }
        for (CacheBlockRef& block : pool.AcquireBlocks(kState, pool.NumEmptyLcmBlocks())) {
            held_.push_back(std::move(block));
        }
    }

    // An admission of one KV block on a full Device, released at once.
    void AdmitOneBlockOnAFullDevice() {
        HoldFreeCapacity(device_);
        std::vector<BlockTable> tables(2);
        REQUIRE(AdmitForTest(coordinator_, tables, coordinator_.Prober().ProbePrefix({}),
                             GroupDemand{.extent = DenseGrowth{kP}}, RequestProgress{},
                             StateStep{.kind = StateStep::Kind::kKeep}));
        coordinator_.Free(tables);
        held_.clear();
    }

    // The keys the plan's admissions recorded for their write-back drain.
    static std::vector<CacheKey> RecordedKeys(const std::vector<CacheEvictor::EvictedSegment>& segments) {
        std::vector<CacheKey> keys;
        for (const CacheEvictor::EvictedSegment& segment : segments) {
            for (const CacheEvictor::EvictedBlock& member : segment.members) {
                keys.push_back(member.key);
            }
        }
        return keys;
    }

    std::optional<std::uint64_t> HostEpoch(const CacheKey& key) const {
        const std::optional<PrefixCacheIndex::CachedBlockSnapshot> entry =
            coordinator_.GroupPrefixIndex(static_cast<std::int32_t>(key.group_id)).Inspect(host_, key);
        return entry ? std::optional{entry->metadata.eviction.last_access_epoch} : std::nullopt;
    }
    bool HostEntryDemoted(const CacheKey& key) const {
        const std::optional<PrefixCacheIndex::CachedBlockSnapshot> entry =
            coordinator_.GroupPrefixIndex(static_cast<std::int32_t>(key.group_id)).Inspect(host_, key);
        return entry && entry->metadata.demoted;
    }

    std::vector<CacheKey> CheckpointKeys(const std::vector<std::string>& hashes) const {
        return coordinator_.BoundaryCheckpointKeys(hashes, /*kept_boundaries=*/{});
    }

    // Demotions, drops and demoted landings leave the boundary tree in step
    // with the indexes (CacheCoordinatorTestAccess::BoundaryTreeMismatches):
    // checked before a round clears the cache, and when a test ends.
    void ExpectTreeInStep() const {
        const std::vector<std::string> mismatches = CacheCoordinatorTestAccess::BoundaryTreeMismatches(coordinator_);
        if (!mismatches.empty()) {
            FAIL_CHECK(mismatches.size() << " mismatches, first: " << mismatches.front());
        }
    }
    bool ClearRound() {
        ExpectTreeInStep();
        return coordinator_.ClearCache();
    }
    void TearDown() override { ExpectTreeInStep(); }

    BlockPool device_{32, {4, 1}};
    BlockPool host_{32, {4, 1}};
    CacheCoordinator coordinator_ = MakeCoordinator(
        kSpecs, kP, device_, /*enable_l3_storage=*/false, &host_, /*disk_pool=*/nullptr, /*snapshot_pool=*/nullptr,
        /*stream_device_cache_to_host=*/false, /*write_back_evictions=*/true,
        /*checkpoint_retention_requests=*/0);
    TierTransferManager transfers_{coordinator_};
    // Declared after the coordinator, so released before the pools.
    std::vector<CacheBlockRef> held_;
};

// The checkpoint at 8 sits under the one at 16, so the admission takes it
// alone, first: it carries epoch 0. Demoted, it leaves the Device and is
// dropped, counted as the admission's victim; nothing goes to the Host. With
// demotion off, epoch 0 reads as a superseded input's: dropped as well,
// counted as the request's reclaim.
TEST_CASE_METHOD(scheduler_test::Prepared<CheckpointDemotionWriteBackTest>,
                 "CheckpointDemotionWriteBackTest.ADemotedCheckpointIsDroppedNeverWrittenBack") {
    for (const bool demotion : {true, false}) {
        INFO(demotion);
        coordinator_.SetCheckpointDemotion(demotion);
        const std::vector<std::string> shorter = Publish(MakeTokens(8));
        const std::vector<std::string> longer = Publish(MakeTokens(16));
        REQUIRE(coordinator_.DemoteEntries(CheckpointKeys(shorter)) == 1);
        const CacheEvictor::DeviceEvictionStats before = coordinator_.DeviceEvictions();
        const std::uint64_t dropped_before = coordinator_.DemotedEntriesNotWrittenBack();
        AdmitOneBlockOnAFullDevice();

        CHECK_FALSE(coordinator_.GroupPrefixIndex(kState).Contains(device_, Key(shorter[1], kState)));
        CHECK(coordinator_.GroupPrefixIndex(kState).Contains(device_, Key(longer[3], kState)));
        {
            INFO("nothing to write back");
            CHECK(RecordedKeys(coordinator_.TakeEvictedSegments()).empty());
        }
        const CacheEvictor::DeviceEvictionStats& after = coordinator_.DeviceEvictions();
        CHECK(after.admission.blocks - before.admission.blocks == (demotion ? 1u : 0u));
        CHECK(after.request_reclaim.blocks - before.request_reclaim.blocks == (demotion ? 0u : 1u));
        CHECK(coordinator_.DemotedEntriesNotWrittenBack() - dropped_before == (demotion ? 1u : 0u));
        REQUIRE(ClearRound());
    }
}

// Whatever evicts a demoted entry -- here a stranded suffix under another
// victim -- records nothing; the dated checkpoint deeper on its chain is
// recorded.
TEST_CASE_METHOD(scheduler_test::Prepared<CheckpointDemotionWriteBackTest>,
                 "CheckpointDemotionWriteBackTest.NoEvictionCauseWritesADemotedEntryBack") {
    const std::vector<std::string> shorter = Publish(MakeTokens(8));
    const std::vector<std::string> longer = Publish(MakeTokens(16));
    REQUIRE(coordinator_.DemoteEntries(CheckpointKeys(shorter)) == 1);
    const auto location_of = [&](const std::string& hash) {
        return *CacheCoordinatorTestAccess::DeviceLocationOf(coordinator_, kState, Key(hash, kState));
    };
    CacheEvictor::EvictedSegment segment;
    REQUIRE(CacheCoordinatorTestAccess::EvictAloneInto(coordinator_, kState, location_of(shorter[1]),
                                                       &CacheEvictor::DeviceEvictionStats::stranded_suffix, &segment));
    CHECK(segment.members.empty());
    CHECK(coordinator_.DemotedEntriesNotWrittenBack() == 1u);
    {
        INFO("counted under what evicted it");
        CHECK(coordinator_.DeviceEvictions().stranded_suffix.blocks == 1u);
    }
    REQUIRE(CacheCoordinatorTestAccess::EvictAloneInto(coordinator_, kState, location_of(longer[3]),
                                                       &CacheEvictor::DeviceEvictionStats::stranded_suffix, &segment));
    {
        INFO("a dated checkpoint is written back");
        REQUIRE(segment.members.size() == 1u);
    }
    CHECK(segment.members[0].key == Key(longer[3], kState));
    CHECK(coordinator_.DemotedEntriesNotWrittenBack() == 1u);
    coordinator_.Host().SettleEvictedSegment(std::move(segment), /*placed_on_host=*/false);
}

// The checkpoint at 8 is written back before it is demoted: its copy is
// still out when the demotion comes. Its segment publishes it on the Host
// demoted, at the demoted epoch; without the demotion, at its own.
TEST_CASE_METHOD(scheduler_test::Prepared<CheckpointDemotionWriteBackTest>,
                 "CheckpointDemotionWriteBackTest.ACheckpointDemotedWhileItsCopyIsOutLandsDemoted") {
    for (const bool demoted_in_flight : {true, false}) {
        INFO(demoted_in_flight);
        const std::vector<std::string> shorter = Publish(MakeTokens(8));
        Publish(MakeTokens(16));
        AdmitOneBlockOnAFullDevice();
        const std::optional<WriteBackOperation> store = transfers_.StartEvictionStores();
        {
            INFO("the checkpoint at 8 goes to the Host");
            REQUIRE(store.has_value());
        }
        REQUIRE(store->transfers.size() == 1u);
        {
            INFO("neither tier holds it yet");
            REQUIRE(coordinator_.DemoteEntries(CheckpointKeys(shorter)) == 0);
        }
        if (demoted_in_flight) {
            CHECK(transfers_.DemoteInFlightEvictions(CheckpointKeys(shorter)) == 1);
        }
        transfers_.CompleteWriteBack(store->op_id);
        const std::optional<std::uint64_t> epoch = HostEpoch(Key(shorter[1], kState));
        REQUIRE(epoch.has_value());
        CHECK((*epoch == CacheStore::kDemotedAccessEpoch) == demoted_in_flight);
        CHECK(HostEntryDemoted(Key(shorter[1], kState)) == demoted_in_flight);
        REQUIRE(ClearRound());
    }
}

// The Host held the checkpoint at 8 already when an admission evicted its
// boundary: the segment copies the two KV pages and holds that Host entry
// until they land, and its settlement keeps the newer of the two dates. A
// demotion while the copy is out dates the Host entry back at once; without
// it the entry keeps its date.
TEST_CASE_METHOD(scheduler_test::Prepared<CheckpointDemotionWriteBackTest>,
                 "CheckpointDemotionWriteBackTest.AHostEntryTheCopyHoldsIsDemotedWithIt") {
    for (const bool demoted_in_flight : {true, false}) {
        INFO(demoted_in_flight);
        const std::vector<std::string> shorter = Publish(MakeTokens(8));
        const CacheKey checkpoint = Key(shorter[1], kState);
        CacheBlockRef block = host_.AcquireBlock(kState);
        coordinator_.Host().CacheHostBlock(block, checkpoint, std::nullopt);
        block.reset();
        const std::optional<std::uint64_t> dated = HostEpoch(checkpoint);
        AdmitOneBlockOnAFullDevice();
        const std::optional<WriteBackOperation> store = transfers_.StartEvictionStores();
        REQUIRE(store.has_value());
        {
            INFO("the KV pages; the Host holds the checkpoint");
            REQUIRE(store->transfers.size() == 2u);
        }
        {
            INFO("the Device entry is gone, the copy holds the Host entry");
            REQUIRE(coordinator_.DemoteEntries(CheckpointKeys(shorter)) == 0);
        }
        if (demoted_in_flight) {
            {
                INFO("the Host entry");
                CHECK(transfers_.DemoteInFlightEvictions(CheckpointKeys(shorter)) == 1);
            }
            CHECK(HostEpoch(checkpoint) == CacheStore::kDemotedAccessEpoch);
        }
        transfers_.CompleteWriteBack(store->op_id);
        CHECK(HostEpoch(checkpoint) == (demoted_in_flight ? std::optional{CacheStore::kDemotedAccessEpoch} : dated));
        {
            INFO("the settlement keeps the demotion");
            CHECK(HostEntryDemoted(checkpoint) == demoted_in_flight);
        }
        REQUIRE(ClearRound());
    }
}

// Two conversations, X older than D, each checkpoint on the Host alone. A
// Host segment plan needing one victim takes X's without demotion; with D's
// checkpoint demoted, D's first, whatever its pages' dates. Also while the
// Device still holds D's pages, unheld: their Host copies are then safe
// duplicates and leave before any Host-only cache, in X's place; D's demoted
// checkpoint boundary still goes first, ahead of those copies.
TEST_CASE_METHOD(scheduler_test::Prepared<CheckpointDemotionWriteBackTest>,
                 "CheckpointDemotionWriteBackTest.HostSegmentPlacementTakesADemotedCheckpointFirst") {
    for (const bool d_pages_on_device : {false, true}) {
        for (const bool demote : {true, false}) {
            INFO("d_pages_on_device=" << d_pages_on_device << " demote=" << demote);
            const std::vector<std::string> x = Publish(MakeTokens(16, 100));
            const std::vector<std::string> d = Publish(MakeTokens(16, 1));
            for (const std::vector<std::string>* pages : {&x, &d}) {
                for (const std::string& page : *pages) {
                    CacheBlockRef block = host_.AcquireBlock(kFull);
                    coordinator_.Host().CacheHostBlock(block, Key(page, kFull), std::nullopt);
                }
                CacheBlockRef block = host_.AcquireBlock(kState);
                coordinator_.Host().CacheHostBlock(block, Key(pages->back(), kState), std::nullopt);
                if (pages == &d && d_pages_on_device) {
                    // The checkpoint alone leaves the Device; D's pages stay.
                    REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(
                        coordinator_, kState,
                        *CacheCoordinatorTestAccess::DeviceLocationOf(coordinator_, kState, Key(d.back(), kState))));
                    continue;
                }
                for (const std::string& page : *pages) {
                    CacheCoordinatorTestAccess::EvictCachedBlock(
                        coordinator_, kFull,
                        *CacheCoordinatorTestAccess::DeviceLocationOf(coordinator_, kFull, Key(page, kFull)));
                }
            }
            if (demote) {
                {
                    INFO("the Host's checkpoint");
                    REQUIRE(coordinator_.DemoteEntries(CheckpointKeys(d)) == 1);
                }
            }
            HoldFreeCapacity(host_);
            const std::array<std::uint32_t, 1> groups{kState};
            const std::array<std::int32_t, 1> buckets{0};
            const std::array<HostCache::HostSegmentRows, 1> segments{
                HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 1}};
            HostCache::HostAllocationBatch batch = coordinator_.Host().AcquireHostSegments(groups, buckets, segments);
            REQUIRE(static_cast<bool>(batch.blocks[0]));
            CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(d.back(), kState)) == !demote);
            CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(x.back(), kState)) == (demote || d_pages_on_device));
            {
                INFO("D's pages leave with its demoted checkpoint, or as Device duplicates without demotion");
                CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(d.front(), kFull)) ==
                      (!demote && !d_pages_on_device));
            }
            batch.blocks.clear();
            held_.clear();
            REQUIRE(ClearRound());
        }
    }
}

// As in HostSegmentPlacementTakesADemotedCheckpointFirst, X older than D,
// each checkpoint on the Host alone and D's demoted, but both conversations'
// pages stay on the Device, where a request holds D's: the Host copies of D's
// pages are held duplicates, X's unheld ones. The held copies leave before
// D's demoted checkpoint and X's unheld ones after it, all before X's
// checkpoint: a plan needing one parent takes D's copies alone, one needing
// two D's checkpoint as well, and one needing three X's copies too.
TEST_CASE_METHOD(
    scheduler_test::Prepared<CheckpointDemotionWriteBackTest>,
    "CheckpointDemotionWriteBackTest.HostSegmentPlacementTakesADemotedCheckpointBetweenHeldAndUnheldDuplicates") {
    for (const std::size_t parents : {1u, 2u, 3u}) {
        INFO("parents=" << parents);
        const std::vector<std::string> x = Publish(MakeTokens(16, 100));
        const std::vector<std::string> d = Publish(MakeTokens(16, 1));
        for (const std::vector<std::string>* pages : {&x, &d}) {
            for (const std::string& page : *pages) {
                CacheBlockRef block = host_.AcquireBlock(kFull);
                coordinator_.Host().CacheHostBlock(block, Key(page, kFull), std::nullopt);
            }
            CacheBlockRef block = host_.AcquireBlock(kState);
            coordinator_.Host().CacheHostBlock(block, Key(pages->back(), kState), std::nullopt);
            // The checkpoint alone leaves the Device; the pages stay.
            REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(
                coordinator_, kState,
                *CacheCoordinatorTestAccess::DeviceLocationOf(coordinator_, kState, Key(pages->back(), kState))));
        }
        {
            INFO("the Host's checkpoint");
            REQUIRE(coordinator_.DemoteEntries(CheckpointKeys(d)) == 1);
        }
        std::vector<CacheBlockRef> request;
        for (const std::string& page : d) {
            request.push_back(coordinator_.GroupPrefixIndex(kFull).Find(device_, Key(page, kFull)));
            REQUIRE(static_cast<bool>(request.back()));
        }
        HoldFreeCapacity(host_);
        const std::vector<std::uint32_t> groups(parents, kState);
        const std::vector<std::int32_t> buckets(parents, 0);
        const std::array<HostCache::HostSegmentRows, 1> segments{
            HostCache::HostSegmentRows{.first_row = 0, .past_end_row = parents}};
        HostCache::HostAllocationBatch batch = coordinator_.Host().AcquireHostSegments(groups, buckets, segments);
        REQUIRE(batch.stats.allocated == parents);
        for (const std::string& page : d) {
            {
                INFO("a held duplicate, first");
                CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(page, kFull)));
            }
        }
        {
            INFO("the demoted checkpoint, after the held duplicates");
            CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(d.back(), kState)) == (parents < 2));
        }
        for (const std::string& page : x) {
            {
                INFO("an unheld duplicate, after the demoted checkpoint");
                CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(page, kFull)) == (parents < 3));
            }
        }
        {
            INFO("Host-only cache, last");
            CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(x.back(), kState)));
        }
        batch.blocks.clear();
        request.clear();
        held_.clear();
        REQUIRE(ClearRound());
    }
}

// A session's demotion (DemoteSessions) dates the session's entries back to
// the demoted epoch without marking them demoted, so with demotion on they
// keep the rules they have with it off: a finish queues them for the Host, an
// admission that evicts one counts it as the request's reclaim, as it does a
// superseded input, and a stranded suffix is written back. They still do once
// the session's next request has made the session current again, which leaves
// their dates as they are.
TEST_CASE_METHOD(scheduler_test::Prepared<CheckpointDemotionWriteBackTest>,
                 "CheckpointDemotionWriteBackTest.ASessionsDemotedEntriesKeepTheirOwnRules") {
    const auto location_of = [&](const CacheKey& key) {
        return *CacheCoordinatorTestAccess::DeviceLocationOf(coordinator_, key.group_id, key);
    };
    for (const bool demotion : {false, true}) {
        for (const bool resumed : {false, true}) {
            INFO("demotion=" << demotion << " resumed=" << resumed);
            coordinator_.SetCheckpointDemotion(demotion);
            const std::vector<std::string> shorter = PublishInSession(MakeTokens(8), "s");
            const std::vector<std::string> longer = PublishInSession(MakeTokens(16), "s");
            {
                INFO("four pages and two checkpoints");
                REQUIRE(coordinator_.DemoteSession("s", /*ended=*/false) == 6u);
            }
            if (resumed) {
                PublishInSession(MakeTokens(4, 500), "s");
            }
            const CacheKey shorter_checkpoint = Key(shorter[1], kState);
            const CacheKey longer_checkpoint = Key(longer[3], kState);
            REQUIRE(coordinator_.GroupPrefixIndex(kState)
                        .Inspect(device_, shorter_checkpoint)
                        ->metadata.eviction.last_access_epoch == CacheStore::kDemotedAccessEpoch);
            coordinator_.Host().QueueCachedBlocksForStore(shorter);
            {
                INFO("the two pages and the checkpoint");
                CHECK(coordinator_.Host().TakePendingStores().size() == 3u);
            }

            const CacheEvictor::DeviceEvictionStats before = coordinator_.DeviceEvictions();
            CacheEvictor::EvictedSegment segment;
            REQUIRE(CacheCoordinatorTestAccess::EvictAloneInto(coordinator_, kState, location_of(longer_checkpoint),
                                                               &CacheEvictor::DeviceEvictionStats::admission,
                                                               &segment));
            CHECK(segment.members.empty());
            const CacheEvictor::DeviceEvictionStats& after = coordinator_.DeviceEvictions();
            CHECK(after.request_reclaim.blocks - before.request_reclaim.blocks == 1u);
            CHECK(after.admission.blocks == before.admission.blocks);
            REQUIRE(CacheCoordinatorTestAccess::EvictAloneInto(coordinator_, kState, location_of(shorter_checkpoint),
                                                               &CacheEvictor::DeviceEvictionStats::stranded_suffix,
                                                               &segment));
            {
                INFO("the stranded suffix is written back");
                REQUIRE(segment.members.size() == 1u);
            }
            CHECK(segment.members[0].key == shorter_checkpoint);
            CHECK(coordinator_.DemotedEntriesNotWrittenBack() == 0u);
            coordinator_.Host().SettleEvictedSegment(std::move(segment), /*placed_on_host=*/false);
            REQUIRE(ClearRound());
        }
    }
}

// A demotion still marks an entry a session's demotion dated back already:
// with demotion on, a finish then queues the pages alone for the Host.
TEST_CASE_METHOD(scheduler_test::Prepared<CheckpointDemotionWriteBackTest>,
                 "CheckpointDemotionWriteBackTest.ADemotionMarksAnEntryASessionsDemotionDatedBack") {
    const std::vector<std::string> hashes = PublishInSession(MakeTokens(8), "s");
    REQUIRE(coordinator_.DemoteSession("s", /*ended=*/false) == 3u);
    CHECK(coordinator_.DemoteEntries(CheckpointKeys(hashes)) == 1);
    coordinator_.Host().QueueCachedBlocksForStore(hashes);
    {
        INFO("the pages alone");
        CHECK(coordinator_.Host().TakePendingStores().size() == 2u);
    }
}

// As in HostSegmentPlacementTakesADemotedCheckpointFirst, X older than D and
// D's pages still on the Device, unheld, but D's session demoted instead of
// D's checkpoint (its Host copies carry the session, as an eviction
// write-back's do). With demotion on as off, D's checkpoint ranks by its date
// among the Host-only cache: the Host copies of D's pages, Device duplicates,
// leave before it, and both checkpoints stay. So they do once the session's
// next request has made the session current again.
TEST_CASE_METHOD(scheduler_test::Prepared<CheckpointDemotionWriteBackTest>,
                 "CheckpointDemotionWriteBackTest.HostSegmentPlacementRanksASessionsDemotedCheckpointByItsDate") {
    for (const bool demotion : {false, true}) {
        for (const bool resumed : {false, true}) {
            INFO("demotion=" << demotion << " resumed=" << resumed);
            coordinator_.SetCheckpointDemotion(demotion);
            const std::vector<std::string> x = Publish(MakeTokens(16, 100));
            const std::vector<std::string> d = PublishInSession(MakeTokens(16, 1), "d");
            for (const std::vector<std::string>* pages : {&x, &d}) {
                std::vector<CacheKey> keys;
                for (const std::string& page : *pages) {
                    keys.push_back(Key(page, kFull));
                }
                keys.push_back(Key(pages->back(), kState));
                for (const CacheKey& key : keys) {
                    CacheBlockRef block = host_.AcquireBlock(key.group_id);
                    coordinator_.Host().CacheHostBlock(
                        block, key,
                        coordinator_.GroupPrefixIndex(static_cast<std::int32_t>(key.group_id))
                            .Inspect(device_, key)
                            ->metadata);
                }
            }
            for (const std::string& page : x) {
                CacheCoordinatorTestAccess::EvictCachedBlock(
                    coordinator_, kFull,
                    *CacheCoordinatorTestAccess::DeviceLocationOf(coordinator_, kFull, Key(page, kFull)));
            }
            REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(
                coordinator_, kState,
                *CacheCoordinatorTestAccess::DeviceLocationOf(coordinator_, kState, Key(d.back(), kState))));
            {
                INFO("D's pages on both tiers and its Host checkpoint");
                REQUIRE(coordinator_.DemoteSession("d", /*ended=*/false) == 9u);
            }
            if (resumed) {
                PublishInSession(MakeTokens(4, 900), "d");
            }
            HoldFreeCapacity(host_);
            const std::array<std::uint32_t, 1> groups{kState};
            const std::array<std::int32_t, 1> buckets{0};
            const std::array<HostCache::HostSegmentRows, 1> segments{
                HostCache::HostSegmentRows{.first_row = 0, .past_end_row = 1}};
            HostCache::HostAllocationBatch batch = coordinator_.Host().AcquireHostSegments(groups, buckets, segments);
            REQUIRE(static_cast<bool>(batch.blocks[0]));
            CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(d.back(), kState)));
            CHECK(coordinator_.Host().ContainsHostCachedBlock(Key(x.back(), kState)));
            CHECK_FALSE(coordinator_.Host().ContainsHostCachedBlock(Key(d.front(), kFull)));
            batch.blocks.clear();
            held_.clear();
            REQUIRE(ClearRound());
        }
    }
}

// Whole conversations on the P role (the fused role where a suite says so):
// in-forward checkpoints, and checkpoint retention off, so entries rank by use
// alone, as in the superseded-input scenarios. One KV group "full" and one
// State group "state0", P = 4 and an 8-token chunk budget: a 22-token prompt
// writes its checkpoint at 20 inside the forward [16, 22).
class CheckpointDemotionSuite : public SchedulerTestSuite {
protected:
    static constexpr std::int32_t kP = 4;

    SchedulerConfig MakeConfig() override {
        SchedulerConfig cfg{};
        cfg.role = role_;
        cfg.prefix_granularity = kP;
        cfg.device_allocator.total_pages = device_pages_;
        cfg.host_allocator.total_pages = host_pages_;
        cfg.disable_l2_cache = host_pages_ <= 1;
        if (host_pages_ > 1) {
            cfg.host_write_policy = write_policy_;
        }
        cfg.max_scheduled_tokens = 8;
        cfg.max_batch_size = 2;
        cfg.max_resident_requests = cfg.max_batch_size;
        cfg.decode_input_tokens = 1;
        cfg.state_checkpoint_in_forward = in_forward_;
        cfg.demote_superseded_state_checkpoints = demote_;
        cfg.checkpoint_retention_requests = 0;
        for (const std::string& id : group_ids_) {
            const bool is_state = id.starts_with("state");
            cfg.cache_groups.push_back(CacheGroupConfig{
                .group_id = id,
                .block_granularity = is_state ? 0 : kP,
                .total_pages = cfg.device_allocator.total_pages,
                .attn_kind = is_state ? AttnKind::kState : AttnKind::kFull,
                .transfer_policy = is_state ? CacheTransferPolicy::LatestSnapshot : CacheTransferPolicy::FullSuffix,
            });
        }
        if (window_tokens_ > 0) {
            cfg.cache_groups.push_back(CacheGroupConfig{
                .group_id = "swa",
                .block_granularity = kP,
                .total_pages = cfg.device_allocator.total_pages,
                .attn_kind = AttnKind::kSlidingWindow,
                .sliding_window_tokens = window_tokens_,
                .transfer_policy = CacheTransferPolicy::FullSuffix,
            });
        }
        SetTestSnapshotPool(cfg);
        return cfg;
    }

    // Rebuilds the engine with demotion as given and `device_pages` and
    // `host_pages` (each with its null page; 1 or less: no Host L2).
    void Rebuild(bool demote, std::int32_t device_pages, std::int32_t host_pages) {
        demote_ = demote;
        device_pages_ = device_pages;
        host_pages_ = host_pages;
        config_ = WithHostPackingFromDevice(MakeConfig());
        scheduler_ = std::make_unique<Scheduler>(config_);
    }

    void SendBootstrapped(const std::string& id) {
        ExecutionEvent event;
        event.With(pd::BootstrappedEvent{id});
        scheduler_->Advance(std::move(event));
    }
    void SendPdSucceeded(const std::string& id) {
        ExecutionEvent event;
        event.With(pd::SucceededEvent{id});
        scheduler_->Advance(std::move(event));
    }
    void AckLoads(const ExecutionPlan& plan) {
        for (const CacheOperation& operation : ExtractCacheOpsOfKind<LoadBackBatch>(plan)) {
            for (const std::uint32_t op_id : std::get<LoadBackBatch>(operation).op_ids) {
                SendLoadBackDone(op_id);
            }
        }
    }

    // Prefills `id` alone to its end, every copy acknowledged unless
    // `held_write_backs` collects their op ids; returns where its first chunk
    // resumed. The P role's hand-off is left pending.
    std::int32_t Prefill(const std::string& id, const std::vector<std::int32_t>& tokens,
                         std::vector<std::uint32_t>* held_write_backs = nullptr) {
        Submit(RequestSpec{.request_id = id, .tokens = tokens, .max_new_tokens = 32});
        if (role_ == Role::kP) {
            SendBootstrapped(id);
        }
        std::int32_t first_prefix = -1;
        std::int32_t scheduled = 0;
        const auto total = static_cast<std::int32_t>(tokens.size());
        for (int round = 0; scheduled < total && round < 32; ++round) {
            const ExecutionPlan plan = PlanOnce();
            AckLoads(plan);
            if (held_write_backs == nullptr) {
                AckWriteBacks(plan);
            } else {
                for (const CacheOperation& operation : ExtractCacheOpsOfKind<WriteBackBatch>(plan)) {
                    const auto& op_ids = std::get<WriteBackBatch>(operation).op_ids;
                    held_write_backs->insert(held_write_backs->end(), op_ids.begin(), op_ids.end());
                }
            }
            const ForwardBatch* batch = FindForwardBatch(plan);
            if (batch == nullptr || batch->request_ids.empty()) {
                continue;
            }
            CHECK(batch->request_ids == std::vector<std::string>{id});
            if (first_prefix < 0) {
                first_prefix = batch->extend_prefix_lens.at(0);
            }
            scheduled = batch->extend_prefix_lens.at(0) + batch->input_lengths.at(0);
            SendForwardDone(id, scheduled == total ? std::vector<std::int32_t>{900} : std::vector<std::int32_t>{});
        }
        return first_prefix;
    }

    // The P role's hand-off and its ACK, or the fused role's first decode and
    // finish; then the finish's stores.
    void Finish(const std::string& id) {
        AckWriteBacks(PlanOnce());
        if (role_ == Role::kP) {
            SendPdSucceeded(id);
        } else {
            SendForwardDone(id, {901});
            SendFinish(id);
        }
        AckWriteBacks(PlanOnce());
        AckWriteBacks(PlanOnce());
    }

    // One whole turn; returns where its first chunk resumed.
    std::int32_t Turn(const std::string& id, const std::vector<std::int32_t>& tokens) {
        const std::int32_t resumed = Prefill(id, tokens);
        Finish(id);
        return resumed;
    }

    // Where `tokens` would resume on this engine; the request is then aborted.
    std::int32_t ProbeResume(const std::string& id, std::vector<std::int32_t> tokens) {
        Submit(RequestSpec{.request_id = id, .tokens = std::move(tokens), .max_new_tokens = 32});
        if (role_ == Role::kP) {
            SendBootstrapped(id);
        }
        const ExecutionPlan plan = PlanOnce();
        AckLoads(plan);
        AckWriteBacks(plan);
        const ForwardBatch* batch = FindForwardBatch(plan);
        const std::int32_t prefix =
            batch == nullptr || batch->request_ids.empty() ? -1 : batch->extend_prefix_lens.at(0);
        SendAbortEvent(id);
        if (role_ == Role::kP) {
            // Cancellation retains P's pages until the transfer and the
            // probe's dispatched forward have both retired.
            ExecutionEvent event;
            event.With(pd::TransferStoppedEvent{id});
            scheduler_->Advance(std::move(event));
            if (prefix >= 0) {
                SendForwardDone(id);
            }
            CHECK_FALSE(scheduler_->PdTransferPinned(id));
        }
        AckWriteBacks(PlanOnce());
        return prefix;
    }

    static std::vector<std::int32_t> Extend(std::vector<std::int32_t> tokens, std::int32_t first, std::int32_t n) {
        for (std::int32_t i = 0; i < n; ++i) {
            tokens.push_back(first + i);
        }
        return tokens;
    }
    static std::vector<std::int32_t> First(std::vector<std::int32_t> tokens, std::int32_t n) {
        tokens.resize(static_cast<std::size_t>(n));
        return tokens;
    }

    // Turn 2 of conversation A: turn 1, [1..22], rendered anew from its 22nd
    // token on, and four new tokens; it resumes at turn 1's C(20) and writes
    // C(24).
    static std::vector<std::int32_t> TurnTwo() { return Extend(MakeTokens(21), 500, 4); }
    // Turn 3: turn 2 rendered anew from its 25th token on, and five new
    // tokens; it resumes at C(24) and writes C(28), which demotes C(20).
    static std::vector<std::int32_t> TurnThree() { return Extend(First(TurnTwo(), 24), 600, 5); }
    void ThreeTurns() {
        CHECK(Turn("a1", MakeTokens(22)) == 0);
        CHECK(Turn("a2", TurnTwo()) == 20);
        CHECK(Turn("a3", TurnThree()) == 24);
    }
    // The prompts the scenarios probe with: A's next turn (resumes at C(28)),
    // a turn diverging after turn 2 (at C(24)), a fork of turn 1 (at C(20)),
    // and the next turn of an idle conversation X of 22 tokens from 5000 (at
    // its C(20)).
    static std::vector<std::int32_t> ANext() { return Extend(First(TurnThree(), 28), 700, 5); }
    static std::vector<std::int32_t> ADiverging() { return Extend(First(TurnTwo(), 24), 800, 5); }
    static std::vector<std::int32_t> AFork() { return Extend(MakeTokens(21), 900, 4); }
    static std::vector<std::int32_t> XTurnOne() { return MakeTokens(22, 5000); }
    static std::vector<std::int32_t> XNext() { return Extend(MakeTokens(21, 5000), 950, 4); }

    Role role_{Role::kP};
    bool demote_{true};
    bool in_forward_{true};
    std::int32_t device_pages_{257};
    std::int32_t host_pages_{0};
    SchedulerConfig::HostWritePolicy write_policy_{SchedulerConfig::HostWritePolicy::kWriteThrough};
    std::vector<std::string> group_ids_{"full", "state0"};
    // A sliding-window group "swa" of this many tokens when positive.
    std::int32_t window_tokens_{0};
};

// An idle conversation X, then A's three turns, all stored to the Host
// (write-through), which then has one free block. A filler turn needs two:
// without demotion the Host's oldest entry leaves, one X's next turn needs;
// with it the checkpoint two turns back, which only a fork of A's first turn
// would resume at. A's next turn and a turn diverging after turn 2 resume
// from the Host either way.
TEST_CASE_METHOD(scheduler_test::Prepared<CheckpointDemotionSuite>,
                 "CheckpointDemotionSuite.TheCheckpointTwoTurnsBackLeavesTheHostBeforeAnIdleConversation") {
    for (const bool demote : {false, true}) {
        INFO(demote);
        Rebuild(demote, /*device_pages=*/257, /*host_pages=*/18);
        REQUIRE(Turn("x", XTurnOne()) == 0);
        ThreeTurns();
        // X: five pages and its checkpoint at 20, its prompt end being dead
        // (the in-forward checkpoint covers it); A: as many for turn 1, then a
        // page and a checkpoint a turn.
        REQUIRE(scheduler_->HostPoolCachedBlocks() == 16);
        REQUIRE(scheduler_->HostPoolFreeBlocks() == 1);
        {
            INFO("C(20)'s State on both tiers");
            CHECK(scheduler_->DemotedCheckpointEntries() == (demote ? 2u : 0u));
        }
        Turn("filler", MakeTokens(4, 9000));
        CHECK(scheduler_->GetHostCacheStats().host_evictions.lru.blocks == 1u);
        const std::pair<const char*, std::vector<std::int32_t>> probes[] = {
            {"a-next", ANext()}, {"a-diverging", ADiverging()}, {"a-fork", AFork()}, {"x-next", XNext()}};
        for (const auto& [probe, tokens] : probes) {
            INFO(probe);
            REQUIRE(scheduler_->ClearL1Cache());
            const std::int32_t resumed = ProbeResume(probe, tokens);
            if (probe == std::string{"a-next"}) {
                CHECK(resumed == 28);
            } else if (probe == std::string{"a-diverging"}) {
                {
                    INFO("the checkpoint one turn back stays");
                    CHECK(resumed == 24);
                }
            } else if (probe == std::string{"a-fork"}) {
                CHECK(resumed == (demote ? 0 : 20));
            } else {
                {
                    INFO("the idle conversation stays whole under demotion");
                    CHECK(resumed == (demote ? 20 : 0));
                }
            }
        }
    }
}

// The same pressure on the Device alone: X and A's three turns leave three
// parents free, and a contender needs five. Without demotion its victims are
// X's oldest entries, its checkpoint at 20 among them (its prompt end is dead,
// never published), so a prompt extending X's resumes at nothing; with
// demotion the one victim is C(20)'s State entry, and that prompt resumes at
// X's checkpoint.
TEST_CASE_METHOD(scheduler_test::Prepared<CheckpointDemotionSuite>,
                 "CheckpointDemotionSuite.TheCheckpointTwoTurnsBackLeavesTheDeviceBeforeAnIdleConversation") {
    for (const bool demote : {false, true}) {
        for (const char* probe : {"a-next", "a-diverging", "a-fork", "x-extended"}) {
            INFO("demote=" << demote << " probe=" << probe);
            // Each probe runs on a fresh copy of the state: in a pool this
            // small a probe's own admission evicts.
            Rebuild(demote, /*device_pages=*/20, /*host_pages=*/0);
            REQUIRE(Turn("x", XTurnOne()) == 0);
            ThreeTurns();
            REQUIRE(scheduler_->EmptyLcmBlocks() == 3);
            Turn("contender", MakeTokens(8, 9000));
            CHECK(scheduler_->GetHostCacheStats().device_evictions.admission.blocks == (demote ? 1u : 2u));
            const std::string name{probe};
            if (name == "a-next") {
                CHECK(ProbeResume(probe, ANext()) == 28);
            } else if (name == "a-diverging") {
                CHECK(ProbeResume(probe, ADiverging()) == 24);
            } else if (name == "a-fork") {
                CHECK(ProbeResume(probe, AFork()) == (demote ? 0 : 20));
            } else {
                CHECK(ProbeResume(probe, Extend(XTurnOne(), 960, 4)) == (demote ? 20 : 0));
            }
        }
    }
}

// The same Device pressure under the write-back policy, the Host large: the
// contender's admission writes back what it evicts. Without demotion that is
// X's whole chain, a victim set that leaves whole: its five pages and its
// checkpoint at 20 (its prompt end is dead, never published); with demotion
// C(20)'s State entry, dropped instead of written back, so nothing reaches the
// Host.
TEST_CASE_METHOD(scheduler_test::Prepared<CheckpointDemotionSuite>,
                 "CheckpointDemotionSuite.UnderWriteBackTheDemotedCheckpointIsDroppedNotWrittenBack") {
    write_policy_ = SchedulerConfig::HostWritePolicy::kWriteBack;
    for (const bool demote : {false, true}) {
        INFO(demote);
        Rebuild(demote, /*device_pages=*/20, /*host_pages=*/65);
        REQUIRE(Turn("x", XTurnOne()) == 0);
        ThreeTurns();
        REQUIRE(scheduler_->EmptyLcmBlocks() == 3);
        {
            INFO("write-back stores nothing at publication");
            REQUIRE(scheduler_->HostPoolCachedBlocks() == 0);
        }
        CHECK(scheduler_->DemotedCheckpointEntries() == (demote ? 1u : 0u));
        Turn("contender", MakeTokens(8, 9000));
        const HostCacheStats stats = scheduler_->GetHostCacheStats();
        CHECK(scheduler_->HostPoolCachedBlocks() == (demote ? 0 : 6));
        {
            INFO("X's checkpoint at 20, or no State block");
            CHECK(stats.eviction_stores.blocks[1] == (demote ? 0u : 1u));
        }
        {
            INFO("C(20)'s State block");
            CHECK(stats.demoted_entries_not_written_back == (demote ? 1u : 0u));
        }
        {
            INFO("counted as the admission's");
            CHECK(stats.device_evictions.admission.blocks == (demote ? 1u : 6u));
        }
        CHECK(ProbeResume("x-next", XNext()) == 20);
    }
}

// What the Host holds once write-back evicted a whole conversation: A's three
// turns on a Device four parents larger than they take, then three
// contenders. From the Host alone A's next turn and a turn diverging after
// turn 2 resume either way, and a fork of turn 1 resumes at C(20) only without
// demotion: its demoted State entry was dropped, never written back.
TEST_CASE_METHOD(scheduler_test::Prepared<CheckpointDemotionSuite>,
                 "CheckpointDemotionSuite.UnderWriteBackTheHostGetsAllButTheDemotedCheckpoint") {
    write_policy_ = SchedulerConfig::HostWritePolicy::kWriteBack;
    for (const bool demote : {false, true}) {
        INFO(demote);
        Rebuild(demote, /*device_pages=*/15, /*host_pages=*/129);
        ThreeTurns();
        REQUIRE(scheduler_->EmptyLcmBlocks() == 4);
        for (const std::int32_t contender : {1, 2, 3}) {
            Turn("contender" + std::to_string(contender), MakeTokens(22, 1000 * (contender + 8)));
        }
        CHECK(scheduler_->GetHostCacheStats().demoted_entries_not_written_back == (demote ? 1u : 0u));
        const std::pair<const char*, std::vector<std::int32_t>> probes[] = {
            {"a-next", ANext()}, {"a-diverging", ADiverging()}, {"a-fork", AFork()}};
        for (const auto& [probe, tokens] : probes) {
            INFO(probe);
            REQUIRE(scheduler_->ClearL1Cache());
            const std::int32_t resumed = ProbeResume(probe, tokens);
            if (probe == std::string{"a-next"}) {
                CHECK(resumed == 28);
            } else if (probe == std::string{"a-diverging"}) {
                CHECK(resumed == 24);
            } else {
                {
                    INFO("C(20) never reaches the Host under demotion");
                    CHECK(resumed == (demote ? 0 : 20));
                }
            }
        }
    }
}

// Under the write-back policy, turn 3's own admission evicts C(20) and the
// test holds that copy's ACK past turn 3's finish. (The prompt ends being
// dead, C(20) is the one cached entry turn 3 does not hold.) The demotion then
// finds C(20) on neither tier but on its way to the Host, and dates it back
// there: it lands demoted, still resumable.
TEST_CASE_METHOD(scheduler_test::Prepared<CheckpointDemotionSuite>,
                 "CheckpointDemotionSuite.ACheckpointOnItsWayToTheHostIsDemotedThere") {
    write_policy_ = SchedulerConfig::HostWritePolicy::kWriteBack;
    for (const bool demote : {false, true}) {
        INFO(demote);
        Rebuild(demote, /*device_pages=*/12, /*host_pages=*/65);
        REQUIRE(Turn("a1", MakeTokens(22)) == 0);
        REQUIRE(Turn("a2", TurnTwo()) == 20);
        REQUIRE(scheduler_->EmptyLcmBlocks() == 3);
        std::vector<std::uint32_t> held;
        REQUIRE(Prefill("a3", TurnThree(), &held) == 24);
        {
            INFO("the write-back of C(20)");
            REQUIRE_FALSE(held.empty());
        }
        Finish("a3");
        {
            INFO("C(20), on its way to the Host");
            CHECK(scheduler_->DemotedCheckpointEntries() == (demote ? 1u : 0u));
        }
        for (const std::uint32_t op_id : held) {
            SendWriteBackDone(op_id);
        }
        // The Device kept the pages under it.
        {
            INFO("on the Host, demoted rather than dropped");
            CHECK(ProbeResume("a-fork", AFork()) == 20);
        }
    }
}

// A third turn that renders turn 2's new tokens anew resumes at C(20), which
// turn 1 wrote resuming at nothing: nothing lies two turns back, and both
// newer checkpoints stay resumable.
TEST_CASE_METHOD(scheduler_test::Prepared<CheckpointDemotionSuite>,
                 "CheckpointDemotionSuite.ATurnResumingOneTurnBackDemotesNothing") {
    Rebuild(/*demote=*/true, /*device_pages=*/257, /*host_pages=*/65);
    REQUIRE(Turn("a1", MakeTokens(22)) == 0);
    REQUIRE(Turn("a2", TurnTwo()) == 20);
    const std::vector<std::int32_t> a3 = Extend(Extend(MakeTokens(21), 550, 4), 600, 4);
    REQUIRE(Turn("a3", a3) == 20);
    CHECK(scheduler_->DemotedCheckpointEntries() == 0u);
    REQUIRE(scheduler_->ClearL1Cache());
    CHECK(ProbeResume("a3-next", Extend(First(a3, 28), 700, 5)) == 28);
    REQUIRE(scheduler_->ClearL1Cache());
    CHECK(ProbeResume("a-diverging", ADiverging()) == 24);
}

// A shared prefix's junction checkpoint is no in-forward checkpoint, so no
// turn that resumed from it demotes it, while each user's own chain demotes
// its first turn's checkpoint. User 3's second turn finds the junction two
// turns back with only user 3 resumed there, so the exact counts check it:
// user 4's hit at 12 would end a demotion before the final probe.
TEST_CASE_METHOD(scheduler_test::Prepared<CheckpointDemotionSuite>,
                 "CheckpointDemotionSuite.ASharedJunctionIsNeverDemoted") {
    Rebuild(/*demote=*/true, /*device_pages=*/257, /*host_pages=*/129);
    const std::vector<std::int32_t> shared = MakeTokens(12);
    REQUIRE(Turn("u1", Extend(shared, 1000, 10)) == 0);  // C(20) of u1
    REQUIRE(Turn("u2", Extend(shared, 2000, 10)) == 0);  // KV to 12: the first chunk ends at the junction 12
    std::uint64_t demoted = 0;
    for (const std::int32_t user : {3, 4, 5}) {
        INFO(user);
        const std::vector<std::int32_t> first = Extend(shared, 1000 * user, 10);
        REQUIRE(Turn("u" + std::to_string(user), first) == 12);
        const std::vector<std::int32_t> second = Extend(First(first, 21), 100 * user, 8);
        REQUIRE(Turn("u" + std::to_string(user) + "b", second) == 20);
        {
            INFO("the junction two turns back stays");
            CHECK(scheduler_->DemotedCheckpointEntries() == demoted);
        }
        REQUIRE(Turn("u" + std::to_string(user) + "c", Extend(First(second, 28), 50 * user, 5)) == 28);
        {
            INFO("the user's own C(20) on both tiers");
            CHECK(scheduler_->DemotedCheckpointEntries() - demoted == 2u);
        }
        demoted = scheduler_->DemotedCheckpointEntries();
    }
    REQUIRE(scheduler_->ClearL1Cache());
    {
        INFO("the junction at 12 still serves a new user");
        CHECK(ProbeResume("u9", Extend(shared, 9000, 10)) == 12);
    }
}

// A 21-token system prompt S: a cold request S + 1 writes its in-forward
// checkpoint at 20, inside S. A conversation's first two turns both resume
// there, so its third, resuming at its own C(24), finds C(20) shared and
// leaves it.
TEST_CASE_METHOD(scheduler_test::Prepared<CheckpointDemotionSuite>,
                 "CheckpointDemotionSuite.ACheckpointTwoRequestsResumedFromStays") {
    Rebuild(/*demote=*/true, /*device_pages=*/257, /*host_pages=*/0);
    const std::vector<std::int32_t> system = MakeTokens(21);
    REQUIRE(Turn("c1", Extend(system, 1000, 1)) == 0);
    REQUIRE(Turn("u2a", Extend(system, 2000, 1)) == 20);
    const std::vector<std::int32_t> u2b = Extend(Extend(system, 2100, 1), 3000, 4);
    REQUIRE(Turn("u2b", u2b) == 20);
    REQUIRE(Turn("u2c", Extend(First(u2b, 24), 4000, 5)) == 24);
    CHECK(scheduler_->DemotedCheckpointEntries() == 0u);
}

// Between A's turns 2 and 3 a 20-token prompt, A's first 20 tokens, ends at
// C(20) and publishes its end state there: only turn 2 resumed at C(20), but
// another request used it since, so turn 3 leaves it.
TEST_CASE_METHOD(scheduler_test::Prepared<CheckpointDemotionSuite>,
                 "CheckpointDemotionSuite.ACheckpointAnotherRequestRepublishedStays") {
    Rebuild(/*demote=*/true, /*device_pages=*/257, /*host_pages=*/0);
    REQUIRE(Turn("a1", MakeTokens(22)) == 0);
    REQUIRE(Turn("a2", TurnTwo()) == 20);
    REQUIRE(Turn("b", MakeTokens(20)) == 0);
    REQUIRE(Turn("a3", TurnThree()) == 24);
    CHECK(scheduler_->DemotedCheckpointEntries() == 0u);
}

// With a one-page sliding window the demotion also takes the window block
// behind C(20), [16, 20), never the windows the newer checkpoints resume with.
TEST_CASE_METHOD(scheduler_test::Prepared<CheckpointDemotionSuite>,
                 "CheckpointDemotionSuite.TheWindowBehindTheCheckpointIsDemotedWithIt") {
    window_tokens_ = kP;
    for (const bool demote : {false, true}) {
        INFO(demote);
        Rebuild(demote, /*device_pages=*/257, /*host_pages=*/0);
        ThreeTurns();
        {
            INFO("C(20)'s State and its window");
            CHECK(scheduler_->DemotedCheckpointEntries() == (demote ? 2u : 0u));
        }
        CHECK(ProbeResume("a-next", ANext()) == 28);
        CHECK(ProbeResume("a-diverging", ADiverging()) == 24);
        {
            INFO("demoted, not evicted");
            CHECK(ProbeResume("a-fork", AFork()) == 20);
        }
    }
}

// A window two pages wide: the one behind C(20) is [12, 20), the one C(24)
// resumes with [16, 24). The demotion takes [12, 16) alone, so pressure that
// evicts everything demoted leaves a turn diverging after turn 2 its window.
TEST_CASE_METHOD(scheduler_test::Prepared<CheckpointDemotionSuite>,
                 "CheckpointDemotionSuite.TheCheckpointOneTurnBackKeepsItsWindow") {
    window_tokens_ = 2 * kP;
    for (const bool demote : {false, true}) {
        INFO(demote);
        Rebuild(demote, /*device_pages=*/257, /*host_pages=*/0);
        ThreeTurns();
        {
            INFO("C(20)'s State and [12, 16)");
            CHECK(scheduler_->DemotedCheckpointEntries() == (demote ? 2u : 0u));
        }
        CHECK(ProbeResume("a-diverging", ADiverging()) == 24);
    }
}

// The fused role publishes the in-forward checkpoint at the first decode and
// finishes after decoding; its finish demotes two turns back as well.
TEST_CASE_METHOD(scheduler_test::Prepared<CheckpointDemotionSuite>,
                 "CheckpointDemotionSuite.AFusedFinishDemotesTheCheckpointTwoTurnsBack") {
    role_ = Role::kFused;
    for (const bool demote : {false, true}) {
        INFO(demote);
        Rebuild(demote, /*device_pages=*/257, /*host_pages=*/0);
        ThreeTurns();
        CHECK(scheduler_->DemotedCheckpointEntries() == (demote ? 1u : 0u));
        CHECK(ProbeResume("a-next", ANext()) == 28);
        {
            INFO("demoted, not evicted");
            CHECK(ProbeResume("a-fork", AFork()) == 20);
        }
    }
}

// The contender forces out one of A's checkpoints. A fork that only
// shares 21 tokens cannot use the new checkpoint at 24.
TEST_CASE_METHOD(scheduler_test::Prepared<CheckpointDemotionSuite>,
                 "CheckpointDemotionSuite.AShortReplyKeepsTheResumedPrefixUnderPressure") {
    role_ = Role::kFused;
    device_pages_ = 20;
    config_ = WithHostPackingFromDevice(MakeConfig());
    using Limits = CheckpointRetentionHints::ShortReplyLimits;
    const auto fork_after = [&](std::optional<Limits> limits, std::int32_t reply_tokens) {
        config_.checkpoint_retention_short_reply = limits;
        scheduler_ = std::make_unique<Scheduler>(config_);
        CHECK(Turn("a1", MakeTokens(22)) == 0);
        CHECK(Prefill("a2", TurnTwo()) == 20);
        for (std::int32_t i = 1; i < reply_tokens; ++i) {
            AckWriteBacks(PlanOnce());
            SendForwardDone("a2", {901});
        }
        SendFinish("a2");
        Turn("contender", MakeTokens(8, 9000));
        return ProbeResume("fork", AFork());
    };
    CHECK(fork_after(std::nullopt, 2) == 0);
    CHECK(fork_after(Limits{20, 4, 2}, 2) == 20);
    CHECK(fork_after(Limits{21, 4, 2}, 2) == 0);
    CHECK(fork_after(Limits{20, 3, 2}, 2) == 0);
    CHECK(fork_after(Limits{20, 4, 2}, 3) == 0);
}

TEST_CASE_METHOD(scheduler_test::Prepared<CheckpointDemotionSuite>,
                 "CheckpointDemotionSuite.AShortReplyDemotesOnlyUnsharedStateAcrossBothTiers") {
    role_ = Role::kFused;
    group_ids_ = {"full", "state0", "state1"};
    window_tokens_ = 2 * kP;
    host_pages_ = 65;
    write_policy_ = SchedulerConfig::HostWritePolicy::kWriteBack;
    Request prompt({.request_id = "a2", .tokens = TurnTwo()}, kP, /*awaits_bootstrap=*/false);
    const auto hashes = prompt.PromptPrefixHashes();
    const auto prior = Key(hashes[20 / kP - 1], 1);
    const auto latest = Key(hashes.back(), 1);
    const auto sibling = Key(hashes.back(), 2);
    config_ = WithHostPackingFromDevice(MakeConfig());
    config_.checkpoint_retention_short_reply = {20, 4, 2};
    enum Scenario { kEligible, kDeviceReader, kHostReader, kNewerHost, kMissingWindow };
    for (const auto scenario : {kEligible, kDeviceReader, kHostReader, kNewerHost, kMissingWindow}) {
        CAPTURE(scenario);
        scheduler_ = std::make_unique<Scheduler>(config_);
        REQUIRE(Turn("a1", MakeTokens(22)) == 0);
        REQUIRE(Prefill("a2", TurnTwo()) == 20);
        const auto decode = PlanOnce();
        REQUIRE(FindForwardBatch(decode) != nullptr);
        SendForwardDone("a2", {901});
        auto& cache = SchedulerTestAccess::Coordinator(*scheduler_);
        const auto& device = SchedulerTestAccess::Pool(*scheduler_);
        auto& host = *CacheCoordinatorTestAccess::Store(cache).HostPool();
        const auto& states = cache.GroupPrefixIndex(1);
        const auto& siblings = cache.GroupPrefixIndex(2);
        const auto before = siblings.Inspect(device, sibling);
        REQUIRE(before);
        // A reader or a newer access in just the second State group protects all copies.
        auto reader = host.AcquireBlock(2);
        cache.Host().CacheHostBlock(reader, sibling, before->metadata);
        if (scenario != kHostReader) reader.reset();
        if (scenario == kDeviceReader) reader = siblings.Find(device, sibling);
        if (scenario == kNewerHost) cache.Host().TouchHostKeys(std::span{&sibling, 1});
        if (scenario == kMissingWindow) {
            // Only the old window needs [12, 16).
            const auto page = CacheCoordinatorTestAccess::DeviceLocationOf(cache, 3, Key(hashes[16 / kP - 1], 3));
            REQUIRE(page);
            REQUIRE(CacheCoordinatorTestAccess::EvictCachedBlock(cache, 3, *page));
        }
        SendFinish("a2");

        const bool demote = scenario == kEligible;
        CHECK(scheduler_->DemotedCheckpointEntries() == (demote ? 3u : 0u));
        CHECK(states.Inspect(device, latest).value().metadata.demoted == demote);
        CHECK(siblings.Inspect(host, sibling).value().metadata.demoted == demote);
        const auto refreshed = states.Inspect(device, demote ? prior : latest);
        REQUIRE(refreshed);
        CHECK(refreshed->metadata.eviction.last_access_epoch > before->metadata.max_access_epoch);
        CHECK(ProbeResume("same", TurnTwo()) == 24);
    }
}

// Only in-forward checkpoints are ever demoted: the flag requires them,
// except on the D role, which computes no prompt and takes the flag as a
// no-op, as does a model without State groups.
TEST_CASE_METHOD(scheduler_test::Prepared<CheckpointDemotionSuite>,
                 "CheckpointDemotionSuite.TheFlagRequiresInForwardCheckpointsAndActsOnlyWithStateGroups") {
    in_forward_ = false;
    CHECK_THROWS_AS(Rebuild(/*demote=*/true, /*device_pages=*/257, /*host_pages=*/0), std::invalid_argument);
    role_ = Role::kD;
    CHECK_NOTHROW(Rebuild(/*demote=*/true, /*device_pages=*/257, /*host_pages=*/0));
    role_ = Role::kP;
    in_forward_ = true;
    group_ids_ = {"full"};
    Rebuild(/*demote=*/true, /*device_pages=*/257, /*host_pages=*/0);
    ThreeTurns();
    CHECK(scheduler_->DemotedCheckpointEntries() == 0u);
}

}  // namespace
}  // namespace tokenspeed::test
