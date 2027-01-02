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

#include "scheduler/kv_cache_events.h"
#include "integration_test_helper.h"
#include <array>
#include <limits>

#include "scheduler_test.h"
#include <optional>
#include <random>
#include <set>
#include <tuple>
#include <vector>

namespace tokenspeed::test {
namespace {
KvCacheEvent Store(std::uint64_t hash, std::optional<std::uint64_t> parent, std::vector<std::int32_t> tokens) {
    return KvBlockStoredEvent{
        .block_hashes = {hash}, .parent_block_hash = parent, .token_ids = std::move(tokens), .block_size = 2};
}
KvCacheEvent Remove(std::uint64_t hash) {
    return KvBlockRemovedEvent{.block_hashes = {hash}};
}
std::vector<std::uint64_t> Hashes(const std::vector<KvCacheEvent>& events, bool stored) {
    std::vector<std::uint64_t> hashes;
    for (const auto& event : events) {
        CHECK(std::holds_alternative<KvBlockStoredEvent>(event) == stored);
        std::visit(
            [&](const auto& data) { hashes.insert(hashes.end(), data.block_hashes.begin(), data.block_hashes.end()); },
            event);
    }
    return hashes;
}
constexpr std::array<bool, kNumKvEventMedia> kOnDevice{true, false};
constexpr std::array<bool, kNumKvEventMedia> kOnHost{false, true};
constexpr std::array<bool, kNumKvEventMedia> kOnBoth{true, true};

KvEventDescriptorRef Descriptor(std::uint64_t hash, std::optional<std::uint64_t> parent) {
    return std::make_shared<const KvEventDescriptor>(
        KvEventDescriptor{hash, parent, {static_cast<std::int32_t>(hash)}, 1});
}

KvEventMutation Resident(std::uint64_t hash, std::optional<std::uint64_t> parent,
                         std::array<bool, kNumKvEventMedia> media) {
    return KvEventMutation{hash, Descriptor(hash, parent), media};
}

KvEventMutation Gone(std::uint64_t hash) {
    return KvEventMutation{hash, {}, {}};
}

// (stored, medium, hash) per event, in batch order.
std::vector<std::tuple<bool, KvEventMedium, std::uint64_t>> Feed(const KvEventBatch& batch) {
    std::vector<std::tuple<bool, KvEventMedium, std::uint64_t>> feed;
    for (const auto& event : batch.ToEvents()) {
        if (const auto* stored = std::get_if<KvBlockStoredEvent>(&event)) {
            feed.emplace_back(true, stored->medium, stored->block_hashes.front());
        } else {
            const auto& removed = std::get<KvBlockRemovedEvent>(event);
            feed.emplace_back(false, removed.medium, removed.block_hashes.front());
        }
    }
    return feed;
}

constexpr auto kD = KvEventMedium::kDevice;
constexpr auto kH = KvEventMedium::kHost;
constexpr auto kK = KvEventMedium::kDisk;
constexpr std::array<bool, kNumKvEventMedia> kOnDisk{false, false, true};
}  // namespace

TEST_CASE("KvEventPrefixView.ADiskChainContinuesAPrefixFromAnyMedium") {
    KvEventPrefixView view;
    // Device, then Host, then Disk: a router continues one prefix down them.
    const std::array chain{Resident(1, std::nullopt, kOnDevice), Resident(2, 1, kOnHost), Resident(3, 2, kOnDisk)};
    CHECK(Feed(view.ApplyMutations(chain)) ==
          (std::vector<std::tuple<bool, KvEventMedium, std::uint64_t>>{{true, kD, 1}, {true, kH, 2}, {true, kK, 3}}));
    // A Disk boundary whose parent is out nowhere is not out either.
    const std::array orphan{Resident(5, 4, kOnDisk)};
    CHECK(view.ApplyMutations(orphan).Empty());
    const std::array middle_gone{Gone(2)};
    CHECK(Feed(view.ApplyMutations(middle_gone)) ==
          (std::vector<std::tuple<bool, KvEventMedium, std::uint64_t>>{{false, kK, 3}, {false, kH, 2}}));
}

TEST_CASE("KvEventPrefixView.AHostBoundaryUnderADeviceParentIsOutOnTheHost") {
    KvEventPrefixView view;
    const std::array mutations{Resident(2, 1, kOnHost), Resident(1, std::nullopt, kOnDevice)};
    // Under write-back the tiers hold complementary parts of one prefix.
    CHECK(Feed(view.ApplyMutations(mutations)) ==
          (std::vector<std::tuple<bool, KvEventMedium, std::uint64_t>>{{true, kD, 1}, {true, kH, 2}}));
    // The Device stream stays closed on the Device: a Device child of a Host
    // parent is not out there, but is on no other medium either.
    const std::array child{Resident(3, 2, kOnDevice)};
    CHECK(view.ApplyMutations(child).Empty());
}

TEST_CASE("KvEventPrefixView.AHostBoundaryWhoseParentIsOutNowhereIsNotOut") {
    KvEventPrefixView view;
    // The Device parent is out on no stream: its own parent is on the Host
    // only, so the Device stream cannot hold it, and it is not on the Host.
    const std::array chain{Resident(1, std::nullopt, kOnHost), Resident(2, 1, kOnDevice), Resident(3, 2, kOnHost)};
    CHECK(Feed(view.ApplyMutations(chain)) ==
          (std::vector<std::tuple<bool, KvEventMedium, std::uint64_t>>{{true, kH, 1}}));
    // Once the parent reaches the Host too, the child follows.
    const std::array copied{Resident(2, 1, kOnBoth)};
    CHECK(Feed(view.ApplyMutations(copied)) ==
          (std::vector<std::tuple<bool, KvEventMedium, std::uint64_t>>{{true, kH, 2}, {true, kH, 3}}));
}

TEST_CASE("KvEventPrefixView.AHostChainFollowsItsAncestorsOnEitherMedium") {
    KvEventPrefixView view;
    const std::array initial{Resident(1, std::nullopt, kOnDevice), Resident(2, 1, kOnHost), Resident(3, 2, kOnHost)};
    CHECK(Feed(view.ApplyMutations(initial)).size() == 3u);
    // The root leaves both media: its Host descendants are no longer reachable.
    const std::array root_gone{Gone(1)};
    CHECK(Feed(view.ApplyMutations(root_gone)) == (std::vector<std::tuple<bool, KvEventMedium, std::uint64_t>>{
                                                      {false, kH, 3}, {false, kH, 2}, {false, kD, 1}}));
    // It comes back on the Host: the chain is out on the Host again.
    const std::array root_back{Resident(1, std::nullopt, kOnHost)};
    CHECK(Feed(view.ApplyMutations(root_back)) ==
          (std::vector<std::tuple<bool, KvEventMedium, std::uint64_t>>{{true, kH, 1}, {true, kH, 2}, {true, kH, 3}}));
}

TEST_CASE("KvEventPrefixView.AWriteBackMovesABoundaryFromOneStreamToTheOther") {
    KvEventPrefixView view;
    const std::array cached{Resident(1, std::nullopt, kOnDevice), Resident(2, 1, kOnDevice)};
    CHECK(Feed(view.ApplyMutations(cached)).size() == 2u);
    // Write-through: both media at once, two events for one boundary.
    const std::array copied{Resident(2, 1, kOnBoth)};
    CHECK(Feed(view.ApplyMutations(copied)) ==
          (std::vector<std::tuple<bool, KvEventMedium, std::uint64_t>>{{true, kH, 2}}));
    // The Device copy leaves: removals come first, leaf-first.
    const std::array evicted{Resident(2, 1, kOnHost), Resident(1, std::nullopt, kOnHost)};
    CHECK(Feed(view.ApplyMutations(evicted)) ==
          (std::vector<std::tuple<bool, KvEventMedium, std::uint64_t>>{{false, kD, 2}, {false, kD, 1}, {true, kH, 1}}));
    {
        INFO("a stored boundary names where it is resident");
        CHECK_THROWS_AS(view.ApplyMutations(std::array{KvEventMutation{4, Descriptor(4, std::nullopt), {}}}),
                        std::invalid_argument);
    }
}

TEST_CASE("KvEventPrefixView.SparseMutationsEmitOnlyFinalVisibilityChanges") {
    KvEventPrefixView view;
    const std::array initial{Resident(1, std::nullopt, kOnDevice), Resident(2, 1, kOnDevice)};
    REQUIRE(view.ApplyMutations(initial).Size() == 2u);
    // The new leaf can be visited before the root's withdrawal reaches it
    // through the unchanged middle page.
    const std::array withdraw{Gone(1), Resident(3, 2, kOnHost), Resident(3, 2, kOnDisk)};
    CHECK(Feed(view.ApplyMutations(withdraw)) ==
          (std::vector<std::tuple<bool, KvEventMedium, std::uint64_t>>{{false, kD, 2}, {false, kD, 1}}));
    const std::array restore{Resident(1, std::nullopt, kOnDevice)};
    CHECK(Feed(view.ApplyMutations(restore)) ==
          (std::vector<std::tuple<bool, KvEventMedium, std::uint64_t>>{{true, kD, 1}, {true, kD, 2}, {true, kK, 3}}));
}

TEST_CASE("KvEventPrefixView.EmptyBatchAndSameRoundParentAndMultipleChildrenUpdateWithoutFullSubtreeWalk") {
    KvEventPrefixView view;
    CHECK(view.ApplyMutations({}).Empty());
    constexpr std::array<bool, kNumKvEventMedia> kHostAndDisk{false, true, true};
    const std::array initial{
        Resident(1, std::nullopt, kOnHost),
        Resident(2, 1, kOnHost),
        Resident(3, 1, kOnHost),
        Resident(4, 2, kOnHost),
    };
    REQUIRE(view.ApplyMutations(initial).Size() == 4u);

    // Parent 1 mutates from Host -> Host+Disk (device/any visibility unchanged,
    // so propagate_all is false), while sibling children 2 and 3 also mutate in
    // the same batch and grandchild 4 stays untouched.
    const std::array batch{
        Resident(1, std::nullopt, kHostAndDisk),
        Resident(2, 1, kHostAndDisk),
        Resident(3, 1, kOnDisk),
    };
    CHECK(Feed(view.ApplyMutations(batch)) == (std::vector<std::tuple<bool, KvEventMedium, std::uint64_t>>{
                                                  {false, kH, 3}, {true, kK, 1}, {true, kK, 2}, {true, kK, 3}}));
    CHECK(view.ApplyMutations({}).Empty());
}

TEST_CASE("KvEventPrefixView.TheMediumSurvivesTheBatchColumns") {
    const std::vector<KvCacheEvent> events{
        KvBlockStoredEvent{
            .block_hashes = {7}, .parent_block_hash = 3, .token_ids = {1}, .block_size = 1, .medium = kH},
        KvBlockRemovedEvent{.block_hashes = {3}, .medium = kH},
        KvBlockRemovedEvent{.block_hashes = {5}},
    };
    const KvEventBatch batch = KvEventBatch::FromEvents(events);
    CHECK(std::vector<std::uint8_t>(batch.Media().begin(), batch.Media().end()) ==
          (std::vector<std::uint8_t>{1, 1, 0}));
    const auto restored = batch.ToEvents();
    CHECK(std::get<KvBlockStoredEvent>(restored[0]).medium == kH);
    CHECK(std::get<KvBlockRemovedEvent>(restored[1]).medium == kH);
    {
        INFO("the Device is the default");
        CHECK(std::get<KvBlockRemovedEvent>(restored[2]).medium == kD);
    }
}

TEST_CASE("KvEventPrefixView.MiddleEvictionWithdrawsAndRestoresResidentDescendants") {
    KvEventPrefixView view;
    CHECK(Hashes(view.Apply({Store(1, {}, {1, 2}), Store(2, 1, {3, 4}), Store(3, 2, {5, 6})}), true) ==
          (std::vector<std::uint64_t>{1, 2, 3}));
    CHECK(Hashes(view.Apply({Remove(2)}), false) == (std::vector<std::uint64_t>{3, 2}));
    const auto restored = view.Apply({Store(2, 1, {3, 4})});
    CHECK(Hashes(restored, true) == (std::vector<std::uint64_t>{2, 3}));
    CHECK(std::get<KvBlockStoredEvent>(restored.back()).token_ids == (std::vector<std::int32_t>{5, 6}));
    CHECK(std::get<KvBlockStoredEvent>(restored.back()).parent_block_hash == 2u);
    CHECK(Hashes(view.Apply({Store(4, 3, {7, 8})}), true) == (std::vector<std::uint64_t>{4}));
}

TEST_CASE("KvEventPrefixView.MissingAncestorHidesNewBranchesAndShortTailsUntilRestore") {
    KvEventPrefixView view;
    view.Apply({Store(1, {}, {1, 2}), Store(2, 1, {3, 4}), Store(3, 2, {5})});
    CHECK(Hashes(view.Apply({Remove(1)}), false) == (std::vector<std::uint64_t>{3, 2, 1}));
    CHECK(view.Apply({Store(4, 2, {6, 7}), Remove(3)}).empty());
    CHECK(Hashes(view.Apply({Store(1, {}, {1, 2})}), true) == (std::vector<std::uint64_t>{1, 2, 4}));
    const auto tail = view.Apply({Store(3, 2, {5})});
    CHECK(std::get<KvBlockStoredEvent>(tail.front()).token_ids == (std::vector<std::int32_t>{5}));
}

TEST_CASE("KvEventPrefixView.CoalescesNetChangesAndWaitsForEveryMissingAncestor") {
    KvEventPrefixView view;
    view.Apply({Store(1, {}, {1, 2}), Store(2, 1, {3, 4}), Store(3, 2, {5, 6})});
    CHECK(view.Apply({Remove(2), Store(2, 1, {3, 4})}).empty());
    CHECK(Hashes(view.Apply({Remove(1), Remove(2)}), false) == (std::vector<std::uint64_t>{3, 2, 1}));
    CHECK(view.Apply({Store(2, 1, {3, 4})}).empty());
    CHECK(Hashes(view.Apply({Store(1, {}, {1, 2})}), true) == (std::vector<std::uint64_t>{1, 2, 3}));
}

TEST_CASE("KvEventPrefixView.AcceptsChildrenBeforeParentsAndForgetsFullyRemovedChains") {
    KvEventPrefixView view;
    CHECK(view.Apply({Store(3, 2, {5, 6})}).empty());
    CHECK(view.Apply({Store(2, 1, {3, 4})}).empty());
    CHECK(Hashes(view.Apply({Store(1, {}, {1, 2})}), true) == (std::vector<std::uint64_t>{1, 2, 3}));
    CHECK(Hashes(view.Apply({Remove(1), Remove(2), Remove(3)}), false) == (std::vector<std::uint64_t>{3, 2, 1}));
    CHECK(view.Apply({Remove(3)}).empty());
    CHECK(Hashes(view.Apply({Store(1, {}, {1, 2})}), true) == (std::vector<std::uint64_t>{1}));
}
TEST_CASE("KvEventPrefixView.RandomBatchesMatchResidentAncestorClosure") {
    KvEventPrefixView view;
    std::array<bool, 64> resident{};
    std::set<std::uint64_t> visible;
    std::mt19937 random(42);
    for (int step = 0; step < 500; ++step) {
        std::vector<KvCacheEvent> batch;
        for (int change = 0; change < 8; ++change) {
            const std::uint64_t hash = 1 + random() % 63;
            resident[hash] = random() % 2;
            if (resident[hash]) {
                batch.push_back(Store(hash, hash == 1 ? std::nullopt : std::optional<std::uint64_t>(hash / 2),
                                      {static_cast<std::int32_t>(hash), 0}));
            } else {
                batch.push_back(Remove(hash));
            }
        }
        for (const auto& event : view.Apply(std::move(batch))) {
            if (const auto* stored = std::get_if<KvBlockStoredEvent>(&event)) {
                if (stored->parent_block_hash) {
                    CHECK(visible.contains(*stored->parent_block_hash));
                }
                CHECK(visible.insert(stored->block_hashes.front()).second);
            } else {
                const auto hash = std::get<KvBlockRemovedEvent>(event).block_hashes.front();
                CHECK_FALSE(visible.contains(hash * 2));
                CHECK_FALSE(visible.contains(hash * 2 + 1));
                CHECK(visible.erase(hash) == 1u);
            }
        }
        std::set<std::uint64_t> expected;
        for (std::uint64_t hash = 1; hash < resident.size(); ++hash) {
            if (resident[hash] && (hash == 1 || expected.contains(hash / 2))) expected.insert(hash);
        }
        {
            INFO("batch " << step);
            CHECK(visible == expected);
        }
    }
}
TEST_CASE("KvEventBatch.PreservesMultiHashPayloadsParentZeroAndEmptyBatches") {
    const std::vector<KvCacheEvent> original{
        KvBlockStoredEvent{.block_hashes = {0, std::numeric_limits<std::uint64_t>::max()},
                           .parent_block_hash = 0,
                           .token_ids = {0, 2147483647},
                           .block_size = 2},
        KvBlockRemovedEvent{.block_hashes = {17, 29}}};
    const auto batch = KvEventBatch::FromEvents(original);
    const auto restored = batch.ToEvents();
    REQUIRE(restored.size() == 2u);
    const auto& stored = std::get<KvBlockStoredEvent>(restored[0]);
    CHECK(stored.block_hashes == (std::vector<std::uint64_t>{0, std::numeric_limits<std::uint64_t>::max()}));
    CHECK(stored.parent_block_hash == 0u);
    CHECK(stored.token_ids == (std::vector<std::int32_t>{0, 2147483647}));
    CHECK(std::get<KvBlockRemovedEvent>(restored[1]).block_hashes == (std::vector<std::uint64_t>{17, 29}));
    CHECK(KvEventBatch{}.ToEvents().empty());
    KvEventBatch empty;
    CHECK_THROWS_AS(empty.Reserve(std::numeric_limits<std::size_t>::max(), 0, 0), std::length_error);
    CHECK(empty.Empty());
}

TEST_CASE("KvEventPrefixView.SnapshotsSurviveFurtherMutationsAndTheRoutingView") {
    KvEventBatch snapshot;
    {
        KvEventPrefixView view;
        const auto parent = std::make_shared<const KvEventDescriptor>(KvEventDescriptor{1, {}, {1, 2}, 2});
        const auto child = std::make_shared<const KvEventDescriptor>(KvEventDescriptor{2, 1, {3}, 2});
        const std::array initial{KvEventMutation{2, child, {true, false}}, KvEventMutation{1, parent, {true, false}}};
        snapshot = view.ApplyMutations(initial);
        const std::array removed{KvEventMutation{1, {}, {}}, KvEventMutation{2, {}, {}}};
        CHECK(Hashes(view.ApplyMutations(removed).ToEvents(), false) == (std::vector<std::uint64_t>{2, 1}));
    }
    const auto events = snapshot.ToEvents();
    CHECK(Hashes(events, true) == (std::vector<std::uint64_t>{1, 2}));
    CHECK(std::get<KvBlockStoredEvent>(events[0]).token_ids == (std::vector<std::int32_t>{1, 2}));
    CHECK(std::get<KvBlockStoredEvent>(events[1]).token_ids == (std::vector<std::int32_t>{3}));
}

class KvEventSnapshotTestSuite : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        auto config = SchedulerTestSuite::MakeConfig();
        config.disable_l2_cache = true;
        config.enable_l3_storage = false;
        config.enable_kv_cache_events = true;
        return config;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<KvEventSnapshotTestSuite>,
                 "KvEventSnapshotTestSuite.ADrainedBatchOwnsNoCacheOrRequestResources") {
    Submit(RequestSpec{.request_id = "r", .tokens = {1, 2, 3, 4}});
    PlanOnce();
    SendForwardDone("r", {5});
    SendFinish("r");
    PlanOnce();
    const auto snapshot = scheduler_->DrainKvEventBatch();
    REQUIRE(snapshot.Size() == 2u);
    CHECK(scheduler_->ClearCache());
    CHECK(scheduler_->ActiveLcmBlocks() == 0);
    const auto removed = scheduler_->DrainKvEventBatch().ToEvents();
    REQUIRE(removed.size() == 2u);

    Submit(RequestSpec{.request_id = "r", .tokens = {11, 12, 13, 14}});
    PlanOnce();
    SendForwardDone("r", {15});
    SendFinish("r");
    PlanOnce();
    scheduler_->DrainKvEventBatch();
    CHECK(scheduler_->ClearCache());
    const auto before = snapshot.ToEvents();
    CHECK(std::get<KvBlockStoredEvent>(before[0]).token_ids == (std::vector<std::int32_t>{1, 2}));
    CHECK(std::get<KvBlockStoredEvent>(before[1]).token_ids == (std::vector<std::int32_t>{3, 4}));
}

TEST_CASE("KvEventPrefixView.LargeMultiChainBucketSortAndNodeReusePreserveExactOrder") {
    KvEventPrefixView view;
    CHECK(view.ApplyMutations({}).Empty());

    // 4 independent chains x 32 blocks = 128 blocks (>64 bucket-sort threshold),
    // inserted in reversed depth order with mixed media.
    std::vector<KvEventMutation> stores;
    stores.reserve(128);
    for (int depth = 31; depth >= 0; --depth) {
        for (int chain = 3; chain >= 0; --chain) {
            const std::uint64_t hash =
                static_cast<std::uint64_t>(chain + 1) * 1000u + static_cast<std::uint64_t>(depth);
            const std::optional<std::uint64_t> parent =
                depth == 0 ? std::nullopt : std::optional<std::uint64_t>{hash - 1};
            const auto media = (chain % 2 == 0) ? kOnDevice : kOnBoth;
            stores.push_back(Resident(hash, parent, media));
        }
    }
    const auto stored_feed = Feed(view.ApplyMutations(stores));
    REQUIRE(stored_feed.size() == 192u);  // 2 Device-only chains (64) + 2 Device+Host chains (128).
    // Verify strictly ascending (depth, medium, hash).
    for (std::size_t i = 1; i < stored_feed.size(); ++i) {
        const auto [s0, m0, h0] = stored_feed[i - 1];
        const auto [s1, m1, h1] = stored_feed[i];
        CHECK((s0 && s1));
        const auto key0 = std::tuple{h0 % 1000u, static_cast<std::uint8_t>(m0), h0};
        const auto key1 = std::tuple{h1 % 1000u, static_cast<std::uint8_t>(m1), h1};
        {
            INFO("out-of-order stored event at index " << i);
            CHECK(key0 < key1);
        }
    }

    // Remove all 4 roots: cascades 192 removals in strictly descending (depth, medium, hash),
    // then prunes all nodes back into the freelist.
    std::vector<KvEventMutation> removals;
    removals.reserve(128);
    for (int chain = 0; chain < 4; ++chain) {
        for (int depth = 0; depth < 32; ++depth) {
            removals.push_back(Gone(static_cast<std::uint64_t>(chain + 1) * 1000u + static_cast<std::uint64_t>(depth)));
        }
    }
    const auto removed_feed = Feed(view.ApplyMutations(removals));
    REQUIRE(removed_feed.size() == 192u);
    for (std::size_t i = 1; i < removed_feed.size(); ++i) {
        const auto [s0, m0, h0] = removed_feed[i - 1];
        const auto [s1, m1, h1] = removed_feed[i];
        CHECK_FALSE((s0 || s1));
        const auto key0 = std::tuple{h0 % 1000u, static_cast<std::uint8_t>(m0), h0};
        const auto key1 = std::tuple{h1 % 1000u, static_cast<std::uint8_t>(m1), h1};
        {
            INFO("out-of-order removed event at index " << i);
            CHECK(key0 > key1);
        }
    }

    // Re-insert into recycled freelist nodes and confirm identical output.
    CHECK(Feed(view.ApplyMutations(stores)) == stored_feed);
}

TEST_CASE("KvEventPrefixView.DeepSparseAndDeepDenseBatchesPreserveExactOrder") {
    KvEventPrefixView view;
    // Build a deep Device spine covering depths 0..=16448 plus 2 extra sibling
    // branches at depth 16384 to exercise (depth, medium, hash) tie-breaking.
    constexpr std::int32_t kSpineLen = 16449;
    constexpr std::uint64_t kSiblingA = 100001u;
    constexpr std::uint64_t kSiblingB = 100002u;
    std::vector<KvEventMutation> spine;
    spine.reserve(kSpineLen + 2);
    for (std::int32_t d = 0; d < kSpineLen; ++d) {
        const std::uint64_t hash = static_cast<std::uint64_t>(d) + 1u;
        const std::optional<std::uint64_t> parent = d == 0 ? std::nullopt : std::optional<std::uint64_t>{hash - 1u};
        spine.push_back(Resident(hash, parent, kOnDevice));
    }
    spine.push_back(Resident(kSiblingA, 16384u, kOnDevice));
    spine.push_back(Resident(kSiblingB, 16384u, kOnDevice));
    REQUIRE(view.ApplyMutations(spine).Size() == static_cast<std::size_t>(kSpineLen + 2));

    const auto depth_of = [](std::uint64_t hash) noexcept -> std::uint64_t {
        return (hash == kSiblingA || hash == kSiblingB) ? 16384u : (hash - 1u);
    };

    // 1) Deep sparse batch: 67 events across depths 0, 256, ..., 16384 plus
    // sibling tie-breakers at depth 16384 (depth_span = 16385,
    // num_buckets > 4 * N => std::sort fallback).
    constexpr std::array<bool, kNumKvEventMedia> kDeviceAndDisk{true, false, true};
    std::vector<KvEventMutation> sparse_add;
    std::vector<KvEventMutation> sparse_del;
    sparse_add.reserve(67);
    sparse_del.reserve(67);
    sparse_add.push_back(Resident(kSiblingB, 16384u, kOnBoth));
    sparse_add.push_back(Resident(kSiblingA, 16384u, kOnBoth));
    sparse_del.push_back(Resident(kSiblingA, 16384u, kOnDevice));
    sparse_del.push_back(Resident(kSiblingB, 16384u, kOnDevice));
    for (int i = 0; i < 65; ++i) {
        // Scramble submission order so sort must actually reorder.
        const int idx = (i * 29 + 13) % 65;
        const std::int32_t depth = idx * 256;
        const std::uint64_t hash = static_cast<std::uint64_t>(depth) + 1u;
        const std::optional<std::uint64_t> parent = depth == 0 ? std::nullopt : std::optional<std::uint64_t>{hash - 1u};
        const auto media = (idx % 2 == 0) ? kOnBoth : kDeviceAndDisk;
        sparse_add.push_back(Resident(hash, parent, media));
        sparse_del.push_back(Resident(hash, parent, kOnDevice));
    }
    const auto sparse_stored = Feed(view.ApplyMutations(sparse_add));
    REQUIRE(sparse_stored.size() == 67u);
    for (std::size_t i = 1; i < sparse_stored.size(); ++i) {
        const auto [s0, m0, h0] = sparse_stored[i - 1];
        const auto [s1, m1, h1] = sparse_stored[i];
        CHECK((s0 && s1));
        const auto key0 = std::tuple{depth_of(h0), static_cast<std::uint8_t>(m0), h0};
        const auto key1 = std::tuple{depth_of(h1), static_cast<std::uint8_t>(m1), h1};
        {
            INFO("out-of-order deep sparse stored event at index " << i);
            CHECK(key0 < key1);
        }
    }
    const auto sparse_removed = Feed(view.ApplyMutations(sparse_del));
    REQUIRE(sparse_removed.size() == 67u);
    for (std::size_t i = 1; i < sparse_removed.size(); ++i) {
        const auto [s0, m0, h0] = sparse_removed[i - 1];
        const auto [s1, m1, h1] = sparse_removed[i];
        CHECK_FALSE((s0 || s1));
        const auto key0 = std::tuple{depth_of(h0), static_cast<std::uint8_t>(m0), h0};
        const auto key1 = std::tuple{depth_of(h1), static_cast<std::uint8_t>(m1), h1};
        {
            INFO("out-of-order deep sparse removed event at index " << i);
            CHECK(key0 > key1);
        }
    }

    // 2) Deep dense batch: 67 events at contiguous depths 16384..=16448 plus
    // sibling tie-breakers at depth 16384 (min_depth = 16384, depth_span = 65,
    // num_buckets = 195 <= 4 * 67 => min_depth-offset bucket sort).
    std::vector<KvEventMutation> dense_add;
    std::vector<KvEventMutation> dense_del;
    dense_add.reserve(67);
    dense_del.reserve(67);
    dense_add.push_back(Resident(kSiblingB, 16384u, kOnBoth));
    dense_add.push_back(Resident(kSiblingA, 16384u, kOnBoth));
    dense_del.push_back(Resident(kSiblingA, 16384u, kOnDevice));
    dense_del.push_back(Resident(kSiblingB, 16384u, kOnDevice));
    for (int i = 0; i < 65; ++i) {
        const int idx = (i * 37 + 7) % 65;
        const std::int32_t depth = 16384 + idx;
        const std::uint64_t hash = static_cast<std::uint64_t>(depth) + 1u;
        const auto media = (idx % 2 == 0) ? kOnBoth : kDeviceAndDisk;
        dense_add.push_back(Resident(hash, hash - 1u, media));
        dense_del.push_back(Resident(hash, hash - 1u, kOnDevice));
    }
    const auto dense_stored = Feed(view.ApplyMutations(dense_add));
    REQUIRE(dense_stored.size() == 67u);
    for (std::size_t i = 1; i < dense_stored.size(); ++i) {
        const auto [s0, m0, h0] = dense_stored[i - 1];
        const auto [s1, m1, h1] = dense_stored[i];
        CHECK((s0 && s1));
        const auto key0 = std::tuple{depth_of(h0), static_cast<std::uint8_t>(m0), h0};
        const auto key1 = std::tuple{depth_of(h1), static_cast<std::uint8_t>(m1), h1};
        {
            INFO("out-of-order deep dense stored event at index " << i);
            CHECK(key0 < key1);
        }
    }
    const auto dense_removed = Feed(view.ApplyMutations(dense_del));
    REQUIRE(dense_removed.size() == 67u);
    for (std::size_t i = 1; i < dense_removed.size(); ++i) {
        const auto [s0, m0, h0] = dense_removed[i - 1];
        const auto [s1, m1, h1] = dense_removed[i];
        CHECK_FALSE((s0 || s1));
        const auto key0 = std::tuple{depth_of(h0), static_cast<std::uint8_t>(m0), h0};
        const auto key1 = std::tuple{depth_of(h1), static_cast<std::uint8_t>(m1), h1};
        {
            INFO("out-of-order deep dense removed event at index " << i);
            CHECK(key0 > key1);
        }
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<KvEventSnapshotTestSuite>,
                 "KvEventSnapshotTestSuite.ColdFirstChunkAdmissionEmitsNoEventsUntilPublication") {
    Submit(RequestSpec{.request_id = "cold", .tokens = {10, 11, 12, 13, 14, 15, 16, 17}});
    PlanOnce();
    // Cold first chunk should not produce any KV events before forward completion publishes pages.
    CHECK(scheduler_->DrainKvEventBatch().Empty());
    SendForwardDone("cold", {18});
    SendFinish("cold");
    PlanOnce();
    const auto stored = scheduler_->DrainKvEventBatch().ToEvents();
    REQUIRE(stored.size() == 4u);
    for (const auto& event : stored) {
        CHECK(std::holds_alternative<KvBlockStoredEvent>(event));
    }
}

TEST_CASE_METHOD(scheduler_test::Prepared<KvEventSnapshotTestSuite>,
                 "KvEventSnapshotTestSuite.WarmPrefixHitAndTailSeedParentHashWithoutRehashingPrefix") {
    // Seed a 2-page prefix (4 tokens).
    Submit(RequestSpec{.request_id = "seed", .tokens = {10, 11, 12, 13}});
    PlanOnce();
    SendForwardDone("seed", {99});
    SendFinish("seed");
    PlanOnce();
    const auto seed_events = scheduler_->DrainKvEventBatch().ToEvents();
    REQUIRE(seed_events.size() == 2u);
    const std::uint64_t h0 = HashKvBlock(std::vector<std::int32_t>{10, 11}, std::nullopt);
    const std::uint64_t h1 = HashKvBlock(std::vector<std::int32_t>{12, 13}, h0);
    CHECK(std::get<KvBlockStoredEvent>(seed_events[0]).block_hashes == std::vector<std::uint64_t>{h0});
    CHECK(std::get<KvBlockStoredEvent>(seed_events[1]).block_hashes == std::vector<std::uint64_t>{h1});

    // Second request hits the cached 2-page prefix and extends by 2 pages + 1 tail token on decode.
    Submit(RequestSpec{.request_id = "ext", .tokens = {10, 11, 12, 13, 14, 15, 16, 17}});
    PlanOnce();
    CHECK(scheduler_->DrainKvEventBatch().Empty());
    SendForwardDone("ext", {18});
    PlanOnce();
    // First decode step publishes prompt pages 2 and 3 (seeded from cached page 1).
    const auto ext_events = scheduler_->DrainKvEventBatch().ToEvents();
    REQUIRE(ext_events.size() == 2u);
    const std::uint64_t h2 = HashKvBlock(std::vector<std::int32_t>{14, 15}, h1);
    const std::uint64_t h3 = HashKvBlock(std::vector<std::int32_t>{16, 17}, h2);
    const auto& ev2 = std::get<KvBlockStoredEvent>(ext_events[0]);
    const auto& ev3 = std::get<KvBlockStoredEvent>(ext_events[1]);
    CHECK(ev2.block_hashes == std::vector<std::uint64_t>{h2});
    CHECK(ev2.parent_block_hash == std::optional<std::uint64_t>{h1});
    CHECK(ev3.block_hashes == std::vector<std::uint64_t>{h3});
    CHECK(ev3.parent_block_hash == std::optional<std::uint64_t>{h2});

    // Finish after one decode step publishes the 1-token tail seeded from h3.
    SendForwardDone("ext", {19});
    SendFinish("ext");
    PlanOnce();
    const auto tail_events = scheduler_->DrainKvEventBatch().ToEvents();
    REQUIRE(tail_events.size() == 1u);
    const std::uint64_t h_tail = HashKvBlock(std::vector<std::int32_t>{18}, h3);
    const auto& ev_tail = std::get<KvBlockStoredEvent>(tail_events[0]);
    CHECK(ev_tail.block_hashes == std::vector<std::uint64_t>{h_tail});
    CHECK(ev_tail.parent_block_hash == std::optional<std::uint64_t>{h3});
}

TEST_CASE("FlatPointerIndex.ReserveRejectsUnrepresentableCapacity") {
    struct Entry {
        int key;
    };
    struct KeyOfEntry {
        int operator()(const Entry* e) const noexcept { return e->key; }
    };
    FlatPointerIndex<const Entry*, int, KeyOfEntry, std::hash<int>> index{nullptr};
    CHECK_THROWS_AS(index.Reserve(std::numeric_limits<std::size_t>::max()), std::length_error);
    CHECK(index.empty());
    Entry a{42};
    index.Reserve(8);
    CHECK(index.FindOrInsert(42, [&]() { return &a; }).second);
    CHECK(index.Find(42) == &a);
}

TEST_CASE("FlatPointerIndex.MoveResetsMovedFromSizeAndAllowsReuse") {
    struct Entry {
        int key;
    };
    struct KeyOfEntry {
        int operator()(const Entry* e) const noexcept { return e->key; }
    };
    std::vector<Entry> entries(100);
    for (int i = 0; i < 100; ++i) entries[static_cast<std::size_t>(i)].key = i;

    FlatPointerIndex<const Entry*, int, KeyOfEntry, std::hash<int>> a{nullptr};
    for (int i = 0; i < 100; ++i) {
        REQUIRE(a.FindOrInsert(i, [&]() { return &entries[static_cast<std::size_t>(i)]; }).second);
    }
    REQUIRE(a.size() == 100u);

    // Move construction must leave moved-from `a` empty with size 0.
    FlatPointerIndex<const Entry*, int, KeyOfEntry, std::hash<int>> b{std::move(a)};
    CHECK(b.size() == 100u);
    CHECK(b.Find(77) == &entries[77]);
    // NOLINTNEXTLINE(bugprone-use-after-move): checks the moved-from state
    const auto size_after_move = a.size();
    CHECK(size_after_move == 0u);
    CHECK(a.empty());
    CHECK(a.Find(77) == nullptr);

    // Reuse moved-from `a` and verify exact size tracking.
    REQUIRE(a.FindOrInsert(5, [&]() { return &entries[5]; }).second);
    CHECK(a.size() == 1u);
    CHECK(a.Find(5) == &entries[5]);

    // Move assignment must also reset moved-from `b` to size 0 and allow reuse.
    a = std::move(b);
    CHECK(a.size() == 100u);
    CHECK(a.Find(42) == &entries[42]);
    // NOLINTNEXTLINE(bugprone-use-after-move): checks the moved-from state
    const auto size_after_assignment = b.size();
    CHECK(size_after_assignment == 0u);
    CHECK(b.empty());
    CHECK(b.Find(42) == nullptr);

    REQUIRE(b.FindOrInsert(9, [&]() { return &entries[9]; }).second);
    CHECK(b.size() == 1u);
    CHECK(b.ExtractObject(9, entries[9]) == &entries[9]);
    const auto size_after_extract = b.size();
    CHECK(size_after_extract == 0u);
    CHECK(b.empty());
}

TEST_CASE("KvEventPrefixView.MoveConstructAndMoveAssignSupportReuse") {
    using EventList = std::vector<std::tuple<bool, KvEventMedium, std::uint64_t>>;
    KvEventPrefixView src;
    std::vector<KvEventMutation> init;
    init.reserve(32);
    for (std::uint64_t h = 1; h <= 32; ++h) {
        init.push_back(Resident(h, h == 1 ? std::nullopt : std::optional<std::uint64_t>{h - 1}, kOnDevice));
    }
    REQUIRE(src.ApplyMutations(init).Size() == 32u);

    // Move-construct into `moved`, then reuse `src` for a fresh independent tree.
    KvEventPrefixView moved{std::move(src)};
    const auto moved_evict = Feed(moved.ApplyMutations(std::vector<KvEventMutation>{Gone(32)}));
    CHECK(moved_evict == (EventList{{false, KvEventMedium::kDevice, 32}}));

    // NOLINTNEXTLINE(bugprone-use-after-move): checks the moved-from state
    const auto reused_store = Feed(src.ApplyMutations(std::vector<KvEventMutation>{
        Resident(500, std::nullopt, kOnDevice),
        Resident(501, 500, kOnDevice),
    }));
    CHECK(reused_store == (EventList{
                              {true, KvEventMedium::kDevice, 500},
                              {true, KvEventMedium::kDevice, 501},
                          }));
    const auto reused_evict = Feed(src.ApplyMutations(std::vector<KvEventMutation>{Gone(500)}));
    CHECK(reused_evict == (EventList{
                              {false, KvEventMedium::kDevice, 501},
                              {false, KvEventMedium::kDevice, 500},
                          }));

    // Move-assign `moved` into `target`, then reuse `moved` for another fresh tree.
    KvEventPrefixView target;
    REQUIRE(target.ApplyMutations(std::vector<KvEventMutation>{Resident(900, std::nullopt, kOnDevice)}).Size() == 1u);
    target = std::move(moved);
    const auto target_evict = Feed(target.ApplyMutations(std::vector<KvEventMutation>{Gone(31)}));
    CHECK(target_evict == (EventList{{false, KvEventMedium::kDevice, 31}}));

    // NOLINTNEXTLINE(bugprone-use-after-move): checks the moved-from state
    const auto moved_reused = Feed(moved.ApplyMutations(std::vector<KvEventMutation>{
        Resident(600, std::nullopt, kOnDevice),
    }));
    CHECK(moved_reused == (EventList{{true, KvEventMedium::kDevice, 600}}));
}

TEST_CASE("KvEventPrefixView.WideSingleDepthAndSkewedBatchesPreserveExactOrder") {
    KvEventPrefixView view;
    // 1) Wide single-depth batch: 200 independent Device roots all at depth 0
    // (all_same_bucket fast path: direct hash-only sort without scatter).
    std::vector<KvEventMutation> wide_add;
    std::vector<KvEventMutation> wide_del;
    wide_add.reserve(200);
    wide_del.reserve(200);
    for (int i = 0; i < 200; ++i) {
        const std::uint64_t hash = static_cast<std::uint64_t>((i * 73 + 19) % 200) + 1u;
        wide_add.push_back(Resident(hash, std::nullopt, kOnDevice));
        wide_del.push_back(Gone(hash));
    }
    const auto wide_stored = Feed(view.ApplyMutations(wide_add));
    REQUIRE(wide_stored.size() == 200u);
    for (std::size_t i = 0; i < wide_stored.size(); ++i) {
        const auto [s, m, h] = wide_stored[i];
        CHECK(s);
        CHECK(m == kD);
        CHECK(h == static_cast<std::uint64_t>(i + 1u));
    }
    const auto wide_removed = Feed(view.ApplyMutations(wide_del));
    REQUIRE(wide_removed.size() == 200u);
    for (std::size_t i = 0; i < wide_removed.size(); ++i) {
        const auto [s, m, h] = wide_removed[i];
        CHECK_FALSE(s);
        CHECK(m == kD);
        CHECK(h == static_cast<std::uint64_t>(200u - i));
    }

    // 2) Skewed multi-depth batch: 180 Device roots at depth 0 + 12 Device
    // children at depth 1 (one bucket > 75% of N => bypasses scatter).
    std::vector<KvEventMutation> skewed_add;
    std::vector<KvEventMutation> skewed_del;
    skewed_add.reserve(192);
    skewed_del.reserve(192);
    for (int i = 0; i < 12; ++i) {
        const std::uint64_t parent_h = static_cast<std::uint64_t>(i) + 1;
        const std::uint64_t child_h = 1000u + static_cast<std::uint64_t>((i * 7 + 3) % 12);
        skewed_add.push_back(Resident(child_h, parent_h, kOnDevice));
        skewed_del.push_back(Gone(child_h));
    }
    for (int i = 0; i < 180; ++i) {
        const std::uint64_t root_h = static_cast<std::uint64_t>((i * 53 + 11) % 180) + 1u;
        skewed_add.push_back(Resident(root_h, std::nullopt, kOnDevice));
        skewed_del.push_back(Gone(root_h));
    }
    const auto skewed_depth = [](std::uint64_t hash) noexcept -> std::uint64_t { return hash >= 1000u ? 1u : 0u; };
    const auto skewed_stored = Feed(view.ApplyMutations(skewed_add));
    REQUIRE(skewed_stored.size() == 192u);
    for (std::size_t i = 1; i < skewed_stored.size(); ++i) {
        const auto [s0, m0, h0] = skewed_stored[i - 1];
        const auto [s1, m1, h1] = skewed_stored[i];
        CHECK((s0 && s1));
        const auto key0 = std::tuple{skewed_depth(h0), static_cast<std::uint8_t>(m0), h0};
        const auto key1 = std::tuple{skewed_depth(h1), static_cast<std::uint8_t>(m1), h1};
        {
            INFO("out-of-order skewed stored event at index " << i);
            CHECK(key0 < key1);
        }
    }
    const auto skewed_removed = Feed(view.ApplyMutations(skewed_del));
    REQUIRE(skewed_removed.size() == 192u);
    for (std::size_t i = 1; i < skewed_removed.size(); ++i) {
        const auto [s0, m0, h0] = skewed_removed[i - 1];
        const auto [s1, m1, h1] = skewed_removed[i];
        CHECK_FALSE((s0 || s1));
        const auto key0 = std::tuple{skewed_depth(h0), static_cast<std::uint8_t>(m0), h0};
        const auto key1 = std::tuple{skewed_depth(h1), static_cast<std::uint8_t>(m1), h1};
        {
            INFO("out-of-order skewed removed event at index " << i);
            CHECK(key0 > key1);
        }
    }
}

class KvEventFullStateL3TestSuite : public SchedulerTestSuite {
protected:
    SchedulerConfig MakeConfig() override {
        auto config = SchedulerTestSuite::MakeConfig();
        config.prefix_granularity = 2;
        config.device_allocator.total_pages = 32;
        config.host_allocator.total_pages = 32;
        config.disable_l2_cache = false;
        config.host_write_policy = SchedulerConfig::HostWritePolicy::kWriteThrough;
        config.enable_l3_storage = true;
        config.storage_config = StorageConfig{16,
                                              32,
                                              config.host_allocator.total_pages - 1,
                                              64,
                                              32,
                                              2,
                                              100,
                                              100,
                                              StoragePressure{16, 1048576, 1000},
                                              StoragePressure{8, 524288, 500}};
        config.enable_kv_cache_events = true;
        config.cache_groups = {
            CacheGroupConfig{
                .group_id = "full_attention",
                .block_granularity = 2,
                .total_pages = 32,
                .attn_kind = AttnKind::kFull,
            },
            CacheGroupConfig{
                .group_id = "state_group",
                .block_granularity = 0,
                .total_pages = 32,
                .attn_kind = AttnKind::kState,
            },
        };
        SetTestSnapshotPool(config);
        return config;
    }
};

TEST_CASE_METHOD(scheduler_test::Prepared<KvEventFullStateL3TestSuite>,
                 "KvEventFullStateL3TestSuite.PartialL3ReadRestoresResidentUndescribedHostRootAtColdAdmission") {
    // 1. Seed a 2-page root prefix [10, 11, 12, 13] and drain its initial Device+Host events.
    Submit(RequestSpec{.request_id = "seed", .tokens = {10, 11, 12, 13, 14}});
    PlanOnce();
    SendForwardDone("seed", {99});
    SendFinish("seed");
    const ExecutionPlan seed_finish = PlanOnce();
    AckWriteBacks(seed_finish);
    const auto seed_events = scheduler_->DrainKvEventBatch().ToEvents();
    REQUIRE_FALSE(seed_events.empty());

    // 2. Evict all local Device and Host entries and drain the removals so the
    // root's local KV-event descriptor is dropped.
    REQUIRE(scheduler_->ClearCache());
    const auto removed_events = scheduler_->DrainKvEventBatch().ToEvents();
    REQUIRE_FALSE(removed_events.empty());

    // 3. Submit a new prompt sharing page 0 [10, 11] plus cold pages [20, 21, 22, 23, 24].
    const RequestSpec req{.request_id = "l3_partial", .tokens = {10, 11, 20, 21, 22, 23, 24}};
    const std::vector<std::string> hashes = scheduler_->PrefixHashesForTokens(req.tokens);
    REQUIRE(hashes.size() == 3u);
    const std::string& root_hash = hashes[0];
    Submit(req);

    // Trigger L3 QUERY (allow storage, pause forward while prefetch runs).
    ExecutionEvent tick1;
    tick1.With(cache::StorageTick{1, /*allow_forward=*/false, /*allow_storage=*/true, StoragePressure{0, 0, 0}});
    scheduler_->Advance(std::move(tick1));
    const ExecutionPlan query_plan = PlanOnce();
    std::vector<StorageOperation> query_ops;
    for (const auto& op : query_plan.Operations()) {
        if (const auto* cache = std::get_if<CacheOperation>(&op)) {
            if (const auto* storage = std::get_if<StorageOperation>(cache)) query_ops.push_back(*storage);
        }
    }
    REQUIRE(query_ops.size() == 1u);
    const auto& query = std::get<StorageQueryOperation>(query_ops.front());
    // Report only root page 0 (Full + State) as present in L3.
    std::vector<std::uint8_t> present;
    present.reserve(query.keys.size());
    for (const auto& key : query.keys) {
        present.push_back(key.content_hash.ToString() == root_hash ? 1 : 0);
    }
    ExecutionEvent query_done;
    query_done.With(cache::StorageDone{query.op_id, present, true, std::vector<std::uint8_t>(query.keys.size(), 0)});
    scheduler_->Advance(std::move(query_done));

    // Plan the L3 GET for root page 0 (Full + State).
    const ExecutionPlan get_plan = PlanOnce();
    std::vector<StorageOperation> get_ops;
    for (const auto& op : get_plan.Operations()) {
        if (const auto* cache = std::get_if<CacheOperation>(&op)) {
            if (const auto* storage = std::get_if<StorageOperation>(cache)) get_ops.push_back(*storage);
        }
    }
    REQUIRE(get_ops.size() == 1u);
    const auto& get = std::get<StorageGetOperation>(get_ops.front());
    REQUIRE(get.keys.size() == 2u);

    // Partial L3 GET completion: Full KV (group 0) succeeds and lands on Host,
    // while State checkpoint (group 1) fails so admission cannot resume on Host.
    std::vector<std::uint8_t> get_success(get.keys.size(), 0);
    std::vector<std::uint8_t> get_failures(get.keys.size(), 0);
    for (std::size_t i = 0; i < get.keys.size(); ++i) {
        if (get.keys[i].group_id == 0) {
            get_success[i] = 1;
        } else {
            get_failures[i] = 1;
        }
    }
    ExecutionEvent get_done;
    get_done.With(cache::StorageDone{get.op_id, get_success, /*retired=*/true, get_failures});
    scheduler_->Advance(std::move(get_done));
    // Before admission supplies the prompt tokens, the undescribed Host root emits nothing.
    CHECK(scheduler_->DrainKvEventBatch().Empty());

    // 4. Re-enable forward: the request finishes prefetch and is admitted cold
    // (hit_tokens == 0, no Host extension), yet the resident Host root MUST
    // receive its descriptor and emit a Host BlockStored event while cold pages
    // 1 and 2 remain unregistered until publication.
    ExecutionEvent tick2;
    tick2.With(cache::StorageTick{2, /*allow_forward=*/true, /*allow_storage=*/false, StoragePressure{0, 0, 0}});
    scheduler_->Advance(std::move(tick2));
    const ExecutionPlan admit_plan = PlanOnce();
    const auto* fwd = FindForwardBatch(admit_plan);
    REQUIRE(fwd != nullptr);
    REQUIRE(fwd->request_ids == std::vector<std::string>{"l3_partial"});
    CHECK(fwd->extend_prefix_lens.at(0) == 0);

    const auto admission_events = scheduler_->DrainKvEventBatch().ToEvents();
    REQUIRE(admission_events.size() == 1u);
    const auto* host_stored = std::get_if<KvBlockStoredEvent>(&admission_events[0]);
    REQUIRE(host_stored != nullptr);
    CHECK(host_stored->medium == KvEventMedium::kHost);
    CHECK(host_stored->block_hashes ==
          std::vector<std::uint64_t>{HashKvBlock(std::vector<std::int32_t>{10, 11}, std::nullopt)});
    CHECK(host_stored->parent_block_hash == std::nullopt);
    CHECK(host_stored->token_ids == (std::vector<std::int32_t>{10, 11}));
}

TEST_CASE_METHOD(scheduler_test::Prepared<KvEventFullStateL3TestSuite>,
                 "KvEventFullStateL3TestSuite.StateOnlyPartialL3ReadAllowsLaterHostStoreEventBeforeSecondAdmission") {
    // 1. Seed a 2-page root prefix [10, 11, 12, 13] and clear local caches so
    // the root's local KV-event descriptor is dropped.
    Submit(RequestSpec{.request_id = "seed", .tokens = {10, 11, 12, 13, 14}});
    PlanOnce();
    SendForwardDone("seed", {99});
    SendFinish("seed");
    AckWriteBacks(PlanOnce());
    REQUIRE_FALSE(scheduler_->DrainKvEventBatch().Empty());

    REQUIRE(scheduler_->ClearCache());
    REQUIRE_FALSE(scheduler_->DrainKvEventBatch().Empty());

    // 2. Submit two prompts sharing root page 0 [10, 11] with distinct suffixes.
    const RequestSpec req_a{.request_id = "l3_state_a", .tokens = {10, 11, 20, 21, 22}};
    const RequestSpec req_b{.request_id = "l3_full_b", .tokens = {10, 11, 30, 31, 32}};
    const std::string root_hash = scheduler_->PrefixHashesForTokens(req_a.tokens).at(0);
    Submit(req_a);
    Submit(req_b);

    auto collect_storage_ops = [](const ExecutionPlan& plan) {
        std::vector<StorageOperation> ops;
        for (const auto& op : plan.Operations()) {
            if (const auto* cache = std::get_if<CacheOperation>(&op)) {
                if (const auto* storage = std::get_if<StorageOperation>(cache)) ops.push_back(*storage);
            }
        }
        return ops;
    };

    // Pause forwards while issuing L3 QUERY + GET for both requests.
    ExecutionEvent tick1;
    tick1.With(cache::StorageTick{1, /*allow_forward=*/false, /*allow_storage=*/true, StoragePressure{0, 0, 0}});
    scheduler_->Advance(std::move(tick1));

    std::vector<StorageGetOperation> gets;
    for (int step = 0; step < 6 && gets.size() < 2u; ++step) {
        const auto ops = collect_storage_ops(PlanOnce());
        for (const auto& op : ops) {
            if (const auto* query = std::get_if<StorageQueryOperation>(&op)) {
                std::vector<std::uint8_t> present;
                present.reserve(query->keys.size());
                for (const auto& key : query->keys) {
                    present.push_back(key.content_hash.ToString() == root_hash ? 1 : 0);
                }
                ExecutionEvent query_done;
                query_done.With(cache::StorageDone{query->op_id, present, /*retired=*/true,
                                                   std::vector<std::uint8_t>(query->keys.size(), 0)});
                scheduler_->Advance(std::move(query_done));
            } else if (const auto* get = std::get_if<StorageGetOperation>(&op)) {
                gets.push_back(*get);
            }
        }
    }
    REQUIRE(gets.size() == 2u);

    // 3. Request A's GET lands ONLY State (group 1) on Host; Full KV (group 0) fails.
    {
        const auto& get_a = gets[0];
        REQUIRE(get_a.keys.size() == 2u);
        std::vector<std::uint8_t> ok(get_a.keys.size(), 0);
        std::vector<std::uint8_t> fail(get_a.keys.size(), 0);
        for (std::size_t i = 0; i < get_a.keys.size(); ++i) {
            if (get_a.keys[i].group_id == 1) {
                ok[i] = 1;
            } else {
                fail[i] = 1;
            }
        }
        ExecutionEvent done_a;
        done_a.With(cache::StorageDone{get_a.op_id, ok, /*retired=*/true, fail});
        scheduler_->Advance(std::move(done_a));
    }
    CHECK(scheduler_->DrainKvEventBatch().Empty());

    // 4. Admit Request A cold while Request B's GET is still in flight. A's
    // admission must register and retain the root descriptor because Host State
    // already holds the root boundary.
    ExecutionEvent tick2;
    tick2.With(cache::StorageTick{2, /*allow_forward=*/true, /*allow_storage=*/false, StoragePressure{0, 0, 0}});
    scheduler_->Advance(std::move(tick2));
    const ExecutionPlan admit_a = PlanOnce();
    const auto* fwd_a = FindForwardBatch(admit_a);
    REQUIRE(fwd_a != nullptr);
    REQUIRE(fwd_a->request_ids == std::vector<std::string>{"l3_state_a"});
    CHECK(fwd_a->extend_prefix_lens.at(0) == 0);
    // State-only Host residency is not yet host-publishable, so no event yet.
    CHECK(scheduler_->DrainKvEventBatch().Empty());

    // 5. Pause forwards and complete Request B's in-flight GET with Full KV
    // (group 0). Draining BEFORE B is admitted MUST emit Host BlockStored.
    ExecutionEvent tick3;
    tick3.With(cache::StorageTick{3, /*allow_forward=*/false, /*allow_storage=*/true, StoragePressure{0, 0, 0}});
    scheduler_->Advance(std::move(tick3));
    {
        const auto& get_b = gets[1];
        REQUIRE(get_b.keys.size() == 2u);
        std::vector<std::uint8_t> ok(get_b.keys.size(), 0);
        std::vector<std::uint8_t> fail(get_b.keys.size(), 0);
        for (std::size_t i = 0; i < get_b.keys.size(); ++i) {
            if (get_b.keys[i].group_id == 0) {
                ok[i] = 1;
            } else {
                fail[i] = 1;
            }
        }
        ExecutionEvent done_b;
        done_b.With(cache::StorageDone{get_b.op_id, ok, /*retired=*/true, fail});
        scheduler_->Advance(std::move(done_b));
    }

    const auto events = scheduler_->DrainKvEventBatch().ToEvents();
    REQUIRE(events.size() == 1u);
    const auto* host_stored = std::get_if<KvBlockStoredEvent>(&events[0]);
    REQUIRE(host_stored != nullptr);
    CHECK(host_stored->medium == KvEventMedium::kHost);
    CHECK(host_stored->block_hashes ==
          std::vector<std::uint64_t>{HashKvBlock(std::vector<std::int32_t>{10, 11}, std::nullopt)});
    CHECK(host_stored->parent_block_hash == std::nullopt);
    CHECK(host_stored->token_ids == (std::vector<std::int32_t>{10, 11}));
}

namespace {

// Simulates a compressed prefix-tree consumer whose removal of a middle block
// invalidates every descendant reachable only through it, so a subsequent child
// store fails unless descendants were withdrawn and republished cleanly.
struct CompressedPrefixTreeConsumer {
    std::map<std::uint64_t, std::optional<std::uint64_t>> main_nodes;
    std::map<std::uint32_t, std::set<std::uint64_t>> non_main_blocks;

    void Apply(const KvEventBatch& batch) {
        for (const auto& event : batch.ToEvents()) {
            if (const auto* removed = std::get_if<KvBlockRemovedEvent>(&event)) {
                REQUIRE(removed->group_idx.has_value());
                const std::uint32_t g = *removed->group_idx;
                for (const std::uint64_t hash : removed->block_hashes) {
                    if (g == 0) {
                        REQUIRE(main_nodes.erase(hash) == 1u);
                        // Invalidate every descendant of `hash` in the compressed tree.
                        bool erased = true;
                        while (erased) {
                            erased = false;
                            for (auto it = main_nodes.begin(); it != main_nodes.end();) {
                                if (it->second.has_value() && !main_nodes.contains(*it->second)) {
                                    it = main_nodes.erase(it);
                                    erased = true;
                                } else {
                                    ++it;
                                }
                            }
                        }
                    } else {
                        REQUIRE(non_main_blocks[g].erase(hash) == 1u);
                    }
                }
            } else {
                const auto& stored = std::get<KvBlockStoredEvent>(event);
                REQUIRE(stored.group_idx.has_value());
                const std::uint32_t g = *stored.group_idx;
                REQUIRE(stored.block_hashes.size() == 1u);
                const std::uint64_t hash = stored.block_hashes.front();
                if (KvEventSpecKindIsMain(stored.spec_kind)) {
                    if (stored.parent_block_hash.has_value()) {
                        INFO("main ParentBlockNotFound for hash=" << hash << " parent=" << *stored.parent_block_hash);
                        REQUIRE(main_nodes.contains(*stored.parent_block_hash));
                    }
                    REQUIRE(main_nodes.emplace(hash, stored.parent_block_hash).second);
                } else {
                    INFO("non-main block stored before main group named hash=" << hash << " group=" << g);
                    REQUIRE(main_nodes.contains(hash));
                    REQUIRE(non_main_blocks[g].insert(hash).second);
                }
            }
        }
    }
};

}  // namespace

TEST_CASE("KvEventBatch.GroupColumnsAreLazyAndPreserveAllSpecKinds") {
    const KvEventBatch flat = KvEventBatch::FromEvents(std::array<KvCacheEvent, 2>{
        KvBlockStoredEvent{
            .block_hashes = {1}, .parent_block_hash = std::nullopt, .token_ids = {10, 11}, .block_size = 2},
        KvBlockRemovedEvent{.block_hashes = {1}},
    });
    CHECK_FALSE(flat.HasGroupMetadata());
    CHECK(flat.GroupIndices().empty());
    CHECK(flat.SpecKinds().empty());
    CHECK(flat.SlidingWindows().empty());

    const std::vector<KvCacheEvent> grouped_events{
        KvBlockStoredEvent{.block_hashes = {1},
                           .parent_block_hash = std::nullopt,
                           .token_ids = {10, 11},
                           .block_size = 2,
                           .medium = kD,
                           .group_idx = 0,
                           .spec_kind = KvEventSpecKind::kFullAttention},
        KvBlockStoredEvent{.block_hashes = {2},
                           .parent_block_hash = 1,
                           .token_ids = {12, 13},
                           .block_size = 2,
                           .medium = kD,
                           .group_idx = 1,
                           .spec_kind = KvEventSpecKind::kMlaAttention},
        KvBlockStoredEvent{.block_hashes = {3},
                           .parent_block_hash = 2,
                           .token_ids = {14, 15},
                           .block_size = 2,
                           .medium = kH,
                           .group_idx = 2,
                           .spec_kind = KvEventSpecKind::kSlidingWindow,
                           .sliding_window = 128},
        KvBlockStoredEvent{.block_hashes = {4},
                           .parent_block_hash = 3,
                           .token_ids = {16, 17},
                           .block_size = 2,
                           .medium = kD,
                           .group_idx = 3,
                           .spec_kind = KvEventSpecKind::kSlidingWindowMla,
                           .sliding_window = 256},
        KvBlockStoredEvent{.block_hashes = {5},
                           .parent_block_hash = 4,
                           .token_ids = {18, 19},
                           .block_size = 2,
                           .medium = kK,
                           .group_idx = 4,
                           .spec_kind = KvEventSpecKind::kMamba},
        KvBlockRemovedEvent{.block_hashes = {5}, .medium = kK, .group_idx = 4},
    };
    const KvEventBatch grouped = KvEventBatch::FromEvents(grouped_events);
    REQUIRE(grouped.HasGroupMetadata());
    REQUIRE(grouped.Size() == 6u);
    const auto restored = grouped.ToEvents();
    REQUIRE(restored.size() == 6u);
    CHECK(std::get<KvBlockStoredEvent>(restored[0]).group_idx == 0u);
    CHECK(std::get<KvBlockStoredEvent>(restored[0]).spec_kind == KvEventSpecKind::kFullAttention);
    CHECK_FALSE(std::get<KvBlockStoredEvent>(restored[0]).sliding_window.has_value());
    CHECK(std::get<KvBlockStoredEvent>(restored[1]).spec_kind == KvEventSpecKind::kMlaAttention);
    CHECK(std::get<KvBlockStoredEvent>(restored[2]).spec_kind == KvEventSpecKind::kSlidingWindow);
    CHECK(std::get<KvBlockStoredEvent>(restored[2]).sliding_window == 128u);
    CHECK(std::get<KvBlockStoredEvent>(restored[3]).spec_kind == KvEventSpecKind::kSlidingWindowMla);
    CHECK(std::get<KvBlockStoredEvent>(restored[3]).sliding_window == 256u);
    CHECK(std::get<KvBlockStoredEvent>(restored[4]).spec_kind == KvEventSpecKind::kMamba);
    CHECK(std::get<KvBlockRemovedEvent>(restored[5]).group_idx == 4u);
}

TEST_CASE("PerGroupKvEventView.HoleEvictionWithdrawsAndRestoresMainAndNonMainGroups") {
    const std::array specs{
        KvEventGroupSpec{.group_idx = 0, .spec_kind = KvEventSpecKind::kFullAttention, .sliding_window = 0},
        KvEventGroupSpec{.group_idx = 1, .spec_kind = KvEventSpecKind::kSlidingWindow, .sliding_window = 32},
        KvEventGroupSpec{.group_idx = 2, .spec_kind = KvEventSpecKind::kMamba, .sliding_window = 0},
    };
    PerGroupKvEventView view{specs};
    CompressedPrefixTreeConsumer consumer;

    constexpr std::uint64_t kFullBit = 1ULL << 0;
    constexpr std::uint64_t kSwaBit = 1ULL << 1;
    constexpr std::uint64_t kMambaBit = 1ULL << 2;
    auto desc = [](std::uint64_t h, std::optional<std::uint64_t> parent) {
        return std::make_shared<const KvEventDescriptor>(KvEventDescriptor{
            h, parent, {static_cast<std::int32_t>(h * 10), static_cast<std::int32_t>(h * 10 + 1)}, 2});
    };

    // 1. Publish A -> B -> C (Full holds A,B,C; SWA holds B,C; Mamba holds C).
    const KvEventBatch step1 = view.ApplyMutations(std::array{
        KvEventGroupMutation{1, desc(1, std::nullopt), 0, {kFullBit, 0, 0}},
        KvEventGroupMutation{2, desc(2, 1), 1, {kFullBit | kSwaBit, 0, 0}},
        KvEventGroupMutation{3, desc(3, 2), 2, {kFullBit | kSwaBit | kMambaBit, 0, 0}},
    });
    REQUIRE(step1.Size() == 6u);
    consumer.Apply(step1);
    CHECK(consumer.main_nodes.size() == 3u);
    CHECK(consumer.non_main_blocks[1] == (std::set<std::uint64_t>{2, 3}));
    CHECK(consumer.non_main_blocks[2] == (std::set<std::uint64_t>{3}));

    // 2. Evict B while C stays resident across all three groups: non-main
    // groups withdraw leaf-first (`Mamba -> SWA`) before `Full` withdraws leaf-first.
    const KvEventBatch step2 = view.ApplyMutations(std::array{
        KvEventGroupMutation{2, {}, 1, {0, 0, 0}},
    });
    REQUIRE(step2.Size() == 5u);
    const auto step2_events = step2.ToEvents();
    CHECK(std::get<KvBlockRemovedEvent>(step2_events[0]).block_hashes == std::vector<std::uint64_t>{3});
    CHECK(std::get<KvBlockRemovedEvent>(step2_events[0]).group_idx == 2u);
    CHECK(std::get<KvBlockRemovedEvent>(step2_events[1]).block_hashes == std::vector<std::uint64_t>{3});
    CHECK(std::get<KvBlockRemovedEvent>(step2_events[1]).group_idx == 1u);
    CHECK(std::get<KvBlockRemovedEvent>(step2_events[2]).block_hashes == std::vector<std::uint64_t>{2});
    CHECK(std::get<KvBlockRemovedEvent>(step2_events[2]).group_idx == 1u);
    CHECK(std::get<KvBlockRemovedEvent>(step2_events[3]).block_hashes == std::vector<std::uint64_t>{3});
    CHECK(std::get<KvBlockRemovedEvent>(step2_events[3]).group_idx == 0u);
    CHECK(std::get<KvBlockRemovedEvent>(step2_events[4]).block_hashes == std::vector<std::uint64_t>{2});
    CHECK(std::get<KvBlockRemovedEvent>(step2_events[4]).group_idx == 0u);
    consumer.Apply(step2);
    CHECK(consumer.main_nodes.size() == 1u);
    CHECK(consumer.non_main_blocks[1].empty());
    CHECK(consumer.non_main_blocks[2].empty());

    // 3. Restore B(parent=A): B and still-resident C republish parent-first,
    // main before non-main.
    const KvEventBatch step3 = view.ApplyMutations(std::array{
        KvEventGroupMutation{2, desc(2, 1), 1, {kFullBit | kSwaBit, 0, 0}},
    });
    REQUIRE(step3.Size() == 5u);
    consumer.Apply(step3);
    CHECK(consumer.main_nodes.size() == 3u);
    CHECK(consumer.non_main_blocks[1] == (std::set<std::uint64_t>{2, 3}));
    CHECK(consumer.non_main_blocks[2] == (std::set<std::uint64_t>{3}));

    // 4. Publish D(parent=C): succeeds without ParentBlockNotFound on both main
    // and non-main groups.
    const KvEventBatch step4 = view.ApplyMutations(std::array{
        KvEventGroupMutation{4, desc(4, 3), 3, {kFullBit | kSwaBit | kMambaBit, 0, 0}},
    });
    REQUIRE(step4.Size() == 3u);
    consumer.Apply(step4);
    CHECK(consumer.main_nodes.size() == 4u);
    CHECK(consumer.non_main_blocks[1] == (std::set<std::uint64_t>{2, 3, 4}));
    CHECK(consumer.non_main_blocks[2] == (std::set<std::uint64_t>{3, 4}));

    // 5. Evict B ONLY from non-main SWA (Full keeps A -> B -> C -> D), restore
    // B in SWA, and extend E(parent=D): main never breaks and SWA tracks exact residency.
    const KvEventBatch step5 = view.ApplyMutations(std::array{
        KvEventGroupMutation{2, desc(2, 1), 1, {kFullBit, 0, 0}},
    });
    REQUIRE(step5.Size() == 1u);
    CHECK(std::get<KvBlockRemovedEvent>(step5.ToEvents()[0]).group_idx == 1u);
    consumer.Apply(step5);
    CHECK(consumer.non_main_blocks[1] == (std::set<std::uint64_t>{3, 4}));

    const KvEventBatch step6 = view.ApplyMutations(std::array{
        KvEventGroupMutation{2, desc(2, 1), 1, {kFullBit | kSwaBit, 0, 0}},
        KvEventGroupMutation{5, desc(5, 4), 4, {kFullBit | kSwaBit, 0, 0}},
    });
    REQUIRE(step6.Size() == 3u);
    consumer.Apply(step6);
    CHECK(consumer.non_main_blocks[1] == (std::set<std::uint64_t>{2, 3, 4, 5}));
}

TEST_CASE("PerGroupKvEventView.MainOnHostKeepsNonMainOnDeviceVisibleUntilMainLeaves") {
    const std::array specs{
        KvEventGroupSpec{.group_idx = 0, .spec_kind = KvEventSpecKind::kMamba, .sliding_window = 0},
        KvEventGroupSpec{.group_idx = 1, .spec_kind = KvEventSpecKind::kFullAttention, .sliding_window = 0},
    };
    PerGroupKvEventView view{specs};
    constexpr std::uint64_t kMambaBit = 1ULL << 0;
    constexpr std::uint64_t kFullBit = 1ULL << 1;
    auto desc = [](std::uint64_t h, std::optional<std::uint64_t> parent) {
        return std::make_shared<const KvEventDescriptor>(
            KvEventDescriptor{h, parent, {static_cast<std::int32_t>(h), static_cast<std::int32_t>(h + 1)}, 2});
    };

    // Even with Mamba at group_idx 0 and Full at group_idx 1, Stored emits Full before Mamba.
    const auto initial =
        view.ApplyMutations(std::array{
                                KvEventGroupMutation{1, desc(1, std::nullopt), 0, {kMambaBit | kFullBit, kFullBit, 0}},
                            })
            .ToEvents();
    REQUIRE(initial.size() == 3u);
    CHECK(std::get<KvBlockStoredEvent>(initial[0]).group_idx == 1u);
    CHECK(std::get<KvBlockStoredEvent>(initial[0]).medium == kD);
    CHECK(std::get<KvBlockStoredEvent>(initial[1]).group_idx == 1u);
    CHECK(std::get<KvBlockStoredEvent>(initial[1]).medium == kH);
    CHECK(std::get<KvBlockStoredEvent>(initial[2]).group_idx == 0u);
    CHECK(std::get<KvBlockStoredEvent>(initial[2]).medium == kD);

    // Full leaves Device but stays on Host: Mamba on Device stays visible!
    const auto evict_dev_full =
        view.ApplyMutations(std::array{
                                KvEventGroupMutation{1, desc(1, std::nullopt), 0, {kMambaBit, kFullBit, 0}},
                            })
            .ToEvents();
    REQUIRE(evict_dev_full.size() == 1u);
    CHECK(std::get<KvBlockRemovedEvent>(evict_dev_full[0]).group_idx == 1u);
    CHECK(std::get<KvBlockRemovedEvent>(evict_dev_full[0]).medium == kD);

    // Full leaves Host too: Mamba is withdrawn BEFORE Full!
    const auto evict_host_full =
        view.ApplyMutations(std::array{
                                KvEventGroupMutation{1, desc(1, std::nullopt), 0, {kMambaBit, 0, 0}},
                            })
            .ToEvents();
    REQUIRE(evict_host_full.size() == 2u);
    CHECK(std::get<KvBlockRemovedEvent>(evict_host_full[0]).group_idx == 0u);
    CHECK(std::get<KvBlockRemovedEvent>(evict_host_full[1]).group_idx == 1u);
}

TEST_CASE("PerGroupKvEventView.DiskOnlyMainDoesNotExposeNonMainRamStores") {
    const std::array specs{
        KvEventGroupSpec{.group_idx = 0, .spec_kind = KvEventSpecKind::kFullAttention, .sliding_window = 0},
        KvEventGroupSpec{.group_idx = 1, .spec_kind = KvEventSpecKind::kMamba, .sliding_window = 0},
    };
    PerGroupKvEventView view{specs};
    constexpr std::uint64_t kFullBit = 1ULL << 0;
    constexpr std::uint64_t kMambaBit = 1ULL << 1;
    auto desc = [](std::uint64_t h) {
        return std::make_shared<const KvEventDescriptor>(
            KvEventDescriptor{h, std::nullopt, {static_cast<std::int32_t>(h), static_cast<std::int32_t>(h + 1)}, 2});
    };

    // Main only on Disk while Mamba is on Device, Host, and Disk:
    // Mamba must be visible ONLY on Disk (never Device or Host).
    const auto disk_only =
        view.ApplyMutations(std::array{
                                KvEventGroupMutation{1, desc(1), 0, {kMambaBit, kMambaBit, kFullBit | kMambaBit}},
                            })
            .ToEvents();
    REQUIRE(disk_only.size() == 2u);
    CHECK(std::get<KvBlockStoredEvent>(disk_only[0]).group_idx == 0u);
    CHECK(std::get<KvBlockStoredEvent>(disk_only[0]).medium == kK);
    CHECK(std::get<KvBlockStoredEvent>(disk_only[1]).group_idx == 1u);
    CHECK(std::get<KvBlockStoredEvent>(disk_only[1]).medium == kK);

    // Main promotes to Host (RAM): Mamba on Device and Host become visible AFTER Main on Host.
    const auto main_on_host =
        view
            .ApplyMutations(std::array{
                KvEventGroupMutation{1, desc(1), 0, {kMambaBit, kFullBit | kMambaBit, kFullBit | kMambaBit}},
            })
            .ToEvents();
    REQUIRE(main_on_host.size() == 3u);
    CHECK(std::get<KvBlockStoredEvent>(main_on_host[0]).group_idx == 0u);
    CHECK(std::get<KvBlockStoredEvent>(main_on_host[0]).medium == kH);
    CHECK(std::get<KvBlockStoredEvent>(main_on_host[1]).group_idx == 1u);
    CHECK(std::get<KvBlockStoredEvent>(main_on_host[1]).medium == kD);
    CHECK(std::get<KvBlockStoredEvent>(main_on_host[2]).group_idx == 1u);
    CHECK(std::get<KvBlockStoredEvent>(main_on_host[2]).medium == kH);

    // Main drops back to Disk-only: Mamba leaves Device and Host BEFORE Main leaves Host,
    // while both stay visible on Disk.
    const auto back_to_disk =
        view.ApplyMutations(std::array{
                                KvEventGroupMutation{1, desc(1), 0, {kMambaBit, kMambaBit, kFullBit | kMambaBit}},
                            })
            .ToEvents();
    REQUIRE(back_to_disk.size() == 3u);
    CHECK(std::get<KvBlockRemovedEvent>(back_to_disk[0]).group_idx == 1u);
    CHECK(std::get<KvBlockRemovedEvent>(back_to_disk[0]).medium == kH);
    CHECK(std::get<KvBlockRemovedEvent>(back_to_disk[1]).group_idx == 1u);
    CHECK(std::get<KvBlockRemovedEvent>(back_to_disk[1]).medium == kD);
    CHECK(std::get<KvBlockRemovedEvent>(back_to_disk[2]).group_idx == 0u);
    CHECK(std::get<KvBlockRemovedEvent>(back_to_disk[2]).medium == kH);
}

TEST_CASE("PerGroupKvEventView.NoMainHoleEvictionSparseParentsAndCrossTierClosure") {
    const std::array specs{
        KvEventGroupSpec{.group_idx = 0, .spec_kind = KvEventSpecKind::kSlidingWindow, .sliding_window = 32},
    };
    PerGroupKvEventView view{specs};
    constexpr std::uint64_t kSwaBit = 1ULL << 0;
    auto desc = [](std::uint64_t h, std::optional<std::uint64_t> parent) {
        return std::make_shared<const KvEventDescriptor>(KvEventDescriptor{
            h, parent, {static_cast<std::int32_t>(h * 10), static_cast<std::int32_t>(h * 10 + 1)}, 2});
    };

    // Strict compressed per-medium prefix-tree consumer: removing a node
    // invalidates all of its descendants on that medium, and storing with a
    // missing parent fails immediately.
    struct CompressedNoMainTree {
        std::array<std::map<std::uint64_t, std::optional<std::uint64_t>>, kNumKvEventMedia> trees{};

        void Apply(const KvEventBatch& batch) {
            for (const auto& ev : batch.ToEvents()) {
                if (const auto* r = std::get_if<KvBlockRemovedEvent>(&ev)) {
                    auto& tree = trees[static_cast<std::size_t>(r->medium)];
                    for (const std::uint64_t h : r->block_hashes) {
                        REQUIRE(tree.erase(h) == 1u);
                        bool erased = true;
                        while (erased) {
                            erased = false;
                            for (auto it = tree.begin(); it != tree.end();) {
                                if (it->second.has_value() && !tree.contains(*it->second)) {
                                    it = tree.erase(it);
                                    erased = true;
                                } else {
                                    ++it;
                                }
                            }
                        }
                    }
                } else {
                    const auto& s = std::get<KvBlockStoredEvent>(ev);
                    const auto m = static_cast<std::size_t>(s.medium);
                    const std::uint64_t h = s.block_hashes.front();
                    if (s.parent_block_hash.has_value()) {
                        const std::uint64_t p = *s.parent_block_hash;
                        if (s.medium == kD) {
                            REQUIRE(trees[static_cast<std::size_t>(kD)].contains(p));
                        } else {
                            const bool in_any = trees[0].contains(p) || trees[1].contains(p) || trees[2].contains(p);
                            REQUIRE(in_any);
                        }
                    }
                    REQUIRE(trees[m].emplace(h, s.parent_block_hash).second);
                }
            }
        }
    };

    CompressedNoMainTree consumer;

    // 1. Sparse SWA tail (P2 -> P3 without P0, P1): P2 elides missing parent P1.
    const auto sparse = view.ApplyMutations(std::array{
        KvEventGroupMutation{12, desc(12, 11), 2, {kSwaBit, 0, 0}},
        KvEventGroupMutation{13, desc(13, 12), 3, {kSwaBit, 0, 0}},
    });
    REQUIRE(sparse.Size() == 2u);
    const auto sparse_ev = sparse.ToEvents();
    CHECK(std::get<KvBlockStoredEvent>(sparse_ev[0]).block_hashes == std::vector<std::uint64_t>{12});
    CHECK(std::get<KvBlockStoredEvent>(sparse_ev[0]).parent_block_hash == std::nullopt);
    CHECK(std::get<KvBlockStoredEvent>(sparse_ev[1]).block_hashes == std::vector<std::uint64_t>{13});
    CHECK(std::get<KvBlockStoredEvent>(sparse_ev[1]).parent_block_hash == 12u);
    consumer.Apply(sparse);

    // 2. Hole eviction on SWA-only: A(1) -> B(2) -> C(3) -> E(5), evict B while
    // A, C, E stay resident, restore B(parent=A), then publish D(4, parent=C).
    consumer.Apply(view.ApplyMutations(std::array{
        KvEventGroupMutation{1, desc(1, std::nullopt), 0, {kSwaBit, 0, 0}},
        KvEventGroupMutation{2, desc(2, 1), 1, {kSwaBit, 0, 0}},
        KvEventGroupMutation{3, desc(3, 2), 2, {kSwaBit, 0, 0}},
        KvEventGroupMutation{5, desc(5, 3), 3, {kSwaBit, 0, 0}},
    }));
    CHECK(consumer.trees[0].at(3) == 2u);
    CHECK(consumer.trees[0].at(5) == 3u);

    // Evict B: withdraws E, C, B leaf-first and re-anchors C(parent=None) -> E(parent=C).
    const auto evict_b = view.ApplyMutations(std::array{
        KvEventGroupMutation{2, {}, 1, {0, 0, 0}},
    });
    consumer.Apply(evict_b);
    CHECK_FALSE(consumer.trees[0].contains(2));
    CHECK(consumer.trees[0].at(3) == std::nullopt);
    CHECK(consumer.trees[0].at(5) == 3u);

    // Restore B(parent=A): re-attaches C under B and E under C cleanly.
    const auto restore_b = view.ApplyMutations(std::array{
        KvEventGroupMutation{2, desc(2, 1), 1, {kSwaBit, 0, 0}},
    });
    consumer.Apply(restore_b);
    CHECK(consumer.trees[0].at(2) == 1u);
    CHECK(consumer.trees[0].at(3) == 2u);
    CHECK(consumer.trees[0].at(5) == 3u);

    // Publish D(4, parent=C): succeeds with zero ParentBlockNotFound.
    consumer.Apply(view.ApplyMutations(std::array{
        KvEventGroupMutation{4, desc(4, 3), 3, {kSwaBit, 0, 0}},
    }));
    CHECK(consumer.trees[0].at(4) == 3u);

    // 3. Cross-tier Device-parent closure: move A(1) from Device to Host while
    // B(2) stays on Device -> B(2) withdraws before A leaves Device and re-anchors at root on Device.
    consumer.Apply(view.ApplyMutations(std::array{
        KvEventGroupMutation{1, desc(1, std::nullopt), 0, {0, kSwaBit, 0}},
    }));
    CHECK_FALSE(consumer.trees[0].contains(1));
    CHECK(consumer.trees[1].contains(1));
    CHECK(consumer.trees[0].at(2) == std::nullopt);
    CHECK(consumer.trees[0].at(3) == 2u);
}

TEST_CASE("PerGroupKvEventView.HybridRemovalOrdersAllNonMainBeforeDeeperMain") {
    const std::array specs{
        KvEventGroupSpec{.group_idx = 0, .spec_kind = KvEventSpecKind::kFullAttention, .sliding_window = 0},
        KvEventGroupSpec{.group_idx = 1, .spec_kind = KvEventSpecKind::kMamba, .sliding_window = 0},
    };
    PerGroupKvEventView view{specs};
    constexpr std::uint64_t kFullBit = 1ULL << 0;
    constexpr std::uint64_t kMambaBit = 1ULL << 1;
    auto desc = [](std::uint64_t h, std::optional<std::uint64_t> parent) {
        return std::make_shared<const KvEventDescriptor>(
            KvEventDescriptor{h, parent, {static_cast<std::int32_t>(h), static_cast<std::int32_t>(h + 1)}, 2});
    };

    // Depth 0 holds Full + Mamba; deeper depth 1 holds ONLY Full.
    (void)view.ApplyMutations(std::array{
        KvEventGroupMutation{1, desc(1, std::nullopt), 0, {kFullBit | kMambaBit, 0, 0}},
        KvEventGroupMutation{2, desc(2, 1), 1, {kFullBit, 0, 0}},
    });

    // Evict both: shallower Mamba (depth 0) must still precede deeper Full (depth 1) and Full (depth 0).
    const auto rm = view.ApplyMutations(std::array{
                                            KvEventGroupMutation{1, {}, 0, {0, 0, 0}},
                                            KvEventGroupMutation{2, {}, 1, {0, 0, 0}},
                                        })
                        .ToEvents();
    REQUIRE(rm.size() == 3u);
    CHECK(std::get<KvBlockRemovedEvent>(rm[0]).group_idx == 1u);
    CHECK(std::get<KvBlockRemovedEvent>(rm[0]).block_hashes == std::vector<std::uint64_t>{1});
    CHECK(std::get<KvBlockRemovedEvent>(rm[1]).group_idx == 0u);
    CHECK(std::get<KvBlockRemovedEvent>(rm[1]).block_hashes == std::vector<std::uint64_t>{2});
    CHECK(std::get<KvBlockRemovedEvent>(rm[2]).group_idx == 0u);
    CHECK(std::get<KvBlockRemovedEvent>(rm[2]).block_hashes == std::vector<std::uint64_t>{1});
}

TEST_CASE("PerGroupKvEventView.NoMainParentDisjointGroupSwapReanchorsStayingChildren") {
    const std::array specs{
        KvEventGroupSpec{.group_idx = 0, .spec_kind = KvEventSpecKind::kSlidingWindow, .sliding_window = 32},
        KvEventGroupSpec{.group_idx = 1, .spec_kind = KvEventSpecKind::kMamba, .sliding_window = 0},
    };
    PerGroupKvEventView view{specs};
    constexpr std::uint64_t kSwaBit = 1ULL << 0;
    constexpr std::uint64_t kMambaBit = 1ULL << 1;
    auto desc = [](std::uint64_t h, std::optional<std::uint64_t> parent) {
        return std::make_shared<const KvEventDescriptor>(KvEventDescriptor{
            h, parent, {static_cast<std::int32_t>(h * 10), static_cast<std::int32_t>(h * 10 + 1)}, 2});
    };

    // Strict shared compressed prefix tree (models SMG ChainIndex on State + SWA):
    // removing a block's last copy cascades and deletes all descendants.
    struct SharedNoMainCompressedTree {
        struct Entry {
            std::optional<std::uint64_t> parent;
            std::set<std::pair<std::size_t, std::uint32_t>> holders;
        };
        std::map<std::uint64_t, Entry> nodes;

        void Apply(const KvEventBatch& batch) {
            for (const auto& ev : batch.ToEvents()) {
                if (const auto* r = std::get_if<KvBlockRemovedEvent>(&ev)) {
                    const auto m = static_cast<std::size_t>(r->medium);
                    const std::uint32_t g = *r->group_idx;
                    for (const std::uint64_t h : r->block_hashes) {
                        auto it = nodes.find(h);
                        REQUIRE(it != nodes.end());
                        REQUIRE(it->second.holders.erase({m, g}) == 1u);
                        if (it->second.holders.empty()) {
                            nodes.erase(it);
                            bool erased = true;
                            while (erased) {
                                erased = false;
                                for (auto cit = nodes.begin(); cit != nodes.end();) {
                                    if (cit->second.parent.has_value() && !nodes.contains(*cit->second.parent)) {
                                        cit = nodes.erase(cit);
                                        erased = true;
                                    } else {
                                        ++cit;
                                    }
                                }
                            }
                        }
                    }
                } else {
                    const auto& s = std::get<KvBlockStoredEvent>(ev);
                    const auto m = static_cast<std::size_t>(s.medium);
                    const std::uint32_t g = *s.group_idx;
                    const std::uint64_t h = s.block_hashes.front();
                    if (s.parent_block_hash.has_value()) {
                        REQUIRE(nodes.contains(*s.parent_block_hash));
                    }
                    auto& entry = nodes[h];
                    if (entry.holders.empty()) {
                        entry.parent = s.parent_block_hash;
                    } else {
                        REQUIRE(entry.parent == s.parent_block_hash);
                    }
                    REQUIRE(entry.holders.insert({m, g}).second);
                }
            }
        }
    };

    SharedNoMainCompressedTree tree;

    // 1. Publish B(1, SWA on Device) -> C(2, SWA on Device, parent=B) and C_host(3, SWA on Host, parent=B).
    tree.Apply(view.ApplyMutations(std::array{
        KvEventGroupMutation{1, desc(1, std::nullopt), 0, {kSwaBit, 0, 0}},
        KvEventGroupMutation{2, desc(2, 1), 1, {kSwaBit, 0, 0}},
        KvEventGroupMutation{3, desc(3, 1), 1, {0, kSwaBit, 0}},
    }));
    REQUIRE(tree.nodes.size() == 3u);

    // 2. Swap B from SWA to disjoint Mamba on Device in one drain: B loses all
    //    previously visible groups before gaining Mamba, so staying children C(2)
    //    and C_host(3) MUST withdraw before Removed(B, SWA) and republish after Stored(B, Mamba).
    const KvEventBatch swap = view.ApplyMutations(std::array{
        KvEventGroupMutation{1, desc(1, std::nullopt), 0, {kMambaBit, 0, 0}},
    });
    REQUIRE(swap.Size() == 6u);  // 3 Removed (C, C_host, B) + 3 Stored (B, C, C_host)
    tree.Apply(swap);
    CHECK(tree.nodes.size() == 3u);
    CHECK(tree.nodes.at(2).parent == 1u);
    CHECK(tree.nodes.at(3).parent == 1u);

    // 3. Extend D(4, parent=C) cleanly with zero ParentBlockNotFound.
    tree.Apply(view.ApplyMutations(std::array{
        KvEventGroupMutation{4, desc(4, 2), 2, {kSwaBit, 0, 0}},
    }));
    CHECK(tree.nodes.size() == 4u);
    CHECK(tree.nodes.at(4).parent == 2u);
}

}  // namespace tokenspeed::test
