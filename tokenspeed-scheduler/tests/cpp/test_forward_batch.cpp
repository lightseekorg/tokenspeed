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

// ForwardBatch resolves borrowed cache tables into one owned row-major buffer.

#include "scheduler_test.h"

#include <array>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "cache/allocator/group_allocator.h"
#include "fsm/forward_states.h"
#include "scheduler/operations/forward.h"

namespace tokenspeed::test {
namespace {

struct GroupSource {
    explicit GroupSource(std::int32_t packing)
        : pool{16, {packing}}, allocator{packing, /*group_id=*/0, /*shard_count=*/1, /*kept_head_blocks=*/0} {}

    BlockPool pool;
    GroupAllocator allocator;
    std::deque<BlockTable> rows;
    std::vector<CacheBlockRef> checkpoint_blocks;

    BlockTable& AddRow(const std::vector<std::int32_t>& labels) {
        std::vector<CacheBlockRef> blocks;
        blocks.reserve(labels.size());
        for (const std::int32_t label : labels) {
            if (label == 0) {
                blocks.emplace_back();
            } else {
                blocks.push_back(pool.AcquireBlock(/*group_id=*/0));
                if (!blocks.back()) throw std::runtime_error("test block pool exhausted");
            }
        }
        rows.push_back(BlockTable::FromBlocks(/*group_id=*/0, std::move(blocks), /*available_tokens=*/0));
        return rows.back();
    }

    std::int32_t AddCheckpoint() {
        checkpoint_blocks.push_back(pool.AcquireBlock(/*group_id=*/0));
        if (!checkpoint_blocks.back()) throw std::runtime_error("test block pool exhausted");
        return allocator.ResolveCacheBlockId(*checkpoint_blocks.back());
    }
};

struct Sources {
    GroupSource& AddGroup(std::string group, std::int32_t packing = 1) {
        auto source = std::make_unique<GroupSource>(packing);
        auto& result = *source;
        groups.emplace(std::move(group), std::move(source));
        return result;
    }

    void Attach(ForwardOperationBase& op, const std::string& group, const std::vector<std::int32_t>& labels,
                std::int32_t checkpoint_page_id = 0) {
        GroupSource& source = *groups.at(group);
        BlockTable& table = source.AddRow(labels);
        op.block_tables.emplace(group, ForwardBlockTable{source.allocator, table, checkpoint_page_id});
    }

    std::map<std::string, std::unique_ptr<GroupSource>> groups;
};

std::vector<std::int32_t> PageIds(const GroupSource& source, const BlockTable& table) {
    return source.allocator.BlockTablePageIds(table);
}

TEST_CASE("ForwardBatch.EmptyOpsProducesEmpty") {
    ForwardBatch batch{std::vector<ForwardOperation>{}};

    CHECK(batch.empty());
    CHECK(batch.NumExtends() == 0u);
    CHECK(batch.request_ids.empty());
    CHECK(batch.block_tables.empty());
    CHECK(batch.BlockTables().empty());
}

TEST_CASE("ForwardBatch.OwnsInputWindowsAndPadsAtThePromptBoundaryAfterSourcesDie") {
    std::optional<ForwardBatch> batch;
    {
        TokenContainer tokens(std::vector<std::int32_t>{1, 2, 3, 4, 5});
        tokens.Extend({99, 100});
        fsm::ForwardResources resources;
        resources.token_container = &tokens;
        const std::array windows{TokenContainer::Window{0, 3, 0}, TokenContainer::Window{3, 2, 1},
                                 TokenContainer::Window{5, 0, 0}};
        std::vector<ForwardOperation> operations;
        DecodeOperation decode;
        decode.request_id = "decode";
        decode.input_length = 1;
        decode.decode_input_id = 99;
        operations.emplace_back(std::move(decode));
        for (std::size_t i = 0; i < windows.size(); ++i) {
            const auto info = fsm::MakePrefillInfo(resources, windows[i]);
            PrefillOperation operation;
            operation.request_id = std::to_string(i);
            operation.input_length = info.extend_len;
            operation.input_ids = info.input_ids;
            operation.shifted_input_ids = info.shifted_input_ids;
            operation.extend_prefix_len = info.already_scheduled_len;
            operation.extend_replay_len = info.replay_len;
            operations.emplace_back(std::move(operation));
        }
        batch.emplace(std::move(operations));
        tokens.Extend(std::vector<std::int32_t>(10000, 101));
    }
    CHECK(batch->request_ids == (std::vector<std::string>{"0", "1", "2", "decode"}));
    CHECK(batch->input_ids == (std::vector<std::int32_t>{1, 2, 3, 3, 4, 5}));
    CHECK(batch->shifted_input_ids == (std::vector<std::int32_t>{2, 3, 4, 4, 5, -1}));
    CHECK(batch->input_lengths == (std::vector<std::int32_t>{3, 3, 0, 1}));
    CHECK(batch->extend_replay_lens == (std::vector<std::int32_t>{0, 1, 0}));
    CHECK(batch->decode_input_ids == (std::vector<std::int32_t>{99}));
}

TEST_CASE("ForwardBatch.ContiguousAndNestedTablesMatchForRealAllocatorIds") {
    Sources sources;
    GroupSource& full = sources.AddGroup("full", /*packing=*/3);
    GroupSource& swa = sources.AddGroup("swa", /*packing=*/2);
    auto& full0 = full.AddRow({1, 2, 3, 4});
    auto& full1 = full.AddRow({5});
    auto& swa0 = swa.AddRow({0, 6, 7});
    auto& swa1 = swa.AddRow({8});

    PrefillOperation p0;
    p0.request_id = "r0";
    const std::vector<std::int32_t> p0_tokens{1, 2, 3};
    p0.input_ids = p0_tokens;
    p0.input_length = 3;
    p0.block_tables.emplace("full", ForwardBlockTable{full.allocator, full0, 0});
    p0.block_tables.emplace("swa", ForwardBlockTable{swa.allocator, swa0, 0});
    PrefillOperation p1;
    p1.request_id = "r1";
    const std::vector<std::int32_t> p1_tokens{4};
    p1.input_ids = p1_tokens;
    p1.input_length = 1;
    p1.block_tables.emplace("full", ForwardBlockTable{full.allocator, full1, 0});
    p1.block_tables.emplace("swa", ForwardBlockTable{swa.allocator, swa1, 0});

    std::vector<ForwardOperation> ops;
    ops.emplace_back(std::move(p0));
    ops.emplace_back(std::move(p1));
    const ForwardBatch batch{std::move(ops)};
    const auto nested = batch.BlockTables();

    const auto expected_full0 = PageIds(full, full0);
    const auto expected_full1 = PageIds(full, full1);
    const auto expected_swa0 = PageIds(swa, swa0);
    const auto expected_swa1 = PageIds(swa, swa1);
    CHECK(batch.block_tables.at("full").AbsoluteRows() ==
          (std::vector<std::int32_t>{expected_full0[0], expected_full0[1], expected_full0[2], expected_full0[3],
                                     expected_full1[0], -1, -1, -1}));
    CHECK(batch.block_tables.at("swa").AbsoluteRows() ==
          (std::vector<std::int32_t>{expected_swa0[0], expected_swa0[1], expected_swa0[2], expected_swa1[0], -1, -1}));
    CHECK(nested.at("full") ==
          (std::vector<std::vector<std::int32_t>>{expected_full0, {expected_full1[0], -1, -1, -1}}));
    CHECK(nested.at("swa") == (std::vector<std::vector<std::int32_t>>{expected_swa0, {expected_swa1[0], -1, -1}}));
}

TEST_CASE("ForwardBatch.NullHoleZeroAndPaddingMinusOneRemainDistinct") {
    Sources sources;
    GroupSource& full = sources.AddGroup("full");
    auto& with_hole = full.AddRow({0, 1, 2});
    auto& short_row = full.AddRow({3});
    std::vector<ForwardOperation> ops;
    PrefillOperation p0;
    p0.request_id = "r0";
    p0.block_tables.emplace("full", ForwardBlockTable{full.allocator, with_hole, 0});
    PrefillOperation p1;
    p1.request_id = "r1";
    p1.block_tables.emplace("full", ForwardBlockTable{full.allocator, short_row, 0});
    ops.emplace_back(std::move(p0));
    ops.emplace_back(std::move(p1));

    const ForwardBatch batch{std::move(ops)};
    const auto nested = batch.BlockTables();
    const auto& rows = batch.block_tables.at("full");
    REQUIRE(batch.block_tables.at("full").AbsoluteRows().size() == 6u);
    CHECK(batch.block_tables.at("full").AbsoluteRows().at(0) == 0);
    CHECK(batch.block_tables.at("full").AbsoluteRows().at(4) == -1);
    CHECK(rows.Spans() == (std::vector<std::int32_t>{0, 3, 0, 1}));
    CHECK(rows.WindowRows() == (std::vector<std::int32_t>{0, full.allocator.BlockTablePageIds(with_hole)[1],
                                                          full.allocator.BlockTablePageIds(with_hole)[2],
                                                          full.allocator.BlockTablePageIds(short_row)[0], -1, -1}));
    CHECK(nested.at("full").at(0).at(0) == 0);
    CHECK(nested.at("full").at(1) ==
          (std::vector<std::int32_t>{full.allocator.BlockTablePageIds(short_row)[0], -1, -1}));
}

TEST_CASE("ForwardBatch.CheckpointPageIsThirdStateSlot") {
    Sources sources;
    GroupSource& state = sources.AddGroup("state", /*packing=*/2);
    auto& row = state.AddRow({1, 2});
    const std::int32_t checkpoint = state.AddCheckpoint();
    std::vector<ForwardOperation> ops;
    PrefillOperation prefill;
    prefill.request_id = "r0";
    prefill.block_tables.emplace("state", ForwardBlockTable{state.allocator, row, checkpoint});
    ops.emplace_back(std::move(prefill));

    const ForwardBatch batch{std::move(ops)};
    const auto nested = batch.BlockTables();
    const auto ids = PageIds(state, row);
    CHECK(batch.block_tables.at("state").AbsoluteRows() == (std::vector<std::int32_t>{ids[0], ids[1], checkpoint}));
    CHECK(nested.at("state") == (std::vector<std::vector<std::int32_t>>{{ids[0], ids[1], checkpoint}}));
}

TEST_CASE("ForwardBatch.MissingGroupAndEmptyTableRowsArePadded") {
    Sources sources;
    GroupSource& full = sources.AddGroup("full");
    GroupSource& state = sources.AddGroup("state");
    auto& full_row = full.AddRow({1, 2});
    auto& empty_row = state.AddRow({});
    auto& state_row = state.AddRow({3, 4});
    std::vector<ForwardOperation> ops;
    PrefillOperation p0;
    p0.request_id = "r0";
    p0.block_tables.emplace("full", ForwardBlockTable{full.allocator, full_row, 0});
    PrefillOperation p1;
    p1.request_id = "r1";
    p1.block_tables.emplace("state", ForwardBlockTable{state.allocator, empty_row, 0});
    PrefillOperation p2;
    p2.request_id = "r2";
    p2.block_tables.emplace("state", ForwardBlockTable{state.allocator, state_row, 0});
    ops.emplace_back(std::move(p0));
    ops.emplace_back(std::move(p1));
    ops.emplace_back(std::move(p2));

    const ForwardBatch batch{std::move(ops)};
    const auto nested = batch.BlockTables();
    CHECK(nested.at("full").at(1) == (std::vector<std::int32_t>{-1, -1}));
    CHECK(nested.at("state").at(0) == (std::vector<std::int32_t>{-1, -1}));
    CHECK(nested.at("state").at(1) == (std::vector<std::int32_t>{-1, -1}));
}

TEST_CASE("ForwardBatch.ReclaimedPrefixUsesCompactWindowAndRaggedRowsStayAligned") {
    Sources sources;
    GroupSource& full = sources.AddGroup("full");
    auto& reclaimed = full.AddRow({1, 2, 3, 4, 5, 6, 7, 8});
    const auto ids = PageIds(full, reclaimed);
    full.allocator.ReclaimExpired(full.pool, reclaimed, /*expired_block_end=*/6);

    std::vector<ForwardOperation> ops;
    PrefillOperation with_prefix;
    with_prefix.request_id = "reclaimed";
    with_prefix.block_tables.emplace("full", ForwardBlockTable{full.allocator, reclaimed, 0});
    PrefillOperation missing_group;
    missing_group.request_id = "missing";
    ops.emplace_back(std::move(with_prefix));
    ops.emplace_back(std::move(missing_group));
    const ForwardBatch batch{std::move(ops)};
    const auto& table = batch.block_tables.at("full");

    CHECK(table.Rows() == 2u);
    CHECK(table.Columns() == 8u);
    CHECK(table.WindowColumns() == 2u);
    CHECK(table.Spans() == (std::vector<std::int32_t>{6, 8, 0, 0}));
    CHECK(table.WindowRows() == (std::vector<std::int32_t>{ids[6], ids[7], -1, -1}));
    CHECK(table.AbsoluteRows() ==
          (std::vector<std::int32_t>{0, 0, 0, 0, 0, 0, ids[6], ids[7], -1, -1, -1, -1, -1, -1, -1, -1}));
}

TEST_CASE("ForwardBatch.AllReclaimedRowsKeepLogicalZeroWidthWindow") {
    Sources sources;
    GroupSource& full = sources.AddGroup("full");
    auto& row = full.AddRow({1, 2, 3, 4});
    full.allocator.ReclaimExpired(full.pool, row, /*expired_block_end=*/4);
    std::vector<ForwardOperation> ops;
    PrefillOperation prefill;
    prefill.request_id = "all-reclaimed";
    prefill.block_tables.emplace("full", ForwardBlockTable{full.allocator, row, 0});
    ops.emplace_back(std::move(prefill));

    const ForwardBatch batch{std::move(ops)};
    const auto& table = batch.block_tables.at("full");
    CHECK(table.Columns() == 4u);
    CHECK(table.WindowColumns() == 0u);
    CHECK(table.Spans() == (std::vector<std::int32_t>{4, 4}));
    CHECK(table.WindowRows().empty());
    CHECK(table.AbsoluteRows() == (std::vector<std::int32_t>{0, 0, 0, 0}));
}

TEST_CASE("ForwardBatch.PrefillBeforeDecodeKeepsRowsAligned") {
    Sources sources;
    GroupSource& full = sources.AddGroup("full");
    auto& decode_row = full.AddRow({1});
    auto& prefill_row = full.AddRow({2, 3});
    DecodeOperation decode;
    decode.request_id = "d";
    decode.request_pool_index = 3;
    decode.execution_slot = 2;
    decode.execution_slot_fresh = false;
    decode.input_length = 1;
    decode.prefill_length = 6;
    decode.decode_input_id = 99;
    decode.context_len = 7;
    decode.block_tables.emplace("full", ForwardBlockTable{full.allocator, decode_row, 0});
    PrefillOperation prefill;
    prefill.request_id = "p";
    prefill.request_pool_index = 5;
    prefill.execution_slot = 5;
    prefill.execution_slot_fresh = true;
    prefill.prefill_length = 4;
    const std::vector<std::int32_t> prefill_tokens{7, 8};
    prefill.input_ids = prefill_tokens;
    prefill.input_length = 2;
    prefill.block_tables.emplace("full", ForwardBlockTable{full.allocator, prefill_row, 0});
    std::vector<ForwardOperation> ops;
    ops.emplace_back(std::move(decode));
    ops.emplace_back(std::move(prefill));

    const ForwardBatch batch{std::move(ops)};
    const auto nested = batch.BlockTables();
    CHECK(batch.request_ids == (std::vector<std::string>{"p", "d"}));
    // The per-request fields follow the rows through the partition.
    CHECK(batch.request_pool_indices == (std::vector<std::int32_t>{5, 3}));
    CHECK(batch.execution_slots == (std::vector<std::int32_t>{5, 2}));
    CHECK(batch.execution_slot_fresh == (std::vector<bool>{true, false}));
    CHECK(batch.input_lengths == (std::vector<std::int32_t>{2, 1}));
    CHECK(batch.prefill_lengths == (std::vector<std::int32_t>{4, 6}));
    CHECK(nested.at("full").at(0) == PageIds(full, prefill_row));
    CHECK(nested.at("full").at(1) == (std::vector<std::int32_t>{full.allocator.BlockTablePageIds(decode_row)[0], -1}));
    CHECK(batch.input_ids == (std::vector<std::int32_t>{7, 8}));
    CHECK(batch.decode_input_ids == (std::vector<std::int32_t>{99}));
    CHECK(batch.decode_context_lens == (std::vector<std::int32_t>{7}));
}

ForwardBatch BuildBatchAfterSourcesGoOutOfScope() {
    Sources sources;
    GroupSource& full = sources.AddGroup("full", /*packing=*/2);
    auto& row = full.AddRow({1, 2, 3});
    const auto ids = PageIds(full, row);
    std::vector<ForwardOperation> ops;
    PrefillOperation prefill;
    prefill.request_id = "r0";
    prefill.block_tables.emplace("full", ForwardBlockTable{full.allocator, row, 0});
    ops.emplace_back(std::move(prefill));
    ForwardBatch batch{std::move(ops)};
    CHECK(batch.block_tables.at("full").AbsoluteRows() == ids);
    return batch;
}

TEST_CASE("ForwardBatch.OwnsResolvedSnapshotAfterSourcesAreDestroyed") {
    const ForwardBatch batch = BuildBatchAfterSourcesGoOutOfScope();
    CHECK(batch.request_ids == (std::vector<std::string>{"r0"}));
    REQUIRE(batch.block_tables.at("full").AbsoluteRows().size() == 3u);
    const auto nested = batch.BlockTables();
    CHECK(nested.at("full").at(0) == batch.block_tables.at("full").AbsoluteRows());
}

TEST_CASE("ForwardBatch.OwnsResolvedSnapshotAfterSourceTableIsFreed") {
    Sources sources;
    GroupSource& full = sources.AddGroup("full", /*packing=*/2);
    auto& row = full.AddRow({1, 2, 3});
    const auto ids = PageIds(full, row);
    std::vector<ForwardOperation> ops;
    PrefillOperation prefill;
    prefill.request_id = "r0";
    prefill.block_tables.emplace("full", ForwardBlockTable{full.allocator, row, 0});
    ops.emplace_back(std::move(prefill));
    const ForwardBatch batch{std::move(ops)};
    // NOLINTNEXTLINE(performance-unnecessary-copy-initialization): verifies copy shares backing storage
    const ForwardBatch copied{batch};

    full.allocator.Free(row);
    CHECK(full.allocator.BlockTablePageIds(row).empty());
    CHECK(batch.block_tables.at("full").AbsoluteRows() == ids);
    CHECK(batch.BlockTables().at("full").at(0) == ids);
    CHECK(copied.block_tables.at("full").WindowRows() == ids);
    CHECK(copied.block_tables.at("full").WindowRows().data() == batch.block_tables.at("full").WindowRows().data());
}

TEST_CASE("ForwardBatch.AbsoluteRowsMaterializeOnceAcrossThreads") {
    Sources sources;
    GroupSource& full = sources.AddGroup("full");
    auto& row = full.AddRow({1, 2, 3, 4, 5});
    full.allocator.ReclaimExpired(full.pool, row, /*expired_block_end=*/3);
    const auto expected = PageIds(full, row);
    std::vector<ForwardOperation> ops;
    PrefillOperation prefill;
    prefill.request_id = "threaded";
    prefill.block_tables.emplace("full", ForwardBlockTable{full.allocator, row, 0});
    ops.emplace_back(std::move(prefill));
    const ForwardBatch batch{std::move(ops)};

    constexpr std::size_t kThreads = 8;
    std::vector<const std::vector<std::int32_t>*> materialized(kThreads);
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (std::size_t i = 0; i < kThreads; ++i) {
        threads.emplace_back(
            [&batch, &materialized, i] { materialized[i] = &batch.block_tables.at("full").AbsoluteRows(); });
    }
    for (auto& thread : threads) thread.join();

    REQUIRE(materialized[0] != nullptr);
    for (const auto* rows : materialized) CHECK(rows == materialized[0]);
    CHECK(*materialized[0] == (std::vector<std::int32_t>{0, 0, 0, expected[3], expected[4]}));
}

TEST_CASE("ForwardBatch.CarriesExtendReplayAndCheckpointLengthsAlongRows") {
    std::vector<ForwardOperation> ops;
    PrefillOperation replayed;
    replayed.request_id = "r0";
    const std::vector<std::int32_t> replayed_tokens{1, 2, 3, 4, 5};
    replayed.input_ids = replayed_tokens;
    replayed.input_length = 5;
    replayed.extend_prefix_len = 16;
    replayed.extend_replay_len = 3;
    replayed.extend_state_checkpoint_len = 2;
    PrefillOperation plain;
    plain.request_id = "r1";
    const std::vector<std::int32_t> plain_tokens{6, 7};
    plain.input_ids = plain_tokens;
    plain.input_length = 2;
    DecodeOperation decode;
    decode.request_id = "d0";
    decode.input_length = 1;
    ops.emplace_back(std::move(decode));
    ops.emplace_back(std::move(replayed));
    ops.emplace_back(std::move(plain));

    const ForwardBatch batch{std::move(ops)};
    CHECK(batch.request_ids == (std::vector<std::string>{"r0", "r1", "d0"}));
    CHECK(batch.extend_prefix_lens == (std::vector<std::int32_t>{16, 0}));
    CHECK(batch.extend_replay_lens == (std::vector<std::int32_t>{3, 0}));
    CHECK(batch.extend_state_checkpoint_lens == (std::vector<std::int32_t>{2, 0}));
    CHECK(batch.NumExtends() == 2);
}

}  // namespace
}  // namespace tokenspeed::test
