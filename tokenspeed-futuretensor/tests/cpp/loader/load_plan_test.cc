// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/loader/load_plan.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <string>
#include <tuple>
#include <vector>

#include "base/test_macros.h"
#include "futuretensor/base/alignment.h"
#include "loader/load_plan_test_helpers.h"

namespace futuretensor::test {

namespace {

// `plan` must regroup the parts of `parts` without moving a byte or changing which ranks receive it.
void CheckCoalescedPlan(const TensorIndex& index, std::span<const std::uint8_t> selections, const LoadPlan& parts,
                        const LoadPlan& plan, std::size_t max_entry_size) {
  CATCH_REQUIRE(plan.first_parts.size() == plan.entries.size() + 1);
  CATCH_REQUIRE(plan.first_parts.front() == 0U);
  CATCH_REQUIRE(plan.first_parts.back() == index.parts.size());
  const std::size_t world_size = selections.size() / index.parts.size();
  std::vector<std::size_t> viewed_bytes(world_size, 0);
  for (std::size_t entry_index = 0; entry_index < plan.entries.size(); ++entry_index) {
    const LoadEntry& entry = plan.entries[entry_index];
    const std::size_t first_part = plan.first_parts[entry_index];
    const std::size_t end_part = plan.first_parts[entry_index + 1];
    CATCH_CAPTURE(entry_index, first_part, end_part);
    CATCH_REQUIRE(first_part < end_part);
    if (end_part - first_part > 1) {
      CATCH_CHECK(entry.size <= max_entry_size);
      CATCH_CHECK_FALSE(entry.target_ranks.empty());
    }
    std::size_t file_offset = entry.file_offset;
    for (std::size_t part_index = first_part; part_index < end_part; ++part_index) {
      CATCH_CAPTURE(part_index);
      const LoadEntry& part_entry = parts.entries[part_index];
      CATCH_CHECK(part_entry.file_index == entry.file_index);
      CATCH_CHECK(part_entry.file_offset == file_offset);
      CATCH_CHECK(part_entry.target_ranks == entry.target_ranks);
      file_offset += part_entry.size;
      if (entry.target_ranks.empty()) {
        continue;
      }
      // The view leads back to the file range of the part, or of the rows taken from it.
      const TensorPart& part = index.parts[part_index];
      const IndexedTensor& tensor = index.tensors[part.tensor_index];
      const PartView view = ViewOfPart(index, entry, part_index);
      std::size_t taken_begin = part.file_offset;
      std::size_t taken_end = part.file_offset + part.size;
      if (tensor.taken_rows) {
        CATCH_CHECK(end_part - first_part == 1U);
        const auto [first_row, end_row] = TakenRows(tensor, part);
        const std::size_t row_size = part.size / part.row_count;
        taken_begin = part.file_offset + (first_row - part.first_row) * row_size;
        taken_end = part.file_offset + (end_row - part.first_row) * row_size;
        CATCH_CHECK(view.first_row == first_row);
        CATCH_CHECK(view.row_count == end_row - first_row);
      }
      CATCH_CHECK(entry.file_offset + view.begin == taken_begin);
      CATCH_CHECK(entry.file_offset + view.end == taken_end);
      for (const int rank : entry.target_ranks) {
        viewed_bytes[static_cast<std::size_t>(rank)] += view.end - view.begin;
      }
    }
    CATCH_CHECK(file_offset == entry.file_offset + entry.size);
  }
  for (std::size_t rank = 0; rank < world_size; ++rank) {
    CATCH_CAPTURE(rank);
    CATCH_CHECK(viewed_bytes[rank] ==
                SelectedSize(index, selections.subspan(rank * index.parts.size(), index.parts.size())));
  }
}

}  // namespace

CATCH_TEST_CASE("LoadPlanTest.EachPartGoesToTheRanksThatSelectedIt") {
  Files files;
  const std::string path = files.Write("a.safetensors", ByteTensors({{"a", 8}, {"b", 8}, {"c", 8}, {"d", 8}}), 32);
  const StatusOr<TensorIndex> index = Read({path});
  CATCH_REQUIRE(index.ok());
  const std::vector<std::uint8_t> matching{1, 0, 1, 0};
  CATCH_CHECK(SelectParts(*index, matching) == matching);
  const LoadPlan plan = MakeLoadPlan(*index, std::vector<std::uint8_t>{1, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0}, 3);
  CATCH_REQUIRE(plan.entries.size() == 4U);
  CATCH_CHECK(plan.entries[0].target_ranks == (std::vector<int>{0, 2}));
  CATCH_CHECK(plan.entries[1].target_ranks == (std::vector<int>{2}));
  CATCH_CHECK(plan.entries[2].target_ranks == (std::vector<int>{0}));
  CATCH_CHECK(plan.entries[3].target_ranks.empty());
}

CATCH_TEST_CASE("LoadPlanTest.NeighboursThatTheSameRanksTakeAreCoalesced") {
  Files files;
  const std::string first = files.Write(
      "a.safetensors",
      "{" + Entry("a", "U8", "[8]", "[0, 8]") + ", " + Entry("b", "I16", "[4]", "[8, 16]") + ", " +
          Entry("c", "U8", "[16]", "[16, 32]") + ", " + Entry("long", "U8", "[40]", "[32, 72]") + ", " +
          Entry("mine", "U8", "[8]", "[72, 80]") + ", " + Entry("skipped", "U8", "[8]", "[80, 88]") + ", " +
          Entry("skipped too", "U8", "[8]", "[88, 96]") + ", " + Entry("before", "U8", "[8]", "[96, 104]") + ", " +
          Entry("rows", "U8", "[2, 4]", "[104, 112]") + ", " + Entry("after", "U8", "[8]", "[112, 120]") + ", " +
          Entry("odd", "U8", "[3]", "[120, 123]") + ", " + Entry("wide", "F32", "[2]", "[123, 131]") + "}",
      131, 1016);
  const std::string second = files.Write("b.safetensors", ByteTensors({{"x", 8}, {"y", 8}}), 16, 1016);
  const StatusOr<TensorIndex> index = Read({first, second}, {{"rows", 0, 2}});
  CATCH_INFO(index.status().message());
  CATCH_REQUIRE(index.ok());
  const std::vector<std::uint8_t> both{1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1};
  std::vector<std::uint8_t> selections{both};
  selections.insert(selections.end(), both.begin(), both.end());
  selections[both.size() + 4] = 0;
  const LoadPlan parts = MakeLoadPlan(*index, selections, 2);

  const LoadPlan plan = CoalesceEntries(*index, parts, 64);
  CATCH_CHECK(Ranges(plan) == (std::vector<std::tuple<std::size_t, std::size_t, std::size_t>>{
                                  {0, 1024, 32},  // a, b, c
                                  {0, 1056, 40},  // long
                                  {0, 1096, 8},   // mine
                                  {0, 1104, 8},   // skipped
                                  {0, 1112, 8},   // skipped too
                                  {0, 1120, 8},   // before
                                  {0, 1128, 8},   // rows
                                  {0, 1136, 11},  // after, odd
                                  {0, 1147, 8},   // wide
                                  {1, 1024, 16},  // x, y
                              }));
  CATCH_CHECK(plan.first_parts == (std::vector<std::size_t>{0, 3, 4, 5, 6, 7, 8, 9, 11, 12, 14}));
  CATCH_CHECK(plan.entries[0].target_ranks == (std::vector<int>{0, 1}));
  CATCH_CHECK(plan.entries[2].target_ranks == (std::vector<int>{0}));
  CATCH_CHECK(plan.entries[3].target_ranks.empty());
  const PartView odd = ViewOfPart(*index, plan.entries.at(7), 10);
  CATCH_CHECK(odd.begin == 8U);
  CATCH_CHECK(odd.end == 11U);
  CATCH_CHECK(plan.TargetedSizes() == (std::vector<std::size_t>{32, 40, 8, 8, 8, 11, 8, 16}));
  CATCH_CHECK(plan.LargestSpan(64) == 72U);  // The 40-byte entry starts 32 bytes into its page.

  const LoadPlan wider = CoalesceEntries(*index, parts, 72);
  CATCH_CHECK(wider.first_parts == (std::vector<std::size_t>{0, 4, 5, 6, 7, 8, 9, 11, 12, 14}));
  CATCH_CHECK(wider.LargestTargetedSize() == 72U);
  CATCH_CHECK(Ranges(CoalesceEntries(*index, parts, 0)) == Ranges(parts));
}

CATCH_TEST_CASE("LoadPlanTest.StagingBytesAddPaddedTargetedEntriesUpToTheLimit") {
  const std::size_t page = PageSize();
  // The staging allocator needs one page even when nothing is selected.
  CATCH_CHECK(LoadPlan{}.StagingBytesUpTo(8 * page) == page);
  LoadPlan plan;
  plan.entries = {
      // One page.
      LoadEntry{.size = page, .target_ranks = {0}},
      // Nobody selected it.
      LoadEntry{.size = 3 * page},
      // The payload spills onto a second page.
      LoadEntry{.file_offset = 1, .size = page, .target_ranks = {1}},
      // An empty tensor costs one page.
      LoadEntry{.target_ranks = {0, 1}},
  };
  CATCH_CHECK(plan.StagingBytesUpTo(8 * page) == 4 * page);
  CATCH_CHECK(plan.StagingBytesUpTo(4 * page + 1) == 4 * page);
  CATCH_CHECK(plan.StagingBytesUpTo(4 * page) == 4 * page);
  CATCH_CHECK(plan.StagingBytesUpTo(4 * page - 1) == 4 * page - 1);
  CATCH_CHECK(plan.StagingBytesUpTo(2 * page) == 2 * page);
  CATCH_CHECK(plan.StagingBytesUpTo(page / 2) == page / 2);

  plan.entries.resize(2);
  plan.entries[0].target_ranks.clear();
  CATCH_CHECK(plan.StagingBytesUpTo(8 * page) == page);
}

CATCH_TEST_CASE("LoadPlanTest.CoalescingKeepsBytesAndTargetsWithinTheSizeLimit") {
  Files files;
  const std::string first =
      files.Write("a.safetensors",
                  "{" + Entry("a", "U8", "[8]", "[0, 8]") + ", " + Entry("b", "I16", "[4]", "[8, 16]") + ", " +
                      Entry("c", "U8", "[16]", "[16, 32]") + ", " + Entry("long", "U8", "[40]", "[32, 72]") + ", " +
                      Entry("rows", "U8", "[6, 4]", "[72, 96]") + ", " + Entry("d", "U8", "[8]", "[96, 104]") + ", " +
                      Entry("odd", "U8", "[3]", "[104, 107]") + ", " + Entry("wide", "F32", "[2]", "[107, 115]") +
                      ", " + Entry("e", "U8", "[5]", "[115, 120]") + "}",
                  120, 1016);
  const std::string second = files.Write("b.safetensors", ByteTensors({{"x", 8}, {"y", 8}, {"z", 8}}), 24, 1016);
  // Rows 1 and 2 lie in the first two of the three 8-byte parts of "rows".
  const StatusOr<TensorIndex> index = Read({first, second}, {{"rows", 1, 3}}, 8);
  CATCH_INFO(index.status().message());
  CATCH_REQUIRE(index.ok());
  CATCH_REQUIRE(index->parts.size() == 14U);
  // One filter byte per tensor: a, b, c, long, rows, d, odd, wide, e, x, y, z. The row range overrides it for "rows".
  const std::vector<std::vector<std::uint8_t>> filters{
      {1, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0}, {1, 1, 0, 1, 0, 1, 1, 1, 0, 0, 0, 1}, {0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1}};
  std::vector<std::uint8_t> selections;
  for (const std::vector<std::uint8_t>& filter : filters) {
    const std::vector<std::uint8_t> selection = SelectParts(*index, filter);
    selections.insert(selections.end(), selection.begin(), selection.end());
  }
  const LoadPlan parts = MakeLoadPlan(*index, selections, static_cast<int>(filters.size()));
  CheckCoalescedPlan(*index, selections, parts, parts, 0);

  for (const std::size_t max_entry_size : {0U, 8U, 10U, 11U, 15U, 16U, 24U, 64U, 72U, 120U, 1U << 20U}) {
    CATCH_CAPTURE(max_entry_size);
    const LoadPlan plan = CoalesceEntries(*index, parts, max_entry_size);
    CheckCoalescedPlan(*index, selections, parts, plan, max_entry_size);
    // a and b go to the same ranks and together take 16 bytes.
    CATCH_CHECK((plan.first_parts.at(1) == 2U) == (max_entry_size >= 16));
  }
  CATCH_CHECK(Ranges(CoalesceEntries(*index, parts, 1U << 20U)) ==
              (std::vector<std::tuple<std::size_t, std::size_t, std::size_t>>{
                  {0, 1024, 16},  // a, b
                  {0, 1040, 16},  // c
                  {0, 1056, 40},  // long
                  {0, 1096, 8},   // rows 0 and 1
                  {0, 1104, 8},   // rows 2 and 3
                  {0, 1112, 8},   // rows 4 and 5
                  {0, 1120, 11},  // d, odd
                  {0, 1131, 8},   // wide
                  {0, 1139, 5},   // e
                  {1, 1024, 16},  // x, y
                  {1, 1040, 8},   // z
              }));
}

}  // namespace futuretensor::test
