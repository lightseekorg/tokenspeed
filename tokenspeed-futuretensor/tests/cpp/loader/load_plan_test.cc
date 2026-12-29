// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/loader/load_plan.h"

#include <string>
#include <vector>

#include "base/test_macros.h"
#include "loader/load_plan_test_helpers.h"

namespace futuretensor::test {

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

}  // namespace futuretensor::test
