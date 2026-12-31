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

#include "scheduler_test.h"

#include <cstdint>
#include <string>
#include <vector>

#include "cache/prefix/tail_table.h"

namespace tokenspeed::test {
namespace {

TEST_CASE("TailTableTest.RecordsTailsUnderTheirPriorInPublicationOrder") {
    TailTable table;
    CHECK_FALSE(table.Add(ContentHash{"p"}, 5, ContentHash{"h5"}).has_value());
    CHECK_FALSE(table.Add(ContentHash{"p"}, 2, ContentHash{"h2"}).has_value());
    CHECK_FALSE(table.Add(ContentHash{""}, 7, ContentHash{"h7"}).has_value());

    const auto tails = table.Tails(ContentHash{"p"});
    REQUIRE(tails.size() == 2u);
    CHECK(tails[0].tail_tokens == 5);
    CHECK(tails[0].hash == ContentHash{"h5"});
    CHECK(tails[1].tail_tokens == 2);
    CHECK(table.Tails(ContentHash{""}).size() == 1u);
    CHECK(table.Tails(ContentHash{"unknown"}).empty());
    CHECK(table.TailTokensOf(ContentHash{"h2"}) == 2);
    CHECK(table.TailTokensOf(ContentHash{"h7"}) == 7);
    CHECK_FALSE(table.TailTokensOf(ContentHash{"chain-hash"}).has_value());
    CHECK(table.Size() == 3u);
}

TEST_CASE("TailTableTest.SameOffsetDifferentTokensAreTwoTails") {
    // Two prompts sharing the prior but diverging inside the page end at the
    // same offset under different hashes; both stay enumerable.
    TailTable table;
    table.Add(ContentHash{"p"}, 3, ContentHash{"a"});
    table.Add(ContentHash{"p"}, 3, ContentHash{"b"});
    CHECK(table.Tails(ContentHash{"p"}).size() == 2u);
    {
        INFO("re-publishing a hash adds nothing");
        CHECK_FALSE(table.Add(ContentHash{"p"}, 3, ContentHash{"a"}).has_value());
    }
    CHECK(table.Tails(ContentHash{"p"}).size() == 2u);
    {
        INFO("but makes it the most recently used");
        CHECK(table.Tails(ContentHash{"p"}).back().hash == ContentHash{"a"});
    }
}

TEST_CASE("TailTableTest.AHitOrARepublicationOutlivesEightNewerTails") {
    // The hot tail "h" is touched before each newcomer, so the cap drops the
    // newcomers in turn and never "h"; untouched, it would have gone first.
    TailTable table;
    table.Add(ContentHash{"p"}, 1, ContentHash{"h"});
    for (std::int32_t t = 2; t <= TailTable::kMaxTailsPerPrior + 3; ++t) {
        CHECK(table.Touch(ContentHash{"h"}));
        const auto dropped = table.Add(ContentHash{"p"}, t, ContentHash{"n" + std::to_string(t)});
        if (t <= TailTable::kMaxTailsPerPrior) {
            CHECK_FALSE(dropped.has_value());
        } else {
            REQUIRE(dropped.has_value());
            CHECK(dropped->hash == ContentHash{"n" + std::to_string(t - TailTable::kMaxTailsPerPrior + 1)});
            CHECK(dropped->tail_tokens == t - TailTable::kMaxTailsPerPrior + 1);
        }
    }
    CHECK(table.Contains(ContentHash{"h"}));
    CHECK_FALSE(table.Touch(ContentHash{"unknown"}));
}

TEST_CASE("TailTableTest.RemoveForgetsTheHashAndEmptiesThePrior") {
    TailTable table;
    table.Add(ContentHash{"p"}, 1, ContentHash{"a"});
    table.Add(ContentHash{"p"}, 2, ContentHash{"b"});
    table.Remove(ContentHash{"a"});
    CHECK_FALSE(table.Contains(ContentHash{"a"}));
    REQUIRE(table.Tails(ContentHash{"p"}).size() == 1u);
    CHECK(table.Tails(ContentHash{"p"})[0].hash == ContentHash{"b"});
    table.Remove(ContentHash{"b"});
    CHECK(table.Tails(ContentHash{"p"}).empty());
    CHECK(table.Size() == 0u);
    table.Remove(ContentHash{"never-recorded"});
}

TEST_CASE("TailTableTest.AnEmptyTableAnswersEveryLookupAndFillsAgain") {
    TailTable table;
    table.Remove(ContentHash{"never-recorded"});
    CHECK_FALSE(table.Contains(ContentHash{"never-recorded"}));
    CHECK_FALSE(table.TailTokensOf(ContentHash{"never-recorded"}).has_value());
    table.Add(ContentHash{"p"}, 3, ContentHash{"a"});
    table.Remove(ContentHash{"a"});
    CHECK(table.Size() == 0u);
    {
        INFO("emptied again");
        CHECK_FALSE(table.Contains(ContentHash{"a"}));
    }
    CHECK_FALSE(table.TailTokensOf(ContentHash{"a"}).has_value());
    table.Add(ContentHash{"q"}, 2, ContentHash{"b"});
    CHECK(table.Contains(ContentHash{"b"}));
    CHECK(table.TailTokensOf(ContentHash{"b"}) == 2);
    CHECK_FALSE(table.TailTokensOf(ContentHash{"a"}).has_value());
    table.Remove(ContentHash{"a"});
    {
        INFO("removing an absent hash keeps the others");
        CHECK(table.Size() == 1u);
    }
}

TEST_CASE("TailTableTest.CapKeepsTheNewestEightPerPriorAndReportsTheDropped") {
    TailTable table;
    for (std::int32_t t = 1; t <= TailTable::kMaxTailsPerPrior; ++t) {
        CHECK_FALSE(table.Add(ContentHash{"p"}, t, ContentHash{"h" + std::to_string(t)}).has_value());
    }
    CHECK(table.CapEvictions() == 0);
    const auto dropped = table.Add(ContentHash{"p"}, 9, ContentHash{"h9"});
    REQUIRE(dropped.has_value());
    {
        INFO("the least recently used goes first");
        CHECK(dropped->hash == ContentHash{"h1"});
    }
    CHECK(dropped->tail_tokens == 1);
    CHECK_FALSE(table.Contains(ContentHash{"h1"}));
    CHECK(table.Tails(ContentHash{"p"}).size() == static_cast<std::size_t>(TailTable::kMaxTailsPerPrior));
    CHECK(table.CapEvictions() == 1);
    {
        INFO("the cap is per prior");
        CHECK(table.Tails(ContentHash{"other"}).empty());
    }
    table.Add(ContentHash{"other"}, 4, ContentHash{"o4"});
    CHECK(table.CapEvictions() == 1);
}

}  // namespace
}  // namespace tokenspeed::test
