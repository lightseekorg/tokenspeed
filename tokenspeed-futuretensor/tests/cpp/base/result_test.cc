// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/base/result.h"

#include <memory>
#include <string>
#include <utility>

#include "base/test_macros.h"

namespace futuretensor::test {

namespace {

class Tracked {
 public:
  explicit Tracked(int& alive_count) : alive_count_{&alive_count} { ++*alive_count_; }
  Tracked(const Tracked&) = delete;
  Tracked& operator=(const Tracked&) = delete;
  ~Tracked() { --*alive_count_; }

 private:
  int* alive_count_;
};

StatusOr<int> Parse(const std::string& text) {
  if (text.empty()) {
    return InvalidArgument("empty input");
  }
  return std::stoi(text);
}

Result<int> Doubled(std::string text) { co_return co_await Parse(text) * 2; }

Result<std::unique_ptr<int>> Boxed(std::string text) { co_return std::make_unique<int>(co_await Doubled(text)); }

Result<> Checked(std::string text, int* steps) {
  ++*steps;
  std::unique_ptr<int> box = co_await Boxed(text);
  ++*steps;
  co_return *box == 42 ? OkStatus() : Unavailable("got {}", *box);
}

Result<> FailsHolding(int* alive_count) {
  const Tracked local{*alive_count};
  co_await Internal("stop");
  co_return OkStatus();
}

}  // namespace

CATCH_TEST_CASE("ResultTest.CoroutinesNestAndCarryMoveOnlyValues") {
  Result<std::unique_ptr<int>> boxed = Boxed("4");
  CATCH_REQUIRE(boxed.ok());
  CATCH_CHECK(**boxed == 8);
  std::unique_ptr<int> taken = *std::move(boxed);
  CATCH_CHECK(*taken == 8);

  int steps = 0;
  CATCH_CHECK(Checked("21", &steps).ok());
  CATCH_CHECK(steps == 2);
  CATCH_CHECK(Checked("1", &steps).status().message() == "got 2");
  steps = 0;
  CATCH_CHECK(Checked("", &steps).status().message() == "empty input");
  CATCH_CHECK(steps == 1);
}

CATCH_TEST_CASE("ResultTest.AFailedCoroutineReleasesItsLocalsWhenItsResultIsRead") {
  int alive_count = 0;
  {
    const Result<> result = FailsHolding(&alive_count);
    CATCH_CHECK(result.status().message() == "stop");
    CATCH_CHECK(alive_count == 0);
  }
  { const Result<> dropped = FailsHolding(&alive_count); }
  CATCH_CHECK(alive_count == 0);
}

}  // namespace futuretensor::test
