// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/io/page_cache.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "base/test_macros.h"
#include "futuretensor/base/alignment.h"

namespace futuretensor::test {

CATCH_TEST_CASE("PageCacheTest.SamplesTheMiddleOfEachPartAndCapsEachCount") {
  const std::size_t page = PageSize();
  const std::size_t size = 1024 * page + 13;
  std::vector<std::size_t> offsets;
  const auto cached = EstimateCachedBytes(size, 2, [&](std::size_t offset, std::size_t length) {
    offsets.push_back(offset);
    CATCH_CHECK(length == 256 * page);
    return std::optional<std::size_t>{offsets.size() == 1 ? 300U : 0U};
  });
  CATCH_CHECK(offsets == (std::vector<std::size_t>{128 * page, 640 * page}));
  CATCH_CHECK(cached == static_cast<int64_t>(size / 2));
}

}  // namespace futuretensor::test
