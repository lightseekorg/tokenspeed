// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/base/stats.h"

#include "base/test_macros.h"

namespace futuretensor::test {

CATCH_TEST_CASE("OccupancyStatTest.ReportsTheTimeWeightedMeanInBytes") {
  OccupancyStat bytes{10};
  // One KiB for one microsecond, then three KiB for three microseconds.
  bytes.Add(1024, 1000);
  bytes.Add(2048, 2000);
  bytes.Add(-3072, 5000);

  LoadSummary summary;
  bytes.AppendTo(summary, "bytes");
  CATCH_CHECK(summary == (LoadSummary{{"bytes_peak", 3072}, {"bytes_mean", 2560}}));
}

}  // namespace futuretensor::test
