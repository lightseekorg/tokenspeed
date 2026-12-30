// Copyright (c) 2026 LightSeek Foundation
// SPDX-License-Identifier: MIT

#include "futuretensor/loader/read_slot_stats.h"

#include "base/test_macros.h"

namespace futuretensor::test {

CATCH_TEST_CASE("ReadSlotStatsTest.AFailedReadReleasesItsSlotWithoutInflatingTheNextRead") {
  LoadStats stats;
  ReadSlotStats slots{stats, 1};
  slots.Submit(0, 1000);
  slots.Finish(0, false, 4096, 3000);
  CATCH_CHECK(stats.io_slots.InUse() == 0);

  slots.Submit(0, 4000);
  slots.Finish(0, true, 512, 5000);
  CATCH_CHECK(stats.read_bytes.value() == 512);
  LoadSummary summary;
  stats.read_chunk.AppendTo(summary, "read_chunk");
  CATCH_CHECK(summary ==
              (LoadSummary{{"read_chunk_count", 1}, {"read_chunk_total_ns", 1000}, {"read_chunk_max_ns", 1000}}));
}

}  // namespace futuretensor::test
